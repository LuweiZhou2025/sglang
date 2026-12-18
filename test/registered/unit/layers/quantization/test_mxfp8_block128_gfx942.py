"""gfx942: UE8M0 32x32-block FP8 linears converted to 128x128 blocks (FlyDSL GEMM)."""

import unittest
from unittest import mock

import torch

from sglang.srt.layers.quantization import mxfp8_block128_gfx942 as block128
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.utils import is_gfx942_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.layer_ut_utils import (
    init_single_process_dist,
    load_linear_weights,
    make_tp1_column_parallel_linear,
)
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

FN_MAX = 448.0


def _checkpoint_block32(n: int, k: int, spread: int = 6):
    """(E4M3FN [N, K], UE8M0 scale [N/32, K/32] as fp32, exact dequant) with the
    32x32 block maxima spread over 2^-spread..1, like DeepSeek-V4.1."""
    w = torch.randn((n, k), device="cuda") / 10
    w32 = w.view(n // 32, 32, k // 32, 32)
    w32 *= torch.exp2(
        -torch.randint(0, spread + 1, (n // 32, 1, k // 32, 1), device="cuda").float()
    )
    amax = w32.abs().amax(dim=(1, 3)).clamp(min=1e-30)
    scale = torch.exp2(torch.ceil(torch.log2(amax / FN_MAX)))
    q = (w32 / scale[:, None, :, None]).to(torch.float8_e4m3fn)
    exact = (q.float() * scale[:, None, :, None]).view(n, k)
    return q.view(n, k), scale, exact


def _dequant_block128(qweight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    s = scale.repeat_interleave(128, 0)[: qweight.shape[0]].repeat_interleave(128, 1)
    return qweight.double() * s.double()


def _calc_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    x, y = x.double(), y.double()
    return float(1 - 2 * (x * y).sum() / (x * x + y * y).sum())


@unittest.skipUnless(is_gfx942_supported(), "gfx942 128x128 conversion of block32 FP8")
class TestGfx942Block32ToBlock128(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        init_single_process_dist()

    def setUp(self):
        torch.manual_seed(0)

    def test_conversion_error_bound(self):
        for n, k in ((1792, 5120), (576, 5120), (5120, 576), (160, 288)):
            q, scale, exact = _checkpoint_block32(n, k)
            qw, s128 = block128.convert_ue8m0_block32_to_block128_fnuz(q, scale)
            kp = -(-k // 128) * 128
            self.assertEqual(qw.dtype, torch.float8_e4m3fnuz)
            self.assertEqual(tuple(qw.shape), (n, kp))
            self.assertEqual(tuple(s128.shape), (-(-n // 128), kp // 128))
            self.assertFalse(bool(torch.isnan(qw.float()).any()))
            self.assertTrue(bool((qw[:, k:].view(torch.uint8) == 0).all()))
            got = _dequant_block128(qw, s128)[:, :k]
            # Exact in the FNUZ normal range; subnormals within half a 2^-10 step.
            bound = (
                s128.double()
                .repeat_interleave(128, 0)[:n]
                .repeat_interleave(128, 1)[:, :k]
                * 2.0**-11
            )
            err = (got - exact.double()).abs()
            self.assertTrue(bool((err <= bound).all()), f"{n}x{k}")
            normal = exact.double().abs() >= 2.0**-7 * bound * 2**11
            self.assertTrue(bool((err[normal] == 0).all()), f"{n}x{k}")

    def test_uniform_block_keeps_bytes(self):
        q, scale, _ = _checkpoint_block32(256, 512, spread=0)
        scale = torch.full_like(scale, 2.0**-10)
        q.view(torch.uint8)[0, :4] = torch.tensor(
            [0x80, 0x01, 0x7E, 0xFE], dtype=torch.uint8
        )
        qw, s128 = block128.convert_ue8m0_block32_to_block128_fnuz(q, scale)
        expect = q.view(torch.uint8).clone()
        expect[expect == 0x80] = 0
        torch.testing.assert_close(qw.view(torch.uint8), expect, rtol=0, atol=0)
        self.assertTrue(bool((s128 == 2.0**-9).all()))

    def test_rejects_nan_and_non_pow2(self):
        q, scale, _ = _checkpoint_block32(128, 128)
        bad = q.clone()
        bad.view(torch.uint8)[3, 5] = 0x7F
        with self.assertRaises(ValueError):
            block128.convert_ue8m0_block32_to_block128_fnuz(bad, scale)
        with self.assertRaises(ValueError):
            block128.convert_ue8m0_block32_to_block128_fnuz(q, scale * 1.5)

    def _build_layer(self, n: int, k: int):
        quant_config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[32, 32],
            scale_fmt="ue8m0",
        )
        layer = make_tp1_column_parallel_linear(
            quant_config, n, k, skip_block_quant_check=True
        )
        q, scale, exact = _checkpoint_block32(n, k)
        load_linear_weights(
            layer, weight=q, weight_scale_inv=scale.to(torch.float8_e8m0fnu)
        )
        layer.quant_method.process_weights_after_loading(layer)
        return layer, exact

    def test_linear_matches_reference(self):
        quant, fp8_dtype = block128._quant_1x128()
        for n, k in ((1792, 5120), (1152, 5120), (5120, 576)):
            layer, exact = self._build_layer(n, k)
            self.assertTrue(getattr(layer, "block128_fnuz", False))
            self.assertEqual(layer.weight.dtype, torch.float8_e4m3fnuz)
            kp = -(-k // 128) * 128
            w_ref = self._converted_reference(layer, exact, kp)
            for m in (1, 33, 300):
                x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                # FlyDSL pf1 for every M, then aiter's bpreshuffle GEMM for every M.
                outs = []
                for min_m in (1, 1 << 30):
                    with mock.patch.object(
                        block128, "_flydsl_min_m", return_value=min_m
                    ), mock.patch.object(block128, "_a16w8_max_m", return_value=0):
                        outs.append(layer.quant_method.apply(layer, x))
                out = outs[0]
                self.assertEqual(out.dtype, torch.bfloat16)
                self.assertEqual(tuple(out.shape), (m, n))
                self.assertLess(_calc_diff(outs[1], out), 1e-6, f"{n}x{k} m={m}")
                # Reference: the same 1x128 activation quant, the converted weight.
                xp = torch.nn.functional.pad(x, (0, kp - k))
                xq, xs = quant(xp, quant_dtype=fp8_dtype, transpose_scale=False)
                x_deq = xq.double() * xs.double().repeat_interleave(128, 1)
                ref = x_deq @ w_ref.T
                self.assertLess(_calc_diff(out, ref), 1e-5, f"{n}x{k} m={m}")
                full = x.double() @ exact.double().T
                rel = float((out.double() - full).norm() / full.norm())
                self.assertLess(rel, 0.05, f"{n}x{k} m={m}")

    @staticmethod
    def _converted_reference(layer, exact, kp):
        # The layer keeps only the preshuffled weight; rebuild the converted one
        # from the exact checkpoint values and the layer's 128x128 scales.
        n, k = exact.shape
        s = layer.weight_scale_inv.data.double()
        s = s.repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)
        w = torch.zeros((n, kp), dtype=torch.float64, device=exact.device)
        w[:, :k] = exact.double()
        q = (w / s).to(torch.float8_e4m3fnuz)
        return q.double() * s

    def test_a16w8_small_m(self):
        # Up to the A16W8 M limit the BF16 activations meet the converted weight
        # unquantized; one row past it takes the FP8 path unchanged.
        if block128._a16w8_gemm() is None:
            self.skipTest("aiter without the FlyDSL A16W8 GEMM")
        max_m = 64
        for n, k in ((1792, 5120), (5120, 576), (576, 288)):
            layer, exact = self._build_layer(n, k)
            kp = -(-k // 128) * 128
            w_ref = self._converted_reference(layer, exact, kp)[:, :k]
            with mock.patch.object(block128, "_a16w8_max_m", return_value=max_m):
                for m in (1, 33, max_m):
                    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                    out = layer.quant_method.apply(layer, x)
                    self.assertEqual(out.dtype, torch.bfloat16)
                    self.assertEqual(tuple(out.shape), (m, n))
                    ref = x.double() @ w_ref.T
                    self.assertLess(_calc_diff(out, ref), 1e-5, f"{n}x{k} m={m}")
                    full = x.double() @ exact.double().T
                    rel = float((out.double() - full).norm() / full.norm())
                    self.assertLess(rel, 0.01, f"{n}x{k} m={m}")
                x = torch.randn((max_m + 1, k), device="cuda", dtype=torch.bfloat16)
                out = layer.quant_method.apply(layer, x)
            with mock.patch.object(block128, "_a16w8_max_m", return_value=0):
                fp8 = layer.quant_method.apply(layer, x)
            self.assertTrue(torch.equal(out, fp8), f"{n}x{k} m={max_m + 1}")

    def test_disabled_keeps_block32(self):
        with mock.patch.object(
            block128.envs.SGLANG_GFX942_MXFP8_BLOCK128, "get", return_value=False
        ):
            layer, _ = self._build_layer(256, 512)
        self.assertFalse(getattr(layer, "block128_fnuz", False))
        self.assertEqual(tuple(layer.weight_scale_inv.shape), (8, 16))


if __name__ == "__main__":
    unittest.main()
