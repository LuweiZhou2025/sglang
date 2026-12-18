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


def _a16w8_max_m(max_m: int):
    """Set aiter's A16W8 M limit (AITER_A16W8_BLOCKSCALE_MAX_M)."""
    return mock.patch(
        "aiter.ops.gemm_op_a16w8._a16w8_blockscale_max_m", return_value=max_m
    )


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
        for n, k in ((1792, 5120), (1152, 5120), (5120, 576)):
            layer, exact = self._build_layer(n, k)
            self.assertTrue(getattr(layer, "block128_fnuz", False))
            self.assertEqual(layer.weight.dtype, torch.float8_e4m3fnuz)
            kp = -(-k // 128) * 128
            w_ref = self._converted_reference(layer, exact, kp)
            for m in (1, 33, 300):
                x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                # The FP8 path at every M: 1x128 activation quant, tuned A8W8 GEMM.
                with _a16w8_max_m(0):
                    out = layer.quant_method.apply(layer, x)
                self.assertEqual(out.dtype, torch.bfloat16)
                self.assertEqual(tuple(out.shape), (m, n))
                # Split-K rows of the tuned GEMM add their partials in BF16.
                ref = self._quant_reference(x, w_ref)
                self.assertLess(_calc_diff(out, ref), 1e-4, f"{n}x{k} m={m}")
                full = x.double() @ exact.double().T
                rel = float((out.double() - full).norm() / full.norm())
                self.assertLess(rel, 0.05, f"{n}x{k} m={m}")

    @staticmethod
    def _quant_reference(x, w_ref):
        # x in the FP8 path's 1x128 groups (zero-padded to KP), times the
        # converted weight.
        import aiter

        quant = aiter.get_hip_quant(aiter.QuantType.per_1x128)
        xp = torch.nn.functional.pad(x, (0, w_ref.shape[1] - x.shape[1]))
        xq, xs = quant(xp, quant_dtype=aiter.dtypes.fp8, transpose_scale=False)
        return (xq.double() * xs.double().repeat_interleave(128, 1)) @ w_ref.T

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
        # Up to aiter's A16W8 M limit (64 by default) the BF16 activations meet the
        # converted weight unquantized; one row past it they are quantized.
        max_m = 64
        for n, k in ((1792, 5120), (5120, 576), (576, 288)):
            layer, exact = self._build_layer(n, k)
            kp = -(-k // 128) * 128
            w_ref = self._converted_reference(layer, exact, kp)
            for m in (1, 33, max_m, max_m + 1):
                x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                out = layer.quant_method.apply(layer, x)
                self.assertEqual(out.dtype, torch.bfloat16)
                self.assertEqual(tuple(out.shape), (m, n))
                if m > max_m:
                    ref = self._quant_reference(x, w_ref)
                    self.assertLess(_calc_diff(out, ref), 1e-4, f"{n}x{k} m={m}")
                    continue
                ref = x.double() @ w_ref[:, :k].T
                self.assertLess(_calc_diff(out, ref), 1e-5, f"{n}x{k} m={m}")
                full = x.double() @ exact.double().T
                rel = float((out.double() - full).norm() / full.norm())
                self.assertLess(rel, 0.01, f"{n}x{k} m={m}")

    def test_disabled_keeps_block32(self):
        with mock.patch.object(
            block128.envs.SGLANG_GFX942_MXFP8_BLOCK128, "get", return_value=False
        ):
            layer, _ = self._build_layer(256, 512)
        self.assertFalse(getattr(layer, "block128_fnuz", False))
        self.assertEqual(tuple(layer.weight_scale_inv.shape), (8, 16))

    def test_triton_block32_baseline(self):
        # The previous MXFP8 path (--fp8-gemm-backend triton): 1x32 UE8M0 act quant
        # and the tuned Triton GEMM (split-K at small M) on FNUZ bytes, scale x2.
        from sglang.kernels.ops.quantization.fp8_kernel import (
            fp8_max,
            sglang_per_token_group_quant_fp8,
        )
        from sglang.srt.layers.quantization.fp8_utils import (
            triton_w8a8_block_fp8_linear,
        )

        for m, k in ((1, 5120), (33, 576), (300, 288)):
            x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
            xq, xs = sglang_per_token_group_quant_fp8(x, 32, scale_ue8m0=True)
            g = x.float().view(m, k // 32, 32)
            s = g.abs().amax(-1).clamp(min=1e-10) / fp8_max
            s = torch.exp2(torch.ceil(torch.log2(s)))
            q = (g / s[..., None]).clamp(-fp8_max, fp8_max).to(xq.dtype).view(m, k)
            torch.testing.assert_close(xs, s, rtol=0, atol=0)
            torch.testing.assert_close(
                xq.view(torch.uint8), q.view(torch.uint8), rtol=0, atol=0
            )
        n, k = 1792, 5120
        q, scale, exact = _checkpoint_block32(n, k)
        q_fnuz = q.view(torch.uint8).clone()
        q_fnuz[q_fnuz == 0x80] = 0
        for m in (1, 64, 1000):
            x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
            out = triton_w8a8_block_fp8_linear(
                x,
                q_fnuz.view(torch.float8_e4m3fnuz),
                [32, 32],
                scale * 2,
                act_scale_ue8m0=True,
            )
            full = x.double() @ exact.double().T
            rel = float((out.double() - full).norm() / full.norm())
            self.assertLess(rel, 0.05, f"m={m}")


if __name__ == "__main__":
    unittest.main()
