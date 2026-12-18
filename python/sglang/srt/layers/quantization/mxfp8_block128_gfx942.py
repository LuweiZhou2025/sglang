"""gfx942: serve UE8M0 32x32-block FP8 linears (DeepSeek-V4.1) as 128x128 block FP8.

gfx942 (MI300) has no block-scaled MFMA, and its only FP8 is E4M3FNUZ. At load, each
32x32 UE8M0 scale is folded into the FP8 bytes relative to the largest scale of its
128x128 block. With x the E4M3FN element, c its 32x32 code and E the max of the 16
codes in its 128x128 block:

    byte = RNE_fnuz(x * 2^(c - E) / 2),    block scale = 2^(E - 126)  (FP32)

E4M3FN bytes read as FNUZ are worth half, hence the /2 and the 126. The rescale is by
a power of two, so every element that stays in the FNUZ normal range is exact; only
elements pushed below 2^-7 are rounded, by at most 2^-11 * block scale, i.e.
4.4e-6 of the block max. |x| <= 448 and c <= E bound |byte| by 224 < 240, so
nothing overflows. On DeepSeek-V4.1-Flash this changes GEMM outputs by <= 3.9e-6
(relative L2), against ~2.5e-2 for the FP8 activation quantization itself.

The GEMM is the gfx942 FlyDSL a8w8 blockscale kernel (aiter PR #8765, 2x4-LDS pf1)
on a (16, 16)-preshuffled weight, with 1x128 FP32-scale (amax / 240) FNUZ activations.
Its 256x256 tile under-fills the GPU at decode-sized M, which takes aiter's
bpreshuffle blockscale GEMM on the same operands instead. Up to
SGLANG_GFX942_MXFP8_BLOCK128_A16W8_MAX_M rows, aiter's FlyDSL A16W8 GEMM reads the
same weight with the BF16 activations as they are: no activation quantization, and
the weight read at close to the memory bound.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch.nn import Parameter

from sglang.srt.environ import envs
from sglang.srt.utils.device import is_gfx95_supported, is_gfx942_supported

logger = logging.getLogger(__name__)

_BLOCK = 128
_CONVERT_CHUNK_ROWS = 4096


@lru_cache(maxsize=1)
def _flydsl_gemm():
    """(run_gemm_a8w8_blockscale, preshuffled gfx942 kernel name) or None."""
    try:
        from aiter.ops.flydsl.gemm_a8w8_blockscale import run_gemm_a8w8_blockscale
        from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
            kernels_list,
        )
    except ImportError as exc:
        logger.warning("gfx942 FlyDSL blockscale GEMM unavailable: %s", exc)
        return None
    names = [
        k.name
        for k in kernels_list.values()
        if getattr(k, "gfx", None) == "gfx942" and k.preshuffle_b
    ]
    if not names:
        logger.warning("aiter has no gfx942 FlyDSL blockscale kernel (PR #8765)")
        return None
    return run_gemm_a8w8_blockscale, names[0]


@lru_cache(maxsize=1)
def _quant_1x128():
    import aiter
    from aiter.ops.quant import get_hip_quant

    return get_hip_quant(aiter.QuantType.per_1x128), aiter.dtypes.fp8


@lru_cache(maxsize=1)
def _flydsl_min_m() -> int:
    return envs.SGLANG_GFX942_MXFP8_BLOCK128_FLYDSL_MIN_M.get()


@lru_cache(maxsize=1)
def _a16w8_gemm():
    """aiter's FlyDSL A16W8 blockscale GEMM (BF16 activations) or None."""
    try:
        from aiter.ops.flydsl.gemm_a16w8_blockscale import run_gemm_a16w8_blockscale
    except ImportError as exc:
        logger.warning("gfx942 FlyDSL A16W8 blockscale GEMM unavailable: %s", exc)
        return None
    return run_gemm_a16w8_blockscale


@lru_cache(maxsize=1)
def _a16w8_max_m() -> int:
    if _a16w8_gemm() is None:
        return 0
    return envs.SGLANG_GFX942_MXFP8_BLOCK128_A16W8_MAX_M.get()


def use_block128_for_ue8m0_block32(
    weight_block_size: Optional[list], scale_fmt: Optional[str]
) -> bool:
    """Whether a UE8M0 32x32-block FP8 linear is converted to 128x128 blocks."""
    if list(weight_block_size or ()) != [32, 32] or scale_fmt != "ue8m0":
        return False
    if not torch.version.hip or not is_gfx942_supported() or is_gfx95_supported():
        return False
    if not envs.SGLANG_GFX942_MXFP8_BLOCK128.get():
        return False
    from sglang.srt.layers.quantization.fp8_utils import get_fp8_gemm_runner_backend

    # An explicit --fp8-gemm-backend triton keeps the native 32x32 Triton kernel.
    if get_fp8_gemm_runner_backend().is_triton():
        return False
    return _flydsl_gemm() is not None


def convert_ue8m0_block32_to_block128_fnuz(
    weight: torch.Tensor, weight_scale: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """E4M3FN [N, K] + power-of-two FP32 32x32 scales -> FNUZ [N, Kp] + FP32 128x128.

    Kp is K rounded up to 128; the padded columns are zero bytes, and a partial
    128-block takes its scale from the codes that exist.
    """
    if weight.dtype != torch.float8_e4m3fn or weight.dim() != 2:
        raise ValueError(f"expected a 2D float8_e4m3fn weight, got {weight.dtype}")
    n, k = weight.shape
    n32, k32 = -(-n // 32), -(-k // 32)
    if tuple(weight_scale.shape) != (n32, k32):
        raise ValueError(
            f"scale shape {tuple(weight_scale.shape)} does not match 32x32 blocks "
            f"of weight {tuple(weight.shape)}"
        )
    mant, exp = torch.frexp(weight_scale.float())
    if not bool((mant == 0.5).all()):
        raise ValueError("32x32 scales are not powers of two (not UE8M0)")
    code = exp.to(torch.int32) + 126  # value = 2^(code - 127)

    n128, k128 = -(-n // _BLOCK), -(-k // _BLOCK)
    padded = torch.full(
        (n128 * 4, k128 * 4), -(2**30), dtype=torch.int32, device=code.device
    )
    padded[:n32, :k32] = code
    block_e = padded.view(n128, 4, k128, 4).amax(dim=(1, 3))
    if int(block_e.max()) > 253:
        raise ValueError("block scale 2^(E - 126) overflows FP32")
    # 2^(c - E - 1) per 32x32 block: <= 1/2, a power of two.
    e32 = block_e.repeat_interleave(4, 0).repeat_interleave(4, 1)[:n32, :k32]
    factor = torch.exp2((code - e32 - 1).float())

    kp = k128 * _BLOCK
    out = torch.zeros((n, kp), dtype=torch.float8_e4m3fnuz, device=weight.device)
    for r0 in range(0, n, _CONVERT_CHUNK_ROWS):
        r1 = min(n, r0 + _CONVERT_CHUNK_ROWS)
        x = weight[r0:r1].float()
        if bool(torch.isnan(x).any()):
            raise ValueError("E4M3FN weight contains NaN bytes")
        f = factor[r0 // 32 : -(-r1 // 32)]
        f = f.repeat_interleave(32, 0)[: r1 - r0].repeat_interleave(32, 1)[:, :k]
        # torch rounds to nearest even and writes -0 as 0x00, not the FNUZ NaN 0x80.
        out[r0:r1, :k] = (x * f).to(torch.float8_e4m3fnuz)
    scale = torch.exp2((block_e - 126).float()).contiguous()
    return out, scale


def convert_layer_to_block128_fnuz(layer: torch.nn.Module) -> bool:
    """Replace a loaded UE8M0 32x32 layer's weight / scale with the 128x128 form.

    Returns False, leaving the layer untouched, for N % 16 != 0 (the GEMMs' limit).
    """
    from aiter.ops.shuffle import shuffle_weight

    weight = layer.weight.data
    n, k = weight.shape
    if n % 16:
        return False
    qweight, scale = convert_ue8m0_block32_to_block128_fnuz(
        weight, layer.weight_scale_inv.data
    )
    layer.weight = Parameter(shuffle_weight(qweight, (16, 16)), requires_grad=False)
    layer.weight_scale_inv = Parameter(scale, requires_grad=False)
    layer.block128_fnuz_k_pad = qweight.shape[1] - k
    layer.block128_fnuz = True
    layer._derived_weight_cache_error = (
        "Online weight updates are not supported for UE8M0 32x32 FP8 weights "
        "converted to 128x128 blocks on gfx942."
    )
    _log_conversion(n, k, qweight.shape[1])
    return True


@lru_cache(maxsize=None)
def _log_conversion(n: int, k: int, kp: int) -> None:
    logger.info(
        "gfx942: UE8M0 32x32 FP8 linear N=%d K=%d -> 128x128 FNUZ blocks%s "
        "(FlyDSL blockscale GEMM; A16W8 up to M=%d)",
        n,
        k,
        f", K padded to {kp}" if kp != k else "",
        _a16w8_max_m(),
    )


def block128_fnuz_linear(
    layer: torch.nn.Module,
    x,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    run_gemm, kernel_name = _flydsl_gemm()
    weight, w_scale = layer.weight, layer.weight_scale_inv
    n = weight.shape[0]
    if isinstance(x, tuple):
        # An (fp8, scale) pair from a fused producer carries that producer's
        # groups, not the 1x128 FP32 groups this GEMM reads.
        raise NotImplementedError(
            "pre-quantized activations are not supported by the gfx942 "
            "128x128 block-FP8 linear"
        )
    x2d = x.reshape(-1, x.shape[-1]).contiguous()
    m = x2d.shape[0]
    out_shape = (*x.shape[:-1], n)
    if m == 0:
        return x.new_empty(out_shape)
    if (
        m <= _a16w8_max_m()
        and x2d.dtype == torch.bfloat16
        and getattr(layer, "block128_fnuz_a16w8", True)
    ):
        try:
            out = _a16w8_gemm()(x2d, weight, w_scale)
        except ValueError as exc:
            # Raised before any launch: this shape has no A16W8 configuration.
            logger.warning("A16W8 GEMM skipped for N=%d K=%d: %s", n, x2d.shape[1], exc)
            layer.block128_fnuz_a16w8 = False
        else:
            if bias is not None:
                out += bias
            return out.view(out_shape)
    k_pad = layer.block128_fnuz_k_pad
    if k_pad:
        x2d = F.pad(x2d, (0, k_pad))
    kp = x2d.shape[1]
    quant, fp8_dtype = _quant_1x128()
    q, x_scale = quant(x2d, quant_dtype=fp8_dtype, transpose_scale=True)
    # transpose_scale=True writes the scales as [K/128, M] bytes.
    x_scale = x_scale.view(-1).view(kp // _BLOCK, m)
    out_dtype = (
        x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    )
    # The pf1 kernel is ~2x slower than CK with fewer than 4 K blocks (e.g. the
    # TP8 shared-expert down projection, K = 288 -> 384).
    if m < _flydsl_min_m() or kp < 4 * _BLOCK:
        from aiter import gemm_a8w8_blockscale_bpreshuffle

        out = gemm_a8w8_blockscale_bpreshuffle(
            q, weight, x_scale.t(), w_scale, dtype=out_dtype
        )
    else:
        out = torch.empty((m, n), dtype=out_dtype, device=x.device)
        run_gemm(q, weight, x_scale, w_scale, out, kernel_name, preshuffle_b=True)
    if bias is not None:
        out += bias
    return out.view(out_shape)
