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

The GEMM is aiter's gemm_a16w8_blockscale_bpreshuffle on a (16, 16)-preshuffled
weight, which picks the kernel by M: up to AITER_A16W8_BLOCKSCALE_MAX_M rows
(default 64) its FlyDSL A16W8 GEMM reads the BF16 activations as they are, with no
activation quantization; larger M quantizes them to 1x128 FP32-scale (amax / 240)
FNUZ groups for aiter's bpreshuffle blockscale GEMM, whose tuned CSV picks the
kernel (CK or ASM, the FlyDSL 2x4-LDS pf1 kernel of aiter PR #8765 at prefill M).
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Optional, Tuple

import torch
from torch.nn import Parameter

from sglang.srt.environ import envs
from sglang.srt.utils.device import is_gfx95_supported, is_gfx942_supported

logger = logging.getLogger(__name__)

_BLOCK = 128
_CONVERT_CHUNK_ROWS = 4096


@lru_cache(maxsize=1)
def _gemm():
    """aiter's gemm_a16w8_blockscale_bpreshuffle, or None."""
    try:
        from aiter import gemm_a16w8_blockscale_bpreshuffle
    except ImportError as exc:
        logger.warning("aiter gemm_a16w8_blockscale_bpreshuffle unavailable: %s", exc)
        return None
    return gemm_a16w8_blockscale_bpreshuffle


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
    return _gemm() is not None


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
        "(aiter gemm_a16w8_blockscale_bpreshuffle)",
        n,
        k,
        f", K padded to {kp}" if kp != k else "",
    )


def block128_fnuz_linear(
    layer: torch.nn.Module,
    x,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if isinstance(x, tuple):
        # An (fp8, scale) pair from a fused producer carries that producer's
        # groups, not the 1x128 FP32 groups this GEMM reads.
        raise NotImplementedError(
            "pre-quantized activations are not supported by the gfx942 "
            "128x128 block-FP8 linear"
        )
    out_dtype = (
        x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    )
    out = _gemm()(
        x.reshape(-1, x.shape[-1]), layer.weight, layer.weight_scale_inv, out_dtype
    )
    if bias is not None:
        out += bias
    return out.view(*x.shape[:-1], out.shape[1])
