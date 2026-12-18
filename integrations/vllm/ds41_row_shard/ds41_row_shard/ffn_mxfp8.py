"""Phase 2C: Opt-in fused MXFP8 FFN all-gather and pre-quantized W4A8 MoE.

When ``DS41_ROW_SHARD_FFN_MXFP8=1`` and the installed ``b12x`` provides the
Phase 2C pre-quantized MXFP8 W4A8 MoE extensions (``ds41-moe-mxfp8``), encoder
layers ``0..boundary - 1`` quantize their owned BF16 FFN rows locally, pack
MXFP8 values, UE8M0 scales, and compact ``RouteRecord`` entries into a single
``[q, (hidden + hidden // 32 + 8 * top_k) // 2]`` BF16-equivalent payload
(``[q, 2664]`` for DeepSeek-V4.1 ``hidden=5120, top_k=6``), all-gather it once,
and dispatch the unpacked pre-quantized activations directly into ``B12xExperts``
and shared experts without a full-row BF16 FFN all-gather or redundant input
quantization pass.

When the flag is unset/``0`` or the installed ``b12x`` lacks these extensions
(for example on unmodified ``sha256:f625053225d4``), every hook leaves the
Phase 1 BF16 FFN all-gather path untouched.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import logging
import weakref
from bisect import bisect_left
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch

from .core import STATE

_LOG = logging.getLogger("vllm.ds41_row_shard")
_FP8_E4M3_MAX = 448.0
_UE8M0_BIAS = 127
_ROUTE_PACK_BYTES = 16
_TRITON_KERNELS: tuple[Any, Any] | None = None


@dataclass(frozen=True)
class B12xFFNCapabilities:
    """Runtime capabilities probed on the installed ``b12x`` package."""

    prequant_moe: bool = False
    dense_mxfp8_rows: bool = False
    k_alignment_64: bool = False
    swiglu_quantize_rows: bool = False
    prequant_blockscaled_linear: bool = False
    quantize_rows_cute: bool = False

    @property
    def available(self) -> bool:
        """Whether pre-quantized MXFP8 FFN MoE dispatch is supported."""
        return self.prequant_moe


def _has_param(obj: Any, name: str) -> bool:
    if obj is None:
        return False
    try:
        params = inspect.signature(obj).parameters
    except (TypeError, ValueError):
        return False
    return name in params


def _accepts_kwarg(obj: Any, name: str) -> bool:
    if obj is None:
        return False
    try:
        params = inspect.signature(obj).parameters
    except (TypeError, ValueError):
        return False
    if name in params:
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def probe_b12x_ffn_capabilities() -> B12xFFNCapabilities:
    """Probe installed ``b12x`` for Phase 2C pre-quantized MoE and MXFP8 APIs."""
    prequant_moe = False
    try:
        fused_moe = importlib.import_module("b12x.moe.fused_moe")
    except Exception:
        fused_moe = None

    if fused_moe is not None:
        exec_cap = getattr(fused_moe, "ExecutionCapacity", None)
        has_input_format = _has_param(exec_cap, "input_format")
        if has_input_format:
            impl_mod = getattr(fused_moe, "_impl", None)
            if impl_mod is None:
                try:
                    impl_mod = importlib.import_module("b12x.moe.fused_moe._impl")
                except Exception:
                    impl_mod = None
            if impl_mod is not None:
                scratch_caps = getattr(impl_mod, "TPMoEScratchCaps", None)
                scratch_plan = getattr(impl_mod, "TPMoEScratchPlan", None)
                bind_method = getattr(scratch_plan, "bind", None)
                prequant_moe = _has_param(
                    scratch_caps, "prequantized_input"
                ) and _has_param(bind_method, "a_scales")
            else:
                bind_fn = getattr(fused_moe, "bind", None)
                prequant_moe = callable(bind_fn) and _accepts_kwarg(bind_fn, "a_scales")

    dense_mxfp8_rows = False
    k_alignment_64 = False
    swiglu_quantize_rows = False
    try:
        mxfp8 = importlib.import_module("b12x.quantization.mxfp8")
    except Exception:
        mxfp8 = None

    if mxfp8 is not None:
        shapes_fn = getattr(mxfp8, "dense_rows_storage_shapes", None)
        bases_fn = getattr(mxfp8, "dense_rows_from_bases", None)
        scale_view_fn = getattr(mxfp8, "dense_scale_view_from_storage", None)
        dense_mxfp8_rows = (
            callable(shapes_fn) and callable(bases_fn) and callable(scale_view_fn)
        )
        if callable(shapes_fn) and _has_param(shapes_fn, "k_alignment"):
            try:
                shapes_fn(128, 64, k_alignment=64)
                k_alignment_64 = True
            except Exception:
                k_alignment_64 = False
        swiglu_quantize_rows = callable(getattr(mxfp8, "swiglu_quantize_rows", None))

    prequant_blockscaled_linear = False
    try:
        blockscaled = importlib.import_module("b12x.gemm.blockscaled._linear")
    except Exception:
        try:
            blockscaled = importlib.import_module("b12x.gemm.blockscaled")
        except Exception:
            blockscaled = None
    if blockscaled is not None:
        mxfp8_linear = getattr(blockscaled, "mxfp8_linear", None)
        pack_fn = getattr(blockscaled, "pack_mxfp8_linear_weight", None)
        prequant_blockscaled_linear = callable(mxfp8_linear) and (
            pack_fn is None or _has_param(pack_fn, "k_alignment")
        )

    quantize_rows_cute = False
    try:
        mxfp8_rows = importlib.import_module("b12x._lib.quant.mxfp8_rows")
    except Exception:
        mxfp8_rows = None
    if mxfp8_rows is not None:
        quantize_rows_cute = callable(
            getattr(mxfp8_rows, "quantize_mxfp8_rows_cute", None)
        )

    return B12xFFNCapabilities(
        prequant_moe=prequant_moe,
        dense_mxfp8_rows=dense_mxfp8_rows,
        k_alignment_64=k_alignment_64,
        swiglu_quantize_rows=swiglu_quantize_rows,
        prequant_blockscaled_linear=prequant_blockscaled_linear,
        quantize_rows_cute=quantize_rows_cute,
    )


class _FFNScratch:
    """Per-forward-pass reusable FFN tensor scratch keyed by role."""

    def __init__(self) -> None:
        self.buffers: dict[str, torch.Tensor] = {}

    def borrow(
        self,
        slot: str,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: Any,
    ) -> torch.Tensor:
        buf = self.buffers.get(slot)
        if (
            buf is None
            or tuple(buf.shape) != tuple(shape)
            or buf.dtype != dtype
            or buf.device != device
        ):
            buf = torch.empty(shape, dtype=dtype, device=device)
            self.buffers[slot] = buf
        return buf


def _get_ffn_scratch(own: Any) -> _FFNScratch | None:
    if own is None:
        return None
    scratch = getattr(own, "_ffn_scratch", None)
    if scratch is None:
        scratch = _FFNScratch()
        try:
            own._ffn_scratch = scratch
        except Exception:
            return None
    return scratch


def _borrow_slot(
    scratch: _FFNScratch | None,
    slot: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: Any,
) -> torch.Tensor:
    if scratch is None:
        return torch.empty(shape, dtype=dtype, device=device)
    return scratch.borrow(slot, shape, dtype, device)


def _get_ffn_caps(
    own: Any, caps: B12xFFNCapabilities | None
) -> B12xFFNCapabilities:
    """Resolve and cache ``B12xFFNCapabilities`` once per forward ``own``."""
    if caps is not None:
        return caps
    cached = getattr(own, "_ffn_mxfp8_caps", None) if own is not None else None
    if cached is not None:
        return cached
    cached = probe_b12x_ffn_capabilities()
    if own is not None:
        try:
            own._ffn_mxfp8_caps = cached
        except Exception:
            pass
    return cached


@dataclass(frozen=True)
class RouteRecord:
    """Row-interleaved expert IDs (int32) and FP32 route-weight bits (int32)."""

    words: torch.Tensor

    @classmethod
    def _validate_geometry(cls, rows: int, top_k: int) -> None:
        if (
            type(rows) is not int
            or type(top_k) is not int
            or rows <= 0
            or top_k <= 0
            or (8 * top_k) % _ROUTE_PACK_BYTES != 0
        ):
            raise ValueError(
                "RouteRecord requires positive rows and 16-byte aligned route width"
            )

    @classmethod
    def empty(cls, rows: int, top_k: int, device: Any) -> RouteRecord:
        cls._validate_geometry(rows, top_k)
        return cls(torch.empty((rows, 2 * top_k), dtype=torch.int32, device=device))

    @property
    def top_k(self) -> int:
        return int(self.words.shape[1]) // 2

    @property
    def packed(self) -> torch.Tensor:
        return self.words.view(torch.bfloat16)

    def write(self, ids: torch.Tensor, weights: torch.Tensor) -> None:
        self.words[:, : self.top_k].copy_(ids.to(torch.int32))
        self.words[:, self.top_k :].copy_(weights.contiguous().view(torch.int32))

    def read(self, ids: torch.Tensor, weights: torch.Tensor) -> None:
        ids.copy_(self.words[:, : self.top_k])
        weights.copy_(self.words[:, self.top_k :].contiguous().view(torch.float32))


def packed_ffn_bf16_cols(hidden: int, top_k: int) -> int:
    """Return BF16-equivalent column count of a fused MXFP8 + RouteRecord row.

    For DeepSeek-V4.1 (``hidden=5120, top_k=6``):
    ``(5120 + 5120 // 32 + 8 * 6) // 2 = 2664`` BF16 columns (5,328 bytes,
    16-byte aligned).
    """
    hidden, top_k = int(hidden), int(top_k)
    if hidden <= 0 or hidden % 128 != 0:
        raise ValueError(f"MXFP8 FFN pack requires hidden divisible by 128, got {hidden}")
    if top_k <= 0 or (8 * top_k) % _ROUTE_PACK_BYTES != 0:
        raise ValueError(
            f"MXFP8 FFN pack requires 16-byte aligned RouteRecord (even top_k), got {top_k}"
        )
    return (hidden + hidden // 32 + 8 * top_k) // 2


def pack_mxfp8_scale_mma(scale_rows: torch.Tensor, hidden: int) -> torch.Tensor:
    """Swizzle ``[rows, hidden // 32]`` UE8M0 scales into physical MMA tile layout.

    Trailing padded rows (when ``rows`` is not divisible by 128) receive
    neutral UE8M0 unit scales (``127``). Output shape is
    ``(1, ceil(rows / 128), hidden // 128, 32, 4, 4)`` with dtype ``uint8``.
    """
    hidden = int(hidden)
    if (
        scale_rows.ndim != 2
        or int(scale_rows.shape[1]) != hidden // 32
        or hidden % 128 != 0
    ):
        raise ValueError(
            "pack_mxfp8_scale_mma requires [rows, hidden // 32] with hidden % 128 == 0"
        )
    rows = int(scale_rows.shape[0])
    padded_rows = ((rows + 127) // 128) * 128
    if padded_rows != rows:
        padded = torch.full(
            (padded_rows, scale_rows.shape[1]),
            _UE8M0_BIAS,
            dtype=scale_rows.dtype,
            device=scale_rows.device,
        )
        padded[:rows].copy_(scale_rows)
        scale_rows = padded
    m_tiles, k_tiles = padded_rows // 128, hidden // 128
    return (
        scale_rows.contiguous()
        .view(m_tiles, 4, 32, k_tiles, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(1, m_tiles, k_tiles, 32, 4, 4)
    )


def scale_mma_view(scale_mma_base: torch.Tensor) -> torch.Tensor:
    """Return canonical ``(32, 4, m_tiles, 4, k_tiles, 1)`` UE8M0 MMA view."""
    if scale_mma_base.ndim != 6:
        raise ValueError(
            f"physical MMA scale base must be 6D, got shape={tuple(scale_mma_base.shape)}"
        )
    if scale_mma_base.dtype == torch.uint8:
        base = scale_mma_base.view(torch.float8_e8m0fnu)
    elif scale_mma_base.dtype == torch.float8_e8m0fnu:
        base = scale_mma_base
    else:
        raise ValueError(f"unsupported MMA scale dtype {scale_mma_base.dtype}")
    return base.permute(3, 4, 1, 5, 2, 0)


def quantize_mxfp8_rows_ref(
    source: torch.Tensor,
    *,
    min_amax: float = 0.0,
    need_scale_mma: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Reference MXFP8 E4M3 + UE8M0 row quantizer matching b12x CuTe math."""
    if source.ndim != 2 or not source.is_contiguous():
        raise ValueError("MXFP8 row quantizer requires contiguous [M, K] input")
    rows, hidden = int(source.shape[0]), int(source.shape[1])
    if hidden <= 0 or hidden % 128 != 0:
        raise ValueError(f"MXFP8 row quantizer requires K divisible by 128, got {hidden}")
    groups = hidden // 32
    x_f32 = source.to(torch.float32).view(rows, groups, 32)
    max_abs = x_f32.abs().amax(dim=-1)
    if min_amax > 0.0:
        floor = torch.full_like(max_abs, float(min_amax))
        max_abs = torch.maximum(max_abs, floor)
    nonzero = max_abs > 0.0
    safe_ratio = torch.where(nonzero, max_abs / _FP8_E4M3_MAX, torch.ones_like(max_abs))
    exp = torch.ceil(torch.log2(safe_ratio)).clamp(-127.0, 127.0)
    scale_byte = torch.where(
        nonzero,
        (exp + float(_UE8M0_BIAS)).to(torch.int32),
        torch.full_like(exp, _UE8M0_BIAS, dtype=torch.int32),
    ).to(torch.uint8)
    inv_scale = torch.where(nonzero, torch.exp2(-exp), torch.ones_like(exp))
    vals = (
        (x_f32 * inv_scale.unsqueeze(-1))
        .to(torch.float8_e4m3fn)
        .view(rows, hidden)
        .contiguous()
    )
    scale_rows_2d = scale_byte.contiguous()
    scale_rows = scale_rows_2d.view(1, rows, groups)
    scale_mma = pack_mxfp8_scale_mma(scale_rows_2d, hidden) if need_scale_mma else None
    return vals, scale_rows, scale_mma


def dequantize_mxfp8_rows(
    values: torch.Tensor,
    scale_rows: torch.Tensor,
) -> torch.Tensor:
    """Dequantize MXFP8 ``(values, scale_rows)`` back to FP32 for verification."""
    rows, hidden = int(values.shape[0]), int(values.shape[1])
    groups = hidden // 32
    s_u8 = (
        scale_rows.view(torch.uint8)
        if scale_rows.dtype == torch.float8_e8m0fnu
        else scale_rows
    )
    scales = torch.exp2(s_u8.reshape(rows, groups).to(torch.float32) - float(_UE8M0_BIAS))
    return (
        values.to(torch.float32).view(rows, groups, 32) * scales.unsqueeze(-1)
    ).view(rows, hidden)


def quantize_owned_ffn_rows(
    source: torch.Tensor,
    *,
    expected_m: int | None = None,
    mxfp8_plan: Any = None,
    need_scale_mma: bool = True,
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    scratch: _FFNScratch | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Quantize owned BF16 rows into MXFP8 values, compact scales, and optional MMA scales."""
    src = source if source.is_contiguous() else source.contiguous()
    rows, hidden = int(src.shape[0]), int(src.shape[1])
    if not src.is_cuda or rows == 0:
        return quantize_mxfp8_rows_ref(src, need_scale_mma=need_scale_mma)
    quantize_mxfp8_rows_cute = None
    if mxfp8_plan is None:
        try:
            from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute
        except Exception:
            return quantize_mxfp8_rows_ref(src, need_scale_mma=need_scale_mma)
    if out is not None:
        vals, srows, smma = out
    else:
        m_tiles = (rows + 127) // 128
        k_tiles = (hidden // 32 + 3) // 4
        vals = _borrow_slot(
            scratch, "local_vals", (rows, hidden), torch.float8_e4m3fn, src.device
        )
        srows = _borrow_slot(
            scratch, "local_srows", (1, rows, hidden // 32), torch.uint8, src.device
        )
        smma = _borrow_slot(
            scratch,
            "local_smma",
            (1, m_tiles, k_tiles, 32, 4, 4),
            torch.uint8,
            src.device,
        )
    if mxfp8_plan is not None:
        from b12x.quantization import mxfp8

        mxfp8.quantize_rows(src, vals, srows, smma.view(-1), plan=mxfp8_plan)
    else:
        quantize_mxfp8_rows_cute(
            src,
            vals,
            srows,
            smma.view(-1),
            value_order="linear",
            expected_m=rows if expected_m is None else int(expected_m),
            min_amax=0.0,
        )
    return vals, srows, smma if need_scale_mma else None


def _get_triton_kernels():
    global _TRITON_KERNELS
    if _TRITON_KERNELS is not None:
        return _TRITON_KERNELS
    try:
        import triton
        import triton.language as tl
    except Exception:
        return None

    @triton.jit
    def _pack_ffn_shard_kernel(
        VALS,
        SROWS,
        IDS,
        WEIGHTS,
        OUT,
        V_I32: tl.constexpr,
        S_I32: tl.constexpr,
        K: tl.constexpr,
        TOTAL_I32: tl.constexpr,
        S_POW2: tl.constexpr,
        K_POW2: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        out_row = OUT + row * TOTAL_I32
        val_row = VALS + row * V_I32
        for off in tl.static_range(0, V_I32, 256):
            idx = off + tl.arange(0, 256)
            mask = idx < V_I32
            tl.store(out_row + idx, tl.load(val_row + idx, mask=mask), mask=mask)
        s_idx = tl.arange(0, S_POW2)
        s_mask = s_idx < S_I32
        tl.store(
            out_row + V_I32 + s_idx,
            tl.load(SROWS + row * S_I32 + s_idx, mask=s_mask),
            mask=s_mask,
        )
        k_idx = tl.arange(0, K_POW2)
        k_mask = k_idx < K
        tl.store(
            out_row + V_I32 + S_I32 + k_idx,
            tl.load(IDS + row * K + k_idx, mask=k_mask),
            mask=k_mask,
        )
        tl.store(
            out_row + V_I32 + S_I32 + K + k_idx,
            tl.load(WEIGHTS + row * K + k_idx, mask=k_mask),
            mask=k_mask,
        )

    @triton.jit
    def _unpack_ffn_gathered_kernel(
        PACKED,
        VALS,
        SROWS,
        SMMA,
        IDS,
        WEIGHTS,
        V_I32: tl.constexpr,
        S_I32: tl.constexpr,
        K: tl.constexpr,
        TOTAL_I32: tl.constexpr,
        S_POW2: tl.constexpr,
        K_POW2: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        in_row = PACKED + row * TOTAL_I32
        val_row = VALS + row * V_I32
        for off in tl.static_range(0, V_I32, 256):
            idx = off + tl.arange(0, 256)
            mask = idx < V_I32
            tl.store(val_row + idx, tl.load(in_row + idx, mask=mask), mask=mask)
        s_idx = tl.arange(0, S_POW2)
        s_mask = s_idx < S_I32
        s_val = tl.load(in_row + V_I32 + s_idx, mask=s_mask)
        tl.store(SROWS + row * S_I32 + s_idx, s_val, mask=s_mask)
        m_tile = row >> 7
        rem = row & 127
        r_outer = rem >> 5
        r_inner = rem & 31
        smma_off = ((m_tile * S_I32 + s_idx.to(tl.int64)) * 32 + r_inner) * 4 + r_outer
        tl.store(SMMA + smma_off, s_val, mask=s_mask)
        k_idx = tl.arange(0, K_POW2)
        k_mask = k_idx < K
        tl.store(
            IDS + row * K + k_idx,
            tl.load(in_row + V_I32 + S_I32 + k_idx, mask=k_mask),
            mask=k_mask,
        )
        tl.store(
            WEIGHTS + row * K + k_idx,
            tl.load(in_row + V_I32 + S_I32 + K + k_idx, mask=k_mask),
            mask=k_mask,
        )

    _TRITON_KERNELS = (triton, _pack_ffn_shard_kernel, _unpack_ffn_gathered_kernel)
    return _TRITON_KERNELS


def pack_ffn_shard(
    local_vals: torch.Tensor,
    local_srows: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    scratch: _FFNScratch | None = None,
) -> torch.Tensor:
    """Pack MXFP8 values, UE8M0 row scales, and routes into contiguous BF16 rows."""
    if local_vals.ndim != 2 or local_vals.dtype != torch.float8_e4m3fn:
        raise ValueError("local_vals must be 2D float8_e4m3fn")
    rows, hidden = int(local_vals.shape[0]), int(local_vals.shape[1])
    top_k = int(route_ids.shape[1])
    expected_cols = packed_ffn_bf16_cols(hidden, top_k)
    if route_ids.shape != (rows, top_k) or route_weights.shape != (rows, top_k):
        raise ValueError("route_ids and route_weights must match [rows, top_k]")
    if route_weights.dtype != torch.float32:
        raise RuntimeError("fused FFN MXFP8 routing requires FP32 weights")

    vals_u8 = local_vals.contiguous().view(torch.uint8).view(rows, hidden)
    srows_u8 = (
        local_srows.contiguous()
        .view(torch.uint8)
        .view(rows, hidden // 32)
    )
    ids_i32 = route_ids.to(torch.int32).contiguous()
    weights_i32 = route_weights.contiguous().view(torch.int32)

    kernels = _get_triton_kernels() if (local_vals.is_cuda and rows > 0) else None
    if kernels is None:
        packed_out = torch.cat(
            (
                vals_u8.view(torch.bfloat16),
                srows_u8.view(torch.bfloat16),
                ids_i32.view(torch.bfloat16),
                weights_i32.view(torch.bfloat16),
            ),
            dim=1,
        ).contiguous()
        assert packed_out.shape == (rows, expected_cols)
        return packed_out

    triton, pack_kernel, _ = kernels
    v_i32 = hidden // 4
    s_i32 = hidden // 128
    total_i32 = v_i32 + s_i32 + 2 * top_k
    if out is None:
        out = _borrow_slot(
            scratch,
            "packed_local",
            (rows, expected_cols),
            torch.bfloat16,
            local_vals.device,
        )
    elif (
        out.shape != (rows, expected_cols)
        or out.dtype != torch.bfloat16
        or out.device != local_vals.device
        or not out.is_contiguous()
    ):
        raise ValueError("pack_ffn_shard out buffer has incompatible shape/dtype/device")
    pack_kernel[(rows,)](
        vals_u8.view(torch.int32),
        srows_u8.view(torch.int32),
        ids_i32,
        weights_i32,
        out.view(torch.int32),
        v_i32,
        s_i32,
        top_k,
        total_i32,
        triton.next_power_of_2(s_i32),
        triton.next_power_of_2(top_k),
        num_warps=4,
    )
    return out


def unpack_ffn_gathered(
    packed_full: torch.Tensor,
    *,
    hidden: int,
    top_k: int,
    scratch: _FFNScratch | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack gathered BF16 rows into MXFP8 values, row/MMA scales, and routes."""
    if packed_full.ndim != 2 or packed_full.dtype != torch.bfloat16:
        raise ValueError("packed_full must be 2D bfloat16")
    rows = int(packed_full.shape[0])
    expected_cols = packed_ffn_bf16_cols(hidden, top_k)
    if int(packed_full.shape[1]) != expected_cols:
        raise ValueError(
            f"packed_full expected {expected_cols} BF16 cols for hidden={hidden}, "
            f"top_k={top_k}; got {int(packed_full.shape[1])}"
        )
    packed = packed_full if packed_full.is_contiguous() else packed_full.contiguous()
    m_tiles = (rows + 127) // 128
    s_i32 = hidden // 128
    kernels = _get_triton_kernels() if (packed.is_cuda and rows > 0) else None
    if kernels is None:
        vals_bf16_cols = hidden // 2
        scale_bf16_cols = hidden // 64
        full_vals = (
            packed[:, :vals_bf16_cols]
            .contiguous()
            .view(torch.uint8)
            .view(torch.float8_e4m3fn)
        )
        full_srows_2d = (
            packed[:, vals_bf16_cols : vals_bf16_cols + scale_bf16_cols]
            .contiguous()
            .view(torch.uint8)
        )
        full_srows = full_srows_2d.view(1, rows, hidden // 32)
        full_smma = pack_mxfp8_scale_mma(full_srows_2d, hidden)
        route_words = (
            packed[:, vals_bf16_cols + scale_bf16_cols :]
            .contiguous()
            .view(torch.int32)
        )
        route_ids = route_words[:, :top_k].contiguous()
        route_weights = route_words[:, top_k:].contiguous().view(torch.float32)
        return full_vals, full_srows, full_smma, route_ids, route_weights

    triton, _, unpack_kernel = kernels
    dev = packed.device
    v_i32 = hidden // 4
    total_i32 = v_i32 + s_i32 + 2 * top_k
    full_vals = _borrow_slot(
        scratch, "full_vals", (rows, hidden), torch.float8_e4m3fn, dev
    )
    full_srows = _borrow_slot(
        scratch, "full_srows", (1, rows, hidden // 32), torch.uint8, dev
    )
    full_smma = _borrow_slot(
        scratch, "full_smma", (1, m_tiles, s_i32, 32, 4, 4), torch.uint8, dev
    )
    if rows % 128 != 0:
        full_smma.fill_(_UE8M0_BIAS)
    route_ids = _borrow_slot(scratch, "route_ids", (rows, top_k), torch.int32, dev)
    route_weights = _borrow_slot(
        scratch, "route_weights", (rows, top_k), torch.float32, dev
    )
    unpack_kernel[(rows,)](
        packed.view(torch.int32),
        full_vals.view(torch.uint8).view(rows, hidden).view(torch.int32),
        full_srows.view(rows, hidden // 32).view(torch.int32),
        full_smma.view(-1).view(torch.int32),
        route_ids,
        route_weights.view(torch.int32),
        v_i32,
        s_i32,
        top_k,
        total_i32,
        triton.next_power_of_2(s_i32),
        triton.next_power_of_2(top_k),
        num_warps=4,
    )
    return full_vals, full_srows, full_smma, route_ids, route_weights


@dataclass(frozen=True)
class PreQuantFFNState:
    """Unpacked full-batch MXFP8 FFN activations and routes for one layer."""

    values: torch.Tensor
    scale_rows: torch.Tensor
    scale_mma: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    output_dtype: torch.dtype


def _get_fused_experts_backend(runner: Any) -> Any | None:
    routed = getattr(runner, "routed_experts", None)
    qm = getattr(routed, "quant_method", None)
    kernel = getattr(qm, "moe_kernel", None)
    return getattr(kernel, "fused_experts", None)


def _linear_supports_prequant(linear: Any) -> bool:
    if linear is None:
        return False
    if callable(getattr(linear, "apply_prequantized", None)):
        return True
    return (
        getattr(linear, "b12x_weight", None) is not None
        and getattr(linear, "b12x_plans", None) is not None
        and getattr(linear, "b12x_capacities", None) is not None
    )


def can_run_prequant_ffn(ffn: Any, x_owned: torch.Tensor, own: Any) -> bool:
    """Whether ``ffn`` can consume a fused MXFP8 + RouteRecord all-gather."""
    if not getattr(own, "ffn_mxfp8", False):
        return False
    if getattr(ffn, "use_mega_moe", False):
        return False
    if x_owned.ndim != 2 or x_owned.dtype != torch.bfloat16:
        return False
    hidden = int(x_owned.shape[1])
    if hidden <= 0 or hidden % 128 != 0:
        return False
    runner = getattr(ffn, "experts", None)
    if runner is None:
        return False
    if (
        getattr(runner, "gate", None) is None
        or getattr(runner, "router", None) is None
        or getattr(runner, "is_monolithic", True)
        or getattr(runner, "do_naive_dispatch_combine", False)
        or getattr(getattr(runner, "moe_config", None), "pcp_size", 1) != 1
        or getattr(runner, "routed_input_transform", None) is not None
        or getattr(runner, "routed_output_transform", None) is not None
    ):
        return False
    top_k = getattr(getattr(runner, "moe_config", None), "experts_per_token", None)
    if top_k is not None and (8 * int(top_k)) % _ROUTE_PACK_BYTES != 0:
        return False

    backend = _get_fused_experts_backend(runner)
    if backend is None:
        return False
    has_prequant_backend = (
        getattr(backend, "_quant_mode", None) == "w4a8_mx"
        and getattr(backend, "_ds41_prequant_plan", None) is not None
    ) or callable(getattr(backend, "apply_prequantized", None))
    if not has_prequant_backend:
        return False
    plan_key = getattr(backend, "_ds41_prequant_plan_key", None)
    if plan_key is not None and own.geometry.rows > int(plan_key[0]):
        return False

    shared_mlp = getattr(ffn, "shared_experts", None)
    if shared_mlp is not None:
        gate_up = getattr(shared_mlp, "gate_up_proj", None)
        if not _linear_supports_prequant(gate_up):
            return False
    return True


def _resolve_block_fp8_plan(linear: Any, rows: int) -> Any:
    capacities = linear.b12x_capacities
    index = bisect_left(capacities, rows)
    if index == len(capacities):
        raise ValueError(
            f"prequantized block-FP8 linear rows={rows} exceed capacity {capacities[-1]}"
        )
    return linear.b12x_plans[index]


def run_prequant_block_fp8_linear(
    linear: Any,
    values: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma_base: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    scratch: _FFNScratch | None = None,
    slot_prefix: str = "block_fp8",
) -> torch.Tensor:
    """Run a ``B12xFP8LinearMethod`` linear directly on pre-quantized MXFP8 rows."""
    apply_prequant = getattr(linear, "apply_prequantized", None)
    if callable(apply_prequant):
        return apply_prequant(values, scale_rows, scale_mma_base, out_dtype=out_dtype)

    from b12x.preparation.types import require_prepared

    rows = int(values.shape[0])
    plan = _resolve_block_fp8_plan(linear, rows)
    state = require_prepared(plan, "gemm.block_fp8_linear", values.device)
    packed_weight = linear.b12x_weight
    weight = packed_weight.weight
    physical_k = int(weight.values.shape[1])
    out_features = int(packed_weight.out_features)
    if int(values.shape[1]) != physical_k:
        raise ValueError(
            f"prequantized linear K={int(values.shape[1])} differs from weight K={physical_k}"
        )
    output = _borrow_slot(
        scratch,
        f"{slot_prefix}_out",
        (rows, out_features, 1),
        out_dtype,
        values.device,
    )
    workspace = None
    ws_bytes = int(getattr(getattr(state, "scratch", None), "workspace_nbytes", 0) or 0)
    if ws_bytes > 0:
        workspace = _borrow_slot(
            scratch,
            f"{slot_prefix}_ws",
            (ws_bytes // 4,),
            torch.float32,
            values.device,
        )
    state.dense.run(
        (values.view(rows, physical_k, 1), scale_mma_view(scale_mma_base)),
        (weight.values.view(out_features, physical_k, 1), weight.scale_mma),
        out=output,
        split_k_workspace=workspace,
    )
    return output[:, :, 0]


def _extract_swiglu_limit(act_fn: Any) -> float | None:
    if act_fn is None:
        return None
    name = type(act_fn).__name__
    if name == "SiluAndMul":
        return float("inf")
    if name == "SiluAndMulWithClamp":
        limit = getattr(act_fn, "limit", getattr(act_fn, "swiglu_limit", None))
        return None if limit is None else float(limit)
    return None


def _down_proj_physical_k(down_proj: Any) -> int | None:
    packed = getattr(down_proj, "b12x_weight", None)
    if packed is not None and getattr(packed, "weight", None) is not None:
        return int(packed.weight.values.shape[1])
    phys_k = getattr(down_proj, "physical_k", None)
    if phys_k is not None:
        return int(phys_k)
    weight = getattr(down_proj, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.ndim == 2:
        return int(weight.shape[1])
    return None


def run_prequant_shared_experts(
    shared_mlp: Any,
    prequant: PreQuantFFNState,
    own: Any,
    *,
    caps: B12xFFNCapabilities | None = None,
) -> torch.Tensor:
    """Run ``DeepseekV4MLP`` shared experts reusing pre-quantized MXFP8 input."""
    caps = _get_ffn_caps(own, caps)
    scratch = _get_ffn_scratch(own)
    gate_up = run_prequant_block_fp8_linear(
        shared_mlp.gate_up_proj,
        prequant.values,
        prequant.scale_rows,
        prequant.scale_mma,
        out_dtype=prequant.output_dtype,
        scratch=scratch,
        slot_prefix="shared_gate_up",
    )
    own.shared_expert_mxfp8_layers += 1

    act_fn = getattr(shared_mlp, "act_fn", None)
    down_proj = getattr(shared_mlp, "down_proj", None)
    swiglu_limit = _extract_swiglu_limit(act_fn)
    phys_k = _down_proj_physical_k(down_proj)
    width = int(gate_up.shape[1]) // 2
    act_alpha = float(getattr(act_fn, "alpha", 1.0))
    act_beta = float(getattr(act_fn, "beta", 0.0))
    can_fuse_swiglu = (
        caps.swiglu_quantize_rows
        and swiglu_limit is not None
        and act_alpha == 1.0
        and act_beta == 0.0
        and _linear_supports_prequant(down_proj)
        and gate_up.dtype == torch.bfloat16
        and gate_up.is_contiguous()
        and phys_k is not None
        and phys_k >= width
        and phys_k % 32 == 0
        and (phys_k % 128 == 0 or (phys_k % 64 == 0 and caps.k_alignment_64))
    )
    if can_fuse_swiglu:
        mxfp8 = importlib.import_module("b12x.quantization.mxfp8")
        rows = int(gate_up.shape[0])
        k_alignment = 64 if (phys_k % 128 == 64 and caps.k_alignment_64) else 128
        if caps.dense_mxfp8_rows:
            val_shape, srow_shape, smma_shape = mxfp8.dense_rows_storage_shapes(
                rows, phys_k, k_alignment=k_alignment
            )
        else:
            val_shape = (rows, phys_k)
            srow_shape = (1, rows, phys_k // 32)
            smma_shape = (1, (rows + 127) // 128, (phys_k + 127) // 128, 32, 4, 4)
        inter_vals = _borrow_slot(
            scratch,
            "shared_inter_vals",
            val_shape,
            torch.float8_e4m3fn,
            gate_up.device,
        )
        inter_srows = _borrow_slot(
            scratch,
            "shared_inter_srows",
            srow_shape,
            torch.uint8,
            gate_up.device,
        )
        inter_smma = _borrow_slot(
            scratch,
            "shared_inter_smma",
            smma_shape,
            torch.uint8,
            gate_up.device,
        )
        if rows % 128 != 0:
            inter_smma.fill_(_UE8M0_BIAS)
        block_size = getattr(getattr(down_proj, "b12x_weight", None), "block_size", (32, 32))
        min_amax = 1e-4 if tuple(block_size) == (32, 32) else 0.0
        try:
            swiglu_plan = getattr(shared_mlp, "_ds41_swiglu_mxfp8_plan", None)
            if swiglu_plan is not None and getattr(swiglu_plan, "prepared", None) is not None:
                from b12x.preparation.types import require_prepared

                launcher = require_prepared(
                    swiglu_plan, "ds41.swiglu_mxfp8", gate_up.device
                )
                launcher(gate_up, inter_vals, inter_srows, inter_smma)
            else:
                mxfp8.swiglu_quantize_rows(
                    gate_up,
                    inter_vals,
                    inter_srows,
                    inter_smma,
                    limit=swiglu_limit,
                    expected_m=rows,
                    min_amax=min_amax,
                )
        except Exception:
            if not getattr(shared_mlp, "_ds41_swiglu_warned", False):
                shared_mlp._ds41_swiglu_warned = True
                _LOG.warning(
                    "DS41_ROW_SHARD_FFN_MXFP8: swiglu_quantize_rows unavailable for "
                    "rows=%d width=%d physical_k=%d; falling back to act_fn + down_proj",
                    rows,
                    width,
                    phys_k,
                    exc_info=True,
                )
        else:
            own.shared_expert_swiglu_mxfp8_layers += 1
            return run_prequant_block_fp8_linear(
                down_proj,
                inter_vals,
                inter_srows,
                inter_smma,
                out_dtype=prequant.output_dtype,
                scratch=scratch,
                slot_prefix="shared_down",
            )

    act = act_fn(gate_up)
    result = down_proj(act)
    return result[0] if isinstance(result, tuple) else result


def _borrow_moe_scratch(backend: Any, rows: int, hidden: int, top_k: int, device: Any) -> torch.Tensor:
    plan = getattr(backend, "_ds41_prequant_plan", None)
    if plan is not None and hasattr(plan, "scratch_specs"):
        required_nbytes = sum(spec.nbytes for spec in plan.scratch_specs())
    else:
        required_nbytes = max(rows * hidden, 64)
    required_nbytes = max(int(required_nbytes), 16)
    try:
        from vllm.v1.worker.workspace import current_workspace_manager

        (buf,) = current_workspace_manager().get_simultaneous(
            ((required_nbytes,), torch.uint8)
        )
        return buf
    except Exception:
        return torch.empty((required_nbytes,), dtype=torch.uint8, device=device)


def run_prequant_ffn_unreduced(
    ffn: Any,
    x_owned: torch.Tensor,
    input_ids: torch.Tensor | None,
    own: Any,
    *,
    caps: B12xFFNCapabilities | None = None,
) -> torch.Tensor:
    """Run fused MXFP8 FFN all-gather + pre-quantized W4A8 MoE + shared experts."""
    gate = getattr(ffn, "gate", None)
    if getattr(gate, "tid2eid", None) is not None and input_ids is None:
        raise ValueError("DeepSeek V4 hash MoE routing requires input_ids.")
    if getattr(gate, "bias_vl", None) is not None and input_ids is None:
        raise ValueError("DeepSeek V4 vision MoE routing requires input_ids.")

    runner = ffn.experts
    rows_owned, hidden = int(x_owned.shape[0]), int(x_owned.shape[1])
    rows_full = own.geometry.rows
    output_dtype = x_owned.dtype

    # 1. Rank-local gate & expert selection on owned rows.
    logits_out = runner.gate(x_owned)
    router_logits = logits_out[0] if isinstance(logits_out, tuple) else logits_out
    topk_indices_dtype = getattr(
        getattr(runner, "_quant_method", None), "topk_indices_dtype", torch.int32
    )
    topk_weights, topk_ids = runner.router.select_experts(
        hidden_states=x_owned,
        router_logits=router_logits,
        topk_indices_dtype=topk_indices_dtype,
        input_ids=None if input_ids is None else own.local(input_ids),
    )
    if topk_weights.dtype != torch.float32:
        raise RuntimeError("fused FFN MXFP8 routing requires FP32 weights")
    orig_ids_dtype = topk_ids.dtype
    top_k = int(topk_ids.shape[1])

    # 2. Rank-local MXFP8 quantization + compact RouteRecord pack + 1 all-gather.
    caps = _get_ffn_caps(own, caps)
    scratch_pool = _get_ffn_scratch(own)
    backend = _get_fused_experts_backend(runner)
    mxfp8_plan = getattr(backend, "_ds41_mxfp8_quant_plan", None)
    local_vals, local_srows, _ = quantize_owned_ffn_rows(
        x_owned,
        expected_m=rows_owned,
        mxfp8_plan=mxfp8_plan,
        need_scale_mma=False,
        scratch=scratch_pool,
    )
    packed_local = pack_ffn_shard(
        local_vals,
        local_srows,
        topk_ids,
        topk_weights,
        scratch=scratch_pool,
    )
    packed_full = own.all_gather(packed_local)
    own.ffn_mxfp8_gathers += 1

    # 3. Unpack full-batch MXFP8 activations, MMA scales, and routes.
    full_vals, full_srows, full_smma, route_ids_i32, route_weights = unpack_ffn_gathered(
        packed_full,
        hidden=hidden,
        top_k=top_k,
        scratch=scratch_pool,
    )
    route_ids = (
        route_ids_i32
        if orig_ids_dtype == torch.int32
        else route_ids_i32.to(orig_ids_dtype).contiguous()
    )
    prequant = PreQuantFFNState(
        values=full_vals,
        scale_rows=full_srows,
        scale_mma=full_smma,
        topk_ids=route_ids,
        topk_weights=route_weights,
        output_dtype=output_dtype,
    )

    # 4. Dispatch pre-quantized routed experts.
    routed_out = _borrow_slot(
        scratch_pool, "routed_out", (rows_full, hidden), output_dtype, full_vals.device
    )
    routed_layer = runner.routed_experts
    prev_prequant = STATE.prequant_ffn
    STATE.prequant_ffn = prequant
    try:
        apply_prequant = getattr(backend, "apply_prequantized", None)
        if callable(apply_prequant):
            apply_prequant(
                output=routed_out,
                values=full_vals,
                scale_rows=full_srows,
                topk_weights=route_weights,
                topk_ids=route_ids,
            )
        else:
            scratch = _borrow_moe_scratch(
                backend, rows_full, hidden, top_k, full_vals.device
            )
            backend.apply(
                output=routed_out,
                hidden_states=full_vals,
                w1=getattr(routed_layer, "w13_weight", None),
                w2=getattr(routed_layer, "w2_weight", None),
                topk_weights=route_weights,
                topk_ids=route_ids,
                activation=routed_layer.activation,
                global_num_experts=getattr(
                    routed_layer, "global_num_experts", runner.moe_config.num_experts
                ),
                expert_map=getattr(routed_layer, "expert_map", None),
                a1q_scale=full_srows,
                a2_scale=None,
                workspace13=None,
                workspace2=scratch,
                expert_tokens_meta=None,
                apply_router_weight_on_input=getattr(
                    routed_layer, "apply_router_weight_on_input", False
                ),
            )
    finally:
        STATE.prequant_ffn = prev_prequant

    # 5. Dispatch shared experts reusing pre-quantized activations.
    shared_mlp = getattr(ffn, "shared_experts", None)
    shared_out = (
        None
        if shared_mlp is None
        else run_prequant_shared_experts(shared_mlp, prequant, own, caps=caps)
    )

    # 6. Combine routed + shared partial outputs matching MoERunner.forward.
    routed_scale = getattr(runner, "routed_scaling_factor", 1.0)
    if routed_scale != 1.0:
        if routed_out.dtype != torch.float16 or shared_out is None:
            routed_out.mul_(routed_scale)
        else:
            shared_out = shared_out * (1.0 / routed_scale)
    if shared_out is None:
        partial = routed_out
    elif (
        routed_out.data_ptr() != shared_out.data_ptr()
        and routed_out.shape == shared_out.shape
    ):
        routed_out.add_(shared_out)
        partial = routed_out
    else:
        partial = shared_out + routed_out

    post_hook = getattr(runner, "_l2_prefetch_post_experts_hook", None)
    if callable(post_hook):
        post_hook(rows_full)
    pre_reduce_hook = getattr(runner, "_l2_prefetch_pre_reduce_hook", None)
    if callable(pre_reduce_hook):
        pre_reduce_hook(rows_full)
    return partial


# -- B12xExperts & SwiGLU preparation/apply patching -------------------------
_SWIGLU_MXFP8_CONTRACT: Any = None


@dataclass(frozen=True, kw_only=True)
class _SwiGLUMxfp8Query:
    """Declaration metadata for fused SwiGLU + MXFP8 row quantization."""

    width: int
    physical_k: int
    planned_rows: int
    limit: float | None
    min_amax: float


def _swiglu_mxfp8_contract():
    global _SWIGLU_MXFP8_CONTRACT
    if _SWIGLU_MXFP8_CONTRACT is None:
        from b12x.preparation import make_fixed_contract

        _SWIGLU_MXFP8_CONTRACT = make_fixed_contract(
            component_id="ds41.swiglu_mxfp8",
            query_type=_SwiGLUMxfp8Query,
            backend="cutedsl",
        )
    return _SWIGLU_MXFP8_CONTRACT


def compile_swiglu_mxfp8_rows(query_payload, ordinal, sm_count):
    """Compile the fixed SwiGLU + MXFP8 row quantizer from metadata only."""
    from b12x._lib.quant.mxfp8_rows import (
        _get_compiled_swiglu_mxfp8_rows_quant,
        mxfp8_rows_quant_launch_options,
    )

    query = _SwiGLUMxfp8Query(**dict(query_payload))
    subgroup_width, threads = mxfp8_rows_quant_launch_options(
        query.planned_rows, "linear"
    )
    limit = float("inf") if query.limit is None else float(query.limit)
    return _get_compiled_swiglu_mxfp8_rows_quant(
        query.width,
        query.physical_k,
        subgroup_width,
        threads,
        limit,
        False,
        False,
        1.0,
        0.0,
        float(query.min_amax),
        False,
        device_ordinal=ordinal,
        sm_count=sm_count,
    )


try:
    from b12x._lib.program_cache import program_cache as _b12x_program_cache
except Exception:
    _b12x_program_cache = None
if _b12x_program_cache is not None:
    compile_swiglu_mxfp8_rows = _b12x_program_cache(scope="preparation")(
        compile_swiglu_mxfp8_rows
    )


def plan_swiglu_mxfp8(query: _SwiGLUMxfp8Query) -> Any:
    """Declare a fixed SwiGLU + MXFP8 quantization plan without GPU work."""
    from b12x._lib.compile_pool import CompileJob
    from b12x.preparation import FrozenMapping, MemoryRequirements, Plan

    contract = _swiglu_mxfp8_contract()
    return Plan(
        contract=contract,
        query=query,
        invocation=FrozenMapping(),
        override=None,
        shared=True,
        _compile_jobs=lambda config, device: (
            CompileJob.create(
                "ds41_row_shard.ffn_mxfp8:compile_swiglu_mxfp8_rows",
                contract.encode_query(query),
                device.ordinal,
                device.identity.sm_count,
            ),
        ),
        _memory_requirements=lambda config, device: MemoryRequirements(),
        _materialize=lambda selection, device: compile_swiglu_mxfp8_rows(
            contract.encode_query(query),
            device.ordinal,
            device.identity.sm_count,
        ),
    )


class _SwiGLUMxfp8PreparationProvider:
    """Preparation provider declaring ``ds41.swiglu_mxfp8`` on shared experts."""

    def get_b12x_preparation_units(self, shared_mlp: Any, workload: Any) -> tuple[Any, ...]:
        if getattr(workload, "stage", None) != "weights":
            return ()
        caps = probe_b12x_ffn_capabilities()
        if not caps.swiglu_quantize_rows:
            return ()
        down_proj = getattr(shared_mlp, "down_proj", None)
        act_fn = getattr(shared_mlp, "act_fn", None)
        if not _linear_supports_prequant(down_proj):
            return ()
        packed = getattr(down_proj, "b12x_weight", None)
        if packed is None or getattr(packed, "weight", None) is None:
            return ()
        weight_vals = packed.weight.values
        if getattr(getattr(weight_vals, "device", None), "type", None) != "cuda":
            return ()
        swiglu_limit = _extract_swiglu_limit(act_fn)
        if swiglu_limit is None:
            return ()
        if (
            float(getattr(act_fn, "alpha", 1.0)) != 1.0
            or float(getattr(act_fn, "beta", 0.0)) != 0.0
        ):
            return ()
        width = int(packed.in_features)
        phys_k = int(weight_vals.shape[1])
        if phys_k < width or phys_k % 32 != 0:
            return ()
        block_size = getattr(packed, "block_size", (32, 32))
        min_amax = 1e-4 if tuple(block_size) == (32, 32) else 0.0
        planned_rows = max(int(workload.max_tokens), 16)
        query_limit = None if swiglu_limit == float("inf") else float(swiglu_limit)
        plan_key = (width, phys_k, planned_rows, query_limit, min_amax)
        swiglu_plan = (
            getattr(shared_mlp, "_ds41_swiglu_mxfp8_plan", None)
            if getattr(shared_mlp, "_ds41_swiglu_mxfp8_plan_key", None) == plan_key
            else None
        )
        if swiglu_plan is None:
            swiglu_plan = plan_swiglu_mxfp8(
                _SwiGLUMxfp8Query(
                    width=width,
                    physical_k=phys_k,
                    planned_rows=planned_rows,
                    limit=query_limit,
                    min_amax=min_amax,
                )
            )
            shared_mlp._ds41_swiglu_mxfp8_plan = swiglu_plan
            shared_mlp._ds41_swiglu_mxfp8_plan_key = plan_key

        device = weight_vals.device

        def prepare_call(state: Any):
            from b12x.preparation import PreparedCall

            rows = 16
            gu = torch.zeros((rows, 2 * width), dtype=torch.bfloat16, device=device)
            vals = torch.empty((rows, phys_k), dtype=torch.float8_e4m3fn, device=device)
            srows = torch.empty((1, rows, phys_k // 32), dtype=torch.uint8, device=device)
            smma = torch.empty(
                (1, 1, (phys_k + 127) // 128, 32, 4, 4),
                dtype=torch.uint8,
                device=device,
            )
            return PreparedCall(
                run=lambda: state(gu, vals, srows, smma),
                produce=lambda: gu.zero_(),
                capture_safe=False,
            )

        from vllm.utils.b12x import B12xPreparationUnit

        return (
            B12xPreparationUnit(
                name="DS41_SWIGLU_MXFP8",
                key=plan_key,
                requests=(
                    swiglu_plan.request(
                        name=f"ds41_swiglu_mxfp8:{id(shared_mlp)}",
                        prepare_call=prepare_call,
                    ),
                ),
                stage="weights",
            ),
        )


_SWIGLU_MXFP8_PROVIDER = _SwiGLUMxfp8PreparationProvider()


def attach_swiglu_mxfp8_provider(shared_mlp: Any) -> None:
    """Attach the SwiGLU-MXFP8 preparation provider to ``shared_mlp`` if unset."""
    if shared_mlp is not None and getattr(shared_mlp, "b12x_preparation_provider", None) is None:
        shared_mlp.b12x_preparation_provider = _SWIGLU_MXFP8_PROVIDER


def _mxfp8_quant_call_factory(
    *,
    max_tokens: int,
    hidden_size: int,
    device: Any,
):
    def factory(state: Any):
        from b12x.preparation import PreparedCall

        rows = min(16, max(1, int(max_tokens)))
        cols = int(hidden_size)
        src = torch.zeros((rows, cols), dtype=torch.bfloat16, device=device)
        vals = torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device=device)
        srows = torch.empty((1, rows, cols // 32), dtype=torch.uint8, device=device)
        smma = torch.empty(
            (1, (rows + 127) // 128, cols // 128, 32, 4, 4),
            dtype=torch.uint8,
            device=device,
        )
        return PreparedCall(
            run=lambda: state.run(src, vals, srows, smma.view(-1)),
            produce=lambda: src.zero_(),
            capture_safe=False,
        )

    return factory


def _prequant_moe_call_factory(
    *,
    tokens: int,
    topk: int,
    prepared: Any,
    output_dtype: torch.dtype,
):
    shared = None

    def factory(state: Any):
        from b12x.preparation import PreparedCall

        nonlocal shared
        tensors = None if shared is None else tuple(ref() for ref in shared)
        if tensors is None or any(tensor is None for tensor in tensors):
            device = prepared.device
            hidden_size = int(prepared.hidden_size)
            hidden_fp8 = torch.empty(
                (tokens, hidden_size), dtype=torch.float8_e4m3fn, device=device
            )
            scale_rows = torch.full(
                (tokens, hidden_size // 32),
                _UE8M0_BIAS,
                dtype=torch.uint8,
                device=device,
            )
            output = torch.empty(
                (tokens, hidden_size), dtype=output_dtype, device=device
            )
            try:
                from b12x.moe.fused_moe.workloads import make_tuning_routes

                route_ids = make_tuning_routes(
                    tokens, topk, int(prepared.num_experts), device=device
                )
            except Exception:
                base = torch.arange(tokens * topk, dtype=torch.int32, device=device)
                route_ids = (base % int(prepared.num_experts)).view(1, tokens, topk)
            route_weights = torch.full(
                (tokens, topk),
                1.0 / float(topk),
                dtype=torch.float32,
                device=device,
            )
            ids = torch.empty_like(route_ids[0])
            weights = torch.empty_like(route_weights)
            tensors = (hidden_fp8, scale_rows, output, route_ids, route_weights, ids, weights)
            shared = tuple(weakref.ref(t) for t in tensors)

        hidden_fp8, scale_rows, output, route_ids, route_weights, ids, weights = tensors
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in state.scratch.scratch_specs()
        )

        def reset() -> None:
            output.zero_()
            for buf in scratch:
                buf.zero_()

        def produce(pattern: int = 0) -> None:
            hidden_fp8.zero_()
            scale_rows.fill_(_UE8M0_BIAS)
            ids.copy_(route_ids[pattern])
            weights.copy_(route_weights)

        def restore() -> None:
            reset()
            produce()

        binding = state.bind(
            scratch=scratch,
            a=hidden_fp8,
            a_scales=scale_rows,
            experts=prepared,
            topk_weights=weights,
            topk_ids=ids,
            output=output,
            input_scales_static=True,
        )
        return PreparedCall(
            run=binding.run,
            output=output,
            produce=produce,
            reset=reset,
            restore=restore,
            capture_safe=False,
            benchmark_producers=tuple(
                partial(produce, pattern) for pattern in range(route_ids.shape[0])
            ),
        )

    return factory


def patch_b12x_moe(module: Any, marker: str) -> bool:
    """Wrap ``B12xExperts`` to declare and dispatch pre-quantized MXFP8 plans.

    Returns ``True`` when the hooks are installed and ``False`` when installed
    ``b12x`` lacks Phase 2C support (graceful Phase 1 fallback).
    """
    caps = probe_b12x_ffn_capabilities()
    if not caps.available:
        _LOG.info(
            "DS41_ROW_SHARD_FFN_MXFP8=1 requested, but installed b12x lacks "
            "pre-quantized MXFP8 MoE support; falling back to Phase 1 BF16 FFN all-gather"
        )
        return False

    cls = module.B12xExperts
    orig_units = cls.__dict__["get_b12x_preparation_units"]
    if getattr(orig_units, marker, False):
        return True
    orig_workspace = cls.__dict__["workspace_shapes"]
    orig_apply = cls.__dict__["apply"]

    @functools.wraps(orig_units)
    def get_b12x_preparation_units(self, layer, workload):
        units = tuple(orig_units(self, layer, workload))
        if workload.stage != "weights" or getattr(self, "_quant_mode", None) != "w4a8_mx":
            return units
        live_caps = probe_b12x_ffn_capabilities()
        if not live_caps.prequant_moe:
            return units
        fused_moe = module._require_b12x_fused_moe()
        prepared = self._prepared()
        if getattr(
            getattr(getattr(prepared, "plan", None), "activation", None),
            "a16_max_tokens",
            0,
        ):
            return units
        counts = tuple(
            sorted({int(workload.max_tokens), *(int(c) for c in workload.fixed_token_counts)})
        )
        max_tokens = max(counts)
        topk = int(self.moe_config.experts_per_token)
        activation = layer.activation
        route_on_input = bool(layer.apply_router_weight_on_input)
        plan_key = (max_tokens, activation, route_on_input, id(prepared))
        plan = (
            getattr(self, "_ds41_prequant_plan", None)
            if getattr(self, "_ds41_prequant_plan_key", None) == plan_key
            else None
        )
        if plan is None:
            from b12x.preparation import FrozenMapping

            inv = {}
            try:
                from b12x.moe.fused_moe.workloads import TUNING_WORKLOAD_VERSION

                inv["tuning_route_pattern"] = TUNING_WORKLOAD_VERSION
            except Exception:
                pass
            plan = fused_moe.plan_execution(
                experts=prepared,
                capacity=fused_moe.ExecutionCapacity(
                    max_tokens=max_tokens,
                    top_k=topk,
                    warmup_token_counts=(max_tokens,),
                    route_num_experts=0,
                    input_format="mxfp8",
                ),
                routing=fused_moe.RoutingSpec(
                    apply_router_weight_on_input=route_on_input,
                ),
                invocation=FrozenMapping(inv),
            )
            self._ds41_prequant_plan = plan
            self._ds41_prequant_plan_key = plan_key

        name = f"fused_moe_prequant:{id(layer)}"
        if hasattr(plan, "token_counts"):
            calls = {
                count: _prequant_moe_call_factory(
                    tokens=count,
                    topk=topk,
                    prepared=prepared,
                    output_dtype=self.output_dtype,
                )
                for count in plan.token_counts
            }
            request = plan.request(name=name, prepare_calls=calls, benchmark_calls=calls)
        else:
            call = _prequant_moe_call_factory(
                tokens=max_tokens,
                topk=topk,
                prepared=prepared,
                output_dtype=self.output_dtype,
            )
            request = plan.request(name=name, prepare_call=call, benchmark_call=call)

        requests_list = [request]
        try:
            mxfp8_mod = importlib.import_module("b12x.quantization.mxfp8")
        except Exception:
            mxfp8_mod = None
        if mxfp8_mod is not None and all(
            callable(getattr(mxfp8_mod, attr, None))
            for attr in ("Mxfp8Query", "plan", "quantize_rows")
        ):
            hidden_size = int(prepared.hidden_size)
            mxfp8_key = (max_tokens, hidden_size)
            mxfp8_plan = (
                getattr(self, "_ds41_mxfp8_quant_plan", None)
                if getattr(self, "_ds41_mxfp8_quant_plan_key", None) == mxfp8_key
                else None
            )
            if mxfp8_plan is None:
                mxfp8_plan = mxfp8_mod.plan(
                    mxfp8_mod.Mxfp8Query(
                        rows=max_tokens,
                        columns=hidden_size,
                        dtype="bfloat16",
                        value_order="linear",
                        scale_rows_layout="grouped",
                        scale_rows_storage="uint8",
                        scale_mma_layout="linear_storage",
                        scale_mma_storage="uint8",
                    )
                )
                self._ds41_mxfp8_quant_plan = mxfp8_plan
                self._ds41_mxfp8_quant_plan_key = mxfp8_key
            requests_list.append(
                mxfp8_plan.request(
                    name=f"mxfp8_ffn_quant:{id(layer)}",
                    prepare_call=_mxfp8_quant_call_factory(
                        max_tokens=max_tokens,
                        hidden_size=hidden_size,
                        device=prepared.device,
                    ),
                )
            )

        unit_cls = module.B12xPreparationUnit
        prequant_unit = unit_cls(
            name="W4A8_MX_PREQUANT",
            key=(
                self._quant_mode,
                self._source_format,
                self._w13_layout,
                activation,
                route_on_input,
                (max_tokens,),
                workload.output_dtype,
                "mxfp8",
            ),
            requests=tuple(requests_list),
            stage="weights",
        )
        return (*units, prequant_unit)

    @functools.wraps(orig_workspace)
    def workspace_shapes(
        self,
        M,
        N,
        K,
        topk,
        global_num_experts,
        local_num_experts,
        expert_tokens_meta,
        activation,
    ):
        prequant = STATE.prequant_ffn
        plan = getattr(self, "_ds41_prequant_plan", None)
        if prequant is not None and plan is not None and self._quant_mode == "w4a8_mx":
            required_nbytes = sum(spec.nbytes for spec in plan.scratch_specs())
            itemsize = self.moe_config.in_dtype.itemsize
            return (0,), (max(1, (required_nbytes + itemsize - 1) // itemsize),), (M, K)
        return orig_workspace(
            self,
            M,
            N,
            K,
            topk,
            global_num_experts,
            local_num_experts,
            expert_tokens_meta,
            activation,
        )

    @functools.wraps(orig_apply)
    def apply(
        self,
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation,
        global_num_experts,
        expert_map,
        a1q_scale,
        a2_scale,
        workspace13,
        workspace2,
        expert_tokens_meta,
        apply_router_weight_on_input,
    ):
        prequant = STATE.prequant_ffn
        plan = getattr(self, "_ds41_prequant_plan", None)
        if prequant is not None and plan is not None and self._quant_mode == "w4a8_mx":
            if expert_map is not None:
                raise ValueError("b12x TP MoE does not support expert maps")
            if bool(apply_router_weight_on_input) != self._apply_router_weight_on_input:
                raise ValueError(
                    "apply_router_weight_on_input does not match the prepared b12x MoE plan"
                )
            if (
                topk_ids.dtype not in (torch.int32, torch.int64)
                or not topk_ids.is_contiguous()
            ):
                raise TypeError("b12x MoE topk_ids must be contiguous int32 or int64")
            if workspace2 is None or not workspace2.is_contiguous():
                raise ValueError("b12x MoE requires contiguous caller-owned workspace2")
            topk_weights = module._normalize_topk_weights(topk_weights)
            scratch = workspace2.view(-1).view(torch.uint8)
            prepared = self._prepared()
            expanded = {"scales_expanded": True} if self.scales_expanded else {}
            fused_moe = module._require_b12x_fused_moe()
            binding = fused_moe.bind(
                plan,
                scratch=scratch,
                a=prequant.values,
                a_scales=prequant.scale_rows,
                experts=prepared,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                output=output,
                input_scales_static=True,
                **expanded,
            )
            fused_moe.run(binding=binding)
            return
        return orig_apply(
            self,
            output,
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation,
            global_num_experts,
            expert_map,
            a1q_scale,
            a2_scale,
            workspace13,
            workspace2,
            expert_tokens_meta,
            apply_router_weight_on_input,
        )

    setattr(get_b12x_preparation_units, marker, True)
    setattr(workspace_shapes, marker, True)
    setattr(apply, marker, True)
    cls.get_b12x_preparation_units = get_b12x_preparation_units
    cls.workspace_shapes = workspace_shapes
    cls.apply = apply
    return True
