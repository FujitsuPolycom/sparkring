"""Leaf PTX intrinsics and byte-range alias checks for DS4.1 prefill backports.

This module is added alongside the parent image's ``b12x._lib.intrinsics`` so the
DS4.1 prefill MLA, vectorized latent compression, and lagged ``tf32_tma`` mHC
backports stay strictly disjoint from ``b12x/_lib/intrinsics.py`` and remain
compatible with ``nvidia-cutlass-dsl 4.7.0`` in the parent SparkRing image.
"""

from __future__ import annotations

from typing import Tuple

import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op


@dsl_user_op
def st_shared_bf16x2_from_f32(
    addr: Int32, v0: Float32, v1: Float32, *, loc=None, ip=None
):
    """Convert two float32 values to BF16x2 and store 32 bits to shared memory."""
    llvm.inline_asm(
        None,
        [
            Int32(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b32 tmp; cvt.rn.bf16x2.f32 tmp, $2, $1; st.shared.b32 [$0], tmp; }",
        "r,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_cs_v4_u32(
    base_ptr: Int64, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Load 128 bits (4 x uint32) from global memory with streaming (.cs / evict-first) hint."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )

    v0 = llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)
    v1 = llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)
    v2 = llvm.extractvalue(T.i32(), result, [2], loc=loc, ip=ip)
    v3 = llvm.extractvalue(T.i32(), result, [3], loc=loc, ip=ip)

    return Uint32(v0), Uint32(v1), Uint32(v2), Uint32(v3)


@dsl_user_op
def st_global_cs_v4_u32(
    base_ptr: Int64,
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    *,
    loc=None,
    ip=None,
):
    """Store 128 bits (4 x uint32) to global memory with streaming (.cs / evict-first) hint."""
    llvm.inline_asm(
        None,
        [
            Int64(base_ptr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def pack_f32x2_to_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    """Pack two f32 values into one bf16x2 u32 without saturation."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(lo).ir_value(loc=loc, ip=ip),
                Float32(hi).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b16 blo, bhi;
                cvt.rn.bf16.f32 blo, $1;
                cvt.rn.bf16.f32 bhi, $2;
                mov.b32 $0, {blo, bhi};
            }
            """,
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def mixed_pairs_to_bf16x2_sm120(
    packed0: Uint32,
    packed1: Uint32,
    scale: Uint32,
    *,
    swa: bool,
    loc=None,
    ip=None,
):
    """Decode two pairs sharing one native scale without duplicating conversion."""
    value_type = "e4m3x2" if swa else "e2m1x2"
    source_bits = 16 if swa else 8
    scale_type = "ue8m0x2" if swa else "e4m3x2"
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            Uint32(packed0).ir_value(loc=loc, ip=ip),
            Uint32(packed1).ir_value(loc=loc, ip=ip),
            Uint32(scale).ir_value(loc=loc, ip=ip),
        ],
        f"""
        {{
            .reg .b{source_bits} q0, q1;
            .reg .b16 sf;
            .reg .b32 v0, v1, factors, sf_pair;
            cvt.u{source_bits}.u32 q0, $2;
            cvt.u{source_bits}.u32 q1, $3;
            cvt.rn.bf16x2.{value_type} v0, q0;
            cvt.rn.bf16x2.{value_type} v1, q1;
            shl.b32 sf_pair, $4, 8;
            or.b32 sf_pair, $4, sf_pair;
            cvt.u16.u32 sf, sf_pair;
            cvt.rn.bf16x2.{scale_type} factors, sf;
            mul.bf16x2 $0, v0, factors;
            mul.bf16x2 $1, v1, factors;
        }}
        """,
        "=r,=r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


def tensor_overlaps(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Return True when two views overlap in byte storage range."""
    if not left.numel() or not right.numel() or not torch._C._overlaps(left, right):
        return False

    def interval(tensor: torch.Tensor) -> tuple[int, int]:
        start = tensor.storage_offset() * tensor.element_size()
        span = 1 + sum(
            (size - 1) * stride
            for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
        )
        return start, start + span * tensor.element_size()

    left_start, left_end = interval(left)
    right_start, right_end = interval(right)
    return left_start < right_end and right_start < left_end


__all__ = [
    "ld_global_cs_v4_u32",
    "mixed_pairs_to_bf16x2_sm120",
    "pack_f32x2_to_bf16x2",
    "st_global_cs_v4_u32",
    "st_shared_bf16x2_from_f32",
    "tensor_overlaps",
]
