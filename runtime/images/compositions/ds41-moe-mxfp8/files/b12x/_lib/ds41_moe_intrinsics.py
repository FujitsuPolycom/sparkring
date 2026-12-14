"""Leaf PTX intrinsics required by the DS41 MoE / MXFP8 derived layer.

Kept in a dedicated module so this derived layer does not touch
``b12x/_lib/intrinsics.py`` and stacks conflict-free alongside parallel
derived layers.
"""

from __future__ import annotations

from typing import Tuple

from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op


@dsl_user_op
def cp_async_u32_shared_global_zfill(
    smem_addr: Int32, gmem_addr: Int64, valid: Int32, *, loc=None, ip=None
):
    """Copy four bytes asynchronously, filling zeros when valid is zero."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(valid).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred p; setp.eq.b32 p, $2, 0; cp.async.ca.shared.global [$0], [$1], 4, p; }",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async4_shared_global_zfill(
    smem_addr: Int32, gmem_addr: Int64, valid: Int32, *, loc=None, ip=None
):
    """Copy 16 bytes asynchronously, filling zeros when valid is zero."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(valid).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred p; setp.eq.b32 p, $2, 0; cp.async.cg.shared.global [$0], [$1], 16, p; }",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async4_l2_evict_first(
    smem_addr: Int32, global_addr: Int64, cache_policy: Int64, *, loc=None, ip=None
):
    """16-byte async global->shared copy with an L2 cache hint (evict_first)."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(global_addr).ir_value(loc=loc, ip=ip),
            Int64(cache_policy).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global.L2::cache_hint [$0], [$1], 16, $2;",
        "r,l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
    d0: Float32,
    d1: Float32,
    d2: Float32,
    d3: Float32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    sfa: Uint32,
    sfb: Uint32,
    bid_a: int = 0,
    bid_b: int = 0,
    *,
    loc=None,
    ip=None,
) -> Tuple[Float32, Float32, Float32, Float32]:
    """SM120 block-scaled QMMA with E2M1 A and E4M3 B containers."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [
            Uint32(value).ir_value(loc=loc, ip=ip)
            for value in (a0, a1, a2, a3, b0, b1, sfa, sfb)
        ]
        + [Float32(value).ir_value(loc=loc, ip=ip) for value in (d0, d1, d2, d3)],
        f"""
        mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0
        {{$0, $1, $2, $3}},
        {{$4, $5, $6, $7}},
        {{$8, $9}},
        {{$0, $1, $2, $3}},
        {{$10}}, {{{int(bid_a)}, 0}},
        {{$11}}, {{{int(bid_b)}, 0}};
        """,
        "=f,=f,=f,=f,r,r,r,r,r,r,r,r,0,1,2,3",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def red_add_global_v4_bf16x2(
    addr: Int64,
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    *,
    loc=None,
    ip=None,
):
    """No-return global 128-bit atomic add of four packed bf16x2 values (8 contiguous bf16).

    Requires SM90+/SM120+ and a 16-byte-aligned global address.
    """
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "red.relaxed.gpu.global.add.noftz.v4.bf16x2 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


__all__ = [
    "cp_async_u32_shared_global_zfill",
    "cp_async4_shared_global_zfill",
    "cp_async4_l2_evict_first",
    "mxfp8_mma_m16n8k32_f32_e2m1_e4m3",
    "red_add_global_v4_bf16x2",
]
