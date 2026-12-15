"""Standalone materialized-W4A8 FC1 kernel for dense prefill regimes.

The dynamic front end owns routing, input quantization, and publication of
compact expert-major source tiles. FC1 consumes M16 or M64 chunks and uses
M32 arithmetic for compact M64 chunks with at most 32 valid rows. Each task
computes gate and up in one K sweep, applies the selected gated activation,
and writes the caller-owned MXFP8 intermediate workspace.

Keeping the compute body separate from routing and FC2 removes the monolithic
kernel's register/shared-memory union. The CTA budget sets the compiler
residency target and launch-grid multiplier. Preparation retains budget two and
can select three for native N64 M16 SiLU with inline CSF scales. Launches use
caller-owned storage and support capture and replay without host reads or
allocations.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from cutlass.cutlass_dsl import Int32, Int64, Uint16, Uint32

from b12x._lib.ds41_moe_intrinsics import (
    cp_async4_l2_evict_first as _cp_async4_l2_evict_first,
    cp_async4_shared_global_zfill,
    cp_async_u32_shared_global_zfill,
    mxfp8_mma_m16n8k32_f32_e2m1_e4m3,
)
from b12x._lib.intrinsics import (
    FLOAT8_E4M3_MAX,
    atomic_add_global_i32,
    cp_async4_shared_global,
    cp_async_u32_shared_global,
    create_l2_evict_first_policy,
    cvt_f32x4_to_e4m3x4,
    e2m1x8_to_qmma_e2m1x8,
    fabs_f32,
    fmax_f32,
    get_ptr_as_int64,
    ld_shared_bf16_to_f32,
    ld_shared_u32,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    mxfp8_mma_m16n8k32_f32_e2m1,
    mxfp8_mma_m16n8k32_f32_e4m3,
    pack_f32x2_to_bfloat2,
    pow2_ceil_ue8m0,
    quantize_block_fp8_mx,
    shared_ptr_to_u32,
    st_shared_u32,
    u32_as_f32,
    ue8m0_to_output_scale,
)
from b12x._lib.quant.mxfp4_csf_inline import (
    BASE_BYTES as _CSF_BASE_BYTES,
    TILE_BYTES as _CSF_TILE_BYTES,
    inline_row_bases,
    inline_scale_words,
    stage_inline_tile,
)
from b12x.moe._shared.kernels.w4a8_trellis_decode import (
    _w4a8_had128_quad,
    _w4a8_stage_trellis_b_tile,
    _w4a8_trellis_lane_geom,
    _w4a8_trellis_pair_words_both,
    _w4a8_trellis_permute_k32,
)
from b12x.moe._shared.kernels.activations import (
    SITU,
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
)


class W4A8MaterializedPhase1Kernel:
    """Compute one FC1 compute chunk of each published source tile per task."""

    source_tile_m = 128
    tile_n = 128
    tile_k = 64
    num_warps = 4
    threads_per_cta = num_warps * 32
    stages = 2

    def __init__(
        self,
        *,
        fast_math: bool = False,
        cta_budget: int = 2,
        source_tile_m: int = 128,
        deterministic_output: bool = False,
        num_topk: int = 1,
        activation: str = "silu",
        swiglu_limit: float | None = None,
        trellis_bits: int | None = None,
        trellis_intermediate_hadamard: bool = False,
        trellis_direct_lut: bool = False,
        n64_repacked: bool = False,
        n64_tail: bool = False,
        csf_inline: bool = False,
    ):
        if type(cta_budget) is not int or cta_budget not in (2, 3):
            raise ValueError("materialized FC1 CTA budget must be two or three")
        self.cta_budget = cta_budget
        self.fast_math = bool(fast_math)
        self.has_swiglu_limit = swiglu_limit is not None
        self.swiglu_limit = 0.0 if swiglu_limit is None else float(swiglu_limit)
        self.n64_repacked = bool(n64_repacked)
        self.n64_tail = bool(n64_tail)
        self.csf_inline = bool(csf_inline)
        if self.csf_inline and (not self.n64_repacked or trellis_bits is not None):
            raise ValueError("inline MXFP4-CSF scales require compact N64 W4A8 weights")
        if source_tile_m not in (16, 64, 128):
            raise ValueError(
                "materialized phase 1 source_tile_m must be 16, 64, or 128, "
                f"got {source_tile_m}"
            )
        self.fast_m128_src = source_tile_m == 128 and trellis_bits is None
        if source_tile_m == 16:
            self.tile_m = 16
            self.tile_n = 128
            self.num_warps = 4
            self.stages = 2
            self.launch_cta_budget = cta_budget
        elif self.fast_m128_src:
            self.tile_m = 128
            self.tile_n = 64
            self.num_warps = 4
            self.stages = 3
            self.launch_cta_budget = cta_budget
        else:
            self.tile_m = 64
            self.tile_n = 128
            self.num_warps = 4
            self.stages = 2
            self.launch_cta_budget = cta_budget
        self.threads_per_cta = self.num_warps * 32
        # Compact 64-byte swizzled A row stride (matching tile_k=64) keeps
        # 3 pipeline stages in ~41 KiB SMEM so 2 CTAs/SM stay resident.
        self.a_row_stride = 64 if self.fast_m128_src else 128
        self.a_payload_bytes = self.tile_m * self.a_row_stride
        self.a_scale_bytes = self.tile_m * 4
        self.b_payload_bytes = self.tile_n * self.tile_k // 2
        # Always reserve 512 B per projection SFB slot even when tile_n == 64,
        # because inline CSF attaches post-__init__ and expands 128-row tiles.
        self.sfb_bytes = 512 if self.tile_n == 64 else (self.tile_n // 8) * 8 * 4
        self.a_offset = 0
        self.sfa_offset = self.a_offset + self.a_payload_bytes
        self.gate_b_offset = self.sfa_offset + self.a_scale_bytes
        self.up_b_offset = self.gate_b_offset + self.b_payload_bytes
        self.gate_sfb_offset = self.up_b_offset + self.b_payload_bytes
        self.up_sfb_offset = self.gate_sfb_offset + self.sfb_bytes
        self.stage_bytes = self.up_sfb_offset + self.sfb_bytes
        self.pipeline_bytes = self.stages * self.stage_bytes
        self.epilogue_bytes = self.tile_m * self.tile_n * 2
        self.shared_bytes = max(self.pipeline_bytes, self.epilogue_bytes)
        self.use_tok_smem = self.fast_m128_src
        # CUDA 13.4 ptxas (V13.4.92, sm_121a) miscompiles cp.async.cg.shared.global.L2::cache_hint
        # inside the 6-bucket M128 Phase 1 kernel into LDGSTS.E.BYPASS.128 [R35+UR0+...], desc[UR1][...]
        # with UR0/UR1 uninitialized, raising CUDA_ERROR_ILLEGAL_INSTRUCTION (715) on SM121.
        self.use_l2_evict_b = False
        self.tok_smem_offset = ((self.shared_bytes + 15) // 16) * 16
        total_shared_bytes = (
            self.tok_smem_offset + self.tile_m * 4
            if self.use_tok_smem
            else self.shared_bytes
        )
        self.csf_warp_scratch_offset = ((total_shared_bytes + 15) // 16) * 16
        if self.fast_m128_src and self.tile_n == 64:
            # 512 B warp-private scratch (128 B/warp) for lock-free inline CSF
            # reconstruction when csf_inline attaches post-__init__.
            total_shared_bytes = self.csf_warp_scratch_offset + self.num_warps * 128
        self.slot_smem_offset = ((total_shared_bytes + 15) // 16) * 16
        if self.fast_m128_src:
            total_shared_bytes = self.slot_smem_offset + 16
        self.shared_words = (total_shared_bytes + 3) // 4
        self.source_tile_m = int(source_tile_m)
        self.source_halves = self.source_tile_m // self.tile_m
        self.deterministic_output = bool(deterministic_output)
        if int(num_topk) <= 0:
            raise ValueError(f"num_topk must be positive, got {num_topk}")
        self.num_topk = int(num_topk)
        if activation not in {"silu", SITU}:
            raise ValueError(
                f"materialized W4A8 phase 1 requires silu or situ, got {activation!r}"
            )
        self.is_situ = activation == SITU
        if trellis_bits is not None and trellis_bits not in (2, 3, 4):
            raise ValueError(f"trellis_bits must be 2, 3, or 4, got {trellis_bits!r}")
        self.w4a8_trellis = trellis_bits is not None
        self.trellis_bits = 0 if trellis_bits is None else int(trellis_bits)
        if trellis_intermediate_hadamard and not self.w4a8_trellis:
            raise ValueError("trellis_intermediate_hadamard requires trellis_bits")
        self.trellis_intermediate_hadamard = bool(trellis_intermediate_hadamard)
        # Direct-LUT decode gathers each byte from the rate-indexed 192 KiB
        # global table instead of reading a 4 KiB shared value table; the
        # shared region is then not allocated.
        self.trellis_direct_lut = bool(trellis_direct_lut) and self.w4a8_trellis
        if self.w4a8_trellis:
            self.trellis_lut_offset = self.shared_bytes
            if not self.trellis_direct_lut:
                self.shared_words = (self.shared_bytes + 4096 + 3) // 4

    @cute.jit
    def __call__(
        self,
        packed_a_storage: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        intermediate_u32: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        alpha: cute.Tensor,
        input_global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        trellis_rotations: cute.Tensor,
        input_k128_tiles: cutlass.Int32,
        intermediate_tiles: cutlass.Int32,
        packed_w13_tiles: cutlass.Int32,
        max_active_clusters: cutlass.Int32,
        stream: cuda.CUstream,
        task_head: cute.Tensor | None = None,
        p2_task_head: cute.Tensor | None = None,
    ):
        if cutlass.const_expr(self.cta_budget == 3):
            assert (
                self.tile_m == 16
                and self.n64_repacked
                and self.csf_inline
                and not self.w4a8_trellis
                and not self.is_situ
            )
        self.kernel(
            cute.recast_tensor(packed_a_storage, cutlass.Uint32),
            scale_storage,
            w13_rp,
            w13_sfb_rp,
            intermediate_u32,
            token_map,
            token_weights,
            task_expert,
            task_valid_rows,
            expert_tile_base,
            alpha,
            input_global_scale,
            trellis_lut,
            trellis_rotations,
            input_k128_tiles,
            intermediate_tiles,
            packed_w13_tiles,
            task_head,
            p2_task_head,
        ).launch(
            grid=(1, 1, max_active_clusters * Int32(self.launch_cta_budget)),
            block=[self.threads_per_cta, 1, 1],
            min_blocks_per_mp=self.launch_cta_budget,
            stream=stream,
        )

    @cute.jit
    def _stage_b_half_k64(
        self,
        weights: cute.Tensor,
        dst_base: Int32,
        tile_word_base: Int64,
        packed_half: Int32,
        k_half: Int32,
        tid: Int32,
    ):
        # Prepared weights are [K32, N32-chunk, lane, n8-in-chunk].  Select
        # two K32 blocks and one tile_n part from the enclosing N256xK128 tile.
        stage_chunk_count = self.tile_n // 32
        for i in cutlass.range_constexpr(
            (2 * stage_chunk_count * 32 + self.threads_per_cta - 1)
            // self.threads_per_cta
        ):
            idx = tid + Int32(i * self.threads_per_cta)
            if idx < Int32(2 * stage_chunk_count * 32):
                lane = idx & Int32(31)
                kc = idx >> Int32(5)
                chunk = kc % Int32(stage_chunk_count)
                kb = kc // Int32(stage_chunk_count) + k_half * Int32(2)
                src_word = (
                    tile_word_base
                    + Int64(kb * Int32(8 * 32 * 4))
                    + Int64(
                        (packed_half * Int32(stage_chunk_count) + chunk) * Int32(32 * 4)
                    )
                    + Int64(lane * Int32(4))
                )
                cp_async4_shared_global(
                    dst_base + (idx << Int32(4)),
                    get_ptr_as_int64(weights, src_word),
                )

    @cute.jit
    def _stage_sfb_half(
        self,
        scales: cute.Tensor,
        dst_base: Int32,
        tile_word_base: Int64,
        packed_half: Int32,
        tid: Int32,
    ):
        # Retain the packed K128 scale words needed by this tile.  The two K64
        # epochs use different compile-time QMMA byte ids from that data.
        scale_words = (self.tile_n // 8) * 8
        for i in cutlass.range_constexpr(
            (scale_words // 4 + self.threads_per_cta - 1) // self.threads_per_cta
        ):
            idx = tid + Int32(i * self.threads_per_cta)
            if idx < Int32(scale_words // 4):
                src_word = tile_word_base + Int64(
                    packed_half * Int32(scale_words) + idx * 4
                )
                cp_async4_shared_global(
                    dst_base + (idx << Int32(4)),
                    get_ptr_as_int64(scales, src_word),
                )

    @cute.jit
    def _stage_n64_b_k64(
        self,
        weights: cute.Tensor,
        dst_base: Int32,
        expert_idx: Int32,
        projection: Int32,
        output_tile: Int32,
        k64_slice: Int32,
        intermediate_tiles: Int32,
        total_k32: cutlass.Constexpr,
        tid: Int32,
        l2_policy=None,
    ):
        logical_n = intermediate_tiles * Int32(128)
        if cutlass.const_expr(self.n64_tail):
            logical_n -= Int32(64)
        expert_words = logical_n * Int32(total_k32 * 8)
        projection_words = logical_n * Int32(total_k32 * 4)
        if cutlass.const_expr(self.tile_n == 64):
            physical_tile = output_tile >> Int32(1)
            packed_half = output_tile & Int32(1)
            n_rows = Int32(128)
            if cutlass.const_expr(self.n64_tail):
                if physical_tile == intermediate_tiles - Int32(1):
                    n_rows = Int32(64)
            tile_base = physical_tile * Int32(128 * total_k32 * 4)
            # 2 K32 blocks * 2 N32 chunks * 32 lanes == 128 transfers == threads_per_cta.
            lane = tid & Int32(31)
            tmp = tid >> Int32(5)
            n32 = tmp & Int32(1)
            kb = tmp >> Int32(1)
            dst_addr = dst_base + (tid << Int32(4))
            n64_source_k32 = k64_slice * Int32(2) + kb
            n64_source_word = (
                Int64(expert_idx) * Int64(expert_words)
                + Int64(projection) * Int64(projection_words)
                + Int64(tile_base)
                + Int64(n64_source_k32 * (n_rows // Int32(32)) * Int32(128))
                + Int64((packed_half * Int32(2) + n32) * Int32(128))
                + Int64(lane * Int32(4))
            )
            if cutlass.const_expr(l2_policy is not None):
                _cp_async4_l2_evict_first(
                    dst_addr,
                    get_ptr_as_int64(weights, n64_source_word),
                    l2_policy,
                )
            else:
                cp_async4_shared_global(
                    dst_addr,
                    get_ptr_as_int64(weights, n64_source_word),
                )
        else:
            n_rows = Int32(128)
            if cutlass.const_expr(self.n64_tail):
                if output_tile == intermediate_tiles - Int32(1):
                    n_rows = Int32(64)
            transfers = 2 * 4 * 32
            tile_base = output_tile * Int32(128 * total_k32 * 4)
            for i in cutlass.range_constexpr(
                (transfers + self.threads_per_cta - 1) // self.threads_per_cta
            ):
                idx = tid + Int32(i * self.threads_per_cta)
                if idx < Int32(transfers):
                    lane = idx & Int32(31)
                    tmp = idx >> Int32(5)
                    n32 = tmp & Int32(3)
                    kb = tmp >> Int32(2)
                    dst_transfer = (kb * Int32(4) + n32) * Int32(32) + lane
                    dst_addr = dst_base + (dst_transfer << Int32(4))
                    if n32 < n_rows // Int32(32):
                        source_k32 = k64_slice * Int32(2) + kb
                        source_word = (
                            Int64(expert_idx) * Int64(expert_words)
                            + Int64(projection) * Int64(projection_words)
                            + Int64(tile_base)
                            + Int64(source_k32 * (n_rows // Int32(32)) * Int32(128))
                            + Int64(n32 * Int32(128))
                            + Int64(lane * Int32(4))
                        )
                        cp_async4_shared_global(
                            dst_addr,
                            get_ptr_as_int64(weights, source_word),
                        )
                    else:
                        st_shared_u32(dst_addr, Uint32(0))
                        st_shared_u32(dst_addr + Int32(4), Uint32(0))
                        st_shared_u32(dst_addr + Int32(8), Uint32(0))
                        st_shared_u32(dst_addr + Int32(12), Uint32(0))

    @cute.jit
    def _stage_n64_sfb(
        self,
        scales: cute.Tensor,
        dst_base: Int32,
        expert_idx: Int32,
        projection: Int32,
        output_tile: Int32,
        k128_slice: Int32,
        intermediate_tiles: Int32,
        total_k32: cutlass.Constexpr,
        tid: Int32,
        bounds=None,
        value_offset=None,
        base_word=None,
    ):
        physical_tile = (
            output_tile >> Int32(1)
            if cutlass.const_expr(self.tile_n == 64)
            else output_tile
        )
        packed_half = (
            output_tile & Int32(1)
            if cutlass.const_expr(self.tile_n == 64)
            else Int32(0)
        )
        del bounds, value_offset, base_word
        if True:
            logical_n = intermediate_tiles * Int32(128)
            if cutlass.const_expr(self.n64_tail):
                logical_n -= Int32(64)
            n_rows = Int32(128)
            if cutlass.const_expr(self.n64_tail):
                if physical_tile == intermediate_tiles - Int32(1):
                    n_rows = Int32(64)
            expert_words = logical_n * Int32(total_k32) // Int32(2)
            projection_words = logical_n * Int32(total_k32) // Int32(4)
            tile_base = physical_tile * Int32(128 * total_k32 // 4)
            if cutlass.const_expr(self.tile_n == 64):
                if tid < Int32(16):
                    n64_sf_word = (
                        Int64(expert_idx) * Int64(expert_words)
                        + Int64(projection) * Int64(projection_words)
                        + Int64(tile_base)
                        + Int64(
                            k128_slice * n_rows
                            + packed_half * Int32(64)
                            + tid * Int32(4)
                        )
                    )
                    cp_async4_shared_global(
                        dst_base + (tid << Int32(4)),
                        get_ptr_as_int64(scales, n64_sf_word),
                    )
            else:
                transfers = 512 // 16
                valid_transfers = n_rows // Int32(4)
                for i in cutlass.range_constexpr(
                    (transfers + self.threads_per_cta - 1) // self.threads_per_cta
                ):
                    transfer = tid + Int32(i * self.threads_per_cta)
                    if transfer < Int32(transfers):
                        dst_addr = dst_base + (transfer << Int32(4))
                        if transfer < valid_transfers:
                            source_word = (
                                Int64(expert_idx) * Int64(expert_words)
                                + Int64(projection) * Int64(projection_words)
                                + Int64(tile_base)
                                + Int64(k128_slice * n_rows)
                                + Int64(transfer * Int32(4))
                            )
                            cp_async4_shared_global(
                                dst_addr,
                                get_ptr_as_int64(scales, source_word),
                            )
                        else:
                            st_shared_u32(dst_addr, Uint32(0))
                            st_shared_u32(dst_addr + Int32(4), Uint32(0))
                            st_shared_u32(dst_addr + Int32(8), Uint32(0))
                            st_shared_u32(dst_addr + Int32(12), Uint32(0))

    @cute.jit
    def _stage_slice(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        token_map: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        source_m_tile: Int32,
        m_half: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        valid_rows: Int32,
        k64_slice: Int32,
        input_k128_tiles: Int32,
        intermediate_tiles: Int32,
        packed_w13_tiles: Int32,
        gate_bounds=None,
        up_bounds=None,
        csf_value_offset=None,
        gate_base_word=None,
        up_base_word=None,
        stage_m: cutlass.Constexpr[int] = 0,
        stage_idx: Int32 | None = None,
        mbar_base=None,
        l2_policy=None,
    ):
        stage_rows = self.tile_m if cutlass.const_expr(stage_m == 0) else stage_m
        if cutlass.const_expr(stage_idx is not None):
            stage = stage_idx
        elif cutlass.const_expr(self.stages == 2):
            stage = k64_slice & Int32(1)
        else:
            stage = k64_slice % Int32(self.stages)
        stage_base = smem_base + stage * Int32(self.stage_bytes)
        a_base = stage_base + Int32(self.a_offset)
        sfa_base = stage_base + Int32(self.sfa_offset)
        gate_b_base = stage_base + Int32(self.gate_b_offset)
        up_b_base = stage_base + Int32(self.up_b_offset)
        gate_sfb_base = stage_base + Int32(self.gate_sfb_offset)
        up_sfb_base = stage_base + Int32(self.up_sfb_offset)

        physical_row_base = Int64(source_m_tile) * Int64(self.source_tile_m) + Int64(
            m_half * self.tile_m
        )
        words_per_token = input_k128_tiles * Int32(32)
        k128_slice = k64_slice >> Int32(1)
        k_half = k64_slice & Int32(1)

        # Gather the shared input representation through the published route
        # map.  Invalid tail rows may read token zero safely; no output is
        # published for them.
        tok_smem_base = smem_base + Int32(self.tok_smem_offset)
        for i in cutlass.range_constexpr(
            (stage_rows * 4 + self.threads_per_cta - 1) // self.threads_per_cta
        ):
            idx = tid + Int32(i * self.threads_per_cta)
            if idx < Int32(stage_rows * 4):
                row = idx >> Int32(2)
                vec = idx & Int32(3)
                if cutlass.const_expr(self.use_tok_smem):
                    tok = ld_shared_u32(tok_smem_base + (row << Int32(2))).to(Int32)
                else:
                    tok = Int32(0)
                    if row < valid_rows:
                        tok = token_map[physical_row_base + row].to(Int32)
                        if cutlass.const_expr(self.deterministic_output):
                            tok = tok // Int32(self.num_topk)
                physical_vec = (
                    vec ^ ((row >> Int32(1)) & Int32(3))
                    if cutlass.const_expr(self.a_row_stride == 64)
                    else (vec ^ (row & Int32(7)))
                )
                src_word = Int64(tok) * Int64(words_per_token) + Int64(
                    k64_slice * 16 + vec * 4
                )
                if cutlass.const_expr(self.tile_m == 16 and not self.w4a8_trellis):
                    cp_async4_shared_global_zfill(
                        a_base
                        + row * Int32(self.a_row_stride)
                        + (physical_vec << Int32(4)),
                        get_ptr_as_int64(packed_a_u32, src_word),
                        Int32(row < valid_rows),
                    )
                else:
                    cp_async4_shared_global(
                        a_base
                        + row * Int32(self.a_row_stride)
                        + (physical_vec << Int32(4)),
                        get_ptr_as_int64(packed_a_u32, src_word),
                    )

        stage_sfa = cutlass.Boolean(True)
        if cutlass.const_expr(self.fast_m128_src):
            stage_sfa = k_half == Int32(0)
        if stage_sfa and tid < Int32(stage_rows):
            if cutlass.const_expr(self.use_tok_smem):
                tok = ld_shared_u32(tok_smem_base + (tid << Int32(2))).to(Int32)
            else:
                tok = Int32(0)
                if tid < valid_rows:
                    tok = token_map[physical_row_base + tid].to(Int32)
                    if cutlass.const_expr(self.deterministic_output):
                        tok = tok // Int32(self.num_topk)
            sf_src = Int64(tok) * Int64(input_k128_tiles) * Int64(4) + Int64(
                k128_slice
            ) * Int64(4)
            if cutlass.const_expr(self.tile_m == 16 and not self.w4a8_trellis):
                cp_async_u32_shared_global_zfill(
                    sfa_base + (tid << Int32(2)),
                    get_ptr_as_int64(scale_storage, sf_src),
                    Int32(tid < valid_rows),
                )
            else:
                cp_async_u32_shared_global(
                    sfa_base + (tid << Int32(2)),
                    get_ptr_as_int64(scale_storage, sf_src),
                )

        input_k128_count = input_k128_tiles

        packed_parts = Int32(256 // self.tile_n)
        n128_parts = Int32(128 // self.tile_n)
        up_packed_tile = output_tile // packed_parts
        up_packed_half = output_tile % packed_parts
        gate_tile = output_tile + intermediate_tiles * n128_parts
        gate_packed_tile = gate_tile // packed_parts
        gate_packed_half = gate_tile % packed_parts

        up_tile = (
            expert_idx * packed_w13_tiles + up_packed_tile
        ) * input_k128_count + k128_slice
        gate_tile_idx = (
            expert_idx * packed_w13_tiles + gate_packed_tile
        ) * input_k128_count + k128_slice

        if cutlass.const_expr(self.w4a8_trellis):
            # Projection-major [proj][E][K16][N16] trellis windows (the
            # prepared trellis layout, shared with the micro kernel); stage
            # the four K16 rows of this K64 epoch for gate (projection 0)
            # and up (projection 1). B is fully scaled E4M3 after decode,
            # so the SFB regions stay unstaged.
            tr_n16_cnt = intermediate_tiles * Int32(8)
            tr_k16_stride = tr_n16_cnt * Int32(8 * self.trellis_bits)
            tr_eu = Int64(input_k128_tiles * Int32(8)) * Int64(tr_k16_stride)
            tr_w13_half = Int64(w13_rp.shape[0]) >> Int64(1)
            tr_common = (
                Int64(expert_idx) * tr_eu
                + Int64(k64_slice * Int32(4)) * Int64(tr_k16_stride)
                + Int64(output_tile * Int32(8)) * Int64(8 * self.trellis_bits)
            )
            _w4a8_stage_trellis_b_tile(
                w13_rp,
                gate_b_base,
                tr_common,
                tr_k16_stride,
                self.trellis_bits,
                tid,
                self.threads_per_cta,
                4,
            )
            _w4a8_stage_trellis_b_tile(
                w13_rp,
                up_b_base,
                tr_common + tr_w13_half,
                tr_k16_stride,
                self.trellis_bits,
                tid,
                self.threads_per_cta,
                4,
            )
        elif cutlass.const_expr(self.n64_repacked):
            total_k32 = input_k128_tiles * Int32(4)
            self._stage_n64_b_k64(
                w13_rp,
                gate_b_base,
                expert_idx,
                Int32(1),
                output_tile,
                k64_slice,
                intermediate_tiles,
                total_k32,
                tid,
                l2_policy,
            )
            self._stage_n64_b_k64(
                w13_rp,
                up_b_base,
                expert_idx,
                Int32(0),
                output_tile,
                k64_slice,
                intermediate_tiles,
                total_k32,
                tid,
                l2_policy,
            )
            if (not self.csf_inline and not self.fast_m128_src) or k_half == Int32(0):
                if cutlass.const_expr(self.csf_inline):
                    csf_storage = get_ptr_as_int64(w13_sfb_rp, Int32(0))
                    physical_tile = (
                        output_tile >> Int32(1)
                        if cutlass.const_expr(self.tile_n == 64)
                        else output_tile
                    )
                    csf_block = Int64(expert_idx) * Int64(
                        intermediate_tiles * Int32(2)
                    ) + Int64(physical_tile)
                    stage_inline_tile(
                        csf_storage,
                        (csf_block + Int64(intermediate_tiles)) * Int64(input_k128_tiles)
                        + Int64(k128_slice),
                        gate_sfb_base,
                        tid,
                        0,
                    )
                    stage_inline_tile(
                        csf_storage,
                        csf_block * Int64(input_k128_tiles) + Int64(k128_slice),
                        up_sfb_base,
                        tid,
                        32,
                    )
                else:
                    self._stage_n64_sfb(
                        w13_sfb_rp,
                        gate_sfb_base,
                        expert_idx,
                        Int32(1),
                        output_tile,
                        k128_slice,
                        intermediate_tiles,
                        total_k32,
                        tid,
                        gate_bounds,
                        csf_value_offset,
                        gate_base_word,
                    )
                    self._stage_n64_sfb(
                        w13_sfb_rp,
                        up_sfb_base,
                        expert_idx,
                        Int32(0),
                        output_tile,
                        k128_slice,
                        intermediate_tiles,
                        total_k32,
                        tid,
                        up_bounds,
                        csf_value_offset,
                        up_base_word,
                    )
        else:
            self._stage_b_half_k64(
                w13_rp,
                gate_b_base,
                Int64(gate_tile_idx) * Int64(4096),
                gate_packed_half,
                k_half,
                tid,
            )
            self._stage_b_half_k64(
                w13_rp,
                up_b_base,
                Int64(up_tile) * Int64(4096),
                up_packed_half,
                k_half,
                tid,
            )
            if not self.fast_m128_src or k_half == Int32(0):
                self._stage_sfb_half(
                    w13_sfb_rp,
                    gate_sfb_base,
                    Int64(gate_tile_idx) * Int64(256),
                    gate_packed_half,
                    tid,
                )
                self._stage_sfb_half(
                    w13_sfb_rp,
                    up_sfb_base,
                    Int64(up_tile) * Int64(256),
                    up_packed_half,
                    tid,
                )

    @cute.jit
    def _activated_value(
        self,
        gate: cutlass.Float32,
        up: cutlass.Float32,
        alpha_value: cutlass.Float32,
    ) -> cutlass.Float32:
        gate = alpha_value * gate
        up = alpha_value * up
        if cutlass.const_expr(self.has_swiglu_limit):
            limit = cutlass.Float32(self.swiglu_limit)
            gate = cutlass.min(gate, limit)
            up = cutlass.max(cutlass.min(up, limit), -limit)
        sigmoid = cute.arch.rcp_approx(
            cutlass.Float32(1.0) + cute.math.exp(-gate, fastmath=self.fast_math)
        )
        if cutlass.const_expr(self.is_situ):
            beta = cutlass.Float32(SITU_DEFAULT_BETA)
            linear_beta = cutlass.Float32(SITU_DEFAULT_LINEAR_BETA)
            situ_gate = (
                beta * cute.math.tanh(gate / beta, fastmath=self.fast_math) * sigmoid
            )
            situ_up = linear_beta * cute.math.tanh(
                up / linear_beta,
                fastmath=self.fast_math,
            )
            return situ_gate * situ_up
        return gate * sigmoid * up

    @cute.jit
    def _run_task(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        intermediate_u32: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        alpha: cute.Tensor,
        input_global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        trellis_rotations: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        source_m_tile: Int32,
        m_half: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        valid_rows: Int32,
        rows_capacity: Int32,
        input_k128_tiles: Int32,
        intermediate_tiles: Int32,
        packed_w13_tiles: Int32,
        compute_m: cutlass.Constexpr[int],
        transpose_grouped: cutlass.Constexpr = False,
    ):
        if cutlass.const_expr(transpose_grouped):
            assert (
                compute_m == 16
                and self.n64_repacked
                and not self.w4a8_trellis
                and not self.is_situ
            )
        lane = tid & Int32(31)
        q = lane >> Int32(2)
        c = lane & Int32(3)
        if cutlass.const_expr(self.w4a8_trellis):
            tr_ia, tr_ib, tr_s2 = _w4a8_trellis_lane_geom(lane, self.trellis_bits)
            trellis_lut_addr = Int64(smem_base + Int32(self.trellis_lut_offset))
            if cutlass.const_expr(self.trellis_direct_lut):
                trellis_lut_addr = trellis_lut.iterator.toint()

        gate_bounds, up_bounds = None, None
        gate_base_word, up_base_word = None, None
        csf_value_offset = None
        cache_k128_scales = self.fast_m128_src and not self.w4a8_trellis
        is_m128_n64 = self.tile_m == 128 and self.tile_n == 64
        is_m128_n128 = self.tile_m == 128 and self.tile_n == 128 and self.num_warps == 8
        warp_m = warp_idx >> Int32(2) if cutlass.const_expr(is_m128_n128) else Int32(0)
        warp_n = warp_idx & Int32(3) if cutlass.const_expr(is_m128_n128) else warp_idx
        m_blocks = (
            compute_m // 32 if cutlass.const_expr(is_m128_n128) else compute_m // 16
        )
        warp_row_base = (
            warp_m * Int32(compute_m // 2)
            if cutlass.const_expr(is_m128_n128)
            else Int32(0)
        )
        skip_tail_mma = cutlass.Boolean(False)
        if cutlass.const_expr(
            self.fast_m128_src and self.tile_n == 128 and self.n64_tail
        ):
            skip_tail_mma = (output_tile == intermediate_tiles - Int32(1)) and (
                warp_n >= Int32(2)
            )
        mbar_base = None
        l2_policy = None
        if cutlass.const_expr(self.use_l2_evict_b):
            l2_policy = create_l2_evict_first_policy()
        if cutlass.const_expr(self.use_tok_smem):
            tok_smem_base = smem_base + Int32(self.tok_smem_offset)
            physical_row_base_init = Int64(source_m_tile) * Int64(
                self.source_tile_m
            ) + Int64(m_half * self.tile_m)
            if tid < Int32(compute_m):
                tok_init = Int32(0)
                if tid < valid_rows:
                    tok_init = token_map[physical_row_base_init + Int64(tid)].to(Int32)
                    if cutlass.const_expr(self.deterministic_output):
                        tok_init = tok_init // Int32(self.num_topk)
                st_shared_u32(tok_smem_base + (tid << Int32(2)), Uint32(tok_init))
            cute.arch.sync_threads()
        if cutlass.const_expr(self.csf_inline):
            # Row bases are constant over the K sweep: load them once per task.
            csf_storage = get_ptr_as_int64(w13_sfb_rp, Int32(0))
            csf_blocks = Int64(intermediate_tiles * Int32(2))
            csf_tiles_bytes = (
                Int64(alpha.shape[0])
                * csf_blocks
                * Int64(input_k128_tiles)
                * Int64(_CSF_TILE_BYTES)
            )
            csf_raw = (
                csf_storage
                + csf_tiles_bytes
                + Int64(alpha.shape[0]) * csf_blocks * Int64(_CSF_BASE_BYTES)
            )
            csf_output_tile = (
                output_tile >> Int32(1)
                if cutlass.const_expr(self.tile_n == 64)
                else output_tile
            )
            if cutlass.const_expr(self.tile_n == 64):
                csf_slot = (
                    ((output_tile & Int32(1)) * Int32(2) + (warp_n >> Int32(1)))
                    * Int32(32)
                    + q * Int32(4)
                )
            else:
                csf_slot = warp_n * Int32(32) + q * Int32(4)
            csf_block = Int64(expert_idx) * csf_blocks + Int64(csf_output_tile)
            up_bases = inline_row_bases(
                csf_storage, csf_tiles_bytes, csf_block, csf_slot
            )
            gate_bases = inline_row_bases(
                csf_storage,
                csf_tiles_bytes,
                csf_block + Int64(intermediate_tiles),
                csf_slot,
            )

        input_k64_tiles = input_k128_tiles * Int32(2)
        no_tail_barrier = self.stages >= 3
        preload_slices = self.stages - 2 if no_tail_barrier else self.stages - 1
        for preload_slice in cutlass.range_constexpr(preload_slices):
            k64_slice = Int32(preload_slice)
            if k64_slice < input_k64_tiles:
                self._stage_slice(
                    packed_a_u32,
                    scale_storage,
                    w13_rp,
                    w13_sfb_rp,
                    token_map,
                    smem_base,
                    tid,
                    source_m_tile,
                    m_half,
                    expert_idx,
                    output_tile,
                    valid_rows,
                    k64_slice,
                    input_k128_tiles,
                    intermediate_tiles,
                    packed_w13_tiles,
                    gate_bounds,
                    up_bounds,
                    csf_value_offset,
                    gate_base_word,
                    up_base_word,
                    stage_m=compute_m,
                    stage_idx=Int32(preload_slice),
                    mbar_base=mbar_base,
                    l2_policy=l2_policy,
                )
            cute.arch.cp_async_commit_group()

        # Keep each MMA's four accumulator registers as an independent
        # fragment. A mutable M-fragment tuple avoids packing and unpacking
        # the complete live accumulator set around loop-carried values even
        # though every MMA consumes exactly four adjacent values.
        n_fragments = self.tile_n // 32
        if cutlass.const_expr(transpose_grouped):
            n_fragments = self.tile_n // 64
        gate_acc = tuple(
            tuple(
                cute.make_rmem_tensor((4,), cutlass.Float32)
                for _nt in range(n_fragments)
            )
            for _blk in range(m_blocks)
        )
        up_acc = tuple(
            tuple(
                cute.make_rmem_tensor((4,), cutlass.Float32)
                for _nt in range(n_fragments)
            )
            for _blk in range(m_blocks)
        )
        for blk in cutlass.range_constexpr(m_blocks):
            for nt in cutlass.range_constexpr(n_fragments):
                gate_acc[blk][nt].fill(0.0)
                up_acc[blk][nt].fill(0.0)
        cache_sfb = self.csf_inline or cache_k128_scales
        if cutlass.const_expr(cache_sfb):
            gate_scale_words = cute.make_rmem_tensor((n_fragments,), Uint32)
            up_scale_words = cute.make_rmem_tensor((n_fragments,), Uint32)
            gate_scale_words.fill(Uint32(0))
            up_scale_words.fill(Uint32(0))
        asc = cute.make_rmem_tensor((m_blocks,), Uint32)
        asc.fill(Uint32(0))
        k64_slice = Int32(0)
        stage = Int32(0)
        next_stage = Int32(preload_slices)
        stage_phase = Int32(0)
        while k64_slice < input_k64_tiles:
            stage_base = smem_base + stage * Int32(self.stage_bytes)
            a_base = stage_base + Int32(self.a_offset)
            sfa_base = stage_base + Int32(self.sfa_offset)
            gate_b_base = stage_base + Int32(self.gate_b_offset)
            up_b_base = stage_base + Int32(self.up_b_offset)
            gate_sfb_base = stage_base + Int32(self.gate_sfb_offset)
            up_sfb_base = stage_base + Int32(self.up_sfb_offset)

            next_slice = k64_slice + Int32(preload_slices)
            if next_slice < input_k64_tiles:
                self._stage_slice(
                    packed_a_u32,
                    scale_storage,
                    w13_rp,
                    w13_sfb_rp,
                    token_map,
                    smem_base,
                    tid,
                    source_m_tile,
                    m_half,
                    expert_idx,
                    output_tile,
                    valid_rows,
                    next_slice,
                    input_k128_tiles,
                    intermediate_tiles,
                    packed_w13_tiles,
                    gate_bounds,
                    up_bounds,
                    csf_value_offset,
                    gate_base_word,
                    up_base_word,
                    stage_m=compute_m,
                    stage_idx=next_stage,
                    mbar_base=mbar_base,
                    l2_policy=l2_policy,
                )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(preload_slices)
            cute.arch.sync_threads()

            if cutlass.const_expr(cache_sfb):
                if k64_slice & Int32(1) == Int32(0):
                    if cutlass.const_expr(self.csf_inline):
                        if not skip_tail_mma:
                            gw0, gw1, gw2, gw3 = inline_scale_words(
                                gate_sfb_base, gate_bases, csf_slot, csf_raw
                            )
                            uw0, uw1, uw2, uw3 = inline_scale_words(
                                up_sfb_base, up_bases, csf_slot, csf_raw
                            )
                            if cutlass.const_expr(self.tile_n == 64):
                                use_hi = (warp_n & Int32(1)) != Int32(0)
                                gate_scale_words[0] = Uint32(
                                    cutlass.select_(use_hi, gw2, gw0)
                                )
                                gate_scale_words[1] = Uint32(
                                    cutlass.select_(use_hi, gw3, gw1)
                                )
                                up_scale_words[0] = Uint32(
                                    cutlass.select_(use_hi, uw2, uw0)
                                )
                                up_scale_words[1] = Uint32(
                                    cutlass.select_(use_hi, uw3, uw1)
                                )
                            elif cutlass.const_expr(transpose_grouped):
                                use_odd = (lane & Int32(1)) != Int32(0)
                                gate_scale_words[0] = Uint32(
                                    cutlass.select_(use_odd, gw1, gw0)
                                )
                                gate_scale_words[1] = Uint32(
                                    cutlass.select_(use_odd, gw3, gw2)
                                )
                                up_scale_words[0] = Uint32(
                                    cutlass.select_(use_odd, uw1, uw0)
                                )
                                up_scale_words[1] = Uint32(
                                    cutlass.select_(use_odd, uw3, uw2)
                                )
                            else:
                                gate_scale_words[0] = gw0
                                gate_scale_words[1] = gw1
                                gate_scale_words[2] = gw2
                                gate_scale_words[3] = gw3
                                up_scale_words[0] = uw0
                                up_scale_words[1] = uw1
                                up_scale_words[2] = uw2
                                up_scale_words[3] = uw3
                    else:
                        # One native K128 word serves both K64 pipeline epochs.
                        if not skip_tail_mma:
                            for nt in cutlass.range_constexpr(n_fragments):
                                n8 = warp_n * Int32(n_fragments) + Int32(nt)
                                if cutlass.const_expr(transpose_grouped):
                                    n8 = (
                                        warp_n * Int32(4)
                                        + Int32(nt * 2)
                                        + (lane & Int32(1))
                                    )
                                scale_offset = (n8 * Int32(8) + q) << Int32(2)
                                gate_scale_words[nt] = ld_shared_u32(
                                    gate_sfb_base + scale_offset
                                )
                                up_scale_words[nt] = ld_shared_u32(
                                    up_sfb_base + scale_offset
                                )
            scale_shift = Uint32(k64_slice & Int32(1)) * Uint32(16)
            if not skip_tail_mma:
                if cutlass.const_expr(cache_k128_scales):
                    if k64_slice & Int32(1) == Int32(0):
                        for blk in cutlass.range_constexpr(m_blocks):
                            sf_row = (
                                warp_row_base
                                + Int32(blk * 16)
                                + q
                                + ((lane & Int32(1)) << Int32(3))
                            )
                            asc[blk] = ld_shared_u32(sfa_base + (sf_row << Int32(2)))
                else:
                    for blk in cutlass.range_constexpr(m_blocks):
                        sf_row = (
                            warp_row_base
                            + Int32(blk * 16)
                            + q
                            + ((lane & Int32(1)) << Int32(3))
                        )
                        if cutlass.const_expr(transpose_grouped):
                            sf_row = q
                        asc[blk] = (
                            ld_shared_u32(sfa_base + (sf_row << Int32(2)))
                            >> scale_shift
                        )

                for kb in cutlass.range_constexpr(2):
                    u_phys = (
                        (Int32(kb * 2) + (c >> Int32(1))) ^ (q >> Int32(1))
                        if cutlass.const_expr(self.a_row_stride == 64)
                        else ((Int32(kb * 2) + (c >> Int32(1))) ^ q)
                    )
                    b_words_per_warp = self.tile_n // 32
                    gate_b0 = cute.make_rmem_tensor((b_words_per_warp,), Uint32)
                    gate_b1 = cute.make_rmem_tensor((b_words_per_warp,), Uint32)
                    up_b0 = cute.make_rmem_tensor((b_words_per_warp,), Uint32)
                    up_b1 = cute.make_rmem_tensor((b_words_per_warp,), Uint32)
                    if cutlass.const_expr(self.w4a8_trellis):
                        for th in cutlass.range_constexpr(2):
                            tr_n16 = warp_n * Int32(2) + Int32(th)
                            tr_b0 = (Int32(kb * 16) + tr_n16) * Int32(
                                8 * self.trellis_bits
                            )
                            g_lo0, g_lo1, g_hi0, g_hi1 = _w4a8_trellis_pair_words_both(
                                gate_b_base,
                                lane,
                                tr_b0,
                                tr_b0 + Int32(64 * self.trellis_bits),
                                tr_ia,
                                tr_ib,
                                tr_s2,
                                self.trellis_bits,
                                trellis_lut_addr,
                                not self.trellis_direct_lut,
                                self.trellis_direct_lut,
                            )
                            gate_b0[th * 2] = g_lo0
                            gate_b1[th * 2] = g_lo1
                            gate_b0[th * 2 + 1] = g_hi0
                            gate_b1[th * 2 + 1] = g_hi1
                            u_lo0, u_lo1, u_hi0, u_hi1 = _w4a8_trellis_pair_words_both(
                                up_b_base,
                                lane,
                                tr_b0,
                                tr_b0 + Int32(64 * self.trellis_bits),
                                tr_ia,
                                tr_ib,
                                tr_s2,
                                self.trellis_bits,
                                trellis_lut_addr,
                                not self.trellis_direct_lut,
                                self.trellis_direct_lut,
                            )
                            up_b0[th * 2] = u_lo0
                            up_b1[th * 2] = u_lo1
                            up_b0[th * 2 + 1] = u_hi0
                            up_b1[th * 2 + 1] = u_hi1
                    elif cutlass.const_expr(self.tile_n == 64):
                        b_off = (
                            ((Int32(kb * 2) + (warp_n >> Int32(1))) * Int32(32) + lane)
                            << Int32(4)
                        ) + ((warp_n & Int32(1)) << Int32(3))
                        gw0, gw1 = ld_shared_v2_u32(gate_b_base + b_off)
                        uw0, uw1 = ld_shared_v2_u32(up_b_base + b_off)
                        gate_b0[0], gate_b1[0] = e2m1x8_to_qmma_e2m1x8(gw0)
                        gate_b0[1], gate_b1[1] = e2m1x8_to_qmma_e2m1x8(gw1)
                        up_b0[0], up_b1[0] = e2m1x8_to_qmma_e2m1x8(uw0)
                        up_b0[1], up_b1[1] = e2m1x8_to_qmma_e2m1x8(uw1)
                    else:
                        gw0, gw1, gw2, gw3 = ld_shared_v4_u32(
                            gate_b_base
                            + (
                                ((Int32(kb * 4) + warp_n) * Int32(32) + lane)
                                << Int32(4)
                            )
                        )
                        uw0, uw1, uw2, uw3 = ld_shared_v4_u32(
                            up_b_base
                            + (
                                ((Int32(kb * 4) + warp_n) * Int32(32) + lane)
                                << Int32(4)
                            )
                        )
                        gate_words = cute.make_rmem_tensor((4,), Uint32)
                        up_words = cute.make_rmem_tensor((4,), Uint32)
                        gate_words[0] = gw0
                        gate_words[1] = gw1
                        gate_words[2] = gw2
                        gate_words[3] = gw3
                        up_words[0] = uw0
                        up_words[1] = uw1
                        up_words[2] = uw2
                        up_words[3] = uw3
                        for nt in cutlass.range_constexpr(b_words_per_warp):
                            gate_b0[nt], gate_b1[nt] = e2m1x8_to_qmma_e2m1x8(
                                gate_words[nt]
                            )
                            up_b0[nt], up_b1[nt] = e2m1x8_to_qmma_e2m1x8(up_words[nt])

                    if cutlass.const_expr(is_m128_n64):
                        # Stream one M16 A-fragment at a time so only 4 A regs
                        # stay live (instead of 32) and ld.shared overlaps MMAs.
                        g_sfb0 = gate_scale_words[0] >> scale_shift
                        g_sfb1 = gate_scale_words[1] >> scale_shift
                        u_sfb0 = up_scale_words[0] >> scale_shift
                        u_sfb1 = up_scale_words[1] >> scale_shift
                        for blk in cutlass.range_constexpr(m_blocks):
                            a_lo = (
                                a_base
                                + Int32(blk * 16 * 64)
                                + (q << Int32(6))
                                + (u_phys << Int32(4))
                                + ((c & Int32(1)) << Int32(3))
                            )
                            a0, a2 = ld_shared_v2_u32(a_lo)
                            a1, a3 = ld_shared_v2_u32(a_lo + Int32(8 * 64))
                            asc_val = asc[blk] >> scale_shift
                            for nt in cutlass.range_constexpr(2):
                                gate_sfb = (
                                    g_sfb0 if cutlass.const_expr(nt == 0) else g_sfb1
                                )
                                up_sfb = (
                                    u_sfb0 if cutlass.const_expr(nt == 0) else u_sfb1
                                )
                                gate_fragment = gate_acc[blk][nt]
                                g0, g1, g2, g3 = mxfp8_mma_m16n8k32_f32_e2m1(
                                    gate_fragment[0],
                                    gate_fragment[1],
                                    gate_fragment[2],
                                    gate_fragment[3],
                                    a0,
                                    a1,
                                    a2,
                                    a3,
                                    gate_b0[nt],
                                    gate_b1[nt],
                                    asc_val,
                                    gate_sfb,
                                    bid_a=kb,
                                    bid_b=kb,
                                )
                                gate_fragment[0] = g0
                                gate_fragment[1] = g1
                                gate_fragment[2] = g2
                                gate_fragment[3] = g3
                                up_fragment = up_acc[blk][nt]
                                u0, u1, u2, u3 = mxfp8_mma_m16n8k32_f32_e2m1(
                                    up_fragment[0],
                                    up_fragment[1],
                                    up_fragment[2],
                                    up_fragment[3],
                                    a0,
                                    a1,
                                    a2,
                                    a3,
                                    up_b0[nt],
                                    up_b1[nt],
                                    asc_val,
                                    up_sfb,
                                    bid_a=kb,
                                    bid_b=kb,
                                )
                                up_fragment[0] = u0
                                up_fragment[1] = u1
                                up_fragment[2] = u2
                                up_fragment[3] = u3
                    else:
                        a_frag = cute.make_rmem_tensor((m_blocks, 4), Uint32)
                        for blk in cutlass.range_constexpr(m_blocks):
                            a_lo = (
                                a_base
                                + (warp_row_base + Int32(blk * 16))
                                * Int32(self.a_row_stride)
                                + (
                                    (q << Int32(6))
                                    if cutlass.const_expr(self.a_row_stride == 64)
                                    else (q << Int32(7))
                                )
                                + (u_phys << Int32(4))
                                + ((c & Int32(1)) << Int32(3))
                            )
                            a0, a2 = ld_shared_v2_u32(a_lo)
                            if cutlass.const_expr(transpose_grouped):
                                a1, a3 = a0, a2
                            else:
                                a1, a3 = ld_shared_v2_u32(
                                    a_lo + Int32(8 * self.a_row_stride)
                                )
                            a_frag[blk, 0] = a0
                            a_frag[blk, 1] = a1
                            a_frag[blk, 2] = a2
                            a_frag[blk, 3] = a3
                        for nt in cutlass.range_constexpr(n_fragments):
                            n8 = warp_n * Int32(n_fragments) + Int32(nt)
                            gb0 = gate_b0[nt]
                            gb1 = gate_b1[nt]
                            ub0 = up_b0[nt]
                            ub1 = up_b1[nt]
                            if cutlass.const_expr(transpose_grouped):
                                n8 = (
                                    warp_n * Int32(4)
                                    + Int32(nt * 2)
                                    + (lane & Int32(1))
                                )
                                gb0 = gate_b0[nt * 2]
                                gb1 = gate_b0[nt * 2 + 1]
                                gb2 = gate_b1[nt * 2]
                                gb3 = gate_b1[nt * 2 + 1]
                                ub0 = up_b0[nt * 2]
                                ub1 = up_b0[nt * 2 + 1]
                                ub2 = up_b1[nt * 2]
                                ub3 = up_b1[nt * 2 + 1]
                            gate_sfb = Uint32(0x7F7F7F7F)
                            up_sfb = Uint32(0x7F7F7F7F)
                            if cutlass.const_expr(cache_sfb):
                                gate_sfb = gate_scale_words[nt] >> scale_shift
                                up_sfb = up_scale_words[nt] >> scale_shift
                            elif cutlass.const_expr(not self.w4a8_trellis):
                                gate_sfb = (
                                    ld_shared_u32(
                                        gate_sfb_base
                                        + ((n8 * Int32(8) + q) << Int32(2))
                                    )
                                    >> scale_shift
                                )
                                up_sfb = (
                                    ld_shared_u32(
                                        up_sfb_base + ((n8 * Int32(8) + q) << Int32(2))
                                    )
                                    >> scale_shift
                                )
                            for blk in cutlass.range_constexpr(m_blocks):
                                asc_val = (
                                    asc[blk] >> scale_shift
                                    if cutlass.const_expr(cache_k128_scales)
                                    else asc[blk]
                                )
                                gate_fragment = gate_acc[blk][nt]
                                if cutlass.const_expr(transpose_grouped):
                                    g0, g1, g2, g3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                        gate_fragment[0],
                                        gate_fragment[1],
                                        gate_fragment[2],
                                        gate_fragment[3],
                                        gb0,
                                        gb1,
                                        gb2,
                                        gb3,
                                        a_frag[blk, 0],
                                        a_frag[blk, 2],
                                        gate_sfb,
                                        asc_val,
                                        bid_a=kb,
                                        bid_b=kb,
                                    )
                                elif cutlass.const_expr(self.w4a8_trellis):
                                    g0, g1, g2, g3 = mxfp8_mma_m16n8k32_f32_e4m3(
                                        gate_fragment[0],
                                        gate_fragment[1],
                                        gate_fragment[2],
                                        gate_fragment[3],
                                        a_frag[blk, 0],
                                        a_frag[blk, 1],
                                        a_frag[blk, 2],
                                        a_frag[blk, 3],
                                        gb0,
                                        gb1,
                                        asc_val,
                                        gate_sfb,
                                        bid_a=kb,
                                        bid_b=kb,
                                    )
                                else:
                                    g0, g1, g2, g3 = mxfp8_mma_m16n8k32_f32_e2m1(
                                        gate_fragment[0],
                                        gate_fragment[1],
                                        gate_fragment[2],
                                        gate_fragment[3],
                                        a_frag[blk, 0],
                                        a_frag[blk, 1],
                                        a_frag[blk, 2],
                                        a_frag[blk, 3],
                                        gb0,
                                        gb1,
                                        asc_val,
                                        gate_sfb,
                                        bid_a=kb,
                                        bid_b=kb,
                                    )
                                gate_fragment[0] = g0
                                gate_fragment[1] = g1
                                gate_fragment[2] = g2
                                gate_fragment[3] = g3
                                up_fragment = up_acc[blk][nt]
                                if cutlass.const_expr(transpose_grouped):
                                    u0, u1, u2, u3 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                        up_fragment[0],
                                        up_fragment[1],
                                        up_fragment[2],
                                        up_fragment[3],
                                        ub0,
                                        ub1,
                                        ub2,
                                        ub3,
                                        a_frag[blk, 0],
                                        a_frag[blk, 2],
                                        up_sfb,
                                        asc_val,
                                        bid_a=kb,
                                        bid_b=kb,
                                    )
                                elif cutlass.const_expr(self.w4a8_trellis):
                                    u0, u1, u2, u3 = mxfp8_mma_m16n8k32_f32_e4m3(
                                        up_fragment[0],
                                        up_fragment[1],
                                        up_fragment[2],
                                        up_fragment[3],
                                        a_frag[blk, 0],
                                        a_frag[blk, 1],
                                        a_frag[blk, 2],
                                        a_frag[blk, 3],
                                        ub0,
                                        ub1,
                                        asc_val,
                                        up_sfb,
                                        bid_a=kb,
                                        bid_b=kb,
                                    )
                                else:
                                    u0, u1, u2, u3 = mxfp8_mma_m16n8k32_f32_e2m1(
                                        up_fragment[0],
                                        up_fragment[1],
                                        up_fragment[2],
                                        up_fragment[3],
                                        a_frag[blk, 0],
                                        a_frag[blk, 1],
                                        a_frag[blk, 2],
                                        a_frag[blk, 3],
                                        ub0,
                                        ub1,
                                        asc_val,
                                        up_sfb,
                                        bid_a=kb,
                                        bid_b=kb,
                                    )
                                up_fragment[0] = u0
                                up_fragment[1] = u1
                                up_fragment[2] = u2
                                up_fragment[3] = u3

            if cutlass.const_expr(not no_tail_barrier):
                cute.arch.sync_threads()
            k64_slice += Int32(1)
            stage += Int32(1)
            if stage == Int32(self.stages):
                stage = Int32(0)
                stage_phase = stage_phase ^ Int32(1)
            next_stage += Int32(1)
            if next_stage == Int32(self.stages):
                next_stage = Int32(0)

        # The pipeline region aliases the activation staging tile below. The
        # final (possibly empty) committed group must be fully retired before
        # those shared addresses are repurposed by ordinary stores.
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        scale_expert = expert_idx
        if cutlass.const_expr(input_global_scale.shape[0] == 1):
            scale_expert = Int32(0)
        alpha_value = alpha[expert_idx].to(cutlass.Float32) * input_global_scale[
            scale_expert
        ].to(cutlass.Float32)
        epilogue_base = smem_base
        col_base = warp_n * Int32((self.tile_n // 32) * 8) + (c << Int32(1))
        if cutlass.const_expr(transpose_grouped):
            for transpose_nt in cutlass.range_constexpr(n_fragments):
                transpose_gate = gate_acc[0][transpose_nt]
                transpose_up = up_acc[0][transpose_nt]
                transpose_gate_peer = (
                    cute.arch.shuffle_sync_bfly(transpose_gate[0], offset=4),
                    cute.arch.shuffle_sync_bfly(transpose_gate[1], offset=4),
                    cute.arch.shuffle_sync_bfly(transpose_gate[2], offset=4),
                    cute.arch.shuffle_sync_bfly(transpose_gate[3], offset=4),
                )
                transpose_up_peer = (
                    cute.arch.shuffle_sync_bfly(transpose_up[0], offset=4),
                    cute.arch.shuffle_sync_bfly(transpose_up[1], offset=4),
                    cute.arch.shuffle_sync_bfly(transpose_up[2], offset=4),
                    cute.arch.shuffle_sync_bfly(transpose_up[3], offset=4),
                )
                if (q & Int32(1)) == Int32(0):
                    for transpose_row_part in cutlass.range_constexpr(2):
                        transpose_row = c * Int32(2) + Int32(transpose_row_part)
                        if transpose_row < valid_rows:
                            for transpose_half in cutlass.range_constexpr(2):
                                transpose_col = (
                                    warp_idx * Int32(32)
                                    + Int32(transpose_nt * 16 + transpose_half * 8)
                                    + q
                                )
                                transpose_index = (
                                    transpose_half * 2 + transpose_row_part
                                )
                                transpose_first = self._activated_value(
                                    transpose_gate[transpose_index],
                                    transpose_up[transpose_index],
                                    alpha_value,
                                )
                                transpose_second = self._activated_value(
                                    transpose_gate_peer[transpose_index],
                                    transpose_up_peer[transpose_index],
                                    alpha_value,
                                )
                                st_shared_u32(
                                    epilogue_base
                                    + (
                                        transpose_row * Int32(self.tile_n)
                                        + transpose_col
                                    )
                                    * Int32(2),
                                    pack_f32x2_to_bfloat2(
                                        transpose_first, transpose_second
                                    ),
                                )
        elif cutlass.const_expr(self.w4a8_trellis):
            # Trellis activation boundary: raw alpha-scaled projections into
            # two shared tiles, per-row H128 + per-expert rotations + gated
            # activation + down scale + H128, then the shared requantization
            # below reads the rotated result in place.
            up_tile_base = smem_base + Int32(self.tile_m * self.tile_n * 2)
            for nt in cutlass.range_constexpr(n_fragments):
                col = col_base + Int32(nt * 8)
                for blk in cutlass.range_constexpr(compute_m // 16):
                    gate_fragment = gate_acc[blk][nt]
                    up_fragment = up_acc[blk][nt]
                    row_lo = Int32(blk * 16) + q
                    row_hi = row_lo + Int32(8)
                    st_shared_u32(
                        epilogue_base + (row_lo * Int32(self.tile_n) + col) * Int32(2),
                        pack_f32x2_to_bfloat2(
                            alpha_value * gate_fragment[0],
                            alpha_value * gate_fragment[1],
                        ),
                    )
                    st_shared_u32(
                        epilogue_base + (row_hi * Int32(self.tile_n) + col) * Int32(2),
                        pack_f32x2_to_bfloat2(
                            alpha_value * gate_fragment[2],
                            alpha_value * gate_fragment[3],
                        ),
                    )
                    st_shared_u32(
                        up_tile_base + (row_lo * Int32(self.tile_n) + col) * Int32(2),
                        pack_f32x2_to_bfloat2(
                            alpha_value * up_fragment[0],
                            alpha_value * up_fragment[1],
                        ),
                    )
                    st_shared_u32(
                        up_tile_base + (row_hi * Int32(self.tile_n) + col) * Int32(2),
                        pack_f32x2_to_bfloat2(
                            alpha_value * up_fragment[2],
                            alpha_value * up_fragment[3],
                        ),
                    )
            cute.arch.sync_threads()
            tr_isz = intermediate_tiles * Int32(128)
            tr_col = output_tile * Int32(128) + lane * Int32(4)
            tr_seg = (
                Int32(6)
                if cutlass.const_expr(self.trellis_intermediate_hadamard)
                else Int32(3)
            )
            tr_rot = expert_idx * (tr_seg * tr_isz) + tr_col
            rg0 = cutlass.Float32(trellis_rotations[tr_rot])
            rg1 = cutlass.Float32(trellis_rotations[tr_rot + Int32(1)])
            rg2 = cutlass.Float32(trellis_rotations[tr_rot + Int32(2)])
            rg3 = cutlass.Float32(trellis_rotations[tr_rot + Int32(3)])
            ru0 = cutlass.Float32(trellis_rotations[tr_rot + tr_isz])
            ru1 = cutlass.Float32(trellis_rotations[tr_rot + tr_isz + Int32(1)])
            ru2 = cutlass.Float32(trellis_rotations[tr_rot + tr_isz + Int32(2)])
            ru3 = cutlass.Float32(trellis_rotations[tr_rot + tr_isz + Int32(3)])
            sd_base = tr_rot + tr_isz + tr_isz
            sd0 = cutlass.Float32(trellis_rotations[sd_base])
            sd1 = cutlass.Float32(trellis_rotations[sd_base + Int32(1)])
            sd2 = cutlass.Float32(trellis_rotations[sd_base + Int32(2)])
            sd3 = cutlass.Float32(trellis_rotations[sd_base + Int32(3)])
            unit_alpha = cutlass.Float32(1.0)
            tr_chunk = lane >> Int32(3)
            tr_chunk_lane = lane & Int32(7)
            tr_slot = tr_chunk & Int32(1)
            for row_it in cutlass.range_constexpr(self.tile_m // self.num_warps):
                seam_row = warp_idx * Int32(self.tile_m // self.num_warps) + Int32(
                    row_it
                )
                row_addr = epilogue_base + (
                    seam_row * Int32(self.tile_n) + lane * Int32(4)
                ) * Int32(2)
                up_addr = up_tile_base + (
                    seam_row * Int32(self.tile_n) + lane * Int32(4)
                ) * Int32(2)
                if cutlass.const_expr(self.trellis_intermediate_hadamard):
                    aa0 = cutlass.Float32(0.0)
                    aa1 = cutlass.Float32(0.0)
                    bb0 = cutlass.Float32(0.0)
                    bb1 = cutlass.Float32(0.0)
                    for _pb in cutlass.range_constexpr(2):
                        tr_ci = (
                            Int32(_pb * 64)
                            + ((tr_chunk >> Int32(1)) << Int32(5))
                            + tr_chunk_lane * Int32(4)
                        )
                        src_base = epilogue_base + (
                            seam_row * Int32(self.tile_n) + tr_ci
                        ) * Int32(2)
                        if tr_slot != Int32(0):
                            src_base = up_tile_base + (
                                seam_row * Int32(self.tile_n) + tr_ci
                            ) * Int32(2)
                        p0 = ld_shared_bf16_to_f32(src_base)
                        p1 = ld_shared_bf16_to_f32(src_base + Int32(2))
                        p2 = ld_shared_bf16_to_f32(src_base + Int32(4))
                        p3 = ld_shared_bf16_to_f32(src_base + Int32(6))
                        h0, h1, h2, h3 = _w4a8_had128_quad(p0, p1, p2, p3, lane)
                        tr_coord = output_tile * Int32(128) + tr_ci
                        tr_scale = (
                            expert_idx * (Int32(6) * tr_isz)
                            + tr_slot * tr_isz
                            + tr_coord
                        )
                        h0 = h0 * cutlass.Float32(trellis_rotations[tr_scale])
                        h1 = h1 * cutlass.Float32(
                            trellis_rotations[tr_scale + Int32(1)]
                        )
                        h2 = h2 * cutlass.Float32(
                            trellis_rotations[tr_scale + Int32(2)]
                        )
                        h3 = h3 * cutlass.Float32(
                            trellis_rotations[tr_scale + Int32(3)]
                        )
                        h0, h1, h2, h3 = _w4a8_had128_quad(h0, h1, h2, h3, lane)
                        tr_sign = (
                            expert_idx * (Int32(6) * tr_isz)
                            + Int32(3) * tr_isz
                            + output_tile * Int32(256)
                            + Int32(_pb * 128)
                            + lane * Int32(4)
                        )
                        h0 = h0 * cutlass.Float32(trellis_rotations[tr_sign])
                        h1 = h1 * cutlass.Float32(trellis_rotations[tr_sign + Int32(1)])
                        h2 = h2 * cutlass.Float32(trellis_rotations[tr_sign + Int32(2)])
                        h3 = h3 * cutlass.Float32(trellis_rotations[tr_sign + Int32(3)])
                        s0 = self._activated_value(h0, h1, unit_alpha)
                        s1 = self._activated_value(h2, h3, unit_alpha)
                        if cutlass.const_expr(_pb == 0):
                            aa0 = s0
                            aa1 = s1
                        else:
                            bb0 = s0
                            bb1 = s1
                    src0 = (lane & Int32(15)) << Int32(1)
                    src1 = src0 + Int32(1)
                    av0 = cute.arch.shuffle_sync(aa0, src0)
                    av1 = cute.arch.shuffle_sync(aa1, src0)
                    av2 = cute.arch.shuffle_sync(aa0, src1)
                    av3 = cute.arch.shuffle_sync(aa1, src1)
                    bv0 = cute.arch.shuffle_sync(bb0, src0)
                    bv1 = cute.arch.shuffle_sync(bb1, src0)
                    bv2 = cute.arch.shuffle_sync(bb0, src1)
                    bv3 = cute.arch.shuffle_sync(bb1, src1)
                    o0 = av0
                    o1 = av1
                    o2 = av2
                    o3 = av3
                    if lane >= Int32(16):
                        o0 = bv0
                        o1 = bv1
                        o2 = bv2
                        o3 = bv3
                    tr_col = output_tile * Int32(128) + lane * Int32(4)
                    tr_ub = (
                        expert_idx * (Int32(6) * tr_isz) + Int32(5) * tr_isz + tr_col
                    )
                    o0 = o0 * cutlass.Float32(trellis_rotations[tr_ub])
                    o1 = o1 * cutlass.Float32(trellis_rotations[tr_ub + Int32(1)])
                    o2 = o2 * cutlass.Float32(trellis_rotations[tr_ub + Int32(2)])
                    o3 = o3 * cutlass.Float32(trellis_rotations[tr_ub + Int32(3)])
                    o0, o1, o2, o3 = _w4a8_had128_quad(o0, o1, o2, o3, lane)
                    tr_dn = (
                        expert_idx * (Int32(6) * tr_isz) + Int32(2) * tr_isz + tr_col
                    )
                    o0 = o0 * cutlass.Float32(trellis_rotations[tr_dn])
                    o1 = o1 * cutlass.Float32(trellis_rotations[tr_dn + Int32(1)])
                    o2 = o2 * cutlass.Float32(trellis_rotations[tr_dn + Int32(2)])
                    o3 = o3 * cutlass.Float32(trellis_rotations[tr_dn + Int32(3)])
                    o0, o1, o2, o3 = _w4a8_had128_quad(o0, o1, o2, o3, lane)
                    st_shared_u32(row_addr, pack_f32x2_to_bfloat2(o0, o1))
                    st_shared_u32(row_addr + Int32(4), pack_f32x2_to_bfloat2(o2, o3))
                else:
                    g0 = ld_shared_bf16_to_f32(row_addr)
                    g1 = ld_shared_bf16_to_f32(row_addr + Int32(2))
                    g2 = ld_shared_bf16_to_f32(row_addr + Int32(4))
                    g3 = ld_shared_bf16_to_f32(row_addr + Int32(6))
                    u0 = ld_shared_bf16_to_f32(up_addr)
                    u1 = ld_shared_bf16_to_f32(up_addr + Int32(2))
                    u2 = ld_shared_bf16_to_f32(up_addr + Int32(4))
                    u3 = ld_shared_bf16_to_f32(up_addr + Int32(6))
                    gh0, gh1, gh2, gh3 = _w4a8_had128_quad(g0, g1, g2, g3, lane)
                    uh0, uh1, uh2, uh3 = _w4a8_had128_quad(u0, u1, u2, u3, lane)
                    a0 = self._activated_value(gh0 * rg0, uh0 * ru0, unit_alpha) * sd0
                    a1 = self._activated_value(gh1 * rg1, uh1 * ru1, unit_alpha) * sd1
                    a2 = self._activated_value(gh2 * rg2, uh2 * ru2, unit_alpha) * sd2
                    a3 = self._activated_value(gh3 * rg3, uh3 * ru3, unit_alpha) * sd3
                    o0, o1, o2, o3 = _w4a8_had128_quad(a0, a1, a2, a3, lane)
                    st_shared_u32(row_addr, pack_f32x2_to_bfloat2(o0, o1))
                    st_shared_u32(row_addr + Int32(4), pack_f32x2_to_bfloat2(o2, o3))
        else:
            for nt in cutlass.range_constexpr(n_fragments):
                epi_col = col_base + Int32(nt * 8)
                for blk in cutlass.range_constexpr(m_blocks):
                    row_lo = warp_row_base + Int32(blk * 16) + q
                    row_hi = row_lo + Int32(8)
                    if skip_tail_mma:
                        st_shared_u32(
                            epilogue_base
                            + (row_lo * Int32(self.tile_n) + epi_col) * Int32(2),
                            Uint32(0),
                        )
                        st_shared_u32(
                            epilogue_base
                            + (row_hi * Int32(self.tile_n) + epi_col) * Int32(2),
                            Uint32(0),
                        )
                    else:
                        gate_fragment = gate_acc[blk][nt]
                        up_fragment = up_acc[blk][nt]
                        act0 = self._activated_value(
                            gate_fragment[0], up_fragment[0], alpha_value
                        )
                        act1 = self._activated_value(
                            gate_fragment[1], up_fragment[1], alpha_value
                        )
                        act2 = self._activated_value(
                            gate_fragment[2], up_fragment[2], alpha_value
                        )
                        act3 = self._activated_value(
                            gate_fragment[3], up_fragment[3], alpha_value
                        )
                        st_shared_u32(
                            epilogue_base
                            + (row_lo * Int32(self.tile_n) + epi_col) * Int32(2),
                            pack_f32x2_to_bfloat2(act0, act1),
                        )
                        st_shared_u32(
                            epilogue_base
                            + (row_hi * Int32(self.tile_n) + epi_col) * Int32(2),
                            pack_f32x2_to_bfloat2(act2, act3),
                        )

        cute.arch.sync_threads()

        physical_row_base = Int64(source_m_tile) * Int64(self.source_tile_m) + Int64(
            m_half * self.tile_m
        )
        words_per_row = intermediate_tiles * Int32(32)
        if cutlass.const_expr(is_m128_n64):
            subgroup_lane = tid & Int32(3)
            rows_per_iter = self.threads_per_cta // 4
            row_iters = (compute_m + rows_per_iter - 1) // rows_per_iter
            intermediate_u16 = cute.recast_tensor(intermediate_u32, Uint16)
            physical_tile = output_tile >> Int32(1)
            packed_half = output_tile & Int32(1)
            for row_iter in cutlass.range_constexpr(row_iters):
                row = (tid >> Int32(2)) + Int32(row_iter * rows_per_iter)
                warp_first_row = warp_idx * Int32(8) + Int32(row_iter * rows_per_iter)
                if warp_first_row < valid_rows:
                    scale_word = Uint32(0)
                    for block in cutlass.range_constexpr(2):
                        values = cute.make_rmem_tensor((8,), cutlass.Float32)
                        block_max = cutlass.Float32(0.0)
                        if row < valid_rows:
                            w0, w1, w2, w3 = ld_shared_v4_u32(
                                epilogue_base
                                + (
                                    row * Int32(64)
                                    + Int32(block * 32)
                                    + subgroup_lane * Int32(8)
                                )
                                * Int32(2)
                            )
                            values[0] = u32_as_f32(w0 << Uint32(16))
                            values[1] = u32_as_f32(w0 & Uint32(0xFFFF0000))
                            values[2] = u32_as_f32(w1 << Uint32(16))
                            values[3] = u32_as_f32(w1 & Uint32(0xFFFF0000))
                            values[4] = u32_as_f32(w2 << Uint32(16))
                            values[5] = u32_as_f32(w2 & Uint32(0xFFFF0000))
                            values[6] = u32_as_f32(w3 << Uint32(16))
                            values[7] = u32_as_f32(w3 & Uint32(0xFFFF0000))
                            for elem in cutlass.range_constexpr(8):
                                block_max = fmax_f32(block_max, fabs_f32(values[elem]))
                        else:
                            for elem in cutlass.range_constexpr(8):
                                values[elem] = cutlass.Float32(0.0)
                        for shift in cutlass.range_constexpr(2):
                            block_max = fmax_f32(
                                block_max,
                                cute.arch.shuffle_sync_bfly(
                                    block_max, offset=1 << shift
                                ),
                            )
                        _, scale_byte = pow2_ceil_ue8m0(
                            block_max * cutlass.Float32(1.0 / FLOAT8_E4M3_MAX)
                        )
                        inv_scale = ue8m0_to_output_scale(scale_byte)
                        dst_word = (
                            (physical_row_base + Int64(row)) * Int64(words_per_row)
                            + Int64(output_tile * Int32(16))
                            + Int64(block * 8)
                            + Int64(subgroup_lane * Int32(2))
                        )
                        if row < valid_rows:
                            for word in cutlass.range_constexpr(2):
                                intermediate_u32[dst_word + Int64(word)] = (
                                    cvt_f32x4_to_e4m3x4(
                                        values[word * 4] * inv_scale,
                                        values[word * 4 + 1] * inv_scale,
                                        values[word * 4 + 2] * inv_scale,
                                        values[word * 4 + 3] * inv_scale,
                                    )
                                )
                        scale_word = scale_word | (
                            (scale_byte & Uint32(0xFF)) << Uint32(block * 8)
                        )
                    if row < valid_rows and subgroup_lane == Int32(0):
                        sf_base = Int64(rows_capacity) * Int64(words_per_row)
                        sf_u16_idx = (
                            sf_base
                            + Int64(physical_tile) * Int64(rows_capacity)
                            + physical_row_base
                            + Int64(row)
                        ) * Int64(2) + Int64(packed_half)
                        intermediate_u16[sf_u16_idx] = Uint16(
                            scale_word & Uint32(0xFFFF)
                        )
        elif cutlass.const_expr(
            self.n64_repacked and self.tile_m == 64 and not self.w4a8_trellis
        ):
            subgroup_lane = tid % Int32(4)
            for row_iter in cutlass.range_constexpr(
                self.tile_m * 4 // self.threads_per_cta
            ):
                row = tid // Int32(4) + Int32(row_iter * (self.threads_per_cta // 4))
                warp_first_row = warp_idx * Int32(8) + Int32(
                    row_iter * (self.threads_per_cta // 4)
                )
                if warp_first_row < valid_rows:
                    scale_word = Uint32(0)
                    for block in cutlass.range_constexpr(self.tile_n // 32):
                        values = cute.make_rmem_tensor((8,), cutlass.Float32)
                        block_max = cutlass.Float32(0.0)
                        for elem in cutlass.range_constexpr(8):
                            value = cutlass.Float32(0.0)
                            if row < valid_rows:
                                value = ld_shared_bf16_to_f32(
                                    epilogue_base
                                    + (
                                        row * Int32(self.tile_n)
                                        + Int32(block * 32 + elem)
                                        + subgroup_lane * Int32(8)
                                    )
                                    * Int32(2)
                                )
                            values[elem] = value
                            block_max = fmax_f32(block_max, fabs_f32(value))
                        for shift in cutlass.range_constexpr(2):
                            block_max = fmax_f32(
                                block_max,
                                cute.arch.shuffle_sync_bfly(
                                    block_max, offset=1 << shift
                                ),
                            )
                        _, scale_byte = pow2_ceil_ue8m0(
                            block_max * cutlass.Float32(1.0 / FLOAT8_E4M3_MAX)
                        )
                        inv_scale = ue8m0_to_output_scale(scale_byte)
                        dst_word = (
                            (physical_row_base + row) * words_per_row
                            + output_tile * Int32(self.tile_n // 4)
                            + Int32(block * 8)
                            + subgroup_lane * Int32(2)
                        )
                        if row < valid_rows:
                            for word in cutlass.range_constexpr(2):
                                intermediate_u32[dst_word + Int32(word)] = (
                                    cvt_f32x4_to_e4m3x4(
                                        values[word * 4] * inv_scale,
                                        values[word * 4 + 1] * inv_scale,
                                        values[word * 4 + 2] * inv_scale,
                                        values[word * 4 + 3] * inv_scale,
                                    )
                                )
                        scale_word = scale_word | (
                            (scale_byte & Uint32(0xFF)) << Uint32(block * 8)
                        )
                    if row < valid_rows and subgroup_lane == Int32(0):
                        sf_base = Int64(rows_capacity) * Int64(words_per_row)
                        intermediate_u32[
                            sf_base
                            + Int64(output_tile) * Int64(rows_capacity)
                            + physical_row_base
                            + row
                        ] = scale_word
        else:
            if tid < valid_rows:
                scale_word = Uint32(0)
                for block in cutlass.range_constexpr(self.tile_n // 32):
                    values = cute.make_rmem_tensor((32,), cutlass.Float32)
                    block_max = cutlass.Float32(0.0)
                    for elem in cutlass.range_constexpr(32):
                        value = ld_shared_bf16_to_f32(
                            epilogue_base
                            + (tid * Int32(self.tile_n) + Int32(block * 32 + elem))
                            * Int32(2)
                        )
                        values[elem] = value
                        abs_value = fabs_f32(value)
                        if abs_value > block_max:
                            block_max = abs_value
                    if cutlass.const_expr(self.w4a8_trellis):
                        payload, scale_byte = quantize_block_fp8_mx(
                            _w4a8_trellis_permute_k32(values), block_max
                        )
                    else:
                        payload, scale_byte = quantize_block_fp8_mx(values, block_max)
                    dst_word = (
                        (physical_row_base + tid) * words_per_row
                        + output_tile * Int32(self.tile_n // 4)
                        + Int32(block * 8)
                    )
                    for word in cutlass.range_constexpr(8):
                        intermediate_u32[dst_word + Int32(word)] = payload[word]
                    scale_word = scale_word | (
                        (scale_byte & Uint32(0xFF)) << Uint32(block * 8)
                    )

                sf_base = Int64(rows_capacity) * Int64(words_per_row)
                intermediate_u32[
                    sf_base
                    + Int64(output_tile) * Int64(rows_capacity)
                    + physical_row_base
                    + tid
                ] = scale_word

        # Only row-owning threads perform the row-wise quantize/store. The
        # other warps must not advance the persistent task loop and overwrite
        # the aliased shared activation tile while those threads still read it.
        cute.arch.sync_threads()

    @cute.kernel
    def kernel(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        intermediate_u32: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        alpha: cute.Tensor,
        input_global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        trellis_rotations: cute.Tensor,
        input_k128_tiles: cutlass.Int32,
        intermediate_tiles: cutlass.Int32,
        packed_w13_tiles: cutlass.Int32,
        task_head: cute.Tensor | None = None,
        p2_task_head: cute.Tensor | None = None,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        _, _, bidz = cute.arch.block_idx()
        _, _, gdimz = cute.arch.grid_dim()
        tid = Int32(tidx)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if cutlass.const_expr(p2_task_head is not None):
            if Int32(bidz) == Int32(0) and tid == Int32(0):
                p2_task_head[Int32(0)] = Int32(0)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self.shared_words],
                1024,
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        if cutlass.const_expr(self.w4a8_trellis and not self.trellis_direct_lut):
            trellis_lut_u32 = cute.recast_tensor(trellis_lut, cutlass.Uint32)
            lut_copy_i = Int32(tidx)
            while lut_copy_i < Int32(1024):
                st_shared_u32(
                    smem_base
                    + Int32(self.trellis_lut_offset)
                    + (lut_copy_i << Int32(2)),
                    Uint32(trellis_lut_u32[lut_copy_i]),
                )
                lut_copy_i += Int32(self.threads_per_cta)
            cute.arch.sync_threads()

        rows_capacity = Int32(token_map.shape[0])
        if cutlass.const_expr(self.tile_n == 64):
            output_tiles = intermediate_tiles * Int32(2)
            if cutlass.const_expr(self.n64_tail):
                output_tiles -= Int32(1)
        else:
            output_tiles = intermediate_tiles
        num_experts = Int32(expert_tile_base.shape[0] - 1)
        source_m_tiles = expert_tile_base[num_experts].to(Int32)
        total_source_halves = source_m_tiles * Int32(self.source_halves)
        task_tail = total_source_halves * output_tiles
        use_dyn = self.fast_m128_src and task_head is not None
        slot_smem = smem_base + Int32(self.slot_smem_offset)
        task_slot = Int32(bidz)
        if cutlass.const_expr(use_dyn):
            if task_tail > Int32(0):
                if tid == Int32(0):
                    st_shared_u32(
                        slot_smem,
                        Uint32(
                            atomic_add_global_i32(
                                get_ptr_as_int64(task_head, Int32(0)), Int32(1)
                            )
                        ),
                    )
                cute.arch.sync_threads()
                task_slot = ld_shared_u32(slot_smem).to(Int32)
            else:
                task_slot = task_tail
        while task_slot < task_tail:
            output_tile = Int32(0)
            source_half = Int32(0)
            if cutlass.const_expr(self.fast_m128_src):
                # Strip N64 output tiles in groups of 3 so concurrent CTAs share
                # hot-expert w13 weights and A rows across L2 while dynamic
                # work-stealing eliminates Zipf M-tile tail imbalance.
                group_n = Int32(3)
                full_strips = output_tiles // group_n
                strip_tasks = total_source_halves * group_n
                full_strip_tasks = full_strips * strip_tasks
                if task_slot < full_strip_tasks:
                    strip_idx = task_slot // strip_tasks
                    rem = task_slot % strip_tasks
                    output_tile = strip_idx * group_n + (rem % group_n)
                    source_half = rem // group_n
                else:
                    rem_n = cutlass.max(output_tiles - full_strips * group_n, Int32(1))
                    rem = task_slot - full_strip_tasks
                    output_tile = full_strips * group_n + (rem % rem_n)
                    source_half = rem // rem_n
            else:
                output_tile = task_slot % output_tiles
                source_half = task_slot // output_tiles
            m_half = source_half % Int32(self.source_halves)
            source_m_tile = source_half // Int32(self.source_halves)
            phase1_meta = source_m_tile * intermediate_tiles
            expert_idx = task_expert[phase1_meta].to(Int32)
            valid_rows = task_valid_rows[phase1_meta].to(Int32) - m_half * Int32(
                self.tile_m
            )
            valid_rows = cutlass.min(valid_rows, Int32(self.tile_m))
            if valid_rows > Int32(0):
                task_args = (
                    packed_a_u32,
                    scale_storage,
                    w13_rp,
                    w13_sfb_rp,
                    intermediate_u32,
                    token_map,
                    token_weights,
                    alpha,
                    input_global_scale,
                    trellis_lut,
                    trellis_rotations,
                    smem_base,
                    tid,
                    warp_idx,
                    source_m_tile,
                    m_half,
                    expert_idx,
                    output_tile,
                    valid_rows,
                    rows_capacity,
                    input_k128_tiles,
                    intermediate_tiles,
                    packed_w13_tiles,
                )
                if cutlass.const_expr(
                    self.n64_repacked
                    and self.tile_m == 16
                    and not self.w4a8_trellis
                    and not self.is_situ
                ):
                    if valid_rows <= Int32(8):
                        self._run_task(*task_args, 16, transpose_grouped=True)
                    else:
                        self._run_task(*task_args, 16)
                elif cutlass.const_expr(self.tile_m == 128):
                    if valid_rows <= Int32(16):
                        self._run_task(*task_args, 16)
                    elif valid_rows <= Int32(32):
                        self._run_task(*task_args, 32)
                    elif valid_rows <= Int32(48):
                        self._run_task(*task_args, 48)
                    elif valid_rows <= Int32(64):
                        self._run_task(*task_args, 64)
                    elif valid_rows <= Int32(96):
                        self._run_task(*task_args, 96)
                    else:
                        self._run_task(*task_args, 128)
                elif cutlass.const_expr(self.fast_m128_src and self.tile_m == 64):
                    if valid_rows <= Int32(16):
                        self._run_task(*task_args, 16)
                    elif valid_rows <= Int32(32):
                        self._run_task(*task_args, 32)
                    else:
                        self._run_task(*task_args, 64)
                elif cutlass.const_expr(self.n64_repacked and self.tile_m == 64):
                    if valid_rows <= Int32(32):
                        self._run_task(*task_args, 32)
                    else:
                        self._run_task(*task_args, self.tile_m)
                else:
                    self._run_task(*task_args, self.tile_m)
            if cutlass.const_expr(use_dyn):
                cute.arch.sync_threads()
                if tid == Int32(0):
                    st_shared_u32(
                        slot_smem,
                        Uint32(
                            atomic_add_global_i32(
                                get_ptr_as_int64(task_head, Int32(0)), Int32(1)
                            )
                        ),
                    )
                cute.arch.sync_threads()
                task_slot = ld_shared_u32(slot_smem).to(Int32)
            else:
                task_slot += Int32(gdimz)


__all__ = ["W4A8MaterializedPhase1Kernel"]
