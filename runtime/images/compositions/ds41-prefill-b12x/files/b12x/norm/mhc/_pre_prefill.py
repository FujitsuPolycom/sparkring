"""Caller-owned preparation for lagged four-stream MHC prefill projection.

The residual is already post-mixed. Copy its BF16 bits via 128-bit vectorized I/O,
compute the squared norm, and optionally fuse the lagged four-stream contraction
plus RMSNorm into the same single pass over the residual tensor.
"""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64, Uint32, const_expr

from b12x._lib.compiler import DimKey, KernelCompileSpec, run_compiled, tensor_key
from b12x._lib.ds41_prefill_intrinsics import tensor_overlaps as overlaps
from b12x._lib.intrinsics import (
    get_ptr_as_int64,
    ld_global_v4_u32,
    pack_f32x2_to_bfloat2,
    u32_as_f32,
)
from b12x._lib.utils import current_cuda_stream
from ._kernels import (
    _MHC_MULT,
    _MHC_PDL,
    _compile_mhc_entry,
    _contract_four,
    _load_mhc_pack,
    _norm_weight_kernel_tensor,
    _prefill_vec_threads,
    _store_mhc_pack,
    _to_kernel_tensor,
    _warp_allreduce_sum,
)


class _PrepareLaggedPrefill:
    def __init__(
        self,
        hidden: int,
        *,
        lagged_y: bool = False,
        fuse_norm: bool = False,
        norm_eps: float = 0.0,
    ):
        self.hidden = int(hidden)
        if self.hidden % 8 != 0:
            raise ValueError(
                f"lagged MHC prefill requires hidden divisible by 8, got {self.hidden}"
            )
        self.lagged_y = bool(lagged_y)
        self.fuse_norm = bool(fuse_norm) and self.lagged_y
        self.norm_eps = float(norm_eps)
        self.total_packs = self.hidden // 8
        self.num_threads = _prefill_vec_threads(self.hidden)
        self.num_warps = self.num_threads // 32
        self.pack_iters = (self.total_packs + self.num_threads - 1) // self.num_threads

    @cute.jit
    def __call__(
        self,
        residual: cute.Tensor,
        output: cute.Tensor,
        partials: cute.Tensor,
        pre_mix: cute.Tensor,
        y: cute.Tensor,
        norm_weight: cute.Tensor,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(residual, output, partials, pre_mix, y, norm_weight).launch(
            grid=(tokens, 1, 1),
            block=(self.num_threads, 1, 1),
            stream=stream,
            use_pdl=_MHC_PDL,
        )

    @cute.kernel
    def kernel(
        self,
        residual: cute.Tensor,
        output: cute.Tensor,
        partials: cute.Tensor,
        pre_mix: cute.Tensor,
        y: cute.Tensor,
        norm_weight: cute.Tensor,
    ):
        row, _, _ = cute.arch.block_idx()
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid % Int32(32), tid // Int32(32)
        token = Int64(row)

        smem = utils.SmemAllocator()
        warp_sums = smem.allocate_tensor(
            Float32,
            cute.make_layout((2, self.num_warps), stride=(self.num_warps, 1)),
            16,
        )
        sq_total = smem.allocate_tensor(Float32, cute.make_layout((1,)), 16)

        if const_expr(_MHC_PDL):
            cute.arch.griddepcontrol_wait()

        in0 = Float32(0.0)
        in1 = Float32(0.0)
        in2 = Float32(0.0)
        in3 = Float32(0.0)
        if const_expr(self.lagged_y):
            in0 = Float32(pre_mix[token, Int32(0)])
            in1 = Float32(pre_mix[token, Int32(1)])
            in2 = Float32(pre_mix[token, Int32(2)])
            in3 = Float32(pre_mix[token, Int32(3)])

        row_bytes = Int64(self.hidden * 2)
        res_base = get_ptr_as_int64(residual, Int64(0)) + token * Int64(4) * row_bytes
        out_base = get_ptr_as_int64(output, Int64(0)) + token * Int64(4) * row_bytes
        y_base = (
            get_ptr_as_int64(y, Int64(0)) + token * row_bytes
            if const_expr(self.lagged_y)
            else Int64(0)
        )

        y_reg = cute.make_rmem_tensor(
            cute.make_layout((self.pack_iters, 4), stride=(4, 1)), Uint32
        )
        total = Float32(0.0)
        sq_y = Float32(0.0)
        for pack_iter in cutlass.range_constexpr(self.pack_iters):
            pack = Int32(pack_iter * self.num_threads) + tid
            if pack < Int32(self.total_packs):
                boff = Int64(pack) * Int64(16)
                rw0 = _load_mhc_pack(res_base + Int64(0) * row_bytes + boff)
                rw1 = _load_mhc_pack(res_base + Int64(1) * row_bytes + boff)
                rw2 = _load_mhc_pack(res_base + Int64(2) * row_bytes + boff)
                rw3 = _load_mhc_pack(res_base + Int64(3) * row_bytes + boff)
                _store_mhc_pack(
                    out_base + Int64(0) * row_bytes + boff,
                    rw0[0],
                    rw0[1],
                    rw0[2],
                    rw0[3],
                )
                _store_mhc_pack(
                    out_base + Int64(1) * row_bytes + boff,
                    rw1[0],
                    rw1[1],
                    rw1[2],
                    rw1[3],
                )
                _store_mhc_pack(
                    out_base + Int64(2) * row_bytes + boff,
                    rw2[0],
                    rw2[1],
                    rw2[2],
                    rw2[3],
                )
                _store_mhc_pack(
                    out_base + Int64(3) * row_bytes + boff,
                    rw3[0],
                    rw3[1],
                    rw3[2],
                    rw3[3],
                )
                for wd in cutlass.range_constexpr(4):
                    r0_lo = u32_as_f32(rw0[wd] << Uint32(16))
                    r0_hi = u32_as_f32(rw0[wd] & Uint32(0xFFFF0000))
                    r1_lo = u32_as_f32(rw1[wd] << Uint32(16))
                    r1_hi = u32_as_f32(rw1[wd] & Uint32(0xFFFF0000))
                    r2_lo = u32_as_f32(rw2[wd] << Uint32(16))
                    r2_hi = u32_as_f32(rw2[wd] & Uint32(0xFFFF0000))
                    r3_lo = u32_as_f32(rw3[wd] << Uint32(16))
                    r3_hi = u32_as_f32(rw3[wd] & Uint32(0xFFFF0000))
                    total += (
                        r0_lo * r0_lo
                        + r1_lo * r1_lo
                        + r2_lo * r2_lo
                        + r3_lo * r3_lo
                        + r0_hi * r0_hi
                        + r1_hi * r1_hi
                        + r2_hi * r2_hi
                        + r3_hi * r3_hi
                    )
                    if const_expr(self.lagged_y):
                        yb_lo = _contract_four(
                            in0, in1, in2, in3, r0_lo, r1_lo, r2_lo, r3_lo
                        ).to(cutlass.BFloat16)
                        yb_hi = _contract_four(
                            in0, in1, in2, in3, r0_hi, r1_hi, r2_hi, r3_hi
                        ).to(cutlass.BFloat16)
                        yl = Float32(yb_lo)
                        yh = Float32(yb_hi)
                        sq_y += yl * yl + yh * yh
                        y_reg[pack_iter, wd] = pack_f32x2_to_bfloat2(yl, yh)

        w_tot = _warp_allreduce_sum(total)
        if lane == Int32(0):
            warp_sums[Int32(0), warp] = w_tot
        if const_expr(self.fuse_norm):
            w_y = _warp_allreduce_sum(sq_y)
            if lane == Int32(0):
                warp_sums[Int32(1), warp] = w_y
        cute.arch.sync_threads()

        if warp == Int32(0):
            ct_tot = (
                Float32(warp_sums[Int32(0), lane])
                if lane < Int32(self.num_warps)
                else Float32(0.0)
            )
            ct_tot = _warp_allreduce_sum(ct_tot)
            if lane == Int32(0):
                partials[token, Int32(0), Int32(0)] = ct_tot
            if const_expr(self.fuse_norm):
                ct_y = (
                    Float32(warp_sums[Int32(1), lane])
                    if lane < Int32(self.num_warps)
                    else Float32(0.0)
                )
                ct_y = _warp_allreduce_sum(ct_y)
                if lane == Int32(0):
                    sq_total[Int32(0)] = ct_y

        if const_expr(self.lagged_y):
            if const_expr(self.fuse_norm):
                cute.arch.sync_threads()
                inv_y = cute.math.rsqrt(
                    Float32(sq_total[Int32(0)]) / Float32(self.hidden)
                    + Float32(self.norm_eps),
                    fastmath=True,
                )
                norm_base = get_ptr_as_int64(norm_weight, Int64(0))
                norm_aligned = (norm_base & Int64(15)) == Int64(0)
                for pack_iter in cutlass.range_constexpr(self.pack_iters):
                    pack = Int32(pack_iter * self.num_threads) + tid
                    if pack < Int32(self.total_packs):
                        boff = Int64(pack) * Int64(16)
                        outw = cute.make_rmem_tensor((4,), Uint32)
                        if norm_aligned:
                            if const_expr(norm_weight.element_type == cutlass.BFloat16):
                                ww = ld_global_v4_u32(norm_base + boff)
                                for wd in cutlass.range_constexpr(4):
                                    yw = y_reg[pack_iter, wd]
                                    v0 = u32_as_f32(yw << Uint32(16))
                                    v1 = u32_as_f32(yw & Uint32(0xFFFF0000))
                                    w0 = u32_as_f32(ww[wd] << Uint32(16))
                                    w1 = u32_as_f32(ww[wd] & Uint32(0xFFFF0000))
                                    outw[wd] = pack_f32x2_to_bfloat2(
                                        v0 * inv_y * w0,
                                        v1 * inv_y * w1,
                                    )
                            else:
                                wlo = ld_global_v4_u32(
                                    norm_base + Int64(pack) * Int64(32)
                                )
                                whi = ld_global_v4_u32(
                                    norm_base + Int64(pack) * Int64(32) + Int64(16)
                                )
                                ws = (
                                    u32_as_f32(wlo[0]),
                                    u32_as_f32(wlo[1]),
                                    u32_as_f32(wlo[2]),
                                    u32_as_f32(wlo[3]),
                                    u32_as_f32(whi[0]),
                                    u32_as_f32(whi[1]),
                                    u32_as_f32(whi[2]),
                                    u32_as_f32(whi[3]),
                                )
                                for wd in cutlass.range_constexpr(4):
                                    yw = y_reg[pack_iter, wd]
                                    v0 = u32_as_f32(yw << Uint32(16))
                                    v1 = u32_as_f32(yw & Uint32(0xFFFF0000))
                                    outw[wd] = pack_f32x2_to_bfloat2(
                                        v0 * inv_y * ws[wd * 2],
                                        v1 * inv_y * ws[wd * 2 + 1],
                                    )
                        else:
                            col_base = Int64(pack) * Int64(8)
                            for wd in cutlass.range_constexpr(4):
                                yw = y_reg[pack_iter, wd]
                                v0 = u32_as_f32(yw << Uint32(16))
                                v1 = u32_as_f32(yw & Uint32(0xFFFF0000))
                                w0 = Float32(norm_weight[col_base + Int64(wd * 2)])
                                w1 = Float32(norm_weight[col_base + Int64(wd * 2 + 1)])
                                outw[wd] = pack_f32x2_to_bfloat2(
                                    v0 * inv_y * w0,
                                    v1 * inv_y * w1,
                                )
                        _store_mhc_pack(
                            y_base + boff, outw[0], outw[1], outw[2], outw[3]
                        )
            else:
                for pack_iter in cutlass.range_constexpr(self.pack_iters):
                    pack = Int32(pack_iter * self.num_threads) + tid
                    if pack < Int32(self.total_packs):
                        boff = Int64(pack) * Int64(16)
                        _store_mhc_pack(
                            y_base + boff,
                            y_reg[pack_iter, 0],
                            y_reg[pack_iter, 1],
                            y_reg[pack_iter, 2],
                            y_reg[pack_iter, 3],
                        )

        if const_expr(_MHC_PDL):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@cache
def _kernel(hidden: int, lagged_y: bool, fuse_norm: bool, norm_eps: float):
    return _PrepareLaggedPrefill(
        hidden,
        lagged_y=lagged_y,
        fuse_norm=fuse_norm,
        norm_eps=norm_eps,
    )


def prepare_lagged_prefill(
    residual: torch.Tensor,
    output: torch.Tensor,
    partials: torch.Tensor,
    *,
    pre_mix: torch.Tensor | None = None,
    y: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 0.0,
    _prepared=None,
):
    if (pre_mix is None) != (y is None):
        raise ValueError("pre_mix and y must be supplied together")
    lagged_y = pre_mix is not None
    fuse_norm = lagged_y and norm_weight is not None
    if (
        residual.ndim != 3
        or residual.shape[1] != 4
        or residual.shape[2] <= 0
        or residual.shape[2] % 8
        or residual.dtype != torch.bfloat16
        or not residual.is_cuda
    ):
        raise ValueError("lagged MHC prefill requires BF16 [tokens,4,hidden] residual")
    if not residual.is_contiguous() or not output.is_contiguous():
        raise ValueError("lagged MHC prefill requires contiguous residual and output")
    if output.shape != residual.shape or output.dtype != residual.dtype:
        raise ValueError("lagged MHC output must match the residual")
    if (
        partials.dtype != torch.float32
        or partials.ndim != 3
        or partials.shape[0] != residual.shape[0]
        or partials.shape[1] < 1
        or partials.shape[2] < 1
        or not partials.is_contiguous()
    ):
        raise ValueError("lagged MHC partials require FP32 [tokens,splits,statistics]")
    if output.device != residual.device or partials.device != residual.device:
        raise ValueError("lagged MHC inputs and outputs must share a CUDA device")
    if (
        overlaps(residual, output)
        or overlaps(partials, output)
        or overlaps(residual, partials)
    ):
        raise ValueError(
            "lagged MHC preparation outputs must not alias inputs or scratch"
        )
    tokens, _, hidden = residual.shape
    if lagged_y:
        assert pre_mix is not None and y is not None
        if (
            pre_mix.dtype != torch.float32
            or tuple(pre_mix.shape) != (tokens, _MHC_MULT)
            or pre_mix.device != residual.device
            or not pre_mix.is_contiguous()
        ):
            raise ValueError("lagged MHC pre_mix must be contiguous FP32 [tokens,4]")
        if overlaps(pre_mix, output) or overlaps(pre_mix, partials):
            raise ValueError("lagged MHC pre_mix must not alias output or partials")
        if (
            y.dtype != torch.bfloat16
            or tuple(y.shape) != (tokens, hidden)
            or y.device != residual.device
            or not y.is_contiguous()
        ):
            raise ValueError("lagged MHC y must be contiguous BF16 [tokens,hidden]")
        if any(
            tensor is not None and overlaps(y, tensor)
            for tensor in (residual, output, partials, pre_mix, norm_weight)
        ):
            raise ValueError(
                "lagged MHC y output must not alias inputs, outputs, or scratch"
            )
        if fuse_norm:
            assert norm_weight is not None
            if (
                norm_weight.dtype not in (torch.bfloat16, torch.float32)
                or tuple(norm_weight.shape) != (hidden,)
                or norm_weight.device != residual.device
                or not norm_weight.is_contiguous()
            ):
                raise ValueError(
                    "lagged MHC norm_weight must be contiguous BF16 or FP32 [hidden] on the residual device"
                )
            if overlaps(norm_weight, output) or overlaps(norm_weight, partials):
                raise ValueError(
                    "lagged MHC norm_weight must not alias output or partials"
                )
    if not tokens:
        return
    pre_mix_arg = pre_mix if lagged_y else partials
    y_arg = y if lagged_y else output
    norm_tensor = _norm_weight_kernel_tensor(
        norm_weight if fuse_norm else None,
        y_arg,
    )
    args = (
        _to_kernel_tensor(
            residual, cutlass.BFloat16, assumed_align=2, dynamic_layout=True
        ),
        _to_kernel_tensor(
            output, cutlass.BFloat16, assumed_align=2, dynamic_layout=True
        ),
        _to_kernel_tensor(
            partials, cutlass.Float32, assumed_align=4, dynamic_layout=True
        ),
        _to_kernel_tensor(
            pre_mix_arg, cutlass.Float32, assumed_align=4, dynamic_layout=True
        ),
        _to_kernel_tensor(
            y_arg, cutlass.BFloat16, assumed_align=2, dynamic_layout=True
        ),
        norm_tensor,
        Int32(tokens),
        current_cuda_stream(),
    )
    if _prepared is not None:
        return run_compiled(_prepared, args)
    key = (
        ("lagged_y", lagged_y),
        ("fuse_norm", fuse_norm),
        ("norm_eps", float(norm_eps) if fuse_norm else 0.0),
        ("pdl", _MHC_PDL),
        *(
            tensor_key(
                name,
                tensor,
                dims=(DimKey.dynamic(),)
                + tuple(DimKey.exact(v) for v in tensor.shape[1:]),
            )
            for name, tensor in (
                ("residual", residual),
                ("output", output),
                ("partials", partials),
            )
        ),
    )
    if lagged_y:
        assert pre_mix is not None and y is not None
        key += (
            tensor_key(
                "pre_mix", pre_mix, dims=(DimKey.dynamic(), DimKey.exact(_MHC_MULT))
            ),
            tensor_key("y", y, dims=(DimKey.dynamic(), DimKey.exact(hidden))),
            tensor_key("norm_weight", norm_weight, dims=(DimKey.exact(hidden),))
            if fuse_norm
            else ("norm_weight", None),
        )
    return _compile_mhc_entry(
        _kernel(hidden, lagged_y, fuse_norm, float(norm_eps) if fuse_norm else 0.0),
        compile_spec=KernelCompileSpec.from_key(
            "norm.mhc.lagged_prefill_prepare", 4, key
        ),
        compile_args=args,
        runtime_args=args,
    )
