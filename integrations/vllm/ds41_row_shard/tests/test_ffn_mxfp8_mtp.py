"""Offline CPU tests for Phase 2C (fused MXFP8 FFN all-gather + pre-quantized W4A8 MoE)
and Phase 2D (output-sharded ``mtp.0.main_proj``) in ``ds41_row_shard``.
"""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

import ds41_row_shard
import fakes
import tp_world
from ds41_row_shard import core, ffn_mxfp8, mtp_shard
from ds41_row_shard.source_edit import PatchRefused


# -- Synthetic base vs W37 b12x module factories ------------------------------
def _install_fake_b12x(monkeypatch, *, with_w37: bool):
    """Install synthetic ``b12x`` modules matching unmodified base vs W37 APIs."""
    b12x_pkg = types.ModuleType("b12x")
    moe_pkg = types.ModuleType("b12x.moe")
    fused_moe_mod = types.ModuleType("b12x.moe.fused_moe")
    impl_mod = types.ModuleType("b12x.moe.fused_moe._impl")
    quant_pkg = types.ModuleType("b12x.quantization")
    mxfp8_mod = types.ModuleType("b12x.quantization.mxfp8")
    gemm_pkg = types.ModuleType("b12x.gemm")
    blockscaled_pkg = types.ModuleType("b12x.gemm.blockscaled")
    blockscaled_linear_mod = types.ModuleType("b12x.gemm.blockscaled._linear")
    lib_pkg = types.ModuleType("b12x._lib")
    lib_quant_pkg = types.ModuleType("b12x._lib.quant")
    mxfp8_rows_mod = types.ModuleType("b12x._lib.quant.mxfp8_rows")
    prep_mod = types.ModuleType("b12x.preparation")

    class FrozenMapping(dict):
        pass

    @dataclass
    class PreparedCall:
        run: object
        output: object = None
        produce: object = None
        reset: object = None
        restore: object = None
        capture_safe: bool = False
        benchmark_producers: tuple = ()

    prep_mod.FrozenMapping = FrozenMapping
    prep_mod.PreparedCall = PreparedCall

    if with_w37:

        @dataclass(frozen=True, kw_only=True)
        class ExecutionCapacity:
            max_tokens: int
            top_k: int
            warmup_token_counts: tuple[int, ...] = ()
            route_num_experts: int | None = None
            input_format: str = "bf16"

        @dataclass(frozen=True, kw_only=True)
        class TPMoEScratchCaps:
            max_tokens: int
            num_topk: int
            prequantized_input: bool = False

        class TPMoEScratchPlan:
            def bind(
                self,
                *,
                scratch,
                a,
                experts,
                topk_weights,
                topk_ids,
                output=None,
                input_scales_static=False,
                a_scales=None,
                scales_expanded=False,
            ):
                return SimpleNamespace(
                    a=a,
                    a_scales=a_scales,
                    experts=experts,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    output=output,
                    run=lambda: None,
                )

        def dense_rows_storage_shapes(m: int, k: int, *, k_alignment: int = 128):
            if k_alignment not in (64, 128):
                raise ValueError(f"bad k_alignment {k_alignment}")
            if m <= 0 or k <= 0 or k % k_alignment != 0:
                raise ValueError("bad geometry")
            return ((m, k), (1, m, k // 32), (1, (m + 127) // 128, (k + 127) // 128, 32, 4, 4))

        def dense_rows_from_bases(values_base, scale_rows_base, scale_mma_base, *, k_alignment=128):
            return SimpleNamespace(
                values=values_base, scale_rows=scale_rows_base, scale_mma=scale_mma_base
            )

        def dense_scale_view_from_storage(scale_mma_base, rows, columns, *, k_alignment=128):
            return ffn_mxfp8.scale_mma_view(scale_mma_base)

        def swiglu_quantize_rows(
            gate_up,
            values,
            scale_rows,
            scale_mma,
            *,
            limit=float("inf"),
            expected_m=None,
            min_amax=0.0,
        ):
            width = gate_up.shape[1] // 2
            gate = gate_up[:, :width].to(torch.float32)
            up = gate_up[:, width:].to(torch.float32)
            if limit != float("inf"):
                gate = gate.clamp(max=limit)
                up = up.clamp(min=-limit, max=limit)
            act = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
            phys_k = int(values.shape[1])
            if phys_k > width:
                padded = torch.zeros(
                    (act.shape[0], phys_k), dtype=torch.bfloat16, device=act.device
                )
                padded[:, :width] = act
                act = padded
            # Support k_alignment=64 by padding to 128 for reference swizzle.
            pad_128 = ((phys_k + 127) // 128) * 128
            if pad_128 != phys_k:
                act_128 = torch.zeros(
                    (act.shape[0], pad_128), dtype=torch.bfloat16, device=act.device
                )
                act_128[:, :phys_k] = act
                q_vals, q_srows, q_smma = ffn_mxfp8.quantize_mxfp8_rows_ref(
                    act_128, min_amax=min_amax
                )
                values.copy_(q_vals[:, :phys_k])
                scale_rows.copy_(q_srows[:, :, : phys_k // 32])
                scale_mma.copy_(q_smma)
            else:
                q_vals, q_srows, q_smma = ffn_mxfp8.quantize_mxfp8_rows_ref(
                    act, min_amax=min_amax
                )
                values.copy_(q_vals)
                scale_rows.copy_(q_srows)
                scale_mma.copy_(q_smma)

        mxfp8_mod.dense_rows_storage_shapes = dense_rows_storage_shapes
        mxfp8_mod.dense_rows_from_bases = dense_rows_from_bases
        mxfp8_mod.dense_scale_view_from_storage = dense_scale_view_from_storage
        mxfp8_mod.swiglu_quantize_rows = swiglu_quantize_rows
        blockscaled_linear_mod.mxfp8_linear = lambda source, packed_weight, **kw: None
        blockscaled_linear_mod.pack_mxfp8_linear_weight = (
            lambda weight, weight_scale, *, k_alignment=128: None
        )
        mxfp8_rows_mod.quantize_mxfp8_rows_cute = lambda *a, **kw: None
    else:

        @dataclass(frozen=True, kw_only=True)
        class ExecutionCapacity:
            max_tokens: int
            top_k: int
            warmup_token_counts: tuple[int, ...] = ()
            route_num_experts: int | None = None

        @dataclass(frozen=True, kw_only=True)
        class TPMoEScratchCaps:
            max_tokens: int
            num_topk: int

        class TPMoEScratchPlan:
            def bind(
                self,
                *,
                scratch,
                a,
                experts,
                topk_weights,
                topk_ids,
                output=None,
                input_scales_static=False,
                scales_expanded=False,
            ):
                return SimpleNamespace(a=a, output=output, run=lambda: None)

        mxfp8_rows_mod.quantize_mxfp8_rows_cute = lambda *a, **kw: None

    @dataclass(frozen=True, kw_only=True)
    class RoutingSpec:
        apply_router_weight_on_input: bool = False

    impl_mod.TPMoEScratchCaps = TPMoEScratchCaps
    impl_mod.TPMoEScratchPlan = TPMoEScratchPlan
    fused_moe_mod.ExecutionCapacity = ExecutionCapacity
    fused_moe_mod.RoutingSpec = RoutingSpec
    fused_moe_mod._impl = impl_mod
    fused_moe_mod.bind = lambda plan, **kwargs: plan.bind(**kwargs)
    fused_moe_mod.run = lambda *, binding: binding.run()

    modules = {
        "b12x": b12x_pkg,
        "b12x.moe": moe_pkg,
        "b12x.moe.fused_moe": fused_moe_mod,
        "b12x.moe.fused_moe._impl": impl_mod,
        "b12x.quantization": quant_pkg,
        "b12x.quantization.mxfp8": mxfp8_mod,
        "b12x.gemm": gemm_pkg,
        "b12x.gemm.blockscaled": blockscaled_pkg,
        "b12x.gemm.blockscaled._linear": blockscaled_linear_mod,
        "b12x._lib": lib_pkg,
        "b12x._lib.quant": lib_quant_pkg,
        "b12x._lib.quant.mxfp8_rows": mxfp8_rows_mod,
        "b12x.preparation": prep_mod,
    }
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return fused_moe_mod, mxfp8_mod


# -- 1. Runtime capability probing & fallback ---------------------------------
def test_capability_probe_absent_base_and_w37(monkeypatch):
    for name in list(sys.modules):
        if name == "b12x" or name.startswith("b12x."):
            monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setitem(sys.modules, "b12x", None)
    monkeypatch.setitem(sys.modules, "b12x.moe.fused_moe", None)
    monkeypatch.setitem(sys.modules, "b12x.quantization.mxfp8", None)
    monkeypatch.setitem(sys.modules, "b12x.gemm.blockscaled._linear", None)
    monkeypatch.setitem(sys.modules, "b12x._lib.quant.mxfp8_rows", None)
    absent = ffn_mxfp8.probe_b12x_ffn_capabilities()
    assert not absent.available
    assert not absent.prequant_moe
    assert not absent.swiglu_quantize_rows
    assert not absent.k_alignment_64

    _install_fake_b12x(monkeypatch, with_w37=False)
    base = ffn_mxfp8.probe_b12x_ffn_capabilities()
    assert not base.available
    assert not base.prequant_moe
    assert not base.dense_mxfp8_rows
    assert not base.k_alignment_64
    assert not base.swiglu_quantize_rows
    assert base.quantize_rows_cute

    _install_fake_b12x(monkeypatch, with_w37=True)
    w37 = ffn_mxfp8.probe_b12x_ffn_capabilities()
    assert w37.available
    assert w37.prequant_moe
    assert w37.dense_mxfp8_rows
    assert w37.k_alignment_64
    assert w37.swiglu_quantize_rows
    assert w37.prequant_blockscaled_linear
    assert w37.quantize_rows_cute


# -- 2. [q, 2664] MXFP8 + RouteRecord pack/unpack & multi-rank AllGather ------
@pytest.mark.parametrize("owned_rows", [16, 128, 130])
@pytest.mark.parametrize("world", [2, 4, 8])
def test_ffn_mxfp8_pack_unpack_roundtrip_and_all_gather_parity(owned_rows, world):
    hidden, top_k = 5120, 6
    expected_cols = ffn_mxfp8.packed_ffn_bf16_cols(hidden, top_k)
    assert expected_cols == 2664
    assert (expected_cols * 2) % 16 == 0

    rows = owned_rows * world
    gen = torch.Generator().manual_seed(100 + owned_rows * 13 + world)
    full_bf16 = torch.randn((rows, hidden), generator=gen, dtype=torch.bfloat16)
    # Include an all-zero block to verify neutral UE8M0 scale_byte == 127.
    full_bf16[0, :32] = 0.0
    full_ids = torch.randint(0, 384, (rows, top_k), generator=gen, dtype=torch.int32)
    full_weights = torch.randn((rows, top_k), generator=gen, dtype=torch.float32)
    full_weights[0, 0] = -0.0  # preserve signed-zero bits

    ref_vals, ref_srows, ref_smma = ffn_mxfp8.quantize_mxfp8_rows_ref(full_bf16)
    assert int(ref_srows[0, 0, 0].item()) == 127

    def run_rank(rank):
        geom = core.row_geometry(rows, world, rank, min_owned=1)
        own = core.Ownership(geom, tp_world.group(), None, {}, boundary=1)
        local_x = own.local(full_bf16).contiguous()
        local_ids = own.local(full_ids).contiguous()
        local_w = own.local(full_weights).contiguous()
        l_vals, l_srows, _ = ffn_mxfp8.quantize_owned_ffn_rows(local_x)
        packed = ffn_mxfp8.pack_ffn_shard(l_vals, l_srows, local_ids, local_w)
        assert packed.shape == (owned_rows, 2664)
        assert packed.dtype == torch.bfloat16
        assert packed.is_contiguous()
        gathered = own.all_gather(packed)
        return ffn_mxfp8.unpack_ffn_gathered(gathered, hidden=hidden, top_k=top_k)

    outputs, group = tp_world.run(world, run_rank)
    assert group.calls == [("all_gather", (owned_rows, 2664))]
    for rank, (vals, srows, smma, ids, weights) in enumerate(outputs):
        assert torch.equal(vals.view(torch.uint8), ref_vals.view(torch.uint8)), f"rank {rank}"
        assert torch.equal(srows, ref_srows), f"rank {rank}"
        assert torch.equal(smma, ref_smma), f"rank {rank}"
        assert torch.equal(ids, full_ids), f"rank {rank}"
        assert torch.equal(weights.view(torch.int32), full_weights.view(torch.int32)), f"rank {rank}"
        view = ffn_mxfp8.scale_mma_view(smma)
        m_tiles = (rows + 127) // 128
        assert view.shape == (32, 4, m_tiles, 4, hidden // 128, 1)


def test_ffn_mxfp8_unpack_single_bit_sensitivity():
    rows, hidden, top_k = 256, 5120, 6
    gen = torch.Generator().manual_seed(77)
    x = torch.randn((rows, hidden), generator=gen, dtype=torch.bfloat16)
    vals, srows, _ = ffn_mxfp8.quantize_mxfp8_rows_ref(x)
    ids = torch.randint(0, 256, (rows, top_k), generator=gen, dtype=torch.int32)
    weights = torch.randn((rows, top_k), generator=gen, dtype=torch.float32)

    packed = ffn_mxfp8.pack_ffn_shard(vals, srows, ids, weights)
    got_vals, got_srows, got_smma, got_ids, got_weights = ffn_mxfp8.unpack_ffn_gathered(
        packed, hidden=hidden, top_k=top_k
    )
    vals_bf16_cols = hidden // 2
    scale_bf16_cols = hidden // 64

    # Flip 1 bit in one UE8M0 scale byte -> exactly 1 element in scale_mma changes.
    mut = packed.clone()
    mut_u8 = mut[:, vals_bf16_cols : vals_bf16_cols + scale_bf16_cols].contiguous().view(torch.uint8)
    mut_u8[165, 5] ^= 0x01
    mut[:, vals_bf16_cols : vals_bf16_cols + scale_bf16_cols] = mut_u8.view(torch.bfloat16)
    _, _, mut_smma, _, _ = ffn_mxfp8.unpack_ffn_gathered(mut, hidden=hidden, top_k=top_k)
    diff = mut_smma != got_smma
    assert int(diff.sum().item()) == 1
    assert bool(diff[0, 1, 1, 5, 1, 1].item())

    # Flip 1 bit in one route weight -> exactly 1 weight element changes.
    mut2 = packed.clone()
    mut2_i32 = mut2[:, vals_bf16_cols + scale_bf16_cols :].contiguous().view(torch.int32)
    mut2_i32[17, top_k + 3] ^= 1
    mut2[:, vals_bf16_cols + scale_bf16_cols :] = mut2_i32.view(torch.bfloat16)
    _, _, _, _, mut_w = ffn_mxfp8.unpack_ffn_gathered(mut2, hidden=hidden, top_k=top_k)
    assert (mut_w.view(torch.int32) != got_weights.view(torch.int32)).nonzero(as_tuple=False).tolist() == [
        [17, 3]
    ]


# -- 3. B12xExperts preparation/apply patch contract --------------------------
def test_b12x_experts_patch_declares_mxfp8_plan_and_dispatches(monkeypatch):
    fused_moe_mod, _ = _install_fake_b12x(monkeypatch, with_w37=True)
    planned_caps = []
    bind_calls = []

    class FakePlan:
        def __init__(self, cap):
            self.cap = cap
            self.token_counts = cap.warmup_token_counts

        def scratch_specs(self):
            return (SimpleNamespace(nbytes=4096, shape=(4096,), dtype=torch.uint8, device=torch.device("cpu")),)

        def request(self, *, name, prepare_calls=None, benchmark_calls=None, prepare_call=None, benchmark_call=None):
            return SimpleNamespace(
                name=name,
                prepare_calls=prepare_calls,
                prepare_call=prepare_call,
                cap=self.cap,
            )

        def bind(self, **kwargs):
            bind_calls.append((self.cap.input_format, kwargs))
            return SimpleNamespace(run=lambda: kwargs["output"].fill_(3.0))

    fused_moe_mod.plan_execution = lambda *, experts, capacity, routing=None, invocation=None: (
        planned_caps.append(capacity) or FakePlan(capacity)
    )

    b12x_vllm_mod = types.ModuleType("fake_vllm_b12x_moe")
    b12x_vllm_mod._require_b12x_fused_moe = lambda: fused_moe_mod
    b12x_vllm_mod._normalize_topk_weights = lambda w: w.to(torch.float32).contiguous()

    @dataclass
    class FakeUnit:
        name: str
        key: tuple
        requests: tuple
        stage: str

    b12x_vllm_mod.B12xPreparationUnit = FakeUnit

    class FakeB12xExperts:
        scales_expanded = False

        def __init__(self, quant_mode="w4a8_mx"):
            self._quant_mode = quant_mode
            self._source_format = "fp4_e8m0_k32"
            self._w13_layout = "w31"
            self._apply_router_weight_on_input = False
            self.output_dtype = torch.bfloat16
            self.moe_config = SimpleNamespace(
                experts_per_token=6, in_dtype=torch.bfloat16, num_experts=32
            )
            self._prepared_obj = SimpleNamespace(
                device=torch.device("cpu"), hidden_size=256, num_experts=32
            )
            self.bf16_apply_calls = 0

        def _prepared(self):
            return self._prepared_obj

        def get_b12x_preparation_units(self, layer, workload):
            return (FakeUnit("W4A8_MX", ("base",), (), "weights"),)

        def workspace_shapes(self, M, N, K, topk, g_e, l_e, meta, activation):
            return (0,), (128,), (M, K)

        def apply(self, output, hidden_states, *args, **kwargs):
            self.bf16_apply_calls += 1
            output.fill_(1.0)

    b12x_vllm_mod.B12xExperts = FakeB12xExperts
    assert ffn_mxfp8.patch_b12x_moe(b12x_vllm_mod, ds41_row_shard.MARKER) is True

    workload = SimpleNamespace(
        stage="weights",
        max_tokens=512,
        fixed_token_counts=(8, 64),
        output_dtype=torch.bfloat16,
    )
    layer = SimpleNamespace(activation="silu", apply_router_weight_on_input=False)

    # W4A16 layer should NOT declare a prequantized MXFP8 unit.
    w4a16 = FakeB12xExperts(quant_mode="w4a16")
    units_a16 = w4a16.get_b12x_preparation_units(layer, workload)
    assert len(units_a16) == 1
    assert getattr(w4a16, "_ds41_prequant_plan", None) is None

    # W4A8_MX layer declares a second prequantized MXFP8 unit with input_format="mxfp8".
    w4a8 = FakeB12xExperts(quant_mode="w4a8_mx")
    units_a8 = w4a8.get_b12x_preparation_units(layer, workload)
    assert len(units_a8) == 2
    assert units_a8[1].name == "W4A8_MX_PREQUANT"
    assert len(planned_caps) == 1
    assert planned_caps[0].input_format == "mxfp8"
    assert planned_caps[0].max_tokens == 512
    assert planned_caps[0].top_k == 6

    # Verify the preparation call factory binds FP8 a + uint8 a_scales.
    req = units_a8[1].requests[0]
    prep_binds = []
    fake_state = SimpleNamespace(
        scratch=w4a8._ds41_prequant_plan,
        bind=lambda **kw: (prep_binds.append(kw) or SimpleNamespace(run=lambda: None)),
    )
    pcall = req.prepare_calls[512](fake_state)
    pcall.produce(0)
    assert prep_binds[0]["a"].dtype == torch.float8_e4m3fn
    assert prep_binds[0]["a_scales"].dtype == torch.uint8
    assert prep_binds[0]["a_scales"].shape == (512, 256 // 32)

    # Decode / normal apply (STATE.prequant_ffn is None) uses original BF16 path.
    out = torch.zeros((4, 256), dtype=torch.bfloat16)
    x_bf16 = torch.randn((4, 256), dtype=torch.bfloat16)
    ids = torch.zeros((4, 6), dtype=torch.int32)
    ws = torch.full((4, 6), 1.0 / 6.0, dtype=torch.float32)
    scratch = torch.empty((4096,), dtype=torch.uint8)
    w4a8.apply(out, x_bf16, None, None, ws, ids, "silu", 32, None, None, None, None, scratch, None, False)
    assert w4a8.bf16_apply_calls == 1
    assert torch.all(out == 1.0)

    # Pre-quantized apply (STATE.prequant_ffn set) binds input_format="mxfp8" with a + a_scales.
    vals, srows, smma = ffn_mxfp8.quantize_mxfp8_rows_ref(x_bf16)
    core.STATE.prequant_ffn = ffn_mxfp8.PreQuantFFNState(
        values=vals,
        scale_rows=srows,
        scale_mma=smma,
        topk_ids=ids,
        topk_weights=ws,
        output_dtype=torch.bfloat16,
    )
    try:
        ws_shapes = w4a8.workspace_shapes(4, 128, 256, 6, 32, 32, None, "silu")
        assert ws_shapes[1] == (2048,)  # 4096 bytes / 2 bytes per bf16
        w4a8.apply(out, vals, None, None, ws, ids, "silu", 32, None, srows, None, None, scratch, None, False)
    finally:
        core.STATE.prequant_ffn = None
    assert w4a8.bf16_apply_calls == 1
    assert len(bind_calls) == 1
    assert bind_calls[0][0] == "mxfp8"
    assert bind_calls[0][1]["a"] is vals
    assert bind_calls[0][1]["a_scales"] is srows
    assert torch.all(out == 3.0)


# -- 4. End-to-end owned_layer_forward with pre-quantized MoE + shared MLP ----
class _PreQuantLinear:
    def __init__(self, weight: torch.Tensor, *, physical_k: int | None = None):
        self.weight = weight  # [out, in]
        self.physical_k = weight.shape[1] if physical_k is None else physical_k
        self.prequant_calls = 0
        self.bf16_calls = 0

    def __call__(self, x: torch.Tensor):
        self.bf16_calls += 1
        vals, srows, smma = ffn_mxfp8.quantize_mxfp8_rows_ref(x.contiguous())
        return self._run_dequant(vals, srows, x.dtype), None

    def apply_prequantized(self, values, scale_rows, scale_mma, *, out_dtype=torch.bfloat16):
        self.prequant_calls += 1
        return self._run_dequant(values, scale_rows, out_dtype)

    def _run_dequant(self, values, scale_rows, out_dtype):
        dq = ffn_mxfp8.dequantize_mxfp8_rows(values, scale_rows)[:, : self.weight.shape[1]]
        return (dq.to(torch.float64) @ self.weight.t().to(torch.float64)).to(out_dtype)


class SiluAndMulWithClamp:
    def __init__(self, limit: float):
        self.limit = limit

    def __call__(self, gate_up: torch.Tensor) -> torch.Tensor:
        width = gate_up.shape[1] // 2
        gate = gate_up[:, :width].to(torch.float32).clamp(max=self.limit)
        up = gate_up[:, width:].to(torch.float32).clamp(min=-self.limit, max=self.limit)
        return (torch.nn.functional.silu(gate) * up).to(gate_up.dtype)


class _PreQuantBackend:
    _quant_mode = "w4a8_mx"

    def __init__(self, expert_weights: torch.Tensor):
        self.expert_weights = expert_weights  # [E, H, H]
        self.prequant_calls = 0

    def apply_prequantized(self, *, output, values, scale_rows, topk_weights, topk_ids):
        self.prequant_calls += 1
        dq = ffn_mxfp8.dequantize_mxfp8_rows(values, scale_rows).to(torch.float64)  # [M, H]
        acc = torch.zeros_like(dq)
        for k in range(topk_ids.shape[1]):
            eids = topk_ids[:, k].long()
            w = topk_weights[:, k].to(torch.float64).unsqueeze(-1)
            # Vectorized per-row expert matmul: [M, 1, H] @ [M, H, H] -> [M, H]
            mats = self.expert_weights[eids].to(torch.float64)
            proj = torch.bmm(dq.unsqueeze(1), mats).squeeze(1)
            acc = acc + w * proj
        output.copy_(acc.to(output.dtype))


def _make_prequant_ffn(hidden: int, shared_inter: int, num_experts: int, top_k: int, seed: int, rank: int):
    g_shared = torch.Generator().manual_seed(seed)
    g_rank = torch.Generator().manual_seed(seed * 97 + rank + 1)
    gate_w = torch.randn((num_experts, hidden), generator=g_shared, dtype=torch.float32) * 0.1
    expert_w = torch.randn((num_experts, hidden, hidden), generator=g_rank, dtype=torch.float32) * 0.05
    gu_w = torch.randn((2 * shared_inter, hidden), generator=g_rank, dtype=torch.bfloat16) * 0.05
    dn_w = torch.randn((hidden, shared_inter), generator=g_rank, dtype=torch.bfloat16) * 0.05

    def gate_fn(x):
        # Row-independent float64 reduction avoids CPU BLAS M-tiling differences
        # between M=rows (reference) and M=rows//world (owned) on AVX-512/MKL.
        logits = (
            x.to(torch.float64).unsqueeze(1) * gate_w.to(torch.float64).unsqueeze(0)
        ).sum(dim=-1).to(torch.float32)
        return logits, None

    def select_experts(*, hidden_states, router_logits, topk_indices_dtype, input_ids):
        vals, idx = torch.topk(router_logits, top_k, dim=-1)
        probs = torch.softmax(vals, dim=-1).to(torch.float32)
        return probs, idx.to(topk_indices_dtype)

    backend = _PreQuantBackend(expert_w)
    gate_up_proj = _PreQuantLinear(gu_w)
    down_proj = _PreQuantLinear(dn_w, physical_k=shared_inter)
    shared_mlp = SimpleNamespace(
        gate_up_proj=gate_up_proj,
        act_fn=SiluAndMulWithClamp(limit=7.0),
        down_proj=down_proj,
    )
    runner = SimpleNamespace(
        gate=gate_fn,
        router=SimpleNamespace(select_experts=select_experts),
        is_monolithic=False,
        do_naive_dispatch_combine=False,
        moe_config=SimpleNamespace(pcp_size=1, experts_per_token=top_k, num_experts=num_experts),
        routed_input_transform=None,
        routed_output_transform=None,
        routed_scaling_factor=1.5,
        _quant_method=SimpleNamespace(topk_indices_dtype=torch.int32),
        routed_experts=SimpleNamespace(
            quant_method=SimpleNamespace(
                topk_indices_dtype=torch.int32,
                moe_kernel=SimpleNamespace(fused_experts=backend),
            ),
            activation="silu",
        ),
    )

    class _FFN:
        use_mega_moe = False

        def __init__(self):
            self.gate = SimpleNamespace(tid2eid=None, bias_vl=None)
            self.experts = runner
            self.shared_experts = shared_mlp

        def __call__(self, x_full, input_ids=None):
            # Reference full-row execution through the same MXFP8 quantization.
            logits, _ = runner.gate(x_full)
            w, ids = runner.router.select_experts(
                hidden_states=x_full,
                router_logits=logits,
                topk_indices_dtype=torch.int32,
                input_ids=input_ids,
            )
            vals, srows, smma = ffn_mxfp8.quantize_mxfp8_rows_ref(x_full.contiguous())
            routed_out = torch.empty_like(x_full)
            backend.apply_prequantized(
                output=routed_out, values=vals, scale_rows=srows, topk_weights=w, topk_ids=ids
            )
            gu = gate_up_proj.apply_prequantized(vals, srows, smma, out_dtype=x_full.dtype)
            act = shared_mlp.act_fn(gu)
            sh = down_proj(act)[0] if shared_inter % 128 == 0 else (
                act.to(torch.float32) @ dn_w.t().to(torch.float32)
            ).to(x_full.dtype)
            partial = routed_out * runner.routed_scaling_factor + sh
            return tp_world.group().all_reduce(partial).to(x_full.dtype)

    return _FFN(), backend, gate_up_proj, down_proj


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("shared_inter", [128, 64])
def test_owned_layer_forward_prequant_ffn_and_swiglu_k64_parity(monkeypatch, world, shared_inter):
    _install_fake_b12x(monkeypatch, with_w37=True)
    hidden, top_k, num_experts = 256, 6, 16
    rows = 8 * world
    seed = 41

    def run_reference(rank):
        g = torch.Generator().manual_seed(seed)
        x_full = torch.randn((rows, hidden), generator=g, dtype=torch.bfloat16)
        ffn, backend, gu, dn = _make_prequant_ffn(hidden, shared_inter, num_experts, top_k, seed, rank)
        # Compute exact reference matching swiglu_quantize_rows (k_alignment=64 or 128).
        logits, _ = ffn.experts.gate(x_full)
        w, ids = ffn.experts.router.select_experts(
            hidden_states=x_full, router_logits=logits, topk_indices_dtype=torch.int32, input_ids=None
        )
        vals, srows, smma = ffn_mxfp8.quantize_mxfp8_rows_ref(x_full)
        routed_out = torch.empty_like(x_full)
        backend.apply_prequantized(output=routed_out, values=vals, scale_rows=srows, topk_weights=w, topk_ids=ids)
        gu_out = gu.apply_prequantized(vals, srows, smma, out_dtype=x_full.dtype)
        mxfp8_mod = sys.modules["b12x.quantization.mxfp8"]
        k_align = 64 if shared_inter % 128 == 64 else 128
        vs, srs, sms = mxfp8_mod.dense_rows_storage_shapes(rows, shared_inter, k_alignment=k_align)
        iv = torch.empty(vs, dtype=torch.float8_e4m3fn)
        isr = torch.empty(srs, dtype=torch.uint8)
        ism = torch.empty(sms, dtype=torch.uint8)
        mxfp8_mod.swiglu_quantize_rows(gu_out, iv, isr, ism, limit=7.0, expected_m=rows, min_amax=1e-4)
        sh_out = dn.apply_prequantized(iv, isr, ism, out_dtype=x_full.dtype)
        partial = routed_out * ffn.experts.routed_scaling_factor + sh_out
        return tp_world.group().all_reduce(partial).to(x_full.dtype)

    ref_outputs, _ = tp_world.run(world, run_reference)

    def run_owned(rank):
        g = torch.Generator().manual_seed(seed)
        x_full = torch.randn((rows, hidden), generator=g, dtype=torch.bfloat16)
        ffn, backend, gu, dn = _make_prequant_ffn(hidden, shared_inter, num_experts, top_k, seed, rank)
        geom = core.row_geometry(rows, world, rank, min_owned=1)
        own = core.Ownership(geom, tp_world.group(), fakes.gather_rows, {}, boundary=1, ffn_mxfp8=True)
        x_owned = own.local(x_full).contiguous()
        assert ffn_mxfp8.can_run_prequant_ffn(ffn, x_owned, own)
        partial = ffn_mxfp8.run_prequant_ffn_unreduced(ffn, x_owned, None, own)
        out_owned = own.reduce_scatter(partial).to(x_owned.dtype)
        assert own.ffn_mxfp8_gathers == 1
        assert own.all_gathers == 1
        assert own.route_gathers == 0
        assert own.shared_expert_mxfp8_layers == 1
        assert own.shared_expert_swiglu_mxfp8_layers == 1
        assert backend.prequant_calls == 1
        assert gu.prequant_calls == 1 and gu.bf16_calls == 0
        assert dn.prequant_calls == 1 and dn.bf16_calls == 0
        return out_owned

    owned_outputs, group = tp_world.run(world, run_owned)
    expected_packed_cols = ffn_mxfp8.packed_ffn_bf16_cols(hidden, top_k)
    assert group.calls == [
        ("all_gather", (rows // world, expected_packed_cols)),
        ("reduce_scatter", (rows, hidden)),
    ]
    reconstructed = torch.cat(owned_outputs, dim=0)
    assert torch.equal(reconstructed.view(torch.uint16), ref_outputs[0].view(torch.uint16))


def test_configure_falls_back_transparently_when_any_rank_lacks_w37_b12x(monkeypatch):
    """If DS41_ROW_SHARD_FFN_MXFP8=1 is set and any rank lacks W37 b12x, all ranks fall back."""
    world = 4
    monkeypatch.setenv(ds41_row_shard.FLAG, "1")
    monkeypatch.setenv(ds41_row_shard.FFN_MXFP8_FLAG, "1")
    monkeypatch.setenv(ds41_row_shard.MTP_SHARD_FLAG, "0")
    monkeypatch.setenv(ds41_row_shard.ROUTES_FLAG, "0")
    monkeypatch.setenv(ds41_row_shard.LOCAL_QUERIES_FLAG, "0")
    monkeypatch.setenv(ds41_row_shard.KV_LATENTS_FLAG, "0")
    monkeypatch.setenv(ds41_row_shard.COMPRESSOR_LATENTS_FLAG, "0")
    monkeypatch.setenv(ds41_row_shard.LOCAL_INDEXER_FLAG, "0")
    monkeypatch.setenv(ds41_row_shard.BOUNDARY_LATENTS_FLAG, "0")
    monkeypatch.setenv(ds41_row_shard.ENCODER_ONLY_FLAG, "0")
    monkeypatch.setenv(ds41_row_shard.INDEXER_FLAG, "0")

    def _all_gather_object(out_list, obj, group=None):
        g = tp_world.group()
        g._barrier.wait()
        g._slots[tp_world.rank()] = obj
        g._barrier.wait()
        for i in range(g.world_size):
            out_list[i] = g._slots[i]
        g._barrier.wait()

    monkeypatch.setattr(torch.distributed, "all_gather_object", _all_gather_object)
    monkeypatch.setattr(ds41_row_shard, "_static_error", lambda model, w: None)

    vllm_dist = types.ModuleType("vllm.distributed")
    vllm_dist.get_tp_group = lambda: SimpleNamespace(
        world_size=tp_world.group().world_size,
        rank_in_group=tp_world.rank(),
        cpu_group=None,
    )
    monkeypatch.setitem(sys.modules, "vllm.distributed", vllm_dist)

    # Simulate rank 3 running unmodified b12x while ranks 0..2 have W37.
    monkeypatch.setattr(
        ds41_row_shard,
        "probe_b12x_ffn_capabilities",
        lambda: ffn_mxfp8.B12xFFNCapabilities(prequant_moe=(tp_world.rank() != 3)),
    )

    def run_rank(rank):
        model = SimpleNamespace(layers=[object(), object()], ced_decoder_start=1)
        ds41_row_shard.configure(model)
        return model._ds41_row_shard_ffn_mxfp8

    results, _ = tp_world.run(world, run_rank)
    assert results == [False] * world


# -- 5. Phase 2D: mtp.0.main_proj output-sharding -----------------------------
@pytest.mark.parametrize("world", [2, 4, 8])
def test_mtp_main_proj_partition_and_0ulp_parity_on_tp2_4_8(world):
    hidden, in_features, tokens = 5120, 15360, 12
    gen = torch.Generator().manual_seed(2026 + world)
    # Use small-rank test dimensions scaled proportionally or full 5120x15360 slice check:
    for rank in range(world):
        part = mtp_shard.mtp_main_proj_partition(hidden, world, rank, block_size=32)
        assert part == slice(rank * (hidden // world), (rank + 1) * (hidden // world))
        assert (part.stop - part.start) % 64 == 0

    # Full-shape weight & scale partition check (no heavy matmul on 5120x15360 CPU):
    full_scale = torch.arange((hidden // 32) * (in_features // 32), dtype=torch.uint8).view(
        hidden // 32, in_features // 32
    )
    dummy_w = torch.empty((hidden, in_features), dtype=torch.uint8)
    s0, sc0 = mtp_shard.shard_main_proj_weight(dummy_w, full_scale, world=world, rank=0, block_size=32)
    assert s0.shape == (hidden // world, in_features)
    assert sc0.shape == ((hidden // world) // 32, in_features // 32)

    # Bit-exact 0-ULP BF16 matmul + column all-gather parity across simulated TP ranks.
    test_hidden = 512  # divisible by 8 * 64 = 512
    test_in = 3 * test_hidden
    aux = torch.randn((tokens, test_in), generator=gen, dtype=torch.bfloat16)
    weight = torch.randn((test_hidden, test_in), generator=gen, dtype=torch.bfloat16)
    scale = torch.randint(100, 140, (test_hidden // 32, test_in // 32), generator=gen, dtype=torch.uint8)
    ref_out = aux @ weight.t()

    def run_rank(rank):
        w_shard, s_shard = mtp_shard.shard_main_proj_weight(
            weight, scale, world=world, rank=rank, block_size=32
        )
        assert w_shard.shape == (test_hidden // world, test_in)
        assert s_shard.shape == ((test_hidden // world) // 32, test_in // 32)
        return mtp_shard.sharded_main_proj_forward(
            aux, w_shard, tp_world.group(), world=world, rank=rank, block_size=32
        )

    outputs, group = tp_world.run(world, run_rank)
    assert group.calls == [("all_gather", (tokens, test_hidden // world))]
    for rank, got in enumerate(outputs):
        assert got.shape == (tokens, test_hidden)
        assert got.dtype == torch.bfloat16
        assert torch.equal(got.view(torch.uint16), ref_out.view(torch.uint16)), (
            f"rank {rank} differed from replicated main_proj"
        )


@pytest.mark.parametrize("world", [1, 3, 6])
def test_mtp_main_proj_noop_on_unsupported_tp_sizes_and_unaligned(world):
    hidden = 5120
    assert mtp_shard.mtp_main_proj_partition(hidden, world, 0, block_size=32) is None
    w = torch.randn((256, 384), dtype=torch.bfloat16)
    s = torch.ones((256 // 32, 384 // 32), dtype=torch.uint8)
    w_out, s_out = mtp_shard.shard_main_proj_weight(w, s, world=world, rank=0, block_size=32)
    assert w_out is w and s_out is s

    # Unaligned hidden size on TP4 (e.g., 192 not divisible by 4 * 64 = 256) is also a no-op.
    assert mtp_shard.mtp_main_proj_partition(192, 4, 0, block_size=32) is None


def test_make_mtp_main_proj_selects_column_parallel_vs_replicated():
    calls = []

    class FakeReplicated:
        def __init__(self, *args, **kwargs):
            calls.append(("replicated", args, kwargs))

    class FakeColumnParallel:
        def __init__(self, *args, **kwargs):
            calls.append(("column_parallel", args, kwargs))

    qcfg = SimpleNamespace(weight_block_size=[32, 32])

    # TP4 -> ColumnParallelLinear(..., gather_output=True)
    mtp_shard.make_mtp_main_proj(
        FakeReplicated,
        FakeColumnParallel,
        15360,
        5120,
        bias=False,
        return_bias=False,
        quant_config=qcfg,
        prefix="model.main_proj",
        world_size=4,
        rank=2,
    )
    assert calls[-1][0] == "column_parallel"
    assert calls[-1][2]["gather_output"] is True
    assert calls[-1][2]["return_bias"] is False

    # TP1, TP3, TP6 -> ReplicatedLinear no-op
    for world in (1, 3, 6):
        mtp_shard.make_mtp_main_proj(
            FakeReplicated,
            FakeColumnParallel,
            15360,
            5120,
            bias=False,
            return_bias=False,
            quant_config=qcfg,
            prefix="model.main_proj",
            world_size=world,
            rank=0,
        )
        assert calls[-1][0] == "replicated"


def test_register_supports_standalone_mtp_shard_and_validates_ffn_mxfp8(monkeypatch):
    installed = []
    monkeypatch.setattr(ds41_row_shard, "install", lambda: installed.append(True))
    for flag in (
        ds41_row_shard.FLAG,
        ds41_row_shard.ENCODER_ONLY_FLAG,
        ds41_row_shard.FFN_MXFP8_FLAG,
        ds41_row_shard.MTP_SHARD_FLAG,
    ):
        monkeypatch.delenv(flag, raising=False)

    # Standalone MTP_SHARD=1 (PREFILL=0, ENCODER_ONLY=0) installs.
    monkeypatch.setenv(ds41_row_shard.MTP_SHARD_FLAG, "1")
    ds41_row_shard.register()
    assert len(installed) == 1

    # Invalid FFN_MXFP8 value is rejected.
    monkeypatch.setenv(ds41_row_shard.FFN_MXFP8_FLAG, "invalid")
    with pytest.raises(PatchRefused, match=ds41_row_shard.FFN_MXFP8_FLAG):
        ds41_row_shard.register()


def test_prequant_moe_call_factory_never_compiles_cute_in_no_compilation(monkeypatch):
    """_prequant_moe_call_factory must not call quantize_mxfp8_rows_cute on CUDA."""
    _install_fake_b12x(monkeypatch, with_w37=True)

    def _forbid_cute(*args, **kwargs):
        raise AssertionError("quantize_mxfp8_rows_cute must not run inside no_compilation")

    monkeypatch.setattr(
        sys.modules["b12x._lib.quant.mxfp8_rows"],
        "quantize_mxfp8_rows_cute",
        _forbid_cute,
    )

    class _FakeCudaDevice:
        type = "cuda"

    orig_empty = torch.empty
    orig_full = torch.full
    orig_arange = torch.arange

    def _cpu_empty(size, *args, **kwargs):
        if kwargs.get("device") is not None:
            kwargs = {**kwargs, "device": "cpu"}
        return orig_empty(size, *args, **kwargs)

    def _cpu_full(size, fill_value, *args, **kwargs):
        if kwargs.get("device") is not None:
            kwargs = {**kwargs, "device": "cpu"}
        return orig_full(size, fill_value, *args, **kwargs)

    def _cpu_arange(*args, **kwargs):
        if kwargs.get("device") is not None:
            kwargs = {**kwargs, "device": "cpu"}
        return orig_arange(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _cpu_empty)
    monkeypatch.setattr(torch, "full", _cpu_full)
    monkeypatch.setattr(torch, "arange", _cpu_arange)

    prepared = SimpleNamespace(device=_FakeCudaDevice(), hidden_size=256, num_experts=16)
    fake_state = SimpleNamespace(
        scratch=SimpleNamespace(scratch_specs=lambda: ()),
        bind=lambda **kw: SimpleNamespace(run=lambda: None),
    )
    factory = ffn_mxfp8._prequant_moe_call_factory(
        tokens=64, topk=6, prepared=prepared, output_dtype=torch.bfloat16
    )
    pcall = factory(fake_state)
    pcall.produce(0)


def test_b12x_experts_patch_declares_mxfp8_quant_plan_alongside_moe_prequant(monkeypatch):
    fused_moe_mod, mxfp8_mod = _install_fake_b12x(monkeypatch, with_w37=True)

    @dataclass(frozen=True, kw_only=True)
    class Mxfp8Query:
        rows: int
        columns: int
        dtype: str
        value_order: str
        scale_rows_layout: str
        scale_rows_storage: str
        scale_mma_layout: str
        scale_mma_storage: str

    planned_queries = []

    class FakeMxfp8Plan:
        def __init__(self, query):
            self.query = query

        def request(self, *, name, prepare_call=None):
            return SimpleNamespace(name=name, prepare_call=prepare_call, query=self.query)

    mxfp8_mod.Mxfp8Query = Mxfp8Query
    mxfp8_mod.plan = lambda query: planned_queries.append(query) or FakeMxfp8Plan(query)
    mxfp8_mod.quantize_rows = lambda *args, **kwargs: None

    class FakeMoePlan:
        def __init__(self, cap):
            self.cap = cap
            self.token_counts = cap.warmup_token_counts

        def request(self, *, name, prepare_calls=None, benchmark_calls=None, prepare_call=None, benchmark_call=None):
            return SimpleNamespace(name=name, prepare_calls=prepare_calls, prepare_call=prepare_call)

    fused_moe_mod.plan_execution = lambda *, experts, capacity, routing=None, invocation=None: FakeMoePlan(capacity)

    b12x_vllm_mod = types.ModuleType("fake_vllm_b12x_moe_mxfp8")
    b12x_vllm_mod._require_b12x_fused_moe = lambda: fused_moe_mod
    b12x_vllm_mod._normalize_topk_weights = lambda w: w

    @dataclass
    class FakeUnit:
        name: str
        key: tuple
        requests: tuple
        stage: str

    b12x_vllm_mod.B12xPreparationUnit = FakeUnit

    class FakeB12xExperts:
        scales_expanded = False

        def __init__(self):
            self._quant_mode = "w4a8_mx"
            self._source_format = "fp4_e8m0_k32"
            self._w13_layout = "w31"
            self._apply_router_weight_on_input = False
            self.output_dtype = torch.bfloat16
            self.moe_config = SimpleNamespace(experts_per_token=6, in_dtype=torch.bfloat16, num_experts=32)
            self._prepared_obj = SimpleNamespace(device=torch.device("cpu"), hidden_size=256, num_experts=32)

        def _prepared(self):
            return self._prepared_obj

        def get_b12x_preparation_units(self, layer, workload):
            return (FakeUnit("W4A8_MX", ("base",), (), "weights"),)

        def workspace_shapes(self, *args, **kwargs):
            return (0,), (1,), (1, 1)

        def apply(self, *args, **kwargs):
            return None

    b12x_vllm_mod.B12xExperts = FakeB12xExperts
    assert ffn_mxfp8.patch_b12x_moe(b12x_vllm_mod, ds41_row_shard.MARKER) is True

    layer = SimpleNamespace(activation="silu", apply_router_weight_on_input=False)
    workload = SimpleNamespace(
        stage="weights",
        max_tokens=512,
        fixed_token_counts=(8, 64),
        output_dtype=torch.bfloat16,
    )
    expert_obj = FakeB12xExperts()
    units = expert_obj.get_b12x_preparation_units(layer, workload)
    assert len(units) == 2
    assert len(units[1].requests) == 2
    assert units[1].requests[0].name == f"fused_moe_prequant:{id(layer)}"
    assert units[1].requests[1].name == f"mxfp8_ffn_quant:{id(layer)}"
    assert expert_obj._ds41_mxfp8_quant_plan is not None
    assert len(planned_queries) == 1
    assert planned_queries[0].rows == 512
    assert planned_queries[0].columns == 256
    assert planned_queries[0].scale_rows_layout == "grouped"
    assert planned_queries[0].scale_mma_layout == "linear_storage"

    # Prime callback runs through state.run without invoking unfrozen compile.
    run_calls = []
    fake_state = SimpleNamespace(run=lambda *args: run_calls.append(args))
    pcall = units[1].requests[1].prepare_call(fake_state)
    pcall.produce()
    pcall.run()
    assert len(run_calls) == 1


def test_run_prequant_shared_experts_prefers_prepared_swiglu_plan_and_warns_once(monkeypatch, caplog):
    _, mxfp8_mod = _install_fake_b12x(monkeypatch, with_w37=True)
    rows, hidden, shared_inter = 8, 256, 128
    gen = torch.Generator().manual_seed(99)
    x = torch.randn((rows, hidden), generator=gen, dtype=torch.bfloat16)
    vals, srows, smma = ffn_mxfp8.quantize_mxfp8_rows_ref(x)

    gu_w = torch.randn((2 * shared_inter, hidden), generator=gen, dtype=torch.bfloat16) * 0.05
    dn_w = torch.randn((hidden, shared_inter), generator=gen, dtype=torch.bfloat16) * 0.05
    gu_lin = _PreQuantLinear(gu_w)
    dn_lin = _PreQuantLinear(dn_w, physical_k=shared_inter)
    shared_mlp = SimpleNamespace(
        gate_up_proj=gu_lin,
        act_fn=SiluAndMulWithClamp(limit=10.0),
        down_proj=dn_lin,
    )
    prequant = ffn_mxfp8.PreQuantFFNState(
        values=vals,
        scale_rows=srows,
        scale_mma=smma,
        topk_ids=torch.zeros((rows, 6), dtype=torch.int32),
        topk_weights=torch.ones((rows, 6), dtype=torch.float32),
        output_dtype=torch.bfloat16,
    )
    own = SimpleNamespace(shared_expert_mxfp8_layers=0, shared_expert_swiglu_mxfp8_layers=0)

    # 1. Prepared _ds41_swiglu_mxfp8_plan bypasses mxfp8.swiglu_quantize_rows.
    prep_types_mod = types.ModuleType("b12x.preparation.types")
    prepared_calls = []

    def _fake_launcher(gate_up, iv, isr, ism):
        prepared_calls.append(tuple(gate_up.shape))
        iv.fill_(0)
        isr.fill_(ffn_mxfp8._UE8M0_BIAS)

    prep_types_mod.require_prepared = lambda plan, component, device: _fake_launcher
    monkeypatch.setitem(sys.modules, "b12x.preparation.types", prep_types_mod)
    shared_mlp._ds41_swiglu_mxfp8_plan = SimpleNamespace(prepared=object())
    monkeypatch.setattr(
        mxfp8_mod,
        "swiglu_quantize_rows",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unfrozen swiglu should not be called")),
    )
    ffn_mxfp8.run_prequant_shared_experts(shared_mlp, prequant, own)
    assert prepared_calls == [(rows, 2 * shared_inter)]
    assert own.shared_expert_swiglu_mxfp8_layers == 1

    # 2. If swiglu_quantize_rows raises without a prepared plan, warning logs only once.
    del shared_mlp._ds41_swiglu_mxfp8_plan
    monkeypatch.setattr(
        mxfp8_mod,
        "swiglu_quantize_rows",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("frozen test error")),
    )
    with caplog.at_level("WARNING", logger="vllm.ds41_row_shard"):
        ffn_mxfp8.run_prequant_shared_experts(shared_mlp, prequant, own)
        ffn_mxfp8.run_prequant_shared_experts(shared_mlp, prequant, own)
    warnings = [r for r in caplog.records if "swiglu_quantize_rows unavailable" in r.message]
    assert len(warnings) == 1


def test_ffn_mxfp8_hotpath_caches_caps_skips_smma_and_reuses_scratch(monkeypatch):
    _install_fake_b12x(monkeypatch, with_w37=True)
    probe_calls = [0]
    orig_probe = ffn_mxfp8.probe_b12x_ffn_capabilities

    def _counting_probe():
        probe_calls[0] += 1
        return orig_probe()

    monkeypatch.setattr(ffn_mxfp8, "probe_b12x_ffn_capabilities", _counting_probe)

    hidden, shared_inter, num_experts, top_k = 256, 128, 16, 6
    rows, world = 32, 4
    seed = 73
    g = torch.Generator().manual_seed(seed)
    x_full = torch.randn((rows, hidden), generator=g, dtype=torch.bfloat16)

    # 1. quantize_owned_ffn_rows(..., need_scale_mma=False) matches full quantization bit-for-bit.
    vals_full, srows_full, smma_full = ffn_mxfp8.quantize_owned_ffn_rows(x_full)
    vals_no_mma, srows_no_mma, smma_none = ffn_mxfp8.quantize_owned_ffn_rows(
        x_full, need_scale_mma=False
    )
    assert smma_full is not None and smma_none is None
    assert torch.equal(vals_full.view(torch.uint8), vals_no_mma.view(torch.uint8))
    assert torch.equal(srows_full, srows_no_mma)

    # 2. _FFNScratch reuses exact buffer storage when shape/dtype/device match, reallocates otherwise.
    scratch = ffn_mxfp8._FFNScratch()
    t1 = scratch.borrow("routed_out", (rows, hidden), torch.bfloat16, torch.device("cpu"))
    t2 = scratch.borrow("routed_out", (rows, hidden), torch.bfloat16, torch.device("cpu"))
    t3 = scratch.borrow("routed_out", (rows * 2, hidden), torch.bfloat16, torch.device("cpu"))
    assert t2 is t1 and t2.data_ptr() == t1.data_ptr()
    assert t3 is not t1 and t3.shape == (rows * 2, hidden)

    # 3. Across 4 layers sharing one Ownership, probe_b12x_ffn_capabilities runs only once
    #    and outputs match the baseline path bit-for-bit (including routed_scaling_factor != 1.0).
    def run_rank(rank):
        g_rank = torch.Generator().manual_seed(seed)
        x_in = torch.randn((rows, hidden), generator=g_rank, dtype=torch.bfloat16)
        ffn, _, _, _ = _make_prequant_ffn(hidden, shared_inter, num_experts, top_k, seed, rank)
        ffn.experts.routed_scaling_factor = 1.5
        geom = core.row_geometry(rows, world, rank, min_owned=1)
        own = core.Ownership(geom, tp_world.group(), fakes.gather_rows, {}, boundary=4, ffn_mxfp8=True)
        x_owned = own.local(x_in).contiguous()

        ref_partial = ffn(x_in, None)
        ref_owned = own.local(ref_partial).contiguous()

        outs = [
            own.reduce_scatter(ffn_mxfp8.run_prequant_ffn_unreduced(ffn, x_owned, None, own)).to(x_owned.dtype)
            for _ in range(4)
        ]
        for out in outs:
            assert torch.equal(out.view(torch.uint16), ref_owned.view(torch.uint16))
        assert hasattr(own, "_ffn_mxfp8_caps")
        assert hasattr(own, "_ffn_scratch")
        return True

    results, _ = tp_world.run(world, run_rank)
    assert all(results)
    # 1 probe per rank (NOT 4 layers * 4 ranks = 16).
    assert probe_calls[0] == world


