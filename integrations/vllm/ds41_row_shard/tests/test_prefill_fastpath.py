"""CPU equivalence and regression tests for DS4.1 Phase 1 prefill fastpath optimizations.

Covers:
1B: Local indexer compact 2,560-col gather, rank-local query/scoring, and skipped top-k gather.
1C: Layer-20 ratio-1 boundary latents shard-local prepare_global_kv (terminal and encoder-only).
1D: Fused dtype-grouped Layer-20 suffix compaction (compact_group).
1A: Encoder-only non-terminal prefill (DeepseekV41ModelState, DeepseekV4Model, DFlashSpeculator).
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import ds41_row_shard
from ds41_row_shard import core, local_query
from ds41_row_shard.source_edit import PatchRefused
import fakes
import tp_world

HIDDEN = 8
LAYERS = 7
BOUNDARY = 4
ENGRAM = {1: 0, 3: 1}


# -- 1B: Local indexer & compact 2,560-col gather -----------------------------


@pytest.mark.parametrize("world", [2, 4, 8])
def test_local_indexer_project_inputs_packs_only_kv_and_compressor_latents(world):
    rows = 16 * world
    q_lora_rank = 1280
    kv_dim = 512
    hidden_dim = 16
    g = torch.Generator().manual_seed(11)
    hidden = torch.randn(rows, hidden_dim, generator=g, dtype=torch.bfloat16)
    w_fused = torch.randn(hidden_dim, q_lora_rank + kv_dim, generator=g, dtype=torch.bfloat16)
    w_val = torch.randn(hidden_dim, 512, generator=g, dtype=torch.bfloat16)
    w_gate = torch.randn(hidden_dim, 512, generator=g, dtype=torch.bfloat16)
    w_weights = torch.randn(hidden_dim, 32, generator=g, dtype=torch.bfloat16)

    expected_qr_kv = hidden @ w_fused
    expected_qr, expected_kv = expected_qr_kv.split((q_lora_rank, kv_dim), dim=-1)
    expected_values = (hidden @ w_val).to(torch.float32)
    expected_gates = (hidden @ w_gate).to(torch.float32)
    expected_weights = hidden @ w_weights

    def run_rank(rank):
        geometry = core.row_geometry(rows, world, rank, min_owned=1)
        own = core.Ownership(
            geometry,
            tp_world.group(),
            fakes.gather_rows,
            {},
            BOUNDARY,
            local_queries=True,
            gather_kv_latents=True,
            gather_compressor_latents=True,
            local_indexer=True,
        )
        weight_calls = []

        class FakeCompressor:
            compress_ratio = 2

            def __init__(self):
                self._values = torch.empty((rows, 512), dtype=torch.float32)
                self._gates = torch.empty((rows, 512), dtype=torch.float32)

            def _project(self, h):
                n = h.shape[0]
                self._values[:n].copy_((h @ w_val).to(torch.float32))
                self._gates[:n].copy_((h @ w_gate).to(torch.float32))

        compressor = FakeCompressor()

        def weights_proj(h):
            weight_calls.append(h.shape[0])
            return h @ w_weights

        attention = SimpleNamespace(
            layer_id=2,
            candidate_source_layer=BOUNDARY,
            is_draft=False,
            q_lora_rank=q_lora_rank,
            _ds41_query_replica=object(),
            compressor=compressor,
            indexer=SimpleNamespace(weights_proj=weights_proj),
            fused_wqa_wkv=lambda h: (h @ w_fused, None),
        )
        owned_hidden = own.local(hidden)
        core.STATE.ownership = own
        try:
            with own.unreduced_attention():
                qr_kv = local_query._project_inputs(attention, owned_hidden)
                # weights_proj must NOT run during _project_inputs when local_indexer=True.
                assert weight_calls == []
                assert qr_kv.shape == (geometry.owned, q_lora_rank + kv_dim)
                qr, kv = qr_kv.split((q_lora_rank, kv_dim), dim=-1)
                assert torch.equal(qr, own.local(expected_qr))
                # _gather_kv returns the pre-gathered full KV with zero extra collectives.
                kv_full = local_query._gather_kv(attention, kv)
                assert torch.equal(kv_full, expected_kv)
                assert own.kv_latent_gathers == 0
                assert own.compressor_latent_gathers == 1
                assert own.all_gathers == 1
                assert torch.equal(compressor._values[:rows], expected_values)
                assert torch.equal(compressor._gates[:rows], expected_gates)
                # _index_weights runs on owned hidden_states (4x less compute at TP4).
                weights = local_query._index_weights(attention, owned_hidden)
                assert weight_calls == [geometry.owned]
                assert torch.equal(weights, own.local(expected_weights))
            assert core.STATE.compressor_inputs is None
        finally:
            core.STATE.ownership = None
        return True

    outputs, group = tp_world.run(world, run_rank)
    assert all(outputs)
    # Packed bytes/row: kv (512*2=1024) + _values (512*4=2048) + _gates (512*4=2048) = 5120 B
    # (2,560 BF16-equivalent cols; -33.9% vs 7,744 B with qr + weights).
    assert group.calls == [("all_gather", (rows // world, 5120))]


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("owned_rows,chunk_rows", [(8, 4), (4, 8)])
def test_local_indexer_positions_slice_and_scoring_skip_all_gather(world, owned_rows, chunk_rows):
    rows = owned_rows * world
    positions = torch.arange(rows, dtype=torch.int64) + 1000
    full_iq = torch.arange(rows * 6, dtype=torch.int32).reshape(rows, 6)
    expected_topk = full_iq[:, :3] * 10 + positions[:, None].to(torch.int32)

    def run_rank(rank):
        geometry = core.row_geometry(rows, world, rank, min_owned=1)
        own = core.Ownership(
            geometry,
            tp_world.group(),
            fakes.gather_rows,
            {},
            BOUNDARY,
            shard_indexer=False,
            local_queries=True,
            gather_kv_latents=True,
            gather_compressor_latents=True,
            local_indexer=True,
        )
        attention = SimpleNamespace(
            layer_id=2,
            candidate_source_layer=BOUNDARY,
            is_draft=False,
            _ds41_query_replica=object(),
            compressor=object(),
            indexer=object(),
            topk_indices_buffer=torch.full_like(expected_topk, -1),
        )
        local_iq = own.local(full_iq)
        core.STATE.ownership = own
        try:
            pos_local = local_query._index_positions(attention, positions, local_iq)
            assert torch.equal(pos_local, own.local(positions))
            assert local_query._index_positions(attention, positions, full_iq) is positions

            offsets = core.indexer_score_offsets(attention, rows, chunk_rows)
            for offset in offsets:
                end = core.indexer_score_end(attention, offset, chunk_rows, rows)
                assert geometry.start <= offset < end <= geometry.start + geometry.owned
                sliced_iq = core.index_slice(local_iq, offset, end)
                assert torch.equal(sliced_iq, full_iq[offset:end])
                attention.topk_indices_buffer[offset:end] = (
                    sliced_iq[:, :3] * 10 + positions[offset:end, None].to(torch.int32)
                )
            core.publish_index_rows(attention, rows, chunk_rows)
            assert own.local_indexer_layers == 1
            assert own.indexer_gathers == 0
            owned_slice = slice(geometry.start, geometry.start + geometry.owned)
            assert torch.equal(
                attention.topk_indices_buffer[owned_slice],
                expected_topk[owned_slice],
            )
            # Out-of-range slice against local tensor fails fast.
            bad_offset = 0 if rank > 0 else geometry.owned
            with pytest.raises(RuntimeError, match="outside owned range"):
                core.index_slice(local_iq, bad_offset, bad_offset + 1)
        finally:
            core.STATE.ownership = None
        return True

    outputs, group = tp_world.run(world, run_rank)
    assert all(outputs)
    assert group.calls == []


def test_index_slice_ignores_compacted_boundary_and_decoder_rows_matching_owned_count():
    world, rows = 4, 8192
    owned = rows // world

    def run_rank(rank):
        geometry = core.row_geometry(rows, world, rank, min_owned=1)
        own = core.Ownership(
            geometry,
            tp_world.group(),
            fakes.gather_rows,
            {},
            boundary=20,
            shard_indexer=False,
            local_queries=True,
            gather_kv_latents=True,
            gather_compressor_latents=True,
            local_indexer=True,
        )
        compacted = torch.arange(owned * 4, dtype=torch.int32).reshape(owned, 4)
        owned_iq = torch.arange(owned * 4, dtype=torch.int32).reshape(owned, 4) + 100
        boundary_attn = SimpleNamespace(
            layer_id=20,
            candidate_source_layer=20,
            is_draft=False,
            _ds41_query_replica=None,
            compressor=object(),
            indexer=object(),
        )
        decoder_attn = SimpleNamespace(
            layer_id=24,
            candidate_source_layer=20,
            is_draft=False,
            _ds41_query_replica=None,
            compressor=None,
            indexer=object(),
        )
        local_attn = SimpleNamespace(
            layer_id=2,
            candidate_source_layer=20,
            is_draft=False,
            _ds41_query_replica=object(),
            compressor=object(),
            indexer=object(),
        )
        core.STATE.ownership = own
        try:
            assert torch.equal(
                core.index_slice(compacted, 0, 256, boundary_attn),
                compacted[0:256],
            )
            assert torch.equal(
                core.index_slice(compacted, 0, 256, decoder_attn),
                compacted[0:256],
            )
            with own.unreduced_attention():
                assert torch.equal(
                    core.index_slice(
                        owned_iq, geometry.start, geometry.start + 256, local_attn
                    ),
                    owned_iq[0:256],
                )
                if rank > 0:
                    with pytest.raises(RuntimeError, match="outside owned range"):
                        core.index_slice(owned_iq, 0, 256, local_attn)
        finally:
            core.STATE.ownership = None
        return True

    outputs, _ = tp_world.run(world, run_rank)
    assert all(outputs)


# -- 1D: Fused dtype-grouped Layer-20 suffix compaction -----------------------


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("include_x", [False, True])
def test_compact_group_mixed_bf16_fp32_matches_full_gather(world, include_x):
    rows = 8 * world
    g = torch.Generator().manual_seed(23)
    x = torch.randn(rows, 16, generator=g, dtype=torch.bfloat16)
    residual = torch.randn(rows, 4, 16, generator=g, dtype=torch.bfloat16)
    post_mix = torch.randn(rows, 4, generator=g, dtype=torch.float32)
    res_mix = torch.randn(rows, 4, 4, generator=g, dtype=torch.float32)
    attn_pre = torch.randn(rows, 4, generator=g, dtype=torch.float32)
    indices = torch.tensor([rows - 1, 0, rows // 2, -1, 3, rows - 2, -1])

    full_tensors = (
        (x, residual, post_mix, res_mix, attn_pre)
        if include_x
        else (residual, post_mix, res_mix, attn_pre)
    )
    expected = tuple(fakes.gather_rows(t, indices) for t in full_tensors)

    def run_rank(rank):
        own = core.Ownership(
            core.row_geometry(rows, world, rank, min_owned=1),
            tp_world.group(),
            fakes.gather_rows,
            {},
            BOUNDARY,
        )
        local_tensors = tuple(own.local(t) for t in full_tensors)
        got = own.compact_group(local_tensors, indices)
        assert own.compactions == len(full_tensors)
        assert own.compaction_reduces == 2
        for tensor, want in zip(got, expected, strict=True):
            assert tensor.is_contiguous()
            assert tensor.dtype == want.dtype
            assert tensor.shape == want.shape
            assert torch.equal(tensor, want)
        return got

    _, group = tp_world.run(world, run_rank)
    bf16_cols = (16 + 64) if include_x else 64
    fp32_cols = 4 + 16 + 4
    expected_bf16_shape = (indices.numel(), bf16_cols) if include_x else (indices.numel(), 4, 16)
    assert group.calls == [
        ("all_reduce", expected_bf16_shape),
        ("all_reduce", (indices.numel(), fp32_cols)),
    ]


def test_compact_group_empty_and_single_tensor():
    rows, world = 8, 2
    full = torch.randn(rows, 4, dtype=torch.float32)
    indices = torch.tensor([0, 5, -1])

    def run_rank(rank):
        own = core.Ownership(
            core.row_geometry(rows, world, rank, min_owned=1),
            tp_world.group(),
            fakes.gather_rows,
            {},
            BOUNDARY,
        )
        assert own.compact_group((), indices) == ()
        (single,) = own.compact_group((own.local(full),), indices)
        assert own.compactions == 1 and own.compaction_reduces == 1
        assert torch.equal(single, fakes.gather_rows(full, indices))

    _, group = tp_world.run(world, run_rank)
    assert group.calls == [("all_reduce", (3, 4))]


# -- 1C: Layer-20 shard-local boundary latents --------------------------------


class _FakeBoundaryCompressor:
    compress_ratio = 1

    def __init__(self, rows: int, hidden: int, latent_dim: int, weight: torch.Tensor):
        self.weight = weight
        self._values = torch.empty((rows, latent_dim), dtype=weight.dtype)

    def _project(self, hidden_states: torch.Tensor) -> None:
        n = hidden_states.shape[0]
        self._values[:n].copy_(hidden_states @ self.weight)


def _model_with_boundary_compressor(rows: int, rank: int, seed: int, latent_dim: int = 4):
    shared = torch.Generator().manual_seed(seed)

    def reduce(local):
        return core.attention_reduce(local, tp_world.group().all_reduce)

    comp_weight = torch.randn(HIDDEN, latent_dim, generator=shared, dtype=torch.float64)
    layers = []
    for index in range(LAYERS):
        g = torch.Generator().manual_seed(seed * 1000 + index)
        layer = fakes.FakeLayer(
            HIDDEN, rows, g, rank=0, reduce=reduce, engram_hash_index=ENGRAM.get(index)
        )
        rg = torch.Generator().manual_seed(seed * 1000 + index * 37 + rank + 1)
        layer.attn = fakes.FakeAttention(HIDDEN, rg, rank, reduce)
        layer.ffn = fakes.FakeMoE(HIDDEN, rg, rank)
        if layer.engram is not None:
            eg = torch.Generator().manual_seed(seed * 1000 + index + 500)
            layer.engram = fakes.FakeEngram(rows, HIDDEN, ENGRAM[index], rg, rank, shared=eg)
        if index == BOUNDARY:
            comp = _FakeBoundaryCompressor(rows, HIDDEN, latent_dim, comp_weight)
            layer.attn.compressor = comp

            def prepare_global_kv(positions, hidden_states, attn=layer.attn, c=comp):
                inputs = core.STATE.compressor_inputs
                if inputs is not None and inputs[0] is c:
                    n = inputs[2]
                else:
                    c._project(hidden_states)
                    n = hidden_states.shape[0]
                attn.global_kv.append(c._values[:n].clone() + positions[:n, None] * 1e-3)
                return torch.empty(1)

            layer.attn.prepare_global_kv = prepare_global_kv
        layers.append(layer)
    embed = torch.randn(rows, HIDDEN, generator=shared, dtype=torch.float64)
    return layers, embed


def _inputs(rows: int, seed: int):
    g = torch.Generator().manual_seed(seed + 7)
    positions = torch.arange(rows) + 100
    input_ids = torch.randint(0, 1000, (rows,), generator=g)
    hashes = torch.randint(0, 50, (rows, 2), generator=g)
    mask = torch.rand(rows, generator=g) > 0.25
    half = rows // 2
    ced = torch.tensor(list(range(half - 3, half)) + list(range(rows - 5, rows)) + [-1, -1])
    return positions, input_ids, hashes, mask, ced


def _loop(layers, embed, positions, input_ids, hashes, mask, ced, layer_call):
    hidden, residual, post_mix, res_mix, pre_mix = embed, None, None, None, None
    for index, layer in enumerate(layers):
        boundary = ced if index == BOUNDARY else None
        hidden, residual, post_mix, res_mix, pre_mix = layer_call(
            index, layer, hidden, positions, input_ids, pre_mix, post_mix,
            res_mix, residual, hashes, mask, boundary,
        )
        if boundary is not None:
            positions = fakes.gather_rows(positions, ced)
            input_ids = fakes.gather_rows(input_ids, ced)
    last = layers[-1]._b12x_mhc.post(hidden, residual, post_mix, res_mix)
    return (pre_mix[:, :, None] * last).sum(1)


@pytest.mark.parametrize("world", [2, 4, 8])
def test_boundary_latents_terminal_matches_full_row_forward(world):
    rows = 8 * world
    latent_dim = 4

    def run_ref(rank):
        layers, embed = _model_with_boundary_compressor(rows, rank, seed=17, latent_dim=latent_dim)
        positions, input_ids, hashes, mask, ced = _inputs(rows, seed=17)

        def call(index, layer, *args):
            *head, boundary = args
            return layer.forward(*head, ced_indices=boundary)

        out = _loop(layers, embed, positions, input_ids, hashes, mask, ced, call)
        return out, layers[BOUNDARY].attn.global_kv[0]

    def run_owned(rank):
        layers, embed = _model_with_boundary_compressor(rows, rank, seed=17, latent_dim=latent_dim)
        positions, input_ids, hashes, mask, ced = _inputs(rows, seed=17)
        own = core.Ownership(
            geometry=core.row_geometry(rows, world, rank, min_owned=1),
            group=tp_world.group(),
            gather_rows=fakes.gather_rows,
            layer_index={id(layer): i for i, layer in enumerate(layers)},
            boundary=BOUNDARY,
            gather_boundary_latents=True,
        )
        core.STATE.ownership = own

        def call(index, layer, *args):
            if index <= BOUNDARY:
                return core.owned_layer_forward(layer, own, index, *args)
            *head, boundary = args
            return layer.forward(*head, ced_indices=boundary)

        try:
            out = _loop(layers, embed, positions, input_ids, hashes, mask, ced, call)
            own.finish()
        finally:
            core.STATE.ownership = None
        return out, layers[BOUNDARY].attn.global_kv[0], own

    ref, _ = tp_world.run(world, run_ref)
    owned, group = tp_world.run(world, run_owned)
    for rank in range(world):
        assert torch.equal(owned[rank][0], ref[rank][0])
        assert torch.equal(owned[rank][1], ref[rank][1])
    own0 = owned[0][2]
    assert own0.boundary_latent_gathers == 1
    assert own0.compactions == 5
    assert own0.compaction_reduces == 1
    assert own0.all_gathers == 2 * BOUNDARY + 1
    # Boundary all_gather used the narrow latent width (4), not HIDDEN (8).
    ag_shapes = [shape for kind, shape in group.calls if kind == "all_gather"]
    assert ag_shapes[-1] == (rows // world, latent_dim)
    assert ag_shapes.count((rows // world, HIDDEN)) == 2 * BOUNDARY


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("boundary_latents", [False, True])
def test_boundary_latents_encoder_only_writes_identical_global_kv(world, boundary_latents):
    rows = 8 * world
    latent_dim = 4

    def run_ref(rank):
        layers, embed = _model_with_boundary_compressor(rows, rank, seed=19, latent_dim=latent_dim)
        positions, input_ids, hashes, mask, ced = _inputs(rows, seed=19)

        def call(index, layer, *args):
            *head, boundary = args
            return layer.forward(*head, ced_indices=boundary)

        _loop(layers, embed, positions, input_ids, hashes, mask, ced, call)
        return layers[BOUNDARY].attn.global_kv[0]

    def run_eo(rank):
        layers, embed = _model_with_boundary_compressor(rows, rank, seed=19, latent_dim=latent_dim)
        positions, input_ids, hashes, mask, _ = _inputs(rows, seed=19)
        empty_ced = torch.empty((0,), dtype=torch.int64)
        own = core.Ownership(
            geometry=core.row_geometry(rows, world, rank, min_owned=1),
            group=tp_world.group(),
            gather_rows=fakes.gather_rows,
            layer_index={id(layer): i for i, layer in enumerate(layers)},
            boundary=BOUNDARY,
            gather_boundary_latents=boundary_latents,
            encoder_only=True,
        )
        core.STATE.ownership = own

        def call(index, layer, *args):
            if index <= BOUNDARY:
                return core.owned_layer_forward(layer, own, index, *args)
            raise AssertionError(f"decoder layer {index} must not execute")

        try:
            with pytest.raises(core._EncoderOnlyDone) as exc_info:
                _loop(layers, embed, positions, input_ids, hashes, mask, empty_ced, call)
            assert exc_info.value.dtype == embed.dtype
            own.finish()
        finally:
            core.STATE.ownership = None
        assert layers[BOUNDARY].attn.calls == []
        for idx in range(BOUNDARY + 1, LAYERS):
            assert layers[idx].attn.calls == []
        return layers[BOUNDARY].attn.global_kv[0], own

    ref, _ = tp_world.run(world, run_ref)
    eo, group = tp_world.run(world, run_eo)
    for rank in range(world):
        assert torch.equal(eo[rank][0], ref[rank])
    own0 = eo[0][1]
    assert own0.compactions == 0
    assert own0.compaction_reduces == 0
    assert own0.boundary_latent_gathers == int(boundary_latents)
    assert own0.all_gathers == 2 * BOUNDARY + 1
    assert [kind for kind, _ in group.calls].count("all_reduce") == 0


# -- 1A: DeepseekV41ModelState, DFlashSpeculator, and _model_forward ----------


def _make_model_state_module():
    mod = types.ModuleType(ds41_row_shard.MODEL_STATE_MODULE)
    mod.CED_WINDOW = 128

    class DeepseekV41ModelState:
        def __init__(self, *, ced_state=None, kv_transfer_config=None):
            self.vllm_config = SimpleNamespace(kv_transfer_config=kv_transfer_config)
            self.ced_state = ced_state
            self._ced_prompt_logprobs: set[str] = set()
            self._ced_prefix_start: dict[str, int] = {}
            self._ced_batch = None
            self.stage_calls = []

        def get_ced_indices(self):
            return None if self.ced_state is None else self.ced_state.get_indices()

        def _stage_ced(self, input_batch, *, force_full=False):
            if self.ced_state is None:
                return
            nr = input_batch.num_reqs
            prefix_starts = (
                [0] * nr
                if force_full
                else [self._ced_prefix_start.get(rid, 0) for rid in input_batch.req_ids[:nr]]
            )
            self.stage_calls.append((force_full, prefix_starts))
            self.ced_state.plan = SimpleNamespace(num_tokens=min(4, int(input_batch.num_scheduled_tokens[0])))
            self._ced_batch = input_batch

        def prepare_attn(self, input_batch, cudagraph_mode, *args, for_capture=False, **kwargs):
            self._stage_ced(input_batch, force_full=for_capture)
            return {"decoder_built": self.ced_state is not None and self.ced_state.plan is not None}

        def prepare_dummy_inputs(self, num_reqs, num_tokens):
            if self.ced_state is not None:
                self.ced_state.plan = None
                self._ced_batch = None
            return {"ced_indices": None}

    mod.DeepseekV41ModelState = DeepseekV41ModelState
    return mod


def _batch(
    req_ids,
    *,
    is_prefilling,
    prefill_len,
    computed,
    scheduled,
):
    return SimpleNamespace(
        num_reqs=len(req_ids),
        req_ids=list(req_ids),
        is_prefilling_np=np.array(is_prefilling, dtype=bool),
        prefill_len_np=np.array(prefill_len, dtype=np.int32),
        num_computed_prefill_tokens_np=np.array(computed, dtype=np.int32),
        num_scheduled_tokens=np.array(scheduled, dtype=np.int32),
    )


def test_encoder_only_model_state_staging_and_edge_cases(monkeypatch):
    monkeypatch.setenv(ds41_row_shard.ENCODER_ONLY_FLAG, "1")
    mod = _make_model_state_module()
    monkeypatch.setitem(sys.modules, ds41_row_shard.MODEL_STATE_MODULE, mod)
    ds41_row_shard.patch_model_state(mod)

    class FakeCEDState:
        def __init__(self):
            self.indices = torch.arange(16, dtype=torch.int64)
            self.plan = SimpleNamespace(num_tokens=4)

        def get_indices(self):
            return None if self.plan is None else self.indices[: self.plan.num_tokens]

    state = FakeCEDState()
    ms = mod.DeepseekV41ModelState(ced_state=state)

    # Edge case: remaining == 129 (> CED_WINDOW=128) -> encoder-only!
    b129 = _batch(["r1"], is_prefilling=[True], prefill_len=[8321], computed=[0], scheduled=[8192])
    ms._stage_ced(b129)
    idx = ms.get_ced_indices()
    assert idx is not None and idx.shape == (0,) and idx.dtype == torch.int64
    assert state.plan is None
    assert ms._ced_prefix_start["r1"] == 8192
    assert ms._ced_batch is b129
    assert ms.stage_calls == []

    # Subsequent terminal chunk receives updated _ced_prefix_start["r1"] == 8192.
    b_tail = _batch(["r1"], is_prefilling=[True], prefill_len=[8321], computed=[8192], scheduled=[129])
    ms._stage_ced(b_tail)
    assert ms.stage_calls == [(False, [8192])]
    idx_tail = ms.get_ced_indices()
    assert idx_tail is not None and idx_tail.numel() == 4

    # Edge case: remaining == 128 (NOT > 128) -> normal CED path!
    ms.stage_calls.clear()
    b128 = _batch(["r2"], is_prefilling=[True], prefill_len=[8320], computed=[0], scheduled=[8192])
    ms._stage_ced(b128)
    assert ms.stage_calls == [(False, [0])]
    assert "r2" not in ms._ced_prefix_start

    # force_full=True -> normal path.
    ms.stage_calls.clear()
    ms._stage_ced(b129, force_full=True)
    assert ms.stage_calls == [(True, [0])]

    # prepare_attn with for_capture=True or non-NONE cudagraph_mode -> normal path.
    ms.stage_calls.clear()
    out_cap = ms.prepare_attn(b129, SimpleNamespace(name="NONE"), for_capture=True)
    assert out_cap["decoder_built"] is True
    out_cg = ms.prepare_attn(b129, SimpleNamespace(name="PIECEWISE"), for_capture=False)
    assert out_cg["decoder_built"] is True
    # prepare_attn with NONE and for_capture=False -> encoder-only skips decoder_metadata!
    ms.stage_calls.clear()
    out_eager = ms.prepare_attn(b129, SimpleNamespace(name="NONE"), for_capture=False)
    assert out_eager["decoder_built"] is False
    assert ms.get_ced_indices().numel() == 0

    # prepare_dummy_inputs clears encoder-only state cleanly.
    ms.prepare_dummy_inputs(1, 16)
    assert ms.get_ced_indices() is None

    # prompt_logprobs disqualifies batch.
    ms._ced_prompt_logprobs.add("r1")
    ms.stage_calls.clear()
    ms._stage_ced(b129)
    assert len(ms.stage_calls) == 1
    ms._ced_prompt_logprobs.clear()

    # Mixed batch (one non-terminal prefill + one decode, or + one terminal prefill).
    ms.stage_calls.clear()
    b_mixed_decode = _batch(
        ["r1", "r3"],
        is_prefilling=[True, False],
        prefill_len=[10000, 100],
        computed=[0, 100],
        scheduled=[8192, 1],
    )
    ms._stage_ced(b_mixed_decode)
    assert len(ms.stage_calls) == 1

    ms.stage_calls.clear()
    b_mixed_term = _batch(
        ["r1", "r4"],
        is_prefilling=[True, True],
        prefill_len=[10000, 500],
        computed=[0, 0],
        scheduled=[8192, 400],
    )
    ms._stage_ced(b_mixed_term)
    assert len(ms.stage_calls) == 1

    # kv_transfer_config present disqualifies batch.
    ms_kv = mod.DeepseekV41ModelState(ced_state=FakeCEDState(), kv_transfer_config=object())
    ms_kv._stage_ced(b129)
    assert len(ms_kv.stage_calls) == 1

    # ced_state is None is safely handled.
    ms_none = mod.DeepseekV41ModelState(ced_state=None)
    ms_none._stage_ced(b129)
    assert ms_none.get_ced_indices() is None


def test_dflash_speculator_propose_short_circuit(monkeypatch):
    monkeypatch.setenv(ds41_row_shard.ENCODER_ONLY_FLAG, "1")
    mod = types.ModuleType(ds41_row_shard.DFLASH_SPECULATOR_MODULE)

    class DFlashSpeculator:
        def __init__(self, model_state):
            self.model_state = model_state
            self.draft_tokens = torch.arange(20, dtype=torch.int32).reshape(4, 5)
            self.calls = 0

        def propose(
            self, input_batch, *args, dummy_run=False, is_profile=False, **kwargs
        ):
            self.calls += 1
            return torch.full((input_batch.num_reqs, 5), -1, dtype=torch.int32)

    mod.DFlashSpeculator = DFlashSpeculator
    ds41_row_shard.patch_dflash_speculator(mod)

    current_ced = [torch.empty((0,), dtype=torch.int64)]
    spec = mod.DFlashSpeculator(SimpleNamespace(get_ced_indices=lambda: current_ced[0]))
    batch = SimpleNamespace(num_reqs=2)

    # Encoder-only 0-row ced_indices short-circuits without invoking original propose.
    out = spec.propose(batch)
    assert spec.calls == 0
    assert torch.equal(out, spec.draft_tokens[:2])

    # dummy_run=True or is_profile=True (keyword or positional) must NOT short-circuit.
    spec.propose(batch, dummy_run=True)
    assert spec.calls == 1
    spec.propose(batch, is_profile=True)
    assert spec.calls == 2
    # Positional dummy_run (index 12 of *args) and is_profile (index 15 of *args).
    spec.propose(batch, *([None] * 12), True)
    assert spec.calls == 3
    spec.propose(batch, *([None] * 15), True)
    assert spec.calls == 4

    # Non-empty ced_indices or None must NOT short-circuit.
    current_ced[0] = torch.tensor([0, 1], dtype=torch.int64)
    spec.propose(batch)
    assert spec.calls == 5
    current_ced[0] = None
    spec.propose(batch)
    assert spec.calls == 6


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("mode", ["owned", "standalone_disabled", "owned_below_min_rows"])
@pytest.mark.parametrize("with_aux", [False, True])
def test_model_forward_encoder_only_end_to_end(monkeypatch, world, mode, with_aux):
    rows = 8 * world
    aux_layers = (5, 6) if with_aux else ()
    l2_joins = [0]

    # Build minimal stub vLLM modules for _model_forward and _layer_forward.
    def _all_gather_object(out_list, obj, group=None):
        g = tp_world.group()
        g._barrier.wait()
        g._slots[tp_world.rank()] = obj
        g._barrier.wait()
        for i in range(g.world_size):
            out_list[i] = g._slots[i]
        g._barrier.wait()

    monkeypatch.setattr(torch.distributed, "all_gather_object", _all_gather_object)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    vllm_dist = types.ModuleType("vllm.distributed")
    vllm_dist.get_tp_group = lambda: SimpleNamespace(
        world_size=tp_world.group().world_size,
        rank_in_group=tp_world.rank(),
        cpu_group=None,
        all_reduce=tp_world.group().all_reduce,
        reduce_scatter=tp_world.group().reduce_scatter,
        all_gather=tp_world.group().all_gather,
    )
    vllm_dist.get_pp_group = lambda: SimpleNamespace(world_size=1, is_last_rank=True)

    swa_meta = SimpleNamespace(num_actual_tokens=rows, is_decode=False)
    fwd_ctx = SimpleNamespace(
        cudagraph_runtime_mode=SimpleNamespace(name="NONE"),
        ubatch_slices=None,
        attn_metadata={"swa0": swa_meta},
    )
    vllm_fwd = types.ModuleType("vllm.forward_context")
    vllm_fwd.is_forward_context_available = lambda: True
    vllm_fwd.get_forward_context = lambda: fwd_ctx

    ced_mod = types.ModuleType("vllm.models.deepseek_v4_1.ced")
    ced_mod.gather_rows = fakes.gather_rows

    glm_mod = types.ModuleType(ds41_row_shard.GLM_SHARDING_MODULE)
    glm_mod.validate_moe_deferral = lambda runner: None

    model_mod = types.ModuleType(ds41_row_shard.MODEL_MODULE)
    model_mod.l2_prefetch = SimpleNamespace(join=lambda: l2_joins.__setitem__(0, l2_joins[0] + 1))

    class StubDecoderLayer(fakes.FakeLayer):
        forward = fakes.FakeLayer.forward

    class StubModel:
        def __init__(self, layers, embed):
            self.layers = layers
            self.embed = embed
            self.start_layer = 0
            self.end_layer = len(layers)
            self.ced_decoder_start = BOUNDARY
            self.aux_hidden_state_layers = aux_layers
            self.config = SimpleNamespace(hidden_size=HIDDEN)
            self._mtp_hidden_buffer = torch.full((rows + 4, 4 * HIDDEN), 7.0)
            self._ds41_row_shard_enabled = mode != "standalone_disabled"
            self._ds41_row_shard_layers = {id(layer): i for i, layer in enumerate(layers)}
            self._ds41_row_shard_min_rows = (rows // world + 1) if mode == "owned_below_min_rows" else 1
            self._ds41_row_shard_indexer = False
            self._ds41_row_shard_compact_routes = False
            self._ds41_row_shard_local_queries = False
            self._ds41_row_shard_kv_latents = False
            self._ds41_row_shard_compressor_latents = False
            self._ds41_row_shard_engram_bands = False
            self._ds41_row_shard_local_indexer = False
            self._ds41_row_shard_boundary_latents = False
            self._ds41_row_shard_encoder_only = True

        def forward(
            self,
            input_ids,
            positions,
            intermediate_tensors=None,
            inputs_embeds=None,
            lookback_token_ids=None,
            ced_indices=None,
        ):
            hidden, residual, post_mix, res_mix, pre_mix = self.embed, None, None, None, None
            for idx, layer in enumerate(self.layers):
                boundary = ced_indices if idx == self.ced_decoder_start else None
                hidden, residual, post_mix, res_mix, pre_mix = layer.forward(
                    hidden, positions, input_ids, pre_mix, post_mix, res_mix,
                    residual, None, None, ced_indices=boundary,
                )
            raise AssertionError("encoder-only forward should have short-circuited at boundary")

    model_mod.DeepseekV4Model = StubModel
    model_mod.DeepseekV4DecoderLayer = StubDecoderLayer
    ds41_row_shard.patch_model(model_mod)

    monkeypatch.setitem(sys.modules, "vllm.distributed", vllm_dist)
    monkeypatch.setitem(sys.modules, "vllm.forward_context", vllm_fwd)
    monkeypatch.setitem(sys.modules, "vllm.models.deepseek_v4_1.ced", ced_mod)
    monkeypatch.setitem(sys.modules, ds41_row_shard.GLM_SHARDING_MODULE, glm_mod)
    monkeypatch.setitem(sys.modules, ds41_row_shard.MODEL_MODULE, model_mod)

    def run_rank(rank):
        shared = torch.Generator().manual_seed(31)

        def reduce(local):
            return core.attention_reduce(local, tp_world.group().all_reduce)

        layers = []
        for idx in range(LAYERS):
            g = torch.Generator().manual_seed(3100 + idx)
            layer = StubDecoderLayer(HIDDEN, rows, g, rank=0, reduce=reduce)
            rg = torch.Generator().manual_seed(3100 + idx * 37 + rank + 1)
            layer.attn = fakes.FakeAttention(HIDDEN, rg, rank, reduce)
            layer.attn.swa_cache_layer = SimpleNamespace(prefix="swa0")
            layer.ffn = fakes.FakeMoE(HIDDEN, rg, rank)
            layers.append(layer)
        embed = torch.randn(rows, HIDDEN, generator=shared, dtype=torch.float64)
        model = StubModel(layers, embed)
        positions = torch.arange(rows) + 50
        input_ids = torch.arange(rows)
        empty_ced = torch.empty((0,), dtype=torch.int64)

        out = model.forward(input_ids, positions, ced_indices=empty_ced)
        # MTP buffer active prefix zeroed; tail untouched.
        assert torch.all(model._mtp_hidden_buffer[:rows] == 0)
        assert torch.all(model._mtp_hidden_buffer[rows:] == 7.0)
        # Decoder layers never ran; boundary global_kv ran once.
        assert len(layers[BOUNDARY].attn.global_kv) == 1
        assert layers[BOUNDARY].attn.calls == []
        for idx in range(BOUNDARY + 1, LAYERS):
            assert layers[idx].attn.calls == []
        if with_aux:
            hidden_out, aux_out = out
            assert hidden_out.shape == (rows, HIDDEN) and torch.all(hidden_out == 0)
            assert len(aux_out) == len(aux_layers)
            assert all(t.shape == (rows, HIDDEN) and torch.all(t == 0) for t in aux_out)
        else:
            assert out.shape == (rows, HIDDEN) and torch.all(out == 0)
        return layers[BOUNDARY].attn.global_kv[0]

    kvs, _ = tp_world.run(world, run_rank)
    assert l2_joins[0] == world
    for rank in range(world):
        assert torch.equal(kvs[rank], kvs[0])


def test_register_flag_dependencies(monkeypatch):
    installed = []
    monkeypatch.setattr(ds41_row_shard, "install", lambda: installed.append(True))

    for flag in (
        ds41_row_shard.FLAG,
        ds41_row_shard.LOCAL_QUERIES_FLAG,
        ds41_row_shard.KV_LATENTS_FLAG,
        ds41_row_shard.COMPRESSOR_LATENTS_FLAG,
        ds41_row_shard.LOCAL_INDEXER_FLAG,
        ds41_row_shard.BOUNDARY_LATENTS_FLAG,
        ds41_row_shard.ENCODER_ONLY_FLAG,
    ):
        monkeypatch.delenv(flag, raising=False)

    # Nothing enabled -> no install.
    ds41_row_shard.register()
    assert installed == []

    # ENCODER_ONLY=1 alone (PREFILL=0) -> installs.
    monkeypatch.setenv(ds41_row_shard.ENCODER_ONLY_FLAG, "1")
    ds41_row_shard.register()
    assert len(installed) == 1
    monkeypatch.delenv(ds41_row_shard.ENCODER_ONLY_FLAG)

    # BOUNDARY_LATENTS=1 with PREFILL=1 alone -> installs.
    monkeypatch.setenv(ds41_row_shard.FLAG, "1")
    monkeypatch.setenv(ds41_row_shard.BOUNDARY_LATENTS_FLAG, "1")
    ds41_row_shard.register()
    assert len(installed) == 2

    # LOCAL_INDEXER=1 without LOCAL_QUERIES and COMPRESSOR_LATENTS -> refused.
    monkeypatch.setenv(ds41_row_shard.LOCAL_INDEXER_FLAG, "1")
    with pytest.raises(PatchRefused, match=ds41_row_shard.LOCAL_INDEXER_FLAG):
        ds41_row_shard.register()

    monkeypatch.setenv(ds41_row_shard.LOCAL_QUERIES_FLAG, "1")
    with pytest.raises(PatchRefused, match=ds41_row_shard.LOCAL_INDEXER_FLAG):
        ds41_row_shard.register()

    monkeypatch.setenv(ds41_row_shard.KV_LATENTS_FLAG, "1")
    monkeypatch.setenv(ds41_row_shard.COMPRESSOR_LATENTS_FLAG, "1")
    ds41_row_shard.register()
    assert len(installed) == 3


def test_is_encoder_only_batch_rejects_draft_tokens_pp_and_ubatching():
    base_batch = _batch(
        ["r1"], is_prefilling=[True], prefill_len=[8321], computed=[0], scheduled=[8192]
    )
    base_ms = SimpleNamespace(
        ced_state=object(),
        vllm_config=SimpleNamespace(
            kv_transfer_config=None,
            parallel_config=SimpleNamespace(pipeline_parallel_size=1, use_ubatching=False),
        ),
        _ced_prompt_logprobs=set(),
    )
    ok, ends = core.is_encoder_only_batch(base_ms, base_batch)
    assert ok is True and ends == [("r1", 8192)]

    # Zero draft tokens (int, ndarray, dict) remain eligible.
    for zero_draft in (0, np.array([0, 0], dtype=np.int32), {"r1": 0}):
        b = SimpleNamespace(**base_batch.__dict__, num_draft_tokens=zero_draft)
        assert core.is_encoder_only_batch(base_ms, b)[0] is True

    # Nonzero draft tokens (int, ndarray, dict) are rejected.
    for nonzero_draft in (1, np.array([0, 3], dtype=np.int32), {"r1": 2}):
        b = SimpleNamespace(**base_batch.__dict__, num_draft_tokens=nonzero_draft)
        assert core.is_encoder_only_batch(base_ms, b) == (False, [])

    # Pipeline parallelism > 1 is rejected.
    ms_pp2 = SimpleNamespace(
        ced_state=object(),
        vllm_config=SimpleNamespace(
            kv_transfer_config=None,
            parallel_config=SimpleNamespace(pipeline_parallel_size=2, use_ubatching=False),
        ),
        _ced_prompt_logprobs=set(),
    )
    assert core.is_encoder_only_batch(ms_pp2, base_batch) == (False, [])

    # Microbatching (use_ubatching=True) is rejected.
    ms_ubatch = SimpleNamespace(
        ced_state=object(),
        vllm_config=SimpleNamespace(
            kv_transfer_config=None,
            parallel_config=SimpleNamespace(pipeline_parallel_size=1, use_ubatching=True),
        ),
        _ced_prompt_logprobs=set(),
    )
    assert core.is_encoder_only_batch(ms_ubatch, base_batch) == (False, [])


@pytest.mark.parametrize("vote_use_owned", [False, True])
def test_model_forward_empty_ced_vote_rejected_falls_back_to_ced_none(monkeypatch, vote_use_owned):
    world, rows = 2, 16
    seen_ced = []
    seen_ownership = []

    def _all_gather_object(out_list, obj, group=None):
        g = tp_world.group()
        g._barrier.wait()
        g._slots[tp_world.rank()] = obj
        g._barrier.wait()
        for i in range(g.world_size):
            out_list[i] = g._slots[i]
        g._barrier.wait()

    monkeypatch.setattr(torch.distributed, "all_gather_object", _all_gather_object)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    # Simulate rank 1 voting encoder_only=False while eligible matches vote_use_owned.
    def _fake_local_eligible(model, positions, intermediate_tensors, ced_indices):
        geom = core.row_geometry(rows, world, tp_world.rank(), min_owned=1)
        eo = tp_world.rank() == 0
        return geom, vote_use_owned, eo

    monkeypatch.setattr(ds41_row_shard, "_local_eligible", _fake_local_eligible)

    vllm_dist = types.ModuleType("vllm.distributed")
    vllm_dist.get_tp_group = lambda: SimpleNamespace(
        world_size=tp_world.group().world_size,
        rank_in_group=tp_world.rank(),
        cpu_group=None,
    )
    monkeypatch.setitem(sys.modules, "vllm.distributed", vllm_dist)

    model_mod = types.ModuleType(ds41_row_shard.MODEL_MODULE)

    class StubDecoderLayer:
        def forward(self, *args, **kwargs):
            raise AssertionError("layer forward should not run in stub")

    class StubModel:
        def __init__(self):
            self.layers = [StubDecoderLayer() for _ in range(LAYERS)]
            self.ced_decoder_start = BOUNDARY
            self._ds41_row_shard_enabled = True
            self._ds41_row_shard_layers = {id(layer): i for i, layer in enumerate(self.layers)}
            self._ds41_row_shard_min_rows = 1
            self._ds41_row_shard_indexer = False
            self._ds41_row_shard_compact_routes = False
            self._ds41_row_shard_local_queries = False
            self._ds41_row_shard_kv_latents = False
            self._ds41_row_shard_compressor_latents = False
            self._ds41_row_shard_engram_bands = False
            self._ds41_row_shard_local_indexer = False
            self._ds41_row_shard_boundary_latents = False
            self._ds41_row_shard_encoder_only = True

        def forward(
            self,
            input_ids,
            positions,
            intermediate_tensors=None,
            inputs_embeds=None,
            lookback_token_ids=None,
            ced_indices=None,
        ):
            seen_ced.append(ced_indices)
            seen_ownership.append(core.STATE.ownership)
            return torch.ones((positions.shape[0], HIDDEN))

    model_mod.DeepseekV4Model = StubModel
    model_mod.DeepseekV4DecoderLayer = StubDecoderLayer
    ds41_row_shard.patch_model(model_mod)

    def run_rank(rank):
        model = StubModel()
        positions = torch.arange(rows)
        input_ids = torch.arange(rows)
        empty_ced = torch.empty((0,), dtype=torch.int64)
        out = model.forward(input_ids, positions, ced_indices=empty_ced)
        assert torch.all(out == 1)
        return out

    tp_world.run(world, run_rank)
    assert len(seen_ced) == world
    assert all(c is None for c in seen_ced)
    assert all(own is None for own in seen_ownership)


def test_finish_encoder_only_reuses_and_grows_zero_buffer():
    layers = [object() for _ in range(LAYERS)]
    model = SimpleNamespace(
        layers=layers,
        start_layer=0,
        end_layer=len(layers),
        aux_hidden_state_layers=(5, 6),
        config=SimpleNamespace(hidden_size=HIDDEN),
        _mtp_hidden_buffer=None,
    )
    done = core._EncoderOnlyDone(torch.bfloat16, torch.device("cpu"))

    hidden1, aux1 = ds41_row_shard._finish_encoder_only(model, 8, done)
    ptr1 = model._ds41_encoder_only_zeros.data_ptr()
    assert hidden1.shape == (8, HIDDEN) and torch.all(hidden1 == 0)
    assert len(aux1) == 2 and all(t.shape == (8, HIDDEN) and torch.all(t == 0) for t in aux1)

    # Smaller / equal chunk reuses the same backing zero buffer without reallocating.
    hidden2, aux2 = ds41_row_shard._finish_encoder_only(model, 4, done)
    assert model._ds41_encoder_only_zeros.data_ptr() == ptr1
    assert hidden2.shape == (4, HIDDEN) and hidden2.data_ptr() == ptr1
    assert len(aux2) == 2 and all(t.data_ptr() == ptr1 for t in aux2)

    # Larger chunk grows the cached zero buffer cleanly.
    hidden3, aux3 = ds41_row_shard._finish_encoder_only(model, 16, done)
    assert model._ds41_encoder_only_zeros.shape == (16, HIDDEN)
    assert hidden3.shape == (16, HIDDEN) and torch.all(hidden3 == 0)
    assert len(aux3) == 2 and all(t.shape == (16, HIDDEN) and torch.all(t == 0) for t in aux3)


def test_encoder_only_report_logs_once_after_warmup_saturates_reports(monkeypatch, caplog):
    world, rows = 2, 16

    def _all_gather_object(out_list, obj, group=None):
        g = tp_world.group()
        g._barrier.wait()
        g._slots[tp_world.rank()] = obj
        g._barrier.wait()
        for i in range(g.world_size):
            out_list[i] = g._slots[i]
        g._barrier.wait()

    monkeypatch.setattr(torch.distributed, "all_gather_object", _all_gather_object)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(ds41_row_shard, "_REPORTS", 8)
    monkeypatch.setattr(ds41_row_shard, "_ENCODER_ONLY_REPORTED", False)
    monkeypatch.setattr(
        ds41_row_shard,
        "_local_eligible",
        lambda model, pos, it, ced: (
            core.row_geometry(rows, world, tp_world.rank(), min_owned=1),
            True,
            True,
        ),
    )

    vllm_dist = types.ModuleType("vllm.distributed")
    vllm_dist.get_tp_group = lambda: SimpleNamespace(
        world_size=tp_world.group().world_size,
        rank_in_group=tp_world.rank(),
        cpu_group=None,
    )
    ced_mod = types.ModuleType("vllm.models.deepseek_v4_1.ced")
    ced_mod.gather_rows = fakes.gather_rows

    glm_mod = types.ModuleType(ds41_row_shard.GLM_SHARDING_MODULE)
    glm_mod.validate_moe_deferral = lambda runner: None

    model_mod = types.ModuleType(ds41_row_shard.MODEL_MODULE)
    model_mod.l2_prefetch = SimpleNamespace(join=lambda: None)

    class StubLayer:
        def forward(self, *args, **kwargs):
            return None

    class StubModel:
        def __init__(self):
            self.layers = [StubLayer() for _ in range(LAYERS)]
            self.start_layer = 0
            self.end_layer = LAYERS
            self.ced_decoder_start = BOUNDARY
            self.aux_hidden_state_layers = ()
            self.config = SimpleNamespace(hidden_size=HIDDEN)
            self._mtp_hidden_buffer = None
            self._ds41_row_shard_enabled = True
            self._ds41_row_shard_layers = {id(layer): i for i, layer in enumerate(self.layers)}
            self._ds41_row_shard_min_rows = 1
            self._ds41_row_shard_indexer = False
            self._ds41_row_shard_compact_routes = False
            self._ds41_row_shard_local_queries = False
            self._ds41_row_shard_kv_latents = False
            self._ds41_row_shard_compressor_latents = False
            self._ds41_row_shard_engram_bands = False
            self._ds41_row_shard_local_indexer = False
            self._ds41_row_shard_boundary_latents = False
            self._ds41_row_shard_encoder_only = True
            self._ds41_row_shard_ffn_mxfp8 = False

        def forward(
            self,
            input_ids,
            positions,
            intermediate_tensors=None,
            inputs_embeds=None,
            lookback_token_ids=None,
            ced_indices=None,
        ):
            own = core.STATE.ownership
            own.layers_seen.extend(range(own.boundary + 1))
            own.reduce_scatters = 2 * own.boundary
            own.all_gathers = 2 * own.boundary + 1
            own.deferred_attention = own.boundary
            raise core._EncoderOnlyDone(torch.bfloat16, torch.device("cpu"))

    model_mod.DeepseekV4Model = StubModel
    model_mod.DeepseekV4DecoderLayer = StubLayer
    ds41_row_shard.patch_model(model_mod)
    monkeypatch.setitem(sys.modules, "vllm.distributed", vllm_dist)
    monkeypatch.setitem(sys.modules, "vllm.models.deepseek_v4_1.ced", ced_mod)
    monkeypatch.setitem(sys.modules, ds41_row_shard.GLM_SHARDING_MODULE, glm_mod)
    monkeypatch.setitem(sys.modules, ds41_row_shard.MODEL_MODULE, model_mod)

    with caplog.at_level("INFO", logger="vllm.ds41_row_shard"):
        tp_world.run(
            world,
            lambda rank: (
                StubModel().forward(
                    torch.arange(rows),
                    torch.arange(rows),
                    ced_indices=torch.empty((0,), dtype=torch.int64),
                ),
                StubModel().forward(
                    torch.arange(rows),
                    torch.arange(rows),
                    ced_indices=torch.empty((0,), dtype=torch.int64),
                ),
            ),
        )
    reports = [r.message for r in caplog.records if "DS41_ROW_SHARD rank=" in r.message]
    assert len(reports) == 1
    assert "encoder_only=1" in reports[0]


def _all_to_all_group(base_group):
    """Wrap ``tp_world.Group`` with a ``device_communicator.all_to_all_single``."""

    def _all_to_all_single(output, input_):
        world = base_group.world_size
        r = tp_world.rank()
        chunk = input_.shape[0] // world
        items = base_group._exchange(input_)
        parts = [items[src][r * chunk : (r + 1) * chunk] for src in range(world)]
        output.copy_(torch.cat(parts, dim=0))
        if r == 0:
            base_group.calls.append(("all_to_all_single", tuple(input_.shape)))
        return output

    return SimpleNamespace(
        world_size=base_group.world_size,
        rank_in_group=base_group.rank_in_group,
        all_reduce=base_group.all_reduce,
        reduce_scatter=base_group.reduce_scatter,
        all_gather=base_group.all_gather,
        calls=base_group.calls,
        device_communicator=SimpleNamespace(all_to_all_single=_all_to_all_single),
    )


def _make_engram_fixture(*, world: int, rows: int, in_dim: int, out_shard: int, gather_output: bool = True):
    g = torch.Generator().manual_seed(42)
    hc_mult = 4
    out_full = world * out_shard if gather_output else out_shard
    out_proj = (hc_mult + 1) * (out_full // (hc_mult + 1))
    assert out_proj == out_full
    full_weight = torch.randn(world * out_shard, in_dim, generator=g, dtype=torch.bfloat16) * 0.25
    full_bias = torch.randn(world * out_shard, generator=g, dtype=torch.bfloat16) * 0.1
    partials = [
        torch.randn(rows, in_dim, generator=g, dtype=torch.bfloat16) * 0.5
        for _ in range(world)
    ]
    residual_full = torch.randn(rows, hc_mult, out_full // (hc_mult + 1), generator=g, dtype=torch.bfloat16)
    norm_weights = torch.randn(hc_mult * (out_full // (hc_mult + 1)), generator=g, dtype=torch.float32)

    class ColumnParallelLinear:
        def __init__(self, shard_rank: int):
            self.gather_output = gather_output
            self.return_bias = False
            self.skip_bias_add = False
            self.tp_size = world
            start = shard_rank * out_shard
            self.weight_shard = full_weight[start : start + out_shard]
            self.bias = full_bias[start : start + out_shard]

            class _QuantMethod:
                @staticmethod
                def apply(layer, x, bias):
                    out = torch.nn.functional.linear(x, layer.weight_shard, bias)
                    return out

            self.quant_method = _QuantMethod()

        def __call__(self, x):
            local_out = self.quant_method.apply(self, x, self.bias)
            if self.gather_output and self.tp_size > 1:
                return tp_world.group().all_gather(local_out, dim=-1)
            return local_out

    def _run_engram_mix(state, kv, nw, *, eps, plan, out, token_mask=None):
        mix_dim = state.shape[1]
        weights = nw.to(state.dtype).view(1, mix_dim)
        mixed = state + kv[:, :mix_dim] * weights
        if token_mask is not None:
            mixed = torch.where(token_mask.unsqueeze(-1), mixed, state)
        out.copy_(mixed)

    engram_mod = types.ModuleType("tests._fake_engram_mod")
    engram_mod.tensor_model_parallel_all_reduce = lambda t: tp_world.group().all_reduce(t)
    engram_mod.hyperconnection = SimpleNamespace(run_engram_mix=_run_engram_mix)

    class FakeEngram:
        def __init__(self, rank: int):
            self.embed_tokens = SimpleNamespace(table_memory="ram")
            self._disk_prepared = True
            self._disk_prepared_tokens = rows
            self.staged_rows = partials[rank]
            self.wkv = ColumnParallelLinear(rank)
            self.norm_weights = norm_weights
            self.eps = 1e-6
            self.mix_plans = {False: "p0", True: "p1"}

    FakeEngram.__module__ = engram_mod.__name__
    return partials, residual_full, engram_mod, FakeEngram


def test_owned_engram_column_parallel_all_to_all_single_bit_exact(monkeypatch):
    world, rows, in_dim, out_shard = 4, 2048, 64, 40
    partials, residual_full, engram_mod, FakeEngram = _make_engram_fixture(
        world=world, rows=rows, in_dim=in_dim, out_shard=out_shard, gather_output=True
    )
    monkeypatch.setitem(sys.modules, engram_mod.__name__, engram_mod)
    token_mask = (torch.arange(rows) % 3) != 0

    def ref_rank(rank):
        own = core.Ownership(
            core.row_geometry(rows, world, rank, min_owned=1),
            tp_world.group(),
            fakes.gather_rows,
            {},
            BOUNDARY,
        )
        engram = FakeEngram(rank)
        rows_sum = engram_mod.tensor_model_parallel_all_reduce(engram.staged_rows)
        kv = own.local(engram.wkv(rows_sum))
        state = own.local(residual_full).flatten(1)
        out = state.new_empty(state.shape)
        engram_mod.hyperconnection.run_engram_mix(
            state,
            kv,
            engram.norm_weights,
            eps=engram.eps,
            plan=engram.mix_plans[True],
            out=out,
            token_mask=own.local(token_mask),
        )
        return out.view_as(own.local(residual_full)), kv

    ref_outs, ref_group = tp_world.run(world, ref_rank)

    def a2a_rank(rank):
        group = _all_to_all_group(tp_world.group())
        own = core.Ownership(
            core.row_geometry(rows, world, rank, min_owned=1),
            group,
            fakes.gather_rows,
            {},
            BOUNDARY,
        )
        engram = FakeEngram(rank)
        out = core.owned_engram(
            engram,
            own.local(residual_full),
            torch.arange(rows),
            token_mask,
            own,
        )
        assert own.engram_layers == 1
        assert own.engram_a2a == 1
        assert own.engram_reduce_scatters == 0
        return out

    a2a_outs, a2a_group = tp_world.run(world, a2a_rank)
    for rank in range(world):
        assert torch.equal(a2a_outs[rank], ref_outs[rank][0])
    kinds = [kind for kind, _ in a2a_group.calls]
    assert kinds == ["all_reduce", "all_to_all_single"]


def test_owned_engram_column_parallel_fallback_when_all_to_all_unavailable(monkeypatch):
    world, rows, in_dim, out_shard = 4, 64, 64, 40
    partials, residual_full, engram_mod, FakeEngram = _make_engram_fixture(
        world=world, rows=rows, in_dim=in_dim, out_shard=out_shard, gather_output=True
    )
    monkeypatch.setitem(sys.modules, engram_mod.__name__, engram_mod)

    def no_a2a_rank(rank):
        own = core.Ownership(
            core.row_geometry(rows, world, rank, min_owned=1),
            tp_world.group(),
            fakes.gather_rows,
            {},
            BOUNDARY,
        )
        engram = FakeEngram(rank)
        out = core.owned_engram(
            engram,
            own.local(residual_full),
            torch.arange(rows),
            None,
            own,
        )
        assert own.engram_layers == 1
        assert own.engram_a2a == 0
        return out

    outs, group = tp_world.run(world, no_a2a_rank)
    assert len(outs) == world
    kinds = [kind for kind, _ in group.calls]
    assert kinds == ["all_reduce", "all_gather"]

    # Also verify gather_output=False keeps wkv(rows) fallback instead of running all_to_all_single.
    partials2, residual2, engram_mod2, FakeEngramNoGather = _make_engram_fixture(
        world=world, rows=rows, in_dim=in_dim, out_shard=out_shard, gather_output=False
    )
    monkeypatch.setitem(sys.modules, engram_mod2.__name__, engram_mod2)

    def no_gather_rank(rank):
        group = _all_to_all_group(tp_world.group())
        own = core.Ownership(
            core.row_geometry(rows, world, rank, min_owned=1),
            group,
            fakes.gather_rows,
            {},
            BOUNDARY,
        )
        engram = FakeEngramNoGather(rank)
        out = core.owned_engram(
            engram,
            own.local(residual2),
            torch.arange(rows),
            None,
            own,
        )
        assert own.engram_a2a == 0
        return out

    _, ng_group = tp_world.run(world, no_gather_rank)
    assert [kind for kind, _ in ng_group.calls] == ["all_reduce"]



