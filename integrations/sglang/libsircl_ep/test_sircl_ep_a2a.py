"""Offline CPU contract and numerical-parity tests for SGLang's opt-in ``libsircl_ep`` adapter.

Models ``sirclEpWorkspaceBytes``, ``sirclEpDispatch``, and ``sirclEpCombine`` from
``spark_transport/libsircl/src/ep.c`` and ``spark_transport/libsircl/kernels/sircl_ep.cu``
in a single process, reading and writing caller buffers directly through ``data_ptr()`` so
any pointer, stride, dtype, or alignment mistake fails the test directly.
"""
from __future__ import annotations

import ctypes
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import types
from types import SimpleNamespace

import pytest

from integrations.sglang.libsircl_ep import sircl_ep_a2a as ep_mod

torch = pytest.importorskip("torch")

ELEMENT_SIZE = {
    torch.float32: 4,
    torch.int32: 4,
    torch.float16: 2,
    torch.bfloat16: 2,
}


def _scalar(value):
    return getattr(value, "value", value)


def _view(pointer: int, dtype, shape):
    count = 1
    for dim in shape:
        count *= dim
    nbytes = count * ELEMENT_SIZE[dtype]
    if nbytes == 0:
        return torch.empty(shape, dtype=dtype)
    buf = (ctypes.c_char * nbytes).from_address(pointer)
    return torch.frombuffer(buf, dtype=torch.uint8).view(dtype).view(shape)


def _workspace_bytes(world: int, max_tokens: int, hidden_bytes: int) -> int:
    world, max_tokens, hidden_bytes = _scalar(world), _scalar(max_tokens), _scalar(hidden_bytes)
    if world < 1 or world > 8 or max_tokens < 1 or hidden_bytes < 16 or (hidden_bytes % 16) != 0:
        return 0
    align = lambda v: (v + 63) & ~63  # noqa: E731
    idx_bytes = align(world * max_tokens * 4)
    return 64 + 2 * idx_bytes + align(world * max_tokens * hidden_bytes)


class FakeCluster:
    """In-memory multi-rank state matching ``sircl_ep.cu`` dispatch/combine semantics."""

    def __init__(self, world=4, num_experts=32, top_k=4, hidden_dim=16, dtype=torch.bfloat16):
        self.world = world
        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_dim = hidden_dim
        self.dtype = dtype
        self.inputs: dict[int, tuple] = {}
        self.expert_out: dict[int, torch.Tensor] = {}
        self.send_slots: dict[int, list[list[int]]] = {}
        self.counts_by_rank: dict[int, list[int]] = {}
        self.dispatches: list[tuple[int, int, int]] = []
        self.combines: list[tuple[int, int, int]] = []
        self.error = b""
        self.fail_next_dispatch = 0
        self.fail_next_combine = 0

    def local_experts(self) -> int:
        return self.num_experts // self.world

    def mask_for(self, rank: int) -> int:
        return ((rank + 1) % self.world) * self.local_experts()

    def routes_to(self, rank: int, expert: int) -> bool:
        per = self.local_experts()
        return per * rank <= expert < per * (rank + 1)


class FakeEpLib:
    """Stand-in for ``libsircl_ep.so`` + ``ncclGetLastError`` / ``ncclGetErrorString``."""

    class _Fn:
        def __init__(self, fn):
            self._fn = fn
            self.argtypes = None
            self.restype = None

        def __call__(self, *args):
            return self._fn(*args)

    def __init__(self, cluster: FakeCluster, rank: int):
        self.cluster = cluster
        self.rank = rank
        self.sirclEpWorkspaceBytes = FakeEpLib._Fn(_workspace_bytes)
        self.sirclEpDispatch = FakeEpLib._Fn(self._dispatch)
        self.sirclEpCombine = FakeEpLib._Fn(self._combine)
        self.ncclGetLastError = FakeEpLib._Fn(lambda comm: cluster.error)
        self.ncclGetErrorString = FakeEpLib._Fn(
            lambda rc: ep_mod.nccl_result_name(_scalar(rc)).encode("utf-8")
        )

    def _dispatch(
        self,
        hidden_in,
        topk_ids_in,
        topk_weights_in,
        hidden_out,
        topk_ids_out,
        topk_weights_out,
        recv_counts_out,
        workspace,
        workspace_bytes,
        num_tokens,
        max_tokens,
        hidden_bytes,
        top_k,
        num_experts,
        comm,
        stream,
    ):
        c = self.cluster
        rank, world = self.rank, c.world
        num_tokens, max_tokens = _scalar(num_tokens), _scalar(max_tokens)
        hidden_bytes, top_k, num_experts = _scalar(hidden_bytes), _scalar(top_k), _scalar(num_experts)
        c.dispatches.append((rank, num_tokens, max_tokens))
        if c.fail_next_dispatch:
            rc, c.fail_next_dispatch = c.fail_next_dispatch, 0
            return rc
        if num_tokens < 0 or num_tokens > max_tokens or num_experts % world or hidden_bytes % 16:
            c.error = b"sirclEpDispatch: invalid argument"
            return 4
        if (num_tokens == 0) != (not _scalar(hidden_in)):
            raise AssertionError("hidden_in must be NULL iff num_tokens == 0")
        if (num_tokens == 0) != (not _scalar(topk_ids_in)):
            raise AssertionError("topk_ids_in must be NULL iff num_tokens == 0")
        if (num_tokens == 0) != (not _scalar(topk_weights_in)):
            raise AssertionError("topk_weights_in must be NULL iff num_tokens == 0")

        hidden_dim = hidden_bytes // ELEMENT_SIZE[c.dtype]
        rows = world * max_tokens
        h_out = _view(_scalar(hidden_out), c.dtype, (rows, hidden_dim))
        ids_out = _view(_scalar(topk_ids_out), torch.int32, (rows, top_k))
        wts_out = _view(_scalar(topk_weights_out), torch.float32, (rows, top_k))

        counts = []
        for peer in range(world):
            h_p, ids_p, wts_p = c.inputs[peer]
            selected = [
                tok
                for tok in range(ids_p.shape[0])
                if any(c.routes_to(rank, int(e)) for e in ids_p[tok])
            ]
            if len(selected) > max_tokens:
                c.error = b"sirclEpDispatch: received more tokens than max_tokens"
                return 5
            counts.append(len(selected))
            base, keep = peer * max_tokens, len(selected)
            if keep:
                h_out[base : base + keep].copy_(h_p[selected])
                ids_out[base : base + keep].copy_(ids_p[selected])
                wts_out[base : base + keep].copy_(wts_p[selected])
            h_out[base + keep : base + max_tokens].zero_()
            ids_out[base + keep : base + max_tokens].fill_(c.mask_for(rank))
            wts_out[base + keep : base + max_tokens].zero_()

        _, ids_me, _ = c.inputs[rank]
        slots = [[-1] * num_tokens for _ in range(world)]
        for peer in range(world):
            slot = 0
            for tok in range(num_tokens):
                if any(c.routes_to(peer, int(e)) for e in ids_me[tok]):
                    slots[peer][tok] = slot
                    slot += 1
        c.send_slots[rank] = slots
        c.counts_by_rank[rank] = counts
        if _scalar(recv_counts_out):
            _view(_scalar(recv_counts_out), torch.int32, (world,)).copy_(
                torch.tensor(counts, dtype=torch.int32)
            )
        return 0

    def _combine(
        self,
        expert_out_in,
        hidden_out,
        workspace,
        workspace_bytes,
        num_tokens,
        max_tokens,
        hidden_dim,
        datatype,
        comm,
        stream,
    ):
        c = self.cluster
        rank, world = self.rank, c.world
        num_tokens, max_tokens = _scalar(num_tokens), _scalar(max_tokens)
        hidden_dim = _scalar(hidden_dim)
        c.combines.append((rank, num_tokens, max_tokens))
        if c.fail_next_combine:
            rc, c.fail_next_combine = c.fail_next_combine, 0
            return rc
        if (num_tokens == 0) != (not _scalar(hidden_out)):
            raise AssertionError("hidden_out must be NULL iff num_tokens == 0")
        own = c.expert_out[rank]
        if _scalar(expert_out_in) != own.data_ptr():
            raise AssertionError("combine must read expert_out_in pointer")
        if num_tokens == 0:
            return 0
        slots = c.send_slots[rank]
        out = _view(_scalar(hidden_out), c.dtype, (num_tokens, hidden_dim))
        acc = torch.zeros((num_tokens, hidden_dim), dtype=torch.float32)
        for peer in range(world):
            sent = c.expert_out[peer][rank * max_tokens :]
            for tok in range(num_tokens):
                slot = slots[peer][tok]
                if slot >= 0:
                    acc[tok] += sent[slot].float()
        out.copy_(acc.to(c.dtype))
        return 0


class CpuSirclEpDispatcher(ep_mod.SirclEpA2ADispatcher):
    """Test subclass allowing CPU tensors and controlled CUDA-graph capture state."""

    def __init__(self, *args, capturing_ref=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._capturing_ref = capturing_ref or [False]

    def _capturing(self) -> bool:
        return bool(self._capturing_ref[0])

    def _on_device(self, tensor) -> bool:
        return True

    def _stream_ptr(self, device, stream=None) -> ctypes.c_void_p:
        return ctypes.c_void_p(0)


class RecordingFallback:
    def __init__(self):
        self.dispatch_calls = 0
        self.combine_calls = 0

    def dispatch(self, hidden_states, topk_output=None, **kwargs):
        self.dispatch_calls += 1
        return SimpleNamespace(tag="fallback-dispatch", hidden_states=hidden_states)

    def combine(self, hidden_states, **kwargs):
        self.combine_calls += 1
        return ("fallback-combine", hidden_states)


def _make_inputs(cluster: FakeCluster, rank: int, num_tokens: int, seed: int, *, all_local: bool = False):
    gen = torch.Generator().manual_seed(seed)
    if num_tokens == 0:
        return (
            torch.empty((0, cluster.hidden_dim), dtype=cluster.dtype),
            torch.empty((0, cluster.top_k), dtype=torch.int32),
            torch.empty((0, cluster.top_k), dtype=torch.float32),
        )
    hidden = torch.randn((num_tokens, cluster.hidden_dim), generator=gen, dtype=torch.float32).to(cluster.dtype)
    local_e = cluster.local_experts()
    if all_local:
        lo = rank * local_e
        ids = torch.stack([torch.randperm(local_e, generator=gen)[: cluster.top_k] + lo for _ in range(num_tokens)]).to(
            torch.int32
        )
    else:
        ids = torch.stack(
            [torch.randperm(cluster.num_experts, generator=gen)[: cluster.top_k] for _ in range(num_tokens)]
        ).to(torch.int32)
    wts = torch.rand((num_tokens, cluster.top_k), generator=gen, dtype=torch.float32) + 0.1
    wts = wts / wts.sum(dim=1, keepdim=True)
    return hidden, ids, wts


def _run_local_expert(cluster: FakeCluster, rank: int, h_out, ids_out, wts_out):
    lo = rank * cluster.local_experts()
    hi = lo + cluster.local_experts()
    mask = (ids_out >= lo) & (ids_out < hi)
    scale = (wts_out * mask.float()).sum(dim=1, keepdim=True) * (1.0 + 0.25 * rank)
    return (h_out.float() * scale).to(cluster.dtype).contiguous()


def _ref_combine(cluster: FakeCluster, h_in, ids_in, wts_in):
    n_tok = h_in.shape[0]
    if n_tok == 0:
        return torch.empty((0, cluster.hidden_dim), dtype=cluster.dtype)
    acc = torch.zeros((n_tok, cluster.hidden_dim), dtype=torch.float32)
    h_f = h_in.float()
    for dst in range(cluster.world):
        lo = dst * cluster.local_experts()
        hi = lo + cluster.local_experts()
        mask = (ids_in >= lo) & (ids_in < hi)
        active = mask.any(dim=1)
        if active.any():
            scale = (wts_in * mask.float()).sum(dim=1, keepdim=True) * (1.0 + 0.25 * dst)
            contrib = (h_f * scale).to(cluster.dtype).float()
            acc += torch.where(active.unsqueeze(1), contrib, torch.zeros_like(contrib))
    return acc.to(cluster.dtype)


# -- ABI binding, library resolution & error translation ------------------------------------


def test_env_gating_defaults_off_and_parses_truthy_values():
    assert ep_mod.enabled({}) is False
    assert ep_mod.static_enabled({}) is False
    for val in ("1", "true", "TRUE", "on", "yes"):
        assert ep_mod.enabled({ep_mod.ENV_FLAG: val}) is True
        assert ep_mod.static_enabled({ep_mod.ENV_STATIC_A2A: val}) is True
    for val in ("0", "false", "off", "no", ""):
        assert ep_mod.enabled({ep_mod.ENV_FLAG: val}) is False


def test_bind_ep_prototypes_sets_exact_ctypes_signatures_and_translates_nccl_errors():
    cluster = FakeCluster()
    lib = FakeEpLib(cluster, 0)
    assert ep_mod.bind_ep_prototypes(lib, nccl_lib=lib) is True
    assert lib.sirclEpWorkspaceBytes.argtypes == [ctypes.c_int, ctypes.c_int, ctypes.c_size_t]
    assert lib.sirclEpWorkspaceBytes.restype is ctypes.c_size_t
    assert len(lib.sirclEpDispatch.argtypes) == 16
    assert lib.sirclEpDispatch.restype is ctypes.c_int
    assert len(lib.sirclEpCombine.argtypes) == 10
    assert lib.sirclEpCombine.restype is ctypes.c_int
    assert lib.ncclGetLastError.argtypes == [ctypes.c_void_p]
    assert lib.ncclGetLastError.restype is ctypes.c_char_p
    assert lib.ncclGetErrorString.argtypes == [ctypes.c_int]
    assert lib.ncclGetErrorString.restype is ctypes.c_char_p

    cluster.error = b"rank 0: LIBSIRCL_P2P_CHANNELS=on required"
    msg = ep_mod.format_nccl_error(5, lib, ctypes.c_void_p(0))
    assert "ncclInvalidUsage (5)" in msg
    assert "LIBSIRCL_P2P_CHANNELS=on required" in msg
    assert ep_mod.nccl_result_name(99) == "ncclUnknownResult(99)"


def test_load_ep_library_resolution_order_and_fail_closed(tmp_path):
    cluster = FakeCluster()
    fake_ep = FakeEpLib(cluster, 0)

    # 1. Explicit SIRCL_EP_LIB takes precedence.
    loaded_paths = []

    def loader(path):
        loaded_paths.append(path)
        if path.endswith("good.so"):
            return fake_ep
        if path.endswith("incomplete.so"):
            return SimpleNamespace()
        raise OSError(f"cannot open {path}")

    got = ep_mod.load_ep_library(environ={ep_mod.ENV_EP_LIB: "/opt/good.so"}, loader=loader)
    assert got is fake_ep and loaded_paths == ["/opt/good.so"]

    with pytest.raises(ep_mod.SirclEpError, match="could not be loaded"):
        ep_mod.load_ep_library(environ={ep_mod.ENV_EP_LIB: "/opt/missing.so"}, loader=loader)
    with pytest.raises(ep_mod.SirclEpError, match="lacks sirclEpWorkspaceBytes"):
        ep_mod.load_ep_library(environ={ep_mod.ENV_EP_LIB: "/opt/incomplete.so"}, loader=loader)

    # 2. Sibling next to SGLANG_NCCL_SO_PATH (versioned first, then unversioned).
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    (lib_dir / "libsircl.so.0.6.0").write_bytes(b"")
    sibling = lib_dir / "libsircl_ep.so.0.6.0"
    sibling.write_bytes(b"")

    def sibling_loader(path):
        if path == str(sibling):
            return fake_ep
        raise OSError("not found")

    got2 = ep_mod.load_ep_library(
        environ={ep_mod.ENV_SGLANG_NCCL_SO_PATH: str(lib_dir / "libsircl.so.0.6.0")},
        loader=sibling_loader,
    )
    assert got2 is fake_ep

    # 3. Missing everywhere fails closed naming searched paths.
    with pytest.raises(ep_mod.SirclEpError, match="requires companion library libsircl_ep.so"):
        ep_mod.load_ep_library(environ={}, loader=lambda p: (_ for _ in ()).throw(OSError("nope")))


# -- Multi-rank dynamic & static parity -----------------------------------------------------


@pytest.mark.parametrize(
    "dtype, counts, all_local",
    [
        (torch.bfloat16, [0, 3, 7, 1], False),
        (torch.float16, [5, 0, 2, 6], False),
        (torch.float32, [4, 2, 1, 3], False),
        (torch.bfloat16, [4, 4, 4, 4], True),
    ],
)
def test_four_rank_dynamic_dispatch_and_combine_are_bit_exact(dtype, counts, all_local):
    cluster = FakeCluster(world=4, num_experts=32, top_k=4, hidden_dim=16, dtype=dtype)
    dispatchers = []
    for r in range(4):
        lib = FakeEpLib(cluster, r)
        comm = ep_mod.SirclEpCommunicator(nccl_lib=lib, comm=ctypes.c_void_p(100 + r), world_size=4, rank=r)
        dispatchers.append(
            CpuSirclEpDispatcher(
                comm,
                num_experts=32,
                ep_lib=lib,
                size_exchanger=lambda _n, _counts=counts: _counts,
                environ={},
            )
        )
        cluster.inputs[r] = _make_inputs(cluster, r, counts[r], seed=3000 + r, all_local=all_local)

    # Dispatch on every rank before any combine.
    outs = []
    for r in range(4):
        h_in, ids_in, wts_in = cluster.inputs[r]
        # Pass SGLang topk_output object on even ranks and explicit kwargs on odd ranks.
        if r % 2 == 0:
            out = dispatchers[r].dispatch(h_in, SimpleNamespace(topk_ids=ids_in, topk_weights=wts_in))
        else:
            out = dispatchers[r].dispatch(h_in, topk_ids=ids_in.to(torch.int64), topk_weights=wts_in.to(torch.bfloat16))
        assert out.used_sircl is True and out.is_static is False
        assert out.max_tokens == max(counts)
        if all_local:
            assert out.recv_counts.tolist() == [counts[r] if p == r else 0 for p in range(4)]
        cluster.expert_out[r] = _run_local_expert(cluster, r, out.hidden_states, out.topk_ids, out.topk_weights)
        outs.append(out)

    # Every rank agreed on the same max_tokens stride.
    assert len({m for _, _, m in cluster.dispatches}) == 1

    # Combine and verify bit-exact parity against PyTorch reference.
    for r in range(4):
        combined = dispatchers[r].combine(cluster.expert_out[r])
        h_in, ids_in, wts_in = cluster.inputs[r]
        want = _ref_combine(cluster, h_in, ids_in, wts_in)
        assert combined.dtype == dtype and combined.shape == (counts[r], cluster.hidden_dim)
        assert torch.equal(combined, want)
        st = dispatchers[r].stats()
        assert st["dispatches"] == 1 and st["combines"] == 1 and st["size_exchanges"] == 1


def test_static_arena_mode_rank_uniform_stride_and_zero_capture_allocations(caplog):
    cluster = FakeCluster(world=4, num_experts=32, top_k=4, hidden_dim=16, dtype=torch.bfloat16)
    counts = [0, 5, 2, 1]
    shared_bound = [max(counts)]
    capturing = [False]
    dispatchers = []
    for r in range(4):
        lib = FakeEpLib(cluster, r)
        comm = ep_mod.SirclEpCommunicator(nccl_lib=lib, comm=ctypes.c_void_p(200 + r), world_size=4, rank=r)
        dispatchers.append(
            CpuSirclEpDispatcher(
                comm,
                num_experts=32,
                ep_lib=lib,
                size_exchanger=lambda _n, _counts=counts: _counts,
                shared_tokens_provider=lambda: shared_bound[0],
                capturing_ref=capturing,
                environ={ep_mod.ENV_STATIC_A2A: "1", ep_mod.ENV_STATIC_MAX_TOKENS: "16"},
            )
        )
        cluster.inputs[r] = _make_inputs(cluster, r, counts[r], seed=4000 + r)

    # 1. Eager static step: rank 0 has 0 tokens, shared_bound=5 <= 16 -> every rank uses stride 16, 0 size exchanges!
    with caplog.at_level(logging.INFO, logger="sglang.libsircl_ep"):
        for r in range(4):
            h_in, ids_in, wts_in = cluster.inputs[r]
            out = dispatchers[r].dispatch(h_in, topk_ids=ids_in, topk_weights=wts_in)
            assert out.used_sircl and out.is_static and out.max_tokens == 16
            assert dispatchers[r].size_exchanges == 0
            cluster.expert_out[r] = _run_local_expert(cluster, r, out.hidden_states, out.topk_ids, out.topk_weights)
    assert any(ep_mod.STATS_TAG in rec.message for rec in caplog.records)
    assert all(m == 16 for _, _, m in cluster.dispatches)
    for r in range(4):
        combined = dispatchers[r].combine(cluster.expert_out[r])
        assert torch.equal(combined, _ref_combine(cluster, *cluster.inputs[r]))

    # 2. CUDA graph capture: zero allocations and identical arena addresses reused.
    addr_before = [d._arenas[(4, 16, torch.bfloat16, 4, torch.device("cpu"))].hidden.data_ptr() for d in dispatchers]
    allocs_before = [d.arena_allocations for d in dispatchers]
    capturing[0] = True
    for r in range(4):
        cluster.inputs[r] = _make_inputs(cluster, r, 4, seed=5000 + r)
    for r in range(4):
        h_in, ids_in, wts_in = cluster.inputs[r]
        out = dispatchers[r].dispatch(h_in, topk_ids=ids_in, topk_weights=wts_in)
        assert out.is_static and out.max_tokens == 16
        assert out.hidden_states.data_ptr() == addr_before[r]
        assert dispatchers[r].arena_allocations == allocs_before[r]
        assert dispatchers[r].size_exchanges == 0
        cluster.expert_out[r] = _run_local_expert(cluster, r, out.hidden_states, out.topk_ids, out.topk_weights)
    for r in range(4):
        combined = dispatchers[r].combine(cluster.expert_out[r])
        assert torch.equal(combined, _ref_combine(cluster, *cluster.inputs[r]))

    # 3. Eager step with missing shared_bound falls back to dynamic size_exchanger on every rank.
    capturing[0] = False
    shared_bound[0] = None
    cluster.dispatches.clear()
    for r in range(4):
        cluster.inputs[r] = _make_inputs(cluster, r, counts[r], seed=6000 + r)
    for r in range(4):
        h_in, ids_in, wts_in = cluster.inputs[r]
        out = dispatchers[r].dispatch(h_in, topk_ids=ids_in, topk_weights=wts_in)
        assert out.used_sircl and not out.is_static and out.max_tokens == max(counts)
        assert dispatchers[r].size_exchanges == 1
        cluster.expert_out[r] = _run_local_expert(cluster, r, out.hidden_states, out.topk_ids, out.topk_weights)
    for r in range(4):
        assert torch.equal(dispatchers[r].combine(cluster.expert_out[r]), _ref_combine(cluster, *cluster.inputs[r]))


# -- Validation, fallback, retirement & SGLang install hook ---------------------------------


def test_two_rank_and_ineligible_configs_fallback_or_raise_cleanly():
    cluster = FakeCluster(world=2, num_experts=16, top_k=4, hidden_dim=16)
    lib = FakeEpLib(cluster, 0)
    comm2 = ep_mod.SirclEpCommunicator(nccl_lib=lib, comm=ctypes.c_void_p(1), world_size=2, rank=0)
    fb = RecordingFallback()
    d2 = CpuSirclEpDispatcher(comm2, num_experts=16, ep_lib=lib, fallback=fb, environ={})
    h, ids, wts = _make_inputs(cluster, 0, 3, seed=7)
    out = d2.dispatch(h, topk_ids=ids, topk_weights=wts)
    assert out.used_sircl is False and fb.dispatch_calls == 1
    assert d2.combine(h)[0] == "fallback-combine" and fb.combine_calls == 1

    # Strict mode raises crisp diagnostic for 2-rank communicator.
    d2_strict = CpuSirclEpDispatcher(comm2, num_experts=16, ep_lib=lib, strict=True, environ={})
    with pytest.raises(ep_mod.SirclEpError, match="requires world_size in 3..8"):
        d2_strict.dispatch(h, topk_ids=ids, topk_weights=wts)

    # First-call sirclEpDispatch refusal falls back cleanly; mid-run failure raises SirclEpError.
    cluster4 = FakeCluster(world=4, num_experts=32, top_k=4, hidden_dim=16)
    lib4 = FakeEpLib(cluster4, 0)
    comm4 = ep_mod.SirclEpCommunicator(nccl_lib=lib4, comm=ctypes.c_void_p(2), world_size=4, rank=0)
    for r in range(4):
        cluster4.inputs[r] = _make_inputs(cluster4, r, 2, seed=80 + r)
    fb4 = RecordingFallback()
    d4 = CpuSirclEpDispatcher(
        comm4, num_experts=32, ep_lib=lib4, size_exchanger=lambda _n: [2, 2, 2, 2], fallback=fb4, environ={}
    )
    cluster4.fail_next_dispatch = 5  # ncclInvalidUsage
    cluster4.error = b"LIBSIRCL_P2P_CHANNELS=on required"
    out_fb = d4.dispatch(*cluster4.inputs[0][:1], topk_ids=cluster4.inputs[0][1], topk_weights=cluster4.inputs[0][2])
    assert out_fb.used_sircl is False and fb4.dispatch_calls == 1
    d4.combine(cluster4.inputs[0][0])

    # Mid-run failure and combine failure always raise structured SirclEpError.
    d4_live = CpuSirclEpDispatcher(
        comm4, num_experts=32, ep_lib=lib4, size_exchanger=lambda _n: [2, 2, 2, 2], fallback=fb4, environ={}
    )
    h0, i0, w0 = cluster4.inputs[0]
    first = d4_live.dispatch(h0, topk_ids=i0, topk_weights=w0)
    cluster4.expert_out[0] = torch.zeros_like(first.hidden_states)
    cluster4.fail_next_combine = 8  # ncclTimeout
    with pytest.raises(ep_mod.SirclEpError, match="ncclTimeout") as exc_info:
        d4_live.combine(cluster4.expert_out[0])
    assert exc_info.value.rc == 8 and exc_info.value.result_name == "ncclTimeout"

    # Non-linear expert map, unsupported dtype, bad hidden_bytes, and oversized top_k are rejected.
    bad_map = torch.arange(31, -1, -1, dtype=torch.int32)
    with pytest.raises(ep_mod.SirclEpError, match="non-linear expert_map"):
        CpuSirclEpDispatcher(comm4, num_experts=32, ep_lib=lib4, strict=True, environ={}).dispatch(
            h0, topk_ids=i0, topk_weights=w0, expert_map=bad_map, max_tokens=2
        )
    with pytest.raises(ep_mod.SirclEpError, match="unsupported hidden_states dtype"):
        CpuSirclEpDispatcher(comm4, num_experts=32, ep_lib=lib4, strict=True, environ={}).dispatch(
            h0.to(torch.int8), topk_ids=i0, topk_weights=w0, max_tokens=2
        )
    with pytest.raises(ep_mod.SirclEpError, match="positive multiple of 16"):
        CpuSirclEpDispatcher(comm4, num_experts=32, ep_lib=lib4, strict=True, environ={}).dispatch(
            torch.zeros((2, 6), dtype=torch.bfloat16), topk_ids=i0, topk_weights=w0, max_tokens=2
        )


def test_preallocate_and_retired_buffer_release():
    cluster = FakeCluster(world=4, num_experts=32, top_k=4, hidden_dim=16)
    lib = FakeEpLib(cluster, 0)
    comm = ep_mod.SirclEpCommunicator(nccl_lib=lib, comm=ctypes.c_void_p(3), world_size=4, rank=0)
    capturing = [False]
    d = CpuSirclEpDispatcher(
        comm,
        num_experts=32,
        ep_lib=lib,
        capturing_ref=capturing,
        environ={ep_mod.ENV_PREALLOC_TOKENS: "4", ep_mod.ENV_MAX_RETIRED_BUFFERS: "8"},
    )
    d.preallocate(max_tokens=4, hidden_dim=16, dtype=torch.bfloat16, top_k=4, device="cpu")
    assert d._workspace is not None and len(d._arenas) == 1
    # Growing retires prior buffers; release_retired frees them cleanly.
    d.preallocate(max_tokens=16, hidden_dim=16, dtype=torch.bfloat16, top_k=4, device="cpu")
    assert d.stats()["retired_buffers"] > 0
    released = d.release_retired()
    assert released > 0 and d.stats()["retired_buffers"] == 0 and d.stats()["retired_bytes"] == 0

    # Refuses preallocate during capture.
    capturing[0] = True
    with pytest.raises(ep_mod.SirclEpError, match="during CUDA graph capture"):
        d.preallocate(max_tokens=32, hidden_dim=16, dtype=torch.bfloat16, top_k=4, device="cpu")


def test_install_sglang_sircl_ep_opt_in_fail_closed_and_hook(monkeypatch):
    monkeypatch.setattr(ep_mod, "_INSTALLED", False)
    # Disabled by default -> clean no-op without touching sglang.
    assert ep_mod.install_sglang_sircl_ep(environ={}) is False
    assert ep_mod.is_installed() is False

    # Explicitly enabled without sglang installed -> fail closed.
    for mod_name in list(sys.modules):
        if mod_name == "sglang" or mod_name.startswith("sglang."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    with pytest.raises(RuntimeError, match="StandardDispatcher could not be imported"):
        ep_mod.install_sglang_sircl_ep(environ={ep_mod.ENV_FLAG: "1"})

    # Stand-in sglang StandardDispatcher: installs cleanly and falls back when no CUDA/comm exists.
    class FakeStandardDispatcher:
        def __init__(self, num_experts=32, ep_group=None):
            self.num_experts = num_experts
            self.ep_group = ep_group
            self.fallback_dispatches = 0
            self.fallback_combines = 0

        def dispatch(self, hidden_states, topk_output):
            self.fallback_dispatches += 1
            return ("std-dispatch", hidden_states)

        def combine(self, hidden_states):
            self.fallback_combines += 1
            return ("std-combine", hidden_states)

    def _mk(name, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        monkeypatch.setitem(sys.modules, name, m)
        parent, _, leaf = name.rpartition(".")
        if parent:
            setattr(sys.modules[parent], leaf, m)
        return m

    _mk("sglang")
    _mk("sglang.srt")
    _mk("sglang.srt.layers")
    _mk("sglang.srt.layers.moe")
    _mk("sglang.srt.layers.moe.token_dispatcher", StandardDispatcher=FakeStandardDispatcher)

    assert ep_mod.install_sglang_sircl_ep(environ={ep_mod.ENV_FLAG: "1"}) is True
    assert ep_mod.is_installed() is True
    inst = FakeStandardDispatcher(num_experts=32, ep_group=None)
    h = torch.zeros((2, 16), dtype=torch.bfloat16)
    topk = SimpleNamespace(
        topk_ids=torch.zeros((2, 4), dtype=torch.int32),
        topk_weights=torch.full((2, 4), 0.25, dtype=torch.float32),
    )
    assert inst.dispatch(h, topk)[0] == "std-dispatch"
    assert inst.combine(h)[0] == "std-combine"
    assert inst.fallback_dispatches == 1 and inst.fallback_combines == 1
    monkeypatch.setattr(ep_mod, "_INSTALLED", False)


def _write_fake_sglang_pkg(root: Path) -> None:
    pkg = root / "sglang" / "srt" / "layers" / "moe"
    pkg.mkdir(parents=True)
    for rel in (
        root / "sglang" / "__init__.py",
        root / "sglang" / "srt" / "__init__.py",
        root / "sglang" / "srt" / "layers" / "__init__.py",
        pkg / "__init__.py",
    ):
        rel.write_text("", encoding="utf-8")
    (pkg / "token_dispatcher.py").write_text(
        "class StandardDispatcher:\n"
        "    MARKER = 'orig'\n"
        "    def __init__(self, num_experts=32, ep_group=None):\n"
        "        self.num_experts = num_experts\n"
        "        self.ep_group = ep_group\n"
        "        self.orig_calls = 0\n"
        "    def dispatch(self, hidden_states, topk_output):\n"
        "        self.orig_calls += 1\n"
        "        return ('orig-dispatch', hidden_states)\n"
        "    def combine(self, hidden_states):\n"
        "        return ('orig-combine', hidden_states)\n",
        encoding="utf-8",
    )


def test_bootstrap_sitecustomize_auto_patches_on_import_and_chains_downstream(tmp_path):
    adapter_pkg_root = Path(__file__).resolve().parents[1]
    bootstrap_dir = Path(__file__).resolve().parent / "bootstrap"
    fake_sglang_dir = tmp_path / "fake_sglang"
    _write_fake_sglang_pkg(fake_sglang_dir)

    downstream_dir = tmp_path / "downstream_site"
    downstream_dir.mkdir()
    (downstream_dir / "sitecustomize.py").write_text(
        "import sys\n"
        "sys._downstream_sitecustomize_count = getattr(sys, '_downstream_sitecustomize_count', 0) + 1\n",
        encoding="utf-8",
    )

    py_path = os.pathsep.join([str(bootstrap_dir), str(adapter_pkg_root), str(downstream_dir), str(fake_sglang_dir)])

    # 1. Enabled (SIRCL_EP_ALL2ALL=1): chain-loads downstream sitecustomize, does NOT eagerly import sglang,
    #    and auto-patches StandardDispatcher as soon as token_dispatcher is imported (including child processes).
    probe_enabled = (
        "import json, sys\n"
        "before_sglang = 'sglang' in sys.modules\n"
        "before_libsircl_ep = 'libsircl_ep' in sys.modules\n"
        "downstream = getattr(sys, '_downstream_sitecustomize_count', 0)\n"
        "from sglang.srt.layers.moe.token_dispatcher import StandardDispatcher\n"
        "import libsircl_ep\n"
        "inst = StandardDispatcher(num_experts=32, ep_group=None)\n"
        "print(json.dumps({\n"
        "    'before_sglang': before_sglang,\n"
        "    'before_libsircl_ep': before_libsircl_ep,\n"
        "    'downstream': downstream,\n"
        "    'installed': libsircl_ep.is_installed(),\n"
        "    'has_wrapper': hasattr(inst, '_sircl_ep_dispatcher'),\n"
        "    'dispatch_name': StandardDispatcher.dispatch.__name__,\n"
        "}))\n"
    )
    env_on = {**os.environ, "PYTHONPATH": py_path, "SIRCL_EP_ALL2ALL": "1"}
    proc_on = subprocess.run([sys.executable, "-c", probe_enabled], env=env_on, capture_output=True, text=True, check=True)
    rec_on = json.loads(proc_on.stdout.strip().splitlines()[-1])
    assert rec_on["before_sglang"] is False
    assert rec_on["before_libsircl_ep"] is False
    assert rec_on["downstream"] == 1
    assert rec_on["installed"] is True
    assert rec_on["has_wrapper"] is True
    assert rec_on["dispatch_name"] == "_wrapped_dispatch"

    # 2. Disabled (SIRCL_EP_ALL2ALL unset / 0): still chain-loads downstream sitecustomize, leaves sglang unpatched.
    probe_disabled = (
        "import json, sys\n"
        "downstream = getattr(sys, '_downstream_sitecustomize_count', 0)\n"
        "from sglang.srt.layers.moe.token_dispatcher import StandardDispatcher\n"
        "inst = StandardDispatcher(num_experts=32, ep_group=None)\n"
        "print(json.dumps({\n"
        "    'downstream': downstream,\n"
        "    'libsircl_ep_loaded': 'libsircl_ep' in sys.modules,\n"
        "    'has_wrapper': hasattr(inst, '_sircl_ep_dispatcher'),\n"
        "    'dispatch_name': StandardDispatcher.dispatch.__name__,\n"
        "}))\n"
    )
    env_off = {k: v for k, v in os.environ.items() if k != "SIRCL_EP_ALL2ALL"}
    env_off["PYTHONPATH"] = py_path
    proc_off = subprocess.run([sys.executable, "-c", probe_disabled], env=env_off, capture_output=True, text=True, check=True)
    rec_off = json.loads(proc_off.stdout.strip().splitlines()[-1])
    assert rec_off["downstream"] == 1
    assert rec_off["libsircl_ep_loaded"] is False
    assert rec_off["has_wrapper"] is False
    assert rec_off["dispatch_name"] == "dispatch"

    # 3. Already-imported case: downstream sitecustomize imports token_dispatcher early -> patched immediately.
    early_dir = tmp_path / "early_site"
    early_dir.mkdir()
    (early_dir / "sitecustomize.py").write_text(
        "import sglang.srt.layers.moe.token_dispatcher\n",
        encoding="utf-8",
    )
    py_path_early = os.pathsep.join([str(bootstrap_dir), str(adapter_pkg_root), str(early_dir), str(fake_sglang_dir)])
    env_early = {**os.environ, "PYTHONPATH": py_path_early, "SIRCL_EP_ALL2ALL": "1"}
    proc_early = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, libsircl_ep; from sglang.srt.layers.moe.token_dispatcher import StandardDispatcher; "
            "print(json.dumps({'installed': libsircl_ep.is_installed(), 'name': StandardDispatcher.dispatch.__name__}))",
        ],
        env=env_early,
        capture_output=True,
        text=True,
        check=True,
    )
    rec_early = json.loads(proc_early.stdout.strip().splitlines()[-1])
    assert rec_early == {"installed": True, "name": "_wrapped_dispatch"}

