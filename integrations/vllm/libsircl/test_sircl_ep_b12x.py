"""Fail-closed contract and signature-binding tests for ``sircl_ep_b12x.py``."""

from __future__ import annotations

import dataclasses
import enum
import importlib.util
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

SOURCE = Path(__file__).with_name("sircl_ep_b12x.py")


def _load_b12x(name: str):
    spec = importlib.util.spec_from_file_location(name, SOURCE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _install_module_tree(monkeypatch, full_name: str, leaf: types.ModuleType) -> None:
    parts = full_name.split(".")
    for idx in range(1, len(parts)):
        prefix = ".".join(parts[:idx])
        if prefix not in sys.modules:
            monkeypatch.setitem(sys.modules, prefix, types.ModuleType(prefix))
    monkeypatch.setitem(sys.modules, full_name, leaf)
    for idx in range(len(parts) - 1, 0, -1):
        parent = sys.modules[".".join(parts[:idx])]
        child = sys.modules[".".join(parts[: idx + 1])]
        monkeypatch.setattr(parent, parts[idx], child, raising=False)


def test_install_b12x_ep_moe_fails_closed_when_vllm_unavailable(monkeypatch):
    mod = _load_b12x("sircl_ep_b12x_fail_import")
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.fused_moe.b12x", None)
    with pytest.raises(RuntimeError, match="SIRCL_B12X_EP_MOE requested"):
        mod.install_b12x_ep_moe()


def test_patch_modular_kernel_dp_workspace_binds_by_name_not_magic_index(monkeypatch):
    mod = _load_b12x("sircl_ep_b12x_ws_name_bind")
    received_workspaces = []

    class FakeExperts:
        output_dtype = torch.bfloat16

        def moe_problem_size(self, a1q, w1, w2, topk_ids):
            return (0, int(a1q.shape[0]), 64, int(a1q.shape[1]), int(topk_ids.shape[1]))

        def workspace_dtype(self, in_dtype):
            return in_dtype

        def workspace_shapes(self, m, n, k, topk, ge, le, meta, act):
            return (0,), (128,), (m, k)

    class FakeModularImpl:
        def __init__(self):
            self.fused_experts = FakeExperts()

        # Deliberately scrambled parameter order compared to upstream vLLM to prove
        # inspect.signature binding works without magic positional indices.
        def _fused_experts(
            self,
            workspace,
            topk_ids,
            w2,
            w1,
            a1q,
            in_dtype,
            activation,
            local_num_experts,
            global_num_experts,
            expert_tokens_meta=None,
        ):
            received_workspaces.append(workspace)
            return workspace

    fake_mk = types.ModuleType("vllm.model_executor.layers.fused_moe.modular_kernel")
    fake_mk.FusedMoEKernelModularImpl = FakeModularImpl
    _install_module_tree(
        monkeypatch, "vllm.model_executor.layers.fused_moe.modular_kernel", fake_mk
    )

    mod._patch_modular_kernel_dp_workspace()

    impl = FakeModularImpl()
    ws = (
        torch.empty((0,), dtype=torch.bfloat16),
        torch.empty((128,), dtype=torch.bfloat16),
        torch.empty((4, 32), dtype=torch.bfloat16),
    )
    a1q = torch.empty((16, 32), dtype=torch.bfloat16)
    topk_ids = torch.zeros((16, 2), dtype=torch.int32)
    impl._fused_experts(ws, topk_ids, None, None, a1q, torch.bfloat16, "silu", 8, 32)
    assert len(received_workspaces) == 1
    assert received_workspaces[0][2].shape == (16, 32)


def test_patch_modular_kernel_dp_workspace_fails_closed_on_signature_drift(monkeypatch):
    mod = _load_b12x("sircl_ep_b12x_ws_drift")

    class DriftedModularImpl:
        def _fused_experts(self, in_dtype, a1q, w1, w2):
            return None

    fake_mk = types.ModuleType("vllm.model_executor.layers.fused_moe.modular_kernel")
    fake_mk.FusedMoEKernelModularImpl = DriftedModularImpl
    _install_module_tree(
        monkeypatch, "vllm.model_executor.layers.fused_moe.modular_kernel", fake_mk
    )

    with pytest.raises(RuntimeError, match="signature drift"):
        mod._patch_modular_kernel_dp_workspace()


def test_patch_b12x_dp_global_rank_fails_closed_when_missing(monkeypatch):
    mod = _load_b12x("sircl_ep_b12x_rank_missing")
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.b12x_startup", None)
    with pytest.raises(RuntimeError, match="B12xPreparationCoordinator"):
        mod._patch_b12x_dp_global_rank()


def test_patch_dp_sync_fails_closed_on_drifted_all_reduce_tensor(monkeypatch):
    mod = _load_b12x("sircl_ep_b12x_dp_sync_drift")

    class FakeCGMode(enum.IntEnum):
        NONE = 0
        FULL = 2

    @dataclasses.dataclass(frozen=True)
    class FakeDesc:
        cg_mode: FakeCGMode
        num_tokens: int
        num_reqs: int | None

    class FakeDist:
        def all_reduce(self, tensor, group=None):
            return None

    fake_comp = types.ModuleType("vllm.config.compilation")
    fake_comp.CUDAGraphMode = FakeCGMode
    fake_dp = types.ModuleType("vllm.v1.worker.gpu.dp_utils")
    fake_dp.dist = FakeDist()

    # Upstream moved num_reqs from row 5 to row 4: row 5 now holds 0 instead of local num_reqs=3!
    def drifted_sync(cm, desired_desc, num_tokens, num_reqs, uniform_tok, dp_size, dp_rank):
        tensor = torch.zeros(6, dp_size, dtype=torch.int32)
        tensor[4, dp_rank] = num_reqs
        fake_dp.dist.all_reduce(tensor)
        return cm.dispatch(num_reqs, num_tokens, uniform_tok), None

    def ok_dispatch(cm, dp_sync, num_reqs):
        return cm.dispatch(num_reqs), dp_sync

    fake_dp.sync_cudagraph_and_dp_padding = drifted_sync
    fake_dp.dispatch_cg_and_sync_dp = ok_dispatch

    _install_module_tree(monkeypatch, "vllm.config.compilation", fake_comp)
    _install_module_tree(monkeypatch, "vllm.v1.worker.gpu.dp_utils", fake_dp)

    mod._patch_dp_sync_cudagraph_num_reqs()

    class FakeManager:
        def dispatch(self, num_reqs, *args):
            return FakeDesc(FakeCGMode.FULL, 6, num_reqs)

    with pytest.raises(RuntimeError, match="row 5 no longer carries local num_reqs"):
        fake_dp.sync_cudagraph_and_dp_padding(
            FakeManager(), FakeDesc(FakeCGMode.FULL, 6, 3), 6, 3, None, 4, 2
        )

    # Unrelated float tensor during dp sync must also fail closed.
    def wrong_dtype_sync(cm, desired_desc, num_tokens, num_reqs, uniform_tok, dp_size, dp_rank):
        tensor = torch.zeros(6, dp_size, dtype=torch.float32)
        fake_dp.dist.all_reduce(tensor)
        return cm.dispatch(num_reqs, num_tokens, uniform_tok), None

    fake_dp.dist = FakeDist()
    fake_dp.dispatch_cg_and_sync_dp = ok_dispatch
    fake_dp.sync_cudagraph_and_dp_padding = wrong_dtype_sync
    mod._patch_dp_sync_cudagraph_num_reqs()
    with pytest.raises(RuntimeError, match="sync tensor contract drifted"):
        fake_dp.sync_cudagraph_and_dp_padding(
            FakeManager(), FakeDesc(FakeCGMode.FULL, 6, 3), 6, 3, None, 4, 2
        )


def test_patch_dp_sync_fails_closed_on_missing_dp_sync_param(monkeypatch):
    mod = _load_b12x("sircl_ep_b12x_dp_sync_sig_drift")

    class FakeCGMode(enum.IntEnum):
        FULL = 2

    fake_comp = types.ModuleType("vllm.config.compilation")
    fake_comp.CUDAGraphMode = FakeCGMode
    fake_dp = types.ModuleType("vllm.v1.worker.gpu.dp_utils")
    fake_dp.dist = types.SimpleNamespace(all_reduce=lambda *_a, **_k: None)
    fake_dp.sync_cudagraph_and_dp_padding = lambda cm, num_reqs, dp_size, dp_rank: None
    fake_dp.dispatch_cg_and_sync_dp = lambda cm, num_reqs: None  # missing dp_sync

    _install_module_tree(monkeypatch, "vllm.config.compilation", fake_comp)
    _install_module_tree(monkeypatch, "vllm.v1.worker.gpu.dp_utils", fake_dp)

    with pytest.raises(RuntimeError, match="dp_sync"):
        mod._patch_dp_sync_cudagraph_num_reqs()


def test_patch_router_skip_padding_fails_closed_and_respects_opt_out(monkeypatch):
    mod = _load_b12x("sircl_ep_b12x_router_fail")
    monkeypatch.setenv(mod.ROUTER_SKIP_PADDING_ENV, "0")
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router", None
    )
    mod._patch_router_skip_padding()  # explicit opt-out succeeds without importing

    monkeypatch.setenv(mod.ROUTER_SKIP_PADDING_ENV, "1")
    with pytest.raises(RuntimeError, match="fused_topk_bias_router"):
        mod._patch_router_skip_padding()

    # Present module but drifted signature lacking is_padding must fail closed.
    fake_router = types.ModuleType(
        "vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router"
    )
    fake_router.dsv4_topk = lambda gating_output, top_k: gating_output
    fake_router._get_padding_mask = lambda n: None
    _install_module_tree(
        monkeypatch,
        "vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router",
        fake_router,
    )
    with pytest.raises(RuntimeError, match="is_padding"):
        mod._patch_router_skip_padding()


def test_patch_ep_grouped_routing_fails_closed_and_respects_opt_out(monkeypatch):
    mod = _load_b12x("sircl_ep_b12x_grouped_fail")
    monkeypatch.setenv(mod.FORCE_GROUPED_ROUTING_ENV, "0")
    monkeypatch.setitem(sys.modules, "b12x.moe.fused_moe", None)
    mod._patch_ep_grouped_routing()  # opt-out respected

    monkeypatch.setenv(mod.FORCE_GROUPED_ROUTING_ENV, "1")
    with pytest.raises(RuntimeError, match="b12x.moe.fused_moe"):
        mod._patch_ep_grouped_routing()


def test_patch_dp_speculator_propose_sync_fails_closed_when_required(monkeypatch):
    mod = _load_b12x("sircl_ep_b12x_spec_fail")
    monkeypatch.delitem(sys.modules, "vllm.v1.worker.gpu.model_runner", raising=False)
    mod._patch_dp_speculator_propose_sync(require_loaded=False)  # deferred before import
    with pytest.raises(RuntimeError, match="model_runner is not loaded"):
        mod._patch_dp_speculator_propose_sync(require_loaded=True)
