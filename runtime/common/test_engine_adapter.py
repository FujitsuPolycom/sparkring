"""Unit tests for EngineAdapter (VllmAdapter, SglangAdapter, GenericContainerAdapter) and registry; offline."""
import pytest

from runtime.common import engine_adapter, libsircl
from runtime.common.test_stock_image import LIBRARY, REFERENCE, SGLANG_REFERENCE, TARGET, facts, image, sglang_facts
from runtime.common.test_transport import document


def _rows_and_routes(shape="pair", size=2, positions=(0, 1)):
    _, _, routes, _ = libsircl.group(document(shape, size), list(positions))
    rows = [
        {"host": f"spark{pos}", "fabric_ip": f"192.0.2.{20 + pos}", "interface": "enP7s7"}
        for pos in positions
    ]
    return rows, routes


def test_registry_resolves_all_three_adapters_and_rejects_unknown():
    assert isinstance(engine_adapter.get_engine_adapter("vllm"), engine_adapter.VllmAdapter)
    assert isinstance(engine_adapter.get_engine_adapter("SGLang"), engine_adapter.SglangAdapter)
    assert isinstance(engine_adapter.get_engine_adapter("generic"), engine_adapter.GenericContainerAdapter)
    assert engine_adapter.get_engine_adapter("vllm").name == "vllm"
    assert engine_adapter.get_engine_adapter("sglang").name == "sglang"
    assert engine_adapter.get_engine_adapter("generic").name == "generic"
    with pytest.raises(ValueError, match="Unknown engine adapter"):
        engine_adapter.get_engine_adapter("unknown-engine")
    assert engine_adapter.adapter_for_facts(facts()).name == "vllm"
    assert engine_adapter.adapter_for_facts(sglang_facts()).name == "sglang"
    neither = facts()
    neither["vllm"] = None
    assert engine_adapter.adapter_for_facts(neither).name == "generic"
    both = facts()
    both["sglang"] = sglang_facts()["sglang"]
    with pytest.raises(engine_adapter.stock_image.StockImageError, match="both vllm and sglang"):
        engine_adapter.adapter_for_facts(both)


def test_vllm_adapter_command_env_injection_health_and_parallelism():
    adapter = engine_adapter.get_engine_adapter("vllm")
    rows, routes = _rows_and_routes("cycle", 4, [0, 1, 2, 3])
    wheel = "/opt/vllm/nvidia/nccl/lib/libnccl.so.2"
    found = facts(**{"torch.nccl_libraries": [wheel]})

    # Command & headless worker handling
    cmd0 = adapter.build_rank_command(image(), found, ["--gpu-memory-utilization", "0.85"], rank=0, size=4,
                                      master=rows[0]["fabric_ip"])
    cmd1 = adapter.build_rank_command(image(), found, ["--gpu-memory-utilization", "0.85"], rank=1, size=4,
                                      master=rows[0]["fabric_ip"])
    assert "--tensor-parallel-size" in cmd0 and cmd0[cmd0.index("--tensor-parallel-size") + 1] == "4"
    assert "--nnodes" in cmd0 and cmd0[cmd0.index("--nnodes") + 1] == "4"
    assert "--gpu-memory-utilization" in cmd0
    assert "--headless" not in cmd0 and "--host" in cmd0
    assert "--headless" in cmd1 and "--host" not in cmd1

    # Env & NCCL injection plan (with configurable GID index)
    plan = adapter.nccl_injection_plan(image(), found, host_library=LIBRARY, version="0.6.0")
    assert plan.env["VLLM_NCCL_SO_PATH"] == TARGET
    assert plan.env["LD_PRELOAD"] == TARGET
    assert plan.shadow_paths == (wheel,)
    assert any(m.target == wheel and m.source == LIBRARY and m.read_only for m in plan.mounts)

    env = adapter.build_env(image(), found, rank=0, row=rows[0], routes=routes[0], version="0.6.0", gid_index=5)
    assert env["VLLM_NCCL_SO_PATH"] == TARGET
    assert env["VLLM_HOST_IP"] == rows[0]["fabric_ip"]
    assert env["SIRCL_GID_INDEX"] == "5"
    assert env["VLLM_USE_NCCL_SYMM_MEM"] == "0"

    # Health endpoints and EngineDeadError classification
    eps = adapter.health_endpoints(host="127.0.0.1", port=8000, rank=0)
    assert [ep.path for ep in eps] == ["/health", "/v1/models"]
    assert adapter.health_endpoints(host="127.0.0.1", port=8000, rank=1) == ()
    assert adapter.classify_health_response(200).state == "healthy"
    dead = adapter.classify_health_response(503, '{"detail":"EngineDeadError: worker died"}')
    assert dead.state == "dead" and dead.fatal is True
    starting = adapter.classify_health_response(503, "warming up")
    assert starting.state == "starting" and starting.fatal is False

    # Parallelism validation via parallel_groups
    ok = adapter.validate_parallelism([], size=4, ring_only=True)
    assert ok.ok and ok.tp == 4 and ok.world_size == 4
    # DP2 x TP2 fails on identity ring positions [0,1,2,3], succeeds on cable order [0,1,3,2]
    bad_ring = adapter.validate_parallelism(["--data-parallel-size", "2"], size=4, positions=[0, 1, 2, 3],
                                            ring_only=True)
    assert not bad_ring.ok and bad_ring.ring_assignment is not None
    assert any("dp" in problem for problem in bad_ring.problems)


def test_sglang_adapter_command_env_injection_health_and_parallelism():
    adapter = engine_adapter.get_engine_adapter("sglang")
    rows, routes = _rows_and_routes("cycle", 4, [0, 1, 2, 3])
    wheel = "/opt/sglang/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2"
    found = sglang_facts(**{"torch.nccl_libraries": [wheel]})

    spec = adapter.build_container_spec(
        image(), found, ["--enable-ep-moe", "--ep-size", "4", "--moe-a2a-backend", "none"],
        name="sr-stock-sglang", reference=SGLANG_REFERENCE, rank=0, row=rows[0],
        master=rows[0]["fabric_ip"], size=4, routes=routes[0], host_library=LIBRARY,
        version="0.6.0", model_path="/srv/models/m", directory="/var/lib/sparkring/stock/sr-stock-sglang",
        gid_index=4,
    )
    cmd = list(spec.command)
    assert cmd[:5] == ["python3", "-m", "sglang.launch_server", "--model-path", "/model"]
    assert cmd[cmd.index("--tp-size") + 1] == "4"
    assert cmd[cmd.index("--ep-size") + 1] == "4"
    assert "--headless" not in cmd
    assert spec.environment["SGLANG_NCCL_SO_PATH"] == TARGET
    assert spec.environment["EP_SUPPRESS_NCCL_CHECK"] == "1"
    assert spec.environment["SIRCL_GID_INDEX"] == "4"
    assert "VLLM_NCCL_SO_PATH" not in spec.environment
    assert any(m.target == wheel and m.read_only for m in spec.mounts)

    # Health endpoints & classification
    eps = adapter.health_endpoints(host="127.0.0.1", port=30000, rank=0)
    assert [ep.path for ep in eps] == ["/health", "/health_generate", "/v1/models"]
    assert adapter.health_endpoints(host="127.0.0.1", port=30000, rank=1) == ()
    assert adapter.classify_health_response(200).state == "healthy"
    assert adapter.classify_health_response(503, "loading").state == "starting"
    dead = adapter.classify_health_response(503, "SchedulerDead")
    assert dead.state == "dead" and dead.fatal is True

    # Parallelism validation via parallel_groups
    valid_ep = adapter.validate_parallelism(["--ep-size", "4"], size=4, ring_only=True)
    assert valid_ep.ok and valid_ep.tp == 4 and valid_ep.ep == 4
    valid_ep_full = adapter.validate_parallelism(["--ep-size", "2"], size=4, ring_only=False)
    assert valid_ep_full.ok and valid_ep_full.tp == 4 and valid_ep_full.ep == 2
    invalid_ep = adapter.validate_parallelism(["--ep-size", "2"], size=4, ring_only=True)
    assert not invalid_ep.ok and any("expert parallelism 2" in p for p in invalid_ep.problems)
    # TP2 x PP2 on 4 Sparks: valid on full-ring, fails --ring-only on identity order, succeeds on cable order.
    valid_pp = adapter.validate_parallelism(["--pp-size", "2"], size=4, ring_only=False)
    assert valid_pp.ok and valid_pp.tp == 2 and valid_pp.pp == 2 and valid_pp.ring_assignment is not None
    ring_pp_bad = adapter.validate_parallelism(["--pp-size", "2"], size=4, positions=[0, 1, 2, 3], ring_only=True)
    assert not ring_pp_bad.ok and any("pp" in p for p in ring_pp_bad.problems)
    ring_pp_ok = adapter.validate_parallelism(["--pp-size", "2"], size=4, positions=[0, 1, 3, 2], ring_only=True)
    assert ring_pp_ok.ok and ring_pp_ok.tp == 2 and ring_pp_ok.pp == 2
    # TP4 x PP2 on 8 Sparks: valid on full-ring, refused on --ring-only.
    pp2_8 = adapter.validate_parallelism(["--pp-size", "2"], size=8, ring_only=False)
    assert pp2_8.ok and pp2_8.tp == 4 and pp2_8.pp == 2 and pp2_8.ring_assignment is None
    assert not adapter.validate_parallelism(["--pp-size", "2"], size=8, ring_only=True).ok
    # TP2 x DP2 & DP2 + --enable-dp-attention geometry.
    dp2 = adapter.validate_parallelism(["--dp-size", "2"], size=4, ring_only=True)
    assert dp2.ok and dp2.tp == 2 and dp2.dp == 2
    dpa = adapter.validate_parallelism(["--dp-size", "2", "--enable-dp-attention"], size=4, ring_only=True)
    assert dpa.ok and dpa.tp == 4 and dpa.dp == 2
    bad_dpa = adapter.validate_parallelism(["--enable-dp-attention"], size=4)
    assert not bad_dpa.ok and any("--dp-size > 1" in p for p in bad_dpa.problems)
    bad_pp = adapter.validate_parallelism(["--pp-size", "3"], size=4)
    assert not bad_pp.ok and any("not divisible" in p for p in bad_pp.problems)
    # Multi-rank PP (>2) enables LIBSIRCL_P2P_CHANNELS=on; pp==2 uses native 2-rank P2P.
    pp2_spec = adapter.build_container_spec(
        image(), found, ["--pp-size", "2"],
        name="sr-stock-sglang-pp2", reference=SGLANG_REFERENCE, rank=0, row=rows[0],
        master=rows[0]["fabric_ip"], size=4, routes=routes[0], host_library=LIBRARY,
        version="0.6.0", model_path="/srv/models/m", directory="/var/lib/sparkring/stock/sr-stock-sglang-pp2",
    )
    assert pp2_spec.command[pp2_spec.command.index("--tp-size") + 1] == "2"
    assert "LIBSIRCL_P2P_CHANNELS" not in pp2_spec.environment
    pp4_spec = adapter.build_container_spec(
        image(), found, ["--pp-size", "4"],
        name="sr-stock-sglang-pp4", reference=SGLANG_REFERENCE, rank=0, row=rows[0],
        master=rows[0]["fabric_ip"], size=4, routes=routes[0], host_library=LIBRARY,
        version="0.6.0", model_path="/srv/models/m", directory="/var/lib/sparkring/stock/sr-stock-sglang-pp4",
    )
    assert pp4_spec.command[pp4_spec.command.index("--tp-size") + 1] == "1"
    assert pp4_spec.environment["LIBSIRCL_P2P_CHANNELS"] == "on"


def test_generic_container_adapter_runs_arbitrary_nccl_workloads_without_vllm_or_sglang_flags():
    adapter = engine_adapter.get_engine_adapter("generic")
    rows, routes = _rows_and_routes("pair", 2, [0, 1])
    wheel = "/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2"
    found = {"torch": {"nccl": "dynamic", "nccl_libraries": [wheel]}}
    user_cmd = ["python3", "-m", "exllamav3.server", "--model", "/model", "--tp", "2"]

    injection = adapter.nccl_injection_plan(image(), found, host_library=LIBRARY, version="0.6.0")
    assert injection.env == {"LD_PRELOAD": TARGET, "LIBSIRCL_NCCL_API_VERSION": str(libsircl.NCCL_API_VERSION)}
    assert "VLLM_NCCL_SO_PATH" not in injection.env and "SGLANG_NCCL_SO_PATH" not in injection.env
    assert injection.shadow_paths == (wheel,)

    spec = adapter.build_container_spec(
        image(entrypoint=()), found, user_cmd,
        name="sr-generic-exl3", reference=REFERENCE, rank=1, row={**rows[1], "gid_index": 2},
        master=rows[0]["fabric_ip"], size=2, routes=routes[1], host_library=LIBRARY,
        version="0.6.0", model_path="/srv/models/exl3", directory="/var/lib/sparkring/stock/sr-generic-exl3",
    )
    # Verbatim command: no vLLM or SGLang flags injected
    assert list(spec.command) == user_cmd
    for forbidden in ("--headless", "--tensor-parallel-size", "--tp-size", "--disable-custom-all-reduce", "--nnodes"):
        assert forbidden not in spec.command
    # Clean libsircl + PyTorch DDP/NCCL env with zero VLLM_*/SGLANG_* leakage
    assert spec.environment["LD_PRELOAD"] == TARGET
    assert spec.environment["SIRCL_GID_INDEX"] == "2"
    assert spec.environment["SIRCL_BOOTSTRAP_ADDR"] == rows[1]["fabric_ip"]
    assert spec.environment["SIRCL_PEER_ROUTES"] == routes[1]["SIRCL_PEER_ROUTES"]
    assert spec.environment["RANK"] == "1" and spec.environment["WORLD_SIZE"] == "2"
    assert spec.environment["MASTER_ADDR"] == rows[0]["fabric_ip"]
    assert not any(k.startswith(("VLLM_", "SGLANG_")) for k in spec.environment)
    assert any(m.target == wheel and m.read_only for m in spec.mounts)

    # Generic health & parallelism
    assert adapter.health_endpoints(rank=0, port=None) == ()
    assert [ep.path for ep in adapter.health_endpoints(rank=0, port=8080)] == ["/health"]
    assert adapter.classify_health_response(204).state == "healthy"
    assert adapter.classify_health_response(503).state == "starting"
    assert adapter.classify_health_response(500).state == "unhealthy"
    valid = adapter.validate_parallelism(user_cmd, size=2, ring_only=True)
    assert valid.ok and valid.world_size == 2 and len(valid.groups) == 1
    assert spec.labels[engine_adapter.ENGINE_LABEL] == "generic"


def test_health_probe_spec_and_classify_health_response_across_all_engines():
    vllm = engine_adapter.get_engine_adapter("vllm")
    vllm_spec = vllm.health_probe_spec(api_url="http://192.0.2.10:8000/v1")
    assert vllm_spec.mode == "http" and vllm_spec.bare_503_is_fatal is True
    assert [ep.url for ep in vllm_spec.endpoints] == ["http://192.0.2.10:8000/health", "http://192.0.2.10:8000/v1/models"]
    assert vllm.classify_health_response(503, "", assume_running=True).fatal is True
    assert vllm.classify_health_response(503, "warming up", assume_running=True).fatal is False
    assert vllm.classify_health_response(500, "EngineCore encountered an issue").fatal is True

    sglang = engine_adapter.get_engine_adapter("sglang")
    sg_spec = sglang.health_probe_spec(api_url="http://192.0.2.10:30000/v1")
    assert sg_spec.mode == "http" and sg_spec.bare_503_is_fatal is True
    assert [ep.path for ep in sg_spec.endpoints] == ["/health", "/health_generate", "/v1/models"]
    assert sglang.classify_health_response(503, "TokenizerManager is dead").fatal is True
    assert sglang.classify_health_response(503, "", assume_running=True).fatal is True
    assert sglang.classify_health_response(503, "loading weights", assume_running=True).fatal is False

    generic = engine_adapter.get_engine_adapter("generic")
    proc_spec = generic.health_probe_spec()
    assert proc_spec.mode == "process" and proc_spec.endpoints == () and proc_spec.bare_503_is_fatal is False
    env_spec = generic.health_probe_spec(environment={"SPARKRING_HEALTH_URL": "http://192.0.2.10:9090/ready"})
    assert env_spec.mode == "http" and [ep.url for ep in env_spec.endpoints] == ["http://192.0.2.10:9090/ready"]
    assert generic.classify_health_response(503, "", assume_running=True).fatal is False
    assert generic.classify_health_response(204, "").state == "healthy"


def test_memory_settle_contract_across_all_engines():
    vllm = engine_adapter.get_engine_adapter("vllm")
    vc = vllm.memory_settle_contract(["vllm", "serve", "/model", "--gpu-memory-utilization", "0.88",
                                      "--kv-cache-memory-bytes=1073741824"])
    assert vc.engine == "vllm" and vc.drop_caches is True and vc.enforce_utilization is True
    assert vc.requested_utilization == 0.88 and vc.requested_kv_cache_bytes == 1073741824 and vc.supports_sparkcache

    sglang = engine_adapter.get_engine_adapter("sglang")
    sc = sglang.memory_settle_contract(["python3", "-m", "sglang.launch_server", "--mem-fraction-static=0.84"])
    assert sc.engine == "sglang" and sc.display_name == "SGLang" and sc.utilization_flags == ("--mem-fraction-static",)
    assert sc.requested_utilization == 0.84 and sc.supports_sparkcache is False and sc.pinned_bytes == 0

    generic = engine_adapter.get_engine_adapter("generic")
    gc = generic.memory_settle_contract(["python3", "-m", "exllamav3.server", "--model", "/model"])
    assert gc.engine == "generic" and gc.drop_caches is False and gc.enforce_utilization is False
    assert gc.requested_utilization is None and gc.skip_reason is not None
    gc_drop = generic.memory_settle_contract([], environment={"SPARKRING_DROP_CACHES": "1"})
    assert gc_drop.drop_caches is True and gc_drop.enforce_utilization is False and gc_drop.skip_reason is None


def test_dashboard_summary_and_detect_engine_resolution():
    vllm_summary = engine_adapter.get_engine_adapter("vllm").dashboard_summary(
        {"positions": [0, 1, 2, 3]}, {"tp": 4, "settings": {"decode_context_parallel_size": 2}},
    )
    assert vllm_summary["engine"] == "vllm" and vllm_summary["badge"] == "vLLM"
    assert vllm_summary["supports_runtime_status"] is True
    assert vllm_summary["parallelism"]["summary"] == "TP4 / DCP2"

    sg_summary = engine_adapter.get_engine_adapter("sglang").dashboard_summary(
        {"positions": [0, 1, 2, 3], "command": ["python3", "-m", "sglang.launch_server", "--tp-size", "4", "--ep-size", "4"]},
    )
    assert sg_summary["engine"] == "sglang" and sg_summary["badge"] == "SGLang"
    assert sg_summary["supports_runtime_status"] is False and sg_summary["supports_metrics"] is True
    assert sg_summary["parallelism"]["summary"] == "TP4 / EP4"

    gen_proc = engine_adapter.get_engine_adapter("generic").dashboard_summary({"positions": [0, 1]})
    assert gen_proc["engine"] == "generic" and gen_proc["api_kind"] == "process"
    assert gen_proc["parallelism"]["summary"] == "2 ranks"
    gen_http = engine_adapter.get_engine_adapter("generic").dashboard_summary(
        {"positions": [0, 1], "health_url": "http://192.0.2.10:9000/health"},
    )
    assert gen_http["api_kind"] == "http"

    # detect_engine resolves from explicit fields, facts, commands, env, and defaults legacy dicts to vLLM.
    assert engine_adapter.detect_engine(None).name == "vllm"
    assert engine_adapter.detect_engine({}).name == "vllm"
    assert engine_adapter.detect_engine("sglang").name == "sglang"
    assert engine_adapter.detect_engine("unknown").name == "generic"
    assert engine_adapter.detect_engine({"engine": "sglang"}).name == "sglang"
    assert engine_adapter.detect_engine({"framework": "sglang"}).name == "sglang"
    assert engine_adapter.detect_engine({"labels": {"io.sparkring.engine": "generic"}}).name == "generic"
    assert engine_adapter.detect_engine({"launch": {"engine": "unknown"}}).name == "generic"
    assert engine_adapter.detect_engine(sglang_facts()).name == "sglang"
    assert engine_adapter.detect_engine(facts()).name == "vllm"
    assert engine_adapter.detect_engine(["python3", "-m", "sglang.launch_server", "--mem-fraction-static", "0.85"]).name == "sglang"
    assert engine_adapter.detect_engine(["python3", "-m", "exllamav3.server", "--model", "/model"]).name == "generic"
    assert engine_adapter.detect_engine(["serve", "/model", "--gpu-memory-utilization", "0.9"]).name == "vllm"
    assert engine_adapter.detect_engine({"environment": {"SGLANG_NCCL_SO_PATH": TARGET}}).name == "sglang"
    assert engine_adapter.detect_engine({"environment": {"SPARKRING_HEALTH_URL": "http://127.0.0.1:9000/h"}}).name == "generic"


def test_sglang_adapter_opt_in_sircl_ep_preserves_stock_default_and_merges_pythonpath():
    adapter = engine_adapter.get_engine_adapter("sglang")
    rows, routes = _rows_and_routes("cycle", 4, [0, 1, 2, 3])
    found = sglang_facts()
    img = image()
    img["Config"]["Env"].append("PYTHONPATH=/opt/sglang/python")

    # Stock default without --moe-a2a-backend sircl: untouched env, mounts, and command.
    stock_spec = adapter.build_container_spec(
        img, found, ["--ep-size", "4", "--moe-a2a-backend", "none"],
        name="sr-sglang-stock", reference=SGLANG_REFERENCE, rank=0, row=rows[0],
        master=rows[0]["fabric_ip"], size=4, routes=routes[0], host_library=LIBRARY,
        version="0.6.0", model_path="/srv/models/m", directory="/var/lib/sparkring/stock/sr-sglang-stock",
    )
    assert stock_spec.environment["PYTHONPATH"] == "/opt/sglang/python"
    assert "SIRCL_EP_ALL2ALL" not in stock_spec.environment
    assert "SIRCL_EP_LIB" not in stock_spec.environment
    assert "LIBSIRCL_P2P_CHANNELS" not in stock_spec.environment
    assert list(stock_spec.command)[list(stock_spec.command).index("--moe-a2a-backend") + 1] == "none"

    # Opt-in --moe-a2a-backend=sircl: wires P2P channels, SIRCL_EP_ALL2ALL, SIRCL_EP_LIB, merged PYTHONPATH,
    # read-only companion library + adapter mounts, and rewrites --moe-a2a-backend=sircl -> --moe-a2a-backend=none.
    opt_in = adapter.build_container_spec(
        img, found, ["--ep-size", "4", "--moe-a2a-backend=sircl"],
        name="sr-sglang-sircl-ep", reference=SGLANG_REFERENCE, rank=1, row=rows[1],
        master=rows[0]["fabric_ip"], size=4, routes=routes[1], host_library=LIBRARY,
        version="0.6.0", model_path="/srv/models/m", directory="/var/lib/sparkring/stock/sr-sglang-sircl-ep",
    )
    assert opt_in.environment["LIBSIRCL_P2P_CHANNELS"] == "on"
    assert opt_in.environment["SIRCL_EP_ALL2ALL"] == "1"
    assert opt_in.environment["SIRCL_EP_LIB"] == engine_adapter.stock_image.ep_library_target("0.6.0")
    assert opt_in.environment["PYTHONPATH"] == (
        f"{engine_adapter.stock_image.SGLANG_EP_BOOTSTRAP_PYTHONPATH}:"
        f"{engine_adapter.stock_image.SGLANG_EP_PYTHONPATH}:/opt/sglang/python"
    )
    assert "--moe-a2a-backend=none" in opt_in.command
    assert "--moe-a2a-backend=sircl" not in opt_in.command
    mount_targets = {m.target: m for m in opt_in.mounts}
    assert mount_targets[engine_adapter.stock_image.ep_library_target("0.6.0")].read_only is True
    adapter_mount = mount_targets[engine_adapter.stock_image.SGLANG_EP_ADAPTER_TARGET]
    assert adapter_mount.source == "/usr/lib/sparkring/integrations/sglang/libsircl_ep"
    assert adapter_mount.read_only is True

    # Opt-in via extra_env SIRCL_EP_ALL2ALL=1 also wires mounts and preserves custom SIRCL_EP_LIB override.
    custom_lib = "/opt/custom/libsircl_ep.so"
    env_opt_in = adapter.build_container_spec(
        img, found, ["--ep-size", "4"],
        name="sr-sglang-sircl-env", reference=SGLANG_REFERENCE, rank=0, row=rows[0],
        master=rows[0]["fabric_ip"], size=4, routes=routes[0], host_library=LIBRARY,
        version="0.6.0", model_path="/srv/models/m", directory="/var/lib/sparkring/stock/sr-sglang-sircl-env",
        extra_env={"SIRCL_EP_ALL2ALL": "1", "SIRCL_EP_LIB": custom_lib},
    )
    assert env_opt_in.environment["LIBSIRCL_P2P_CHANNELS"] == "on"
    assert env_opt_in.environment["SIRCL_EP_ALL2ALL"] == "1"
    assert env_opt_in.environment["SIRCL_EP_LIB"] == custom_lib
    assert env_opt_in.environment["PYTHONPATH"].split(":")[:2] == [
        engine_adapter.stock_image.SGLANG_EP_BOOTSTRAP_PYTHONPATH,
        engine_adapter.stock_image.SGLANG_EP_PYTHONPATH,
    ]

