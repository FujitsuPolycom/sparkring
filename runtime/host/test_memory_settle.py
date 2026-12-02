"""The page-cache drop and memory settle before a deployment starts; offline."""
import threading
from types import SimpleNamespace

import pytest

from runtime.host import install_workflow, memory_settle

# Taken before the host tests' fixture replaces it (runtime/host/conftest.py).
REAL_SETTLE_MEMORY = install_workflow.settle_memory

GIB = 2 ** 20  # KiB


class Sparks:
    """Spark hosts whose MemAvailable readings follow a list per host; the last reading repeats."""

    def __init__(self, readings, total=121 * GIB):
        self.readings = {host: list(values) for host, values in readings.items()}
        self.total, self.calls, self.lock = total, [], threading.Lock()

    def run(self, host, argv):
        with self.lock:
            self.calls.append((host, argv))
        if argv == memory_settle.DROP_CACHES:
            return ""
        assert argv == memory_settle.MEMINFO
        values = self.readings[host]
        available = values.pop(0) if len(values) > 1 else values[0]
        return f"{self.total}\n{available}\n"


def clock():
    state = {"now": 0.0}

    def sleep(seconds):
        state["now"] += seconds
    return sleep, lambda: state["now"]


def test_the_requested_memory_comes_from_the_vllm_command():
    assert memory_settle.requested(["serve", "/m", "--gpu-memory-utilization", "0.91",
                                    "--kv-cache-memory-bytes=46170898432"]) == (0.91, 46170898432)
    assert memory_settle.requested(["serve", "/m"]) == (None, None)


def test_caches_drop_once_per_spark_and_the_start_waits_for_settled_memory():
    sparks = Sparks({"operator@192.0.2.10": [60 * GIB, 100 * GIB, 115 * GIB, 115 * GIB],
                     "operator@192.0.2.11": [116 * GIB]})
    sleep, now = clock()
    said = []
    rows = memory_settle.settle(["operator@192.0.2.10", "operator@192.0.2.11", "operator@192.0.2.10"], 0.91,
                                run=sparks.run, sleep=sleep, now=now, say=said.append)
    drops = [host for host, argv in sparks.calls if argv == memory_settle.DROP_CACHES]
    assert sorted(drops) == ["operator@192.0.2.10", "operator@192.0.2.11"]
    assert all(argv == memory_settle.DROP_CACHES for _, argv in sparks.calls[:2])
    assert [row["available_gib"] for row in rows] == [115.0, 116.0] and all(row["settled"] for row in rows)
    assert rows[0]["asks_gib"] == round(0.91 * 121, 2) and now() == 15
    assert said == ["Memory before the start (settled; vLLM asks for 0.91 of the total): operator@192.0.2.10 "
                    "115.00 GiB available, operator@192.0.2.11 116.00 GiB available."]


def test_a_spark_below_vllms_share_refuses_the_start_with_its_numbers():
    sparks = Sparks({"operator@192.0.2.10": [116 * GIB], "operator@192.0.2.11": [80 * GIB]})
    sleep, now = clock()
    with pytest.raises(memory_settle.MemoryShort) as refused:
        memory_settle.settle(["operator@192.0.2.10", "operator@192.0.2.11"], 0.91, run=sparks.run, sleep=sleep,
                             now=now, say=lambda line: None)
    assert str(refused.value).startswith("Not starting: available memory after dropping caches is below")
    assert "operator@192.0.2.11 (80.00 of 121.00 GiB available, vLLM asks 110.11 GiB)" in str(refused.value)
    assert "192.0.2.10 (" not in str(refused.value)
    # Without a utilization the caches still drop and nothing is refused.
    rows = memory_settle.settle(["operator@192.0.2.11"], None, run=Sparks({"operator@192.0.2.11": [80 * GIB]}).run,
                                sleep=sleep, now=now, say=lambda line: None)
    assert rows[0]["asks_gib"] is None


def connector_command(slot_bytes, *, slots=2, capture=True, restore=True, budget=268435456):
    import json
    extra = {"spark_cache_async_page_capture": capture, "spark_cache_async_page_capture_slot_bytes": slot_bytes,
             "spark_cache_async_page_capture_slot_count": slots, "spark_cache_cuda_restore": restore,
             "spark_cache_cuda_placement_arena_bytes": 67108864,
             "spark_cache_cuda_restore_arena_budget_bytes": budget}
    return ["serve", "/m", "--gpu-memory-utilization", "0.87", "--kv-transfer-config",
            json.dumps({"kv_connector": "SparkContextCacheConnector", "kv_connector_extra_config": extra})]


def test_sparkcache_pinned_memory_is_its_capture_slots_and_restore_arenas():
    assert memory_settle.pinned_bytes(connector_command(8 << 30)) == 16 * 2 ** 30 + 268435456
    assert memory_settle.pinned_bytes(connector_command(512 << 20, slots=3)) == 1536 * 2 ** 20 + 268435456
    assert memory_settle.pinned_bytes(connector_command(8 << 30, capture=False, restore=False)) == 0
    # Without a restore budget, one lane's two placement arenas.
    assert memory_settle.pinned_bytes(connector_command(512 << 20, budget=None)) == (1024 + 128) * 2 ** 20
    assert memory_settle.pinned_bytes(["serve", "/m", "--gpu-memory-utilization", "0.87"]) == 0
    flag, value = connector_command(512 << 20)[-2:]
    assert memory_settle.pinned_bytes(["serve", f"{flag}={value}"]) == 1024 * 2 ** 20 + 268435456


def test_a_share_and_pinned_memory_above_the_total_less_the_headroom_refuse_the_start_before_waiting():
    total = 121.69
    sparks = Sparks({"operator@192.0.2.10": [116 * GIB], "operator@192.0.2.11": [116 * GIB]},
                    total=round(total * GIB))
    sleep, now = clock()
    eight = memory_settle.pinned_bytes(connector_command(8 << 30))
    with pytest.raises(memory_settle.MemoryShort) as refused:
        memory_settle.settle(["operator@192.0.2.10", "operator@192.0.2.11"], 0.87, run=sparks.run,
                             pinned_bytes=eight, sleep=sleep, now=now, say=lambda line: None)
    text = str(refused.value)
    assert text.startswith("Not starting: the model's memory does not fit on operator@192.0.2.10 (vLLM's share "
                           "0.87 of 121.69 GiB is 105.87 GiB, SparkCache pins 16.25 GiB, together 122.12 GiB, "
                           "above 115.69 GiB: the total less 6 GiB for the system), operator@192.0.2.11 (")
    assert "spark_cache_async_page_capture_slot_bytes" in text and now() == 0
    # The same share with two 512 MiB slots fits and settles as before.
    rows = memory_settle.settle(["operator@192.0.2.10"], 0.87, run=sparks.run,
                                pinned_bytes=memory_settle.pinned_bytes(connector_command(512 << 20)),
                                sleep=sleep, now=now, say=lambda line: None)
    assert rows[0]["settled"]
    # Without a utilization there is no share to add to.
    assert memory_settle.budget_problem([("operator@192.0.2.10", round(total * GIB))], None, eight) is None


def test_every_installer_profile_fits_a_gb10_with_its_sparkcache_pinned_memory():
    # GB10 Sparks report 121.69 GiB MemTotal (0.87 of it is the 105.87 GiB the memory settle prints).
    from runtime.common import installer, profiles, toolchain_profiles
    total = round(121.69 * GIB)
    for profile in sorted(installer.INSTALLABLE):
        metadata, _ = profiles.load(profile)
        command = toolchain_profiles.read(profiles.ROOT / metadata["configuration"]["path"])["vllm_args"]
        utilization, _ = memory_settle.requested(command)
        problem = memory_settle.budget_problem([("gb10", total)], utilization, memory_settle.pinned_bytes(command))
        assert problem is None, (profile, problem)


def test_memory_that_does_not_settle_is_read_until_the_deadline():
    sparks = Sparks({"operator@192.0.2.10": [100 * GIB + step * 512 * 1024 for step in range(100)]})
    sleep, now = clock()
    said = []
    rows = memory_settle.settle(["operator@192.0.2.10"], 0.5, run=sparks.run, sleep=sleep, now=now, say=said.append)
    assert not rows[0]["settled"] and memory_settle.SETTLE_SECONDS < now() <= memory_settle.SETTLE_SECONDS + 10
    assert said[0].startswith("Memory before the start (not settled after 180 s; vLLM asks for 0.5 of the total)")


def test_the_installation_reads_vllms_share_from_rank_0s_container(monkeypatch, tmp_path):
    from runtime.common import installer
    lock = {"backend": "compose", "site": {"name": "pair-a", "ranks": [{"rank": 0, "host": "operator@192.0.2.10"},
                                                                       {"rank": 1, "host": "operator@192.0.2.11"}]}}
    monkeypatch.setattr(installer, "load", lambda directory: lock)
    monkeypatch.setattr(installer, "specifications", lambda value, only_rank=None: [
        SimpleNamespace(command=("serve", "/models/target", "--gpu-memory-utilization", "0.85"))])
    seen = {}

    def settle(hosts, utilization, **kwargs):
        seen.update(hosts=hosts, utilization=utilization, pinned=kwargs.get("pinned_bytes"))
        return []
    monkeypatch.setattr(memory_settle, "settle", settle)
    REAL_SETTLE_MEMORY(tmp_path, run=lambda host, argv: "")
    assert seen == {"hosts": ["operator@192.0.2.10", "operator@192.0.2.11"], "utilization": 0.85, "pinned": 0}
    # A SparkCache connector's slots and arenas count beside the share.
    monkeypatch.setattr(installer, "specifications", lambda value, only_rank=None: [
        SimpleNamespace(command=tuple(connector_command(512 << 20)))])
    REAL_SETTLE_MEMORY(tmp_path, run=lambda host, argv: "")
    assert (seen["utilization"], seen["pinned"]) == (0.87, 1024 * 2 ** 20 + 268435456)
    lock["backend"] = "glm-managed"
    REAL_SETTLE_MEMORY(tmp_path, run=lambda host, argv: "")
    assert seen["utilization"] is None


def test_a_repeated_installation_leaves_out_the_sparks_where_its_model_already_runs(monkeypatch, tmp_path):
    from runtime.common import installer
    lock = {"backend": "compose", "site": {"name": "pair-a", "ranks": [{"rank": 0, "host": "operator@192.0.2.10"},
                                                                       {"rank": 1, "host": "operator@192.0.2.11"}]}}
    monkeypatch.setattr(installer, "load", lambda directory: lock)
    monkeypatch.setattr(installer, "specifications", lambda value, only_rank=None: [
        SimpleNamespace(command=("serve", "/models/target", "--gpu-memory-utilization", "0.85"))])
    seen = {}

    def settle(hosts, utilization, **kwargs):
        seen["hosts"] = hosts
        return [{"host": host} for host in hosts]
    monkeypatch.setattr(memory_settle, "settle", settle)
    running = {"operator@192.0.2.10"}
    asked = []

    def run(host, argv):
        asked.append((host, argv[-1]))
        return "true\n" if host in running else ""
    # Rank 0's container of this deployment runs, rank 1's does not: only rank 1's Spark settles.
    assert REAL_SETTLE_MEMORY(tmp_path, run=run, say=lambda line: None) == [{"host": "operator@192.0.2.11"}]
    assert seen["hosts"] == ["operator@192.0.2.11"]
    assert "inspect --format '{{.State.Running}}' sr-pair-a-r0" in asked[0][1]
    # Running on every Spark (the same installation repeated while it serves): nothing settles or refuses.
    running.add("operator@192.0.2.11")
    seen.clear()
    said = []
    assert REAL_SETTLE_MEMORY(tmp_path, run=run, say=said.append) == []
    assert seen == {} and said == ["Memory settle skipped: this deployment's model already runs on every Spark."]


def test_sglang_memory_settle_reads_mem_fraction_static_and_refuses_short_sparks():
    cmd = ["python3", "-m", "sglang.launch_server", "--model-path", "/model", "--mem-fraction-static", "0.85"]
    assert memory_settle.requested(cmd) == (0.85, None)
    assert memory_settle.pinned_bytes(cmd) == 0

    sparks = Sparks({"operator@192.0.2.10": [116 * GIB], "operator@192.0.2.11": [80 * GIB]})
    sleep, now = clock()
    said = []
    with pytest.raises(memory_settle.MemoryShort) as refused:
        memory_settle.settle(["operator@192.0.2.10", "operator@192.0.2.11"], 0.85, run=sparks.run, sleep=sleep,
                             now=now, say=said.append, engine="sglang")
    assert "SGLang asks for 0.85 of the total" in said[0]
    assert "SGLang" in str(refused.value) and "--mem-fraction-static" in str(refused.value)
    assert "vLLM" not in str(refused.value)

    over = memory_settle.budget_problem([("gb10", round(121.69 * GIB))], 0.98, 0, engine="sglang")
    assert over is not None and "SGLang's share" in over and "--mem-fraction-static" in over


def test_generic_container_settles_without_crashing_on_missing_vllm_flags(monkeypatch, tmp_path):
    from runtime.common import installer
    cmd = ["python3", "-m", "exllamav3.server", "--model", "/model", "--tp", "2"]
    assert memory_settle.requested(cmd, engine="generic") == (None, None)
    assert memory_settle.pinned_bytes(cmd, engine="generic") == 0

    calls = []
    said = []
    rows = memory_settle.settle(
        ["operator@192.0.2.10", "operator@192.0.2.11"], None,
        run=lambda host, argv: calls.append((host, argv)) or "",
        say=said.append, engine="generic",
    )
    assert rows == [] and calls == []
    assert any("Memory settle skipped" in line for line in said)

    # End-to-end through install_workflow.settle_memory for SGLang and generic locks.
    sglang_lock = {"backend": "compose", "engine": "sglang",
                   "site": {"name": "sg-pair", "ranks": [{"rank": 0, "host": "operator@192.0.2.10"}]}}
    monkeypatch.setattr(installer, "load", lambda directory: sglang_lock)
    monkeypatch.setattr(installer, "specifications", lambda value, only_rank=None: [
        SimpleNamespace(command=("python3", "-m", "sglang.launch_server", "--mem-fraction-static=0.82"),
                        environment={"SGLANG_NCCL_SO_PATH": "/opt/sparkring/libsircl/lib/libsircl.so.0.6.0"})])
    seen = {}

    def fake_settle(hosts, utilization, **kwargs):
        seen.update(hosts=hosts, utilization=utilization, contract=kwargs.get("contract"))
        return []
    monkeypatch.setattr(memory_settle, "settle", fake_settle)
    REAL_SETTLE_MEMORY(tmp_path, run=lambda host, argv: "")
    assert seen["utilization"] == 0.82 and seen["contract"].engine == "sglang"

    generic_lock = {"backend": "compose", "engine": "generic",
                    "site": {"name": "gen-pair", "ranks": [{"rank": 0, "host": "operator@192.0.2.10"}]}}
    monkeypatch.setattr(installer, "load", lambda directory: generic_lock)
    monkeypatch.setattr(installer, "specifications", lambda value, only_rank=None: [
        SimpleNamespace(command=tuple(cmd), environment={})])
    REAL_SETTLE_MEMORY(tmp_path, run=lambda host, argv: "")
    assert seen["utilization"] is None and seen["contract"].engine == "generic" and not seen["contract"].drop_caches


def test_contract_with_drop_caches_false_and_enforce_utilization_true_skips_cache_drop():
    from runtime.common.engine_adapter import MemorySettleContract

    contract = MemorySettleContract(
        engine="custom",
        display_name="CustomEngine",
        drop_caches=False,
        enforce_utilization=True,
        utilization_flags=("--mem-fraction",),
        supports_sparkcache=False,
        requested_utilization=0.85,
    )
    sparks = Sparks({"operator@192.0.2.10": [115 * GIB], "operator@192.0.2.11": [116 * GIB]})
    sleep, now = clock()
    said = []
    rows = memory_settle.settle(
        ["operator@192.0.2.10", "operator@192.0.2.11"], 0.85,
        run=sparks.run, sleep=sleep, now=now, say=said.append, contract=contract,
    )
    assert all(argv != memory_settle.DROP_CACHES for _, argv in sparks.calls)
    assert any(argv == memory_settle.MEMINFO for _, argv in sparks.calls)
    assert [row["available_gib"] for row in rows] == [115.0, 116.0] and all(row["settled"] for row in rows)

    # Utilization enforcement still refuses a Spark below the requested share, without claiming caches dropped.
    short_sparks = Sparks({"operator@192.0.2.10": [115 * GIB], "operator@192.0.2.11": [80 * GIB]})
    sleep2, now2 = clock()
    with pytest.raises(memory_settle.MemoryShort) as refused:
        memory_settle.settle(
            ["operator@192.0.2.10", "operator@192.0.2.11"], 0.85,
            run=short_sparks.run, sleep=sleep2, now=now2, say=lambda line: None, contract=contract,
        )
    assert all(argv != memory_settle.DROP_CACHES for _, argv in short_sparks.calls)
    assert "after dropping caches" not in str(refused.value)
    assert "CustomEngine" in str(refused.value) and "--mem-fraction" in str(refused.value)


def test_settle_drops_caches_and_reads_meminfo_concurrently_preserving_host_order():
    hosts = ["operator@192.0.2.10", "operator@192.0.2.11", "operator@192.0.2.12", "operator@192.0.2.13"]
    avail = {host: (112 + index) * GIB for index, host in enumerate(hosts)}
    drop_barrier = threading.Barrier(len(hosts), timeout=5)
    meminfo_barriers = [threading.Barrier(len(hosts), timeout=5), threading.Barrier(len(hosts), timeout=5)]
    round_of = {host: 0 for host in hosts}
    # Force later hosts to finish before earlier hosts on the final reading to prove deterministic output order.
    finished = {host: threading.Event() for host in hosts}
    completion_order = []
    lock = threading.Lock()

    def run(host, argv):
        if argv == memory_settle.DROP_CACHES:
            drop_barrier.wait()
            return ""
        assert argv == memory_settle.MEMINFO
        step = round_of[host]
        round_of[host] += 1
        meminfo_barriers[step].wait()
        if step == 1:
            index = hosts.index(host)
            if index < len(hosts) - 1:
                assert finished[hosts[index + 1]].wait(timeout=5)
            with lock:
                completion_order.append(host)
            finished[host].set()
        return f"{121 * GIB}\n{avail[host]}\n"

    sleep, now = clock()
    said = []
    rows = memory_settle.settle(hosts, 0.90, run=run, sleep=sleep, now=now, say=said.append)
    assert completion_order == list(reversed(hosts))
    assert [row["host"] for row in rows] == hosts
    assert [row["available_gib"] for row in rows] == [112.0, 113.0, 114.0, 115.0]
    assert all(row["settled"] for row in rows)
    assert said == [
        "Memory before the start (settled; vLLM asks for 0.9 of the total): "
        "operator@192.0.2.10 112.00 GiB available, operator@192.0.2.11 113.00 GiB available, "
        "operator@192.0.2.12 114.00 GiB available, operator@192.0.2.13 115.00 GiB available."
    ]


def test_settle_propagates_host_failures_deterministically_in_input_order():
    hosts = ["spark-0", "spark-1", "spark-2", "spark-3"]
    drop_barrier = threading.Barrier(len(hosts), timeout=5)
    later_failed = threading.Event()

    def failing_drop(host, argv):
        drop_barrier.wait()
        if host == "spark-3":
            later_failed.set()
            raise RuntimeError("drop_caches failed on spark-3")
        if host == "spark-1":
            assert later_failed.wait(timeout=5)
            raise RuntimeError("drop_caches failed on spark-1")
        return ""

    sleep, now = clock()
    with pytest.raises(RuntimeError, match="drop_caches failed on spark-1"):
        memory_settle.settle(hosts, 0.90, run=failing_drop, sleep=sleep, now=now, say=lambda line: None)

    meminfo_barrier = threading.Barrier(len(hosts), timeout=5)

    def failing_meminfo(host, argv):
        if argv == memory_settle.DROP_CACHES:
            return ""
        meminfo_barrier.wait()
        if host == "spark-2":
            raise RuntimeError("meminfo failed on spark-2")
        return f"{121 * GIB}\n{115 * GIB}\n"

    with pytest.raises(RuntimeError, match="meminfo failed on spark-2"):
        memory_settle.settle(hosts, 0.90, run=failing_meminfo, sleep=sleep, now=now, say=lambda line: None)

