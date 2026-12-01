"""``sparkring install --image REF --transport libsircl --plan``; SSH to the Sparks simulated.

Each simulated Spark answers ``docker image inspect``, ``sha256sum`` of the
host library and the two runs of the stock-image probe.
"""
import copy
import json
from pathlib import Path

import pytest
import yaml

from runtime.common import fabric_document, installer
from runtime.common.test_stock_image import (
    FUNCTIONS, LIBRARY, REFERENCE, SGLANG_REFERENCE, TARGET, binding, facts, image, sglang_binding, sglang_facts,
)
from runtime.host import controller, fabric, install_workflow as flow, relays
from runtime.host.test_install_workflow import machine, sparks  # noqa: F401  (pytest fixtures)
from scripts import sparkring

MARKER = {"binary": relays.MARKER_BINARY, "sha256": "ab" * 32}


class Sparks:
    """``discovery.ssh`` of Sparks that hold the stock image and the host library."""

    def __init__(self):
        self.images, self.facts, self.binding, self.digests, self.calls = {}, {}, {}, {}, []

    def __call__(self, host, argv, *, data=None, **options):
        self.calls.append((host, list(argv), data is not None))
        if argv[:5] == ["sudo", "-n", "docker", "image", "inspect"]:
            return json.dumps([self.images.get(host, image())])
        if argv[0] == "sha256sum":
            return f"{self.digests.get(host, 'b' * 64)}  {argv[1]}\n"
        assert argv[:4] == ["sudo", "-n", "docker", "run"] and "--network" in argv and "--read-only" in argv
        assert data is not None and "--pull" in argv and argv[argv.index("--pull") + 1] == "never"
        if "--binding" in argv:
            host_facts = self.facts.get(host, facts())
            expected_key = "SGLANG_NCCL_SO_PATH" if host_facts.get("sglang") else "VLLM_NCCL_SO_PATH"
            environment = dict(item.split("=", 1) for item in argv[argv.index("--entrypoint") - 1::-1]
                               if "=" in item and item.startswith(("VLLM_NCCL_SO_PATH=", "SGLANG_NCCL_SO_PATH=",
                                                                   "LD_PRELOAD=")))
            assert environment == {expected_key: TARGET, "LD_PRELOAD": TARGET}
            default_binding = sglang_binding() if host_facts.get("sglang") else binding()
            return "STOCK-IMAGE-PROBE " + json.dumps(self.binding.get(host, default_binding)) + "\n"
        return "STOCK-IMAGE-PROBE " + json.dumps(self.facts.get(host, facts())) + "\n"


@pytest.fixture
def stock(machine, monkeypatch):  # noqa: F811
    """The machine's cluster with its fabric document recorded and simulated Sparks."""
    cluster = installer.read(controller.STATE / "cluster.json")
    document, _ = fabric.prepare(cluster["plan"], cluster="test", marker=MARKER)
    (controller.STATE / "fabric.json").write_text(fabric_document.encoded(document))
    value = Sparks()
    monkeypatch.setattr(flow.discovery, "ssh", value)
    return value, document


def plan(*extra, arguments=("--served-model-name", "m")):
    return sparkring.main(["install", "--image", REFERENCE, "--transport", "libsircl", "--libsircl-library", LIBRARY,
                           "--model-path", "/srv/models/m", "--json", *extra, "--", *arguments])


def test_a_plan_checks_every_spark_and_writes_each_ranks_compose_file(stock, capsys):
    value, document = stock
    assert plan("--plan") == 0
    out = capsys.readouterr()
    result = json.loads(out.out)
    assert result["state"] == "planned" and result["status"] == "research-only"
    assert result["group"]["name"] == "pair" and result["positions"] == [0, 1]
    assert result["image"] == {"reference": REFERENCE, "id": image()["Id"]}
    assert result["library"] == {"path": LIBRARY, "sha256": "b" * 64}
    directory = Path(result["directory"]["node_a"])
    assert result["files"] == ["compose.rank0.yaml", "compose.rank1.yaml"]
    for rank in (0, 1):
        service = yaml.safe_load((directory / f"compose.rank{rank}.yaml").read_text())["services"]["model"]
        assert service["environment"]["LIBSIRCL_POSITION"] == str(rank)
        assert service["environment"]["VLLM_NCCL_SO_PATH"] == service["environment"]["LD_PRELOAD"] == TARGET
        assert "--served-model-name" in service["command"]
    assert json.loads((directory / "plan.json").read_text())["name"] == result["name"]
    # Two probes per Spark: the facts, then the binding; never a pull.
    probes = [call for call in value.calls if call[1][:4] == ["sudo", "-n", "docker", "run"]]
    assert len(probes) == 4 and all(call[2] for call in probes)
    assert not any("pull" == word for call in value.calls for word in call[1])
    assert "Stock image " + REFERENCE in out.err and "Start every rank:" in out.err
    assert result["commands"]["start"][0].endswith("compose.rank0.yaml up -d'")


@pytest.mark.parametrize("extra, field, message", [
    ((), "plan", "plans only: add --plan"),
    (("--plan", "--profile", "qwen38-flash-next-tp2"), "profile", "takes no --profile"),
])
def test_requests_the_option_does_not_plan_are_refused_before_any_spark_is_asked(stock, capsys, extra, field, message):
    value, _ = stock
    assert plan(*extra) == 3
    refused = json.loads(capsys.readouterr().out)
    assert refused["field"] == field and message in refused["message"] and not value.calls


def test_a_stock_image_without_the_libsircl_transport_is_refused(stock, capsys):
    assert sparkring.main(["install", "--image", REFERENCE, "--plan", "--json", "--libsircl-library", LIBRARY,
                           "--model-path", "/srv/models/m"]) == 3
    assert "runs only with --transport libsircl" in json.loads(capsys.readouterr().out)["message"]


def test_a_spark_whose_image_libsircl_cannot_run_on_is_refused_with_each_reason(stock, capsys):
    value, _ = stock
    hosts = [host["host"] for host in installer.read(controller.STATE / "cluster.json")["plan"]["spec"]["hosts"]]
    value.facts[hosts[1]] = facts(**{"torch.nccl": "static", "library.fail_stop": False})
    assert plan("--plan") == 3
    refused = json.loads(capsys.readouterr().out)
    assert refused["field"] == "image"
    problems = refused["details"]["problems"][f"rank 1 ({hosts[1]})"]
    assert any("torch NCCL is static" in problem for problem in problems)
    assert any("no fail-stop mode" in problem for problem in problems)


def test_a_torch_that_bound_another_nccl_and_differing_bytes_across_sparks_are_refused(stock, capsys):
    value, _ = stock
    hosts = [host["host"] for host in installer.read(controller.STATE / "cluster.json")["plan"]["spec"]["hosts"]]
    value.binding[hosts[0]] = binding(torch_runtime_nccl_version=22907)
    value.digests[hosts[1]] = "c" * 64
    assert plan("--plan") == 3
    problems = json.loads(capsys.readouterr().out)["details"]["problems"]
    assert "torch's runtime ncclGetVersion reports 22907" in problems[f"rank 0 ({hosts[0]})"][0]
    assert problems["library"] == [f"the Sparks hold different bytes at {LIBRARY}"]


def test_arguments_after_double_dash_need_a_stock_image(machine, capsys):  # noqa: F811
    with pytest.raises(SystemExit):
        sparkring.main(["install", "--profile", "qwen38-flash-next-tp2", "--plan", "--", "--enforce-eager"])
    assert "use them with --image REF" in capsys.readouterr().err


def test_the_fixture_functions_are_twenty_distinct_names():
    # The 20 names of PyNccl's NCCLLibrary in Local Inference Lab's integration/karmic-kraken-beta at 57a80980bb.
    assert len(FUNCTIONS) == 20 and len(set(FUNCTIONS)) == 20
    assert copy.deepcopy(facts())["vllm"]["pynccl_functions"] == FUNCTIONS


def test_a_stock_image_plan_with_ring_only_runs_without_a_relay_table(stock, capsys):
    value, document = stock
    no_relay = copy.deepcopy(document)
    no_relay["transports"] = [name for name in no_relay["transports"] if name != "sircl"]
    (controller.STATE / "fabric.json").write_text(fabric_document.encoded(no_relay))
    assert sparkring.main(["install", "--image", REFERENCE, "--transport", "libsircl", "--ring-only",
                           "--libsircl-library", LIBRARY, "--model-path", "/srv/models/m", "--plan", "--json"]) == 0
    out = capsys.readouterr()
    result = json.loads(out.out)
    assert result["state"] == "planned" and result["group"]["ring_only"] is True
    assert result["group"]["max_relays"] == 0 and result["planner"]["ring_only"] is True
    directory = Path(result["directory"]["node_a"])
    for rank in (0, 1):
        service = yaml.safe_load((directory / f"compose.rank{rank}.yaml").read_text())["services"]["model"]
        assert service["environment"]["LIBSIRCL_RING_ONLY"] == "1"
        assert service["environment"]["LIBSIRCL_RING_WINDOW"] == "0"
        assert "LIBSIRCL_FORWARD_WINDOWS" not in service["environment"]
    assert "no relays (ring-only)" in out.err


def test_ring_only_requires_transport_libsircl(machine, capsys):  # noqa: F811
    with pytest.raises(SystemExit):
        sparkring.main(["install", "--image", REFERENCE, "--ring-only", "--plan", "--libsircl-library", LIBRARY,
                        "--model-path", "/srv/models/m"])
    assert "--ring-only applies only with --transport libsircl" in capsys.readouterr().err


def test_an_sglang_stock_image_plan_writes_launch_server_compose_files(stock, capsys):
    value, _ = stock
    wheel_nccl = "/opt/sglang/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2"
    hosts = [host["host"] for host in installer.read(controller.STATE / "cluster.json")["plan"]["spec"]["hosts"]]
    for host in hosts:
        value.facts[host] = sglang_facts(**{"torch.nccl_libraries": [wheel_nccl]})
    assert sparkring.main(["install", "--image", SGLANG_REFERENCE, "--transport", "libsircl",
                           "--libsircl-library", LIBRARY, "--model-path", "/srv/models/m", "--plan", "--json",
                           "--", "--context-length", "32768"]) == 0
    out = capsys.readouterr()
    result = json.loads(out.out)
    assert result["state"] == "planned" and result["framework"] == "sglang"
    assert all(row["framework"] == "sglang" and row["sglang"] == "0.5.6"
               and row["torch_runtime_nccl"] == 22705 for row in result["preflight"])
    binding_calls = [argv for _, argv, _ in value.calls if "--binding" in argv]
    assert len(binding_calls) == 2
    assert all(f"type=bind,src={LIBRARY},dst={wheel_nccl},readonly" in argv for argv in binding_calls)
    directory = Path(result["directory"]["node_a"])
    for rank in (0, 1):
        service = yaml.safe_load((directory / f"compose.rank{rank}.yaml").read_text())["services"]["model"]
        assert service["environment"]["SGLANG_NCCL_SO_PATH"] == service["environment"]["LD_PRELOAD"] == TARGET
        assert "VLLM_NCCL_SO_PATH" not in service["environment"]
        assert service["command"][:5] == ["python3", "-m", "sglang.launch_server", "--model-path", "/model"]
        assert "--context-length" in service["command"]
        volumes = {v["target"]: (v["source"], v["read_only"]) for v in service["volumes"]}
        assert volumes[wheel_nccl] == (LIBRARY, True)
    assert "SGLang's PyNccl and torch's ProcessGroupNCCL" in out.err
    assert "Off: SGLang's custom all-reduce, so PyNccl carries the device collectives;" in out.err
    assert "vLLM" not in out.err


def test_engine_generic_plan_and_execute_through_engine_adapter(stock, capsys, monkeypatch):
    value, _ = stock
    wheel_nccl = "/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2"
    hosts = [host["host"] for host in installer.read(controller.STATE / "cluster.json")["plan"]["spec"]["hosts"]]
    generic_found = facts(**{"torch.nccl_libraries": [wheel_nccl]})
    generic_found["vllm"] = None
    generic_found["sglang"] = None
    generic_bind = {"global_provider": TARGET, "torch_provider": TARGET, "torch_runtime_nccl_version": 22705,
                    "torch_nccl_version": [2, 27, 5], "mapped": [TARGET]}

    ssh_calls = []

    def generic_ssh(host, argv, *, data=None, **options):
        ssh_calls.append((host, list(argv), data))
        if argv[:5] == ["sudo", "-n", "docker", "image", "inspect"]:
            return json.dumps([image(entrypoint=())])
        if argv[0] == "sha256sum":
            return f"{'b' * 64}  {argv[1]}\n"
        if argv[:4] == ["sudo", "-n", "docker", "run"]:
            if "--binding" in argv:
                assert not any(a.startswith(("VLLM_NCCL_SO_PATH=", "SGLANG_NCCL_SO_PATH=")) for a in argv)
                return "STOCK-IMAGE-PROBE " + json.dumps(generic_bind) + "\n"
            return "STOCK-IMAGE-PROBE " + json.dumps(generic_found) + "\n"
        if argv[:2] == ["sh", "-c"] and "inspect" in argv[2]:
            return ""
        return "ok\n"

    monkeypatch.setattr(flow.discovery, "ssh", generic_ssh)
    user_cmd = ["python3", "-m", "exllamav3.server", "--model", "/model", "--tp", "2"]

    # 1. --plan with --engine generic (no --model-path required) writes lock + compose with zero vLLM/SGLang flags.
    assert sparkring.main([
        "install", "--image", REFERENCE, "--transport", "libsircl", "--engine", "generic",
        "--libsircl-library", LIBRARY, "--plan", "--json", "--", *user_cmd,
    ]) == 0
    out = capsys.readouterr()
    planned = json.loads(out.out)
    assert planned["state"] == "planned" and planned["engine"] == "generic"
    assert planned["api_url"] is None and planned["health_probe"] == {"mode": "process", "endpoints": []}
    assert planned["dashboard_summary"]["engine"] == "generic"
    directory = Path(planned["directory"]["node_a"])
    lock = installer.read(directory / "deployment.lock.json")
    assert lock["engine"] == "generic"
    service0 = yaml.safe_load((directory / "compose.rank0.yaml").read_text())["services"]["model"]
    assert service0["command"] == user_cmd
    assert service0["environment"]["LD_PRELOAD"] == TARGET
    assert not any(k.startswith(("VLLM_", "SGLANG_")) for k in service0["environment"])

    # 2. --yes execution with --engine generic and --health-url distributes compose & starts workers before rank 0.
    ssh_calls.clear()
    assert sparkring.main([
        "install", "--image", REFERENCE, "--transport", "libsircl", "--engine", "generic",
        "--health-url", "http://192.0.2.20:9090/healthz",
        "--libsircl-library", LIBRARY, "--yes", "--json", "--", *user_cmd,
    ]) == 0
    executed = json.loads(capsys.readouterr().out)
    assert executed["state"] == "complete" and executed["engine"] == "generic"
    assert executed["health_url"] == "http://192.0.2.20:9090/healthz"
    assert executed["health_probe"] == {"mode": "http", "endpoints": ["http://192.0.2.20:9090/healthz"]}
    up_calls = [(h, argv) for h, argv, _ in ssh_calls if argv[:4] == ["sudo", "-n", "docker", "compose"] and "up" in argv]
    assert [h for h, _ in up_calls] == [hosts[1], hosts[0]]
    assert json.loads((Path(executed["directory"]["node_a"]) / "state.json").read_text())["complete"] is True


def test_engine_sglang_execute_runs_memory_settle_and_refuses_bad_parallelism(stock, capsys, monkeypatch):
    hosts = [host["host"] for host in installer.read(controller.STATE / "cluster.json")["plan"]["spec"]["hosts"]]
    wheel_nccl = "/opt/sglang/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2"
    sg_facts = sglang_facts(**{"torch.nccl_libraries": [wheel_nccl]})
    ssh_calls = []

    def sg_ssh(host, argv, *, data=None, **options):
        ssh_calls.append((host, list(argv), data))
        if argv[:5] == ["sudo", "-n", "docker", "image", "inspect"]:
            return json.dumps([image()])
        if argv[0] == "sha256sum":
            return f"{'b' * 64}  {argv[1]}\n"
        if argv[:4] == ["sudo", "-n", "docker", "run"]:
            if "--binding" in argv:
                return "STOCK-IMAGE-PROBE " + json.dumps(sglang_binding()) + "\n"
            return "STOCK-IMAGE-PROBE " + json.dumps(sg_facts) + "\n"
        return "ok\n"

    monkeypatch.setattr(flow.discovery, "ssh", sg_ssh)

    # Fail-closed parallelism refusal before any mutation when --ep-size exceeds group width.
    assert sparkring.main([
        "install", "--image", SGLANG_REFERENCE, "--transport", "libsircl", "--engine", "sglang",
        "--libsircl-library", LIBRARY, "--model-path", "/srv/models/m", "--yes", "--json",
        "--", "--ep-size", "4",
    ]) == 3
    refused = json.loads(capsys.readouterr().out)
    assert refused["field"] == "image" and "expert parallelism 4" in refused["message"]
    assert not any(argv[:4] == ["sudo", "-n", "docker", "compose"] for _, argv, _ in ssh_calls)

    # Valid SGLang --engine sglang --yes executes settle_memory + compose up workers then rank 0.
    settled = []
    monkeypatch.setattr(flow, "settle_memory", lambda directory, **kw: settled.append(Path(directory)) or [])
    ssh_calls.clear()
    assert sparkring.main([
        "install", "--image", SGLANG_REFERENCE, "--transport", "libsircl", "--engine", "sglang",
        "--libsircl-library", LIBRARY, "--model-path", "/srv/models/m", "--yes", "--json",
        "--", "--mem-fraction-static", "0.85",
    ]) == 0
    done = json.loads(capsys.readouterr().out)
    assert done["state"] == "complete" and done["engine"] == "sglang"
    assert len(settled) == 1
    up_calls = [(h, argv) for h, argv, _ in ssh_calls if argv[:4] == ["sudo", "-n", "docker", "compose"] and "up" in argv]
    assert [h for h, _ in up_calls] == [hosts[1], hosts[0]]


def test_sglang_stock_plan_supports_pp_dp_and_dp_attention_end_to_end(stock, capsys):
    value, _ = stock
    hosts = [host["host"] for host in installer.read(controller.STATE / "cluster.json")["plan"]["spec"]["hosts"]]
    for host in hosts:
        value.facts[host] = sglang_facts()

    # 2-Spark pair with --pp-size 2 -> --tp-size 1 --pp-size 2, no LIBSIRCL_P2P_CHANNELS (2-rank native P2P).
    assert sparkring.main([
        "install", "--image", SGLANG_REFERENCE, "--transport", "libsircl", "--engine", "sglang",
        "--libsircl-library", LIBRARY, "--model-path", "/srv/models/m", "--plan", "--json",
        "--", "--pp-size", "2",
    ]) == 0
    pp_res = json.loads(capsys.readouterr().out)
    pp_dir = Path(pp_res["directory"]["node_a"])
    pp_svc = yaml.safe_load((pp_dir / "compose.rank0.yaml").read_text())["services"]["model"]
    assert pp_svc["command"][pp_svc["command"].index("--tp-size") + 1] == "1"
    assert pp_svc["command"][pp_svc["command"].index("--pp-size") + 1] == "2"
    assert "LIBSIRCL_P2P_CHANNELS" not in pp_svc["environment"]

    # 2-Spark pair with --dp-size 2 --enable-dp-attention -> --tp-size 2 --dp-size 2 --enable-dp-attention.
    assert sparkring.main([
        "install", "--image", SGLANG_REFERENCE, "--transport", "libsircl", "--engine", "sglang",
        "--libsircl-library", LIBRARY, "--model-path", "/srv/models/m", "--plan", "--json",
        "--", "--dp-size", "2", "--enable-dp-attention",
    ]) == 0
    dpa_res = json.loads(capsys.readouterr().out)
    dpa_svc = yaml.safe_load((Path(dpa_res["directory"]["node_a"]) / "compose.rank0.yaml").read_text())["services"]["model"]
    assert dpa_svc["command"][dpa_svc["command"].index("--tp-size") + 1] == "2"
    assert dpa_svc["command"][dpa_svc["command"].index("--dp-size") + 1] == "2"
    assert "--enable-dp-attention" in dpa_svc["command"]

    # Refuses --enable-dp-attention without --dp-size > 1 before writing any plan.
    assert sparkring.main([
        "install", "--image", SGLANG_REFERENCE, "--transport", "libsircl", "--engine", "sglang",
        "--libsircl-library", LIBRARY, "--model-path", "/srv/models/m", "--plan", "--json",
        "--", "--enable-dp-attention",
    ]) == 3
    refused = json.loads(capsys.readouterr().out)
    assert "--enable-dp-attention requires --dp-size > 1" in refused["message"]

