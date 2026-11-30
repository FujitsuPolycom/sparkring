"""Lifecycle boundary regressions for root services and control-preserving setup."""
import contextlib
import copy
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
from types import SimpleNamespace

import pytest

from runtime.host import controller, topology
from runtime.host.test_appliance import configured, nodes
from scripts.deploy_network_run import _guard, _network_local


def test_control_network_modifies_original_uuid_without_bouncing_ipv6():
    found = nodes(2)
    plan = topology.build_spec(found, found[0]["node_id"], reset=True, fabric_cidr="198.18.32.0/21", preserve_control=True)
    for host in plan["network"]["hosts"]:
        commands = [c["argv"] for c in host["apply"]]
        assert any("modify" in c for c in commands)
        assert any("reapply" in c for c in commands)
        assert all("up" not in c and "down" not in c and "add" not in c for c in commands)
        assert all("ipv6.addr-gen-mode" not in c and "connection.uuid" not in c for c in commands)
        assert host["rollback"]


def network_runner(host, argv, timeout):
    is_check = "'check'" in argv[-1]
    return {"returncode": 0, "stderr": "", "stdout": '{"checked":true}' if is_check else '{"complete":true}'}


def test_reset_address_choice_survives_the_hairpin_step(tmp_path):
    found = nodes()
    found[0]["facts"]["rdma"][0]["devlink"]["parameters"]["hairpin_num_queues"]["value"] = 0
    initial = topology.build_spec(found, found[0]["node_id"], reset=True, fabric_cidr="198.18.40.0/21", preserve_control=True)
    # The first pass leaves addressing unconverged; the second converges it
    # while rank 0 still lacks the hairpin setting.
    ready = configured(initial)
    applied = copy.deepcopy(ready)
    applied[0]["facts"]["rdma"][0]["devlink"]["parameters"]["hairpin_num_queues"]["value"] = 4
    observations = iter((found, ready))
    reviews, received = [], []

    def ensure(plan, *, approved, inspect, rebuild, **options):
        received.append(plan)
        # The hairpin step re-inspects the ring and rebuilds the plan with the setup's choices.
        return rebuild(applied)

    result = controller.apply(initial, tmp_path, run=network_runner, invoke=lambda *a, **k: "{}",
                              inspect_nodes=lambda _: next(observations), approved=True, review=reviews.append,
                              ensure=ensure)
    assert len(reviews) == 1 and len(received) == 1
    assert received[0]["network"]["hosts"][0]["driver_action"] == "apply"
    assert result["spec"]["hosts"][0]["data_interfaces"][0]["address"] == "198.18.40.1/24"
    assert result["reset_requested"]


def test_hairpin_step_follows_converged_addressing_and_verification_uses_its_plan(tmp_path, monkeypatch):
    found = nodes()
    plan = topology.build_spec(found, found[0]["node_id"])
    returned, verified = {}, []

    def ensure(value, *, approved, record, **options):
        assert all(host["action"] == "none" for host in value["network"]["hosts"]) and approved is True
        record.update(state="kept")
        returned["plan"] = copy.deepcopy(value)
        return returned["plan"]
    monkeypatch.setattr(controller.deploy_network, "verify_network", lambda spec, inventory, **k: verified.append(spec))
    controller.apply(plan, tmp_path, run=network_runner, invoke=lambda *a, **k: "{}", inspect_nodes=lambda _: found,
                     approved=True, ensure=ensure)
    assert len(verified) == 1 and verified[0] is returned["plan"]["spec"]
    steps = json.loads((tmp_path / "setup.json").read_text())["steps"]
    assert {"hairpin": "kept"} in steps
    assert steps.index({"hairpin": "kept"}) == 1


def test_addressing_stops_after_four_passes(tmp_path):
    found = nodes(blank=True)
    plan = topology.build_spec(found, found[0]["node_id"])
    inspected = []
    with pytest.raises(ValueError, match="did not converge"):
        controller.apply(plan, tmp_path, run=network_runner, invoke=lambda *a, **k: "{}",
                         inspect_nodes=lambda _: inspected.append(1) or found, approved=True,
                         ensure=lambda *a, **k: pytest.fail("hairpin step before addressing converged"))
    assert len(inspected) == controller.ADDRESSING_PASSES == 4


def test_gpu_compute_blocks_fabric_mutation_before_journal_creation(tmp_path):
    found = nodes(2, blank=True)
    plan = topology.build_spec(found, found[0]["node_id"])
    host = plan["spec"]["hosts"][0]
    host["backup_dir"] = str(tmp_path / "backup")
    facts = found[0]["facts"]
    payload = {"host": host, "request": {}, "guard": _guard(facts, host), "commands": [{}], "require_idle_gpu": True}
    with pytest.raises(ValueError, match="GPU compute"):
        _network_local(payload, "check", collect=lambda _: facts,
                       run=lambda *a, **k: SimpleNamespace(returncode=0, stdout="1234\n", stderr=""))
    assert not (tmp_path / "backup").exists()


def test_saved_model_api_address_uses_node_a_ethernet():
    from runtime.common import installer
    found = nodes(2)
    cluster = {"name": "home", "api_address": "192.0.2.55", "plan": topology.build_spec(found, found[0]["node_id"])}
    raw = controller.model_site(cluster, "qwen")
    lock = installer.make_lock(installer.DEFAULTS["qwen38", 2], raw, "a" * 40, "b" * 64)
    assert installer.connection(lock)["api_url"].startswith("http://192.0.2.55:")


def test_administrative_services_do_not_start_models_or_rewrite_ssh_policy():
    root = Path(__file__).resolve().parents[2] / "packaging/debian"
    postinst = (root / "postinst").read_text()
    assert "node initialize" in postinst and "sparkring up" not in postinst
    # Reinstalling restores the units prerm recorded; a recorded fabric unit is
    # enabled for the next boot but never started by the package, so package
    # installation does not change the data network.
    fabric_rules = [line for line in postinst.splitlines() if "sparkring-fabric" in line]
    assert fabric_rules and all("systemctl enable \"$unit\"" in line for line in fabric_rules)
    assert not any(word in line for line in fabric_rules for word in ("--now", "start", "restart"))
    assert "/var/lib/sparkring/package-enabled-units" in postinst
    assert "/var/lib/sparkring/package-enabled-units" in (root / "prerm").read_text()
    assert "sshd_config" not in postinst
    for unit in root.glob("*.service"):
        assert "installer_host" not in unit.read_text()
    assert "weights" in (root / "postrm").read_text()


def test_plan_only_named_model_does_not_construct_runner(tmp_path, monkeypatch, capsys):
    from runtime.common import distribution, installer
    from scripts import installer_runner
    monkeypatch.setattr(controller, "STATE", tmp_path)
    (tmp_path / "active.json").write_text(json.dumps({"path": str(tmp_path / "model")}))
    installer.write(tmp_path / "model" / "deployment.lock.json", {"source_revision": "a" * 40})
    monkeypatch.setattr(distribution, "identity", lambda _: "a" * 40)
    monkeypatch.setattr(installer, "apply", lambda *a, **kw: {"profile": "fixture", "hosts": ["a", "b"], "phases": ["read"]})
    monkeypatch.setattr(installer_runner, "Runner", lambda *a: pytest.fail("Plan attempted SSH runner"))
    assert controller.lifecycle(["up", "--plan"]) == 0
    assert "--execute" in capsys.readouterr().out


UP_PROFILE = "qwen38-flash-next-tp2"


@pytest.fixture
def plain_up(tmp_path, monkeypatch):
    """`sparkring up <profile>` on a recorded two-Spark cluster whose rank operations are simulated.

    `sparkring up` neither surveys the Sparks nor probes their assets: its only
    SSH from the controller reads each Spark's cached `sparkring node status`
    after the model starts, for the boot IDs automatic recovery records; any
    other SSH fails the test. Every rank operation runs through the plain
    installer_runner.Runner, which records it with the row it acted on.
    """
    from runtime.common import distribution
    from runtime.host import discovery, node
    from runtime.host.test_fabric_ssh import cluster
    from scripts import installer_runner
    monkeypatch.setenv("SPARKRING_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(controller, "STATE", tmp_path / "state")
    node.save(controller.STATE, "cluster.json", cluster(2))
    monkeypatch.setattr(distribution, "identity", lambda _: "a" * 40)
    monkeypatch.setattr(distribution, "bundle", lambda root, dest: dest.write_bytes(b"retained source"))
    def ssh(host, argv, **kwargs):
        if argv == ["/usr/bin/sparkring", "node", "status"]:
            return json.dumps({"state": "network-configured", "boot_id": "11111111-1111-4111-8111-111111111111"})
        pytest.fail("sparkring up contacted a Spark: " + repr(argv))
    monkeypatch.setattr(discovery, "ssh", ssh)
    calls = []

    def call(self, target, argv, timeout):
        row = self.lock["site"]["ranks"][int(argv[2])]
        calls.append({"runner": type(self), "operation": argv[1], "rank": row["rank"], "model": row["model"],
                      "reuse": row["reuse_verified_model"]})
        return {"returncode": 0, "stdout": "ok", "stderr": "", "uncertain": False}
    monkeypatch.setattr(installer_runner.Runner, "_call", call)
    return calls


def test_sparkring_up_uses_the_cluster_checkpoint_directory_through_a_plain_runner(plain_up):
    from runtime.common import image_lock, installer, setup
    from scripts import installer_runner
    assert controller.lifecycle(["up", UP_PROFILE, "--execute"]) == 0
    # The checkpoint sparkring install installs without --checkpoint: on the default image, whose vLLM reads it,
    # the profile's preferred CSF checkpoint.
    variant = image_lock.preferred_checkpoint(image_lock.default(), UP_PROFILE)
    directory = installer.checkpoint_directory("test", setup.selection(UP_PROFILE, variant))
    assert directory == ("/srv/sparkring/test/checkpoints/local-inference-lab--Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD/"
                         "dc5b8ab2fa14bc4fecd6886273b7ebc6095662e2")
    lock = installer.load(controller.STATE / "deployments" / UP_PROFILE)
    assert [(row["model"], row["reuse_verified_model"]) for row in lock["site"]["ranks"]] == [(directory, False)] * 2
    # The plain runner's model operation adopts what that directory holds and
    # downloads the rest on each rank; no survey or asset probe precedes it. The
    # ranks' model actions run in parallel, so they may finish in either order.
    model = [call for call in plain_up if call["operation"] == "model"]
    assert sorted(call["rank"] for call in model) == [0, 1]
    assert all(call["runner"] is installer_runner.Runner and call["model"] == directory and not call["reuse"]
               for call in plain_up)


def test_sparkring_up_model_path_is_served_in_place_and_never_written(plain_up):
    from runtime.common import installer
    named = "/data/qwen-copy"
    assert controller.lifecycle(["up", UP_PROFILE, "--model-path", named, "--execute"]) == 0
    lock = installer.load(controller.STATE / "deployments" / UP_PROFILE)
    # reuse_verified_model means "verify; never write": the rank operations
    # verify the named copy and never create, link, fetch or repair under it.
    assert [(row["model"], row["reuse_verified_model"]) for row in lock["site"]["ranks"]] == [(named, True)] * 2
    assert all(call["model"] == named and call["reuse"] for call in plain_up)
    assert sorted(call["rank"] for call in plain_up if call["operation"] == "model") == [0, 1]
    # The in-place decision belongs to that deployment; naming another copy
    # needs another instance.
    with pytest.raises(ValueError, match="another model path"):
        controller.lifecycle(["up", UP_PROFILE, "--model-path", "/data/other", "--plan"])


def test_status_text_names_the_sparks_that_need_attention(tmp_path, monkeypatch, capsys):
    from runtime.common import installer
    monkeypatch.setattr(controller, "STATE", tmp_path)
    found = nodes()
    installer.write(tmp_path / "cluster.json", {"plan": topology.build_spec(found, found[0]["node_id"])})
    monkeypatch.setattr(controller.node, "status", lambda: {"state": "network-configured", "next_action": "sparkring models"})
    worker = {"state": "needs-attention", "hostname": "spark2", "next_action": "on Node A: sudo sparkring hairpin",
              "error": "ConnectX hairpin setting not in effect on enp1s0f0np0: hairpin_queue_size 1024, required 8192",
              "warnings": ["boot restarts suspended after a failed restart in boot b1"]}
    healthy = {"state": "network-configured", "hostname": "spark", "next_action": "sparkring models"}
    def ssh(host, argv):
        if host == "root@192.0.2.11":
            raise RuntimeError("root@192.0.2.11: ssh: connect to host port 22: Connection timed out")
        return json.dumps(worker if host == "root@192.0.2.12" else healthy)
    monkeypatch.setattr(controller.discovery, "ssh", ssh)
    assert controller.lifecycle(["status"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[:2] == ["Ring: sparkring", "network-configured | next: sparkring models"]
    at = lines.index("  rank 2 (spark2) root@192.0.2.12: needs-attention — " + worker["error"])
    assert "  rank 0 (spark) root@192.0.2.10: network-configured" in lines
    assert lines[at + 1:at + 3] == ["    next: on Node A: sudo sparkring hairpin",
                                    "    warning: boot restarts suspended after a failed restart in boot b1"]
    # A Spark that cannot be read has no hostname; its SSH target names it once.
    assert ("  rank 1 (root@192.0.2.11): unreachable — root@192.0.2.11: ssh: connect to host port 22: Connection "
            "timed out") in lines
    assert "Sparks that need attention: rank 1 (root@192.0.2.11), rank 2 (spark2)" in lines
    assert not any(line == "    next: sparkring models" for line in lines)
    assert controller.lifecycle(["status", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "network-configured"


def test_status_names_the_saved_deployment_checkpoint_and_image(tmp_path, monkeypatch, capsys):
    from runtime.common import installer
    from runtime.host import retained_source
    monkeypatch.setattr(controller, "STATE", tmp_path)
    monkeypatch.setattr(controller.node, "status", lambda: {"state": "network-configured"})
    installer.write(tmp_path / "active.json", {"path": str(tmp_path / "model")})
    installer.write(tmp_path / "model" / "deployment.lock.json", {"id": "d" * 64, "backend": "compose", "selection": {
        "target_variant": "qad-step4000", "model_repository": "local-inference-lab/Qwen3.8-Flash-Next-NVFP4",
        "model_revision": "60215d26cf5e42c2db6128774032d57fc62678da", "release": "dev-image"},
        "site": {"name": "sparkring-qwen38-flash-next-5c9a1e", "ranks": [{"rank": 0, "host": "root@192.0.2.10"}]}})
    # A retained source from before these fields reports none of them.
    saved = {"profile": "qwen38-flash-next-tp2", "state": {"operation": "up", "complete": True},
             "api_url": "http://192.0.2.10:8000/v1"}
    monkeypatch.setattr(retained_source, "apply", lambda *a, **k: dict(saved))
    assert controller.lifecycle(["status"]) == 0
    lines = capsys.readouterr().out.splitlines()
    at = lines.index("Saved model operation: qwen38-flash-next-tp2 | up complete")
    assert lines[at + 1] == ("Checkpoint: qad-step4000 (local-inference-lab/Qwen3.8-Flash-Next-NVFP4 @ 60215d26cf5e)"
                             " | Image: dev-image")
    assert controller.lifecycle(["status", "--json"]) == 0
    deployment = json.loads(capsys.readouterr().out)["deployment"]
    assert (deployment["checkpoint"], deployment["image_release"]) == ("qad-step4000", "dev-image")
    # A profile with one checkpoint names only its repository and revision.
    lock = installer.read(tmp_path / "model" / "deployment.lock.json")
    lock["selection"].update(target_variant=None, model_repository="local-inference-lab/GLM-5.3-Flash-NVFP4-Spark")
    (tmp_path / "model" / "deployment.lock.json").unlink()
    installer.write(tmp_path / "model" / "deployment.lock.json", lock)
    assert controller.lifecycle(["status"]) == 0
    assert ("Checkpoint: local-inference-lab/GLM-5.3-Flash-NVFP4-Spark @ 60215d26cf5e | Image: dev-image"
            in capsys.readouterr().out.splitlines())
    # A derived checkpoint names itself and the base it is derived from.
    card = installer.setup.selection("qwen38-flash-next-tp2", "qad-step5500-mxfp8-attention")
    lock["selection"] = {**card, "release": "dev-image"}
    (tmp_path / "model" / "deployment.lock.json").unlink()
    installer.write(tmp_path / "model" / "deployment.lock.json", lock)
    assert controller.lifecycle(["status"]) == 0
    derived = installer.derived_checkpoint.model_of(card)
    assert (f"Checkpoint: qad-step5500-mxfp8-attention ({derived['repository']} @ {derived['revision'][:12]}, derived "
            f"from local-inference-lab/Qwen3.8-Flash-Next-NVFP4 @ 60215d26cf5e) | Image: dev-image"
            in capsys.readouterr().out.splitlines())


def test_status_names_the_deployments_thinking_default(tmp_path, monkeypatch, capsys):
    from runtime.common import installer
    from runtime.host import retained_source
    monkeypatch.setattr(controller, "STATE", tmp_path)
    monkeypatch.setattr(controller.node, "status", lambda: {"state": "network-configured"})
    installer.write(tmp_path / "active.json", {"path": str(tmp_path / "model")})
    saved = {"profile": "qwen38-flash-next-tp2", "state": {"operation": "up", "complete": True},
             "api_url": "http://192.0.2.10:8000/v1"}
    monkeypatch.setattr(retained_source, "apply", lambda *a, **k: dict(saved))

    def status(selection, serving=None, requested=None):
        path = tmp_path / "model" / "deployment.lock.json"
        if path.exists():
            path.unlink()
        installer.write(path, {"id": "d" * 64, "backend": "compose", "selection": {**selection, "release": "dev-image"},
                               "site": {"name": "sparkring-test", "ranks": [{"rank": 0, "host": "root@192.0.2.10"}]},
                               **({"serving": serving} if serving else {})})
        if requested is not None:
            (path.parent / "checkpoint-plan.json").write_text(json.dumps({
                "schema": "sparkring-checkpoint-plan/v1", "request": {"serving": requested}}))
        assert controller.lifecycle(["status"]) == 0
        output = capsys.readouterr().out
        if requested is not None:
            assert ("Serving settings:" in output) == bool(requested)
            if requested:
                assert "Serving settings: --reasoning-effort high" in output
        lines = [line for line in output.splitlines() if line.startswith("Thinking: ")]
        assert controller.lifecycle(["status", "--json"]) == 0
        return lines, json.loads(capsys.readouterr().out)["deployment"]["thinking"]

    qwen = installer.setup.selection("qwen38-flash-next-tp2")
    lines, value = status(qwen)
    assert lines == ["Thinking: on · xhigh (levels: low, medium or xhigh)"]
    assert value == {"thinking": "on", "level": "xhigh", "chosen": False, "model": {"thinking": "on", "level": "xhigh"}, "levels": ["low", "medium", "xhigh"]}
    lines, value = status(qwen, {"reasoning_effort": "low"})
    assert lines == ["Thinking: on · low (levels: low, medium or xhigh)"] and value["chosen"]
    lines, _ = status(installer.setup.selection("mimo-v26-flash-mopd-tp2"), {"thinking": "off"})
    assert lines == ["Thinking: off"]
    # A deployment whose checkpoint this package does not list, or a profile without a record, has none.
    lines, value = status({**qwen, "target_variant": "qad-step-1000"})
    assert lines == ["Thinking: not recorded for this model"] and value is None
    glm = installer.setup.selection("glm53-flash-nvfp4-spark-tp2")
    for requested in ({}, {"reasoning_effort": "high"}):
        lines, value = status(glm, {"reasoning_effort": "high"}, requested)
        assert lines == ["Thinking: always · high (levels: low, high or max)"]
        assert value["model"] == {"thinking": "always", "level": "max"}


def test_up_refuses_to_start_while_a_spark_lacks_the_hairpin_setting(tmp_path, monkeypatch, capsys):
    from runtime.common import installer
    from runtime.host import retained_source
    from runtime.host.test_hairpin_ring import document, ring_plan
    from scripts import hairpin_setting
    monkeypatch.setattr(controller, "STATE", tmp_path)
    plan = ring_plan()
    installer.write(tmp_path / "cluster.json", {"plan": plan})
    installer.write(tmp_path / "active.json", {"path": str(tmp_path / "model")})
    installer.write(tmp_path / "model" / "deployment.lock.json", {"id": "d" * 64})
    monkeypatch.setattr(retained_source, "review", lambda *a, **kw: {"profile": "fixture", "hosts": ["a"], "phases": ["read"]})
    monkeypatch.setattr(retained_source, "apply", lambda *a, **k: pytest.fail("a model action ran"))
    statuses = {host["host"]: document(plan, rank) for rank, host in enumerate(plan["spec"]["hosts"])}
    statuses["root@192.0.2.12"] = document(plan, 2, [hairpin_setting.DEFAULT] * 2 + [hairpin_setting.IN_EFFECT] * 2)
    statuses["root@192.0.2.13"] = document(plan, 3, [hairpin_setting.FAILED] + [hairpin_setting.IN_EFFECT] * 3)
    monkeypatch.setattr(controller.discovery, "ssh", lambda host, argv: json.dumps(statuses[host]))
    first, second = (row["netdev"] for row in statuses["root@192.0.2.12"]["functions"][:2])
    failed = statuses["root@192.0.2.13"]["functions"][0]["netdev"]
    # One line per Spark; functions that share a shortfall are named together.
    expected = [f"rank 2 (spark2): the ConnectX hairpin setting is not in effect on 2 of 4 functions: {first}, "
                f"{second}: hairpin_queue_size 1024, required 8192.",
                f"  rank 3 (spark3): the ConnectX hairpin setting is not in effect on 1 of 4 functions: {failed}: "
                "last driver restart failed.",
                "  On Node A, sudo sparkring hairpin applies it after asking."]
    with pytest.raises(ValueError) as caught:
        controller.lifecycle(["up", "--execute"])
    assert str(caught.value) == "\n".join(expected)
    assert controller.lifecycle(["up", "--plan"]) == 0
    assert "Warning: " + "\n".join(expected) in capsys.readouterr().out


def test_adoption_records_facts_without_running_network_commands(tmp_path, monkeypatch):
    from runtime.host import node
    found = nodes(2)
    plan = topology.build_spec(found, found[0]["node_id"])
    config = topology.persistent_config(plan, 0)
    config.update(ownership="observed", routes=[], forwarding=[])
    node.save(tmp_path, "/etc/sparkring/node.json", {"node_id": config["node_id"]})
    monkeypatch.setattr(node, "call", lambda *a, **k: pytest.fail("Adoption changed host services/network"))
    assert node.adopt(config, root=tmp_path, collect=lambda _: found[0]["facts"])["network_changed"] is False
    with pytest.raises(ValueError, match="existing service"):
        node.restore(config)


PACKAGING = Path(__file__).resolve().parents[2] / "packaging/debian"


def unit_settings(text):
    """Values of each (section, directive) of a systemd unit; repeated directives accumulate."""
    settings, section = {}, None
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(("#", ";")):
            continue
        if line.startswith("["):
            section = line.strip("[]")
            continue
        key, _, value = line.partition("=")
        settings.setdefault((section, key.strip()), []).extend(value.split())
    return settings


def test_hairpin_service_runs_before_network_management_and_every_sparkring_unit():
    from runtime.host import hairpin
    unit = unit_settings((PACKAGING / "sparkring-hairpin.service").read_text())
    assert unit[("Unit", "DefaultDependencies")] == ["no"]
    assert unit[("Unit", "Wants")] == ["network-pre.target"]
    assert {"network-pre.target", "NetworkManager.service", "sparkring-control.service",
            "sparkring-fabric.service", "sparkring-mesh.service"} <= set(unit[("Unit", "Before")])
    assert "systemd-udev-trigger.service" in unit[("Unit", "After")]
    assert unit[("Unit", "ConditionPathExists")] == ["/etc/sparkring/hairpin.json"]
    assert unit[("Unit", "ConditionKernelCommandLine")] == ["!sparkring.hairpin=off"]
    # Ordering only: NetworkManager starts after a failed or timed-out run too.
    assert ("Unit", "Requires") not in unit and ("Unit", "BindsTo") not in unit
    assert unit[("Service", "Type")] == ["oneshot"]
    assert unit[("Service", "RemainAfterExit")] == ["yes"]
    assert unit[("Service", "ExecStart")] == ["/usr/bin/sparkring", "node", "hairpin", "apply"]
    assert ("Service", "Restart") not in unit
    assert unit[("Service", "RuntimeDirectory")] == ["sparkring-hairpin"]
    assert unit[("Service", "RuntimeDirectoryPreserve")] == ["yes"]
    assert unit[("Service", "TimeoutStopSec")] == ["60"]
    # A stop signals the run only, never a devlink child in the middle of a reload.
    assert unit[("Service", "KillMode")] == ["mixed"]
    assert unit[("Install", "WantedBy")] == ["multi-user.target"]
    # systemd never stops a run within its budget: the start timeout covers the
    # wait for the functions, the budget and 35 s for the steps after it, and
    # every restart that starts fits the budget's reserve. A stop lets the
    # current function finish its reload and return.
    start = int(unit[("Service", "TimeoutStartSec")][0])
    assert start >= hairpin.PRESENT + hairpin.BUDGET["live"] + 35
    assert start >= hairpin.PRESENT + hairpin.UDEV + 5 + hairpin.BUDGET["boot"]
    assert hairpin.RESERVE["boot"] == hairpin.RELOAD + hairpin.RETURN
    assert hairpin.RESERVE["live"] == (hairpin.RELOAD + hairpin.RETURN + hairpin.ADDRESSES + hairpin.ADDRESSES_AFTER_UP
                                       + hairpin.TUNNEL)
    assert int(unit[("Service", "TimeoutStopSec")][0]) >= hairpin.RELOAD + hairpin.RETURN
    # The ring procedure waits for a run through its start and stop timeouts.
    from runtime.host import hairpin_ring
    assert hairpin_ring.REPORT > start + int(unit[("Service", "TimeoutStopSec")][0])


def test_fabric_and_control_units_start_after_the_hairpin_service():
    for name in ("sparkring-fabric.service", "sparkring-control.service"):
        assert "sparkring-hairpin.service" in unit_settings((PACKAGING / name).read_text())[("Unit", "After")]


def test_administration_access_starts_whenever_the_administration_interface_exists():
    # sparkring-control.service fails while one administration link fails, but
    # still creates sr-control over the healthy links; SSH access must follow.
    unit = unit_settings((PACKAGING / "sparkring-access.service").read_text())
    assert ("Unit", "Requires") not in unit and ("Unit", "BindsTo") not in unit
    assert unit[("Unit", "Wants")] == ["sparkring-control.service"]
    assert unit[("Unit", "After")] == ["sparkring-control.service"]
    assert unit[("Unit", "ConditionPathExists")] == ["/etc/sparkring/sshd_config", "/sys/class/net/sr-control"]
    refresh = unit_settings((PACKAGING / "sparkring-control-refresh.service").read_text())
    assert "sparkring-access.service" in refresh[("Service", "ExecStartPost")]
    for name in ("sparkring-access.service", "sparkring-seed.service"):
        text = (PACKAGING / name).read_text(encoding="utf-8")
        assert "-o AllowTcpForwarding=no" in text
        assert "ProtectKernelModules=yes" in text
        assert "LockPersonality=yes" in text


def test_package_enables_the_hairpin_service_only_for_the_next_boot():
    postinst = (PACKAGING / "postinst").read_text()
    rules = [line for line in postinst.splitlines() if "sparkring-hairpin" in line]
    assert rules and all("systemctl enable \"$unit\"" in line for line in rules)
    assert not any(word in line for line in rules for word in ("--now", "start", "restart"))
    assert "sparkring-hairpin" not in postinst.replace(rules[0], "")
    units = next(line for line in (PACKAGING / "prerm").read_text().splitlines() if line.startswith("UNITS="))
    assert "sparkring-hairpin.service" in units.split("=", 1)[1].strip('"').split()


@pytest.mark.skipif(os.name != "posix", reason="file modes need POSIX")
def test_package_installs_the_mesh_check_generator_executable(tmp_path, monkeypatch):
    import tarfile
    from scripts import build_deb
    source = tmp_path / "source.tar"
    with tarfile.open(source, "w") as tar:
        tar.add(PACKAGING, arcname="packaging/debian")
    placed = {}

    def run(argv, **kwargs):
        if argv[:2] == ["git", "archive"]:
            shutil.copyfile(source, argv[argv.index("-o") + 1])
        elif "bundle" in argv:
            Path(argv[argv.index("create") + 1]).write_bytes(b"bundle")
        elif argv[0] == "dpkg-deb":
            package = Path(argv[-2])
            for relative in ("usr/lib/systemd/system-generators/sparkring-hairpin-mesh-check",
                             "usr/lib/systemd/system/sparkring-hairpin.service"):
                path = package / relative
                placed[relative] = (stat.S_IMODE(path.stat().st_mode), path.read_bytes())
            Path(argv[-1]).write_bytes(b"deb")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(build_deb.distribution, "identity", lambda root: "a" * 40)
    monkeypatch.setattr(build_deb, "subprocess", SimpleNamespace(run=run, check_output=lambda *a, **k: "1790000000\n"))
    build_deb.build(tmp_path, tmp_path / "dist", version="1.0", marker="skip")
    mode, content = placed["usr/lib/systemd/system-generators/sparkring-hairpin-mesh-check"]
    assert mode == 0o755
    assert content == (PACKAGING / "sparkring-hairpin-mesh-check").read_bytes()
    assert placed["usr/lib/systemd/system/sparkring-hairpin.service"][0] == 0o644


def run_generator(tmp_path, names, *, masked=()):
    units = tmp_path / "units"
    units.mkdir()
    for name in names:
        (units / name).write_text("[Service]\nExecStart=/bin/true\n")
    for name in masked:
        (units / name).symlink_to("/dev/null")
    # Checkouts may carry CRLF line endings; the packaged file is LF.
    script = tmp_path / "generator"
    script.write_bytes((PACKAGING / "sparkring-hairpin-mesh-check").read_bytes().replace(b"\r\n", b"\n"))
    output = tmp_path / "normal"
    output.mkdir()
    subprocess.run(["sh", str(script), str(output), str(tmp_path / "early"), str(tmp_path / "late")], check=True,
                   env={**os.environ, "SPARKRING_UNIT_DIRECTORY": str(units)})
    return output


@pytest.mark.skipif(os.name != "posix" or shutil.which("sh") is None, reason="needs a POSIX shell")
def test_generator_adds_the_start_check_to_mesh_units_only(tmp_path):
    output = run_generator(tmp_path, ["sparkring-mesh.service", "sparkring-x-mesh.service", "sparkring-mesh-model.service",
                                      "sparkring-x-model.service", "sparkring-agent.service"],
                           masked=["sparkring-masked-mesh.service"])
    created = sorted(path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file())
    assert created == ["sparkring-mesh.service.d/10-sparkring-hairpin.conf",
                       "sparkring-x-mesh.service.d/10-sparkring-hairpin.conf"]
    dropin = unit_settings((output / created[0]).read_text())
    assert dropin[("Unit", "After")] == ["sparkring-hairpin.service"]
    assert dropin[("Service", "ExecStartPre")] == ["/usr/bin/sparkring", "node", "hairpin", "require", "--unit", "%n"]


@pytest.mark.skipif(os.name != "posix" or shutil.which("sh") is None, reason="needs a POSIX shell")
def test_generator_writes_nothing_without_mesh_units(tmp_path):
    output = run_generator(tmp_path, ["sparkring-agent.service", "sparkring-mesh-model.service"])
    assert list(output.iterdir()) == []


def test_mesh_unit_text_carries_no_hairpin_check():
    # The generator adds the check, so the standalone installer's comparison of
    # installed units with unit_text keeps matching.
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "glm53-spark-mtp3-mesh/managed_units.py"
    spec = importlib.util.spec_from_file_location("managed_units_persistence_subject", path)
    units = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(units)
    for deployment in (None, "fixture"):
        code, config = ("/opt/sparkring/managed-mesh", "/etc/sparkring/managed-mesh") if deployment is None else (
            "/opt/sparkring/deployments/fixture", "/etc/sparkring/deployments/fixture")
        rendered = units.unit_text(code, config, "a" * 64, deployment_name=deployment)
        assert rendered and all("hairpin" not in text and "sparkring node" not in text for text in rendered.values())


@pytest.mark.skipif(shutil.which("systemd-analyze") is None or shutil.which("true") is None,
                    reason="needs systemd-analyze")
def test_hairpin_service_passes_systemd_verification(tmp_path):
    # The command is replaced with one that exists on the test host; everything
    # else, including dependencies, ordering and conditions, is verified as shipped.
    unit = tmp_path / "sparkring-hairpin.service"
    unit.write_text((PACKAGING / "sparkring-hairpin.service").read_text().replace(
        "/usr/bin/sparkring node hairpin apply", shutil.which("true")))
    unit.chmod(0o644)
    result = subprocess.run(["systemd-analyze", "verify", "--man=no", "--recursive-errors=no", str(unit)],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0 and not result.stderr.strip() and not result.stdout.strip(), result.stderr


def _deployment(root, name, *, image="shared-image"):
    """A saved deployment lock with the fields that up, down and status read without validating it."""
    from runtime.common import installer
    selection = {"profile": UP_PROFILE, "target_variant": None, "model_repository": "local-inference-lab/Qwen3.8-Flash-Next-NVFP4",
                 "model_revision": "60215d26cf5e42c2db6128774032d57fc62678da", "release": "dev-image"}
    ranks = [{"rank": rank, "host": f"root@192.0.2.{rank + 1}"} for rank in range(2)]
    installer.write(root / "deployments" / name / "deployment.lock.json",
                    {"id": "d" * 64, "backend": "compose", "selection": selection, "site_input": {},
                     "site": {"name": "sparkring-qwen38-flash-next-5c9a1e", "ranks": ranks}, "image_runtime": {"name": image}})
    return root / "deployments" / name


@pytest.fixture
def lifecycle_calls(tmp_path, monkeypatch):
    """Retained-source reviews and operations, recorded as (directory name, operation)."""
    from runtime.host import retained_source
    monkeypatch.setattr(controller, "STATE", tmp_path)
    monkeypatch.setattr(controller.node, "status", lambda: {"state": "network-configured"})
    calls = []

    def review(directory, operation, **options):
        calls.append((Path(directory).name, "review-" + operation))
        return {"profile": UP_PROFILE, "hosts": ["root@192.0.2.1"], "phases": ["owned", operation]}

    def apply(directory, operation, **options):
        calls.append((Path(directory).name, operation))
        return {"profile": UP_PROFILE, "state": {"operation": "down", "complete": True}, "api_url": "http://192.0.2.1:8000/v1"}
    monkeypatch.setattr(retained_source, "review", review)
    monkeypatch.setattr(retained_source, "apply", apply)
    return calls


def test_down_and_status_act_on_the_named_deployment_and_keep_the_active_one(tmp_path, lifecycle_calls, capsys):
    from runtime.common import installer
    active = _deployment(tmp_path, UP_PROFILE)
    _deployment(tmp_path, UP_PROFILE + "-candidate")
    installer.write(tmp_path / "active.json", {"path": str(active)})
    assert controller.lifecycle(["down", UP_PROFILE, "--instance", "candidate", "--execute"]) == 0
    assert lifecycle_calls == [(UP_PROFILE + "-candidate", "review-down"), (UP_PROFILE + "-candidate", "down")]
    assert installer.read(tmp_path / "active.json")["path"] == str(active)
    lifecycle_calls.clear()
    capsys.readouterr()
    assert controller.lifecycle(["status", UP_PROFILE, "--instance", "candidate", "--json"]) == 0
    assert lifecycle_calls == [(UP_PROFILE + "-candidate", "saved-status")]
    deployment = json.loads(capsys.readouterr().out)["deployment"]
    assert deployment["image_release"] == "dev-image"
    # A controller finds each rank's container by name or by the deployment's labels.
    assert deployment["containers"] == [
        {"rank": rank, "host": f"root@192.0.2.{rank + 1}", "name": f"sr-sparkring-qwen38-flash-next-5c9a1e-r{rank}",
         "labels": {"io.sparkring.deployment": "d" * 64, "io.sparkring.rank": str(rank)}} for rank in range(2)]
    with pytest.raises(ValueError, match=f"No deployment of {UP_PROFILE} with instance other exists"):
        controller.lifecycle(["down", UP_PROFILE, "--instance", "other", "--execute"])
    with pytest.raises(ValueError, match="give the profile as well"):
        controller.lifecycle(["down", "--instance", "candidate", "--execute"])


def test_down_of_a_named_deployment_works_when_none_is_active(tmp_path, lifecycle_calls):
    from runtime.common import installer
    candidate = _deployment(tmp_path, UP_PROFILE + "-candidate")
    # A first up that failed records no active deployment.
    with pytest.raises(ValueError, match="No model deployment is active. To down one, name its profile"):
        controller.lifecycle(["down", "--execute"])
    assert controller.lifecycle(["down", UP_PROFILE, "--instance", "candidate", "--execute"]) == 0
    assert lifecycle_calls[-1] == (UP_PROFILE + "-candidate", "down")
    assert installer.read(tmp_path / "active.json")["path"] == str(candidate)


def test_a_deployment_from_an_earlier_package_is_planned_and_run_by_its_own_source(tmp_path, lifecycle_calls, monkeypatch):
    from runtime.common import installer, installer_image
    # The installed package no longer validates the deployment's lock, and its
    # default image differs from the one the deployment recorded.
    changed = ValueError("Deployment lock or its profile/release inputs changed; initialize a new deployment")
    for name in ("load", "apply", "status"):
        monkeypatch.setattr(installer, name, lambda *a, **k: (_ for _ in ()).throw(changed))
    monkeypatch.setattr(installer_image, "for_profile", lambda profile, explicit=None: explicit or {"name": "newer-image"})
    monkeypatch.setattr(controller, "_hairpin_problem", lambda placement=None: None)
    active = _deployment(tmp_path, UP_PROFILE, image="older-image")
    installer.write(tmp_path / "active.json", {"path": str(active)})
    assert controller.lifecycle(["down", "--execute"]) == 0
    assert controller.lifecycle(["up", UP_PROFILE, "--execute"]) == 0
    assert lifecycle_calls == [(UP_PROFILE, "review-down"), (UP_PROFILE, "down"), (UP_PROFILE, "review-up"), (UP_PROFILE, "up")]
    # An explicitly named image lock must still match the deployment's.
    installer.write(tmp_path / "other-image.json", {"name": "other-image"})
    with pytest.raises(ValueError, match="another image lock"):
        controller.lifecycle(["up", UP_PROFILE, "--image-lock", str(tmp_path / "other-image.json"), "--plan"])


def test_retained_review_plans_with_the_deployments_source_and_without_progress(tmp_path, monkeypatch):
    from runtime.common import distribution, installer
    from runtime.host import retained_source
    directory = tmp_path / "deployment"
    installer.write(directory / "deployment.lock.json", {"source_revision": "a" * 40})
    seen = []
    monkeypatch.setattr(distribution, "identity", lambda _: "a" * 40)
    monkeypatch.setattr(installer, "apply", lambda path, operation, **k: seen.append((operation, k)) or {"phases": []})
    assert retained_source.review(directory, "up", cache=tmp_path / "cache") == {"phases": []}
    assert seen == [("up", {"runner": None, "execute": False})]
    with pytest.raises(ValueError, match="Unsupported"):
        retained_source.apply(directory, "review-prepare", cache=tmp_path / "cache")
    # Another revision replays the review in its retained checkout, outside a progress session.
    monkeypatch.setattr(distribution, "identity", lambda _: "b" * 40)
    monkeypatch.setattr(retained_source, "checkout", lambda *a, **k: tmp_path / "source")
    replayed = []

    def run(argv, **options):
        replayed.append(argv)
        return subprocess.CompletedProcess(argv, 0, '{"phases": ["up"]}', "")
    assert retained_source.review(directory, "down", cache=tmp_path / "cache", run=run) == {"phases": ["up"]}
    code = replayed[0][4]
    # The arguments end with the operation and the caller's operation log ("" outside a progress session).
    assert replayed[0][-2:] == ["review-down", ""] and "if sys.argv[3].startswith('review-')" in code


def test_up_records_serving_settings_and_keeps_them_for_that_deployment(plain_up, capsys):
    from runtime.common import installer
    assert controller.lifecycle(["up", UP_PROFILE, "--max-images", "2", "--context-length", "131072", "--execute"]) == 0
    lock = installer.load(controller.STATE / "deployments" / UP_PROFILE)
    assert lock["serving"] == {"context_length": 131072, "max_images": 2}
    assert "Serving settings: --context-length 131072, --max-images 2" in capsys.readouterr().out
    # The deployment keeps its settings; other ones need another instance.
    assert controller.lifecycle(["up", UP_PROFILE, "--plan"]) == 0
    with pytest.raises(ValueError, match="other serving settings; choose a distinct --instance"):
        controller.lifecycle(["up", UP_PROFILE, "--max-images", "3", "--plan"])
    with pytest.raises(ValueError, match="Serving settings apply to up with an exact profile"):
        controller.lifecycle(["down", "--max-images", "2", "--plan"])


def test_a_moved_active_deployment_counts_as_none(tmp_path, lifecycle_calls, capsys):
    from runtime.common import installer
    candidate = _deployment(tmp_path, UP_PROFILE + "-candidate")
    installer.write(tmp_path / "active.json", {"path": str(tmp_path / "deployments" / "moved-away")})
    assert controller.lifecycle(["status", "--json"]) == 0
    captured = capsys.readouterr()
    assert "deployment" not in json.loads(captured.out)
    assert "the recorded active deployment" in captured.err and "does not exist" in captured.err
    with pytest.raises(ValueError, match="No model deployment is active"):
        controller.lifecycle(["down", "--execute"])
    # Another deployment starts without first stopping the one that is gone.
    assert controller.lifecycle(["up", UP_PROFILE, "--instance", "candidate", "--execute"]) == 0
    assert lifecycle_calls[-1] == (UP_PROFILE + "-candidate", "up")
    assert installer.read(tmp_path / "active.json")["path"] == str(candidate)


def test_up_and_down_wait_for_no_installation(tmp_path, lifecycle_calls):
    from runtime.common import installer, process_lock
    active = _deployment(tmp_path, UP_PROFILE)
    installer.write(tmp_path / "active.json", {"path": str(active)})
    with process_lock.hold(tmp_path / "install.lock"):
        with pytest.raises(ValueError, match="holds"):
            controller.lifecycle(["down", "--execute"])
        # Plans change nothing and need no lock.
        assert controller.lifecycle(["down", "--plan"]) == 0
    assert (UP_PROFILE, "down") not in lifecycle_calls
    assert controller.lifecycle(["down", "--execute"]) == 0


def _installation_completes_before_the_lock(monkeypatch, installed):
    """An installation lock that ``sparkring install`` held first: it records ``installed`` active on entry.

    The command under test resolved its target before an installation that
    held the lock finished and recorded its own deployment active.
    """
    from runtime.host import slices
    hold = slices.hold

    @contextlib.contextmanager
    def after_installation(root, positions, operation, **kwargs):
        # As rollout.execute records a verified installation.
        controller.node.save(controller.STATE, "active.json", {"path": str(installed)}, mode=0o600)
        with hold(root, positions, operation, **kwargs) as owner:
            yield owner
    monkeypatch.setattr(slices, "hold", after_installation)


def test_down_of_a_named_deployment_keeps_an_installation_that_completed_meanwhile(tmp_path, lifecycle_calls, monkeypatch):
    from runtime.common import installer
    candidate = _deployment(tmp_path, UP_PROFILE + "-candidate")
    installed = _deployment(tmp_path, UP_PROFILE + "-i1234")
    # No deployment is active when the command starts.
    _installation_completes_before_the_lock(monkeypatch, installed)
    assert controller.lifecycle(["down", UP_PROFILE, "--instance", "candidate", "--execute"]) == 0
    assert lifecycle_calls[-1] == (UP_PROFILE + "-candidate", "down")
    assert installer.read(tmp_path / "active.json")["path"] == str(installed)
    assert candidate.exists()


@pytest.mark.parametrize("operation", ["up", "down"])
def test_up_or_down_of_the_active_deployment_refuses_when_an_installation_replaced_it(
        operation, tmp_path, lifecycle_calls, monkeypatch):
    from runtime.common import installer
    monkeypatch.setattr(controller, "_hairpin_problem", lambda placement=None: None)
    active = _deployment(tmp_path, UP_PROFILE)
    installed = _deployment(tmp_path, UP_PROFILE + "-i1234")
    installer.write(tmp_path / "active.json", {"path": str(active)})
    _installation_completes_before_the_lock(monkeypatch, installed)
    with pytest.raises(ValueError, match=re.escape(f"The active deployment changed from {active} to {installed}")
                       + ".*" + re.escape(f"sparkring {operation} --plan")):
        controller.lifecycle([operation, "--execute"])
    assert lifecycle_calls == [(UP_PROFILE, "review-" + operation)]
    assert installer.read(tmp_path / "active.json")["path"] == str(installed)


def test_up_of_a_named_deployment_refuses_while_an_installation_that_completed_meanwhile_runs(
        tmp_path, lifecycle_calls, monkeypatch):
    from runtime.common import installer
    from runtime.host import retained_source
    monkeypatch.setattr(controller, "_hairpin_problem", lambda placement=None: None)
    _deployment(tmp_path, UP_PROFILE + "-candidate")
    installed = _deployment(tmp_path, UP_PROFILE + "-i1234")

    def running(directory, operation, **options):
        lifecycle_calls.append((Path(directory).name, operation))
        return {"state": {"operation": "up", "complete": True}}
    monkeypatch.setattr(retained_source, "apply", running)
    # No deployment is active when the command starts.
    _installation_completes_before_the_lock(monkeypatch, installed)
    with pytest.raises(ValueError, match="Run sparkring down before selecting another model"):
        controller.lifecycle(["up", UP_PROFILE, "--instance", "candidate", "--execute"])
    assert (UP_PROFILE + "-candidate", "up") not in lifecycle_calls
    assert installer.read(tmp_path / "active.json")["path"] == str(installed)


def test_the_workspace_accepts_a_root_owned_controller_directory(tmp_path, monkeypatch):
    """A setup whose operator was root left the controller state root-owned; another operator's is refused."""
    from types import SimpleNamespace
    from runtime.host import node
    controller = tmp_path / "var/lib/sparkring/controller"
    controller.mkdir(parents=True)
    owner = controller.stat().st_uid
    real = Path.stat

    def stat(self, *args, **kwargs):
        found = real(self, *args, **kwargs)
        return SimpleNamespace(st_uid=0, st_mode=found.st_mode) if self == controller else found
    monkeypatch.setattr(Path, "stat", stat)
    monkeypatch.setattr(node.os, "chown", lambda *args: None, raising=False)
    account = SimpleNamespace(pw_uid=owner + 4242, pw_gid=0)
    with pytest.raises(ValueError, match="another operator"):
        # The cluster workspace exists and belongs to another account.
        (tmp_path / "srv/sparkring/ring8").mkdir(parents=True)
        node.workspace("operator", "ring8", root=tmp_path, account=account)
    (tmp_path / "srv/sparkring/ring8").rmdir()
    assert node.workspace("operator", "ring8", root=tmp_path, account=account)["controller"] == str(controller)


def test_a_reform_as_root_accepts_the_workspace_another_account_set_up(tmp_path, monkeypatch):
    """Sparks recabled into a ring they formed before: the re-form signs in as root and finds that ring's
    workspace, with its checkpoints, owned by the account that set it up. Root takes it as it is; another
    operator is still refused."""
    from types import SimpleNamespace
    from runtime.host import node
    workspace = tmp_path / "srv/sparkring/ring8"
    (workspace / "checkpoints").mkdir(parents=True)
    real = Path.stat

    def stat(self, *args, **kwargs):
        found = real(self, *args, **kwargs)
        # The earlier setup's account (uid 1001) owns the workspace; the controller state belongs to root.
        return SimpleNamespace(st_uid=1001 if self == workspace else 0, st_mode=found.st_mode)
    monkeypatch.setattr(Path, "stat", stat)
    chowned = []
    monkeypatch.setattr(node.os, "chown", lambda path, uid, gid: chowned.append(Path(path)), raising=False)
    root = SimpleNamespace(pw_uid=0, pw_gid=0)
    assert node.workspace("root", "ring8", root=tmp_path, account=root)["workspace"] == str(workspace)
    # Only the controller directory, which did not exist, was created and given to root; the workspace kept
    # its owner and its contents.
    assert chowned == [tmp_path / "var/lib/sparkring/controller"] and (workspace / "checkpoints").is_dir()
    with pytest.raises(ValueError, match="belongs to another operator: .*ring8"):
        node.workspace("operator", "ring8", root=tmp_path, account=SimpleNamespace(pw_uid=1002, pw_gid=1002))
