"""Host-facing installer checks with fake Docker/RDMA observations."""
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from runtime.common import compose, installer
from runtime.common.container_spec import expected_inspection
from runtime.common.test_installer import GLM, QWEN, site
from runtime.host import checkpoint_place as place
from scripts import installer_host as host, installer_runner as runner
from scripts.test_installer_adopt import (DEPLOYMENT, IMAGE, REPOSITORY, REVISION, SHARDS, changes, contents, entry,
                                          environment, journal, plain_folder, required, sha256, state_directory,
                                          tree_state, weights, write)

linux = pytest.mark.skipif(not sys.platform.startswith("linux"),
                           reason="SparkRing checkpoint directories use Linux hard links, /proc/self/fd and flock")


def facts(row):
    return {"platform": "Linux", "architecture": "aarch64", "tools": {"docker": True, "PyYAML": True},
            "gpu": "GPU 0: NVIDIA GB10 (UUID: test)",
            "management_ip": row["management_ip"], "fabric_ip": row["host_ip"], "interface": row["interface"],
            "rdma": [{"device": device, "netdev": row["interface"], "active": True, "type": "RoCE v2", "mtu": 9000,
                      "rdma_mtu": 4096, "gid_ip": "198.18.20.1", "ips": ["198.18.20.1"]} for device in row["hcas"]]}


def test_image_prepare_accepts_verified_untagged_id_hidden_from_default_listing(tmp_path, monkeypatch):
    image = "sha256:" + "a" * 64
    lock = {"id": "fixture", "site": {"workspace": str(tmp_path), "ranks": [{}]},
            "selection": {"image_id": image, "image_reference": image}}
    (tmp_path / ".installer-owner.json").write_text(json.dumps({"deployment": "fixture"}))
    monkeypatch.setattr(installer, "validate", lambda _: lock)
    calls = []
    def run(argv, **kwargs):
        calls.append(argv)
        assert argv in (["docker", "info"], ["docker", "image", "inspect", image])
        return SimpleNamespace(returncode=0, stdout=json.dumps([{"Id": image, "RepoTags": []}]))
    monkeypatch.setattr(host, "run", run)
    monkeypatch.setattr(host, "admit_image", lambda _: {"verified_image": image})
    assert host.perform("image", lock, 0) == {"ok": True}
    assert ["docker", "image", "inspect", image] in calls
    assert json.loads((tmp_path / "installer/image.json").read_text())["verified_image"] == image


@pytest.mark.parametrize("mutation", ["architecture", "missing-tool", "management", "two-addresses", "mtu", "down-link"])
def test_prerequisites_fail_before_host_changes(mutation):
    row = installer.make_lock(GLM, site(), "1" * 40, "2" * 64)["site"]["ranks"][0]
    value = facts(row)
    runner.check_facts(value, row)
    if mutation == "architecture":
        value["architecture"] = "x86_64"
    elif mutation == "missing-tool":
        value["tools"]["PyYAML"] = False
    elif mutation == "management":
        value["management_ip"] = "192.0.2.99"
    elif mutation == "two-addresses":
        value["rdma"][0]["ips"] = ["198.18.20.1", "198.18.99.1"]
    elif mutation == "mtu":
        value["rdma"][0]["rdma_mtu"] = 1024
    else:
        value["rdma"][0]["active"] = False
    with pytest.raises(ValueError):
        runner.check_facts(value, row)


def test_tp4_bootstrap_uses_management_while_rdma_devices_remain_independent():
    row = installer.make_lock(GLM, site(), "1" * 40, "2" * 64)["site"]["ranks"][0]
    row.update(fabric={"site_path": "/etc/sparkring/site.json"}, host_ip="192.0.2.50", interface="management0")
    value = facts(row)
    value.update(fabric_ip="198.18.20.1", interface="data0", ipv4={"management0": ["192.0.2.50"], "data0": ["198.18.20.1"]})
    for device in value["rdma"]:
        device["netdev"] = "data0"
    runner.check_facts(value, row)
    value["ipv4"]["management0"] = ["192.0.2.51"]
    with pytest.raises(ValueError, match="bootstrap address"):
        runner.check_facts(value, row)


def test_a_port_whose_address_left_gid_index_3_passes_the_prerequisites():
    # The installation re-adds the address before the model starts.
    row = installer.make_lock(GLM, site(), "1" * 40, "2" * 64)["site"]["ranks"][0]
    value = facts(row)
    value["rdma"][0].update(gid_ip=None, type=None)
    runner.check_facts(value, row)
    row.update(fabric={"site_path": "/etc/sparkring/site.json"}, host_ip="192.0.2.50", interface="management0")
    value.update(fabric_ip="198.18.20.1", interface="data0", ipv4={"management0": ["192.0.2.50"], "data0": ["198.18.20.1"]})
    for device in value["rdma"]:
        device["netdev"] = "data0"
    runner.check_facts(value, row)
    value["rdma"][0]["active"] = False
    with pytest.raises(ValueError, match="expected link"):
        runner.check_facts(value, row)


def test_the_higher_rank_of_a_ring_half_is_checked_on_its_port_1_functions():
    from runtime.host import controller
    from runtime.host.test_fabric_ssh import cluster
    raw = controller.model_site(cluster(4), QWEN, "itest", (2, 3))
    for row in raw["hosts"]:
        row["model"] = "/srv/sparkring/test/checkpoints/model"
    row = installer.make_lock(QWEN, raw, "1" * 40, "2" * 64)["site"]["ranks"][1]
    value = facts(row)
    # The probe's top-level fields describe port 0, which faces Spark 0, not the partner.
    value.update(fabric_ip="198.18.4.1", interface="enp1s0f0np0")
    value["rdma"] = [{"device": "rocep1s0f0", "netdev": "enp1s0f0np0", "active": True, "mtu": 9000, "rdma_mtu": 4096,
                      "ips": ["198.18.4.1"]}]
    value["rdma"] += [{"device": device, "netdev": netdev, "active": True, "mtu": 9000, "rdma_mtu": 4096, "ips": [ip]}
                      for device, netdev, ip in (("rocep1s0f1", "enp1s0f1np1", "198.18.3.2"),
                                                 ("roceP2p1s0f1", "enP2p1s0f1np1", "198.18.103.2"))]
    runner.check_facts(value, row)
    value["rdma"][1]["ips"] = ["198.18.9.2"]
    with pytest.raises(ValueError, match="mapping differs"):
        runner.check_facts(value, row)


def test_only_a_ring_half_parks_the_ring_mesh(tmp_path, monkeypatch):
    from runtime.host import native_mesh
    calls = []
    monkeypatch.setattr(native_mesh, "park_local", lambda: calls.append("park") or {"ok": True})
    monkeypatch.setattr(native_mesh, "parked_local", lambda: calls.append("check") or {"ok": True})
    lock = {"id": "fixture", "selection": {}, "site": {"workspace": str(tmp_path), "ranks": [{}], "placement": [2, 3]}}
    (tmp_path / ".installer-owner.json").write_text(json.dumps({"deployment": "fixture"}))
    monkeypatch.setattr(installer, "validate", lambda _: lock)
    assert host.perform("ring-park", lock, 0) == {"ok": True}
    assert host.perform("ring-parked", lock, 0) == {"ok": True}
    assert calls == ["park", "check"]
    del lock["site"]["placement"]
    with pytest.raises(ValueError, match="Only a deployment on part of the fabric parks"):
        host.perform("ring-park", lock, 0)


def inspection(spec):
    image = {"Id": spec.image_id, "Os": "linux", "Architecture": "arm64", "Config": {"Env": [], "Labels": {}}}
    expected = expected_inspection(spec, image, backend="compose")
    if "io.sparkring.image-lock" in spec.labels:
        from runtime.common import loader_policy
        expected["host_config"]["SecurityOpt"] = [loader_policy.inspection_option() if option.startswith("seccomp=") else option
                                                  for option in spec.security_opt]
    info = {"Id": "container-id", "Image": spec.image_id, "State": {"Running": False},
            "Config": {"Cmd": expected["cmd"], "Entrypoint": expected["entrypoint"],
                       "Env": [key + "=" + value for key, value in expected["env"].items()],
                       "Labels": expected["labels"], "Healthcheck": expected["healthcheck"],
                       "WorkingDir": expected["working_dir"], "User": expected["user"]},
            "HostConfig": expected["host_config"],
            "Mounts": [dict(Destination=key, **value) for key, value in expected["mounts"].items()]}
    return info, image


@pytest.mark.parametrize("profile", [GLM, QWEN])
@pytest.mark.parametrize("change", ["none", "image", "label", "command", "mount", "extra-device", "privileged"])
def test_container_ownership_is_more_than_a_name(profile, change, monkeypatch):
    lock = installer.make_lock(profile, site(), "1" * 40, "2" * 64)
    spec = installer.specifications(lock)[0]
    info, image = inspection(spec)
    monkeypatch.setattr(compose, "check_project_containers", lambda *a, **k: None)
    if change == "none":
        assert host.owned(spec, info, image) == info
        return
    if change == "image":
        info["Image"] = "sha256:" + "0" * 64
    elif change == "label":
        info["Config"]["Labels"][compose.LABEL] = "foreign"
    elif change == "command":
        info["Config"]["Cmd"].append("--different-runtime")
    elif change == "mount":
        info["Mounts"][0]["RW"] = True
    elif change == "extra-device":
        info["HostConfig"]["Devices"].append({"PathOnHost": "/dev/other"})
    else:
        info["HostConfig"]["Privileged"] = True
    with pytest.raises(ValueError, match="refusing adoption"):
        host.owned(spec, info, image)


@pytest.mark.parametrize("running", [False, True])
@pytest.mark.parametrize("statistics", [False, True])
def test_a_model_starts_from_cleared_host_memory(running, statistics, tmp_path, monkeypatch):
    lock = installer.make_lock(QWEN, site(), "1" * 40, "2" * 64)
    lock["site"]["workspace"] = str(tmp_path / "workspace")
    (tmp_path / "workspace").mkdir()
    (tmp_path / "workspace/.installer-owner.json").write_text(json.dumps({"deployment": lock["id"]}))
    spec = installer.specifications(lock, only_rank=0)[0]
    if statistics:
        from dataclasses import replace
        from runtime.common.container_spec import Bind
        spec = replace(spec, mounts=(*spec.mounts, Bind(str(tmp_path / "volatile-stats"), "/run/sparkring/stats")))
        monkeypatch.setattr(installer, "specifications", lambda *args, **kwargs: [spec])
    info, image = inspection(spec)
    info["State"]["Running"] = running
    events = []
    replies = {("systemctl", "is-enabled"): "enabled\n", ("nvidia-ctk", "cdi"): "nvidia.com/gpu=0\nnvidia.com/gpu=all\n"}
    monkeypatch.setattr(host, "run", lambda argv, **kwargs: events.append(argv) or SimpleNamespace(
        returncode=0, stdout=replies.get(tuple(argv[:2]), "")))
    monkeypatch.setattr(installer, "validate", lambda value: value)
    monkeypatch.setattr(host, "image_info", lambda lock: image)
    monkeypatch.setattr(host, "container", lambda spec: info)
    monkeypatch.setattr(host, "owned", lambda spec, value, image: value)
    monkeypatch.setattr(host, "admit_image", lambda lock: {})
    monkeypatch.setattr(host, "verify_model", lambda *a, **k: None)
    monkeypatch.setattr(host, "check_runtime_binding", lambda *a, **k: None)
    monkeypatch.setattr(host.toolchain_profiles, "verify_model_paths", lambda *a: None)
    monkeypatch.setattr(compose, "check_project_containers", lambda *a, **k: None)
    monkeypatch.setattr(compose, "check_equivalence", lambda *a, **k: None)
    assert host.perform("start", lock, 0) == {"ok": True}
    if statistics:
        assert (tmp_path / "volatile-stats").is_dir()
    if running:
        assert events == []
        return
    assert events == [["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                      ["systemctl", "is-enabled", "nvidia-cdi-refresh.service"], ["nvidia-ctk", "cdi", "list"],
                      ["sync"], ["sysctl", "-q", "-w", "vm.drop_caches=3", "vm.compact_memory=1"],
                      ["docker", "start", info["Id"]]]


@pytest.mark.parametrize("state", ["ready", "disabled", "missing", "refresh-fails"])
def test_gpu_cdi_specification_survives_reboots_and_systemd_reloads(state, monkeypatch):
    """The GPU reaches model containers through CDI, which a systemd reload keeps."""
    listing = {"ready": ["nvidia.com/gpu=all"], "disabled": ["nvidia.com/gpu=all"],
               "missing": ["", "nvidia.com/gpu=0\nnvidia.com/gpu=all"], "refresh-fails": ["", ""]}[state]
    enabled = "disabled\n" if state == "disabled" else "enabled\n"
    events = []

    def run(argv, **kwargs):
        events.append(argv)
        if argv[:2] == ["nvidia-ctk", "cdi"]:
            return SimpleNamespace(returncode=0, stdout=listing.pop(0))
        return SimpleNamespace(returncode=0, stdout=enabled if argv[1] == "is-enabled" else "")

    monkeypatch.setattr(host, "run", run)
    if state == "refresh-fails":
        with pytest.raises(ValueError, match="nvidia-ctk cdi generate"):
            host.ensure_gpu_cdi_spec()
    else:
        host.ensure_gpu_cdi_spec()
    unit = "nvidia-cdi-refresh.service"
    expected = [["systemctl", "is-enabled", unit]]
    if state == "disabled":
        expected.append(["systemctl", "enable", unit])
    expected.append(["nvidia-ctk", "cdi", "list"])
    if state in ("missing", "refresh-fails"):
        expected += [["systemctl", "start", unit], ["nvidia-ctk", "cdi", "list"]]
    assert events == expected


@pytest.mark.parametrize("selinux", [False, True])
def test_daemon_empty_capabilities_and_nvidia_selinux_default(selinux, monkeypatch):
    lock = installer.make_lock(QWEN, site(), "1" * 40, "2" * 64)
    spec = installer.specifications(lock)[0]
    info, image = inspection(spec)
    info["HostConfig"].update(CapAdd=None, SecurityOpt=["label=disable"])
    monkeypatch.setattr(compose, "check_project_containers", lambda *a, **k: None)
    monkeypatch.setattr(host, "run", lambda *a, **k: SimpleNamespace(stdout=json.dumps(["name=selinux"] if selinux else ["name=apparmor", "name=seccomp,profile=builtin"])))
    if selinux:
        with pytest.raises(ValueError, match="refusing adoption"):
            host.owned(spec, info, image)
    else:
        assert host.owned(spec, info, image) is info
    # Extra policies remain a mismatch even on a host without SELinux.
    info["HostConfig"]["SecurityOpt"].append("apparmor=unconfined")
    with pytest.raises(ValueError, match="refusing adoption"):
        host.owned(spec, info, image)


def served_copy(tmp_path, monkeypatch, name="models/qwen"):
    """A named exact copy served in place, verified once, with Linux-style stat fast paths."""
    data = contents()
    folder = plain_folder(tmp_path / name, data, required(data))
    env = environment(tmp_path, monkeypatch, reuse=True, model=folder)
    monkeypatch.setattr(host, "POSIX_STATS", True)
    assert env.call("model") == {"ok": True}
    return env, folder


def touch(path, seconds=1):
    info = os.stat(path)
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + seconds * 10**9))


def test_verify_rehashes_only_changed_entries(tmp_path, monkeypatch):
    env, folder = served_copy(tmp_path, monkeypatch)
    receipt_path = env.state / "model.json"
    hashed = []
    original = host._hash_files
    monkeypatch.setattr(host, "_hash_files", lambda root, recorded: hashed.append(sorted(recorded)) or original(root, recorded))
    host.verify_model(env.lock, env.row, receipt_path)
    assert hashed == []
    # A new modification time with unchanged content re-hashes only that file.
    touch(folder / "config.json")
    saved = receipt_path.read_bytes()
    receipt = host.verify_model(env.lock, env.row, receipt_path)
    assert hashed == [["config.json"]]
    assert receipt["file_stats"]["config.json"] == host.model_file_stats(folder, required(env.data), in_place=True)["config.json"]
    assert receipt_path.read_bytes() == saved
    # Changed content of the same size is found; the unchanged files are not read.
    (folder / SHARDS[0]).write_bytes(env.data[SHARDS[0]].upper())
    touch(folder / SHARDS[0], 2)
    with pytest.raises(ValueError, match=r"differs from its recorded files \(model-00001-of-00002.safetensors\); "
                                         "SparkRing does not change it"):
        host.verify_model(env.lock, env.row, receipt_path)
    assert hashed[-1] == ["config.json", SHARDS[0]]
    # Unknown receipt keys and receipt entries outside the pinned names are ignored.
    (folder / SHARDS[0]).write_bytes(env.data[SHARDS[0]])
    document = json.loads(receipt_path.read_text())
    document.update(sources=[{"path": "/elsewhere"}], extra="ignored")
    document["files"]["README.md"] = "0" * 64
    host.verify_model(env.lock, env.row, receipt_path, receipt=document)


def test_receipt_refresh_writes_only_the_ranks_own_receipt(tmp_path, monkeypatch):
    env, folder = served_copy(tmp_path, monkeypatch)
    receipt_path, record = env.state / "model.json", host._checkpoint_record(env.row["model"])
    touch(folder / "config.json")
    current = host.model_file_stats(folder, required(env.data), in_place=True)
    saved, saved_record = receipt_path.read_bytes(), record.read_bytes()
    host.verify_model(env.lock, env.row, receipt_path)
    assert (receipt_path.read_bytes(), record.read_bytes()) == (saved, saved_record)
    host.verify_model(env.lock, env.row, receipt_path, refresh=True)
    for path in (receipt_path, record):
        assert json.loads(path.read_text())["file_stats"] == current
    hashed = []
    original = host._hash_files
    monkeypatch.setattr(host, "_hash_files", lambda root, recorded: hashed.append(sorted(recorded)) or original(root, recorded))
    assert env.call("model-check") == {"ok": True} and hashed == []
    # Receipt reuse reads another deployment's receipt and never rewrites it.
    previous = tmp_path / "previous"
    (previous / "installer").mkdir(parents=True)
    (previous / ".installer-owner.json").write_text(json.dumps({"deployment": "e" * 64}))
    shutil.copyfile(receipt_path, previous / "installer/model.json")
    theirs = (previous / "installer/model.json").read_bytes()
    receipt_path.unlink()
    touch(folder / "tokenizer.json")
    assert env.call("model-reuse-receipt", {"workspace": str(previous), "deployment": "e" * 64}) == {"reused": True}
    assert (previous / "installer/model.json").read_bytes() == theirs
    assert json.loads(receipt_path.read_text())["file_stats"] == host.model_file_stats(folder, required(env.data), in_place=True)
    # A copy served in place that lost a file is refused, never repaired.
    receipt_path.unlink()
    (folder / "tokenizer.json").rename(tmp_path / "tokenizer.json")
    with pytest.raises(ValueError, match="SparkRing does not change it"):
        env.call("model-reuse-receipt", {"workspace": str(previous), "deployment": "e" * 64})


def owned_workspace(root, deployment, receipt):
    """A retained deployment's workspace holding its checkpoint receipt; returns the receipt path."""
    path = root / "installer/model.json"
    path.parent.mkdir(parents=True)
    if deployment is not None:
        (root / ".installer-owner.json").write_text(json.dumps({"deployment": deployment}))
    path.write_text(json.dumps(receipt, indent=2) + "\n")
    return path


def receipt_for(data, folder, names, **changes):
    return {"repository": REPOSITORY, "revision": REVISION, "path": str(folder),
            "files": {name: changes.get(name, sha256(data[name])) for name in names},
            "file_stats": {name: place.stats(os.lstat(folder / name)) for name in names},
            "origin": "operator-declared-verified-copy"}


@linux
def test_other_receipts_are_refreshed_only_for_verified_inodes(tmp_path, monkeypatch):
    env = environment(tmp_path, monkeypatch)
    data = env.data
    user = plain_folder(tmp_path / "var/tmp/models/qwen", data)
    other = plain_folder(tmp_path / "var/tmp/models/other", data, weights(data))
    workspaces = tmp_path / "srv/sparkring/tp2"
    served = owned_workspace(workspaces / "qwen-a", "a" * 64, receipt_for(data, user, sorted(data)))
    stale = owned_workspace(workspaces / "qwen-b", "b" * 64, receipt_for(data, user, required(data), **{SHARDS[0]: "0" * 64}))
    elsewhere = owned_workspace(workspaces / "qwen-c", "c" * 64, receipt_for(data, other, weights(data)))
    unowned = owned_workspace(workspaces / "qwen-d", None, receipt_for(data, user, required(data)))
    claimed = owned_workspace(workspaces / "qwen-e", "e" * 64, receipt_for(data, user, required(data)))
    record = host._checkpoint_record(str(user))
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(receipt_for(data, user, sorted(data))))
    untouched = {path: path.read_bytes() for path in (elsewhere, unowned, claimed)}
    before = {path: json.loads(path.read_text()) for path in (served, stale, record)}
    files = {name: entry("link" if name in weights(data) else "copy", user / name, data, name) for name in required(data)}
    # Linking sets the change time from the kernel's coarse clock; let it move past the files' creation.
    time.sleep(0.05)
    listed = [str(served), str(stale), str(elsewhere), str(unowned), {"path": str(claimed), "deployment": "f" * 64}]
    result = env.call("model-adopt", {"files": files, "receipts": listed, "tolerance_bytes": 0})
    assert result["complete"] and sorted(result["refreshed"]) == sorted([str(served), str(stale), str(record)])
    for path, document in before.items():
        after = json.loads(path.read_text())
        assert {key: value for key, value in after.items() if key != "file_stats"} == {
            key: value for key, value in document.items() if key != "file_stats"}
        for name, recorded in document["file_stats"].items():
            refreshed = name in weights(data) and document["files"][name] == sha256(data[name])
            expected = place.stats(os.lstat(user / name)) if refreshed else recorded
            assert after["file_stats"][name] == expected, (path, name)
            assert (after["file_stats"][name] != recorded) is refreshed
    assert {path: path.read_bytes() for path in untouched} == untouched
    # The refreshed deployment's receipt again describes its files, so it verifies without hashing.
    row = {**env.row, "model": str(user), "reuse_verified_model": True}
    hashed = []
    original = host._hash_files
    monkeypatch.setattr(host, "_hash_files", lambda root, recorded: hashed.append(sorted(recorded)) or original(root, recorded))
    host.verify_model(env.lock, row, served)
    assert hashed == []


def test_reused_copy_that_differs_is_reported_not_repaired(tmp_path, monkeypatch):
    data = contents()
    changed = {"config.json": data["config.json"].upper()}
    folder = plain_folder(tmp_path / "models/qwen", data, required(data), changed=changed)
    env = environment(tmp_path, monkeypatch, reuse=True, model=folder)
    monkeypatch.setattr(host, "fetch_model", lambda *a, **k: pytest.fail("download into a copy SparkRing does not own"))
    monkeypatch.setattr(host, "adopt_model", lambda *a, **k: pytest.fail("placement into a copy SparkRing does not own"))
    monkeypatch.setattr(host, "run", lambda argv, **k: pytest.fail(f"command for a copy SparkRing does not own: {argv}"))
    before = tree_state(folder)
    with pytest.raises(ValueError, match=r"Checkpoint at .* differs from the pinned revision in config.json; "
                                         "SparkRing does not change it"):
        env.call("model")
    assert changes(before, tree_state(folder)) == {}
    assert not (env.state / "model.json").exists()


def test_missing_named_copy_is_not_created(tmp_path, monkeypatch):
    folder = tmp_path / "models/absent"
    env = environment(tmp_path, monkeypatch, reuse=True, model=folder)
    monkeypatch.setattr(host, "run", lambda argv, **k: pytest.fail(f"command for a missing copy: {argv}"))
    for operation in ("model", "model-transfer-prepare"):
        document = None if operation == "model" else {"repository": REPOSITORY, "revision": REVISION, "files": {}, "sizes": {}}
        with pytest.raises(ValueError, match=r"does not exist; SparkRing does not create it|serves .* in place; "
                                             "SparkRing never writes into a copy it did not create"):
            env.call(operation, document)
    assert not folder.exists() and not folder.parent.exists()


@pytest.mark.skipif(os.name != "posix", reason="Linux ctime is the change-detection contract")
def test_restoring_mtime_cannot_hide_a_linux_checkpoint_edit(tmp_path):
    path = tmp_path / "weights.safetensors"
    path.write_bytes(b"original")
    before = host.model_file_stats(tmp_path)
    metadata = path.stat()
    path.write_bytes(b"modified")
    os.utime(path, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))
    assert host.model_file_stats(tmp_path) != before


def test_native_receipt_reads_keep_binary_output(monkeypatch):
    calls = []
    def observe(image, release, *, run):
        result = run(["docker", "run", "--entrypoint", "/bin/cat", image, "/receipt"], capture_output=True)
        assert result.stdout == b"raw receipt"
        return {"verified": True}
    def command(argv, **kwargs):
        calls.append(kwargs)
        assert kwargs["text"] is False
        return SimpleNamespace(stdout=b"raw receipt")
    monkeypatch.setattr(host.glm_native_candidate, "observe", observe)
    monkeypatch.setattr(host, "run", command)
    assert host.admit_image(installer.make_lock(GLM, site(), "1" * 40, "2" * 64)) == {"verified": True}
    assert len(calls) == 1


def test_status_runner_reaches_verified_observation_producer(monkeypatch):
    current = object.__new__(runner.Runner)
    current.lock = installer.make_lock(QWEN, site(), "1" * 40, "2" * 64)
    row = current.lock["site"]["ranks"][0]
    observed = {"schema": "sparkring-model-observation/v1", "container_id": "observed", "deployment_id": current.lock["id"]}
    calls = []
    monkeypatch.setattr(runner, "ssh", lambda *a, **kw: "True\n")
    current.remote = lambda rank, operation: calls.append((rank, operation)) or observed
    result = current._call(row["host"], ["installer", "status", "0"], 30)
    assert json.loads(result["stdout"]) == observed
    assert calls == [(0, "status")]


def test_status_ownership_failure_never_falls_back_to_a_name_lookup(monkeypatch):
    current = object.__new__(runner.Runner)
    current.lock = installer.make_lock(QWEN, site(), "1" * 40, "2" * 64)
    row = current.lock["site"]["ranks"][0]
    calls = []
    monkeypatch.setattr(runner, "ssh", lambda *a, **kw: calls.append(a) or "True\n")
    def refuse(*args):
        raise ValueError("Container specification mismatch")
    current.remote = refuse
    result = current._call(row["host"], ["installer", "status", "0"], 30)
    assert result["returncode"] == 1 and len(calls) == 1


def test_existing_workload_is_rejected_before_download_but_own_container_can_resume():
    lock = installer.make_lock(GLM, site(), "1" * 40, "2" * 64)
    value = {"gpu_containers": [], "gpu_process_ancestors": []}
    runner.check_workloads(value, lock, 0)
    value["gpu_process_ancestors"] = [[123, 1]]
    with pytest.raises(ValueError, match="no assets were downloaded"):
        runner.check_workloads(value, lock, 0)
    value["gpu_containers"] = [{"name": "sr-local-test-r0", "image": lock["selection"]["image_id"],
                                "pid": 123, "labels": {compose.LABEL: lock["id"]}}]
    runner.check_workloads(value, lock, 0)
    value["gpu_process_ancestors"].append([999, 1])
    with pytest.raises(ValueError, match="Another GPU workload"):
        runner.check_workloads(value, lock, 0)


def test_model_inventory_requires_every_weight_shard_and_detects_changes(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"tensor": "part.safetensors"}}))
    with pytest.raises(ValueError, match="missing indexed"):
        host.model_files(tmp_path)
    (tmp_path / "part.safetensors").write_bytes(b"original")
    first = host.model_files(tmp_path)
    (tmp_path / "part.safetensors").write_bytes(b"changed")
    assert host.model_files(tmp_path)["part.safetensors"] != first["part.safetensors"]
    # With the required names, a SparkRing directory holds exactly them; a copy served in
    # place may also hold its optional names and its download client's metadata.
    names = ["config.json", "model.safetensors.index.json", "part.safetensors"]
    assert sorted(host.model_files(tmp_path, names)) == names
    (tmp_path / "README.md").write_text("notes")
    (tmp_path / ".cache/huggingface/download").mkdir(parents=True)
    (tmp_path / ".cache/huggingface/download/part.safetensors.metadata").write_text("record")
    with pytest.raises(host.NameSetError, match="also holds .cache/huggingface/download/part.safetensors.metadata, README.md"):
        host.model_files(tmp_path, names)
    assert sorted(host.model_files(tmp_path, names, in_place=True, optional=["README.md"])) == names
    with pytest.raises(host.NameSetError, match="also holds README.md"):
        host.model_file_stats(tmp_path, names, in_place=True)
    (tmp_path / "part.safetensors").unlink()
    with pytest.raises(host.NameSetError, match="lacks part.safetensors"):
        host.model_file_stats(tmp_path, names, in_place=True, optional=["README.md"])


def test_source_bootstrap_checks_bundle_commit_and_owner(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    def git(*args, cwd=repo):
        return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()
    git("init", "-q")
    git("config", "user.name", "Offline test")
    git("config", "user.email", "offline@example.invalid")
    (repo / "tracked").write_text("fixture")
    git("add", "tracked")
    git("commit", "-qm", "fixture")
    bundle = tmp_path / "source.bundle"
    git("bundle", "create", str(bundle), "HEAD")
    data = bundle.read_bytes()
    workspace = tmp_path / "workspace"
    source = workspace / "source"
    argv = [sys.executable, "-I", "-c", runner.SOURCE, str(workspace), str(source), git("rev-parse", "HEAD"),
            "a" * 64, hashlib.sha256(data).hexdigest()]
    result = subprocess.run([*argv, "install"], input=data, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert subprocess.run([*argv, "check"], capture_output=True).returncode == 0
    # Repeated installation verifies and reuses the exact checkout.
    assert subprocess.run([*argv, "install"], input=data, capture_output=True).returncode == 0
    (source / "tracked").write_text("local edit")
    changed = subprocess.run([*argv, "check"], capture_output=True)
    assert changed.returncode != 0
    assert b"Host source changed" in changed.stderr
    wrong_owner = copy.copy(argv)
    wrong_owner[-2] = "b" * 64
    assert subprocess.run([*wrong_owner, "check"], capture_output=True).returncode != 0


def test_status_does_not_write_workspace(tmp_path, monkeypatch):
    # Stop early on a missing recorded image; status must not create state dirs.
    lock = installer.make_lock(QWEN, site(), "1" * 40, "2" * 64)
    lock["site"]["workspace"] = str(tmp_path)
    (tmp_path / ".installer-owner.json").write_text(json.dumps({"deployment": lock["id"]}))
    monkeypatch.setattr(installer, "validate", lambda value: value)
    monkeypatch.setattr(host, "image_info", lambda *a: (_ for _ in ()).throw(ValueError("missing image")))
    with pytest.raises(ValueError, match="missing image"):
        host.perform("status", lock, 0)
    assert not (tmp_path / "installer").exists()


def test_smoke_request_settings_come_from_the_serving_profile():
    from scripts import installer_host
    assert installer_host.smoke_request({"profile": "glm53-flash-nvfp4-spark-tp4"}) == {
        "chat_template_kwargs": {"reasoning_effort": "low"}}
    assert installer_host.smoke_request({"profile": "qwen38-flash-next-qad-tp4"}) == {
        "chat_template_kwargs": {"enable_thinking": False}}


def test_pinned_differences_name_stale_or_missing_files():
    from scripts import installer_host
    manifest = installer_host.checksum_manifest("mimo-v26-flash-mopd-tp4")
    pins = dict(reversed(line.split(maxsplit=1)) for line in manifest.read_text().splitlines())
    assert installer_host.pinned_differences("mimo-v26-flash-mopd-tp4", pins) == []
    stale = {**pins, "dflash/config.json": "0" * 64}
    stale.pop("tokenizer.json")
    assert installer_host.pinned_differences("mimo-v26-flash-mopd-tp4", stale) == ["dflash/config.json", "tokenizer.json"]
    assert installer_host.checksum_manifest("qwen38-flash-next-qad-tp4").name == "SHA256SUMS"
    # The profile's own file lists its default checkpoint; another checkpoint of
    # its table is checked against its pin manifest instead.
    assert installer_host.checksum_manifest("qwen38-flash-next-tp2", "60215d26cf5e42c2db6128774032d57fc62678da").name == "SHA256SUMS"
    assert installer_host.checksum_manifest("qwen38-flash-next-tp2", "629bc3218833a38b475b719f34aa571666f4a03e") is None
    # The SparkCache profiles pin their own revision; each keeps its own file.
    cache = installer_host.checksum_manifest("qwen38-flash-next-tp2-sparkcache")
    assert cache.parent.name == "qwen38-flash-next-tp2-sparkcache"


def test_checkpoint_hashes_are_remembered_only_for_an_unchanged_tree(tmp_path, monkeypatch):
    from scripts import installer_host
    monkeypatch.setattr(installer_host, "CHECKPOINTS", tmp_path / "records")
    monkeypatch.setattr(installer_host, "POSIX_STATS", True)
    card = {"model_repository": "owner/model", "model_revision": "a" * 40}
    receipt = {"repository": "owner/model", "revision": "a" * 40, "path": "/models/m",
               "files": {"config.json": "1" * 64}, "file_stats": {"config.json": [1, 2, 3, 4, 5]}}
    installer_host.remember_checkpoint(receipt)
    assert installer_host.remembered_checkpoint(card, "/models/m", receipt["file_stats"]) == receipt["files"]
    assert installer_host.remembered_checkpoint(card, "/models/m", {"config.json": [1, 2, 3, 4, 6]}) is None
    assert installer_host.remembered_checkpoint(card, "/models/other", receipt["file_stats"]) is None
    assert installer_host.remembered_checkpoint({**card, "model_revision": "b" * 40}, "/models/m", receipt["file_stats"]) is None


class Hub:
    """``host.run`` for Docker: inspections answer from ``containers``; ``run`` writes pinned files into the staging mount.

    ``fail_after`` makes a download stop after that many files, as a dropped
    connection does. Every ``docker run`` argv is kept in ``runs``.
    """

    def __init__(self, data, *, containers=(), fail_after=None):
        self.data, self.containers, self.fail_after = data, set(containers), fail_after
        self.commands, self.runs = [], []

    def __call__(self, argv, **kwargs):
        self.commands.append(argv)
        assert argv[0] == "docker"
        if argv[1:3] == ["container", "inspect"]:
            return SimpleNamespace(returncode=0 if argv[3] in self.containers else 1, stdout="")
        if argv[1:3] == ["image", "inspect"]:
            return SimpleNamespace(returncode=0, stdout="[]")
        assert argv[1] == "run"
        self.runs.append(argv)
        mount = dict(item.split("=", 1) for item in argv[argv.index("--mount") + 1].split(","))
        names = argv[argv.index(IMAGE) + 5:]
        for count, name in enumerate(names):
            if self.fail_after is not None and count >= self.fail_after:
                raise host.CommandError(1, argv, "", "connection reset")
            write(Path(mount["src"]) / name, self.data[name])
        return SimpleNamespace(returncode=0, stdout="")


@linux
def test_interrupted_checkpoint_download_resumes_in_its_staging_directory(tmp_path, monkeypatch):
    env = environment(tmp_path, monkeypatch)
    hub = Hub(env.data, fail_after=2)
    monkeypatch.setattr(host, "run", hub)
    # The failure names the client's last error line and what the next run does, not the docker argv.
    with pytest.raises(ValueError, match=r"^Downloading 8 files from huggingface\.co failed: connection reset\. "
                                         "Nothing was placed for those files; files the download completed are placed "
                                         r"by the next run\. Check that Node 0 reaches huggingface\.co, then repeat "
                                         r"the command\.$"):
        env.call("model")
    assert not (env.state / "model.json").exists() and os.listdir(env.model) == []
    hub.fail_after = None
    assert env.call("model") == {"ok": True}
    first = hub.runs[0][hub.runs[0].index(IMAGE) + 5:]
    assert first == required(env.data)
    # The two files the interrupted download completed are placed, not downloaded again.
    assert hub.runs[1][hub.runs[1].index(IMAGE) + 5:] == first[2:]
    receipt = json.loads((env.state / "model.json").read_text())
    assert receipt["origin"] == "pinned-hub-download" and receipt["fetched"] == required(env.data)
    assert not (state_directory(env.model) / "fetch").exists()
    assert sorted(journal(env.model)) == required(env.data)


@linux
@pytest.mark.parametrize("case", ["files", "state-without-owner", "download-record"])
def test_nonempty_checkpoint_destination_not_created_by_sparkring_is_refused(tmp_path, monkeypatch, case):
    env = environment(tmp_path, monkeypatch)
    env.model.mkdir(parents=True)
    (env.model / "notes.txt").write_text("not a download")
    if case == "state-without-owner":
        state_directory(env.model).mkdir(mode=0o700)
    if case == "download-record":
        env.state.mkdir()
        (env.state / "model-download.json").write_text(json.dumps(
            {"deployment": DEPLOYMENT, "path": str(env.model), "repository": REPOSITORY, "revision": REVISION}))
    monkeypatch.setattr(host, "run", lambda *a, **k: pytest.fail("download into a directory SparkRing did not create"))
    with pytest.raises(ValueError, match="is not empty and was not created by SparkRing"):
        env.call("model")
    assert os.listdir(env.model) == ["notes.txt"] and (env.model / "notes.txt").read_text() == "not a download"


@linux
@pytest.mark.parametrize("existing", [False, True])
def test_second_download_into_a_directory_is_refused_while_the_first_container_exists(tmp_path, monkeypatch, existing):
    env = environment(tmp_path, monkeypatch)
    name = host.fetch_container(env.model)
    hub = Hub(env.data, containers=[name] if existing else [], fail_after=0)
    monkeypatch.setattr(host, "run", hub)
    if existing:
        # An interrupted installer session leaves its download container running.
        with pytest.raises(ValueError, match="still in progress in container " + name):
            env.call("model")
        assert hub.runs == []
    else:
        with pytest.raises(ValueError, match="from huggingface.co failed: connection reset"):
            env.call("model")
        assert hub.runs[0][hub.runs[0].index("--name") + 1] == name
    inspected = [argv for argv in hub.commands if argv[1:3] == ["container", "inspect"]]
    assert inspected and all(argv[3] == name for argv in inspected)


@linux
@pytest.mark.parametrize("staged", [False, True])
def test_resumed_download_needs_only_the_rest_of_its_storage_allowance(tmp_path, monkeypatch, staged):
    from runtime.host import checkpoint_plan
    env = environment(tmp_path, monkeypatch)
    if staged:
        monkeypatch.setattr(host, "run", Hub(env.data, fail_after=2))
        with pytest.raises(ValueError, match="from huggingface.co failed: connection reset"):
            env.call("model")
    monkeypatch.setattr(host, "run", lambda argv, **k: pytest.fail("download without free space") if argv[1] == "run"
                        else SimpleNamespace(returncode=1, stdout=""))
    monkeypatch.setattr(host.shutil, "disk_usage", lambda path: SimpleNamespace(total=1 << 40, used=0, free=1000))
    observed = []
    original = checkpoint_plan.required_space
    monkeypatch.setattr(checkpoint_plan, "required_space",
                        lambda written, **kwargs: observed.append(sorted(written)) or original(written, **kwargs))
    with pytest.raises(ValueError, match="needs .* GiB free on the filesystem of .*; 0.0 GiB is free. Free space, then "
                                         "repeat sudo sparkring install. The running model has not been stopped."):
        env.call("model")
    names = required(env.data)[2:] if staged else required(env.data)
    # Only the files still to be written count, each at its pinned size.
    assert observed == [sorted(len(env.data[name]) for name in names)]
    if staged:
        assert sorted(journal(env.model)) == required(env.data)[:2]


def test_command_errors_name_the_program_and_its_last_output_lines_not_its_arguments():
    argv = ["docker", "--context", "default", "run", "--rm", "--mount", "type=bind,src=/srv/x/fetch,dst=/fetch",
            "sha256:" + "a" * 64, "-c", "print(1)", "owner/model", "a" * 40, *[f"model-{n:05d}.safetensors" for n in range(40)]]
    error = host.CommandError(1, argv, "", "Traceback (most recent call last):\n  ...\nhttpx.ConnectError: [Errno 101] "
                              "Network is unreachable\n")
    assert str(error) == ("docker run exited with status 1: Traceback (most recent call last): | ... | "
                          "httpx.ConnectError: [Errno 101] Network is unreachable")
    assert error.lines(1) == ["httpx.ConnectError: [Errno 101] Network is unreachable"]
    assert str(host.CommandError(2, ["nvidia-smi", "--query-compute-apps=pid"], "", "")) == \
        "nvidia-smi exited with status 2"


def test_rank_operations_run_with_umask_0022():
    # Files a rank operation copies into a checkpoint directory get mode 0644 whatever the SSH session's umask.
    assert runner.HOST.splitlines()[:2] == ["import base64,hashlib,json,os,pathlib,subprocess,sys,tarfile", "os.umask(0o022)"]


@pytest.mark.parametrize("user", ["code", "root", None])
def test_every_rank_operation_runs_under_sudo_when_the_ssh_user_is_not_root(user, monkeypatch, tmp_path):
    raw = site()
    for number, row in enumerate(raw["hosts"]):
        row["host"] = f"{user}@spark{number}" if user else f"spark{number}"
    lock = installer.make_lock(QWEN, raw, "1" * 40, "2" * 64)
    current = object.__new__(runner.Runner)
    current.lock, current.directory = lock, tmp_path
    (tmp_path / "source.bundle").write_bytes(b"bundle")
    calls = []

    def ssh(target, argv, **kwargs):
        calls.append(argv)
        if "is_dir()" in " ".join(argv):
            return "True\n"
        return "ok\n" if runner.SOURCE in argv else '{"ok": true}'
    monkeypatch.setattr(runner, "ssh", ssh)
    actions = [action for phase in installer.operation_plan(lock, "up")["phases"] for action in phase["actions"]]
    phases = {action["argv"][1] for action in actions} | {action["verify"]["argv"][1] for action in actions if "verify" in action}
    operations = sorted(phases - {"prerequisites"} | {
        "source-check", "model-adopt", "model-fetch", "model-transfer-manifest", "model-transfer-prepare",
        "model-transfer-complete", "model-reuse-receipt", "model-settled", "status"})
    assert "model-settled" in phases
    expected = [] if user == "root" else ["sudo", "-n"]
    for operation in operations:
        calls.clear()
        result = current._call(lock["site"]["ranks"][1]["host"], ["installer", operation, "1"], 30)
        assert result["returncode"] == 0, (operation, result["stderr"])
        assert calls and all(argv[:len(expected)] == expected and argv[len(expected)] == "python3" for argv in calls), (
            operation, calls)
    # The host probe reads the SSH session's address, which sudo does not keep, so it runs as the login user.
    calls.clear()
    monkeypatch.setattr(runner, "check_facts", lambda facts, row: None)
    monkeypatch.setattr(runner, "check_workloads", lambda *a, **k: None)
    monkeypatch.setattr(runner, "ssh", lambda target, argv, **kwargs: calls.append(argv) or "{}")
    current._call(lock["site"]["ranks"][1]["host"], ["installer", "prerequisites", "1"], 30)
    assert calls[0][0] == "python3"


STARTUP_LOG = [
    "(APIServer pid=7) INFO 09-27 07:32:34 [api_server.py:1851] vLLM API server version 0.11.0",
    "(Worker_TP0 pid=393) INFO 09-27 07:32:40 [gpu_model_runner.py:2602] Starting to load model /model...",
    "\rLoading safetensors checkpoint shards:   0% Completed | 0/131 [00:00<?, ?it/s]"
    "\rLoading safetensors checkpoint shards:  32% Completed | 42/131 [01:10<02:28,  1.7s/it]",
]


@pytest.mark.parametrize(("lines", "phase"), [
    (STARTUP_LOG, "loading weights (shard 42/131)"),
    (STARTUP_LOG[:2], "loading weights"),
    (["INFO [default_loader.py:560] Loading weights took 183.90 seconds",
      "INFO [model_runner.py:444] Model loading took 74.59 GiB memory and 218.08 seconds"], "weights loaded"),
    (["INFO [backends.py:548] Dynamo bytecode transform time: 12.1 s"], "compiling kernels"),
    (["INFO [monitor.py:34] torch.compile takes 41.5 s in total"], "compiling kernels"),
    (["[Autotuner]: Autotuning process starts ..."], "tuning kernels"),
    (["INFO [kv_cache_utils.py:2850] GPU KV cache size: 14,360,826 tokens"], "setting up the KV cache"),
    (["\rCapturing CUDA graphs (mixed prefill-decode, PIECEWISE):  45%|####5     | 30/67 [00:05<00:06]"],
     "capturing CUDA graphs (30/67)"),
    (["INFO [gpu_model_runner.py:3480] Graph capturing finished in 26 secs, took 1.10 GiB"], "warming up"),
    (["INFO [core.py:390] init engine (profile, create kv cache, warmup model) took 509.37 s"], "warming up"),
    (["INFO:     Application startup complete."], "starting the API server"),
    (["INFO [backends.py:215] Compiling a graph for dynamic shape takes 20.10 s"], "compiling kernels"),
    (["INFO [backends.py:160] Directly load the compiled graph(s) for dynamic shape from the cache"],
     "compiling kernels"),
    (["INFO [loggers.py:123] Engine 000: Avg prompt throughput: 0.0 tokens/s"], None),
    (["INFO [core.py:77] Initializing a V1 LLM engine with config: model='/model', kv_cache_dtype=fp8, "
      "compilation_config={'level': 3, 'cudagraph_capture_sizes': [1, 2]}, enable_flashinfer_autotune=True"], None),
    ([], None),
])
def test_model_phase_names_the_newest_recognized_startup_step(lines, phase):
    assert runner.model_phase(lines) == phase


QWEN_START = [
    ("(EngineCore_DP0 pid=210) INFO 09-28 10:00:01 [cache.py:180] Using fp8 data type to store kv cache. It reduces "
     "the GPU memory footprint and boosts the performance.", None),
    ("(EngineCore_DP0 pid=210) INFO 09-28 10:00:02 [interface.py:639] Setting kv cache block size to 256 for B12X "
     "backend.", None),
    ("(Worker_TP0 pid=393) INFO 09-28 10:00:05 [gpu_model_runner.py:2602] Starting to load model /model...",
     "loading weights"),
    ("\rLoading safetensors checkpoint shards:  50% Completed | 9/18 [00:40<00:40]", "loading weights (shard 9/18)"),
    ("(Worker_TP0 pid=393) INFO 09-28 10:02:30 [default_loader.py:560] Loading weights took 141.20 seconds",
     "weights loaded"),
    ("(Worker_TP0 pid=393) INFO 09-28 10:02:31 [gpu_model_runner.py:2653] Model loading took 51.3 GiB memory and "
     "146.1 seconds", "weights loaded"),
    ("(Worker_TP0 pid=393) INFO 09-28 10:03:10 [backends.py:215] Compiling a graph for dynamic shape takes 30.1 s",
     "compiling kernels"),
    ("(Worker_TP0 pid=393) INFO 09-28 10:03:40 [gpu_worker.py:298] Memory profiling takes 62.4 seconds",
     "setting up the KV cache"),
    ("(Worker_TP0 pid=393) INFO 09-28 10:03:40 [gpu_worker.py:299] Available KV cache memory: 31.2 GiB",
     "setting up the KV cache"),
    ("(EngineCore_DP0 pid=210) INFO 09-28 10:03:41 [kv_cache_utils.py:1087] GPU KV cache size: 1,021,952 tokens",
     "setting up the KV cache"),
    ("[Autotuner]: Autotuning process starts ...", "tuning kernels"),
    ("\rCapturing CUDA graphs (mixed prefill-decode, PIECEWISE): 100%|##########| 18/18 [00:09<00:00]",
     "capturing CUDA graphs (18/18)"),
    # A kernel compiled for one capture size does not move the report back.
    ("(Worker_TP0 pid=393) INFO 09-28 10:04:30 [backends.py:215] Compiling a graph for compile range (1, 1) takes "
     "0.4 s", "capturing CUDA graphs (18/18)"),
    ("(Worker_TP0 pid=393) INFO 09-28 10:04:40 [gpu_model_runner.py:3480] Graph capturing finished in 20 secs, took "
     "0.9 GiB", "warming up"),
    ("(EngineCore_DP0 pid=210) INFO 09-28 10:04:41 [core.py:390] init engine (profile, create kv cache, warmup "
     "model) took 97.3 s", "warming up"),
    ("(APIServer pid=7) INFO:     Application startup complete.", "starting the API server"),
]


def test_readiness_report_follows_the_order_of_a_qwen_start():
    log = []
    report = runner.ModelLog(lambda: "".join(f"2026-09-28T10:00:00Z {line}\n" for line in log), clock=lambda: 0.0)
    seen = []
    for line, _ in QWEN_START:
        log.append(line)
        seen.append(report()["detail"])
    assert seen == [phase for _, phase in QWEN_START]


def test_model_log_report_names_the_phase_and_a_quiet_log():
    stamp = "2026-09-28T10:00:00.000000000Z "
    text = ["\n".join(stamp + line for line in STARTUP_LOG) + "\n"]
    now = [0.0]
    report = runner.ModelLog(lambda: text[0], clock=lambda: now[0])
    assert report() == {"detail": "loading weights (shard 42/131)", "log_quiet_s": 0}
    now[0] = 240.0
    assert report()["detail"] == "loading weights (shard 42/131)"
    now[0] = 400.0
    assert report() == {"detail": "loading weights (shard 42/131), no new model log output for 6 min",
                        "log_quiet_s": 400}
    text[0] += "2026-09-28T10:06:40.000000000Z [Autotuner]: Autotuning process starts\n"
    assert report() == {"detail": "tuning kernels", "log_quiet_s": 0}
    text[0] = ""
    assert report() == {"detail": None, "log_quiet_s": 0}


def test_readiness_wait_prints_the_loading_note_and_reads_rank_zero_log(monkeypatch, capsys):
    from runtime.host import progress
    current = object.__new__(runner.Runner)
    current.lock = installer.make_lock(QWEN, site(), "1" * 40, "2" * 64)
    calls = []

    def ssh(target, argv, **kwargs):
        calls.append((target, argv, kwargs))
        return "2026-09-28T10:00:00Z " + STARTUP_LOG[-1] + "\n"
    monkeypatch.setattr(runner, "ssh", ssh)
    monkeypatch.setattr(progress, "HEARTBEAT", 0.05)

    def call(target, argv, timeout):
        deadline = time.monotonic() + 5
        while not calls and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.1)
        return {"returncode": 0, "stdout": "ok", "stderr": "", "uncertain": False}
    current._call = call
    rows = current.lock["site"]["ranks"]
    current(rows[0]["host"], ["installer", "ready", "0"], 30)
    err = capsys.readouterr().err
    assert runner.READINESS_INTRO in err
    assert "Still working: Node 0: Wait for API readiness (0s) - loading weights (shard 42/131)" in err
    target, argv, kwargs = calls[0]
    name = installer.specifications(current.lock, only_rank=0)[0].name
    assert target == rows[0]["host"] and kwargs == {"timeout": 20}
    assert argv[-6:] == ["sh", "-c", runner.LOG_COMMAND, "sh", str(runner.LOG_TAIL), name]
    del calls[:]
    current._call = lambda target, argv, timeout: {"returncode": 0, "stdout": "ok", "stderr": "", "uncertain": False}
    current(rows[1]["host"], ["installer", "ready", "1"], 30)
    assert runner.READINESS_INTRO not in capsys.readouterr().err and calls == []


@pytest.mark.parametrize(("state", "answer"), [
    ({"Running": True, "ExitCode": 0}, None),
    ({"Running": False, "ExitCode": 137}, "Rank is not running (exit code 137)"),
    (None, "Rank is not running (no container)"),
])
def test_running_check_answers_with_the_exit_code_or_a_missing_container(state, answer, tmp_path, monkeypatch):
    lock = installer.make_lock(QWEN, site(), "1" * 40, "2" * 64)
    lock["site"]["workspace"] = str(tmp_path)
    (tmp_path / ".installer-owner.json").write_text(json.dumps({"deployment": lock["id"]}))
    info, image = inspection(installer.specifications(lock, only_rank=1)[0])
    info["State"] = state
    monkeypatch.setattr(installer, "validate", lambda value: value)
    monkeypatch.setattr(host, "image_info", lambda lock: image)
    monkeypatch.setattr(host, "container", lambda spec: info if state else None)
    monkeypatch.setattr(host, "owned", lambda spec, value, image: value)
    if answer is None:
        assert host.perform("running", lock, 1) == {"ok": True}
        return
    with pytest.raises(ValueError) as error:
        host.perform("running", lock, 1)
    # The controller reads this answer, and only this answer, as a stopped container.
    assert str(error.value) == answer
    found = runner.NOT_RUNNING.search("Traceback (most recent call last):\nValueError: " + answer)
    assert found and found["code"] == ("137" if state else None)


def ring_lock(nodes, bundle="2" * 64):
    raw, profile = site(nodes), installer.DEFAULTS["qwen38", nodes]
    if profile in compose.TP4_PROFILES:
        for row in raw["hosts"]:
            row["fabric"] = {"site_path": "/srv/sparkring/mesh-site.json", "site_sha256": "0" * 64,
                             "plan_sha256": "0" * 64}
    return installer.make_lock(profile, raw, "1" * 40, bundle)


STOPPED = "Traceback (most recent call last):\nValueError: Rank is not running (exit code 137)"
REMOVED = "Traceback (most recent call last):\nValueError: Rank is not running (no container)"
WORKER_LOG = ("2026-09-30T10:00:00.000000000Z (Worker_TP1 pid=393) INFO 09-30 10:00:00 [gpu_model_runner.py:2602] "
              "Starting to load model /model...\n"
              "2026-09-30T10:00:09.000000000Z (Worker_TP1 pid=393) INFO 09-30 10:00:09 [launcher.py:80] "
              "Shutting down on SIGTERM\n")


class StartingRanks:
    """``installer_runner.ssh`` of Sparks that start a model.

    Every operation succeeds, except during rank 0's readiness wait. That wait
    behaves like a model whose collectives wait for its workers: it returns
    ready once every worker was checked ``ready_after`` times (never when
    None), and otherwise fails after ``hold`` seconds with the error rank 0
    reports once its collectives time out. A cancelled wait raises
    ``Cancelled``, as ``ssh`` does. ``answers[rank]`` lists the answers of that
    worker's checks during the wait, in order, with the last one repeated:
    ``"running"``, ``STOPPED``, ``REMOVED`` or an exception to raise.
    """

    def __init__(self, lock, answers, *, ready_after=None, hold=3.0):
        self.lock, self.answers, self.ready_after, self.hold = lock, answers, ready_after, hold
        self.waiting = threading.Event()
        self.checks = {rank: 0 for rank in answers}
        self.logs = []
        self.guard = threading.Lock()

    def __call__(self, target, argv, *, data=None, timeout=7200, cancel=None):
        rank = next(row["rank"] for row in self.lock["site"]["ranks"] if row["host"] == target)
        if runner.PROBE in argv:
            return "{}"
        if runner.LOG_COMMAND in argv:
            self.logs.append((rank, argv[-2]))
            return WORKER_LOG
        operation = argv[-2]
        if operation == "ready" and rank == 0:
            return self.ready(cancel)
        if operation == "running" and rank in self.answers and self.waiting.is_set():
            with self.guard:
                answer = self.answers[rank][min(self.checks[rank], len(self.answers[rank]) - 1)]
                self.checks[rank] += 1
            if isinstance(answer, BaseException):
                raise answer
            if answer != "running":
                raise RuntimeError(answer)
        return '{"ok": true}'

    def ready(self, cancel):
        self.waiting.set()
        deadline = time.monotonic() + self.hold
        while time.monotonic() < deadline:
            if cancel is not None and cancel.is_set():
                raise runner.Cancelled("cancelled")
            with self.guard:
                if self.ready_after is not None and all(count >= self.ready_after for count in self.checks.values()):
                    return '{"ok": true}'
            time.sleep(0.002)
        raise RuntimeError("Traceback (most recent call last):\nValueError: API rank exited during startup")


def starting_deployment(tmp_path, nodes, monkeypatch, ranks_answers, **options):
    data = b"source bundle fixture"
    lock = ring_lock(nodes, hashlib.sha256(data).hexdigest())
    installer.write(tmp_path / "deployment.lock.json", lock)
    (tmp_path / "source.bundle").write_bytes(data)
    current = object.__new__(runner.Runner)
    current.lock, current.directory = lock, tmp_path
    ranks = StartingRanks(lock, ranks_answers, **options)
    monkeypatch.setattr(runner, "ssh", ranks)
    monkeypatch.setattr(runner, "check_facts", lambda facts, row: None)
    monkeypatch.setattr(runner, "check_workloads", lambda *a, **k: None)
    monkeypatch.setattr(runner, "WORKER_CHECK_INTERVAL", 0.01)
    return current, ranks


def receipt_of(directory):
    state = json.loads((directory / "state.json").read_text())
    return state, json.loads((directory / state["receipt"]).read_text())


@pytest.mark.parametrize(("nodes", "answer", "event"), [
    (2, STOPPED, "stopped while rank 0 was loading (exit code 137)"),
    (4, STOPPED, "stopped while rank 0 was loading (exit code 137)"),
    (2, REMOVED, "was removed while rank 0 was loading"),
])
def test_a_worker_container_that_stops_during_readiness_fails_the_start_within_one_check(
        nodes, answer, event, tmp_path, monkeypatch, capsys):
    dead = nodes - 1
    # The last worker loads for three checks, then its container stops; the others keep loading.
    answers = {rank: ["running"] * 3 + [answer] if rank == dead else ["running"] for rank in range(1, nodes)}
    current, ranks = starting_deployment(tmp_path, nodes, monkeypatch, answers, hold=10.0)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="ready: phase failed; later phases were not started"):
        installer.apply(tmp_path, "up", runner=current, execute=True)
    # Rank 0's wait ended at the first definite answer, long before its own failure.
    assert time.monotonic() - started < 5
    assert ranks.checks[dead] == 4
    host_name = current.lock["site"]["ranks"][dead]["host"]
    message = f"Rank {dead}'s model container on {host_name} {event}"
    err = capsys.readouterr().err
    assert "Error: " + message in err and "Stopped: Node 0: Wait for API readiness" in err
    # The receipt records rank 0's readiness as failed, as for any failed start, and nothing after it ran.
    state, receipt = receipt_of(tmp_path)
    assert state["operation"] == "up" and not state["complete"] and not receipt["complete"]
    rows = current.lock["site"]["ranks"]
    ready = receipt["actions"]["ready:" + rows[0]["host"]]
    assert ready["state"] == "failed" and not ready["result"]["uncertain"]
    assert ready["result"]["stderr"].endswith(message)
    assert f"Last lines of rank {dead}'s model log:" in ready["result"]["stderr"]
    assert "Shutting down on SIGTERM" in ready["result"]["stderr"]
    assert ranks.logs == [(dead, str(runner.WORKER_LOG_LINES))]
    assert all(receipt["actions"]["ready:" + row["host"]]["state"] == "succeeded" for row in rows[1:])
    assert not any(key.startswith(("smoke:", "model-settled:")) for key in receipt["actions"])


@pytest.mark.parametrize("nodes", [2, 4])
def test_failed_worker_checks_and_loading_workers_do_not_fail_the_start(nodes, tmp_path, monkeypatch):
    hiccups = [RuntimeError("ssh: connect to host private-spark1 port 22: Connection timed out"),
               subprocess.TimeoutExpired(["ssh"], runner.WORKER_CHECK_TIMEOUT),
               RuntimeError("Traceback (most recent call last):\nhost.CommandError: docker exited with status 1: "
                            "Cannot connect to the Docker daemon at unix:///var/run/docker.sock"),
               RuntimeError("Traceback (most recent call last):\nValueError: Existing container differs from this "
                            "locked deployment; refusing adoption"),
               ValueError("Expecting value: line 1 column 1 (char 0)"),
               OSError("No such file or directory: 'ssh'"),
               "running"]
    answers = {rank: hiccups if rank == 1 else ["running"] for rank in range(1, nodes)}
    current, ranks = starting_deployment(tmp_path, nodes, monkeypatch, answers, ready_after=len(hiccups) + 2)
    result = installer.apply(tmp_path, "up", runner=current, execute=True)
    assert result["complete"]
    assert ranks.checks[1] >= len(hiccups) + 2 and ranks.logs == []
    _, receipt = receipt_of(tmp_path)
    assert receipt["actions"]["ready:" + current.lock["site"]["ranks"][0]["host"]]["state"] == "succeeded"


def test_cancelled_command_is_killed_and_an_uncancelled_one_returns_its_output():
    cancel = threading.Event()
    timer = threading.Timer(0.2, cancel.set)
    timer.start()
    started = time.monotonic()
    with pytest.raises(runner.Cancelled):
        runner.cancellable([sys.executable, "-c", "import time; time.sleep(60)"], timeout=120, cancel=cancel)
    assert time.monotonic() - started < 10
    echo = [sys.executable, "-c", "import sys; sys.stdout.write(sys.stdin.read())"]
    result = runner.cancellable(echo, data=b"rank answer", timeout=120, cancel=threading.Event())
    assert (result.returncode, result.stdout) == (0, b"rank answer")
    with pytest.raises(subprocess.TimeoutExpired):
        runner.cancellable([sys.executable, "-c", "import time; time.sleep(60)"], timeout=0.2, cancel=threading.Event())


def test_ssh_waits_through_the_cancellable_runner_only_when_given_a_cancel_event(monkeypatch):
    calls = []

    def cancellable(command, *, data=None, timeout, cancel):
        calls.append(("cancellable", command, cancel))
        return subprocess.CompletedProcess(command, 0, b"ok\n", b"")

    def run(command, **kwargs):
        calls.append(("run", command, None))
        return subprocess.CompletedProcess(command, 0, b"ok\n", b"")
    monkeypatch.setattr(runner, "cancellable", cancellable)
    monkeypatch.setattr(runner.subprocess, "run", run)
    cancel = threading.Event()
    assert runner.ssh("spark1", ["true"], cancel=cancel) == "ok\n"
    assert runner.ssh("spark1", ["true"]) == "ok\n"
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "--", "spark1", "true"]
    assert calls == [("cancellable", command, cancel), ("run", command, None)]
    with pytest.raises(ValueError, match="SSH alias"):
        runner.ssh("-F/tmp/evil.cfg", ["true"])


def test_download_limit_paces_reads_to_the_rate(monkeypatch):
    import ssl
    for name in ("recv", "recv_into"):
        monkeypatch.setattr(ssl.SSLSocket, name, getattr(ssl.SSLSocket, name))
    for key in ("HF_HUB_DISABLE_XET", "HF_HUB_ENABLE_HF_TRANSFER"):
        monkeypatch.delenv(key, raising=False)
    now, waits = [0.0], []

    def sleep(seconds):
        waits.append(round(seconds, 3))
        now[0] += seconds
    take = host.limit_download(1000, clock=lambda: now[0], sleep=sleep)
    assert os.environ["HF_HUB_DISABLE_XET"] == "1" and os.environ["HF_HUB_ENABLE_HF_TRANSFER"] == "0"
    assert ssl.SSLSocket.recv.__name__ == "paced_recv" and ssl.SSLSocket.recv_into.__name__ == "paced_recv_into"
    take(1000)                  # the bucket holds one second of the rate
    take(500)
    take(500)
    assert waits == [0.5, 0.5]
    now[0] += 10                # idle time refills at most one second
    take(1500)
    assert waits == [0.5, 0.5, 0.5]


def test_download_program_is_unchanged_without_a_limit_and_compiles_with_one():
    assert host.fetch_code(None) == host.FETCH_CODE
    code = host.fetch_code(106_250_000)
    assert code.endswith(host.FETCH_CODE) and "\nlimit_download(106250000)\n" in code
    compile(code, "<fetch>", "exec")


def test_the_api_rank_s_own_checks_reach_its_api_at_the_listen_address(monkeypatch):
    plain = installer.make_lock(QWEN, site(), "1" * 40, "2" * 64)
    bound = installer.make_lock(QWEN, site(), "1" * 40, "2" * 64, settings={"api_bind": "192.0.2.50", "api_port": 9100})
    assert host.local_api_host(installer.specifications(plain, only_rank=0)[0].command) == "127.0.0.1"
    command = installer.specifications(bound, only_rank=0)[0].command
    assert host.local_api_host(command) == "192.0.2.50"
    asked = []

    class Response:
        def __init__(self, url):
            self.url = url

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b'{"data": [{"id": "x"}]}'
    monkeypatch.setattr(host.urllib.request, "urlopen",
                        lambda request, timeout: asked.append(request.full_url) or Response(request.full_url))
    assert host.http_json(9100, "/v1/models", host="192.0.2.50") == {"data": [{"id": "x"}]}
    assert asked == ["http://192.0.2.50:9100/v1/models"]
    # 203.0.113.77 is not an address of this machine, so the API could not listen there.
    with pytest.raises(ValueError, match="The model's API cannot listen at 203.0.113.77:9100 on this Spark"):
        host.check_api_address(["serve", "--host", "203.0.113.77", "--port", "9100"])
