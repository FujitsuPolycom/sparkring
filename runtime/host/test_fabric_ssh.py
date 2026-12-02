"""Fabric routing follows enrolled topology and rejects wrong-node paths."""
import copy
import ipaddress
import json
import subprocess
import threading
from types import SimpleNamespace

import pytest

from runtime.host import fabric_ssh, topology
from runtime.host.test_appliance import nodes


def cluster(size):
    found = nodes(size)
    return {"name": "test", "plan": topology.build_spec(found, found[0]["node_id"])}


@pytest.mark.parametrize("size", [2, 4])
def test_bulk_paths_are_derived_from_actual_fabric_addresses(size):
    value = cluster(size)
    original = fabric_ssh.routes(value)
    changed = copy.deepcopy(value)
    for host in changed["plan"]["spec"]["hosts"]:
        for port in host["data_interfaces"]:
            address = ipaddress.IPv4Interface(port["address"])
            shifted = ipaddress.IPv4Address(int(address.ip) + 256 * 24)
            port["address"] = str(shifted) + "/24"
    result = fabric_ssh.routes(changed)
    assert result[0]["address"] is None
    for before, after in zip(original[1:], result[1:], strict=True):
        assert int(ipaddress.ip_address(after["address"])) - int(ipaddress.ip_address(before["address"])) == 256 * 24
    if size == 4:
        assert [row["parent"] for row in result] == [None, 0, 1, 0]


def test_no_management_address_is_used_as_a_bulk_destination(tmp_path):
    value = cluster(4)
    def run(argv, **kwargs):
        assert argv[:2] == ["ssh", "-G"]
        return SimpleNamespace(stdout="hostname 192.0.2.8\nuser root\nport 22\nidentityfile /root/key\nuserknownhostsfile /root/known\n")
    transport = fabric_ssh.Transport(value, tmp_path / "ssh", root=tmp_path, run=run)
    text = transport.config.read_text()
    assert 'HostName "192.0.2.8"' not in text
    assert 'HostKeyAlias "192.0.2.8"' in text
    assert 'ProxyJump "sparkring-r1"' in text
    assert "ForwardAgent" not in text
    assert transport.command(0, ["docker", "save", "fixture"]) == ["docker", "save", "fixture"]


def test_fabric_peer_must_match_the_enrolled_node_id(tmp_path):
    value = cluster(2)
    def run(argv, **kwargs):
        if argv[:2] == ["ssh", "-G"]:
            return SimpleNamespace(stdout="hostname 192.0.2.8\nuser root\nport 22\n")
        if argv[:4] == ["ip", "-j", "route", "get"]:
            return SimpleNamespace(stdout='[{"dev":"enp1s0f0np0"}]')
        return SimpleNamespace(stdout="wrong-node\n")
    transport = fabric_ssh.Transport(value, tmp_path / "ssh", root=tmp_path, run=run)
    with pytest.raises(ValueError, match="node identity"):
        transport.verify()


def test_a_view_numbers_a_halfs_sparks_from_zero_and_sends_each_command_to_its_spark(tmp_path):
    value = cluster(4)
    def run(argv, **kwargs):
        return SimpleNamespace(stdout="hostname 192.0.2.8\nuser root\nport 22\n")
    transport = fabric_ssh.Transport(value, tmp_path / "ssh", root=tmp_path, run=run)
    view = transport.view((2, 3))
    assert [host["rank"] for host in view.hosts] == [2, 3] and view.mode == transport.mode
    assert view.command(0, ["true"]) == transport.command(2, ["true"]) == ["ssh", "-F", str(transport.config),
                                                                          "--", "sparkring-r2", "true"]
    assert view.argv(1) == transport.argv(3) and not view.local(0)
    assert transport.view((0, 1)).local(0) and transport.view((0, 1)).command(0, ["true"]) == ["true"]


def test_ssh_argv_inserts_separator_and_rejects_leading_dash_targets(tmp_path):
    value = cluster(2)
    value["plan"]["spec"]["hosts"][1]["host"] = "-F/tmp/evil.cfg"
    with pytest.raises(ValueError, match="Invalid SSH target"):
        fabric_ssh.Transport(value, tmp_path / "ssh-bad", root=tmp_path,
                             run=lambda *a, **k: pytest.fail("ssh -G must not run on leading-dash host"))

    good = cluster(2)
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(stdout="hostname 192.0.2.8\nuser root\nport 22\n")

    transport = fabric_ssh.Transport(good, tmp_path / "ssh-good", root=tmp_path, run=run)
    assert calls[0] == ["ssh", "-G", "--", good["plan"]["spec"]["hosts"][1]["host"]]
    transport.mode = "fabric-control"
    assert transport.argv(1) == ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                                 "--", good["plan"]["spec"]["hosts"][1]["host"]]
    transport.hosts[1]["host"] = "-E/tmp/out"
    with pytest.raises(ValueError, match="Invalid SSH target"):
        transport.argv(1)


def _rank_from_verify_argv(argv):
    if argv[0] == "ssh":
        target = argv[argv.index("--") + 1]
        return int(target.removeprefix("sparkring-r"))
    return 0


def test_verify_probes_routes_and_node_ids_concurrently_in_two_ordered_phases(tmp_path):
    value = cluster(4)
    hosts = value["plan"]["spec"]["hosts"]
    route_by_address = {row["address"]: row for row in fabric_ssh.routes(value)[1:]}
    route_barrier = threading.Barrier(len(hosts) - 1, timeout=5)
    host_barrier = threading.Barrier(len(hosts), timeout=5)
    finished = {rank: threading.Event() for rank in range(len(hosts))}
    phases = []
    lock = threading.Lock()

    def run(argv, **kwargs):
        if argv[:2] == ["ssh", "-G"]:
            return SimpleNamespace(stdout="hostname 192.0.2.8\nuser root\nport 22\n")
        if "ip -j route get" in argv[-1] or argv[:4] == ["ip", "-j", "route", "get"]:
            route_barrier.wait()
            address = argv[-1].split()[-1]
            with lock:
                phases.append(("route", address))
            dev = route_by_address[address]["source_interface"]
            return SimpleNamespace(stdout=json.dumps([{"dev": dev}]))
        rank = _rank_from_verify_argv(argv)
        host_barrier.wait()
        # Reverse completion order: rank 3 completes before rank 0.
        if rank < len(hosts) - 1:
            assert finished[rank + 1].wait(timeout=5)
        with lock:
            phases.append(("host", rank))
        finished[rank].set()
        return SimpleNamespace(stdout=hosts[rank]["node_id"] + "\n")

    transport = fabric_ssh.Transport(value, tmp_path / "ssh", root=tmp_path, run=run)
    assert transport.verify() == {"transport": "fiber-ssh", "ranks": 4, "caller_relay": False}
    assert [kind for kind, _ in phases[:3]] == ["route", "route", "route"]
    assert [rank for kind, rank in phases[3:]] == [3, 2, 1, 0]


def test_verify_propagates_route_and_host_failures_deterministically(tmp_path):
    value = cluster(4)
    hosts = value["plan"]["spec"]["hosts"]
    route_by_address = {row["address"]: row for row in fabric_ssh.routes(value)[1:]}
    probed_hosts = []

    def bad_route(argv, **kwargs):
        if argv[:2] == ["ssh", "-G"]:
            return SimpleNamespace(stdout="hostname 192.0.2.8\nuser root\nport 22\n")
        if "ip -j route get" in argv[-1] or argv[:4] == ["ip", "-j", "route", "get"]:
            address = argv[-1].split()[-1]
            dev = "eth0" if route_by_address[address]["rank"] == 2 else route_by_address[address]["source_interface"]
            return SimpleNamespace(stdout=json.dumps([{"dev": dev}]))
        probed_hosts.append(argv)
        return SimpleNamespace(stdout=hosts[_rank_from_verify_argv(argv)]["node_id"] + "\n")

    transport = fabric_ssh.Transport(value, tmp_path / "ssh-route", root=tmp_path, run=bad_route)
    with pytest.raises(ValueError, match="discovered fabric interface"):
        transport.verify()
    assert probed_hosts == []

    # When both rank 1 and rank 3 mismatch (with rank 3 finishing first), rank 1 is reported deterministically.
    host_barrier = threading.Barrier(len(hosts), timeout=5)
    rank3_done = threading.Event()

    def multi_mismatch(argv, **kwargs):
        if argv[:2] == ["ssh", "-G"]:
            return SimpleNamespace(stdout="hostname 192.0.2.8\nuser root\nport 22\n")
        if "ip -j route get" in argv[-1] or argv[:4] == ["ip", "-j", "route", "get"]:
            address = argv[-1].split()[-1]
            return SimpleNamespace(stdout=json.dumps([{"dev": route_by_address[address]["source_interface"]}]))
        rank = _rank_from_verify_argv(argv)
        host_barrier.wait()
        if rank == 3:
            rank3_done.set()
            return SimpleNamespace(stdout="wrong-3\n")
        if rank == 1:
            assert rank3_done.wait(timeout=5)
            return SimpleNamespace(stdout="wrong-1\n")
        return SimpleNamespace(stdout=hosts[rank]["node_id"] + "\n")

    transport2 = fabric_ssh.Transport(value, tmp_path / "ssh-mismatch", root=tmp_path, run=multi_mismatch)
    with pytest.raises(ValueError, match="Node 1: fabric path reached a different persistent node identity"):
        transport2.verify()

    # Subprocess failures on one worker propagate cleanly.
    def ssh_error(argv, **kwargs):
        if argv[:2] == ["ssh", "-G"]:
            return SimpleNamespace(stdout="hostname 192.0.2.8\nuser root\nport 22\n")
        if "ip -j route get" in argv[-1] or argv[:4] == ["ip", "-j", "route", "get"]:
            address = argv[-1].split()[-1]
            return SimpleNamespace(stdout=json.dumps([{"dev": route_by_address[address]["source_interface"]}]))
        rank = _rank_from_verify_argv(argv)
        if rank == 2:
            raise subprocess.CalledProcessError(255, argv)
        return SimpleNamespace(stdout=hosts[rank]["node_id"] + "\n")

    transport3 = fabric_ssh.Transport(value, tmp_path / "ssh-err", root=tmp_path, run=ssh_error)
    with pytest.raises(subprocess.CalledProcessError):
        transport3.verify()
