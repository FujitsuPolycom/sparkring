"""Standalone tests for ``sparkring_fabric`` routes, relay plans, budget, libsircl integration and packaging."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from sparkring_fabric import budget, routes
from sparkring_fabric.fabric import cli, commands, layouts, plan

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_ring_open_chain_and_ring_only_routes():
    ring8 = routes.Layout.parse("ring:8")
    full = routes.derive_routes(ring8, lanes=2)
    assert full.world == 8
    assert full.max_relays() == 3
    maps = [full.route_map(r) for r in range(8)]
    assert routes.check_complementary(ring8, maps) == []
    assert routes.chain_order(ring8, maps) == (0, 1, 2, 3, 4, 5, 6, 7)

    sparse = routes.derive_routes(ring8, lanes=2, ring_only=True)
    for r in range(8):
        rmap = sparse.route_map(r)
        assert sorted(rmap) == sorted([(r - 1) % 8, (r + 1) % 8])
        assert routes.validate_route_map(r, 8, rmap, layout=ring8, ring_only=True) == 2

    path4 = routes.Layout.parse("path:0-3")
    chain_routes = routes.derive_routes(path4, lanes=2)
    chain_maps = [chain_routes.route_map(r) for r in range(4)]
    assert routes.chain_order(path4, chain_maps) == (0, 1, 2, 3)
    fw0 = routes.forward_windows(path4, chain_maps, 0)
    assert fw0[1] == [0, 0]
    assert fw0[2][0] > 0 and fw0[3][0] > 0

    g0 = routes.derive_routes(routes.Layout.parse("path:0-3"), lanes=2)
    g1 = routes.derive_routes(routes.Layout.parse("path:4-7"), lanes=2)
    assert routes.isolation_problems([g0, g1]) == []


def test_build_layout_and_open_chain_plans():
    names = [f"spark{i}" for i in range(8)]
    facts = plan.Facts.symbolic_for(names)
    layout = layouts.resolve(ring_size=8, layout="2xTP4")
    built = plan.build_layout_plan(layout, facts)
    assert len(built.groups) == 2
    assert built.layout.relay_egress == "sibling"

    chain_facts = plan.Facts.symbolic_for([f"spark{i}" for i in range(4)])
    chain_plan = plan.build_chain_plan((0, 1, 2, 3), chain_facts)
    assert chain_plan.group.label == "path:0-1-2-3"
    assert sum(len(s.filters) for s in chain_plan.sparks) == 12


def test_cli_plan_command_offline(capsys):
    assert cli.main(["plan", "--layout", "ring8", "--brief"]) == 0
    out = capsys.readouterr().out
    assert "group cycle:0-1-2-3-4-5-6-7" in out
    assert cli.main(["plan", "--groups", "0-3;4-7", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["schema"] == plan.PLAN_SCHEMA
    assert len(doc["groups"]) == 2


def test_budget_allocates_p2p_windows_on_path4():
    layout = routes.Layout.parse("path:0-3")
    lane_set = budget.LaneSet.of("layout", layout, lanes=2)
    reserved = budget.session_reservation(lane_set, budget.SessionSettings())
    allocation = budget.allocate(
        [[lane_set]],
        reserved=reserved,
        max_window=budget.DEFAULT_P2P_WINDOW_BYTES,
        chunk=budget.DEFAULT_P2P_CHUNK_BYTES,
    )
    assert allocation.unavailable_pairs("layout") == {}
    table = allocation.table(lane_set, 2)
    assert table[0][3][0] >= budget.DEFAULT_P2P_CHUNK_BYTES


def test_libsircl_site_routes_runs_without_sircl_on_sys_path():
    """``spark_transport/libsircl/tools/site_routes.py`` works cleanly with ``spark_transport/sircl`` absent."""
    tool = REPO_ROOT / "spark_transport" / "libsircl" / "tools" / "site_routes.py"
    if not tool.is_file():
        pytest.skip("libsircl site_routes.py not present")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "SIRCL_PACKAGE")}
    env["PYTHONIOENCODING"] = "utf-8"
    for args in (("--layout", "ring:8", "--lanes", "2", "--json"),
                 ("--layout", "ring:8", "--lanes", "2", "--ring-only", "--json"),
                 ("--layout", "path:0-3", "--lanes", "2", "--json")):
        proc = subprocess.run([sys.executable, "-I", str(tool), *args],
                              env=env, capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0, proc.stderr
        payload = json.loads(proc.stdout)
        assert payload["ranks"], args


def test_deb_runtime_manifest_includes_sparkring_fabric():
    build_deb = REPO_ROOT / "scripts" / "build_deb.py"
    if not build_deb.is_file():
        pytest.skip("scripts/build_deb.py not present")
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts import build_deb as deb_mod

    assert deb_mod.is_runtime_manifest_path("sparkring_fabric/pyproject.toml")
    assert deb_mod.is_runtime_manifest_path("sparkring_fabric/sparkring_fabric/routes.py")
    assert deb_mod.is_runtime_manifest_path("sparkring_fabric/sparkring_fabric/fabric/mesh_marker.c")


def test_commands_default_marker_config_validates():
    cfg = commands.MarkerConfig()
    assert cfg.path == commands.DEFAULT_MARKER
    assert cfg.log_dir == commands.STATE_DIR == "/run/sparkring-fabric"
    assert cfg.log("rocep1s0f0") == "/run/sparkring-fabric/ring8-mesh-marker-rocep1s0f0.log"
    assert cfg.comm == "ring8-mesh-mark"
    started = commands.marker_start(cfg, "rocep1s0f0", [("198.18.0.2", 0x88b5)])
    assert started.startswith("sudo -n install -d -o root -g root -m 0755 /run/sparkring-fabric && ")
    assert "sudo -n sh -c " in started and "/run/sparkring-fabric/ring8-mesh-marker-rocep1s0f0.log" in started
    with pytest.raises(layouts.FabricError):
        commands.MarkerConfig("relative/path")


def test_site_ssh_rejects_leading_dash_and_inserts_option_separator(monkeypatch):
    from sparkring_fabric import site as site_mod

    doc = {
        "schema": site_mod.SCHEMA,
        "image": "sha256:0123456789ab",
        "lan_interface": "enP7s7",
        "control_port": 29650,
        "remote_dir": "/tmp/sircl-ring",
        "ring": [
            {"name": "spark0", "ssh": "-F/tmp/evil.cfg", "lan_address": "192.0.2.10"},
            {"name": "spark1", "ssh": "spark1", "lan_address": "192.0.2.11"},
        ],
    }
    with pytest.raises(site_mod.SiteError, match="SSH target"):
        site_mod.Site.from_json(doc)

    with pytest.raises(ValueError, match="invalid SSH target"):
        site_mod.ssh("-F/tmp/evil.cfg", "true")

    seen = []

    def fake_run(argv, **kwargs):
        seen.append(argv)
        return subprocess.CompletedProcess(argv, 0, b"ok", b"")

    monkeypatch.setattr(site_mod.subprocess, "run", fake_run)
    result = site_mod.ssh("spark0", "true")
    assert result.ok
    assert seen == [["ssh", *site_mod.SSH_OPTIONS, "--", "spark0", "true"]]
