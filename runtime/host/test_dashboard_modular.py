"""Regression tests for dashboard modularization, CPU-list decoupling, and asset assembly."""
from __future__ import annotations

import ast
import base64
import hashlib
from pathlib import Path
import re

from runtime.host import dashboard, dashboard_server, host_load
from scripts import build_deb

HOST_DIR = Path(__file__).resolve().parent


def test_host_load_cpu_list_round_trip():
    assert host_load.parse_cpu_list("0-4,10-14") == [0, 1, 2, 3, 4, 10, 11, 12, 13, 14]
    assert host_load.parse_cpu_list(" 7, 1-2, , 2 ") == [1, 2, 7]
    assert host_load.format_cpu_list([14, 13, 12, 11, 10, 4, 3, 2, 1, 0]) == "0-4,10-14"
    assert host_load.format_cpu_list([5]) == "5"
    assert host_load.format_cpu_list([]) == ""


def test_dashboard_modules_have_no_sparkring_sircl_imports():
    for path in sorted(HOST_DIR.glob("dashboard*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "sparkring_sircl" not in alias.name, f"{path.name} imports {alias.name}"
                    assert not alias.name.startswith("spark_transport.sircl"), f"{path.name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "sparkring_sircl" not in node.module, f"{path.name} imports from {node.module}"
                assert not node.module.startswith("spark_transport.sircl"), f"{path.name} imports from {node.module}"


def test_page_bytes_assembles_all_assets_with_matching_csp_hashes():
    raw_shell = Path(dashboard.PAGE).read_text(encoding="utf-8")
    for marker, asset in dashboard_server.ASSET_PLACEHOLDERS:
        assert marker in raw_shell, f"missing marker {marker} in dashboard.html"
        assert asset.is_file(), f"missing asset {asset}"
    body, csp = dashboard.page_bytes()
    text = body.decode("utf-8")
    for marker, _ in dashboard_server.ASSET_PLACEHOLDERS:
        assert marker not in text, f"unreplaced marker {marker} in assembled page"
    for tag, directive in (("script", "script-src"), ("style", "style-src")):
        match = re.search(rf"<{tag}>(.*?)</{tag}>", text, flags=re.S)
        assert match is not None
        expected = base64.b64encode(hashlib.sha256(match.group(1).encode()).digest()).decode()
        assert f"{directive} 'sha256-{expected}'" in csp


def test_build_deb_runtime_manifest_includes_dashboard_modules_and_assets():
    expected_paths = [
        "runtime/host/dashboard.py",
        "runtime/host/dashboard_client.py",
        "runtime/host/dashboard_parsers.py",
        "runtime/host/dashboard_sources.py",
        "runtime/host/dashboard_collector.py",
        "runtime/host/dashboard_quiet.py",
        "runtime/host/dashboard_server.py",
        "runtime/host/dashboard.html",
        "runtime/host/dashboard_assets/dashboard.css",
        "runtime/host/dashboard_assets/ring.js",
        "runtime/host/dashboard_assets/charts.js",
        "runtime/host/dashboard_assets/cards.js",
        "runtime/host/dashboard_assets/app.js",
    ]
    for relative in expected_paths:
        assert build_deb.is_runtime_manifest_path(relative), f"build_deb excludes {relative}"
