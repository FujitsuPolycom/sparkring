"""Import-boundary and zero-dependency proofs for standalone ``sparkring_fabric``."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

PACKAGE_PROJECT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = PACKAGE_PROJECT / "sparkring_fabric"
REPO_ROOT = PACKAGE_PROJECT.parent

FORBIDDEN_TOP_LEVELS = frozenset({
    "sparkring_sircl",
    "vllm",
    "torch",
    "cutlass",
    "cuda",
    "runtime",
    "integrations",
    "experiments",
    "spark_transport",
    "numpy",
    "yaml",
})


def _imported_top_levels(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                found.add(node.module.split(".", 1)[0])
    return found


def test_ast_imports_are_stdlib_only_and_free_of_forbidden_packages():
    """Every module in ``sparkring_fabric`` imports only Python stdlib + relative package modules."""
    py_files = sorted(PACKAGE_DIR.rglob("*.py"))
    assert py_files, "expected Python sources under sparkring_fabric/sparkring_fabric"
    stdlib = sys.stdlib_module_names
    for path in py_files:
        top_levels = _imported_top_levels(path)
        forbidden = top_levels & FORBIDDEN_TOP_LEVELS
        assert not forbidden, f"{path.relative_to(PACKAGE_PROJECT)} imports forbidden modules: {sorted(forbidden)}"
        non_stdlib = top_levels - stdlib - {"sparkring_fabric"}
        assert not non_stdlib, (
            f"{path.relative_to(PACKAGE_PROJECT)} imports non-stdlib modules outside declared deps: {sorted(non_stdlib)}"
        )


def test_isolated_subprocess_imports_cleanly_with_forbidden_modules_blocked():
    """Importing every ``sparkring_fabric`` module succeeds in ``python -I`` with forbidden roots blocked."""
    code = (
        "import importlib, sys\n"
        f"sys.path.insert(0, {str(PACKAGE_PROJECT)!r})\n"
        f"FORBIDDEN = {sorted(FORBIDDEN_TOP_LEVELS)!r}\n"
        "class BlockForbidden:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        root = fullname.split('.', 1)[0]\n"
        "        if root in FORBIDDEN:\n"
        "            raise AssertionError(f'forbidden import attempted: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, BlockForbidden())\n"
        "modules = [\n"
        "    'sparkring_fabric',\n"
        "    'sparkring_fabric.routes',\n"
        "    'sparkring_fabric.subset',\n"
        "    'sparkring_fabric.budget',\n"
        "    'sparkring_fabric.site',\n"
        "    'sparkring_fabric.fabric',\n"
        "    'sparkring_fabric.fabric.layouts',\n"
        "    'sparkring_fabric.fabric.plan',\n"
        "    'sparkring_fabric.fabric.commands',\n"
        "    'sparkring_fabric.fabric.state',\n"
        "    'sparkring_fabric.fabric.diff',\n"
        "    'sparkring_fabric.fabric.ops',\n"
        "    'sparkring_fabric.fabric.report',\n"
        "    'sparkring_fabric.fabric.cli',\n"
        "]\n"
        "for name in modules:\n"
        "    importlib.import_module(name)\n"
        "for root in FORBIDDEN:\n"
        "    assert root not in sys.modules, f'unexpected module loaded: {root}'\n"
        "print('OK', len(modules))\n"
    )
    proc = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "OK 14"


def test_marker_source_located_relative_to_sparkring_fabric():
    from sparkring_fabric.fabric import cli, commands

    expected = (PACKAGE_DIR / "fabric" / "mesh_marker.c").resolve()
    assert commands.MARKER_SOURCE.resolve() == expected
    assert cli.MARKER_SOURCE.resolve() == expected
    assert commands.MARKER_SOURCE.is_file()
    script = commands.marker_build_script("spark0", commands.MarkerConfig())
    assert 'cat > "$work/mesh_marker.c"' in script
    assert "mlx5dv_create_flow_matcher" in script


@pytest.mark.parametrize("mode", ["repo_root", "sircl_dir", "installed_tree"])
def test_sircl_compatibility_shims_work_across_invocation_modes(tmp_path, mode):
    """Thin shims in ``sparkring_sircl`` resolve to canonical ``sparkring_fabric`` modules in all 3 modes."""
    sircl_dir = REPO_ROOT / "spark_transport" / "sircl"
    if mode == "repo_root":
        paths = [str(REPO_ROOT)]
        import_stmt = (
            "from spark_transport.sircl.sparkring_sircl import routes\n"
            "from spark_transport.sircl.sparkring_sircl.fabric import cli, commands, diff, layouts, ops, plan, report, state\n"
        )
    elif mode == "sircl_dir":
        paths = [str(sircl_dir)]
        import_stmt = (
            "from sparkring_sircl import routes\n"
            "from sparkring_sircl.fabric import cli, commands, diff, layouts, ops, plan, report, state\n"
        )
    else:
        # Simulate an installed site-packages tree outside the repository checkout.
        import shutil

        site_pkgs = tmp_path / "site-packages"
        shutil.copytree(PACKAGE_DIR, site_pkgs / "sparkring_fabric")
        shutil.copytree(sircl_dir / "sparkring_sircl", site_pkgs / "sparkring_sircl")
        paths = [str(site_pkgs)]
        import_stmt = (
            "from sparkring_sircl import routes\n"
            "from sparkring_sircl.fabric import cli, commands, diff, layouts, ops, plan, report, state\n"
        )

    code = (
        "import sys\n"
        f"sys.path[:0] = {paths!r}\n"
        + import_stmt
        + "import sparkring_fabric.routes as canon_routes\n"
        "import sparkring_fabric.fabric.plan as canon_plan\n"
        "import sparkring_fabric.fabric.layouts as canon_layouts\n"
        "import sparkring_fabric.fabric.diff as canon_diff\n"
        "import sparkring_fabric.fabric.state as canon_state\n"
        "import sparkring_fabric.fabric.commands as canon_commands\n"
        "import sparkring_fabric.fabric.cli as canon_cli\n"
        "assert routes is canon_routes\n"
        "assert plan is canon_plan\n"
        "assert layouts is canon_layouts\n"
        "assert diff is canon_diff\n"
        "assert state is canon_state\n"
        "assert commands is canon_commands\n"
        "assert cli is canon_cli\n"
        "assert cli.main(['plan', '--layout', '2xTP4', '--brief']) == 0\n"
    )
    proc = subprocess.run([sys.executable, "-I", "-c", code], cwd=str(tmp_path),
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "group path:0-1-2-3" in proc.stdout
