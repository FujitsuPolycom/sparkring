"""Offline and parent-root verification for the ds41-moe-mxfp8 derived B12X layer."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
from pathlib import Path

import pytest

from runtime.common import installer_image
from runtime.images import derive_ds41_moe_mxfp8 as ds41
from runtime.images import derived_layer

ROOT = Path(__file__).resolve().parents[2]
SITE = derived_layer.SITE
PARENT_RELEASE = "dev-20261016-sparkcache-4a17f1f5198e-status038"
PARENT_LOCK_PATH = ROOT / "runtime/releases" / PARENT_RELEASE / "installer-image.json"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


SYNTHETIC_PARENT_FILES = {
    "b12x/_lib/dense_gemm.py": b"OLD_DENSE = 1\n",
    "b12x/moe/fused_moe/execution.py": b"OLD_EXEC = 1\n",
    "b12x/_lib/intrinsics.py": b"UNCHANGED_INTRINSICS = 1\n",
}
SYNTHETIC_DERIVED_FILES = {
    "b12x/_lib/ds41_moe_intrinsics.py": b"NEW_LEAF_INTRINSICS = 1\n",
    "b12x/_lib/dense_gemm.py": b"NEW_DENSE = 2\n",
    "b12x/moe/fused_moe/execution.py": b"NEW_EXEC = 2\n",
}


def _synthetic_manifest_and_parent(tmp_path: Path) -> tuple[dict, dict, object, dict, Path]:
    """Build a synthetic manifest, payload dir, lock, and parent reader."""
    parent_image_id = "sha256:" + "a" * 64
    rows = []
    sources_dir = tmp_path / "synthetic-files"
    for rel, data in sorted(SYNTHETIC_DERIVED_FILES.items()):
        inherited = SYNTHETIC_PARENT_FILES.get(rel)
        rows.append(
            {
                "path": rel,
                "package": "b12x",
                "inherited_sha256": sha(inherited) if inherited is not None else None,
                "sha256": sha(data),
                "bytes": len(data),
            }
        )
        dst = sources_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)

    record = {
        "schema": ds41.SCHEMA,
        "purpose": "synthetic ds41-moe-mxfp8 fixture",
        "parent_release": PARENT_RELEASE,
        "parent_image_id": parent_image_id,
        "site_packages": SITE,
        "sources": {"b12x": {"reference_commits": []}},
        "transport_sources": [],
        "files": rows,
    }
    receipt = {
        "schema": "sparkring-external-installed/v1",
        "composition_sha256": "c" * 64,
        "capabilities": {
            "transport_profile": "tp2-rocenante-adaptive-prepared",
            "transport_manifest_sha256": "3" * 64,
            "runtime_status": {"version": "0.3.8"},
        },
        "files": {SITE + rel: sha(data) for rel, data in SYNTHETIC_PARENT_FILES.items()},
    }
    base_raw = derived_layer.canonical_json(receipt)
    toolchain_raw = derived_layer.canonical_json(
        {"variant": "combined", "parent_receipt_sha256": sha(base_raw)},
        sort_keys=False,
    )
    lock = dict(
        installer_image.default_lock(),
        name=PARENT_RELEASE,
        status_version="0.3.8",
        image_id=parent_image_id,
        image_reference=parent_image_id,
        parent_receipt_sha256=sha(base_raw),
        toolchain_receipt_sha256=sha(toolchain_raw),
        composition_sha256="c" * 64,
        transport_manifest_sha256="3" * 64,
    )
    raw_files = {
        derived_layer.BASE_RECEIPT: base_raw,
        derived_layer.TOOLCHAIN_RECEIPT: toolchain_raw,
        **{SITE + rel: data for rel, data in SYNTHETIC_PARENT_FILES.items()},
    }
    return record, lock, raw_files.__getitem__, receipt, sources_dir


def _exported_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
                elif isinstance(target, ast.Tuple):
                    for elt in target.elts:
                        if isinstance(elt, ast.Name):
                            names.add(elt.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.If):
            for sub in node.body + node.orelse:
                if isinstance(sub, (ast.FunctionDef, ast.ClassDef)):
                    names.add(sub.name)
                elif isinstance(sub, ast.Assign):
                    for target in sub.targets:
                        if isinstance(target, ast.Name):
                            names.add(target.id)
    return names


def _resolve_module(mod_name: str, search_roots: tuple[Path, ...]) -> Path | None:
    rel = Path(*mod_name.split("."))
    for base in search_roots:
        cand_py = base / rel.with_suffix(".py")
        if cand_py.is_file():
            return cand_py
        cand_pkg = base / rel / "__init__.py"
        if cand_pkg.is_file():
            return cand_pkg
    return None


def test_committed_manifest_pins_exact_payload_files_and_parent_lock():
    record = ds41.manifest()
    assert record["parent_release"] == PARENT_RELEASE
    parent_lock = json.loads(PARENT_LOCK_PATH.read_text(encoding="utf-8"))
    assert record["parent_image_id"] == parent_lock["image_id"]

    rows = record["files"]
    assert len(rows) == 19
    added = [row["path"] for row in rows if row["inherited_sha256"] is None]
    assert added == ["b12x/_lib/ds41_moe_intrinsics.py"]
    assert {row["package"] for row in rows} == {"b12x"}

    # Every committed payload file under files/ matches the manifest 1:1 with exact SHA-256, bytes, and LF-only.
    on_disk = sorted(
        p.relative_to(ds41.DEFAULT_SOURCES).as_posix()
        for p in ds41.DEFAULT_SOURCES.rglob("*.py")
    )
    assert on_disk == [row["path"] for row in rows]
    for row in rows:
        data = (ds41.DEFAULT_SOURCES / row["path"]).read_bytes()
        assert b"\r" not in data, f"CR byte found in {row['path']}"
        assert len(data) == row["bytes"], row["path"]
        assert sha(data) == row["sha256"], row["path"]
        ast.parse(data.decode("utf-8"), filename=row["path"])

    # Manifest JSON itself has no CR bytes.
    assert b"\r" not in ds41.MANIFEST.read_bytes()


def test_disjointness_and_no_monolithic_shadowing():
    record = ds41.manifest()
    paths = [row["path"] for row in record["files"]]
    image_paths = {SITE + path for path in paths}

    # Zero overlap with prepared transport sources.
    assert {SITE + row["path"] for row in record["transport_sources"]} == derived_layer.TRANSPORT_SOURCES
    assert not (image_paths & derived_layer.TRANSPORT_SOURCES)

    # Zero overlap with b12x/_lib/intrinsics.py or W36 attention/norm/comm subtrees.
    assert "b12x/_lib/intrinsics.py" not in paths
    for path in paths:
        assert not path.startswith(("b12x/attention/", "b12x/norm/", "b12x/comm/")), path

    # Monolithic parent modules stay monolithic .py files (no shadowing subpackage directories).
    for stem in ds41.MONOLITHIC_MODULE_STEMS:
        assert f"{stem}.py" in paths
        assert not (ds41.DEFAULT_SOURCES / stem).exists()
        assert not any(p.startswith(stem + "/") for p in paths)


def test_payload_ast_and_cross_module_imports():
    """Verify every payload file parses and resolves cross-payload imports cleanly."""
    payload_files = sorted(ds41.DEFAULT_SOURCES.rglob("*.py"))
    payload_modules = {}
    for f in payload_files:
        rel = f.relative_to(ds41.DEFAULT_SOURCES)
        parts = list(rel.with_suffix("").parts)
        mod = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        payload_modules[mod] = f

    for f in payload_files:
        rel = f.relative_to(ds41.DEFAULT_SOURCES)
        parts = list(rel.with_suffix("").parts)
        pkg_parts = parts[:-1]
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(rel))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.level > 0:
                base = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                mod = ".".join(base + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            # Never import from the newer subpackage-only b12x._lib.intrinsics.* layout.
            assert not mod.startswith("b12x._lib.intrinsics."), f"{rel}:{node.lineno}: {mod}"
            assert not mod.startswith("b12x._lib.dense_gemm."), f"{rel}:{node.lineno}: {mod}"
            assert not mod.startswith("b12x.moe._shared.kernels.dynamic."), f"{rel}:{node.lineno}: {mod}"
            if mod in payload_modules:
                names = _exported_names(payload_modules[mod])
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    sub_mod = f"{mod}.{alias.name}"
                    assert alias.name in names or sub_mod in payload_modules, (
                        f"{rel}:{node.lineno}: {mod} missing {alias.name}"
                    )


def test_backported_feature_contracts_in_payload():
    """Spot-check key symbols and invariants of #140, #146, #168, and #237 in the payload."""
    # #140: ExecutionCapacity.input_format, prequantized_input bit, and dynamic prologue bypass
    exec_src = (ds41.DEFAULT_SOURCES / "b12x/moe/fused_moe/execution.py").read_text(encoding="utf-8")
    assert 'input_format: str = "bf16"' in exec_src
    assert '("bf16", "mxfp8")' in exec_src

    impl_src = (ds41.DEFAULT_SOURCES / "b12x/moe/fused_moe/_impl.py").read_text(encoding="utf-8")
    assert "_DYNAMIC_PREQUANTIZED_INPUT_BIT = 1 << 61" in impl_src
    assert "_prequant_route_init_zero_kernel" in impl_src
    assert "_prequant_route_scatter_kernel" in impl_src
    # #237: SM121 tile_m=64 cap for dynamic gated NVFP4
    assert "elif routed_rows < 96 * num_experts or compute_capability == (12, 1):" in impl_src

    # #168: W4A8 M128xN64 Phase 1 & M128xN128 Phase 2 atomic work stealing + 128-bit epilogue
    p1_src = (ds41.DEFAULT_SOURCES / "b12x/moe/_shared/kernels/w4a8_phase1.py").read_text(encoding="utf-8")
    assert "from b12x._lib.ds41_moe_intrinsics import" in p1_src
    assert "from b12x._lib.quant.mxfp4_csf_inline import" in p1_src
    assert "csf_reader" not in p1_src
    assert "p2_task_head: cute.Tensor | None = None" in p1_src
    assert "self.use_l2_evict_b = False" in p1_src
    assert "self.use_l2_evict_b = self.fast_m128_src and self.n64_repacked" not in p1_src

    p2_src = (ds41.DEFAULT_SOURCES / "b12x/moe/_shared/kernels/w4a8_phase2.py").read_text(encoding="utf-8")
    assert "def _stage_slice_m128(" in p2_src
    assert "def _run_task_m128(" in p2_src
    assert "red_add_global_v4_bf16x2" in p2_src
    assert "direct_routes: bool = False" in p2_src
    assert "p1_task_head: cute.Tensor | None = None" in p2_src

    # #146: dense MXFP8 epilogues & SwiGLU quant
    dense_src = (ds41.DEFAULT_SOURCES / "b12x/_lib/dense_gemm.py").read_text(encoding="utf-8")
    assert "rope_cos_sin" in dense_src
    assert "residual" in dense_src
    assert "_validate_mxfp8_bk64_plan" in dense_src

    quant_init = (ds41.DEFAULT_SOURCES / "b12x/quantization/mxfp8/__init__.py").read_text(encoding="utf-8")
    assert "swiglu_quantize_rows" in quant_init
    assert "dense_rows_storage_shapes" in quant_init

    # Tuning contract alignment for prequantized_input and short-M BK64 dense MXFP8 GEMM (K=576).
    moe_tuning_src = (ds41.DEFAULT_SOURCES / "b12x/moe/fused_moe/_tuning.py").read_text(encoding="utf-8")
    assert '"prequantized_input": self.prequantized_input,' in moe_tuning_src
    assert 'if self.prequantized_input:\n            d["prequantized_input"] = True' not in moe_tuning_src
    assert "if type(query.prequantized_input) is not bool:" in moe_tuning_src
    assert "query_schema_version=19," in moe_tuning_src

    gemm_tuning_src = (ds41.DEFAULT_SOURCES / "b12x/gemm/_tuning.py").read_text(encoding="utf-8")
    assert "dense._validate_mxfp8_bk64_plan(" in gemm_tuning_src
    assert "allow_short_m=(query.in_features % 128 != 0)," in gemm_tuning_src


@pytest.mark.parametrize(
    "edit, message",
    [
        (
            lambda r: r["files"].append(dict(r["files"][0], path="b12x/zz.so")),
            "Python file of the b12x package",
        ),
        (
            lambda r: (
                r["files"].append(dict(r["files"][0], path="b12x/preparation/session.py")),
                r["files"].sort(key=lambda row: row["path"]),
            ),
            "prepared transport verifies",
        ),
        (
            lambda r: (
                r["files"].append(dict(r["files"][0], path="b12x/_lib/intrinsics.py")),
                r["files"].sort(key=lambda row: row["path"]),
            ),
            "reserved for disjoint composition",
        ),
        (
            lambda r: (
                r["files"].append(dict(r["files"][0], path="b12x/attention/mla/foo.py")),
                r["files"].sort(key=lambda row: row["path"]),
            ),
            "outside the MoE/MXFP8 layer boundary",
        ),
        (
            lambda r: (
                r["files"].append(dict(r["files"][0], path="b12x/_lib/dense_gemm/__init__.py")),
                r["files"].sort(key=lambda row: row["path"]),
            ),
            "shadow a monolithic parent",
        ),
        (
            lambda r: (
                r["files"].append(dict(r["files"][0], path="b12x/moe/_shared/kernels/dynamic/kernel.py")),
                r["files"].sort(key=lambda row: row["path"]),
            ),
            "shadow a monolithic parent",
        ),
        (
            lambda r: r["files"].insert(0, dict(r["files"][-1])),
            "each file once, sorted",
        ),
        (
            lambda r: r["files"][1].update(sha256=r["files"][1]["inherited_sha256"]),
            "differing from the parent",
        ),
        (
            lambda r: r.update(site_packages="/usr/lib/python3/dist-packages/"),
            "site-packages directory",
        ),
    ],
)
def test_manifest_rejects_disallowed_paths_and_mutations(tmp_path, edit, message):
    record = copy.deepcopy(ds41.manifest())
    edit(record)
    path = tmp_path / "sources.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        ds41.manifest(path)


def test_prepare_layer_dry_run_against_synthetic_parent(tmp_path):
    record, lock, read, receipt, sources_dir = _synthetic_manifest_and_parent(tmp_path)
    lyr = ds41.layer(ds41.directory_reader(sources_dir), record)
    result = derived_layer.prepare_layer(lyr, lock, read, tmp_path / "context")
    context = Path(result["context"])
    plan = json.loads((context / "plan.json").read_text(encoding="utf-8"))

    assert plan["added"] == [SITE + "b12x/_lib/ds41_moe_intrinsics.py"]
    assert plan["replaced"] == sorted(
        SITE + rel for rel in SYNTHETIC_PARENT_FILES if rel in SYNTHETIC_DERIVED_FILES
    )
    derived = json.loads(
        (context / "files" / derived_layer.BASE_RECEIPT.lstrip("/")).read_text(encoding="utf-8")
    )
    for row in record["files"]:
        written = (context / "files" / (SITE + row["path"]).lstrip("/")).read_bytes()
        assert sha(written) == row["sha256"]
        assert derived["files"][SITE + row["path"]] == row["sha256"]
    assert derived["files"][SITE + "b12x/_lib/intrinsics.py"] == receipt["files"][SITE + "b12x/_lib/intrinsics.py"]
    assert derived["capabilities"] == receipt["capabilities"]
    provenance = json.loads(
        (context / "files" / ds41.PROVENANCE.lstrip("/")).read_text(encoding="utf-8")
    )
    assert set(provenance["files"]) == {SITE + row["path"] for row in record["files"]}
    assert provenance["files"][SITE + "b12x/_lib/ds41_moe_intrinsics.py"]["inherited_sha256"] is None


def test_prepare_refuses_tampered_payload_or_parent_or_wrong_release(tmp_path, capsys):
    record, lock, read, _, sources_dir = _synthetic_manifest_and_parent(tmp_path)

    # 1. Tampered payload file
    tampered_dir = tmp_path / "tampered"
    for row in record["files"]:
        dst = tampered_dir / row["path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        data = (sources_dir / row["path"]).read_bytes()
        if row["path"] == "b12x/moe/fused_moe/execution.py":
            data = data + b"# tampered\n"
        dst.write_bytes(data)
    with pytest.raises(ValueError, match="differs from the pinned ds41-moe-mxfp8 payload"):
        derived_layer.prepare_layer(
            ds41.layer(ds41.directory_reader(tampered_dir), record),
            lock,
            read,
            tmp_path / "ctx1",
        )

    # 2. Tampered parent inherited hash
    bad_record = copy.deepcopy(record)
    bad_record["files"][0]["inherited_sha256"] = "9" * 64
    with pytest.raises(ValueError, match="pinned inherited or resulting"):
        derived_layer.prepare_layer(
            ds41.layer(ds41.directory_reader(sources_dir), bad_record),
            lock,
            read,
            tmp_path / "ctx2",
        )

    # 3. Wrong parent release via CLI
    other_lock = tmp_path / "other-lock.json"
    other_lock.write_text(
        json.dumps(installer_image.default_lock() | {"name": "dev-other"}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        ds41.main(
            [
                "prepare",
                "--parent-lock",
                str(other_lock),
                "--output",
                str(tmp_path / "ctx3"),
            ]
        )
    assert f"derives from {PARENT_RELEASE}" in capsys.readouterr().err


def test_cli_prepare_defaults_sources_to_committed_payload(tmp_path, monkeypatch, capsys):
    record, lock, read, _, sources_dir = _synthetic_manifest_and_parent(tmp_path)
    manifest_path = tmp_path / "sources.json"
    manifest_path.write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(ds41, "MANIFEST", manifest_path)
    monkeypatch.setattr(ds41, "DEFAULT_SOURCES", sources_dir)

    parent_root = tmp_path / "parent-root"
    for rel, data in SYNTHETIC_PARENT_FILES.items():
        dst = parent_root / (SITE + rel).lstrip("/")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
    for receipt_path in (derived_layer.BASE_RECEIPT, derived_layer.TOOLCHAIN_RECEIPT):
        dst = parent_root / receipt_path.lstrip("/")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(read(receipt_path))

    lock_path = tmp_path / "parent-lock.json"
    lock_path.write_text(json.dumps(lock), encoding="utf-8")
    out_dir = tmp_path / "ctx-cli"

    # Invoke without --sources to prove CLI defaults cleanly to DEFAULT_SOURCES.
    ds41.main(
        [
            "prepare",
            "--parent-lock",
            str(lock_path),
            "--parent-root",
            str(parent_root),
            "--output",
            str(out_dir),
        ]
    )
    output = json.loads(capsys.readouterr().out)
    assert Path(output["context"]) == out_dir
    assert (out_dir / "Dockerfile").is_file()


def test_against_extracted_parent_root_when_available(tmp_path):
    """When SPARKRING_PARENT_ROOT is provided, validate full AST/import resolution and real prepare_layer."""
    parent_env = os.environ.get("SPARKRING_PARENT_ROOT")
    if not parent_env:
        pytest.skip("SPARKRING_PARENT_ROOT not set")
    parent_root = Path(parent_env)
    site_root = parent_root / SITE.lstrip("/")
    assert site_root.is_dir()

    # 1. Full b12x.* import resolution across merged (payload over parent) tree.
    search_roots = (ds41.DEFAULT_SOURCES, site_root)
    for f in sorted(ds41.DEFAULT_SOURCES.rglob("*.py")):
        rel = f.relative_to(ds41.DEFAULT_SOURCES)
        pkg_parts = list(rel.with_suffix("").parts)[:-1]
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(rel))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.level > 0:
                base = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                mod = ".".join(base + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            if not mod.startswith("b12x"):
                continue
            target = _resolve_module(mod, search_roots)
            assert target is not None, f"{rel}:{node.lineno}: missing module {mod}"
            names = _exported_names(target)
            for alias in node.names:
                if alias.name == "*":
                    continue
                if alias.name in names:
                    continue
                assert _resolve_module(f"{mod}.{alias.name}", search_roots) is not None, (
                    f"{rel}:{node.lineno}: {mod} missing symbol {alias.name}"
                )

    # 2. Real derived_layer.prepare_layer against the real parent lock & exported root.
    out_dir = tmp_path / "real-ctx"
    ds41.main(
        [
            "prepare",
            "--parent-lock",
            str(PARENT_LOCK_PATH),
            "--parent-root",
            str(parent_root),
            "--output",
            str(out_dir),
        ]
    )
    assert (out_dir / "plan.json").is_file()
    assert (out_dir / "Dockerfile").is_file()
