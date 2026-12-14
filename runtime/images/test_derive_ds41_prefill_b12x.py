"""Offline tests and AST/symbol audits for the DS4.1 prefill B12X derived layer."""

from __future__ import annotations

import ast
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile

import pytest

from runtime.common import image_lock, installer_image
from runtime.images import derive_ds41_prefill_b12x as ds41
from runtime.images import derived_layer

ROOT = Path(__file__).resolve().parents[2]
SITE = derived_layer.SITE
PARENT_RELEASE = "dev-20261016-sparkcache-4a17f1f5198e-status038"
PARENT_LOCK_PATH = ROOT / "runtime/releases" / PARENT_RELEASE / "installer-image.json"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def payload_tar_bytes(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as bundle:
        for path, data in sorted(files.items()):
            entry = tarfile.TarInfo(path)
            entry.size = len(data)
            entry.mode = 0o644
            bundle.addfile(entry, io.BytesIO(data))
    return buffer.getvalue()


def _exported_symbols(path: Path, modules: dict[str, Path], mod_name: str) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    syms: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            syms.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    syms.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            syms.add(node.target.id)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                syms.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                syms.add(alias.asname or alias.name.split(".")[0])
    if path.name == "__init__.py":
        prefix = mod_name + "."
        for candidate in modules:
            if candidate.startswith(prefix):
                syms.add(candidate[len(prefix) :].split(".")[0])
    return syms


def _synthetic_parent(tmp_path: Path, record: dict, *, lock_name: str | None = None):
    """Build a synthetic v3 parent root + lock whose files match the manifest's inherited pins."""
    parent_lock = json.loads(PARENT_LOCK_PATH.read_text(encoding="utf-8"))
    root = tmp_path / "parent_root"
    file_hashes: dict[str, str] = {}
    for row in record["files"]:
        if row["inherited_sha256"] is None:
            continue
        target = SITE + row["path"]
        # Use synthetic bytes matching an updated manifest copy for offline tests, or exact bytes.
        content = f"# parent placeholder for {row['path']}\n".encode("utf-8")
        dest = root / target.lstrip("/")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        file_hashes[target] = sha(content)
    # Also include untouched parent files (including transport sources and _lib/intrinsics.py).
    for extra_rel in (
        "b12x/_lib/intrinsics.py",
        "b12x/preparation/session.py",
        "b12x/moe/fused_moe/_impl.py",
    ):
        target = SITE + extra_rel
        content = f"# untouched {extra_rel}\n".encode("utf-8")
        dest = root / target.lstrip("/")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        file_hashes[target] = sha(content)

    # Re-pin a copy of record to the synthetic parent bytes so prepare_layer verifies exact hashes.
    test_record = copy.deepcopy(record)
    for row in test_record["files"]:
        if row["inherited_sha256"] is not None:
            row["inherited_sha256"] = file_hashes[SITE + row["path"]]

    receipt = {
        "schema": "sparkring-external-installed/v1",
        "composition_sha256": parent_lock["composition_sha256"],
        "capabilities": {
            "transport_profile": parent_lock["transport_profile"],
            "transport_manifest_sha256": parent_lock["transport_manifest_sha256"],
            "runtime_status": {"version": parent_lock["status_version"]},
        },
        "files": file_hashes,
    }
    base_raw = derived_layer.canonical_json(receipt)
    toolchain_raw = derived_layer.canonical_json(
        {"variant": "combined", "parent_receipt_sha256": sha(base_raw)},
        sort_keys=False,
    )
    for path, raw in (
        (derived_layer.BASE_RECEIPT, base_raw),
        (derived_layer.TOOLCHAIN_RECEIPT, toolchain_raw),
    ):
        dest = root / path.lstrip("/")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)

    lock = dict(
        parent_lock,
        name=lock_name or parent_lock["name"],
        image_id="sha256:" + "d" * 64 if lock_name else parent_lock["image_id"],
        parent_receipt_sha256=sha(base_raw),
        toolchain_receipt_sha256=sha(toolchain_raw),
    )
    return root, lock, test_record, receipt


def test_committed_manifest_and_payload_files_match_pins():
    record = ds41.manifest()
    parent_lock = json.loads(PARENT_LOCK_PATH.read_text(encoding="utf-8"))
    assert record["parent_release"] == PARENT_RELEASE
    assert record["parent_image_id"] == parent_lock["image_id"]

    rows = record["files"]
    assert len(rows) == 12
    added = [row["path"] for row in rows if row["inherited_sha256"] is None]
    assert added == [ds41.ADDED_INTRINSICS]
    assert {row["package"] for row in rows} == {"b12x"}

    # Transport sources remain untouched and explicitly catalogued.
    assert {
        SITE + row["path"] for row in record["transport_sources"]
    } == derived_layer.TRANSPORT_SOURCES
    assert not ({SITE + row["path"] for row in rows} & derived_layer.TRANSPORT_SOURCES)
    assert ds41.ADDED_INTRINSICS in {row["path"] for row in rows}
    assert "b12x/_lib/intrinsics.py" not in {row["path"] for row in rows}

    # On-disk payload tree matches the manifest 1:1 with exact SHA-256, bytes, and LF endings.
    on_disk = sorted(
        path.relative_to(ds41.DEFAULT_SOURCES).as_posix()
        for path in ds41.DEFAULT_SOURCES.rglob("*")
        if path.is_file()
    )
    assert on_disk == [row["path"] for row in rows]
    for row in rows:
        data = (ds41.DEFAULT_SOURCES / row["path"]).read_bytes()
        assert b"\r" not in data, f"CR byte found in {row['path']}"
        assert len(data) == row["bytes"], row["path"]
        assert sha(data) == row["sha256"], row["path"]


def test_payload_ast_imports_cutlass470_and_tma_fencing_audit():
    payload_modules: dict[str, Path] = {}
    for path in sorted(ds41.DEFAULT_SOURCES.rglob("*.py")):
        rel = path.relative_to(ds41.DEFAULT_SOURCES).with_suffix("")
        parts = list(rel.parts)
        mod = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        payload_modules[mod] = path

    exported = {
        mod: _exported_symbols(path, payload_modules, mod)
        for mod, path in payload_modules.items()
    }

    for mod, path in sorted(payload_modules.items()):
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(path))
        pkg_parts = mod.split(".")[:-1]

        # CUTLASS DSL 4.7.0 compatibility: no fence_view_async_shared attribute.
        assert "fence_view_async_shared" not in text, mod

        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    base = pkg_parts[: len(pkg_parts) - node.level + 1]
                    target = ".".join(base + ([node.module] if node.module else []))
                else:
                    target = node.module or ""
                # Parent image has flat b12x._lib.intrinsics / b12x._lib.utils modules,
                # and no b12x._lib.pipeline or b12x.norm.mhc._alias modules.
                assert not target.startswith("b12x._lib.intrinsics."), (mod, target)
                assert not target.startswith("b12x._lib.utils."), (mod, target)
                assert target != "b12x._lib.pipeline", mod
                assert target != "b12x.norm.mhc._alias", mod
                if target in payload_modules:
                    for alias in node.names:
                        if alias.name != "*":
                            assert alias.name in exported[target], (
                                f"{mod}:{node.lineno} imports missing {alias.name} from {target}"
                            )

    # Verify key backported features & TMA fencing invariants in owned files.
    prefill_mg = (
        ds41.DEFAULT_SOURCES / "b12x/attention/_shared/mla/prefill_mg.py"
    ).read_text(encoding="utf-8")
    assert "cute.arch.mbarrier_init_fence()" in prefill_mg
    assert prefill_mg.count('cute.arch.fence_proxy("async.shared", space="cta")') == 2
    assert "streaming_output=True" in prefill_mg
    assert "s1_qk_dsv41_source_mg2" in prefill_mg
    assert "s6_xv_dsv41_source_mg2" in prefill_mg

    kernel_py = (
        ds41.DEFAULT_SOURCES / "b12x/attention/_shared/mla/kernel.py"
    ).read_text(encoding="utf-8")
    assert "cute.arch.mbarrier_init_fence()" in kernel_py
    assert 'cute.arch.fence_proxy("async.shared", space="cta")' in kernel_py

    mhc_kernels = (ds41.DEFAULT_SOURCES / "b12x/norm/mhc/_kernels.py").read_text(
        encoding="utf-8"
    )
    fenced_release = (
        '                cute.arch.fence_proxy("async.shared", space="cta")\n'
        "                cute.arch.sync_warp()\n"
        "                load_pipeline.consumer_release(consumer_state)"
    )
    assert mhc_kernels.count(fenced_release) == 2
    assert "def lagged_ready_kernel(" in mhc_kernels
    assert "_PREFILL_TF32_TMA_LONG_4096_K_SPLITS = 4" in mhc_kernels

    mla_compress = (
        ds41.DEFAULT_SOURCES / "b12x/attention/mla_compress/_cute.py"
    ).read_text(encoding="utf-8")
    assert "pack_f32x2_to_bf16x2" in mla_compress
    assert '"attention.mla_compress.cute", 2, key' in mla_compress


def test_optional_extracted_parent_root_full_symbol_and_prepare_audit(tmp_path):
    """When SPARKRING_B12X_PARENT_ROOT is set, audit all imports and prepare against it."""
    env_root = os.environ.get("SPARKRING_B12X_PARENT_ROOT")
    if not env_root:
        pytest.skip("SPARKRING_B12X_PARENT_ROOT not set")
    parent_root = Path(env_root)
    site_root = parent_root / SITE.lstrip("/")
    assert (site_root / "b12x").is_dir()

    merged_modules: dict[str, Path] = {}
    for root in (site_root, ds41.DEFAULT_SOURCES):
        for path in (root / "b12x").rglob("*.py"):
            rel = path.relative_to(root).with_suffix("")
            parts = list(rel.parts)
            mod = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
            merged_modules[mod] = path

    sym_cache: dict[str, set[str]] = {}
    for path in sorted(ds41.DEFAULT_SOURCES.rglob("*.py")):
        rel = path.relative_to(ds41.DEFAULT_SOURCES).with_suffix("")
        parts = list(rel.parts)
        mod = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        pkg_parts = parts[:-1]
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    base = pkg_parts[: len(pkg_parts) - node.level + 1]
                    target = ".".join(base + ([node.module] if node.module else []))
                else:
                    target = node.module or ""
                if not target.startswith("b12x"):
                    continue
                assert target in merged_modules, f"{mod}:{node.lineno} missing {target}"
                if target not in sym_cache:
                    sym_cache[target] = _exported_symbols(
                        merged_modules[target], merged_modules, target
                    )
                for alias in node.names:
                    if alias.name != "*":
                        assert (
                            alias.name in sym_cache[target]
                            or f"{target}.{alias.name}" in merged_modules
                        ), f"{mod}:{node.lineno} missing {alias.name} in {target}"

    # Exercise full prepare against the real extracted parent root and lock.
    context = tmp_path / "real_context"
    ds41.main(
        [
            "prepare",
            "--parent-lock",
            str(PARENT_LOCK_PATH),
            "--parent-root",
            str(parent_root),
            "--output",
            str(context),
        ]
    )
    plan = json.loads((context / "plan.json").read_text(encoding="utf-8"))
    assert plan["added"] == [SITE + ds41.ADDED_INTRINSICS]
    assert len(plan["replaced"]) == 11


@pytest.mark.parametrize(
    "edit, message",
    [
        (
            lambda r: r["files"].append(dict(r["files"][0], path="b12x/zz.so")),
            "Python file of the b12x package",
        ),
        (
            lambda r: (
                r["files"].append(
                    dict(r["files"][0], path="b12x/preparation/session.py")
                ),
                r["files"].sort(key=lambda row: row["path"]),
            ),
            "prepared transport verifies",
        ),
        (
            lambda r: (
                r["files"].append(
                    dict(
                        r["files"][1],
                        path="b12x/_lib/intrinsics.py",
                    )
                ),
                r["files"].sort(key=lambda row: row["path"]),
            ),
            "disjoint MLA/mHC layer scope",
        ),
        (
            lambda r: (
                r["files"].append(
                    dict(
                        r["files"][1],
                        path="b12x/moe/fused_moe/_impl.py",
                    )
                ),
                r["files"].sort(key=lambda row: row["path"]),
            ),
            "disjoint MLA/mHC layer scope",
        ),
        (
            lambda r: (
                r["files"].append(
                    dict(
                        r["files"][1],
                        path="b12x/gemm/_tuning.py",
                    )
                ),
                r["files"].sort(key=lambda row: row["path"]),
            ),
            "disjoint MLA/mHC layer scope",
        ),
        (
            lambda r: (
                r["files"].append(
                    dict(
                        r["files"][1],
                        path="b12x/comm/pcie/pcie_dma.py",
                    )
                ),
                r["files"].sort(key=lambda row: row["path"]),
            ),
            "disjoint MLA/mHC layer scope",
        ),
        (
            lambda r: r["files"][1].update(inherited_sha256=None),
            "Only b12x/_lib/ds41_prefill_intrinsics.py may be added",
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
            lambda r: r["files"][1].update(package="vllm"),
            "Python file of the b12x package",
        ),
        (
            lambda r: r.update(site_packages="/usr/lib/python3/dist-packages/"),
            "site-packages directory",
        ),
    ],
)
def test_manifest_outside_owners_or_disjoint_scope_is_refused(tmp_path, edit, message):
    record = copy.deepcopy(ds41.manifest())
    edit(record)
    path = tmp_path / "sources.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        ds41.manifest(path)


def test_prepare_context_writes_pinned_files_and_rerecords_v3_lock(tmp_path):
    record = ds41.manifest()
    root, lock, test_record, parent_receipt = _synthetic_parent(tmp_path, record)
    layer = ds41.layer(ds41.directory_reader(ds41.DEFAULT_SOURCES), test_record)
    result = derived_layer.prepare_layer(
        layer, lock, derived_layer.root_reader(root), tmp_path / "context"
    )
    context = Path(result["context"])
    plan = json.loads((context / "plan.json").read_text(encoding="utf-8"))
    assert plan["added"] == [SITE + ds41.ADDED_INTRINSICS]
    assert len(plan["replaced"]) == 11

    derived_base = json.loads(
        (context / "files" / derived_layer.BASE_RECEIPT.lstrip("/")).read_text(
            encoding="utf-8"
        )
    )
    for row in test_record["files"]:
        target = SITE + row["path"]
        written = (context / "files" / target.lstrip("/")).read_bytes()
        expected = (ds41.DEFAULT_SOURCES / row["path"]).read_bytes()
        assert written == expected
        assert derived_base["files"][target] == row["sha256"]

    # Untouched parent files (intrinsics.py, transport, MoE) and capabilities stay intact.
    for untouched in (
        "b12x/_lib/intrinsics.py",
        "b12x/preparation/session.py",
        "b12x/moe/fused_moe/_impl.py",
    ):
        assert (
            derived_base["files"][SITE + untouched]
            == parent_receipt["files"][SITE + untouched]
        )
    assert derived_base["capabilities"] == parent_receipt["capabilities"]

    provenance = json.loads(
        (context / "files" / ds41.PROVENANCE.lstrip("/")).read_text(encoding="utf-8")
    )
    assert set(provenance["files"]) == {SITE + row["path"] for row in test_record["files"]}
    assert provenance["files"][SITE + ds41.ADDED_INTRINSICS]["inherited_sha256"] is None

    locked = derived_layer.derived_lock(
        plan, {"Id": "sha256:" + "e" * 64, "Size": 32_000_000_000}, "dev-ds41-b12x"
    )
    assert locked["schema"] == image_lock.SCHEMA_V3
    assert locked["sircl"] == lock["sircl"]
    assert locked["libsircl"] == lock["libsircl"]
    assert locked["vllm_plugins"] == lock["vllm_plugins"]
    assert locked["profiles"] == lock["profiles"]
    assert locked["transport_manifest_sha256"] == lock["transport_manifest_sha256"]


def test_tampered_source_or_crlf_or_mismatched_parent_is_refused(tmp_path):
    record = ds41.manifest()
    root, lock, test_record, _ = _synthetic_parent(tmp_path, record)

    # Tampered source file bytes.
    bad_dir = tmp_path / "bad_sources"
    for row in test_record["files"]:
        dest = bad_dir / row["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ds41.DEFAULT_SOURCES / row["path"]).read_bytes())
    (bad_dir / ds41.ADDED_INTRINSICS).write_bytes(b"TAMPERED = 1\n")
    with pytest.raises(ValueError, match="differs from the pinned ds41-prefill-b12x"):
        derived_layer.prepare_layer(
            ds41.layer(ds41.directory_reader(bad_dir), test_record),
            lock,
            derived_layer.root_reader(root),
            tmp_path / "ctx_bad_src",
        )

    # CR byte in source is rejected before digest check.
    (bad_dir / ds41.ADDED_INTRINSICS).write_bytes(b"CRLF = 1\r\n")
    with pytest.raises(ValueError, match="contains CR bytes"):
        derived_layer.prepare_layer(
            ds41.layer(ds41.directory_reader(bad_dir), test_record),
            lock,
            derived_layer.root_reader(root),
            tmp_path / "ctx_crlf",
        )

    # Parent file digest mismatch fails closed.
    bad_parent = copy.deepcopy(test_record)
    bad_parent["files"][1]["inherited_sha256"] = "9" * 64
    with pytest.raises(ValueError, match="pinned inherited or resulting"):
        derived_layer.prepare_layer(
            ds41.layer(ds41.directory_reader(ds41.DEFAULT_SOURCES), bad_parent),
            lock,
            derived_layer.root_reader(root),
            tmp_path / "ctx_bad_parent",
        )


def test_payload_tar_reader_verifies_inventory_and_optional_digest(tmp_path):
    record = ds41.manifest()
    files = {
        row["path"]: (ds41.DEFAULT_SOURCES / row["path"]).read_bytes()
        for row in record["files"]
    }
    archive = tmp_path / "ds41_payload.tar"
    archive.write_bytes(payload_tar_bytes(files))
    read = ds41.payload_reader(archive, record)
    assert all(read(path) == data for path, data in files.items())

    extra = tmp_path / "extra.tar"
    extra.write_bytes(payload_tar_bytes({**files, "b12x/extra.py": b"x = 1\n"}))
    with pytest.raises(ValueError, match="differ from the manifest"):
        ds41.payload_reader(extra, record)

    pinned = copy.deepcopy(record)
    pinned["payload"] = {"file": "ds41_payload.tar", "sha256": "0" * 64}
    with pytest.raises(ValueError, match="is not the payload"):
        ds41.payload_reader(archive, pinned)


def test_prepare_cli_refuses_other_parent_unless_restack(tmp_path, capsys, monkeypatch):
    other = tmp_path / "other-lock.json"
    other.write_text(
        json.dumps(installer_image.default_lock() | {"name": "dev-other"}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        ds41.main(
            [
                "prepare",
                "--parent-lock",
                str(other),
                "--output",
                str(tmp_path / "ctx_refused"),
            ]
        )
    assert f"derives from {PARENT_RELEASE}" in capsys.readouterr().err

    # With --restack, stacking onto a disjoint derived lock succeeds when pins match.
    record = ds41.manifest()
    root, lock, test_record, _ = _synthetic_parent(
        tmp_path, record, lock_name="dev-20261016-w37-moe-derived"
    )
    stacked_lock = tmp_path / "stacked-lock.json"
    stacked_lock.write_text(json.dumps(lock), encoding="utf-8")
    monkeypatch.setattr(ds41, "manifest", lambda path=ds41.MANIFEST: test_record)
    context = tmp_path / "ctx_restack"
    ds41.main(
        [
            "prepare",
            "--restack",
            "--parent-lock",
            str(stacked_lock),
            "--parent-root",
            str(root),
            "--output",
            str(context),
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert out["files"] == 12
    assert Path(out["context"]) == context.resolve()
