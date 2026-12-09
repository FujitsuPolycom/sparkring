"""Tests for RecipeSource decoupling, synthetic recipe fixture, v2 locks, and external SPARKRING_RECIPES_DIR."""
from __future__ import annotations

import copy
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pytest

from runtime.common import (
    compose,
    derived_checkpoint,
    image_lock,
    installer,
    installer_image,
    profile_aliases,
    profiles,
    recipe_source,
    serving,
    setup,
    thinking,
    toolchain_profiles,
)
from runtime.host import images as host_images, models as host_models, retained_source
from scripts import validate_recipes

CORE_ROOT = recipe_source.CORE_ROOT
FIXTURE_ROOT = CORE_ROOT / "runtime/common/fixtures/recipe_repo"


def test_synthetic_fixture_is_under_15_kb_and_validates():
    files = [p for p in FIXTURE_ROOT.rglob("*") if p.is_file()]
    total_bytes = sum(p.stat().st_size for p in files)
    assert files and total_bytes < 15 * 1024, f"Fixture size {total_bytes} bytes exceeds 15 KB"
    summary = validate_recipes.validate_all(FIXTURE_ROOT, core_root=CORE_ROOT, check_generated=False)
    assert summary["profiles"] == 3
    assert summary["image_locks"] == 1
    assert summary["checkpoint_pins"] == 1
    assert summary["derived_checkpoints"] == 1
    assert validate_recipes.main(["--recipes-dir", str(FIXTURE_ROOT), "--json"]) == 0


def test_manifest_validation_refuses_bad_schema_future_api_and_unknown_keys():
    valid = recipe_source.read_json_unique(FIXTURE_ROOT / "recipes.json")
    assert recipe_source.validate_manifest(valid)["schema"] == recipe_source.MANIFEST_SCHEMA

    bad_schema = {**valid, "schema": "sparkring-recipe-repo/v99"}
    with pytest.raises(ValueError, match="expected schema"):
        recipe_source.validate_manifest(bad_schema)

    future_api = {**valid, "core_api_version": recipe_source.CORE_API_VERSION + 1}
    with pytest.raises(ValueError, match="core_api_version"):
        recipe_source.validate_manifest(future_api)

    extra_key = {**valid, "unexpected_field": True}
    with pytest.raises(ValueError, match="unsupported manifest fields"):
        recipe_source.validate_manifest(extra_key)

    bad_default = {**valid, "defaults": {"not-a-valid-key": "fixture-pair-tp2"}}
    with pytest.raises(ValueError, match="defaults keys"):
        recipe_source.validate_manifest(bad_default)

    bad_sha = {**valid, "content_sha256": {"profiles/catalog.json": "not-a-sha"}}
    with pytest.raises(ValueError, match="content_sha256"):
        recipe_source.validate_manifest(bad_sha)


def test_resolution_precedence_and_fail_closed(tmp_path):
    # 1. Explicit recipes_dir beats SPARKRING_RECIPES_DIR and in-repo.
    src = recipe_source.resolve(FIXTURE_ROOT, core_root=CORE_ROOT, env={recipe_source.ENV_VAR: str(tmp_path)})
    assert src.mode == "explicit" and src.recipes_root == FIXTURE_ROOT.resolve()

    # 2. SPARKRING_RECIPES_DIR beats in-repo.
    src = recipe_source.resolve(None, core_root=CORE_ROOT, env={recipe_source.ENV_VAR: str(FIXTURE_ROOT)})
    assert src.mode == "env" and src.recipes_root == FIXTURE_ROOT.resolve()

    # 3. Default in-repo fallback when unset.
    src = recipe_source.resolve(None, core_root=CORE_ROOT, env={})
    assert src.mode == "in-repo" and src.recipes_root == CORE_ROOT.resolve()

    # 4. System offline recipes dir when core_root has no bundled catalog (Phase 3 layout).
    empty_core = tmp_path / "slim_core"
    empty_core.mkdir()
    src = recipe_source.resolve(None, core_root=empty_core, env={}, system_dir=FIXTURE_ROOT)
    assert src.mode == "system" and src.recipes_root == FIXTURE_ROOT.resolve()

    # 5. Fail-closed on missing recipes.json or missing directory.
    no_manifest = tmp_path / "no_manifest"
    no_manifest.mkdir()
    with pytest.raises(ValueError, match="Missing recipes.json"):
        recipe_source.resolve(no_manifest, core_root=CORE_ROOT, env={})
    with pytest.raises(ValueError, match="does not exist"):
        recipe_source.resolve(tmp_path / "missing_dir", core_root=CORE_ROOT, env={})
    with pytest.raises(ValueError, match="No recipe repository found"):
        recipe_source.resolve(None, core_root=empty_core, env={}, system_dir=tmp_path / "absent_system")


def test_path_traversal_and_cross_root_resolution(tmp_path):
    src = recipe_source.RecipeSource(core_root=CORE_ROOT, recipes_root=FIXTURE_ROOT, mode="explicit")
    for bad in ("../outside.json", "/etc/passwd", "profiles\\catalog.json", "profiles/\x00bad", ""):
        with pytest.raises(ValueError):
            src.recipe_path(bad)
        with pytest.raises(ValueError):
            src.core_path(bad)

    # Core module resolves from core_root while recipe profile resolves from recipes_root.
    assert src.resolve_path("runtime/common/toolchain_profiles.py", prefer="core") == (
        CORE_ROOT / "runtime/common/toolchain_profiles.py"
    ).resolve()
    assert src.resolve_path("profiles/catalog.json", prefer="recipes") == (
        FIXTURE_ROOT / "profiles/catalog.json"
    ).resolve()


def test_synthetic_fixture_exercises_full_decoupled_core_stack():
    with recipe_source.use(FIXTURE_ROOT):
        assert sorted(profiles.catalog()) == ["fixture-pair-tp2", "fixture-ring-tp4", "fixture-ring-tp8"]
        assert profile_aliases.canonical("fixture-tp2") == "fixture-pair-tp2"
        assert profile_aliases.canonical("fixture-tp8") == "fixture-ring-tp8"
        assert "fixture-pair-tp2" in (profiles.replacement_message("fixture-old-tp2") or "")

        assert installer_image.SUPPORTED == ("fixture-pair-tp2", "fixture-ring-tp4")
        assert installer_image.SIRCL_ONLY == ("fixture-ring-tp8",)
        assert installer_image.QWEN == ("fixture-pair-tp2",)
        assert installer_image.QWEN4_EXP == ("fixture-pair-tp2",)
        assert compose.SUPPORTED == ("fixture-pair-tp2", "fixture-ring-tp4")
        assert compose.TP4_PROFILES == ("fixture-ring-tp4",)
        assert compose.FABRIC_PROFILES == ("fixture-ring-tp8",)
        assert installer.DEFAULTS == {("fixture", 2): "fixture-pair-tp2", ("fixture", 4): "fixture-ring-tp4"}
        assert installer.INSTALLABLE == frozenset({"fixture-pair-tp2", "fixture-ring-tp4", "fixture-ring-tp8"})

        # Default v3 lock + generic required_vllm_pins enforcement (zero hardcoded model names).
        default_lock = image_lock.default()
        assert default_lock["name"] == "fixture-v3"
        assert image_lock.for_profile("fixture-ring-tp4") == default_lock
        assert image_lock.required_vllm_pins("fixture-ring-tp4") == ("fixture-vllm-pin-v1",)

        missing_pin_lock = copy.deepcopy(default_lock)
        missing_pin_lock["sircl"]["vllm_pins"] = ["some-other-vllm-build"]
        with pytest.raises(ValueError, match="fixture-vllm-pin-v1"):
            image_lock.for_profile("fixture-ring-tp4", missing_pin_lock)

        # Toolchain canonical config check works purely from fixture catalog.
        cfg_tp2 = toolchain_profiles.read(FIXTURE_ROOT / "profiles/fixture-pair-tp2/config.json")
        assert toolchain_profiles.canonical(cfg_tp2) == cfg_tp2
        cfg_tp8 = toolchain_profiles.read(FIXTURE_ROOT / "profiles/fixture-ring-tp8/config.json")
        assert toolchain_profiles.canonical(cfg_tp8) == cfg_tp8
        with pytest.raises(ValueError, match="canonical"):
            toolchain_profiles.canonical({**cfg_tp2, "served_model_name": "Tampered-TP2"})

        # Checkpoint pins + derived checkpoint from derivations/ directory.
        card = setup.selection("fixture-ring-tp4", "derived-demo")
        assert installer.checkpoint_pins(card)["repository"] == "fixture-org/fixture-model"
        manifest = derived_checkpoint.load(card)
        assert manifest is not None and manifest["recipe"]["path"] == "derivations/fixture_derive.py"

        # Thinking + serving defaults + compose split inventory.
        record = thinking.of("fixture-pair-tp2")
        assert record is not None and record["name"] == "fixture-think"
        assert serving.defaults("fixture-pair-tp2") == {"reasoning_effort": "medium"}
        core_inputs, recipe_inputs = compose.source_inventory_split("fixture-pair-tp2")
        assert "runtime/common/recipe_source.py" in core_inputs
        assert "runtime/common/loader-seccomp.json" in core_inputs
        assert "profiles/fixture-pair-tp2/profile.json" in recipe_inputs
        assert "runtime/releases/fixture-v3/installer-image.json" in recipe_inputs
        assert not (set(core_inputs) & set(recipe_inputs))

        # Host discovery CLIs see only fixture profiles & images.
        model_ids = [row["profile"] for row in host_models.catalog()]
        assert sorted(model_ids) == ["fixture-pair-tp2", "fixture-ring-tp4", "fixture-ring-tp8"]
        image_rows = host_images.rows()
        assert len(image_rows) == 1 and image_rows[0]["name"] == "fixture-v3"


def test_external_sparkring_recipes_dir_produces_identical_specs(tmp_path, monkeypatch):
    """Phase 1 exit gate: copied recipes tree outside the checkout produces byte-identical deployments."""
    external = tmp_path / "external_recipes"
    external.mkdir()
    shutil.copy2(CORE_ROOT / "recipes.json", external / "recipes.json")
    shutil.copytree(CORE_ROOT / "profiles", external / "profiles")
    shutil.copytree(CORE_ROOT / "runtime/releases", external / "runtime/releases")
    overrides_dst = external / "overrides/experimental-overrides.json"
    overrides_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CORE_ROOT / "runtime/common/experimental-overrides.json", overrides_dst)

    # Rewrite experimental_overrides_path in external recipes.json to prove overrides load from external tree.
    manifest = json.loads((external / "recipes.json").read_text(encoding="utf-8"))
    manifest["experimental_overrides_path"] = "overrides/experimental-overrides.json"
    (external / "recipes.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    site = compose.read_site(CORE_ROOT / "profiles/qwen38-flash-next-tp2/compose/site.example.yaml")
    in_repo_manifest, in_repo_files = compose.build("qwen38-flash-next-tp2", site)

    monkeypatch.setenv(recipe_source.ENV_VAR, str(external))
    recipe_source.clear_caches()
    try:
        assert recipe_source.current().mode == "env"
        assert recipe_source.current().recipes_root == external.resolve()
        ext_manifest, ext_files = compose.build("qwen38-flash-next-tp2", site)
        assert ext_manifest["id"] == in_repo_manifest["id"]
        assert ext_files == in_repo_files
        assert profiles.resolve("glm53-flash-nvfp4-spark-tp4")["profile"] == "glm53-flash-nvfp4-spark-tp4"
        assert serving.experimental_override(serving.ROW_OWNED_PREFILL)["profile"] == "deepseek-v41-flash-tp4"
    finally:
        recipe_source.clear_caches()


def test_install_lock_v2_and_recipe_snapshot_replay(tmp_path, monkeypatch):
    """External recipes create a v2 lock + recipe-snapshot.tar.gz that replays even after source removal."""
    copied_fixture = tmp_path / "copied_fixture"
    shutil.copytree(FIXTURE_ROOT, copied_fixture)

    raw_site = {
        "schema": "sparkring-install-site/v1",
        "name": "fixture-pair",
        "hosts": [
            {"host": "spark0", "management_ip": "192.0.2.10", "fabric_ip": "198.18.20.1", "interface": "enp1s0f0"},
            {"host": "spark1", "management_ip": "192.0.2.11", "fabric_ip": "198.18.20.2", "interface": "enp1s0f0"},
        ],
    }

    monkeypatch.setattr(installer.distribution, "identity", lambda root: "a" * 40)
    monkeypatch.setattr(installer.distribution, "bundle", lambda root, out: Path(out).write_bytes(b"fake-bundle"))

    deploy_dir = tmp_path / "deploy"
    with recipe_source.use(copied_fixture):
        lock_v3 = image_lock.for_profile("fixture-pair-tp2")
        lock = installer.init(
            deploy_dir,
            "fixture-pair-tp2",
            raw_site,
            image_runtime=image_lock.v2_view(lock_v3),
        )
        assert lock["schema"] == installer.LOCK_SCHEMA_V2
        assert lock["recipe_source"]["mode"] == "explicit"
        assert len(lock["recipe_source"]["tree_sha256"]) == 64
        assert len(lock["recipe_source"]["snapshot_sha256"]) == 64
        snapshot_path = deploy_dir / installer.RECIPE_SNAPSHOT_NAME
        assert snapshot_path.is_file()
        assert installer.load(deploy_dir) == lock

    # Remove the original external recipe directory; replay must still work from recipe-snapshot.tar.gz!
    shutil.rmtree(copied_fixture)
    cache_dir = tmp_path / "cache"
    extracted = retained_source.checkout_recipes(deploy_dir, cache_dir)
    assert extracted is not None and (extracted / "recipes.json").is_file()
    status = retained_source.apply(deploy_dir, "saved-status", cache=cache_dir)
    assert status["profile"] == "fixture-pair-tp2"
    assert status["deployment_id"] == lock["id"]

    # Tampered snapshot is refused fail-closed.
    snapshot_path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Recipe snapshot"):
        retained_source.checkout_recipes(deploy_dir, tmp_path / "cache2")
    with recipe_source.use(extracted):
        with pytest.raises(ValueError, match="Recipe snapshot differs"):
            installer.load(deploy_dir)


def test_extract_snapshot_rejects_traversal_and_symlinks(tmp_path):
    for label, setup_member in (
        ("traversal", lambda tar: tar.addfile(tarfile.TarInfo("../escape.txt"), io.BytesIO(b"x"))),
        ("symlink", lambda tar: _add_symlink(tar, "link.json", "/etc/passwd")),
    ):
        archive_path = tmp_path / f"{label}.tar.gz"
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            setup_member(tar)
        raw = buf.getvalue()
        archive_path.write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        with pytest.raises(ValueError):
            recipe_source.extract_snapshot(archive_path, digest, tmp_path / f"out_{label}")


def _add_symlink(tar: tarfile.TarFile, name: str, linkname: str) -> None:
    info = tarfile.TarInfo(name=name)
    info.type = tarfile.SYMTYPE
    info.linkname = linkname
    tar.addfile(info)


def test_sircl_serve_profile_separates_recipes_dir_and_core_root(tmp_path):
    """SIRCL standalone serve loader reads profiles/releases from --recipes-dir and seccomp from --core-root."""
    from spark_transport.sircl.sparkring_sircl.vllm.serve import profile as sircl_profile

    recipes_only = tmp_path / "sircl_recipes"
    pid = "glm53-flash-nvfp4-spark-tp4"
    shutil.copytree(CORE_ROOT / "profiles" / pid, recipes_only / "profiles" / pid)
    shutil.copy2(CORE_ROOT / "profiles/thinking.json", recipes_only / "profiles/thinking.json")
    shutil.copytree(CORE_ROOT / "profiles/checkpoints", recipes_only / "profiles/checkpoints")
    shutil.copytree(CORE_ROOT / "runtime/releases", recipes_only / "runtime/releases")
    assert not (recipes_only / sircl_profile.SECCOMP_RELATIVE).exists()

    loaded = sircl_profile.load(recipes_dir=recipes_only, core_root=CORE_ROOT, profile_id=pid)
    assert loaded.id == pid
    assert loaded.seccomp_policy == (CORE_ROOT / sircl_profile.SECCOMP_RELATIVE).read_bytes()
    assert loaded.repository == recipes_only


def test_validate_recipes_fails_on_broken_alias(tmp_path):
    broken = tmp_path / "broken_recipes"
    shutil.copytree(FIXTURE_ROOT, broken)
    manifest = json.loads((broken / "recipes.json").read_text(encoding="utf-8"))
    manifest["aliases"]["bad-alias"] = "nonexistent-profile"
    (broken / "recipes.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown profile"):
        validate_recipes.validate_all(broken, core_root=CORE_ROOT)
    assert validate_recipes.main(["--recipes-dir", str(broken)]) == 1


def test_check_repository_layout_and_validate_recipes_run_on_stdlib_only():
    """CI's repository-layout job runs on bare stdlib Python without PyYAML or other third-party packages."""
    probe = """
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
fixture = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(root))
allowed = (
    set(sys.stdlib_module_names)
    | set(sys.builtin_module_names)
    | {"runtime", "scripts", "spark_transport", "sparkring_fabric", "integrations"}
)

class BlockThirdParty:
    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split(".")[0]
        if top not in allowed:
            raise ModuleNotFoundError(f"Blocked non-stdlib import: {fullname}", name=fullname)
        return None

sys.meta_path.insert(0, BlockThirdParty())

try:
    import yaml  # noqa: F401
except ModuleNotFoundError:
    pass
else:
    raise AssertionError("BlockThirdParty failed to block yaml")

from runtime.common import compose, installer, recipe_fetch  # noqa: F401
from scripts import check_repository_layout, validate_recipes

pin = recipe_fetch.load_pin(root)
assert pin["schema"] == recipe_fetch.PIN_SCHEMA
assert recipe_fetch.normalize_repo("FujitsuPolycom/sparkring-recipes") == pin["repository"]
assert validate_recipes.main(["--recipes-dir", str(fixture)]) == 0
assert check_repository_layout.validate_locked_profile_assets(root) > 0
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe, str(CORE_ROOT), str(FIXTURE_ROOT)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_phase2_precedence_remote_pin_and_resolve_from_args(tmp_path):
    import argparse
    from runtime.common import recipe_fetch

    bundle_path = tmp_path / "fixture.tar.gz"
    bundled = recipe_fetch.bundle(FIXTURE_ROOT, bundle_path, core_root=CORE_ROOT)
    tar_bytes = bundle_path.read_bytes()
    tar_sha = bundled["sha256"]

    def fail_opener(url, *, timeout=10.0):
        raise AssertionError(f"Unexpected network call to {url}")

    def ok_opener(url, *, timeout=10.0):
        return tar_bytes

    # Phase 2 default resolves bundled in-repo recipes with ZERO network calls.
    in_repo = recipe_source.resolve(None, core_root=CORE_ROOT, env={}, opener=fail_opener)
    assert in_repo.mode == "in-repo" and in_repo.recipes_root == CORE_ROOT.resolve()

    # Tier 3: explicit --recipe-ref beats bundled in-repo.
    cache_dir = tmp_path / "cache"
    remote = recipe_source.resolve(
        None,
        core_root=CORE_ROOT,
        env={},
        recipe_ref="v0.1.0-recipes.1",
        cache_dir=cache_dir,
        opener=ok_opener,
    )
    assert remote.mode == "remote" and remote.ref == "v0.1.0-recipes.1"

    # Tier 6 (Phase 3 unbundled core): unpopulated pin fails closed; populated pin auto-fetches into cache.
    unbundled_core = tmp_path / "unbundled_core"
    pin_file = unbundled_core / "runtime/common/recipe-pin.json"
    pin_file.parent.mkdir(parents=True)
    pin_file.write_text(
        json.dumps(
            {
                "schema": recipe_fetch.PIN_SCHEMA,
                "repository": "https://github.com/FujitsuPolycom/sparkring-recipes",
                "tag": "v0.1.0-recipes.1",
                "commit": None,
                "tarball_url": None,
                "tarball_sha256": None,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="No recipe repository found"):
        recipe_source.resolve(
            None,
            core_root=unbundled_core,
            env={},
            system_dir=tmp_path / "absent_system",
            cache_dir=cache_dir,
            opener=fail_opener,
        )

    pin_file.write_text(
        json.dumps(
            {
                "schema": recipe_fetch.PIN_SCHEMA,
                "repository": "https://github.com/FujitsuPolycom/sparkring-recipes",
                "tag": "v0.1.0-recipes.1",
                "commit": "d" * 40,
                "tarball_url": "https://github.com/FujitsuPolycom/sparkring-recipes/releases/download/v0.1.0-recipes.1/recipes.tar.gz",
                "tarball_sha256": tar_sha,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    pinned = recipe_source.resolve(
        None,
        core_root=unbundled_core,
        env={},
        system_dir=tmp_path / "absent_system",
        cache_dir=cache_dir,
        opener=ok_opener,
    )
    assert pinned.mode == "pinned" and pinned.revision == "d" * 40

    # CLI helper add_recipe_arguments + resolve_from_args refuses conflicting flags.
    parser = argparse.ArgumentParser()
    recipe_source.add_recipe_arguments(parser)
    args = parser.parse_args(["--recipes-dir", str(FIXTURE_ROOT), "--recipe-ref", "v0.1.0-recipes.1"])
    assert recipe_source.has_recipe_overrides(args)
    with pytest.raises(ValueError, match="Cannot combine"):
        recipe_source.resolve_from_args(args, core_root=CORE_ROOT, env={})

