#!/usr/bin/env python3
"""Validate a SparkRing recipe repository (``sparkring-recipe-repo/v1``) offline.

Checks ``recipes.json``, catalog and research-catalog profiles, serving
configurations, release locks (v1/v2/v3), checkpoint pin manifests, derived
checkpoint manifests, thinking/storage tables, and optional locked profile
assets against SparkRing's core schema validators.

Works against both the bundled in-repo tree (Phase 1 default) and any external
recipe repository or synthetic fixture via ``--recipes-dir PATH``.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.common import (  # noqa: E402
    derived_checkpoint,
    image_lock,
    installer,
    installer_image,
    profiles,
    recipe_source,
    serving,
    setup,
    thinking,
    toolchain_profiles,
)


def validate_manifest_references(source: recipe_source.RecipeSource) -> dict:
    """Validate ``recipes.json`` schema and cross-references against the catalogs."""
    manifest = source.manifest(required=True)
    entries = profiles.catalog(source)
    replaced = source.replaced()
    aliases = source.aliases()

    for alias, target in aliases.items():
        if alias in entries:
            raise ValueError(f"recipes.json: alias {alias!r} collides with catalog profile ID")
        if alias in replaced:
            raise ValueError(f"recipes.json: alias {alias!r} collides with replaced profile ID")
        if target not in entries:
            raise ValueError(f"recipes.json: alias {alias!r} points to unknown profile {target!r}")

    for old_id, new_id in replaced.items():
        if old_id in entries:
            raise ValueError(f"recipes.json: replaced ID {old_id!r} is still present in catalog")
        if new_id not in entries:
            raise ValueError(f"recipes.json: replaced ID {old_id!r} points to unknown profile {new_id!r}")

    for (family, nodes), target in source.defaults().items():
        if target not in entries:
            raise ValueError(f"recipes.json: default {family}:{nodes} points to unknown profile {target!r}")

    fallback = manifest.get("default_fallback_lock")
    if fallback is not None:
        source.recipe_path(fallback)

    overrides_rel = manifest.get("experimental_overrides_path")
    if overrides_rel is not None:
        overrides_path = source.resolve_path(overrides_rel, prefer="recipes")
        doc = profiles.read_json(overrides_path)
        if doc.get("schema") != serving.EXPERIMENTAL_OVERRIDES_SCHEMA or not isinstance(doc.get("overrides"), dict):
            raise ValueError(f"{overrides_rel}: expected {serving.EXPERIMENTAL_OVERRIDES_SCHEMA}")

    for rel, expected_sha in (manifest.get("content_sha256") or {}).items():
        actual = hashlib.sha256(source.recipe_path(rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if actual != expected_sha:
            raise ValueError(f"recipes.json: content_sha256 mismatch for {rel}")

    return manifest


def validate_profiles(source: recipe_source.RecipeSource) -> int:
    """Load and resolve every profile in both catalogs."""
    entries = profiles.catalog(source)
    for profile_id in entries:
        profiles.load(profile_id, source)
        profiles.resolve(profile_id, root=source)
    return len(entries)


def validate_releases(source: recipe_source.RecipeSource) -> int:
    """Validate installer releases, capabilities, and every installer-image.json lock."""
    releases_dir = source.releases_dir()
    if not releases_dir.is_dir():
        return 0
    tags_path = releases_dir / "installer-releases.json"
    if tags_path.is_file():
        tags = installer_image.release_tags()
        for tag, release_name in tags.items():
            if not (releases_dir / release_name / "installer-image.json").is_file():
                raise ValueError(f"installer-releases.json: tag {tag!r} references missing release {release_name!r}")
    caps_path = releases_dir / installer_image.CAPABILITIES
    if caps_path.is_file():
        installer_image.capability_records(source)

    replaced = source.replaced()
    lock_count = 0
    for lock_path in sorted(releases_dir.glob("*/installer-image.json")):
        lock = profiles.read_json(lock_path)
        admitted = image_lock.profiles_of(lock)
        if not admitted:
            raise ValueError(f"{lock_path}: image lock admits no profiles")
        checked_any = False
        for profile_id in admitted:
            if profile_id in replaced:
                continue
            image_lock.validate(lock, profile_id)
            checked_any = True
        if not checked_any:
            image_lock.validate(lock, admitted[0])
        lock_count += 1
    return lock_count


def validate_checkpoints(source: recipe_source.RecipeSource) -> tuple[int, int]:
    """Validate serving-profile checkpoint tables, pin manifests, and derived checkpoints."""
    installable = installer.INSTALLABLE
    pin_keys: set[tuple[str, str]] = set()
    derived_keys: set[tuple[str, str]] = set()
    entries = profiles.catalog(source)
    for profile_id in sorted(entries):
        definition, _ = profiles.load(profile_id, source)
        cfg_meta = definition["configuration"]
        if cfg_meta["format"] != "serving-profile":
            continue
        config = profiles.read_json(profiles.local_path(cfg_meta["path"], source))
        default_cp, names = toolchain_profiles.checkpoint_names(config)
        toolchain_profiles.preferred_checkpoint(config)
        if profile_id not in installable:
            continue
        targets = names if names else (None,)
        for cp in targets:
            card = setup.selection(profile_id, cp, root=source)
            pin_path = (
                source.recipes_root
                / "profiles/checkpoints"
                / f"{card['model_repository'].replace('/', '--')}/{card['model_revision']}.json"
            )
            if pin_path.is_file():
                installer.checkpoint_pins(card, root=source)
                pin_keys.add((card["model_repository"], card["model_revision"]))
            derived_model = derived_checkpoint.model_of(card, root=source)
            if derived_model is not None:
                derived_checkpoint.load(card, root=source)
                derived_keys.add((derived_model["repository"], derived_model["revision"]))
    return len(pin_keys), len(derived_keys)


def validate_thinking_and_storage(source: recipe_source.RecipeSource) -> None:
    """Validate thinking catalog and storage-planning policy when present."""
    if (source.recipes_root / thinking.CATALOG).is_file():
        thinking.catalog(source)
    storage_path = source.recipes_root / "profiles/storage-planning.json"
    if storage_path.is_file():
        policy = profiles.read_json(storage_path)
        if policy.get("schema") != "sparkring-storage-planning/v2":
            raise ValueError("profiles/storage-planning.json: expected sparkring-storage-planning/v2")
        for key in ("image_allowance_gib", "compile_cache_allowance_gib"):
            if type(policy.get(key)) is not int or policy[key] <= 0:
                raise ValueError(f"profiles/storage-planning.json: {key} must be a positive integer")
        allowances = policy.get("checkpoint_allowance_gib")
        if not isinstance(allowances, dict) or any(
            not isinstance(repo, str) or type(gib) is not int or gib <= 0
            for repo, gib in allowances.items()
        ):
            raise ValueError("profiles/storage-planning.json: checkpoint_allowance_gib must map repos to positive integers")


def validate_locked_profile_assets(source: recipe_source.RecipeSource) -> int:
    """Verify frozen profile assets in ``glm53-tp4-lock.json`` when present."""
    lock_rel = "runtime/sparkring/source_image/glm53-tp4-lock.json"
    lock_path = source.recipes_root / lock_rel
    if not lock_path.is_file():
        return 0
    lock = profiles.read_json(lock_path)
    for asset, record in lock["profile_assets"].items():
        path = source.resolve_path(asset, prefer="recipes")
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"{asset}: published profile asset changed; preserve the locked bytes")
    return len(lock["profile_assets"])


def _load_generator(source: recipe_source.RecipeSource, relative: str):
    """Load an optional generator script from ``recipes_root`` or ``core_root``, or return None."""
    for root in (source.recipes_root, source.core_root):
        script_path = root / relative
        if not script_path.is_file():
            continue
        if root == source.core_root and root == ROOT:
            return importlib.import_module(relative.removesuffix(".py").replace("/", "."))
        mod_name = f"_sparkring_recipe_gen_{Path(relative).stem}"
        spec = importlib.util.spec_from_file_location(mod_name, script_path)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    return None


def validate_all(
    recipes_dir: str | Path | None = None,
    *,
    core_root: str | Path | None = None,
    check_generated: bool = False,
) -> dict:
    """Run all recipe-repository validations and return a summary dictionary."""
    core = Path(core_root).resolve() if core_root is not None else ROOT
    source = (
        recipe_source.resolve(recipes_dir, core_root=core)
        if recipes_dir is not None
        else recipe_source.resolve(core_root=core)
    )
    with recipe_source.use(source):
        validate_manifest_references(source)
        profile_count = validate_profiles(source)
        lock_count = validate_releases(source)
        pin_count, derived_count = validate_checkpoints(source)
        validate_thinking_and_storage(source)
        locked_assets = validate_locked_profile_assets(source)
        generated = 0
        enhancements = 0
        if check_generated:
            if (source.recipes_root / "profiles/compatibility.json").is_file() and (
                source.recipes_root / "README.md"
            ).is_file():
                gen_profiles = _load_generator(source, "scripts/generate_profiles.py")
                if gen_profiles is not None:
                    generated = gen_profiles.generate(check=True, root=source.recipes_root)
            if (source.recipes_root / "performance/enhancements.json").is_file():
                gen_enhancements = _load_generator(source, "scripts/generate_enhancements.py")
                if gen_enhancements is not None:
                    enhancements = gen_enhancements.generate(check=True, root=source.recipes_root)
    return {
        "recipes_root": str(source.recipes_root),
        "mode": source.mode,
        "profiles": profile_count,
        "image_locks": lock_count,
        "checkpoint_pins": pin_count,
        "derived_checkpoints": derived_count,
        "locked_assets": locked_assets,
        "generated": generated,
        "enhancements": enhancements,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    recipe_source.add_recipes_dir_argument(parser)
    parser.add_argument("--core-root", type=Path, default=None, help="SparkRing core checkout root")
    parser.add_argument("--check-generated", action="store_true",
                        help="also check generated profile exports and enhancements when present")
    parser.add_argument("--json", action="store_true", help="emit validation summary as JSON")
    args = parser.parse_args(argv)
    try:
        summary = validate_all(args.recipes_dir, core_root=args.core_root, check_generated=args.check_generated)
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(f"Recipe validation failed: {error}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(
            f"Validated recipe repo {summary['recipes_root']} ({summary['mode']}): "
            f"{summary['profiles']} profiles, {summary['image_locks']} image locks, "
            f"{summary['checkpoint_pins']} checkpoint pins, {summary['derived_checkpoints']} derived checkpoints"
            + (f", {summary['locked_assets']} locked assets" if summary["locked_assets"] else "")
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
