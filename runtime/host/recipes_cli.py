"""Manage SparkRing model recipe sources, verified cache, validation, and airgap bundles.

Implements ``sparkring recipes {status,pull,verify,bundle}`` on top of
``runtime.common.recipe_source``, ``runtime.common.recipe_fetch``, and
``scripts.validate_recipes``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from runtime.common import recipe_fetch, recipe_source
from runtime.host import colour

STATUS_SCHEMA = "sparkring-recipe-status/v1"


def status_document(
    *,
    recipes_dir: str | Path | None = None,
    recipe_repo: str | None = None,
    recipe_ref: str | None = None,
    allow_unpinned_recipes: bool = False,
    core_root: str | Path | None = None,
    cache_dir: str | Path | None = None,
    system_dir: Path = recipe_source.SYSTEM_RECIPES_DIR,
    env: dict[str, str] | None = None,
    opener: Any = None,
) -> dict[str, Any]:
    """Build a structured status document for active recipes, pin state, system dir, and cache."""
    core = Path(core_root).resolve() if core_root is not None else recipe_source.CORE_ROOT
    active: dict[str, Any] | None = None
    active_error: str | None = None
    try:
        source = recipe_source.resolve(
            recipes_dir,
            core_root=core,
            env=env,
            system_dir=system_dir,
            recipe_repo=recipe_repo,
            recipe_ref=recipe_ref,
            allow_unpinned_recipes=allow_unpinned_recipes,
            cache_dir=cache_dir,
            opener=opener,
        )
        manifest = source.manifest(required=False)
        active = {
            "mode": source.mode,
            "recipes_root": str(source.recipes_root),
            "core_root": str(source.core_root),
            "repo": source.repo or manifest.get("repository"),
            "ref": source.ref,
            "revision": source.revision,
            "schema": manifest.get("schema"),
            "core_api_version": manifest.get("core_api_version"),
            "min_sparkring_version": manifest.get("min_sparkring_version"),
        }
    except (ValueError, OSError) as exc:
        active_error = str(exc)

    pin_file = recipe_fetch.pin_path(core)
    pin: dict[str, Any] | None = None
    pin_error: str | None = None
    pin_populated = False
    pin_cached = False
    if pin_file.is_file():
        try:
            pin = recipe_fetch.load_pin(core)
            pin_populated = recipe_fetch.is_pin_populated(pin)
            if pin_populated:
                pin_cached = recipe_fetch.is_pin_cached(pin, core_root=core, cache_dir=cache_dir, env=env)
        except (ValueError, OSError) as exc:
            pin_error = str(exc)

    sys_path = Path(system_dir)
    system_present = (sys_path / recipe_source.MANIFEST_NAME).is_file()
    resolved_cache = recipe_fetch.cache_root(cache_dir, env=env)
    cached_entries = recipe_fetch.list_cached(resolved_cache, core_root=core, env=env)

    return {
        "schema": STATUS_SCHEMA,
        "active": active,
        "active_error": active_error,
        "pin_path": str(pin_file),
        "pin": pin,
        "pin_populated": pin_populated,
        "pin_cached": pin_cached,
        "pin_error": pin_error,
        "system_dir": str(sys_path),
        "system_present": system_present,
        "cache_dir": str(resolved_cache),
        "cached_entries": cached_entries,
    }


def _print_status(doc: dict[str, Any]) -> None:
    active = doc["active"]
    if active is not None:
        print(f"Active recipes: {active['recipes_root']}  [{active['mode']}]")
        if active.get("repo"):
            print(f"  Repository : {active['repo']}")
        if active.get("ref"):
            print(f"  Ref        : {active['ref']}")
        if active.get("revision"):
            print(f"  Revision   : {active['revision']}")
        if active.get("schema"):
            print(f"  Manifest   : {active['schema']} (core_api_version={active.get('core_api_version')})")
    else:
        print(f"Active recipes: unavailable ({doc['active_error']})")

    pin = doc["pin"]
    if pin is not None:
        state = "pinned, cached" if doc["pin_cached"] else ("pinned, not cached" if doc["pin_populated"] else "pending commit/sha256")
        print(f"Pinned release: {pin['repository']} @ {pin.get('tag') or pin.get('commit') or 'unset'}  [{state}]")
        if pin.get("commit"):
            print(f"  Commit     : {pin['commit']}")
        if pin.get("tarball_sha256"):
            print(f"  SHA-256    : {pin['tarball_sha256']}")
    elif doc["pin_error"]:
        print(f"Pinned release: invalid ({doc['pin_error']})")
    else:
        print("Pinned release: none")

    sys_state = "present" if doc["system_present"] else "absent"
    print(f"System recipes: {doc['system_dir']}  [{sys_state}]")
    entries = doc["cached_entries"]
    print(f"Cache dir     : {doc['cache_dir']}  ({len(entries)} cached)")
    for entry in entries:
        validity = "valid" if entry["valid"] else "invalid"
        label = entry.get("ref") or entry["key"]
        print(f"  - {entry['key']}  ({label}, {validity})")
    print(
        colour.render(
            "Verify recipes offline with: " + colour.cmd("sparkring recipes verify"),
            sys.stdout,
        )
    )


def _cmd_status(
    args: argparse.Namespace,
    *,
    core_root: str | Path | None = None,
    cache_dir: str | Path | None = None,
    opener: Any = None,
) -> int:
    if args.recipes_dir is not None and (args.recipe_repo is not None or args.recipe_ref is not None):
        print("Recipes error: Cannot combine --recipes-dir with --recipe-repo or --recipe-ref", file=sys.stderr)
        return 2
    doc = status_document(
        recipes_dir=args.recipes_dir,
        recipe_repo=args.recipe_repo,
        recipe_ref=args.recipe_ref,
        allow_unpinned_recipes=args.allow_unpinned_recipes,
        core_root=core_root,
        cache_dir=cache_dir,
        opener=opener,
    )
    if args.json:
        print(json.dumps(doc, indent=2, sort_keys=True))
    else:
        _print_status(doc)
    if recipe_source.has_recipe_overrides(args) and doc["active"] is None:
        return 2
    return 0


def _cmd_pull(
    args: argparse.Namespace,
    *,
    core_root: str | Path | None = None,
    cache_dir: str | Path | None = None,
    opener: Any = None,
) -> int:
    try:
        result = recipe_fetch.fetch(
            repo=args.recipe_repo,
            ref=args.recipe_ref,
            allow_unpinned=args.allow_unpinned_recipes,
            core_root=core_root,
            cache_dir=cache_dir,
            force=args.force,
            opener=opener,
            mode="pinned" if args.recipe_repo is None and args.recipe_ref is None else "remote",
        )
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Recipes pull failed: {exc}", file=sys.stderr)
        return 2

    payload = result.to_dict()
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        action = "Cached" if result.cached else "Pulled"
        sha_state = "verified" if result.verified_sha256 else "recorded"
        print(f"{action} recipes: {result.source.recipes_root}")
        print(f"  Repository : {result.repo}")
        print(f"  Ref        : {result.ref} ({result.ref_kind})")
        if result.revision:
            print(f"  Revision   : {result.revision}")
        print(f"  SHA-256    : {result.tarball_sha256} ({sha_state})")
    return 0


def _cmd_verify(
    args: argparse.Namespace,
    *,
    core_root: str | Path | None = None,
    cache_dir: str | Path | None = None,
    opener: Any = None,
) -> int:
    from scripts import validate_recipes

    try:
        source = recipe_source.resolve_from_args(
            args,
            core_root=core_root,
            cache_dir=cache_dir,
            opener=opener,
        )
        summary = validate_recipes.validate_all(
            source.recipes_root,
            core_root=source.core_root,
            check_generated=args.check_generated,
        )
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        print(f"Recipe validation failed: {exc}", file=sys.stderr)
        return 1

    summary["mode"] = source.mode
    if source.repo:
        summary["repo"] = source.repo
    if source.ref:
        summary["ref"] = source.ref
    if source.revision:
        summary["revision"] = source.revision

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


def _cmd_bundle(
    args: argparse.Namespace,
    *,
    core_root: str | Path | None = None,
    cache_dir: str | Path | None = None,
    opener: Any = None,
) -> int:
    try:
        source = recipe_source.resolve_from_args(
            args,
            core_root=core_root,
            cache_dir=cache_dir,
            opener=opener,
        )
        summary = recipe_fetch.bundle(source, args.output)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Recipes bundle failed: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(f"Wrote recipe bundle: {summary['output']} ({summary['files']} files, {summary['bytes']} bytes)")
        if summary.get("sha256_file"):
            print(f"  Checksum file : {summary['sha256_file']}")
        print(f"  SHA-256       : {summary['sha256']}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sparkring recipes",
        description="Inspect, pull, verify, or export offline bundles of SparkRing model recipes.",
    )
    sub = parser.add_subparsers(dest="action", required=True)

    status_p = sub.add_parser(
        "status",
        parents=[colour.parser()],
        help="show active recipe source, pin state, system directory, and local cache",
    )
    recipe_source.add_recipe_arguments(status_p)
    status_p.add_argument("--json", action="store_true", help="emit status as JSON")

    pull_p = sub.add_parser(
        "pull",
        parents=[colour.parser()],
        help="fetch and verify a recipe release tarball into the local cache",
    )
    pull_p.add_argument(
        "--recipe-repo",
        default=None,
        metavar="REPO",
        help="remote recipe repository (owner/repo or https:// URL); requires --recipe-ref",
    )
    pull_p.add_argument(
        "--recipe-ref",
        default=None,
        metavar="REF",
        help="pinned recipe release tag or 40-character commit SHA (default: recipe-pin.json)",
    )
    pull_p.add_argument(
        "--allow-unpinned-recipes",
        action="store_true",
        default=False,
        help="allow a moving branch ref with --recipe-ref (not recommended for production)",
    )
    pull_p.add_argument("--force", action="store_true", help="re-download and re-verify even if already cached")
    pull_p.add_argument("--json", action="store_true", help="emit pull result as JSON")

    verify_p = sub.add_parser(
        "verify",
        parents=[colour.parser()],
        help="validate recipe manifest, profiles, image locks, and checkpoint pins offline",
    )
    recipe_source.add_recipe_arguments(verify_p)
    verify_p.add_argument(
        "--check-generated",
        action="store_true",
        help="also check generated profile exports and enhancements when present",
    )
    verify_p.add_argument("--json", action="store_true", help="emit validation summary as JSON")

    bundle_p = sub.add_parser(
        "bundle",
        parents=[colour.parser()],
        help="export a verified deterministic airgap .tar.gz bundle and .sha256 checksum file",
    )
    bundle_p.add_argument("--output", type=Path, required=True, metavar="PATH", help="output .tar.gz path")
    recipe_source.add_recipe_arguments(bundle_p)
    bundle_p.add_argument("--json", action="store_true", help="emit bundle summary as JSON")

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    core_root: str | Path | None = None,
    cache_dir: str | Path | None = None,
    opener: Any = None,
) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    colour.set_mode(getattr(args, "color", None))
    if args.action == "status":
        return _cmd_status(args, core_root=core_root, cache_dir=cache_dir, opener=opener)
    if args.action == "pull":
        return _cmd_pull(args, core_root=core_root, cache_dir=cache_dir, opener=opener)
    if args.action == "verify":
        return _cmd_verify(args, core_root=core_root, cache_dir=cache_dir, opener=opener)
    if args.action == "bundle":
        return _cmd_bundle(args, core_root=core_root, cache_dir=cache_dir, opener=opener)
    parser.error(f"unsupported recipes action: {args.action}")
    return 2
