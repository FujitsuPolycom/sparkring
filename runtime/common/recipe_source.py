"""Resolve recipe repository roots, manifests, and decoupled profile metadata.

A ``RecipeSource`` separates SparkRing's core runtime tree (``core_root``) from
a recipe repository tree (``recipes_root``) holding ``recipes.json``
(``sparkring-recipe-repo/v1``), ``profiles/``, ``runtime/releases/``,
``overrides/``, and ``derivations/``.

Resolution precedence is fail-closed and deterministic:

1. Explicit local directory (``--recipes-dir`` / ``recipes_dir`` argument)
2. Environment override (``SPARKRING_RECIPES_DIR``)
3. Explicit remote repository/ref (``--recipe-repo`` / ``--recipe-ref`` via
   ``runtime.common.recipe_fetch``, fail-closed)
4. Bundled in-repo recipes tree (Phase 2 default when ``profiles/catalog.json``
   lives inside ``core_root`` — zero network calls)
5. System-installed offline recipes package (``/usr/share/sparkring/recipes/``)
6. Cached / auto-fetched pinned ``runtime/common/recipe-pin.json`` (Phase 3
   unbundled default, refused when ``commit`` or ``tarball_sha256`` is pending)

This module imports only the Python standard library so lightweight tools such
as ``runtime/common/profile_aliases.py`` and ``scripts/generate_profiles.py``
can read recipe metadata without pulling in host or installer modules.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, MutableMapping
import contextlib
import contextvars
from dataclasses import dataclass
import functools
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import tarfile
from typing import Any, TypeVar

CORE_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_NAME = "recipes.json"
MANIFEST_SCHEMA = "sparkring-recipe-repo/v1"
CORE_API_VERSION = 1
ENV_VAR = "SPARKRING_RECIPES_DIR"
SYSTEM_RECIPES_DIR = Path("/usr/share/sparkring/recipes")

_ALLOWED_MANIFEST_KEYS = frozenset({
    "schema",
    "core_api_version",
    "min_sparkring_version",
    "repository",
    "catalogs",
    "aliases",
    "replaced",
    "defaults",
    "legacy_backends",
    "default_fallback_lock",
    "checkpoint_builds",
    "checkpoint_status",
    "required_vllm_pins",
    "experimental_overrides_path",
    "expert_parallel",
    "installer_profiles",
    "content_sha256",
})
_DEFAULT_KEY = re.compile(r"^[a-z0-9][a-z0-9._-]*:[1-9][0-9]*$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_RELAYED_TOPOLOGIES = frozenset({"direct-path-6", "direct-cycle-8"})

K = TypeVar("K")
V = TypeVar("V")

_ACTIVE_SOURCE: contextvars.ContextVar[RecipeSource | None] = contextvars.ContextVar(
    "sparkring_active_recipe_source", default=None
)


def read_json_unique(path: Path) -> Any:
    """Read UTF-8 (or UTF-8-SIG) JSON while refusing duplicate object keys."""
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{path}: duplicate key {key}")
            result[key] = value
        return result

    return json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique)


def _check_relative_posix(value: str, label: str = "Repository references") -> PurePosixPath:
    if (not isinstance(value, str) or not value or "\\" in value
            or any(c in value for c in ("\0", "\r", "\n"))):
        raise ValueError(f"{label} must be nonempty POSIX relative paths")
    pure = PurePosixPath(value)
    if pure.is_absolute() or Path(value).is_absolute() or ".." in pure.parts:
        raise ValueError(f"Missing or escaping repository file: {value}")
    return pure


def safe_relative_path(
    value: str,
    root: Path,
    *,
    must_exist: bool = True,
    allow_dir: bool = False,
    root_resolved: bool = False,
) -> Path:
    """Resolve POSIX relative path ``value`` strictly inside ``root``."""
    _check_relative_posix(value)
    resolved_root = root if root_resolved else Path(root).resolve()
    target = (resolved_root / value).resolve()
    if not target.is_relative_to(resolved_root):
        raise ValueError(f"Missing or escaping repository file: {value}")
    if must_exist:
        ok = target.is_dir() if allow_dir else target.is_file()
        if not ok:
            raise ValueError(f"Missing or escaping repository file: {value}")
    return target


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_manifest(data: Any, *, source_name: str = MANIFEST_NAME) -> dict[str, Any]:
    """Validate a ``sparkring-recipe-repo/v1`` manifest document."""
    _require(isinstance(data, dict), f"{source_name}: expected a JSON object")
    unknown = sorted(set(data) - _ALLOWED_MANIFEST_KEYS)
    _require(not unknown, f"{source_name}: unsupported manifest fields: {', '.join(unknown)}")
    _require(data.get("schema") == MANIFEST_SCHEMA, f"{source_name}: expected schema {MANIFEST_SCHEMA}")

    api_version = data.get("core_api_version")
    _require(type(api_version) is int and api_version >= 1,
             f"{source_name}: core_api_version must be a positive integer")
    _require(api_version <= CORE_API_VERSION,
             f"{source_name}: requires core_api_version {api_version}, but this SparkRing supports up to "
             f"{CORE_API_VERSION}")

    for opt_str in ("min_sparkring_version", "repository"):
        if opt_str in data:
            _require(isinstance(data[opt_str], str) and bool(data[opt_str].strip()),
                     f"{source_name}: {opt_str} must be a nonempty string")

    catalogs = data.get("catalogs")
    _require(isinstance(catalogs, dict) and "main" in catalogs and set(catalogs) <= {"main", "research"},
             f"{source_name}: catalogs must declare 'main' and optionally 'research'")
    for key, rel in catalogs.items():
        _check_relative_posix(rel, f"{source_name}: catalogs.{key}")

    for map_field in ("aliases", "replaced", "checkpoint_status"):
        if map_field in data:
            mapping = data[map_field]
            _require(isinstance(mapping, dict)
                     and all(isinstance(k, str) and k and isinstance(v, str) and v for k, v in mapping.items()),
                     f"{source_name}: {map_field} must map nonempty strings to nonempty strings")

    if "defaults" in data:
        defaults = data["defaults"]
        _require(isinstance(defaults, dict)
                 and all(isinstance(k, str) and _DEFAULT_KEY.fullmatch(k) and isinstance(v, str) and v
                         for k, v in defaults.items()),
                 f"{source_name}: defaults keys must be '<family>:<nodes>' mapped to profile IDs")

    if "legacy_backends" in data:
        legacy = data["legacy_backends"]
        _require(isinstance(legacy, dict), f"{source_name}: legacy_backends must be an object")
        for group, entries in legacy.items():
            _require(isinstance(group, str) and isinstance(entries, dict)
                     and all(isinstance(k, str) and k.isdigit() and int(k) > 0 and isinstance(v, str) and v
                             for k, v in entries.items()),
                     f"{source_name}: legacy_backends.{group} must map positive node counts to profile IDs")

    for opt_path in ("default_fallback_lock", "experimental_overrides_path"):
        if opt_path in data and data[opt_path] is not None:
            _check_relative_posix(data[opt_path], f"{source_name}: {opt_path}")

    for list_map_field in ("checkpoint_builds", "required_vllm_pins", "installer_profiles"):
        if list_map_field in data:
            mapping = data[list_map_field]
            _require(isinstance(mapping, dict)
                     and all(isinstance(k, str) and k and isinstance(v, list)
                             and all(isinstance(item, str) and item for item in v)
                             for k, v in mapping.items()),
                     f"{source_name}: {list_map_field} must map keys to lists of nonempty strings")

    if "expert_parallel" in data:
        ep = data["expert_parallel"]
        _require(isinstance(ep, dict), f"{source_name}: expert_parallel must be an object")
        if "link_env" in ep:
            link_env = ep["link_env"]
            _require(isinstance(link_env, dict)
                     and all(isinstance(k, str) and k and isinstance(v, str) for k, v in link_env.items()),
                     f"{source_name}: expert_parallel.link_env must map strings to strings")

    if "content_sha256" in data:
        index = data["content_sha256"]
        _require(isinstance(index, dict), f"{source_name}: content_sha256 must be an object")
        for rel, digest in index.items():
            _check_relative_posix(rel, f"{source_name}: content_sha256 key")
            _require(isinstance(digest, str) and _SHA256.fullmatch(digest),
                     f"{source_name}: content_sha256[{rel!r}] must be a 64-hex SHA-256")

    return data


@functools.lru_cache(maxsize=32)
def _load_manifest_cached(path_str: str, mtime_ns: int, size: int) -> dict[str, Any]:
    return validate_manifest(read_json_unique(Path(path_str)), source_name=path_str)


def _file_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


@functools.lru_cache(maxsize=32)
def _cached_required_vllm_pins(
    recipes_root_str: str,
    manifest_sig: tuple[int, int] | None,
    main_sig: tuple[int, int] | None,
    research_sig: tuple[int, int] | None,
) -> dict[str, tuple[str, ...]]:
    src = RecipeSource(core_root=CORE_ROOT, recipes_root=Path(recipes_root_str), mode="cached")
    merged: dict[str, list[str]] = {
        key: list(values)
        for key, values in (src.manifest().get("required_vllm_pins") or {}).items()
    }
    entries = {
        **_read_catalog_entries(src.recipes_root, src.catalog_rel()),
        **_read_catalog_entries(src.recipes_root, src.research_catalog_rel()),
    }
    for pid, profile_path in entries.items():
        try:
            definition = read_json_unique(profile_path)
            cfg_meta = definition.get("configuration") or {}
            if cfg_meta.get("format") != "serving-profile":
                continue
            cfg = read_json_unique(src.recipe_path(cfg_meta["path"]))
            requires = cfg.get("requires") if isinstance(cfg, dict) else None
            pins = requires.get("vllm_pins") if isinstance(requires, dict) else None
            if isinstance(pins, list):
                bucket = merged.setdefault(pid, [])
                for pin in pins:
                    if isinstance(pin, str) and pin and pin not in bucket:
                        bucket.append(pin)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return {key: tuple(values) for key, values in merged.items() if values}


@functools.lru_cache(maxsize=32)
def _cached_profile_groups(
    recipes_root_str: str,
    manifest_sig: tuple[int, int] | None,
    main_sig: tuple[int, int] | None,
    research_sig: tuple[int, int] | None,
) -> dict[str, tuple[str, ...]]:
    src = RecipeSource(core_root=CORE_ROOT, recipes_root=Path(recipes_root_str), mode="cached")
    return src._compute_installer_profile_groups()


@functools.lru_cache(maxsize=32)
def _cached_source(
    core_str: str,
    recipes_str: str,
    mode: str,
    manifest_sig: tuple[int, int],
) -> RecipeSource:
    return RecipeSource(core_root=Path(core_str), recipes_root=Path(recipes_str), mode=mode)


def _source_for(core: Path, recipes: Path, mode: str) -> RecipeSource:
    sig = _file_sig(recipes / MANIFEST_NAME)
    if sig is not None:
        return _cached_source(str(core), str(recipes), mode, sig)
    return RecipeSource(core_root=core, recipes_root=recipes, mode=mode)


_CACHE_CLEARERS: list[Callable[[], None]] = []


def register_cache_clearer(fn: Callable[[], None]) -> None:
    """Register a downstream cache-clear callback invoked by :func:`clear_caches`."""
    if fn not in _CACHE_CLEARERS:
        _CACHE_CLEARERS.append(fn)


def clear_caches() -> None:
    """Clear mtime-keyed manifest, profile-group, and registered downstream caches."""
    _load_manifest_cached.cache_clear()
    _cached_required_vllm_pins.cache_clear()
    _cached_profile_groups.cache_clear()
    _cached_source.cache_clear()
    for clearer in _CACHE_CLEARERS:
        clearer()


def _unique_tuple(items: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(items))


def _read_catalog_entries(recipes_root: Path, relative: str) -> dict[str, Path]:
    resolved_root = Path(recipes_root).resolve()
    path = safe_relative_path(relative, resolved_root, must_exist=False, root_resolved=True)
    if not path.is_file():
        return {}
    data = read_json_unique(path)
    if not isinstance(data, dict) or data.get("schema") != "sparkring-catalog/v1":
        return {}
    result: dict[str, Path] = {}
    for row in data.get("profiles") or ():
        if isinstance(row, dict) and isinstance(row.get("id"), str) and isinstance(row.get("path"), str):
            try:
                result[row["id"]] = safe_relative_path(
                    row["path"], resolved_root, must_exist=True, root_resolved=True
                )
            except ValueError:
                continue
    return result


def _vllm_arg_int(args: list[str], flag: str) -> int | None:
    for index, argument in enumerate(args):
        option, separator, value = str(argument).partition("=")
        if option != flag:
            continue
        if not separator:
            value = str(args[index + 1]) if index + 1 < len(args) else ""
        try:
            return int(value)
        except ValueError:
            return None
    return None


@dataclass(frozen=True)
class RecipeSource:
    """Explicit separation between SparkRing core code and a recipe repository tree."""

    core_root: Path
    recipes_root: Path
    mode: str = "in-repo"
    repo: str | None = None
    ref: str | None = None
    revision: str | None = None

    def __post_init__(self) -> None:
        core = Path(self.core_root).resolve()
        recipes = Path(self.recipes_root).resolve()
        object.__setattr__(self, "core_root", core)
        object.__setattr__(self, "recipes_root", recipes)
        if not recipes.is_dir():
            raise ValueError(f"Recipes directory does not exist: {recipes}")
        manifest_file = recipes / MANIFEST_NAME
        if manifest_file.is_file():
            self.manifest(required=True)

    @property
    def is_in_repo(self) -> bool:
        return self.recipes_root == self.core_root and self.mode == "in-repo"

    def manifest(self, *, required: bool = False) -> dict[str, Any]:
        """Validated ``recipes.json`` document for this source, or ``{}`` when optional and absent."""
        path = self.recipes_root / MANIFEST_NAME
        if not path.is_file():
            if required:
                raise ValueError(f"Missing {MANIFEST_NAME} in recipes directory {self.recipes_root}")
            return {}
        stat = path.stat()
        return _load_manifest_cached(str(path), stat.st_mtime_ns, stat.st_size)

    def recipe_path(self, relative: str) -> Path:
        """Resolve an existing file strictly under ``recipes_root``."""
        return safe_relative_path(relative, self.recipes_root, must_exist=True, root_resolved=True)

    def recipe_file(self, relative: str) -> Path:
        """Resolve a safe path under ``recipes_root`` without requiring existence."""
        return safe_relative_path(relative, self.recipes_root, must_exist=False, root_resolved=True)

    def core_path(self, relative: str) -> Path:
        """Resolve an existing file strictly under ``core_root``."""
        return safe_relative_path(relative, self.core_root, must_exist=True, root_resolved=True)

    def core_file(self, relative: str) -> Path:
        """Resolve a safe path under ``core_root`` without requiring existence."""
        return safe_relative_path(relative, self.core_root, must_exist=False, root_resolved=True)

    def resolve_path(self, relative: str, *, prefer: str = "recipes") -> Path:
        """Resolve an existing file in ``recipes_root`` or ``core_root`` (in ``prefer`` order)."""
        order = (self.recipes_root, self.core_root) if prefer == "recipes" else (self.core_root, self.recipes_root)
        last_error: ValueError | None = None
        for root in order:
            try:
                return safe_relative_path(relative, root, must_exist=True, root_resolved=True)
            except ValueError as error:
                last_error = error
        assert last_error is not None
        raise last_error

    def catalog_rel(self) -> str:
        return self.manifest().get("catalogs", {}).get("main", "profiles/catalog.json")

    def research_catalog_rel(self) -> str:
        return self.manifest().get("catalogs", {}).get("research", "profiles/research-catalog.json")

    def releases_dir(self) -> Path:
        return self.recipes_root / "runtime" / "releases"

    def aliases(self) -> dict[str, str]:
        return dict(self.manifest().get("aliases") or {})

    def replaced(self) -> dict[str, str]:
        return dict(self.manifest().get("replaced") or {})

    def defaults(self) -> dict[tuple[str, int], str]:
        result: dict[tuple[str, int], str] = {}
        for key, profile_id in (self.manifest().get("defaults") or {}).items():
            family, _, nodes = key.partition(":")
            result[(family, int(nodes))] = profile_id
        return result

    def legacy_backends(self) -> dict[str, dict[int, str]]:
        raw = self.manifest().get("legacy_backends") or {}
        return {
            group: {int(nodes): profile_id for nodes, profile_id in entries.items()}
            for group, entries in raw.items()
        }

    def default_fallback_lock(self) -> Path | None:
        rel = self.manifest().get("default_fallback_lock")
        if rel:
            return self.recipe_file(rel)
        # Fallback for synthetic repos without an explicit default_fallback_lock:
        # pick the newest installer-image.json under runtime/releases/ if any exists.
        releases = self.releases_dir()
        if releases.is_dir():
            locks = sorted(releases.glob("*/installer-image.json"))
            if locks:
                return locks[-1]
        return None

    def checkpoint_builds(self) -> dict[str, tuple[str, ...]]:
        raw = self.manifest().get("checkpoint_builds") or {}
        return {key: tuple(value) for key, value in raw.items()}

    def checkpoint_status(self) -> dict[str, str]:
        return dict(self.manifest().get("checkpoint_status") or {})

    def _cache_key(self) -> tuple[str, tuple[int, int] | None, tuple[int, int] | None, tuple[int, int] | None]:
        return (
            str(self.recipes_root),
            _file_sig(self.recipes_root / MANIFEST_NAME),
            _file_sig(self.recipes_root / self.catalog_rel()),
            _file_sig(self.recipes_root / self.research_catalog_rel()),
        )

    def required_vllm_pins(self, profile_id: str | None = None) -> dict[str, tuple[str, ...]] | tuple[str, ...]:
        """Required vLLM pins from ``recipes.json`` merged with per-profile ``config.json["requires"]["vllm_pins"]``."""
        result = _cached_required_vllm_pins(*self._cache_key())
        if profile_id is not None:
            return result.get(profile_id, ())
        return dict(result)

    def experimental_overrides_path(self) -> Path | None:
        rel = self.manifest().get("experimental_overrides_path")
        if rel:
            for root in (self.recipes_root, self.core_root):
                candidate = safe_relative_path(rel, root, must_exist=False, root_resolved=True)
                if candidate.is_file():
                    return candidate
        for candidate in (
            self.recipes_root / "overrides" / "experimental-overrides.json",
            self.recipes_root / "runtime" / "common" / "experimental-overrides.json",
            self.core_root / "runtime" / "common" / "experimental-overrides.json",
        ):
            if candidate.is_file():
                return candidate
        return None

    def expert_parallel_config(self) -> dict[str, Any]:
        return dict(self.manifest().get("expert_parallel") or {})

    def installer_profile_groups(self) -> dict[str, tuple[str, ...]]:
        """Derive installer and Compose profile classifications from ``recipes.json`` and catalogs."""
        return _cached_profile_groups(*self._cache_key())

    def _compute_installer_profile_groups(self) -> dict[str, tuple[str, ...]]:
        manifest = self.manifest()
        declared = manifest.get("installer_profiles") or {}

        main_entries = _read_catalog_entries(self.recipes_root, self.catalog_rel())
        research_entries = _read_catalog_entries(self.recipes_root, self.research_catalog_rel())
        all_entries = {**main_entries, **research_entries}

        qwen_v1 = list(declared.get("qwen_v1") or ())
        qwen4_exp_prepared = list(declared.get("qwen4_exp_prepared") or ())
        shared = list(declared.get("shared") or ())
        sparkcache_crc32 = list(declared.get("sparkcache_crc32_variants") or ())
        qwen_sparkcache = list(declared.get("qwen_sparkcache_variants") or ())
        deepseek_sparkcache = list(declared.get("deepseek_sparkcache_variants") or ())
        sparkcache_unlisted = list(declared.get("sparkcache_unlisted_variants") or ())
        dcp_variants = list(declared.get("dcp_variants") or ())
        compose_examples_tp2 = list(declared.get("compose_examples_tp2") or ())
        compose_examples_tp4 = list(declared.get("compose_examples_tp4") or ())
        compose_toolchain_tp2 = list(declared.get("compose_toolchain_tp2") or ())
        compose_toolchain_tp4 = list(declared.get("compose_toolchain_tp4") or ())
        compose_extra_tp4 = list(declared.get("compose_extra_tp4") or ())

        sircl_only: list[str] = list(declared.get("sircl_only") or ())
        relayed_qwen4: list[str] = []
        serving_configs: list[str] = []

        for pid, profile_path in all_entries.items():
            try:
                definition = read_json_unique(profile_path)
            except (OSError, ValueError):
                continue
            caps = definition.get("capabilities") if isinstance(definition.get("capabilities"), dict) else {}
            cfg_meta = definition.get("configuration") if isinstance(definition.get("configuration"), dict) else {}
            cfg: dict[str, Any] = {}
            cfg_path_rel = cfg_meta.get("path")
            if cfg_meta.get("format") == "serving-profile" and isinstance(cfg_path_rel, str):
                try:
                    cfg = read_json_unique(self.recipe_path(cfg_path_rel))
                except (OSError, ValueError):
                    cfg = {}

            topology = cfg.get("topology")
            requires = cfg.get("requires") if isinstance(cfg.get("requires"), dict) else {}
            env = cfg.get("environment") if isinstance(cfg.get("environment"), dict) else {}
            is_relayed = (pid in research_entries and topology in _RELAYED_TOPOLOGIES) or (
                caps.get("transport_class") == "sircl_only"
            )
            if is_relayed:
                sircl_only.append(pid)
                if (caps.get("architecture_family") == "qwen4_exp"
                        or requires.get("architecture_family") == "qwen4_exp"
                        or "VLLM_QWEN3_8_HC_PREFILL_MODE" in env):
                    relayed_qwen4.append(pid)
            elif cfg_meta.get("format") == "serving-profile" and isinstance(cfg_path_rel, str):
                serving_configs.append(cfg_path_rel)

            # Honor per-profile declarative capabilities (used by synthetic fixtures & Phase 2+ profiles).
            if caps:
                nodes = _vllm_arg_int(list(cfg.get("vllm_args") or ()), "--tensor-parallel-size")
                arch = caps.get("architecture_family") or requires.get("architecture_family")
                if caps.get("v1_lock_eligible") and pid not in qwen_v1:
                    qwen_v1.append(pid)
                if arch == "qwen4_exp" and not is_relayed and not caps.get("sparkcache_variant"):
                    if pid not in qwen4_exp_prepared:
                        qwen4_exp_prepared.append(pid)
                if caps.get("dcp_variant") and pid not in dcp_variants:
                    dcp_variants.append(pid)
                if caps.get("sparkcache_variant"):
                    if caps.get("sparkcache_listed"):
                        if arch == "qwen4_exp":
                            if pid not in qwen_sparkcache:
                                qwen_sparkcache.append(pid)
                        elif pid not in sparkcache_crc32:
                            sparkcache_crc32.append(pid)
                    else:
                        if pid not in sparkcache_unlisted:
                            sparkcache_unlisted.append(pid)
                elif caps.get("installable") and not is_relayed and not caps.get("dcp_variant"):
                    if caps.get("shared_image", True) and pid not in shared:
                        shared.append(pid)
                if caps.get("compose_export") and not is_relayed:
                    if caps.get("compose_example"):
                        bucket = compose_examples_tp4 if nodes == 4 else compose_examples_tp2
                    else:
                        bucket = compose_toolchain_tp4 if nodes == 4 else compose_toolchain_tp2
                    if pid not in bucket:
                        bucket.append(pid)
                elif caps.get("tp4_fabric") and pid not in compose_extra_tp4:
                    compose_extra_tp4.append(pid)

        sircl_only_sorted = tuple(sorted(dict.fromkeys(sircl_only)))
        listed_sparkcache = _unique_tuple((*sparkcache_crc32, *qwen_sparkcache, *deepseek_sparkcache))
        sparkcache_variants = _unique_tuple((*sparkcache_unlisted, *listed_sparkcache))
        unlisted = tuple(p for p in sparkcache_variants if p not in listed_sparkcache)
        not_shared = _unique_tuple((*unlisted, *listed_sparkcache, *dcp_variants))
        supported = _unique_tuple((*shared, *not_shared))
        qwen4_exp = _unique_tuple((*qwen4_exp_prepared, *qwen_sparkcache, *sorted(dict.fromkeys(relayed_qwen4))))

        example_tp4 = _unique_tuple(compose_examples_tp4)
        examples = _unique_tuple((*compose_examples_tp2, *example_tp4))
        toolchain_tp4 = _unique_tuple(compose_toolchain_tp4)
        toolchain = _unique_tuple((*compose_toolchain_tp2, *toolchain_tp4))
        tp4_profiles = _unique_tuple((*example_tp4, *toolchain_tp4, *compose_extra_tp4))
        compose_supported = _unique_tuple((*examples, *toolchain))

        extra_configs = list(declared.get("extra_serving_configs") or ())
        toolchain_configs = _unique_tuple((*serving_configs, *extra_configs))

        return {
            "qwen_v1": _unique_tuple(qwen_v1),
            "qwen4_exp_prepared": _unique_tuple(qwen4_exp_prepared),
            "shared": _unique_tuple(shared),
            "sparkcache_crc32_variants": _unique_tuple(sparkcache_crc32),
            "qwen_sparkcache_variants": _unique_tuple(qwen_sparkcache),
            "deepseek_sparkcache_variants": _unique_tuple(deepseek_sparkcache),
            "sparkcache_variants": sparkcache_variants,
            "listed_sparkcache_variants": listed_sparkcache,
            "dcp_variants": _unique_tuple(dcp_variants),
            "unlisted": unlisted,
            "not_shared": not_shared,
            "supported": supported,
            "sircl_only": sircl_only_sorted,
            "qwen4_exp": qwen4_exp,
            "compose_example_tp4": example_tp4,
            "compose_examples": examples,
            "compose_toolchain_tp4": toolchain_tp4,
            "compose_toolchain": toolchain,
            "compose_tp4_profiles": tp4_profiles,
            "compose_supported": compose_supported,
            "compose_fabric_profiles": sircl_only_sorted,
            "toolchain_configs": toolchain_configs,
        }

    def tree_sha256(self, relative_paths: Iterable[str]) -> str:
        """Deterministic SHA-256 digest of ``relative_paths`` under ``recipes_root``."""
        entries = []
        for rel in sorted(set(relative_paths)):
            path = self.recipe_path(rel)
            digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            entries.append(f"{digest}  {rel}\n")
        return hashlib.sha256("".join(entries).encode("utf-8")).hexdigest()

    def snapshot(
        self,
        relative_paths: Iterable[str],
        output_tar_gz: Path,
        *,
        overrides: dict[str, bytes] | None = None,
    ) -> str:
        """Write a deterministic ``recipe-snapshot.tar.gz`` of ``relative_paths`` and return its SHA-256."""
        override_map = dict(overrides or {})
        paths = sorted(set(relative_paths) | set(override_map))
        if (self.recipes_root / MANIFEST_NAME).is_file() and MANIFEST_NAME not in paths:
            paths = sorted({*paths, MANIFEST_NAME})
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz", compresslevel=6, format=tarfile.PAX_FORMAT) as archive:
            for rel in paths:
                if rel in override_map:
                    _check_relative_posix(rel, "Recipe snapshot entry")
                    data = override_map[rel]
                else:
                    file_path = self.recipe_path(rel)
                    data = file_path.read_bytes()
                info = tarfile.TarInfo(name=rel)
                info.size = len(data)
                info.mtime = 0
                info.mode = 0o644
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                archive.addfile(info, io.BytesIO(data))
        raw = buffer.getvalue()
        output = Path(output_tar_gz)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    def metadata_record(self, referenced_files: Iterable[str] | None = None, *,
                        snapshot_sha256: str | None = None) -> dict[str, Any]:
        """Metadata block recorded in ``sparkring-install-lock/v2`` under ``recipe_source``."""
        files = list(referenced_files or ())
        if not files and (self.recipes_root / MANIFEST_NAME).is_file():
            files = [MANIFEST_NAME]
        record: dict[str, Any] = {
            "mode": self.mode,
            "tree_sha256": self.tree_sha256(files),
        }
        repo = self.repo or self.manifest().get("repository")
        if repo:
            record["repo"] = repo
        if self.ref:
            record["ref"] = self.ref
        if self.revision:
            record["revision"] = self.revision
        if snapshot_sha256:
            record["snapshot_sha256"] = snapshot_sha256
        return record


def extract_snapshot(tar_gz: Path, expected_sha256: str, target_dir: Path) -> Path:
    """Verify SHA-256 of ``tar_gz`` before extracting safely into ``target_dir``."""
    tar_path = Path(tar_gz)
    if tar_path.is_symlink() or not tar_path.is_file():
        raise ValueError(f"Recipe snapshot is missing or a symlink: {tar_path}")
    raw = tar_path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"Recipe snapshot SHA-256 mismatch: expected {expected_sha256}, got {actual}")
    target = Path(target_dir).resolve()
    if any(p.is_symlink() for p in (target, *target.parents)):
        raise ValueError("Recipe snapshot extraction target contains a symlink")
    target.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        members = archive.getmembers()
        for member in members:
            if not member.isfile() and not member.isdir():
                raise ValueError(f"Recipe snapshot contains non-regular entry: {member.name}")
            _check_relative_posix(member.name, "Recipe snapshot member")
            dest = (target / member.name).resolve()
            if not dest.is_relative_to(target):
                raise ValueError(f"Recipe snapshot member escapes target: {member.name}")
        archive.extractall(target, filter="data")
    return target


def resolve(
    recipes_dir: str | Path | None = None,
    *,
    core_root: str | Path | None = None,
    env: dict[str, str] | os._Environ[str] | None = None,
    system_dir: Path = SYSTEM_RECIPES_DIR,
    recipe_repo: str | None = None,
    recipe_ref: str | None = None,
    allow_unpinned_recipes: bool = False,
    cache_dir: str | Path | None = None,
    opener: Any = None,
) -> RecipeSource:
    """Resolve a ``RecipeSource`` using strict fail-closed precedence."""
    core = Path(core_root).resolve() if core_root is not None else CORE_ROOT
    environ = os.environ if env is None else env

    if recipes_dir is not None:
        explicit = Path(recipes_dir).expanduser().resolve()
        source = RecipeSource(core_root=core, recipes_root=explicit, mode="explicit")
        source.manifest(required=True)
        return source

    env_value = (environ.get(ENV_VAR) or "").strip()
    if env_value:
        from_env = Path(env_value).expanduser().resolve()
        source = RecipeSource(core_root=core, recipes_root=from_env, mode="env")
        source.manifest(required=True)
        return source

    if recipe_repo is not None or recipe_ref is not None:
        from runtime.common import recipe_fetch

        return recipe_fetch.fetch(
            repo=recipe_repo,
            ref=recipe_ref,
            allow_unpinned=allow_unpinned_recipes,
            core_root=core,
            cache_dir=cache_dir,
            env=environ,
            opener=opener,
            mode="remote",
        ).source

    if (
        (core / "profiles" / "catalog.json").is_file()
        or (core / MANIFEST_NAME).is_file()
        or ((core / "profiles").is_dir() and (core / "runtime" / "releases").is_dir())
    ):
        return _source_for(core, core, "in-repo")

    sys_path = Path(system_dir)
    if (sys_path / MANIFEST_NAME).is_file():
        source = RecipeSource(core_root=core, recipes_root=sys_path, mode="system")
        source.manifest(required=True)
        return source

    from runtime.common import recipe_fetch

    if recipe_fetch.pin_path(core).is_file():
        pin = recipe_fetch.load_pin(core)
        if recipe_fetch.is_pin_populated(pin):
            return recipe_fetch.fetch_pinned(
                core_root=core,
                cache_dir=cache_dir,
                env=environ,
                opener=opener,
            ).source
        raise ValueError(
            f"No recipe repository found; {recipe_fetch.pin_path(core)} does not yet populate both "
            f"'commit' and 'tarball_sha256'; pass --recipes-dir PATH, set {ENV_VAR}=PATH, "
            f"or pass --recipe-ref TAG (or install recipes into {sys_path})"
        )

    raise ValueError(
        f"No recipe repository found; pass --recipes-dir PATH or set {ENV_VAR}=PATH "
        f"(or install recipes into {sys_path})"
    )


def current() -> RecipeSource:
    """The active ``RecipeSource`` (scoped via ``use()``, ``SPARKRING_RECIPES_DIR``, or in-repo fallback)."""
    active = _ACTIVE_SOURCE.get()
    if active is not None:
        return active
    return resolve()


def as_source(root: Path | str | RecipeSource | None = None, *, core_root: Path | None = None) -> RecipeSource:
    """Convert an optional ``root`` or ``RecipeSource`` into a ``RecipeSource``.

    When ``root`` is ``None``, returns ``current()``. When ``root`` is a
    ``RecipeSource``, returns it unchanged. When ``root`` is an explicit
    ``Path``/``str`` (such as a test temporary directory), treats it as a
    single-root repository unless ``core_root`` is explicitly provided.
    """
    if root is None:
        return current()
    if isinstance(root, RecipeSource):
        return root
    path = root if root == CORE_ROOT else Path(root).resolve()
    core = path if core_root is None else (core_root if core_root == CORE_ROOT else Path(core_root).resolve())
    return _source_for(core, path, "explicit")


@contextlib.contextmanager
def use(source: RecipeSource | str | Path | None, *, core_root: Path | None = None) -> Iterator[RecipeSource]:
    """Temporarily bind ``current()`` to ``source`` for the duration of a ``with`` block."""
    if source is None:
        yield current()
        return
    resolved = source if isinstance(source, RecipeSource) else resolve(source, core_root=core_root)
    token = _ACTIVE_SOURCE.set(resolved)
    try:
        yield resolved
    finally:
        _ACTIVE_SOURCE.reset(token)


def add_recipes_dir_argument(parser: Any) -> None:
    """Add the standard ``--recipes-dir`` flag to an ``argparse.ArgumentParser``."""
    parser.add_argument(
        "--recipes-dir",
        type=Path,
        default=None,
        metavar="PATH",
        help=f"local recipe repository directory containing {MANIFEST_NAME} (overrides {ENV_VAR})",
    )


def add_recipe_arguments(parser: Any) -> None:
    """Add standard local and remote recipe selection flags to an ``argparse.ArgumentParser``."""
    add_recipes_dir_argument(parser)
    parser.add_argument(
        "--recipe-repo",
        default=None,
        metavar="REPO",
        help="remote recipe repository (owner/repo or https:// URL); requires --recipe-ref",
    )
    parser.add_argument(
        "--recipe-ref",
        default=None,
        metavar="REF",
        help="pinned recipe release tag or 40-character commit SHA",
    )
    parser.add_argument(
        "--allow-unpinned-recipes",
        action="store_true",
        default=False,
        help="allow a moving branch ref with --recipe-ref (not recommended for production)",
    )


def has_recipe_overrides(args: Any) -> bool:
    """Return True if any explicit recipe source flag was supplied on ``args``."""
    return (
        getattr(args, "recipes_dir", None) is not None
        or getattr(args, "recipe_repo", None) is not None
        or getattr(args, "recipe_ref", None) is not None
    )


def resolve_from_args(
    args: Any,
    *,
    core_root: str | Path | None = None,
    env: dict[str, str] | os._Environ[str] | None = None,
    system_dir: Path = SYSTEM_RECIPES_DIR,
    cache_dir: str | Path | None = None,
    opener: Any = None,
) -> RecipeSource:
    """Resolve a ``RecipeSource`` from parsed CLI ``args`` created with :func:`add_recipe_arguments`."""
    recipes_dir = getattr(args, "recipes_dir", None)
    recipe_repo = getattr(args, "recipe_repo", None)
    recipe_ref = getattr(args, "recipe_ref", None)
    allow_unpinned = bool(getattr(args, "allow_unpinned_recipes", False))

    if recipes_dir is not None and (recipe_repo is not None or recipe_ref is not None):
        raise ValueError("Cannot combine --recipes-dir with --recipe-repo or --recipe-ref")

    return resolve(
        recipes_dir,
        core_root=core_root,
        env=env,
        system_dir=system_dir,
        recipe_repo=recipe_repo,
        recipe_ref=recipe_ref,
        allow_unpinned_recipes=allow_unpinned,
        cache_dir=cache_dir,
        opener=opener,
    )


class LiveRecipeMap(MutableMapping[K, V]):
    """MutableMapping backed by the active ``RecipeSource`` that also supports test monkeypatching."""

    def __init__(self, loader: Callable[[RecipeSource], dict[K, V]]) -> None:
        self._loader = loader
        self._overrides: dict[K, V] = {}
        self._deleted: set[K] = set()

    def _effective(self) -> dict[K, V]:
        base = dict(self._loader(current()))
        for key in self._deleted:
            base.pop(key, None)
        base.update(self._overrides)
        return base

    def __getitem__(self, key: K) -> V:
        return self._effective()[key]

    def __setitem__(self, key: K, value: V) -> None:
        self._deleted.discard(key)
        base = self._loader(current())
        if key in base and base[key] == value:
            self._overrides.pop(key, None)
        else:
            self._overrides[key] = value

    def __delitem__(self, key: K) -> None:
        effective = self._effective()
        if key not in effective:
            raise KeyError(key)
        self._overrides.pop(key, None)
        if key in self._loader(current()):
            self._deleted.add(key)

    def __iter__(self) -> Iterator[K]:
        return iter(self._effective())

    def __len__(self) -> int:
        return len(self._effective())

    def __repr__(self) -> str:
        return repr(self._effective())

    def copy(self) -> dict[K, V]:
        return self._effective()
