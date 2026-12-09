"""Resolve versioned deployment profiles without host access or environment leakage."""
from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import json
import os
from pathlib import Path
import re

from runtime.common import recipe_source

ROOT = Path(__file__).resolve().parents[2]
STATUS = {"implemented", "qualified", "research-only", "unsupported"}
OVERRIDES = {"max_model_len", "max_num_seqs", "max_num_batched_tokens"}
PROFILE_FIELDS = {"schema", "id", "title", "recommendation", "status", "configuration", "release", "guide", "evidence_scope", "overrides", "launcher"}
OPTIONAL_PROFILE_FIELDS = {"quickstart_status", "capabilities"}
CAPABILITY_BOOL_FIELDS = frozenset({
    "installable", "shared_image", "compose_export", "v1_lock_eligible",
    "sparkcache_variant", "sparkcache_listed", "dcp_variant", "compose_example", "tp4_fabric",
})
CAPABILITY_FIELDS = CAPABILITY_BOOL_FIELDS | {"transport_class", "architecture_family"}
REQUIRES_FIELDS = frozenset({"architecture_family", "vllm_pins", "vllm_plugins", "image_capabilities"})
COMMON = {"decode_context_parallel_size": 1, "pipeline_parallel_size": 1}
# A serving profile's group of Sparks: ``direct-<shape>-<size>`` names the fabric layout
# (runtime/common/fabric_layout.py) of a group of that many ranks, one per Spark; the
# other names are the switched and mesh topologies of profiles with their own guides.
TOPOLOGIES = {"direct-pair-2", "direct-cycle-4", "direct-path-6", "direct-cycle-8", "sparkring-rocenante-mesh",
              "tp2-rocenante-adaptive", "switched"}
DIRECT = {"direct-pair-2": ("pair", 2), "direct-cycle-4": ("cycle", 4), "direct-path-6": ("path", 6), "direct-cycle-8": ("cycle", 8)}
# Topologies whose ranks reach each other through relays, so that only SIRCL ring sessions run them.
RELAYED = frozenset({"direct-path-6", "direct-cycle-8"})
# Discovery reads two catalogs with the same rows (``{"id", "path"}``). CATALOG
# lists the profiles that the Compose deployment identity covers: every
# Compose export's label hashes this file (compose.source_inventory).
# RESEARCH_CATALOG lists research-only profiles, which install and resolve like
# any other but stay outside that identity, so adding, changing or removing one
# changes no export. A profile moves from RESEARCH_CATALOG to CATALOG when it
# graduates from research-only (status implemented or qualified); that move
# changes every Compose label once. An absent RESEARCH_CATALOG lists nothing.
CATALOG = "profiles/catalog.json"
RESEARCH_CATALOG = "profiles/research-catalog.json"
CATALOG_SCHEMA = "sparkring-catalog/v1"
# Top-level fields that describe a profile to people, by document schema: a
# profile definition's title, recommendation, evidence status and scope, and
# guide, and a serving configuration's evidence status and qualification notes.
# No container setting derives from them, so the Compose deployment identity
# (compose.identity_inventory) covers a profile document without them
# (identity_view); summaries and records still show them. An installer
# deployment lock covers its whole source revision instead.
DESCRIPTIVE_FIELDS = {
    "sparkring-deployment/v1": frozenset({"title", "recommendation", "status", "quickstart_status",
                                          "guide", "evidence_scope"}),
    "sparkring-serving-profile/v1": frozenset({"status", "qualification"}),
}
# Installer profile IDs outside the catalog that image locks in runtime/releases
# still list, each mapped to the catalog profile with the same serving settings.
# Loaded dynamically from the active recipe repository's recipes.json.
REPLACED = recipe_source.LiveRecipeMap(lambda src: src.replaced())


def replacement_message(profile_id, *, source=None):
    """The refusal for a profile ID in REPLACED, or None for any other ID."""
    replaced = REPLACED if source is None else recipe_source.as_source(source).replaced()
    if profile_id not in replaced:
        return None
    return (f"Profile {profile_id} is not in the catalog; use {replaced[profile_id]}, which has the same "
            "serving settings on another checkpoint and serves it under another model name")


def _validate_capabilities(profile_id, value):
    if not isinstance(value, dict) or not set(value) <= CAPABILITY_FIELDS:
        raise ValueError(f"{profile_id}: unsupported capabilities fields")
    for key in CAPABILITY_BOOL_FIELDS:
        if key in value and type(value[key]) is not bool:
            raise ValueError(f"{profile_id}: capability {key} must be a boolean")
    if "transport_class" in value and value["transport_class"] not in {"prepared", "sircl_only"}:
        raise ValueError(f"{profile_id}: capability transport_class must be 'prepared' or 'sircl_only'")
    if "architecture_family" in value and (
            not isinstance(value["architecture_family"], str) or not value["architecture_family"]):
        raise ValueError(f"{profile_id}: capability architecture_family must be a nonempty string")


def _validate_requires(profile_id, value):
    if not isinstance(value, dict) or not set(value) <= REQUIRES_FIELDS:
        raise ValueError(f"{profile_id}: unsupported serving-profile requires fields")
    if "architecture_family" in value and (
            not isinstance(value["architecture_family"], str) or not value["architecture_family"]):
        raise ValueError(f"{profile_id}: requires.architecture_family must be a nonempty string")
    for list_key in ("vllm_pins", "vllm_plugins", "image_capabilities"):
        if list_key in value:
            items = value[list_key]
            if not isinstance(items, list) or any(not isinstance(item, str) or not item for item in items):
                raise ValueError(f"{profile_id}: requires.{list_key} must be a list of nonempty strings")


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{path}: duplicate key {key}")
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique)


_DEFAULT_READ_JSON = read_json


def identity_view(document):
    """The part of ``document`` that the Compose deployment identity covers.

    A document whose schema is listed in DESCRIPTIVE_FIELDS is returned as a
    new dictionary without those fields; any other value is returned itself.
    """
    schema = document.get("schema") if isinstance(document, dict) else None
    fields = DESCRIPTIVE_FIELDS.get(schema) if isinstance(schema, str) else None
    if fields is None:
        return document
    return {key: value for key, value in document.items() if key not in fields}


def local_path(value, root=None):
    target_root = recipe_source.as_source(root).recipes_root
    return recipe_source.safe_relative_path(value, target_root, must_exist=True, root_resolved=True)


_DEFAULT_LOCAL_PATH = local_path


@functools.lru_cache(maxsize=64)
def _cached_catalog_file(
    recipes_root_str: str, name: str, mtime_ns: int, size: int
) -> tuple[tuple[str, Path], ...]:
    recipes_root = Path(recipes_root_str)
    data = _DEFAULT_READ_JSON(recipes_root / name)
    if set(data) != {"schema", "profiles"} or data["schema"] != CATALOG_SCHEMA:
        raise ValueError(f"{name}: expected {CATALOG_SCHEMA}")
    result = {}
    for row in data["profiles"]:
        if set(row) != {"id", "path"} or row["id"] in result:
            raise ValueError("Catalog entries require unique id and path")
        result[row["id"]] = recipe_source.safe_relative_path(
            row["path"], recipes_root, must_exist=True, root_resolved=True
        )
    return tuple(result.items())


@functools.lru_cache(maxsize=256)
def _cached_profile_status(path_str: str, mtime_ns: int, size: int):
    return _DEFAULT_READ_JSON(Path(path_str)).get("status")


@functools.lru_cache(maxsize=512)
def _cached_file_sha256(path_str: str, mtime_ns: int, size: int) -> str:
    return hashlib.sha256(Path(path_str).read_bytes()).hexdigest()


recipe_source.register_cache_clearer(_cached_catalog_file.cache_clear)
recipe_source.register_cache_clearer(_cached_profile_status.cache_clear)
recipe_source.register_cache_clearer(_cached_file_sha256.cache_clear)


def _catalog_file(root, name):
    """``{id: profile path}`` of one catalog file (CATALOG or RESEARCH_CATALOG)."""
    recipes_root = recipe_source.as_source(root).recipes_root
    if read_json is _DEFAULT_READ_JSON and local_path is _DEFAULT_LOCAL_PATH:
        sig = recipe_source._file_sig(recipes_root / name)
        if sig is not None:
            entries = _cached_catalog_file(str(recipes_root), str(name), sig[0], sig[1])
            if all(path.is_file() for _, path in entries):
                return dict(entries)
    data = read_json(recipes_root / name)
    if set(data) != {"schema", "profiles"} or data["schema"] != CATALOG_SCHEMA:
        raise ValueError(f"{name}: expected {CATALOG_SCHEMA}")
    result = {}
    for row in data["profiles"]:
        if set(row) != {"id", "path"} or row["id"] in result:
            raise ValueError("Catalog entries require unique id and path")
        result[row["id"]] = local_path(row["path"], recipes_root)
    return result


def research_catalog(root=None):
    """``{id: profile path}`` of RESEARCH_CATALOG, whose every profile is research-only; empty without the file."""
    source = recipe_source.as_source(root)
    recipes_root = source.recipes_root
    name = source.research_catalog_rel() if RESEARCH_CATALOG == "profiles/research-catalog.json" else RESEARCH_CATALOG
    if not (recipes_root / name).is_file():
        return {}
    result = _catalog_file(recipes_root, name)
    use_cache = read_json is _DEFAULT_READ_JSON
    for profile_id, path in result.items():
        sig = recipe_source._file_sig(path) if use_cache else None
        status = (
            _cached_profile_status(str(path), sig[0], sig[1])
            if sig is not None
            else read_json(path).get("status")
        )
        if status != "research-only":
            raise ValueError(f"{name}: {profile_id} is not research-only; a profile that graduates "
                             f"moves to {CATALOG}")
    return result


def catalog(root=None):
    """``{id: profile path}`` of every discoverable profile: CATALOG and RESEARCH_CATALOG."""
    source = recipe_source.as_source(root)
    recipes_root = source.recipes_root
    main_name = source.catalog_rel() if CATALOG == "profiles/catalog.json" else CATALOG
    result = _catalog_file(recipes_root, main_name)
    research = research_catalog(source)
    both = sorted(set(result) & set(research))
    if both:
        raise ValueError(f"{', '.join(both)} appear in both {main_name} and {RESEARCH_CATALOG}")
    return {**result, **research}


def relayed_research(root=None):
    """``{id: serving configuration path}`` of the research profiles whose serving configuration's topology is
    RELAYED, sorted by ID: the installer profiles that only SIRCL ring sessions run."""
    source = recipe_source.as_source(root)
    found = {}
    for profile_id, path in sorted(research_catalog(source).items()):
        cfg = read_json(path).get("configuration") or {}
        if cfg.get("format") != "serving-profile":
            continue
        configuration = local_path(cfg["path"], source)
        if read_json(configuration).get("topology") in RELAYED:
            found[profile_id] = configuration
    return found


def load(profile_id, root=None):
    source = recipe_source.as_source(root)
    entries = catalog(source)
    if profile_id not in entries:
        raise ValueError(replacement_message(profile_id, source=source)
                         or f"Unknown profile: {profile_id}; use list to discover IDs")
    p = read_json(entries[profile_id])
    if not PROFILE_FIELDS <= set(p) <= PROFILE_FIELDS | OPTIONAL_PROFILE_FIELDS or p["schema"] != "sparkring-deployment/v1":
        raise ValueError(f"{profile_id}: expected exact sparkring-deployment/v1 fields")
    if p["id"] != profile_id or not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", profile_id):
        raise ValueError(f"{profile_id}: invalid or mismatched profile id")
    if p["status"] not in STATUS or p["recommendation"] not in {"recommended", "alternative", "retired"}:
        raise ValueError(f"{profile_id}: invalid evidence status or recommendation")
    if "quickstart_status" in p and (not isinstance(p["quickstart_status"], str) or p["quickstart_status"] not in STATUS):
        raise ValueError(f"{profile_id}: invalid quickstart_status")
    if "capabilities" in p:
        _validate_capabilities(profile_id, p["capabilities"])
    if not p["evidence_scope"] or not isinstance(p["overrides"], list) or not set(p["overrides"]) <= OVERRIDES:
        raise ValueError(f"{profile_id}: specify evidence scope and supported overrides")
    adapter = p["launcher"]
    if adapter.get("kind") not in {"guide", "python", "bash"}:
        raise ValueError(f"{profile_id}: unsupported launcher")
    if "configuration_input" in adapter and (not isinstance(adapter["configuration_input"], str)
            or adapter["configuration_input"] not in {"env", "profile"}):
        raise ValueError(f"{profile_id}: launcher configuration_input must be env or profile")
    if adapter["kind"] != "guide":
        source.resolve_path(adapter["path"], prefer="core")
        if adapter.get("receipt"):
            source.resolve_path(adapter["receipt"], prefer="recipes")
    source.resolve_path(p["guide"], prefer="recipes")
    cfg = p["configuration"]
    allowed = {"format", "path", "key"} if cfg.get("format") == "release-profile" else {"format", "path"}
    if set(cfg) != allowed or cfg["format"] not in {"recipe", "release-profile", "serving-profile"}:
        raise ValueError(f"{profile_id}: unsupported configuration format or fields")
    local_path(cfg["path"], source)
    release = read_json(local_path(p["release"], source))
    if set(release) != {"schema", "id", "selection", "inputs", "image"} or release["schema"] != "sparkring-release-selection/v1":
        raise ValueError(f"{profile_id}: unsupported release selection")
    if isinstance(release["image"], dict) and "configuration_runtime" in release["image"]:
        if release["image"]["configuration_runtime"] != cfg["path"]:
            raise ValueError(f"{profile_id}: release runtime reference must identify its authoritative recipe")
        local_path(release["image"]["configuration_runtime"], source)
    for item in release["inputs"]:
        if set(item) != {"path", "sha256"} or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]):
            raise ValueError(f"{profile_id}: invalid release input digest")
        input_path = local_path(item["path"], source)
        sig = recipe_source._file_sig(input_path)
        actual_sha = (
            _cached_file_sha256(str(input_path), sig[0], sig[1])
            if sig is not None
            else hashlib.sha256(input_path.read_bytes()).hexdigest()
        )
        if actual_sha != item["sha256"]:
            remedy = "select a distinct release instead of relabeling evidence"
            if Path(item["path"]).name == "installer-image.json":
                # Admitting a profile to an installer image lock rewrites the lock and
                # this digest in place (docs/development/releases.md).
                remedy = f"if only its profiles list changed, record its new SHA-256 in {p['release']}; otherwise {remedy}"
            raise ValueError(f"{item['path']}: release input changed; {remedy}")
    return p, release


def quickstart_status(profile):
    """Describe the primary guide without changing retained configuration evidence."""
    return profile.get("quickstart_status", profile["status"])


def configuration(p, root=None):
    recipes_root = recipe_source.as_source(root).recipes_root
    source = p["configuration"]
    data = read_json(local_path(source["path"], recipes_root))
    if source["format"] == "recipe":
        if data.get("schema") not in {"sparkring-recipe/v1", "sparkring-sparkcache-composition/v1"}:
            raise ValueError(f"{p['id']}: unsupported recipe schema {data.get('schema')}")
        if data.get("base_recipe"):
            base = read_json(local_path(data["base_recipe"], recipes_root))
            if base.get("base_recipe"):
                raise ValueError("Composition recipes reference one base recipe; nested inheritance is unsupported")
            for key in ("repository", "revision"):
                if key in data["model"] and key in base["model"] and data["model"][key] != base["model"][key]:
                    raise ValueError(f"{p['id']}: composition model {key} differs from its base recipe")
        serving = copy.deepcopy(data.get("serving", data.get("serving_common", {})))
        if data.get("profiles"):
            selected = data.get("preferred_profile")
            if selected not in data["profiles"]:
                raise ValueError(f"{p['id']}: select a defined preferred recipe profile")
            serving.update(copy.deepcopy(data["profiles"][selected]))
        if data.get("runtime", {}).get("engine") == "sglang":
            # Normalize display names without rewriting SGLang recipe settings.
            for common, native in (("max_model_len", "context_length"),
                                   ("max_num_seqs", "max_running_requests"),
                                   ("max_num_batched_tokens", "chunked_prefill_size")):
                if common in serving and serving[common] != serving[native]:
                    raise ValueError(f"Conflicting SGLang setting: {common}/{native}")
                serving[common] = serving[native]
        serving.setdefault("tensor_parallel_size", data["hardware"]["ranks"])
        serving.setdefault("node_count", data["hardware"]["ranks"])
        return data["model"], serving, data["hardware"]["topology"], data.get("evidence", data.get("publication", {})), data.get("runtime", {})
    if source["format"] == "release-profile":
        if data.get("schema") not in {"sparkring-r33-profile-contract/v1", "sparkring-native-glm-profile-contract/v1"}:
            raise ValueError("Unsupported release-profile schema")
        if data["schema"] == "sparkring-native-glm-profile-contract/v1" and source["key"] not in data["profiles"]:
            from runtime.common import glm_native_candidate
            data = glm_native_candidate.complete_planning_contract(data, root=recipes_root)
        selected = data["profiles"][source["key"]]
        serving = {k: selected[k] for k in ("tensor_parallel_size", "decode_context_parallel_size", "node_count", "kv_cache_memory_bytes")}
        serving.update(selected.get("serving", {}))
        serving["max_model_len"] = data["model"]["max_model_len"]
        serving["sparkcache"] = selected["sparkcache"]
        if data["schema"] == "sparkring-native-glm-profile-contract/v1":
            # Native serving uses structured container plans, not an R33 shell
            # template. Image admission remains the launcher's responsibility.
            return data["model"], serving, selected["transport"], p["evidence_scope"], {
                "release_profile": source["key"], "image_release": data["release"]}
        template = (Path(source["path"]).parent / selected["template"]).as_posix()
        local_path(template, recipes_root)
        return data["model"], serving, selected["transport"], p["evidence_scope"], {"release_profile": source["key"], "template": template}
    if data.get("schema") != "sparkring-serving-profile/v1":
        raise ValueError("Unsupported serving-profile schema")
    if "requires" in data:
        _validate_requires(p.get("id", source["path"]), data["requires"])
    if "serving_defaults" in data:
        from runtime.common import serving as serving_settings, toolchain_profiles
        for checkpoint in data.get("checkpoints") or [None]:
            serving_settings.profile_defaults(toolchain_profiles.checkpoint_settings(data, checkpoint), root=recipes_root)
    args = data["vllm_args"]
    serving = {}
    for key in ("tensor_parallel_size", "decode_context_parallel_size", "max_model_len", "max_num_seqs", "max_num_batched_tokens", "kv_cache_memory_bytes"):
        flag = "--" + key.replace("_", "-")
        for index, argument in enumerate(args):
            option, separator, value = argument.partition("=")
            if option != flag:
                continue
            if not separator:
                value = args[index + 1] if index + 1 < len(args) else ""
            try:
                serving[key] = int(value)
            except (TypeError, ValueError):
                raise ValueError(f"{flag}: expected an integer value") from None
    serving["node_count"] = serving["tensor_parallel_size"]
    serving["sparkcache"] = False
    for index, argument in enumerate(args):
        option, separator, value = argument.partition("=")
        if option == "--kv-transfer-config":
            if not separator:
                value = args[index + 1] if index + 1 < len(args) else ""
            connector = json.loads(value)
            if not isinstance(connector, dict):
                raise ValueError("--kv-transfer-config must be a JSON object")
            serving["sparkcache"] = connector.get("kv_connector") == "SparkContextCacheConnector"
    return data["model"], serving, data.get("topology", "switched"), data.get("qualification", {}), {"vllm_args": args, "environment": data["environment"]}


def resolve(profile_id, overrides=None, site=None, root=None):
    source = recipe_source.as_source(root)
    p, release = load(profile_id, source)
    model, defaults, topology, evidence, runtime = configuration(p, source)
    values = {**COMMON, **defaults}
    if not isinstance(topology, str) or topology not in TOPOLOGIES:
        raise ValueError(f"Unsupported profile topology: {topology!r}")
    topology_nodes = {**{name: size for name, (_, size) in DIRECT.items()},
                      "tp2-rocenante-adaptive": 2}.get(topology)
    if topology_nodes is not None and values.get("node_count") != topology_nodes:
        raise ValueError(f"topology {topology} requires {topology_nodes} nodes")
    origin = {key: ("profile" if key in defaults else "common") for key in values}
    overrides = overrides or {}
    if not set(overrides) <= set(p["overrides"]):
        raise ValueError(f"{profile_id}: unsupported override; model, topology and release identities are immutable")
    for key, value in overrides.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"{key}: expected a positive integer")
        values[key] = value
        origin[key] = "explicit"
    for key in ("tensor_parallel_size", "decode_context_parallel_size", "pipeline_parallel_size", "node_count", *OVERRIDES):
        if key in values and (type(values[key]) is not int or values[key] <= 0):
            raise ValueError(f"{key}: expected a positive integer")
    if values["tensor_parallel_size"] % values["decode_context_parallel_size"]:
        raise ValueError("decode_context_parallel_size must divide tensor_parallel_size")
    if values["node_count"] != values["tensor_parallel_size"]:
        raise ValueError("These GB10 profiles require one tensor-parallel rank per node")
    if site is not None and not isinstance(site, dict):
        raise ValueError("site input must be a JSON object")
    site = copy.deepcopy(site or {})
    if set(site) - {"schema", "nodes", "model_dir", "cache_dir"} or (site and site.get("schema") != "sparkring-site/v1"):
        raise ValueError("Site configuration accepts only schema, nodes, model_dir and cache_dir")
    if site:
        if set(site) != {"schema", "nodes", "model_dir", "cache_dir"} or len(site["nodes"]) != values["node_count"]:
            raise ValueError("Site requires model_dir, cache_dir and one node per rank")
        for rank, node in enumerate(site["nodes"]):
            if set(node) != {"rank", "address"} or type(node["rank"]) is not int or node["rank"] != rank:
                raise ValueError("Site nodes must be ordered by unique contiguous rank")
            if not isinstance(node["address"], str) or not re.fullmatch(r"[A-Za-z0-9_.:-]+", node["address"]):
                raise ValueError("Each site node requires a resolved address")
        for key in ("model_dir", "cache_dir"):
            if not isinstance(site[key], str) or not site[key].startswith("/") or any(c in site[key] for c in "<>\n\r,"):
                raise ValueError(f"{key}: use an absolute resolved host path without placeholders or commas")
        if site["model_dir"] == site["cache_dir"]:
            raise ValueError("Model and writable cache directories must be distinct")
    changed = any(values[k] != {**COMMON, **defaults}.get(k) for k in overrides)
    return {"schema": "sparkring-resolved/v1", "profile": profile_id, "model": model,
            **({"quickstart_status": p["quickstart_status"]} if "quickstart_status" in p else {}),
            "topology": topology, "serving": values, "origins": origin, "release": release,
            "runtime": runtime, "site": site, "status": "research-only" if changed else p["status"],
            "recommendation": p["recommendation"], "evidence_scope": p["evidence_scope"],
            "evidence": evidence, "modified_defaults": changed, "guide": p["guide"]}


def legacy_recipe_bytes(source, destination, root=None):
    """Export repository-root recipe references in the historical relative format."""
    recipes_root = recipe_source.as_source(root).recipes_root
    text = local_path(source, recipes_root).read_text(encoding="utf-8-sig")
    data = read_json(local_path(source, recipes_root))
    if data.get("base_recipe"):
        rows = read_json(recipes_root / "profiles/compatibility.json")["mirrors"]
        locations = {row["source"]: row["destination"] for row in rows if row["kind"] == "recipe"}
        if data["base_recipe"] not in locations:
            raise ValueError("Base recipe has no compatible public export")
        relative = os.path.relpath(recipes_root / locations[data["base_recipe"]], (recipes_root / destination).parent).replace("\\", "/")
        data["base_recipe"] = relative
        text = json.dumps(data, indent=2) + "\n"
    return text.encode("utf-8")


def legacy_profile(path, root=None):
    recipes_root = recipe_source.as_source(root).recipes_root
    supplied = read_json(path)
    matches = []
    for id in catalog(recipes_root):
        p, _ = load(id, recipes_root)
        if p["configuration"]["format"] == "recipe":
            source = p["configuration"]["path"]
            canonical = read_json(local_path(source, recipes_root))
            if canonical == supplied:
                matches.append(id)
                continue
            rows = read_json(recipes_root / "profiles/compatibility.json")["mirrors"]
            exports = [row for row in rows if row["source"] == source and row["kind"] == "recipe"]
            if len(exports) == 1 and json.loads(legacy_recipe_bytes(source, exports[0]["destination"], recipes_root)) == supplied:
                matches.append(id)
    if len(matches) != 1:
        raise ValueError("Legacy recipe must match exactly one catalog definition; migrate edits to its authoritative recipe")
    return matches[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("list", "resolve", "validate", "render-env"))
    parser.add_argument("profile", nargs="?")
    parser.add_argument("--legacy", type=Path)
    parser.add_argument("--site", type=Path)
    parser.add_argument("--site-values", type=Path)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=INTEGER")
    recipe_source.add_recipes_dir_argument(parser)
    args = parser.parse_args(argv)
    try:
        with recipe_source.use(args.recipes_dir):
            if args.action == "list":
                for id in catalog():
                    p, _ = load(id)
                    print(f"{id}\t{p['status']}\t{p['recommendation']}")
                return
            if args.action == "validate":
                for id in catalog():
                    resolve(id)
                print(f"Validated {len(catalog())} deployment profiles")
                return
            if bool(args.profile) == bool(args.legacy):
                raise ValueError("Select either a profile ID or --legacy recipe.json")
            overrides = {}
            for assignment in args.set:
                key, separator, value = assignment.partition("=")
                if not separator or key in overrides:
                    raise ValueError("Overrides require unique KEY=INTEGER assignments")
                overrides[key] = int(value)
            profile_id = args.profile or legacy_profile(args.legacy)
            if args.action == 'render-env':
                from runtime.common.environment import render_environment
                if args.site or not args.site_values:
                    raise ValueError('render-env requires --site-values with per-rank placeholder values')
                print(render_environment(profile_id, read_json(args.site_values), overrides), end='')
                return
            if args.site_values:
                raise ValueError('--site-values applies to render-env only')
            result = resolve(profile_id, overrides, read_json(args.site) if args.site else None)
            print(json.dumps(result, indent=2, sort_keys=True))
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
