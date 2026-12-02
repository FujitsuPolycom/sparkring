"""Generate Compose deployments from canonical profiles and private host inputs."""

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess

from runtime.common import atomic_io, profiles, recipe_source, toolchain_profiles
from runtime.common import serving as serving_settings

_DEFAULT_ROOT = Path(__file__).resolve().parents[2]
ROOT = _DEFAULT_ROOT
# Node counts of the sites the adapter renders.
NODE_COUNTS = (2, 4, 6, 8)
LABEL = "io.sparkring.deployment"

_GROUP_ATTRS = {
    "EXAMPLE_TP4": "compose_example_tp4",
    "EXAMPLES": "compose_examples",
    "TOOLCHAIN_TP4": "compose_toolchain_tp4",
    "TOOLCHAIN": "compose_toolchain",
    "TP4_PROFILES": "compose_tp4_profiles",
    "SUPPORTED": "compose_supported",
    "FABRIC_PROFILES": "compose_fabric_profiles",
}


def _source():
    if ROOT != _DEFAULT_ROOT:
        return recipe_source.as_source(ROOT)
    return recipe_source.current()


def _groups(source=None):
    src = source or _source()
    if (not (src.recipes_root / recipe_source.MANIFEST_NAME).is_file()
            and not (src.recipes_root / src.catalog_rel()).is_file()):
        src = recipe_source.current()
    return src.installer_profile_groups()


def __getattr__(name):
    if name in _GROUP_ATTRS:
        return _groups()[_GROUP_ATTRS[name]]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def encoded(document):
    return json.dumps(document, sort_keys=True, indent=2) + "\n"


def digest(data):
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def read_site(path):
    import yaml

    class UniqueLoader(yaml.SafeLoader):
        pass

    def mapping(loader, node):
        result = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node)
            if key in result:
                raise ValueError("Duplicate site key: " + str(key))
            result[key] = loader.construct_object(value_node)
        return result

    UniqueLoader.add_constructor(
        yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping
    )
    try:
        return yaml.load(Path(path).read_text(encoding="utf-8"), Loader=UniqueLoader)
    except yaml.YAMLError as exc:
        raise ValueError("Site file must contain valid YAML") from exc


def linux_path(value):
    if not isinstance(value, str):
        raise ValueError("Host paths must be strings")
    path = PurePosixPath(value)
    if (
        not path.is_absolute()
        or str(path) != value
        or ".." in path.parts
        or value == "/"
        or any(c in value for c in ("\\", ","))
        or any(ord(c) < 32 or ord(c) == 127 for c in value)
    ):
        raise ValueError("Host paths must be normalized absolute Linux paths")
    return path


def site_settings(site, *, nodes=2):
    if not isinstance(site, dict) or set(site) != {"schema", "name", "master", "ranks"}:
        raise ValueError(
            "Site requires only schema, name, master and ranks; secrets and overrides are not accepted"
        )
    if site["schema"] != "sparkring-compose-site/v1":
        raise ValueError("Unsupported Compose site schema")
    if not isinstance(site["name"], str) or not re.fullmatch(
        "[a-z][a-z0-9-]{0,39}", site["name"]
    ):
        raise ValueError(
            "Site name must be a lowercase deployment name, at most 40 characters"
        )
    if nodes not in NODE_COUNTS or not isinstance(site["ranks"], list) or len(site["ranks"]) != nodes:
        raise ValueError(f"This TP{nodes} profile requires exactly {nodes} hosts")
    hosts, addresses = set(), set()
    for number, rank in enumerate(site["ranks"]):
        keys = {
            "rank",
            "host",
            "host_ip",
            "interface",
            "hcas",
            "gid",
            "model",
            "cache",
            "repository",
            "deployment_root",
        }
        if nodes != 2:
            keys.add("fabric")
        if (
            not isinstance(rank, dict)
            or set(rank) != keys
            or type(rank["rank"]) is not int
            or rank["rank"] != number
        ):
            raise ValueError(
                "Site ranks must be ordered from zero with the documented host fields"
            )
        host = rank["host"]
        if (
            not isinstance(host, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@-]*", host)
            or host == "controller"
            or host in hosts
            or rank["host_ip"] in addresses
        ):
            raise ValueError("Ranks require distinct SSH targets and IP addresses")
        hosts.add(host)
        addresses.add(rank["host_ip"])
        paths = [
            linux_path(rank[key])
            for key in ("model", "cache", "repository", "deployment_root")
        ]
        # Container bind sources and staged control files must never share a tree.
        for i, path in enumerate(paths):
            for other in paths[i + 1 :]:
                if path.is_relative_to(other) or other.is_relative_to(path):
                    raise ValueError(
                        "Model, cache, repository and deployment roots must be disjoint"
                    )
        toolchain_profiles.site_inputs(
            number,
            site["master"],
            rank["host_ip"],
            rank["interface"],
            rank["model"],
            rank["cache"],
            remote=True,
            nodes=nodes,
        )
        if nodes != 2:
            from runtime.common import qwen_mesh
            qwen_mesh.validate_site_reference(rank["fabric"])
    if site["master"] != site["ranks"][0]["host_ip"]:
        raise ValueError("Master must be the API rank's host_ip")
    return site


def installer_image_lock_path():
    from runtime.common import image_lock
    src = _source()
    path = image_lock.default_row()["path"]
    if path.is_relative_to(src.recipes_root):
        return path.relative_to(src.recipes_root).as_posix()
    return path.relative_to(ROOT).as_posix()


def _profile_checkpoint_ids(profile):
    """All ``repository@revision`` identifiers referenced by a profile and its checkpoints table."""
    ids = set()
    model = profile.get("model")
    if isinstance(model, dict) and model.get("repository") and model.get("revision"):
        ids.add(f"{model['repository']}@{model['revision']}")
    for entry in (profile.get("checkpoints") or {}).values():
        entry_model = entry.get("model") if isinstance(entry, dict) else None
        if isinstance(entry_model, dict) and entry_model.get("repository") and entry_model.get("revision"):
            ids.add(f"{entry_model['repository']}@{entry_model['revision']}")
    return ids


def _is_sparkcache_profile(profile_id, profile):
    return (
        "sparkcache" in profile_id
        or (profile.get("environment") or {}).get("SPARKCACHE_ENABLED") == "1"
        or "--kv-transfer-config" in (profile.get("vllm_args") or ())
    )


def _profile_thinking_view(document, profile_id):
    """Project ``profiles/thinking.json`` down to only the checkpoints and behaviours ``profile_id`` references."""
    if not isinstance(document, dict) or "checkpoints" not in document or "behaviours" not in document:
        return document
    src = _source()
    metadata, _ = profiles.load(profile_id)
    profile = toolchain_profiles.read(profiles.local_path(metadata["configuration"]["path"], src))
    checkpoint_ids = _profile_checkpoint_ids(profile)
    selected_checkpoints = {
        key: value for key, value in document["checkpoints"].items() if key in checkpoint_ids
    }
    referenced_behaviours = set(selected_checkpoints.values())
    selected_behaviours = {
        key: value for key, value in document["behaviours"].items() if key in referenced_behaviours
    }
    return {
        "schema": document.get("schema"),
        "behaviours": selected_behaviours,
        "checkpoints": selected_checkpoints,
    }


def source_inventory_split(profile_id, *, local_source_extension=None, image_runtime=None):
    """Split deployment inputs into ``(core_inputs, recipe_inputs)`` keyed by POSIX relative path.

    ``core_inputs`` hashes SparkRing runtime modules relative to ``core_root``;
    ``recipe_inputs`` hashes the profile, release, checkpoint/thinking and image
    lock inputs relative to ``recipes_root``.
    """
    src = _source()
    groups = _groups(src)
    core_paths = {
        "runtime/common/__init__.py",
        "runtime/common/atomic_io.py",
        "runtime/common/compose.py",
        "runtime/common/container_spec.py",
        "runtime/common/ports.py",
        "runtime/common/process_lock.py",
        "runtime/common/toolchain_profiles.py",
        "runtime/common/derived_checkpoint.py",
        "runtime/common/profiles.py",
        "runtime/common/recipe_source.py",
        "runtime/common/candidate.py",
        "runtime/common/cache_candidate.py",
        "runtime/common/serving.py",
        "runtime/common/sparkcache.py",
        "runtime/common/thinking.py",
        "scripts/sparkring_compose.py",
        "scripts/deploy_engine.py",
    }
    recipe_paths = {f"profiles/{profile_id}/profile.json"}
    metadata, release = profiles.load(profile_id)
    recipe_paths.add(metadata["release"])
    recipe_paths.update(item["path"] for item in release["inputs"])
    recipe_paths.add(metadata["configuration"]["path"])
    profile = toolchain_profiles.read(profiles.local_path(metadata["configuration"]["path"], src))
    if _is_sparkcache_profile(profile_id, profile):
        core_paths.add("runtime/common/sparkcache-debug-logging.json")
    thinking_path = src.recipes_root / "profiles/thinking.json"
    if thinking_path.is_file():
        thinking_doc = json.loads(source_bytes("profiles/thinking.json"))
        if _profile_checkpoint_ids(profile) & set(thinking_doc.get("checkpoints") or ()):
            recipe_paths.add("profiles/thinking.json")
    policy = toolchain_profiles.image_policy(profile, local_source_extension=local_source_extension)
    if policy["kind"] == "native":
        core_paths.add("runtime/common/native_candidate.py")
        recipe_paths.add(f"runtime/releases/{policy['native_release']}/publication.json")
    if policy["kind"] == "toolchain":
        from runtime.common import image_lock, installer_image, loader_policy
        # Compose reads the seccomp file named by security_opt on each host,
        # from that host's repository checkout; its hash is checked there.
        core_paths.update((
            "runtime/common/installer_image.py", "runtime/common/image_lock.py", "runtime/common/setup.py",
            "runtime/common/loader_policy.py", loader_policy.RELATIVE,
        ))
        recipe_paths.add("runtime/releases/installer-releases.json")
        # Scope image-lock metadata to this profile's selected lock (plus the frozen fallback lock
        # that installer_image.default_lock() reads), rather than hashing every release's lock.
        selected_lock = None
        if isinstance(image_runtime, dict) and image_runtime.get("name"):
            lock_candidate = image_lock.lock_path(image_runtime["name"])
            if lock_candidate is not None and lock_candidate.is_relative_to(src.recipes_root):
                selected_lock = lock_candidate.relative_to(src.recipes_root).as_posix()
        recipe_paths.add(selected_lock or installer_image_lock_path())
        fallback = installer_image.default_lock_path(src)
        if fallback is not None and fallback.is_relative_to(src.recipes_root):
            recipe_paths.add(fallback.relative_to(src.recipes_root).as_posix())
    if profile_id in groups["compose_tp4_profiles"]:
        from runtime.common import qwen_mesh
        core_paths.update(qwen_mesh.SOURCE_FILES)
    folders = []
    if policy["kind"] in ("base", "cache", "feature", "source"):
        folders.append("lil-r37-glm-spark")
    if policy["kind"] in ("cache", "feature", "source"):
        folders.append("lil-r37-cache64")
    if policy["kind"] in ("feature", "source"):
        core_paths.add("runtime/common/feature_candidate.py")
        folders.append("lil-r37-shared")
    if policy["source_extension"] is not None:
        from runtime.common import source_candidate
        source_candidate.descriptor(policy["source_extension"])
        core_paths.update(("runtime/common/source_candidate.py", "runtime/common/feature_candidate.py"))
        folders.append(policy["source_extension"])
    for folder in folders:
        comp_dir = src.recipes_root / "runtime/images/compositions" / folder
        if not comp_dir.is_dir():
            comp_dir = src.core_root / "runtime/images/compositions" / folder
        base_root = src.recipes_root if comp_dir.is_relative_to(src.recipes_root) else src.core_root
        recipe_paths.update(p.relative_to(base_root).as_posix() for p in comp_dir.glob("*.json"))
    core_inputs = {name: digest(source_bytes(name)) for name in sorted(core_paths)}
    recipe_inputs = {name: digest(source_bytes(name)) for name in sorted(recipe_paths)}
    return core_inputs, recipe_inputs


def source_inventory(profile_id, *, local_source_extension=None, image_runtime=None):
    """Bind host-verified code and only the release/profile inputs actually referenced by ``profile_id``.

    Scoping the inventory to ``profile_id``'s own configuration, selected image
    metadata, and referenced transport/composition files prevents edits to
    unrelated profiles, catalogs, or other releases' ``installer-image.json``
    locks from churning this profile's deployment identity.
    """
    core_inputs, recipe_inputs = source_inventory_split(
        profile_id, local_source_extension=local_source_extension, image_runtime=image_runtime
    )
    return dict(sorted({**core_inputs, **recipe_inputs}.items()))


def source_bytes(name):
    """A repository or recipe file's bytes with CRLF line ends normalized to LF."""
    if ROOT != _DEFAULT_ROOT:
        return (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
    src = recipe_source.current()
    prefer = "recipes" if (name == recipe_source.MANIFEST_NAME or name.startswith((
        "profiles/", "runtime/releases/", "overrides/", "derivations/", "runtime/images/compositions/",
    ))) else "core"
    return src.resolve_path(name, prefer=prefer).read_bytes().replace(b"\r\n", b"\n")


def identity_inventory(inventory, *, profile_id=None):
    """The source inventory as the deployment identity covers it.

    ``inventory`` holds each file's byte digest, which hosts verify before
    they import the coordinator. For a profile document under ``profiles/``
    the identity instead covers the digest of ``profiles.identity_view``, so
    text in its descriptive fields (``profiles.DESCRIPTIVE_FIELDS``) does not
    change the deployment identity or the generated Compose files. When
    ``profile_id`` is provided, ``profiles/thinking.json`` is projected to only
    the checkpoints and behaviours referenced by that profile so unrelated
    models' thinking entries do not churn this profile's deployment identity.
    """
    result = dict(inventory)
    for name in inventory:
        if name == "profiles/thinking.json" and profile_id is not None:
            document = json.loads(source_bytes(name))
            result[name] = digest(encoded(_profile_thinking_view(document, profile_id)))
        elif name.startswith("profiles/") and name.endswith(".json"):
            document = json.loads(source_bytes(name))
            view = profiles.identity_view(document)
            if view is not document:
                result[name] = digest(encoded(view))
    return result


def installer_container(spec, image_runtime, *, profile_id, source_root):
    """One rank's container as the installer runs it, for a host without the installer.

    installer_image.adapt supplies the toolchain entrypoint, the CUDA 13.4 and
    NCCL 2.32.3 library selection, the runtime-status plugin, image-scoped
    cache paths and the loader seccomp policy. Compose reads that policy file
    on the host from ``source_root``/runtime/common/loader-seccomp.json.

    The runtime binding is omitted: the installer writes it per rank with the
    created container's ID and the host's persistent node ID, which a
    generated file cannot know. Without SPARKRING_RUNTIME_BINDING the image's
    runtime-status plugin reports its worker identity facts as
    binding_not_configured; serving is otherwise unchanged.
    """
    from runtime.common import installer_image
    adapted = installer_image.adapt(spec, image_runtime, binding=installer_image.BINDING_TARGET,
                                    source_root=source_root, profile=profile_id)
    mounts = tuple(mount for mount in adapted.mounts if mount.target != installer_image.BINDING_TARGET)
    environment = dict(adapted.environment)
    if (len(mounts) != len(adapted.mounts) - 1
            or environment.pop("SPARKRING_RUNTIME_BINDING") != installer_image.BINDING_TARGET):
        raise ValueError("Installer image adapter returned an unexpected runtime binding")
    return replace(adapted, mounts=mounts, environment=environment)


def named_image(name):
    """The image lock of the installer image ``name`` selects, or None for the default image or no name.

    ``name`` is what `sparkring install --image` takes: a release name, the
    GitHub release tag that published it, or a unique part of a release name
    (image_lock.lock_path). A v3 lock is returned whole, so render checks
    a checkpoint against its pinned vLLM builds; build and specifications run
    it on its v2 fields (runtime_lock).
    """
    if name is None:
        return None
    from runtime.common import image_lock
    path = image_lock.lock_path(name)
    return None if path is None else json.loads(path.read_text(encoding="utf-8"))


def runtime_lock(profile_id, image_runtime):
    """The image lock a Compose deployment of ``profile_id`` records and runs on.

    A Compose deployment runs the prepared transport. A v1 or v2 lock is
    returned unchanged. A v3 lock is checked for the profile as `sparkring
    install` checks it (image_lock.for_profile) and returned as its v2 fields
    (image_lock.v2_view), which describe that transport; `sparkring up` and the
    Install Builder pass the same view, so each records the same document.
    """
    if image_runtime is None:
        return None
    from runtime.common import image_lock
    if image_lock.schema(image_runtime) != image_lock.SCHEMA_V3:
        return image_runtime
    return image_lock.v2_view(image_lock.for_profile(profile_id, image_runtime))


def installer_image_runtime(profile_id):
    """The image lock that `sparkring install` selects for this profile, or None.

    Profiles whose canonical configuration selects the shared toolchain image
    run only through an installer image lock; other profiles name their image
    in their release.
    """
    src = _source()
    metadata, _ = profiles.load(profile_id)
    profile = toolchain_profiles.read(profiles.local_path(metadata["configuration"]["path"], src))
    if toolchain_profiles.image_policy(profile)["kind"] != "toolchain":
        return None
    from runtime.common import image_lock
    return image_lock.for_profile(profile_id)


def specifications(profile_id, site, *, local_image_id=None, local_source_extension=None,
                   local_kv_cache_gib=None, local_master_port=None, image_runtime=None, checkpoint=None,
                   serving=None):
    """Per-rank container specifications and the image reference Compose names.

    ``checkpoint`` selects an entry of the profile's checkpoints table; None
    keeps the profile's default checkpoint.

    ``serving`` holds runtime/common/serving.py settings, which replace the
    profile's vLLM values and set their switches' variables in every rank's
    container (the API endpoint's listen address only in the API rank's), as
    `sparkring install` applies them (serving.container). Local
    source-extension trials select their KV alternative with
    ``local_kv_cache_gib`` instead.

    ``image_runtime`` is an installer image lock; a v3 lock runs on its v2
    fields (runtime_lock). With it, each rank is the container that
    installer_container derives for the host; build records the lock so every
    later check and host operation selects the same containers. Without it,
    toolchain profiles return the canonical envelope that
    runtime/common/installer.py adapts itself.
    """
    src = _source()
    groups = _groups(src)
    from runtime.common import installer_image as image_locks
    if (profile_id not in groups["compose_supported"] and profile_id not in groups["compose_fabric_profiles"]
            and profile_id not in image_locks.NOT_SHARED):
        raise ValueError(
            "Compose adapter unsupported for "
            + str(profile_id)
            + "; use its profile quickstart"
        )
    metadata, release = profiles.load(profile_id)
    profile = toolchain_profiles.read(profiles.local_path(metadata["configuration"]["path"], src))
    site_settings(site, nodes=toolchain_profiles.node_count(profile))
    policy = toolchain_profiles.image_policy(profile, local_source_extension=local_source_extension)
    if image_runtime is not None:
        if policy["kind"] != "toolchain":
            raise ValueError("Only profiles on the shared toolchain image select an installer image lock")
        from runtime.common import installer_image
        image_runtime = installer_image.for_profile(profile_id, runtime_lock(profile_id, image_runtime))
    if policy["kind"] == "source" and not policy["local"]:
        from runtime.common import source_candidate
        publication = source_candidate.release_publication(release, policy["source_extension"])
    else:
        publication = toolchain_profiles.read(profiles.local_path(release["inputs"][0]["path"], src))
    local = publication.get("schema") == "sparkring-local-image-build/v1"
    image = publication["image_tag"] if local else publication["image_reference"]
    image_id = publication["image_id"]
    if local_source_extension is not None:
        from runtime.common import source_candidate
        image = source_candidate.image_reference(local_source_extension, local_image_id)
        image_id = local_image_id
    elif local_kv_cache_gib is not None or local_master_port is not None:
        raise ValueError("Local KV and master-port alternatives require a local source extension")
    elif local:
        from runtime.common import feature_candidate
        if (publication.get("published") is not False
                or profile.get("image_extension") != "lil-r37-shared"
                or publication.get("descriptor_sha256") != digest(feature_candidate.DESCRIPTOR.read_bytes())):
            raise ValueError("Local image selection must bind the shared feature descriptor")
        if local_image_id is not None:
            if not isinstance(local_image_id, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", local_image_id):
                raise ValueError("Local rebuild requires an exact image configuration ID")
            image_id = local_image_id
    elif local_image_id is not None:
        raise ValueError("Published image selections cannot be overridden")
    if local_source_extension is None and (
        release["image"] != image
        or publication["platform"] != "linux/arm64"
        or not (local or re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", image))
    ):
        raise ValueError(
            "Release must select its registered Linux ARM64 manifest digest"
        )
    if image_runtime is not None:
        image = image_runtime["image_reference"]
    specs = []
    for rank in site["ranks"]:
        spec = toolchain_profiles.container_spec(
            profile,
            rank=rank["rank"],
            master=site["master"],
            host_ip=rank["host_ip"],
            interface=rank["interface"],
            model=rank["model"],
            cache=rank["cache"],
            hcas=rank["hcas"],
            gid=rank["gid"],
            image=image_id,
            remote=True,
            local_source_extension=local_source_extension,
            local_kv_cache_gib=local_kv_cache_gib,
            local_master_port=local_master_port,
            checkpoint=checkpoint,
        )
        if image_runtime is not None:
            spec = installer_container(spec, image_runtime, profile_id=profile_id,
                                       source_root=rank["repository"])
        specs.append(replace(spec, name=f"sr-{site['name']}-r{rank['rank']}"))
    settings = serving_settings.effective(profile_id, serving, checkpoint)
    installed = [name for name in (serving_settings.ROW_OWNED_PREFILL, serving_settings.EXPERT_PARALLEL)
                 if settings.get(name)]
    if installed:
        # Both run only on the deployment `sparkring install` makes on a SIRCL ring
        # session: the row-owned prefill mounts plugins from the retained source,
        # and expert parallelism needs the libsircl transport a Compose deployment
        # has no section for.
        raise ValueError(f"{serving_settings.option(installed[0])} requires sparkring install")
    if settings:
        if local_source_extension is not None:
            raise ValueError("Serving settings apply to published images; a local source-extension trial "
                             "selects its KV alternative with --local-kv-cache-gib")
        # A switch needs an image that reads its variable, as `sparkring install` requires.
        from runtime.common import installer_image
        release = image_runtime["name"] if image_runtime is not None else Path(metadata["release"]).parent.name
        serving_settings.check_image(settings, release, installer_image.capabilities(release))
        specs = [serving_settings.container(spec, settings, rank=number, model=(profile_id, checkpoint),
                                            source_root=site["ranks"][number]["repository"])
                 for number, spec in enumerate(specs)]
    return specs, image


def checkpoint_selection(profile_id, name):
    """The listed checkpoint that ``name`` selects, or None for the profile's default.

    An alias selects the checkpoint it names, and naming the default checkpoint
    selects the same deployment as naming none, as `sparkring install
    --checkpoint` does. A name the profile does not list is refused.
    """
    if name is None:
        return None
    src = _source()
    metadata, _ = profiles.load(profile_id)
    profile = toolchain_profiles.read(profiles.local_path(metadata["configuration"]["path"], src))
    default, _ = toolchain_profiles.checkpoint_names(profile)
    name = toolchain_profiles.checkpoint_name(profile, name)
    toolchain_profiles.checkpoint_settings(profile, name)
    return None if name == default else name


def service(spec, image):
    """Compose representation before interpolation escaping or CLI normalization."""
    result = {
        "container_name": spec.name,
        "image": image,
        "platform": spec.platform,
        "pull_policy": spec.pull_policy,
        "restart": spec.restart_policy,
        "init": spec.init,
        "entrypoint": list(spec.entrypoint),
        "command": list(spec.command),
        "environment": dict(sorted(spec.environment.items())),
        "labels": dict(spec.labels),
        "network_mode": spec.network_mode,
        "ipc": spec.ipc_mode,
        "ulimits": {"memlock": {"soft": spec.memlock, "hard": spec.memlock}},
        "deploy": {
            "resources": {
                "reservations": {
                    "devices": [
                        {
                            "driver": "nvidia",
                            "count": "all" if spec.gpu_count == -1 else spec.gpu_count,
                            "capabilities": ["gpu"],
                        }
                    ]
                }
            }
        },
        "devices": list(spec.devices),
        "volumes": [
            {
                "type": "bind",
                "source": mount.source,
                "target": mount.target,
                "read_only": mount.read_only,
                "bind": {"create_host_path": False},
            }
            for mount in spec.mounts
        ],
    }
    for name, value in (("mem_limit", spec.memory), ("memswap_limit", spec.memory_swap),
                        ("shm_size", spec.shm_size), ("user", spec.user),
                        ("working_dir", spec.working_dir), ("cpuset", spec.cpuset_cpus)):
        if value is not None:
            result[name] = value
    for name in ("cap_add", "security_opt"):
        if getattr(spec, name):
            result[name] = list(getattr(spec, name))
    mode = spec.effective_health_mode
    if mode == "disabled":
        result["healthcheck"] = {"disable": True}
    elif mode in ("exec", "shell"):
        result["healthcheck"] = {
            "test": ["CMD-SHELL" if mode == "shell" else "CMD", *spec.health_command],
            "interval": f"{spec.health_interval}s",
            "timeout": f"{spec.health_timeout}s",
            "start_period": f"{spec.health_start_period}s",
            "retries": spec.health_retries,
        }
    return result


def escape(value):
    if isinstance(value, str):
        return value.replace("$", "$$")
    if isinstance(value, list):
        return [escape(v) for v in value]
    if isinstance(value, dict):
        return {k: escape(v) for k, v in value.items()}
    return value


def compose_text(spec, image):
    import yaml

    document = {"name": spec.name, "services": {"model": service(spec, image)}}
    return (
        "# Generated by sparkring compose render; edit the profile or private site input.\n"
        + yaml.safe_dump(escape(document), sort_keys=False, width=110)
    )


def selection_options(manifest):
    """Carry only explicit image, checkpoint, serving and test selections into deterministic regeneration."""
    return {name: manifest[name] for name in (
        "local_image_id", "local_source_extension", "local_kv_cache_gib", "local_master_port",
        "image_runtime", "checkpoint", "serving",
    ) if name in manifest}


def build(profile_id, site, *, local_image_id=None, local_source_extension=None,
          local_kv_cache_gib=None, local_master_port=None, image_runtime=None, checkpoint=None,
          serving=None):
    """Deployment manifest and generated files for one site.

    Profiles on the shared toolchain image always deploy the installer's
    containers: without an explicit ``image_runtime`` the installer's default
    image lock is selected, and the manifest records the lock document.

    ``checkpoint`` and ``serving`` select a checkpoint and serving settings as
    `sparkring install --checkpoint` and its serving-setting flags do. The
    manifest records a checkpoint other than the default (checkpoint_selection)
    and nonempty serving settings. Without an explicit checkpoint, the full image
    lock selects the same preferred checkpoint as `sparkring install`.

    A v3 ``image_runtime`` is recorded as its v2 fields (runtime_lock).

    The manifest ``id``, which labels every container, is the digest of the
    profile ID, the site, the selection options and identity_inventory of the
    source inventory. The manifest's ``inputs`` keep every file's byte digest.
    """
    groups = _groups()
    if profile_id in groups["compose_fabric_profiles"]:
        raise ValueError(f"{profile_id} runs only on SIRCL ring sessions, which a Compose deployment does not use; "
                         "install it with sudo sparkring install")
    if image_runtime is None and profile_id in groups["compose_supported"]:
        image_runtime = installer_image_runtime(profile_id)
    from runtime.common import image_lock
    if checkpoint is None and image_runtime is not None:
        checkpoint = image_lock.preferred_checkpoint(image_runtime, profile_id)
    image_runtime = runtime_lock(profile_id, image_runtime)
    options = {key: value for key, value in {
        "local_image_id": local_image_id, "local_source_extension": local_source_extension,
        "local_kv_cache_gib": local_kv_cache_gib, "local_master_port": local_master_port,
        "image_runtime": image_runtime, "checkpoint": checkpoint_selection(profile_id, checkpoint),
        "serving": serving_settings.effective(profile_id, serving, checkpoint) or None,
    }.items() if value is not None}
    specs, image = specifications(profile_id, site, **options)
    inputs = (source_inventory(profile_id) if local_source_extension is None else
              source_inventory(profile_id, local_source_extension=local_source_extension))
    identity_inputs = {"profile": profile_id, "site": site,
                       "inputs": identity_inventory(inputs, profile_id=profile_id)}
    identity_inputs.update(options)
    identity = digest(encoded(identity_inputs))
    files = {}
    for number, spec in enumerate(specs):
        # Labels are exactly this deployment's identity and rank, which the
        # host coordinator (scripts/sparkring_compose.py) re-derives when it
        # checks a staged file. The manifest, not a label, records the image lock.
        spec = replace(spec, labels={LABEL: identity, "io.sparkring.rank": str(number)})
        files[f"rank{number}/compose.yaml"] = compose_text(spec, image)
        files[f"rank{number}/container.json"] = encoded(spec.document())
    manifest = {
        "schema": "sparkring-compose-deployment/v1",
        "id": identity,
        "profile": profile_id,
        "site": site,
        "inputs": inputs,
        "image": image,
        "image_id": specs[0].image_id,
        "files": {name: digest(text) for name, text in files.items()},
        "qualification": "Generated configuration only; Compose serving is not qualified.",
    }
    manifest.update(options)
    return manifest, files


def unreadable_checkpoint(profile_id, checkpoint, image_runtime=None):
    """Why the image of a Compose export of ``profile_id`` cannot read ``checkpoint``, or None.

    A checkpoint that only some vLLM builds read, such as GLM-5.3-Flash's CSF
    checkpoint (image_lock.CHECKPOINT_BUILDS), needs an image whose lock
    lists one of them, as `sparkring install` requires. ``image_runtime`` is
    the export's image lock; None names the profile's default lock.
    """
    lock = image_runtime if image_runtime is not None else installer_image_runtime(profile_id)
    if lock is None:
        return None
    from runtime.common import image_lock, setup
    return image_lock.checkpoint_problem(lock, setup.selection(profile_id, checkpoint))


def render(profile_id, site, output, *, local_image_id=None, local_source_extension=None,
           local_kv_cache_gib=None, local_master_port=None, image_runtime=None, checkpoint=None,
           serving=None):
    # The installer renders its deployments through build, after its own check
    # of the checkpoint against the full image lock (install_workflow).
    problem = unreadable_checkpoint(profile_id, checkpoint, image_runtime)
    if problem:
        raise ValueError(problem)
    manifest, files = build(profile_id, site, local_image_id=local_image_id,
                          local_source_extension=local_source_extension,
                          local_kv_cache_gib=local_kv_cache_gib, local_master_port=local_master_port,
                          image_runtime=image_runtime, checkpoint=checkpoint, serving=serving)
    output = Path(output).resolve()
    if output.is_relative_to(ROOT) and not output.is_relative_to(ROOT / ".sparkring"):
        raise ValueError(
            "Private exports inside the repository must be under .sparkring/"
        )
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    for name, text in {**files, "deployment.json": encoded(manifest)}.items():
        atomic_io.atomic_write_text(output / name, text, mode=0o600, exclusive=True, dir_mode=0o700)
    return manifest


def serving_warnings(manifest):
    """The warnings `sparkring install` prints for a deployment's serving settings above the profile's values."""
    settings = manifest.get("serving")
    if not settings:
        return []
    options = {key: value for key, value in selection_options(manifest).items() if key != "serving"}
    specs, _ = specifications(manifest["profile"], manifest["site"], **options)
    return serving_settings.warnings(settings, specs[0].command)


def load_deployment(output):
    output = Path(output)
    manifest = toolchain_profiles.read(output / "deployment.json")
    expected, files = build(manifest["profile"], manifest["site"], **selection_options(manifest))
    if manifest != expected:
        raise ValueError(
            "Deployment inputs changed; render a separate deployment and review it"
        )
    for name, text in files.items():
        if (output / name).read_bytes() != text.encode():
            raise ValueError(
                "Edited export is a custom configuration: "
                + name
                + "; canonical checks/start refuse it"
            )
    return manifest, files


def compose_command(project, file="-"):
    # Explicit context and env-file prevent ambient daemon selection and .env loading.
    return [
        "docker",
        "--context",
        "default",
        "compose",
        "--project-name",
        project,
        "--env-file",
        os.devnull,
        "-f",
        str(file),
    ]


def check_project_containers(project, *, owned_id=None, run=subprocess.run):
    """Reject existing Compose project containers except an explicitly owned ID."""
    result = run(["docker", "container", "ls", "--all", "--no-trunc",
                  "--filter", "label=com.docker.compose.project=" + project,
                  "--format", "{{.ID}}"], check=True, capture_output=True, text=True)
    if any(value != owned_id for value in result.stdout.splitlines()):
        raise ValueError("Compose project already contains another container; refusing adoption or recreation")


def normalize_service(value):
    """Normalize resolved output after bind intent is checked; retain unexpected fields."""
    value = json.loads(json.dumps(value))
    value.setdefault("labels", {})
    value.setdefault("environment", {})
    value.setdefault("volumes", [])
    health = value.get("healthcheck", {})
    for name in ("interval", "timeout", "start_period"):
        if name in health:
            parts = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", str(health[name]))
            if parts and any(part is not None for part in parts.groups()):
                hours, minutes, seconds = (int(part or 0) for part in parts.groups())
                health[name] = f"{hours * 3600 + minutes * 60 + seconds}s"
    if isinstance(value.get("devices"), list):
        value["devices"] = [
            (
                {"source": d, "target": d, "permissions": "rwm"}
                if isinstance(d, str)
                else d
            )
            for d in value["devices"]
        ]
    for key in ("mem_limit", "memswap_limit", "shm_size"):
        if key in value:
            value[key] = int(value[key])
    if "security_opt" in value:
        value["security_opt"] = [option.replace("=", ":", 1) for option in value["security_opt"]]
    deploy = value.get("deploy", {})
    if deploy.get("placement") == {}:
        deploy.pop("placement")
    for device in (
        deploy.get("resources", {}).get("reservations", {}).get("devices", [])
    ):
        if device.get("count") == "all":
            device["count"] = -1
    for mount in value.get("volumes", []):
        mount.setdefault("read_only", False)
        # Compose-go's boolean omitempty encoding can render an explicitly
        # disabled CreateHostPath as bind: {}. Keep absent bind options distinct.
        # https://github.com/compose-spec/compose-go/blob/v2.7.1/types/types.go
        if mount.get("type") == "bind" and isinstance(mount.get("bind"), dict):
            mount["bind"].setdefault("create_host_path", False)
    return value


def check_equivalence(spec, image, text, *, run=subprocess.run):
    import yaml

    # JSON encoders can omit different boolean defaults. Require the safe
    # literal in the submitted YAML before interpreting an omitted bind flag.
    try:
        submitted = yaml.safe_load(text)["services"]["model"].get("volumes", [])
    except (yaml.YAMLError, KeyError, TypeError, AttributeError):
        raise ValueError("Compose input requires a model service and literal bind options") from None
    if (not isinstance(submitted, list) or len(submitted) != len(spec.mounts)
            or any(not isinstance(mount, dict) or mount.get("type") != "bind"
                   or not isinstance(mount.get("bind"), dict)
                   or mount["bind"].get("create_host_path") is not False for mount in submitted)):
        raise ValueError("Compose bind mounts must explicitly disable host-directory creation")
    result = run(
        compose_command(spec.name)
        + ["config", "--format", "json", "--no-path-resolution"],
        input=text,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    actual = json.loads(result.stdout)
    expected = {
        "name": spec.name,
        "services": {"model": normalize_service(service(spec, image))},
    }
    actual["services"] = {
        name: normalize_service(value)
        for name, value in actual.get("services", {}).items()
    }
    # Compose config re-escapes dollars after resolving interpolation so that
    # its output can itself be loaded as a Compose file. Compare in that format.
    # docker/compose cmd/compose/config.go: runConfig -> escapeDollarSign.
    if actual != escape(expected):
        raise ValueError(
            "Resolved Compose configuration differs from the shared container specification"
        )
    return actual


def check(output):
    manifest, files = load_deployment(output)
    specs, image = specifications(manifest["profile"], manifest["site"], **selection_options(manifest))
    for number, spec in enumerate(specs):
        spec = replace(
            spec, labels={LABEL: manifest["id"], "io.sparkring.rank": str(number)}
        )
        check_equivalence(spec, image, files[f"rank{number}/compose.yaml"])
    return manifest
