"""Per-deployment serving settings that replace a profile's vLLM argument values.

A profile's serving configuration stays the checked-in file that its evidence
describes (toolchain_profiles.canonical). A deployment may name other values for
a few settings; the deployment lock records them, so a deployment with other
settings is another deployment, and installer.specifications writes them into
every rank's container command. A setting that is not named keeps the
profile's value. SWITCHES are settings without a value that set a container
environment variable instead of a vLLM argument.

Two settings set the endpoint of the API that vLLM serves on the deployment's
first rank (the API rank): ``api_port`` replaces ``--port``, and ``api_bind``,
an IPv4 address of the API rank's Spark, replaces ``--host`` on the API rank
only, so that the API listens on that address alone. The API rank's container
health check then asks the API at that address and port (``container``).

CHOICES are settings whose value is a word, or for some models a number: what
the model does with thinking when a request does not choose. A serving profile
may set them in ``serving_defaults``. An explicit install choice replaces the
profile's thinking choice; without either, the chat template or vLLM's prompt
encoder decides (runtime/common/thinking.py). Effective settings are recorded
in the deployment lock and displayed as deployment defaults. A choice adds
keys to vLLM's --default-chat-template-kwargs JSON object on the API rank only, since the other
ranks run --headless and serve no API. The keys and the accepted values are
the model's, so applying a choice needs the profile and checkpoint
(``model``). A request's own values take precedence over these defaults.
"""
import dataclasses
import functools
import ipaddress
import json
import os
from pathlib import Path, PurePosixPath
import re

from runtime.common import sparkcache
from runtime.common.container_spec import Bind

EXPERIMENTAL_OVERRIDES_PATH = Path(__file__).resolve().with_name("experimental-overrides.json")
EXPERIMENTAL_OVERRIDES_SCHEMA = "sparkring-experimental-overrides/v1"
RELEASES_ROOT = Path(__file__).resolve().parents[2] / "runtime" / "releases"

# name: (vLLM flag, key in the flag's JSON value or None, value multiplier, minimum, help)
SETTINGS = {
    "max_images": ("--limit-mm-per-prompt", "image", 1, 0, "images per request (0 accepts none)"),
    "max_videos": ("--limit-mm-per-prompt", "video", 1, 0, "videos per request (0 accepts none)"),
    "context_length": ("--max-model-len", None, 1, 1024, "context window in tokens"),
    "max_concurrency": ("--max-num-seqs", None, 1, 1, "requests served at the same time"),
    "kv_cache_gib": ("--kv-cache-memory-bytes", None, 2**30, 1, "KV cache per Spark in GiB, at most a tenth above the profile's"),
    "api_port": ("--port", None, 1, 1024, "TCP port of the model's API, at most 65535"),
    "api_bind": ("--host", None, 1, None, "IPv4 address of the API's Spark that the API listens on alone; "
                                          "default: every address"),
}
# Connector sizes update nested capacity fields rather than a scalar vLLM flag.
SIZES = {"sparkcache_size": "per-Spark SparkCache disk budget (default 32G)"}
CONNECTOR_CHOICES = {"sparkcache_integrity": (("fast", "sha256", "none"),
                     "SparkCache payload check: fast, sha256 or none (default fast)")}
# Settings whose value is an IPv4 address instead of a whole number. Their
# minimum is None; a value must be an address a Spark can listen on.
ADDRESSES = frozenset({"api_bind"})
# The largest accepted value of a whole-number setting that has one.
MAXIMUM = {"api_port": 65535}
# Settings that only the API rank's command takes. The other ranks run
# headless, serve no API and keep the profile's value.
API_RANK = frozenset({"api_bind"})
# TCP ports that SparkRing's own services use on the Sparks, which the API port
# may not take. SSH's port 22 is below the API port's minimum. The ports that
# the profile's command sets for its ranks, such as --master-port, are refused
# as well (reserved_ports).
RESERVED_PORTS = {2222: "the port of SparkRing's administration SSH", 5255: "the port of SparkRing's image relay",
                  29500: "vLLM's default master port"}
# vLLM allocates the KV cache when the model starts. On a Spark, whose GPU and
# CPU share one memory, a KV cache far above the profile's value exhausts that
# memory: the kernel then stops processes and the Spark stops answering SSH
# until it recovers, which also defeats the installer's restoration of the
# previous model (observed with 200 GiB on a profile of 24 GiB). The GLM
# profiles started with a tenth more than their values (11 GiB for 10, 44 GiB
# for 40; performance/records/glm53-flash/installer-memory-20260929.md), so a
# value up to a tenth above the profile's, and at least one unit above it, is
# accepted with a warning, and a larger one is refused.
ABOVE_PROFILE = frozenset({"kv_cache_gib"})
# Declarative experimental profile overrides live in experimental-overrides.json
# rather than hardcoding checkpoint/image constants inline in serving logic.
ROW_OWNED_PREFILL = "row_owned_prefill"
CHAIN_ALL_GATHER = "chain_all_gather"
# Expert parallelism holds each rank's experts whole beside the batch's tokens:
# every rank keeps a copy of the activations, gathers the rows its experts take
# and reduce-scatters the result, so its grouped collectives are all-gathers and
# reduce-scatters (integrations/vllm/libsircl/sircl_ep_b12x.py, which the
# libsircl vLLM plugin installs when SIRCL_B12X_EP_MOE is set). The image's B12X
# weight loader shards this checkpoint for an expert-parallel rank through
# vLLM's expert map and read the same target-model weights in 13.70 s against
# vLLM's own loader's 115.99 s on ring 4-7. Its effect on total startup and on
# the served outputs is unmeasured, so an expert-parallel deployment loads with
# vLLM's own loader and leaves that plugin out until a launch with
# EXPERT_LOADER_EP measures both
# (performance/records/deepseek-v41-flash/row-owned-tp4-ep4-libsircl-20261121.md).
EXPERT_PARALLEL = "expert_parallel"
EXPERT_ALL2ALL = "allgather_reducescatter"
EXPERT_LOADER_EP = False
EP_FAST_LOADER = "ep_fast_loader"
EP_FAST_LOADER_ENV = "SPARKRING_EP_FAST_LOADER"
EXPERT_LOADER_PLUGINS = ("b12x_loader",)
ALLOW_UNVALIDATED_KV_CACHE = "allow_unvalidated_kv_cache"
ALLOW_UNVALIDATED_KV_CACHE_ENV = "SPARKRING_ALLOW_UNVALIDATED_KV_CACHE"
# The libsircl link geometry and Leg-2 decode tuning of the row-owned
# expert-parallel deployment on ring 4-7: a 1 MiB link slot and 1 MiB pieces
# for grouped all-gather, reduce-scatter and all-reduce; a 256 KiB one-shot
# ceiling (eliminating ~290K decode twoshot phases caused by 64 KiB); a 64 KiB
# forwarding chunk; P-core progress thread pinning (CPU 9 on GB10); W4A8 shared
# input quantization across experts; text-only MoE padding skip; and 4 OpenMP
# threads. The 1 MiB link geometry raised cold-prefill medians of seven samples
# by 5.6%, 9.7% and 11.5% at 16K, 64K and 128K tokens, and the Leg-2 decode
# tuning (paired with the plugin's Triton expert-ID remap, router padding skip,
# and EP grouped routing) raised 15-cell coding-matrix throughput by +9.0% on
# Coding Peak (76.0 -> 82.8 tok/s median, 84.2 -> 91.6 max), +7.9% to +11.6% at
# C=2, and +9.3% to +11.9% at C=4 (+13.8% to +15.2% steps/s) while keeping
# prefill at 6.4-6.8 ktok/s and 18.5 GiB KV headroom at 256K
# (performance/records/deepseek-v41-flash/row-owned-tp4-ep4-libsircl-20261121.md).
# A 16,384-token prefill batch on top of it measured 0.8 to 5.1 points higher
# but cost 10 to 17% of decode at one, four and sixteen requests, so the batch
# stays the profile's 8,192.
EXPERT_PARALLEL_LINK = {
    "SIRCL_ONESHOT_MAX_BYTES": "262144",
    "SIRCL_LINK_SLOT_BYTES": "1048576",
    "SIRCL_GATHER_LINK_CHUNK_BYTES": "1048576",
    "SIRCL_REDUCE_LINK_CHUNK_BYTES": "1048576",
    "SIRCL_SCATTER_LINK_CHUNK_BYTES": "1048576",
    "SIRCL_FORWARD_CHUNK_BYTES": "65536",
    "SIRCL_PROGRESS_CPU": "9",
    "B12X_DYNAMIC_W4A8_SHARE_INPUT": "1",
    "VLLM_MOE_SKIP_PADDING": "1",
    "OMP_NUM_THREADS": "4",
}


@functools.lru_cache(maxsize=8)
def _load_experimental_overrides(path_str: str, mtime_ns: int, size: int):
    document = json.loads(Path(path_str).read_text(encoding="utf-8"))
    if document.get("schema") != EXPERIMENTAL_OVERRIDES_SCHEMA or not isinstance(document.get("overrides"), dict):
        raise ValueError(f"Expected {EXPERIMENTAL_OVERRIDES_SCHEMA} in {path_str}")
    return document["overrides"]


def experimental_overrides():
    """Return the declarative map of experimental profile overrides (cached by mtime/size)."""
    if not EXPERIMENTAL_OVERRIDES_PATH.is_file():
        return {}
    stat = EXPERIMENTAL_OVERRIDES_PATH.stat()
    return _load_experimental_overrides(str(EXPERIMENTAL_OVERRIDES_PATH), stat.st_mtime_ns, stat.st_size)


def experimental_override(name):
    """Return the declarative configuration for experimental override ``name``, or None."""
    return experimental_overrides().get(name)


def engine_adapter(engine_name="vllm"):
    """Look up the registered ``EngineAdapter`` for ``engine_name``."""
    from runtime.common import engine_adapter as adapters
    return adapters.get_engine_adapter(engine_name)


def _install_switches():
    switches = dict(SWITCHES)
    for name, entry in experimental_overrides().items():
        var, value = entry["switch_env"]
        switches[name] = (var, value, entry["help"])
        for companion_name, companion in (entry.get("companion_switches") or {}).items():
            c_var, c_value = companion["switch_env"]
            switches[companion_name] = (c_var, c_value, companion["help"])
    switches[EXPERT_PARALLEL] = (
        "SIRCL_B12X_EP_MOE",
        "1",
        "experimental DeepSeek V4.1-Flash-1017 expert parallelism over libsircl's all-gather and "
        "reduce-scatter, with or without --row-owned-prefill",
    )
    switches[EP_FAST_LOADER] = (
        EP_FAST_LOADER_ENV,
        "1",
        "opt in to the image's B12X weight loader with --expert-parallel instead of --load-format auto",
    )
    switches[ALLOW_UNVALIDATED_KV_CACHE] = (
        ALLOW_UNVALIDATED_KV_CACHE_ENV,
        "1",
        "allow --kv-cache-gib more than a tenth above the profile's default with a warning "
        "(host memory-settle headroom checks still apply)",
    )
    return switches


def _env_flag(value):
    return str(value or "").strip().lower() in ("1", "true", "yes", "on")


def _ep_fast_loader_enabled(settings=None, env=None):
    """Whether ``--expert-parallel`` keeps ``b12x_loader`` and the profile's ``--load-format``."""
    if EXPERT_LOADER_EP:
        return True
    if settings and settings.get(EP_FAST_LOADER):
        return True
    if env is not None and EP_FAST_LOADER_ENV in env:
        return _env_flag(env.get(EP_FAST_LOADER_ENV))
    return _env_flag(os.environ.get(EP_FAST_LOADER_ENV))


def _kv_cache_override_enabled(settings=None):
    """Whether ``--kv-cache-gib`` may exceed ``ceiling(profile)`` with a warning."""
    if settings and settings.get(ALLOW_UNVALIDATED_KV_CACHE):
        return True
    return _env_flag(os.environ.get(ALLOW_UNVALIDATED_KV_CACHE_ENV))


def __getattr__(name):
    # Backward-compatible attribute aliases backed by experimental-overrides.json.
    override = experimental_override(ROW_OWNED_PREFILL)
    if override is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mounts = override.get("mounts") or ()
    aliases = {
        "ROW_OWNED_PREFILL_PROFILE": override["profile"],
        "ROW_OWNED_PREFILL_CHECKPOINT": override["checkpoint"],
        "ROW_OWNED_PREFILL_IMAGE": override["image_name"],
        "ROW_OWNED_PREFILL_IMAGE_ID": override["image_id"],
        "ROW_OWNED_PREFILL_CONTEXT": override["max_context_length"],
        "ROW_OWNED_PREFILL_SOURCE": mounts[0]["source"] if len(mounts) > 0 else "",
        "ROW_OWNED_PREFILL_TARGET": mounts[0]["target"] if len(mounts) > 0 else "",
        "ROW_OWNED_SIRCL_SOURCE": mounts[1]["source"] if len(mounts) > 1 else "",
        "ROW_OWNED_SIRCL_TARGET": mounts[1]["target"] if len(mounts) > 1 else "",
    }
    if name in aliases:
        return aliases[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# name: (container environment variable, value, help). save_cpu shortens the
# time vLLM's shared-memory readers poll after a read from one second to 2 ms,
# so between decode steps they sleep until notified instead of keeping CPU
# cores busy; each step then waits for a reader to wake, which cost about 1%
# of decode steps per second with one request and 2% with eight
# (FujitsuPolycom/sparkring#189). Only an image with the shared-memory reader
# window of runtime/images/derive_spin_wait.py reads the variable (NEEDS).
SWITCHES = {
    "sparkcache_debug": ("SPARK_CONTEXT_CACHE_TRACE_REUSE", "1", "detailed SparkCache logs"),
    "save_cpu": ("SPARKRING_SHM_BUSY_LOOP_S", "0.002",
                 "let vLLM's waiting processes sleep between decode steps: less CPU use, about 1 to 2 percent slower decode"),
}
INSTALL_SWITCHES = _install_switches()
# The installer image capability (installer_image.capabilities) that each
# switch needs: on an image without it, the switch's variable would change nothing.
NEEDS = {"save_cpu": "shm_reader_window"}
# name: (vLLM flag, accepted values or None for the model's own, metavar, help)
CHOICES = {
    "reasoning_effort": ("--default-chat-template-kwargs", None, "LEVEL",
                         "how hard the model thinks when a request does not say: one of its levels, "
                         "which sparkring models lists"),
    "thinking": ("--default-chat-template-kwargs", ("off",), "off",
                 "turn the model's thinking off when a request does not turn it on"),
}


def ceiling(profile):
    """The largest accepted value of an ABOVE_PROFILE setting whose profile value is ``profile``."""
    return profile + max(1, profile // 10)


def option(name):
    return "--" + name.replace("_", "-")


def add_arguments(parser, *, install=False):
    group = parser.add_argument_group("serving settings", "replace the profile's value; without a flag the profile's value applies")
    for name, (_, _, _, _, text) in SETTINGS.items():
        if name in ADDRESSES:
            group.add_argument(option(name), dest="serving_" + name, metavar="ADDRESS", help=text)
        else:
            group.add_argument(option(name), dest="serving_" + name, type=int, metavar="N", help=text)
    for name, text in SIZES.items():
        group.add_argument(option(name), dest="serving_" + name, type=sparkcache.parse_size, metavar="SIZE", help=text)
    for name, (values, text) in CONNECTOR_CHOICES.items():
        group.add_argument(option(name), dest="serving_" + name, choices=values, help=text)
    switches = INSTALL_SWITCHES if install else SWITCHES
    for name, (_, _, text) in switches.items():
        group.add_argument(option(name), dest="serving_" + name, action="store_true", default=None, help=text)
    for name, (_, values, metavar, text) in CHOICES.items():
        group.add_argument(option(name), dest="serving_" + name, choices=values, metavar=metavar, help=text)


def from_arguments(args):
    return normalized({name: getattr(args, "serving_" + name, None)
                       for name in (*SETTINGS, *SIZES, *INSTALL_SWITCHES, *CHOICES, *CONNECTOR_CHOICES)})


def profile_defaults(configuration, *, root=None):
    """Validate a serving profile's optional ``serving_defaults`` object against its served checkpoint.

    Only CHOICES keys are allowed. Values cannot be null; reasoning_effort
    and thinking are mutually exclusive. Pass checkpoint_settings' result
    to validate a non-default checkpoint.
    """
    values = configuration.get("serving_defaults", {})
    if not isinstance(values, dict) or not set(values) <= set(CHOICES) or any(v is None for v in values.values()):
        raise ValueError("serving_defaults must be an object of CHOICES settings with non-null values")
    values = normalized(values)
    if values:
        from runtime.common import thinking
        record = (thinking.for_model(configuration["model"], root=root or thinking.ROOT)
                  if configuration.get("image_extension") == "toolchain" else None)
        thinking.arguments(record, values, configuration.get("served_model_name", "profile"))
    return values


def defaults(profile, checkpoint=None, *, root=None):
    """The validated CHOICES defaults of a catalog profile's selected checkpoint."""
    from runtime.common import profiles, toolchain_profiles
    root = root or profiles.ROOT
    source = profiles.read_json(profiles.catalog(root)[profile])["configuration"]
    if source["format"] != "serving-profile":
        return {}
    configuration = profiles.read_json(profiles.local_path(source["path"], root))
    if "serving_defaults" not in configuration:
        return {}
    configuration = toolchain_profiles.checkpoint_settings(configuration, checkpoint)
    return profile_defaults(configuration, root=root)


def effective(profile, settings=None, checkpoint=None, *, root=None):
    """Profile defaults plus explicit settings; either explicit thinking choice replaces both profile choices."""
    explicit = normalized(settings)
    inherited = defaults(profile, checkpoint, root=root)
    if set(explicit) & set(CHOICES):
        inherited = {}
    return {**inherited, **explicit}


def listenable(value):
    """Whether ``value`` is an IPv4 address in dotted form that a Spark can listen on.

    Addresses in 0.0.0.0/8 and multicast or reserved addresses (224.0.0.0 and
    above) are not.
    """
    if not isinstance(value, str):
        return False
    try:
        parsed = ipaddress.IPv4Address(value)
    except ValueError:
        return False
    return str(parsed) == value and 0 < int(parsed) >> 24 < 224


def normalized(values):
    """The named settings, without unset ones.

    Unknown names, whole numbers outside a setting's range and ADDRESSES values
    that are not ``listenable`` are refused.
    """
    result = {}
    for name, value in sorted((values or {}).items()):
        if value is None:
            continue
        if name == "sparkcache_size":
            result[name] = sparkcache.parse_size(value)
            continue
        if name in CONNECTOR_CHOICES:
            if value not in CONNECTOR_CHOICES[name][0]:
                raise ValueError(f"{option(name)} takes " + " or ".join(CONNECTOR_CHOICES[name][0]))
            result[name] = value
            continue
        if name in INSTALL_SWITCHES:
            if value is not True:
                raise ValueError(f"{option(name)} is a switch without a value")
            result[name] = True
            continue
        if name in CHOICES:
            result[name] = choice(name, value)
            continue
        if name not in SETTINGS:
            raise ValueError("Unknown serving setting: " + str(name))
        if name in ADDRESSES:
            if not listenable(value):
                raise ValueError(f"{option(name)} takes one IPv4 address of the Spark that serves the API, such as "
                                 "192.0.2.10; without it the API listens on every address")
            result[name] = value
            continue
        minimum, maximum = SETTINGS[name][3], MAXIMUM.get(name)
        if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
            raise ValueError(f"{option(name)} takes a whole number "
                             + (f"from {minimum} to {maximum}" if maximum is not None else f"of at least {minimum}"))
        result[name] = value
    return result


def check_image(settings, image, capabilities):
    """Refuse a switch that image release ``image``, whose capabilities are ``capabilities``, cannot apply (NEEDS)."""
    for name in sorted(set(settings) & set(NEEDS)):
        if NEEDS[name] not in capabilities:
            raise ValueError(f"{option(name)} needs an image whose vLLM reads {SWITCHES[name][0]}, and "
                             f"{image} does not. Leave out {option(name)} or choose another image.")


_RELEASE_NAME = re.compile(r"[a-z][a-z0-9-]{0,63}")


def _release_lock_for(image):
    """The full checked-in release lock for ``image`` (or ``image`` itself when v3), else None."""
    if not isinstance(image, dict):
        return None
    if image.get("schema") == "sparkring-installer-image/v3":
        return image
    image_id = image.get("image_id")
    if not isinstance(image_id, str):
        return None
    candidates = []
    name = image.get("name")
    if isinstance(name, str) and _RELEASE_NAME.fullmatch(name):
        candidates.append(RELEASES_ROOT / name / "installer-image.json")
    if RELEASES_ROOT.is_dir():
        candidates.extend(sorted(RELEASES_ROOT.glob("*/installer-image.json")))
    seen = set()
    for path in candidates:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and data.get("image_id") == image_id:
            return data
    return None


def _ancestor_image_ids(image):
    """Set of ``image_id`` values of ``image`` and its checked-in derivation ancestors."""
    if not isinstance(image, dict) or not isinstance(image.get("image_id"), str):
        return set()
    ids = {image["image_id"]}
    full = _release_lock_for(image)
    name = (full or image).get("name")
    directory = RELEASES_ROOT / name if isinstance(name, str) and _RELEASE_NAME.fullmatch(name) else None
    if directory is not None and not (directory / "publication.json").is_file():
        directory = None
    depth = 0
    while directory is not None and depth < 64:
        depth += 1
        try:
            derivation = json.loads((directory / "publication.json").read_text(encoding="utf-8"))["derivation"]
            parent, parent_id = derivation["parent_release"], derivation["parent_image_id"]
        except (OSError, ValueError, KeyError, TypeError):
            break
        if (not isinstance(parent, str) or not _RELEASE_NAME.fullmatch(parent)
                or not isinstance(parent_id, str) or parent_id in ids):
            break
        parent_dir = RELEASES_ROOT / parent
        try:
            parent_lock = json.loads((parent_dir / "installer-image.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            break
        if not isinstance(parent_lock, dict) or parent_lock.get("image_id") != parent_id:
            break
        ids.add(parent_id)
        directory = parent_dir
    return ids


def _image_admits_override(image, entry, *, require_libsircl=False):
    """Whether ``image`` satisfies ``entry`` by exact ID, derivation lineage, or v3 image capability."""
    if not isinstance(image, dict) or not image.get("image_id"):
        return False
    target_id = entry["image_id"]
    if image["image_id"] == target_id:
        return True
    full = _release_lock_for(image)
    required_transport = "libsircl" if require_libsircl else entry["transport"]["backend"]
    if full is not None and full.get("schema") == "sparkring-installer-image/v3":
        transports = tuple(full.get("transports") or ())
        if required_transport not in transports:
            return False
        if require_libsircl and not (full.get("libsircl") or {}).get("fail_stop"):
            return False
    if target_id in _ancestor_image_ids(image):
        return True
    if full is None or full.get("schema") != "sparkring-installer-image/v3":
        return False
    required_pins = tuple(entry.get("required_vllm_pins") or ())
    if required_pins:
        pins = tuple((full.get("sircl") or {}).get("vllm_pins") or ())
        if not (set(required_pins) & set(pins)):
            return False
    required_plugins = tuple(entry.get("required_vllm_plugins") or ())
    if required_plugins:
        carried = full.get("vllm_plugins") or {}
        if not all(plugin in carried for plugin in required_plugins):
            return False
    return bool(required_pins or required_plugins)


def _model_admits_override(model, entry):
    allowed_profiles = tuple(entry.get("profiles") or (entry["profile"],))
    return isinstance(model, tuple) and len(model) == 2 and model[0] in allowed_profiles and model[1] == entry["checkpoint"]


def check_experimental_overrides(settings, model, image, transport):
    """Validate any active declarative experimental overrides against model, image, and transport."""
    for name, entry in experimental_overrides().items():
        companions = entry.get("companion_switches") or {}
        if not settings.get(name):
            for companion_name in companions:
                if settings.get(companion_name):
                    raise ValueError(f"{option(companion_name)} requires {option(name)}")
            continue
        flag = option(name)
        if not _model_admits_override(model, entry):
            raise ValueError(f"{flag} requires --profile {entry['profile']} --checkpoint {entry['checkpoint']}")
        require_libsircl = name == ROW_OWNED_PREFILL and bool(settings.get(EXPERT_PARALLEL))
        if not _image_admits_override(image, entry, require_libsircl=require_libsircl):
            raise ValueError(f"{flag} requires --image {entry['image_name']} or a compatible derived image")
        if name == ROW_OWNED_PREFILL and settings.get(EXPERT_PARALLEL):
            # Expert parallelism carries the row-owned MoE output's single reduction
            # on libsircl's all-gather and reduce-scatter; SIRCL's own adapter, and
            # its schedule and tuning table, run only the tensor-parallel experiment.
            if (transport or {}).get("backend") != "libsircl":
                raise ValueError(f"{flag} with {option(EXPERT_PARALLEL)} requires --transport libsircl")
            if settings.get(CHAIN_ALL_GATHER):
                raise ValueError(f"{option(CHAIN_ALL_GATHER)} selects SIRCL's own all-gather schedule, which a libsircl "
                                 f"deployment does not run; leave it out with {option(EXPERT_PARALLEL)}")
        else:
            req_transport = entry["transport"]
            if (not transport or transport.get("backend") != req_transport["backend"]
                    or transport.get("nccl") != req_transport["nccl"]
                    or transport["group"]["name"] != req_transport["group_name"]
                    or transport["group"]["dcp"] != req_transport["dcp"]):
                raise ValueError(f"{flag} requires --transport {req_transport['backend']} --nccl {req_transport['nccl']} "
                                 "on a four-Spark path")
            for companion_name, companion in companions.items():
                if settings.get(companion_name) and companion.get("forbid_tp_tuning_table"):
                    if any("tp" in row["sessions"] for row in transport["tuning"]["tables"]):
                        raise ValueError(f"{option(companion_name)} requires a SIRCL path without a TP tuning table")
        max_ctx = entry["max_context_length"]
        if settings.get("context_length", max_ctx) > max_ctx:
            raise ValueError(f"{flag} supports --context-length up to {max_ctx} tokens")


def check_row_owned_prefill(settings, model, image, transport):
    """Admit declarative experimental overrides (backward-compatible alias for ``check_experimental_overrides``)."""
    check_experimental_overrides(settings, model, image, transport)


def check_expert_parallel(settings, model, image, transport):
    """Admit the expert-parallel MoE build for a capable image, model and transport."""
    if settings.get(EP_FAST_LOADER) and not settings.get(EXPERT_PARALLEL):
        raise ValueError(f"{option(EP_FAST_LOADER)} requires {option(EXPERT_PARALLEL)}")
    if not settings.get(EXPERT_PARALLEL):
        return
    flag = option(EXPERT_PARALLEL)
    override = experimental_override(ROW_OWNED_PREFILL)
    if override is None:
        raise ValueError(f"{flag} requires {ROW_OWNED_PREFILL} experimental override metadata")
    if not _model_admits_override(model, override):
        raise ValueError(f"{flag} requires --profile {override['profile']} "
                         f"--checkpoint {override['checkpoint']}")
    if not _image_admits_override(image, override, require_libsircl=True):
        raise ValueError(f"{flag} requires --image {override['image_name']} or a compatible derived image")
    if (transport or {}).get("backend") != "libsircl":
        raise ValueError(f"{flag} requires --transport libsircl: the expert-parallel MoE build runs in libsircl's "
                         "vLLM plugin, and its all-gather and reduce-scatter carry the grouped collectives")
    if settings.get(CHAIN_ALL_GATHER):
        raise ValueError(f"{option(CHAIN_ALL_GATHER)} selects SIRCL's own all-gather schedule, which a libsircl "
                         f"deployment does not run; leave it out with {flag}")


def choice(name, value):
    """A CHOICES value as the deployment records it: a lowercase word, or a whole number of at least 1.

    A word of digits is the number. The model's own values are checked when
    the setting is applied (thinking.arguments).
    """
    values = CHOICES[name][1]
    if isinstance(value, str) and value.isascii() and value.isdigit() and values is None:
        value = int(value)
    if values is not None and value not in values:
        raise ValueError(f"{option(name)} takes " + " or ".join(values))
    if not (isinstance(value, str) and re.fullmatch(r"[a-z]+", value) or type(value) is int and value >= 1):
        raise ValueError(f"{option(name)} takes a level name, such as low, or a whole number of at least 1")
    return value


def _position(command, flag):
    positions = [index for index, item in enumerate(command) if item == flag]
    if len(positions) != 1 or positions[0] + 1 >= len(command):
        return None
    return positions[0] + 1


def profile_value(command, name):
    """The value a command gives setting ``name``, in the setting's unit, or None when the command sets none."""
    if name == "sparkcache_size":
        return sparkcache.budget(command)
    flag, key, scale, _, _ = SETTINGS[name]
    position = _position(command, flag)
    if position is None:
        return None
    if name in ADDRESSES:
        return command[position]
    if key is None:
        return int(command[position]) // scale
    limits = json.loads(command[position])
    return limits.get(key) if isinstance(limits, dict) else None


def reserved_ports(command):
    """``[(port, reason)]`` of the ports ``api_port`` may not take: RESERVED_PORTS, then the command's other ports.

    The command's other ports are the values of its flags named ``--*-port``
    other than ``--port``, such as ``--master-port``, in command order.
    """
    found = sorted(RESERVED_PORTS.items())
    for index, item in enumerate(command[:-1]):
        if item != "--port" and re.fullmatch(r"--[a-z][a-z-]*-port", item) and str(command[index + 1]).isdigit():
            found.append((int(command[index + 1]), f"the profile's {item}"))
    return found


def apply(command, settings, *, model=None, api=True):
    """``command`` with each setting's value in place of the profile's value for its vLLM flag.

    ``model`` is ``(profile, checkpoint)``, which CHOICES settings require
    (chat_defaults). ``api`` is false for a rank other than the API rank: its
    command keeps the profile's value of every API_RANK setting. ``api_port``
    is refused when it is one of the command's ``reserved_ports``.
    """
    command = list(command)
    for name in sorted(set(settings) & sparkcache.SETTINGS):
        if sparkcache.connector(command) is None:
            raise ValueError(f"{option(name)} requires a SparkCache profile")
    for name in sorted(set(settings) - set(INSTALL_SWITCHES) - set(CHOICES)):
        if name == "sparkcache_size":
            command = sparkcache.apply(command, settings[name])
            continue
        if name == "sparkcache_integrity":
            command = sparkcache.apply_integrity(command, settings[name])
            continue
        if name in API_RANK and not api:
            continue
        flag, key, scale, _, _ = SETTINGS[name]
        if name == "api_port":
            for port, reason in reserved_ports(command):
                if settings[name] == port:
                    raise ValueError(f"{option(name)} {port} is {reason}. Choose another port.")
        positions = [index for index, item in enumerate(command) if item == flag]
        if len(positions) > 1 or (len(positions) == 1 and positions[0] + 1 >= len(command)):
            raise ValueError(f"{option(name)} cannot update malformed {flag} in this profile")
        position = positions[0] + 1 if positions else None
        if name in ADDRESSES:
            if position is None:
                command += [flag, settings[name]]
            else:
                command[position] = settings[name]
            continue
        if key is None:
            if position is None:
                command += [flag, str(settings[name] * scale)]
            else:
                profile = int(command[position]) // scale
                if (name in ABOVE_PROFILE and settings[name] > ceiling(profile)
                        and not _kv_cache_override_enabled(settings)):
                    raise ValueError(
                        f"{option(name)} {settings[name]} is more than {ceiling(profile)}, a tenth above the profile's "
                        f"{profile}. A larger value can exhaust a Spark's memory while the model starts."
                    )
                command[position] = str(settings[name] * scale)
            continue
        if position is None:
            command += [flag, json.dumps({key: settings[name]}, separators=(",", ":"))]
            continue
        limits = json.loads(command[position])
        if not isinstance(limits, dict):
            raise ValueError(f"The profile's {flag} must be a JSON object")
        limits[key] = settings[name]
        command[position] = json.dumps(limits, separators=(",", ":"))
    return chat_defaults(command, settings, model)


def chat_defaults(command, settings, model):
    """``command`` with the CHOICES settings' chat template arguments in vLLM's --default-chat-template-kwargs.

    ``model`` is ``(profile, checkpoint)``: the profile ID and its checkpoint
    name, or None for the default checkpoint. thinking.arguments gives the
    model's keys and refuses a value or setting the model does not accept. The
    arguments go on the API rank's command, which has no --headless, as a JSON
    object with sorted keys; a command that already sets the flag keeps its
    other keys. Without CHOICES settings the command is unchanged.
    """
    chosen = {name: settings[name] for name in CHOICES if name in settings}
    if not chosen:
        return tuple(command)
    from runtime.common import thinking
    if model is None:
        raise ValueError(" and ".join(option(name) for name in sorted(chosen)) + " apply only with the profile and checkpoint")
    profile, checkpoint = model
    record = thinking.of(profile, checkpoint)
    return template_defaults(command, record, chosen, profile)


def template_defaults(command, record, chosen, profile):
    """Apply validated thinking choices to the API command, preserving unrelated template arguments."""
    from runtime.common import thinking
    if not chosen:
        return tuple(command)
    values = thinking.arguments(record, chosen, profile)
    command = list(command)
    if "--headless" in command:
        return tuple(command)
    flag = CHOICES[next(iter(chosen))][0]
    position = _position(command, flag)
    if position is None:
        command += [flag, "{}"]
        position = len(command) - 1
    defaults = json.loads(command[position])
    if not isinstance(defaults, dict):
        raise ValueError(f"The profile's {flag} must be a JSON object")
    # An explicit off choice must not leave a profile's effort argument on,
    # and an explicit effort must not keep the profile's off switch.
    for key in (record["effort"], *(record["off"] or {})):
        defaults.pop(key, None)
    defaults.update(values)
    command[position] = json.dumps(defaults, sort_keys=True, separators=(",", ":"))
    return tuple(command)


def container(spec, settings, *, rank, model=None, source_root=None):
    """Rank ``rank``'s container specification ``spec`` with the settings applied.

    Each setting replaces its vLLM flag's value in the command (``apply``; only
    the API rank, rank 0, takes the API_RANK settings), and each switch sets
    its container variable (``environment``). The API rank's health check asks
    the API at 127.0.0.1 on the profile's port; with ``api_port`` or
    ``api_bind`` it asks at the bound address and the deployment's port, where
    the API then listens. ``model`` is ``(profile, checkpoint)``, which CHOICES
    settings require. Without settings ``spec`` is returned unchanged.
    SparkCache debug logging and DeepSeek row-owned prefill mount their assets
    from the retained deployment checkout at ``source_root`` on each host.
    Expert parallelism names the grouped all-to-all backend and, while the
    image's B12X loader's total startup is unmeasured, loads with vLLM's loader
    and leaves that plugin out (``_expert_parallel_arguments``); with
    ``row_owned_prefill`` it also sets the link geometry measured on that
    deployment (``EXPERT_PARALLEL_LINK``).
    """
    if not settings:
        return spec
    health = spec.health_command
    if health and {"api_port", "api_bind"} & set(settings):
        port = profile_value(spec.command, "api_port")
        before = f"//127.0.0.1:{port}/"
        after = f"//{settings.get('api_bind', '127.0.0.1')}:{settings.get('api_port', port)}/"
        if port is None or not any(before in part for part in health):
            raise ValueError("--api-port and --api-bind do not apply to this profile: its health check does not "
                             "ask the API at 127.0.0.1 on its --port")
        health = tuple(part.replace(before, after) for part in health)
    command = apply(spec.command, settings, model=model, api=rank == 0)
    mounts = spec.mounts
    env = {**spec.environment, **environment(settings)}
    if settings.get("sparkcache_debug"):
        if source_root is None:
            raise ValueError("SparkCache debug logging requires the deployment source directory")
        mounts = (*mounts, Bind(str(PurePosixPath(source_root) / sparkcache.DEBUG_SOURCE), sparkcache.DEBUG_TARGET, True))
    if settings.get(EXPERT_PARALLEL):
        fast_loader = _ep_fast_loader_enabled(settings, env)
        command = _expert_parallel_arguments(command, fast_loader=fast_loader)
        if not fast_loader:
            # Without --ep-fast-loader / SPARKRING_EP_FAST_LOADER=1, expert
            # parallelism leaves the image's B12X loader plugin out.
            names = [name for name in (env.get("VLLM_PLUGINS") or "").split(",")
                     if name and name not in EXPERT_LOADER_PLUGINS]
            if names:
                env["VLLM_PLUGINS"] = ",".join(names)
            else:
                env.pop("VLLM_PLUGINS", None)
    for name, entry in experimental_overrides().items():
        if not settings.get(name):
            continue
        if source_root is None:
            raise ValueError(f"{option(name)} requires the deployment source directory")
        command = _apply_experimental_arguments(command, entry)
        plugin = entry.get("plugin")
        if plugin:
            plugins = env.get("VLLM_PLUGINS")
            env["VLLM_PLUGINS"] = ",".join(filter(None, (plugins, plugin)))
        pythonpath_prefix = entry.get("pythonpath_prefix")
        if pythonpath_prefix:
            python_path = env.get("PYTHONPATH", "/opt/sparkring/toolchain/python:/opt/sparkring/addons/python")
            env["PYTHONPATH"] = f"{pythonpath_prefix}:{python_path}"
        source = PurePosixPath(source_root)
        extra_mounts = tuple(
            Bind(str(source / mount["source"]), mount["target"], bool(mount.get("read_only", True)))
            for mount in (entry.get("mounts") or ())
        )
        mounts = (*mounts, *extra_mounts)
    return dataclasses.replace(spec, command=command, mounts=mounts,
                               environment=env, health_command=health)


def _expert_parallel_arguments(command, *, fast_loader=None):
    """Expert parallelism at the tensor width, on the grouped all-gather and reduce-scatter."""
    command = list(command)
    if fast_loader is None:
        fast_loader = _ep_fast_loader_enabled()
    if not fast_loader:
        # vLLM's own loader stays in place unless the operator opts into the
        # image's B12X loader via --ep-fast-loader or SPARKRING_EP_FAST_LOADER=1.
        position = _position(command, "--load-format")
        if position is None:
            raise ValueError(f"{option(EXPERT_PARALLEL)} requires a profile that loads the image's B12X weights")
        command[position] = "auto"
    if "--enable-expert-parallel" not in command:
        command.append("--enable-expert-parallel")
    if _position(command, "--all2all-backend") is None:
        # The grouped all-gather and reduce-scatter that libsircl carries, and the
        # only all-to-all the row-owned MoE deferral admits: it runs no all-to-all
        # kernels (integrations/vllm/ds41_row_shard). A version's own default is
        # not recorded here, so the backend is always named.
        command += ["--all2all-backend", EXPERT_ALL2ALL]
    return tuple(command)


def _apply_experimental_arguments(command, entry):
    """Apply declarative JSON flag overrides, context ceiling, and extra args from ``entry``."""
    command = list(command)
    for flag, overrides in (entry.get("json_flag_overrides") or {}).items():
        index = command.index(flag) + 1
        config = json.loads(command[index])
        config.update(overrides)
        command[index] = json.dumps(config, separators=(",", ":"))
    max_ctx = entry.get("max_context_length")
    if max_ctx is not None and "--max-model-len" in command:
        context = command.index("--max-model-len") + 1
        command[context] = str(min(int(command[context]), max_ctx))
    for arg in (entry.get("extra_args") or ()):
        if arg not in command:
            command.append(arg)
    return tuple(command)


def environment(settings):
    """Container environment variables that the named switches set."""
    result = {INSTALL_SWITCHES[name][0]: INSTALL_SWITCHES[name][1]
              for name in sorted(set(settings) & set(INSTALL_SWITCHES))}
    if settings.get("sparkcache_debug"):
        result["VLLM_LOGGING_CONFIG_PATH"] = sparkcache.DEBUG_TARGET
    for name, entry in experimental_overrides().items():
        if settings.get(name):
            result.update(entry.get("extra_env") or {})
    if settings.get(EXPERT_PARALLEL) and settings.get(ROW_OWNED_PREFILL):
        # The link geometry was measured on this pairing only; expert
        # parallelism alone keeps libsircl's defaults until a run measures it.
        result.update(EXPERT_PARALLEL_LINK)
    return result


def label(name, value):
    """A setting as its command-line form: ``--max-images 8``, or ``--save-cpu`` for a switch."""
    return option(name) if name in INSTALL_SWITCHES else f"{option(name)} {value}"


def describe(settings, command, *, model=None):
    """Lines for serving settings; SparkCache settings have their own status lines."""
    lines = []
    for name, value in sorted(settings.items()):
        if name in sparkcache.SETTINGS:
            continue
        if name in CHOICES:
            lines.append(label(name, value))
            continue
        before = "off" if name in INSTALL_SWITCHES else profile_value(command, name)
        lines.append(f"{label(name, value)} (profile: {'unset' if before is None else before})")
    return lines


def model_default(name, model):
    """What a model does without CHOICES setting ``name``: its default level, or its thinking default."""
    from runtime.common import thinking
    record = thinking.of(*model) if model is not None else None
    if record is None:
        return "not recorded"
    if name == "reasoning_effort":
        return record["level"] or "no levels"
    return record["default"]


def warnings(settings, command):
    """One line per ABOVE_PROFILE setting whose value exceeds the profile's in ``command``."""
    lines = []
    for name in sorted(ABOVE_PROFILE & set(settings)):
        profile = profile_value(command, name)
        if profile is None:
            lines.append(f"{option(name)} {settings[name]} sets {SETTINGS[name][0]} on a profile without a default "
                         "KV-cache limit. This value has not been validated as stable.")
        elif settings[name] > ceiling(profile):
            lines.append(f"{option(name)} {settings[name]} exceeds the +10% ceiling ({ceiling(profile)} GiB) above "
                         f"the profile's {profile} GiB, leaving each Spark {settings[name] - profile} GiB less for "
                         "images and long requests. This value has not been validated as stable; host memory-settle "
                         "headroom checks still apply.")
        elif settings[name] > profile:
            lines.append(f"{option(name)} {settings[name]} is above the profile's {profile} GiB, leaving each Spark "
                         f"{settings[name] - profile} GiB less for images and long requests. "
                         "This value has not been validated as stable.")
    return lines
