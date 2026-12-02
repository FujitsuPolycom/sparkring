"""A stock ARM64 vLLM or SGLang image with libsircl as its NCCL: the preflight and each rank's container.

``sparkring install --image REF --transport libsircl --plan`` (the host flow
is ``runtime/host/stock_install.py``) plans a deployment of an unmodified
vLLM or SGLang image, such as one of the community images built from
``eugr/spark-vllm-docker`` or an ARM64 SGLang image, with libsircl in place
of NCCL for both PyNccl and torch's ProcessGroupNCCL. The image is not an
installer image: it carries no SparkRing receipts, and SparkRing does not
pin or pull it. Status: research-only. docs/architecture/libsircl.md
describes the option.

libsircl comes from the host: a build of the committed source
(``libsircl_layer.py host-library``) at ``libsircl.host_library_path``,
mounted read-only at the path the image layer uses. ``preflight`` refuses,
naming each reason, unless the image's facts (``stock_image_probe.probe``,
read in a network-less, read-only container of the image with the GPUs and
the library mounted) show:

- an ``arm64`` image whose interpreter runs on ``aarch64``;
- a glibc at least as new as the newest ``GLIBC_x.y`` version the library
  needs, and a library that loads there, reports NCCL API level 22705,
  identifies itself as libsircl and has the fail-stop mode;
- a CUDA driver API of 13000 or later, and GPUs whose compute capability the
  kernel packs carry (``sm_120``, ``sm_121``);
- one serving runtime — either vLLM (reading ``VLLM_NCCL_SO_PATH``) or
  SGLang (reading ``SGLANG_NCCL_SO_PATH``) — whose PyNccl binds only
  functions the library exports and that libsircl implements
  (``tests/api_manifest.json``; for vLLM, ``ncclCommSuspend`` and
  ``ncclCommResume`` are refused through ``--enable-sleep-mode`` instead),
  and whose CLI takes the multi-node options;
- a torch whose ``libtorch_cuda.so`` needs ``libnccl.so.2``, so that
  ``LD_PRELOAD`` points its ProcessGroupNCCL at libsircl;
- runtime arguments that set none of the options the plan owns and pass the
  runtime's libsircl refusals.

``binding_problems`` then checks a second probe, run with the planned
``VLLM_NCCL_SO_PATH`` or ``SGLANG_NCCL_SO_PATH``, ``LD_PRELOAD`` and
read-only shadow mounts of libsircl over the image's ``libnccl.so.2`` files:
PyNccl's load, ``libtorch_cuda.so`` and the process's global scope must
resolve ``ncclGetVersion`` in libsircl, ``libtorch_cuda.so``'s runtime
``ncclGetVersion`` must report libsircl's API level 22705 (not compile-time
``torch.cuda.nccl.version()``), and libsircl must be the only mapped file
with the SONAME ``libnccl.so.2``.
"""
from dataclasses import dataclass
import json
import os
from pathlib import Path, PurePosixPath
import re

from runtime.common import libsircl, parallel_groups, stock_image_probe

ROOT = Path(__file__).resolve().parents[2]
TREE = ROOT / "spark_transport" / "libsircl"
API_MANIFEST = TREE / "tests" / "api_manifest.json"
PROBE_SOURCE = Path(stock_image_probe.__file__).read_text(encoding="utf-8")
SCHEMA = "sparkring-stock-plan/v1"
REQUIRED_DRIVER_API = 13000
# Functions every vLLM PyNccl communicator calls; libsircl must implement each of them.
CORE_FUNCTIONS = ("ncclGetErrorString", "ncclGetVersion", "ncclGetUniqueId", "ncclCommInitRank", "ncclAllReduce",
                  "ncclAllGather", "ncclReduceScatter", "ncclReduce", "ncclBroadcast", "ncclGroupStart",
                  "ncclGroupEnd", "ncclCommDestroy", "ncclCommAbort")
# Functions SGLang's PyNccl communicator calls; libsircl must implement each of them.
SGLANG_CORE_FUNCTIONS = ("ncclGetErrorString", "ncclGetVersion", "ncclGetUniqueId", "ncclCommInitRank",
                         "ncclCommInitRankConfig", "ncclAllReduce", "ncclAllGather", "ncclReduceScatter",
                         "ncclReduce", "ncclBroadcast", "ncclGroupStart", "ncclGroupEnd", "ncclCommDestroy")
# Functions vLLM's PyNccl calls only in a mode the plan refuses by its own rule: sleep mode (capability_problems).
CONDITIONAL_FUNCTIONS = ("ncclCommSuspend", "ncclCommResume")
# Options the plan sets on every rank's command; user arguments after -- may not set them.
OWNED_ARGUMENTS = ("--model", "--tensor-parallel-size", "-tp", "--nnodes", "--node-rank", "--master-addr",
                   "--master-port", "--headless", "--host", "--port", "--distributed-executor-backend",
                   libsircl.CUSTOM_ALL_REDUCE_OFF)
SGLANG_OWNED_ARGUMENTS = ("--model-path", "--tp-size", "--tensor-parallel-size", "--tp", "--nnodes", "--node-rank",
                          "--dist-init-addr", "--host", "--port", libsircl.CUSTOM_ALL_REDUCE_OFF)
SGLANG_REFUSED_FLAGS = ("--disaggregation-mode", "--enable-memory-saver", "--enable-symm-mem",
                        "--enable-torch-symm-mem", "--enable-mscclpp", "--enable-flashinfer-allreduce-fusion",
                        "--flashinfer-allreduce-fusion-backend")
# Parallelism flags parsed by SGLang's launch_server and validated via parallel_groups.
# Expert parallelism aliases _TP when --ep-size equals the derived --tp-size; narrower widths
# dividing --tp-size run over ConnectX relays on full rings (with --moe-a2a-backend none) and
# remain refused under --ring-only whenever their strided/open-arc subgroups fail ring closure.
SGLANG_EP_FLAGS = ("--ep-size", "--expert-parallel-size", "--ep")
SGLANG_PP_FLAGS = ("--pp-size", "--pipeline-parallel-size", "--pp")
SGLANG_DP_FLAGS = ("--dp-size", "--data-parallel-size", "--dp")
# The MoE dispatch backends supported on libsircl stock SGLang plans:
# - ``none`` (default): SGLang's own PyNccl all-gatherv and reduce_scatterv, grouped broadcasts and reductions.
# - ``sircl`` (explicit opt-in): SparkRing's ``libsircl_ep.so`` GPU-driven dynamic/static MoE all-to-all adapter
#   (``integrations/sglang/libsircl_ep``) over libsircl P2P channels (requires 3..8 EP ranks).
# Every other backend dispatches through DeepEP's NVSHMEM, NIXL, Mooncake, MORI or FlashInfer symmetric memory.
SGLANG_SIRCL_EP_BACKEND = "sircl"
SGLANG_MOE_A2A_BACKENDS = ("none", SGLANG_SIRCL_EP_BACKEND)
SGLANG_MOE_A2A_FLAGS = ("--moe-a2a-backend", "--speculative-moe-a2a-backend")
SGLANG_EP_MIN_WORLD = 3
SGLANG_EP_MAX_WORLD = 8
SGLANG_EP_ADAPTER_SOURCE = "/usr/lib/sparkring/integrations/sglang/libsircl_ep"
SGLANG_EP_ADAPTER_SOURCE_ENV = "SPARKRING_SGLANG_EP_ADAPTER_SOURCE"
SGLANG_EP_ADAPTER_TARGET = "/opt/sparkring/integrations/sglang/libsircl_ep"
SGLANG_EP_PYTHONPATH = "/opt/sparkring/integrations/sglang"
SGLANG_EP_BOOTSTRAP_PYTHONPATH = "/opt/sparkring/integrations/sglang/libsircl_ep/bootstrap"
SGLANG_OFF_TEXT = "SGLang's custom all-reduce, so PyNccl carries the device collectives"
# Load formats whose loader uses io_uring, which SparkRing's loader seccomp policy admits.
IO_URING_FORMATS = ("fastsafetensors", "instanttensor")
MODEL_TARGET = "/model"
API_PORT = 8000
MASTER_PORT = 29511
# Fallback RoCE GID index used only when neither explicit argument, site rank config,
# nor SIRCL_GID_INDEX environment override supplies a GID index.
DEFAULT_GID_INDEX = 3
RECEIPTS = "receipts"


@dataclass(frozen=True)
class SglangParallelPlan:
    """Planned SGLang parallelism widths and ring/process-group verification from ``parallel_groups``."""
    world_size: int
    tp: int
    pp: int = 1
    dp: int = 1
    ep: int = 1
    moe_dp: int = 1
    attn_cp: int = 1
    enable_dp_attention: bool = False
    enable_dp_lm_head: bool = False
    groups: tuple[parallel_groups.Group, ...] = ()
    ring_problems: tuple[str, ...] = ()
    ring_assignment: dict[int, int] | None = None
    sircl_ep: bool = False

    @property
    def needs_p2p_channels(self) -> bool:
        """Whether SGLang requires ``LIBSIRCL_P2P_CHANNELS=on`` and P2P window reservations.

        Two-rank pipeline groups (``pp == 2``) carry point-to-point natively in ``libsircl``;
        pipeline depths of three or more stages (``pp > 2``) and opt-in ``--moe-a2a-backend sircl``
        (``libsircl_ep.so``) require P2P channels and relayed P2P window reservations.
        """
        return self.pp > 2 or self.sircl_ep


class StockImageError(libsircl.LibsirclError):
    """A stock image cannot run with libsircl, or an input of its plan is malformed."""


def _require(condition, text):
    if not condition:
        raise StockImageError(text)


def is_reference(text):
    """Whether ``--image`` names an image by registry reference or local image ID, not an installer release."""
    return isinstance(text, str) and ("/" in text or ":" in text)


def framework(facts):
    """The serving runtime detected by the probe: ``"vllm"``, ``"sglang"``, ``"both"`` or None."""
    has_vllm = bool((facts or {}).get("vllm"))
    has_sglang = bool((facts or {}).get("sglang"))
    if has_vllm and has_sglang:
        return "both"
    if has_vllm:
        return "vllm"
    if has_sglang:
        return "sglang"
    return None


def nccl_so_path_variable(facts=None, *, engine=None):
    """The environment variable the detected runtime's PyNccl reads for its NCCL library path, or None for generic."""
    if engine is not None:
        from runtime.common import engine_adapter
        return engine_adapter.get_engine_adapter(engine).nccl_so_path_var
    return "SGLANG_NCCL_SO_PATH" if framework(facts) == "sglang" else "VLLM_NCCL_SO_PATH"


def api_manifest(path=API_MANIFEST):
    """``{function: implemented}`` of libsircl's API manifest."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    return {row["name"]: bool(row["implemented"]) for row in document["functions"]}


def architectures(tree=TREE):
    return libsircl.pack_architectures((Path(tree) / "Makefile").read_text(encoding="utf-8"))


def library_target(version):
    """Where a container sees the host library: the path the image layer installs it at."""
    return libsircl.library_path(version)


def ep_library_target(version):
    """Where a container sees the companion ``libsircl_ep.so`` library."""
    return str(PurePosixPath(library_target(version)).with_name(f"libsircl_ep.so.{version}"))


def ep_host_library_path(host_library, version):
    """Sibling host path of the companion ``libsircl_ep.so`` beside ``host_library``."""
    return str(PurePosixPath(host_library).with_name(f"libsircl_ep.so.{version}"))


def ep_adapter_source(source=None, *, env=None):
    """Host path of the ``libsircl_ep`` SGLang adapter mounted into each rank container.

    Defaults to the standard Linux ``.deb`` install path
    ``/usr/lib/sparkring/integrations/sglang/libsircl_ep`` so cross-host planning (including
    from Windows or a development checkout on Node A) never embeds a local drive or checkout
    path into generated ``ContainerSpec`` mounts. Override via ``source`` or
    ``SPARKRING_SGLANG_EP_ADAPTER_SOURCE`` when deploying from a custom host path.
    """
    if source:
        return str(source)
    source_env = os.environ if env is None else env
    override = str(source_env.get(SGLANG_EP_ADAPTER_SOURCE_ENV, "")).strip()
    return override or SGLANG_EP_ADAPTER_SOURCE


def nccl_shadow_paths(facts, version):
    """Image ``libnccl.so.2`` real paths to shadow with read-only bind mounts of libsircl.

    PyTorch wheels and some base images ``dlopen`` their bundled ``libnccl.so.2``
    by absolute path (such as ``torch._preload_cuda_deps``), which bypasses
    ``LD_PRELOAD`` SONAME matching. Binding the same host libsircl file over
    each discovered path gives both paths the same inode, so glibc reuses the
    preloaded libsircl and never maps the image's NCCL.
    """
    target = library_target(version)
    torch = (facts or {}).get("torch") or {}
    seen, result = set(), []
    for path in torch.get("nccl_libraries") or ():
        if not isinstance(path, str) or not path.startswith("/") or path == target or path in seen:
            continue
        seen.add(path)
        result.append(path)
    return tuple(result)


def probe_command(reference, host_library, version, *, environment=None, binding=False, shadow_paths=()):
    """``docker run`` of the probe in a network-less, read-only container of ``reference``; the program is stdin."""
    target = library_target(version)
    command = ["sudo", "-n", "docker", "run", "--rm", "-i", "--pull", "never", "--network", "none", "--read-only",
               "--tmpfs", "/tmp", "--gpus", "all",
               "--mount", f"type=bind,src={host_library},dst={target},readonly"]
    for path in shadow_paths:
        command += ["--mount", f"type=bind,src={host_library},dst={path},readonly"]
    for key, value in sorted((environment or {}).items()):
        command += ["--env", f"{key}={value}"]
    command += ["--entrypoint", "python3", reference, "-I", "-", target]
    return command + (["--binding"] if binding else [])


def parse(text):
    lines = [line[len(stock_image_probe.MARK):] for line in text.splitlines()
             if line.startswith(stock_image_probe.MARK)]
    _require(len(lines) == 1, "the stock-image probe printed no record")
    return json.loads(lines[0])


def _version(text):
    return tuple(int(part) for part in re.findall(r"[0-9]+", text or ""))


def image_environment(image):
    """``{name: value}`` of a ``docker image inspect`` record's ``Config.Env``."""
    return dict(item.partition("=")[::2] for item in (image.get("Config") or {}).get("Env") or [])


def preloads(image, version):
    """``LD_PRELOAD``: libsircl first, then the image's own entries except other NCCL libraries."""
    own = [item for item in re.split(r"[:\s]+", image_environment(image).get("LD_PRELOAD", "")) if item]
    return ":".join([library_target(version), *(item for item in own if "libnccl.so" not in PurePosixPath(item).name)])


def owned_arguments(arguments, runtime="vllm"):
    flags = SGLANG_OWNED_ARGUMENTS if runtime == "sglang" else OWNED_ARGUMENTS
    return sorted({flag for flag in flags for item in arguments if item == flag or item.startswith(flag + "=")})


def _has_flag(arguments, *flags):
    return any(item == flag or item.startswith(flag + "=") for flag in flags for item in arguments)


def resolve_gid_index(*, gid_index=None, gid=None, row=None, env=None):
    """Resolve ``SIRCL_GID_INDEX`` from explicit args, site rank config, env override, or documented fallback.

    Precedence:
    1. Explicit ``gid_index`` argument.
    2. Explicit ``gid`` argument (legacy alias; must agree if both are given).
    3. Site rank row ``row["gid_index"]`` or ``row["gid"]``.
    4. Process environment variable ``SIRCL_GID_INDEX``.
    5. Documented fallback ``DEFAULT_GID_INDEX`` (3).
    """
    if gid_index is not None and gid is not None and str(gid_index) != str(gid):
        raise StockImageError(f"conflicting GID index values: gid_index={gid_index!r}, gid={gid!r}")
    value = gid_index if gid_index is not None else gid
    if value is None and isinstance(row, dict):
        value = row.get("gid_index") if row.get("gid_index") is not None else row.get("gid")
    if value is None:
        source_env = os.environ if env is None else env
        raw_env = source_env.get("SIRCL_GID_INDEX")
        if raw_env is not None and str(raw_env).strip() != "":
            value = str(raw_env).strip()
    if value is None:
        value = DEFAULT_GID_INDEX
    if isinstance(value, bool):
        raise StockImageError(f"SIRCL_GID_INDEX must be an integer from 0 to 255, got {value!r}")
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        raise StockImageError(f"SIRCL_GID_INDEX must be an integer from 0 to 255, got {value!r}") from None
    _require(0 <= parsed <= 255, f"SIRCL_GID_INDEX must be an integer from 0 to 255, got {parsed}")
    return parsed


def _parse_sglang_widths(arguments):
    """Parse SGLang parallelism widths from CLI arguments; returns ``(widths_dict, parse_problems)``."""
    problems = []
    values = {}
    specs = (
        ("pp", SGLANG_PP_FLAGS),
        ("dp", SGLANG_DP_FLAGS),
        ("ep", SGLANG_EP_FLAGS),
        ("moe_dp", ("--moe-dp-size",)),
        ("attn_cp", ("--attn-cp-size",)),
    )
    for key, flags in specs:
        try:
            count = libsircl._count(arguments, *flags)
        except libsircl.LibsirclError as error:
            problems.append(str(error))
            values[key] = 1
            continue
        if count < 1:
            problems.append(f"{flags[0]} must be a positive integer, got {count}")
            values[key] = 1
            continue
        values[key] = count
    values["enable_dp_attention"] = _has_flag(arguments, "--enable-dp-attention")
    values["enable_dp_lm_head"] = _has_flag(arguments, "--enable-dp-lm-head")
    return values, problems


def sglang_uses_sircl_ep(arguments=None, environment=None):
    """Whether SGLang arguments or environment explicitly opt into the SIRCL-EP MoE-A2A adapter."""
    args = arguments or ()
    for flag in SGLANG_MOE_A2A_FLAGS:
        if libsircl.argument(args, flag) == SGLANG_SIRCL_EP_BACKEND:
            return True
    if environment:
        raw = str(environment.get("SIRCL_EP_ALL2ALL", "")).strip().lower()
        if raw in ("1", "true", "on", "yes"):
            return True
    return False


def sglang_rewrite_sircl_ep_arguments(arguments):
    """Rewrite opt-in ``--moe-a2a-backend sircl`` to ``none`` for unmodified stock SGLang CLI parsing.

    Unmodified stock SGLang images validate ``--moe-a2a-backend`` against their built-in choices
    (which include ``none`` but not ``sircl``). Translating ``sircl`` -> ``none`` on the CLI lets
    stock SGLang start its standard PyNccl EP path while ``SIRCL_EP_ALL2ALL=1`` and ``PYTHONPATH``
    activate ``integrations/sglang/libsircl_ep``. Arguments without ``sircl`` are returned verbatim.
    """
    rewritten = []
    items = list(arguments)
    index = 0
    while index < len(items):
        token = items[index]
        matched_eq = False
        for flag in SGLANG_MOE_A2A_FLAGS:
            if token == f"{flag}={SGLANG_SIRCL_EP_BACKEND}":
                rewritten.append(f"{flag}=none")
                matched_eq = True
                break
        if matched_eq:
            index += 1
            continue
        if token in SGLANG_MOE_A2A_FLAGS and index + 1 < len(items) and items[index + 1] == SGLANG_SIRCL_EP_BACKEND:
            rewritten.extend([token, "none"])
            index += 2
            continue
        rewritten.append(token)
        index += 1
    return rewritten


def sglang_needs_p2p_channels(arguments):
    """Whether SGLang arguments need ``LIBSIRCL_P2P_CHANNELS=on`` and P2P windows (``pp > 2`` or ``sircl`` EP)."""
    widths, parse_problems = _parse_sglang_widths(arguments)
    return not parse_problems and (widths["pp"] > 2 or sglang_uses_sircl_ep(arguments))


def sglang_parallel_plan(arguments, size, *, positions=None, ring_only=False):
    """Compute SGLang's process-group plan and ring closure checks via ``parallel_groups``.

    Derives ``tp = size // (pp * (1 if enable_dp_attention else dp))``, builds
    every communicator SGLang's ``initialize_model_parallel`` creates, and runs
    ``parallel_groups.arc_problems`` and ``parallel_groups.assignment`` on them.
    """
    _require(isinstance(size, int) and not isinstance(size, bool) and size >= 1,
             f"SGLang parallel planning requires a positive Spark count, got {size!r}")
    widths, parse_problems = _parse_sglang_widths(arguments)
    _require(not parse_problems, "; ".join(parse_problems))
    pp = widths["pp"]
    dp = widths["dp"]
    ep = widths["ep"]
    moe_dp = widths["moe_dp"]
    attn_cp = widths["attn_cp"]
    enable_dp_attention = widths["enable_dp_attention"]
    enable_dp_lm_head = widths["enable_dp_lm_head"]
    _require(not enable_dp_attention or dp > 1, "--enable-dp-attention requires --dp-size > 1")
    _require(not enable_dp_lm_head or dp > 1, "--enable-dp-lm-head requires --dp-size > 1")
    divisor = pp if enable_dp_attention else dp * pp
    _require(
        size % divisor == 0,
        f"a group of {size} Sparks is not divisible by pipeline parallelism {pp}"
        + ("" if enable_dp_attention else f" x data parallelism {dp}"),
    )
    tp = size // divisor
    world = parallel_groups.sglang_world_size(tp=tp, pp=pp, dp=dp, enable_dp_attention=enable_dp_attention)
    _require(world == size, f"SGLang world size {world} differs from group size {size}")
    try:
        groups = tuple(parallel_groups.sglang_groups(
            tp=tp, pp=pp, dp=dp, enable_dp_attention=enable_dp_attention,
            attn_cp=attn_cp, moe_ep=ep, moe_dp=moe_dp,
        ))
    except ValueError as error:
        raise StockImageError(str(error)) from None
    pos = list(range(size)) if positions is None else list(positions)
    try:
        ring_problems = tuple(parallel_groups.arc_problems(groups, pos))
        ring_assignment = parallel_groups.assignment(groups, size)
    except ValueError as error:
        raise StockImageError(str(error)) from None
    return SglangParallelPlan(
        world_size=size,
        tp=tp,
        pp=pp,
        dp=dp,
        ep=ep,
        moe_dp=moe_dp,
        attn_cp=attn_cp,
        enable_dp_attention=enable_dp_attention,
        enable_dp_lm_head=enable_dp_lm_head,
        groups=groups,
        ring_problems=ring_problems,
        ring_assignment=ring_assignment,
        sircl_ep=sglang_uses_sircl_ep(arguments),
    )


def expert_parallel_problems(arguments, size, *, positions=None, ring_only=False):
    """Why this expert width cannot run on the deployment's ring; empty when it can.

    Backed by ``parallel_groups.sglang_groups`` and ``parallel_groups.arc_problems``:
    ``--ep-size`` (times ``--moe-dp-size``) must divide the derived tensor-parallel
    width ``tp = size // (pp * (1 if enable_dp_attention else dp))``. On full rings
    with ConnectX relays enabled (``ring_only=False``), narrower widths dividing ``tp``
    are carried by full-ring routes (with ``--moe-a2a-backend none``). Under
    ``--ring-only`` (``LIBSIRCL_RING_ONLY=1``), narrower widths whose ``moe_ep`` or
    ``moe_tp`` subgroups do not close on direct cables are refused.
    """
    widths, parse_problems = _parse_sglang_widths(arguments)
    ep = widths["ep"]
    if parse_problems and any(flag in problem for problem in parse_problems for flag in SGLANG_EP_FLAGS):
        return [problem for problem in parse_problems if any(flag in problem for flag in SGLANG_EP_FLAGS)]
    if ep <= 1:
        return []
    if size is None:
        return [f"expert parallelism {ep} runs at or below the deployment's tensor width, which the plan sets from "
                "the group's Spark count; this check has no group to compare it with"]
    pp = widths["pp"]
    dp = widths["dp"]
    moe_dp = widths["moe_dp"]
    enable_dp_attention = widths["enable_dp_attention"]
    divisor = pp if enable_dp_attention else dp * pp
    if size < 1 or size % divisor != 0:
        return [f"expert parallelism {ep} against a group of {size} Sparks: group size is not divisible by "
                f"pipeline parallelism {pp}" + ("" if enable_dp_attention else f" x data parallelism {dp}")]
    tp = size // divisor
    if ep > tp:
        detail = f"group of {size} Sparks"
        if pp > 1:
            detail += f" with pipeline parallelism {pp}"
        if dp > 1 and not enable_dp_attention:
            detail += f" and data parallelism {dp}"
        return [f"expert parallelism {ep} exceeds tensor width {tp} ({detail}): "
                f"--ep-size must divide tensor width {tp} (at most --ep-size {tp})"]
    if tp % (ep * moe_dp) != 0:
        factor = f"moe_ep {ep} x moe_dp {moe_dp}" if moe_dp > 1 else f"--ep-size {ep}"
        return [f"expert parallelism {ep} against tensor width {tp} (group of {size} Sparks): "
                f"{factor} must divide tensor width {tp}"]
    if ep == tp:
        return []
    if not ring_only:
        return []
    try:
        plan = sglang_parallel_plan(arguments, size, positions=positions, ring_only=True)
    except StockImageError as error:
        return [f"expert parallelism {ep} against tensor width {tp}: {error}"]
    ep_ring_problems = [
        problem for problem in plan.ring_problems
        if any(token in problem for token in ("moe_ep", "moe_tp"))
    ]
    if ep_ring_problems:
        return [
            f"expert parallelism {ep} against tensor width {tp} under --ring-only: {problem}"
            for problem in ep_ring_problems
        ]
    return []


def sglang_parallel_problems(arguments, size, *, positions=None, ring_only=False):
    """Single authoritative parallelism validation for SGLang stock-image plans.

    Validates TP, PP, DP, DP-attention/DP-LM-head, EP, MoE-DP, and Attn-CP
    widths and process-group shapes through ``parallel_groups``, enforcing ring
    closure under ``--ring-only`` while permitting valid multi-group layouts on
    full rings with ConnectX relays.
    """
    widths, problems = _parse_sglang_widths(arguments)
    pp, dp, ep = widths["pp"], widths["dp"], widths["ep"]
    moe_dp, attn_cp = widths["moe_dp"], widths["attn_cp"]
    enable_dp_attention = widths["enable_dp_attention"]
    enable_dp_lm_head = widths["enable_dp_lm_head"]
    if enable_dp_attention and dp <= 1:
        problems.append("--enable-dp-attention requires --dp-size > 1")
    if enable_dp_lm_head and dp <= 1:
        problems.append("--enable-dp-lm-head requires --dp-size > 1")
    if problems:
        return problems
    if size is None:
        if pp > 1:
            problems.append(f"pipeline parallelism {pp} requires a group size to validate against the ring")
        if dp > 1:
            problems.append(f"data parallelism {dp} requires a group size to validate against the ring")
        if ep > 1:
            problems += expert_parallel_problems(arguments, None, ring_only=ring_only)
        if moe_dp > 1:
            problems.append(f"MoE data parallelism {moe_dp} requires a group size to validate against the ring")
        if attn_cp > 1:
            problems.append(f"attention context parallelism {attn_cp} requires a group size to validate against the ring")
        return problems
    divisor = pp if enable_dp_attention else dp * pp
    if size < 1 or size % divisor != 0:
        problems.append(
            f"a group of {size} Sparks is not divisible by pipeline parallelism {pp}"
            + ("" if enable_dp_attention else f" x data parallelism {dp}")
        )
        return problems
    ep_issues = expert_parallel_problems(arguments, size, positions=positions, ring_only=ring_only)
    if ep_issues:
        problems += ep_issues
    try:
        plan = sglang_parallel_plan(arguments, size, positions=positions, ring_only=ring_only)
    except StockImageError as error:
        if not problems:
            problems.append(str(error))
        return problems
    if ring_only and plan.ring_problems:
        for issue in plan.ring_problems:
            if not any(issue in existing for existing in problems):
                problems.append(issue)
    return problems


def moe_a2a_problems(arguments, *, size=None, ring_only=False):
    """Why this MoE dispatch backend cannot run on libsircl; empty for ``none`` or valid opt-in ``sircl``."""
    problems = []
    widths, parse_problems = _parse_sglang_widths(arguments)
    for flag in SGLANG_MOE_A2A_FLAGS:
        backend = libsircl.argument(arguments, flag)
        if backend is None or backend == "none":
            continue
        if backend == SGLANG_SIRCL_EP_BACKEND:
            if parse_problems:
                continue
            ep = widths["ep"]
            if ep < SGLANG_EP_MIN_WORLD or ep > SGLANG_EP_MAX_WORLD:
                problems.append(
                    f"{flag} {backend} requires --ep-size between {SGLANG_EP_MIN_WORLD} and "
                    f"{SGLANG_EP_MAX_WORLD} (got {ep}); use --moe-a2a-backend none for 1-2 rank EP"
                )
            elif ring_only and ep > SGLANG_EP_MIN_WORLD:
                problems.append(
                    f"{flag} {backend} with --ep-size {ep} requires all-to-all P2P channels and "
                    "cannot run under --ring-only (LIBSIRCL_RING_ONLY=1 connects only ring neighbors)"
                )
            continue
        problems.append(
            f"{flag} {backend} dispatches MoE tokens through a library the image does not carry "
            "(DeepEP's NVSHMEM, NIXL, Mooncake, MORI or FlashInfer symmetric memory); the plan runs "
            "--moe-a2a-backend none (PyNccl all-gather/reduce-scatter) or opt-in --moe-a2a-backend sircl")
    return problems


def sglang_refusals(environment, arguments, *, size=None, positions=None, ring_only=False):
    """Why an SGLang stock image or its arguments cannot run with libsircl; empty when it can."""
    problems = []
    owned = libsircl.owned_settings(environment)
    if owned:
        problems.append(f"the image sets {owned}, which the libsircl transport owns")
    if environment.get("SGLANG_DISABLE_PYNCCL", "").lower() in ("1", "true", "yes"):
        problems.append("the image sets SGLANG_DISABLE_PYNCCL, which bypasses PyNccl")
    problems += sglang_parallel_problems(arguments, size, positions=positions, ring_only=ring_only)
    problems += moe_a2a_problems(arguments, size=size, ring_only=ring_only)
    for flag in SGLANG_REFUSED_FLAGS:
        if any(item == flag or item.startswith(flag + "=") for item in arguments):
            problems.append(f"{flag} is not covered by libsircl stock-image SGLang plans")
    if libsircl.argument(arguments, "--load-format") == "instanttensor":
        problems.append("--load-format instanttensor uses its own collectives outside libsircl")
    return problems


def _check_vllm(image, facts, arguments, library, manifest, *, size=None, positions=None, ring_only=False):
    problems = []
    vllm = facts["vllm"]
    if not (vllm.get("nccl_so_path") and vllm.get("find_reads_nccl_so_path")):
        problems.append(f"the image's vLLM {vllm.get('version')} does not select PyNccl's library with "
                        "VLLM_NCCL_SO_PATH")
    bound = vllm.get("pynccl_functions") or []
    if not bound:
        problems.append("the image's vLLM has no PyNccl function list (pynccl_wrapper.py)")
    missing = library.get("missing") or []
    if missing:
        problems.append(f"vLLM's PyNccl binds {', '.join(missing)}, which the host libsircl does not export")
    for name in CORE_FUNCTIONS:
        if name in bound and manifest.get(name) is False:
            problems.append(f"vLLM's PyNccl calls {name}, which libsircl exports only as a refusal")
    for name in bound:
        if manifest.get(name) is False and name not in CORE_FUNCTIONS and name not in CONDITIONAL_FUNCTIONS:
            problems.append(f"vLLM's PyNccl binds {name}, which libsircl exports only as a refusal")
    if not vllm.get("multinode"):
        problems.append("the image's vLLM CLI lacks --nnodes, --node-rank, --master-addr or --headless")
    if not vllm.get("command"):
        problems.append("the image has no vllm command")
    owned = owned_arguments(arguments, "vllm")
    if owned:
        problems.append(f"the vLLM arguments set {', '.join(owned)}, which the plan sets on every rank")
    problems += libsircl.refusals(image_environment(image), arguments)
    if size is not None and ring_only:
        try:
            pp = libsircl._count(arguments, "--pipeline-parallel-size", "-pp")
            dp = libsircl._count(arguments, "--data-parallel-size", "-dp")
            pcp = libsircl._count(arguments, "--prefill-context-parallel-size")
            dcp = libsircl._count(arguments, "--decode-context-parallel-size", "-dcp")
        except libsircl.LibsirclError:
            pp = dp = pcp = dcp = 1
        divisor = pp * dp * pcp
        if divisor > 0 and size % divisor == 0:
            tp = size // divisor
            enable_ep = _has_flag(arguments, "--enable-expert-parallel", "-ep")
            try:
                groups = parallel_groups.vllm_groups(
                    tp=tp, pp=pp, dp=dp, pcp=pcp, dcp=dcp, enable_expert_parallel=enable_ep,
                )
                pos = list(range(size)) if positions is None else list(positions)
                problems += parallel_groups.arc_problems(groups, pos)
            except ValueError as error:
                problems.append(str(error))
    return problems


def _check_sglang(image, facts, arguments, library, manifest, *, size=None, positions=None, ring_only=False):
    problems = []
    sglang = facts["sglang"]
    if not (sglang.get("nccl_so_path") and sglang.get("find_reads_nccl_so_path")):
        problems.append(f"the image's SGLang {sglang.get('version')} does not select PyNccl's library with "
                        "SGLANG_NCCL_SO_PATH")
    bound = sglang.get("pynccl_functions") or []
    if not bound:
        problems.append("the image's SGLang has no PyNccl function list (pynccl_wrapper.py)")
    missing = library.get("missing") or []
    if missing:
        problems.append(f"SGLang's PyNccl binds {', '.join(missing)}, which the host libsircl does not export")
    for name in SGLANG_CORE_FUNCTIONS:
        if name in bound and manifest.get(name) is False:
            problems.append(f"SGLang's PyNccl calls {name}, which libsircl exports only as a refusal")
    for name in bound:
        if manifest.get(name) is False and name not in SGLANG_CORE_FUNCTIONS:
            problems.append(f"SGLang's PyNccl binds {name}, which libsircl exports only as a refusal")
    if not sglang.get("multinode"):
        problems.append("the image's SGLang server args lack nnodes, node_rank, dist_init_addr, tp_size or "
                        "disable_custom_all_reduce")
    if not sglang.get("launch_server"):
        problems.append("the image's SGLang package has no launch_server.py entry module")
    owned = owned_arguments(arguments, "sglang")
    if owned:
        problems.append(f"the SGLang arguments set {', '.join(owned)}, which the plan sets on every rank")
    problems += sglang_refusals(image_environment(image), arguments, size=size, positions=positions,
                                ring_only=ring_only)
    return problems


def _check_generic(image, facts, arguments, *, size=None, positions=None, ring_only=False):
    from runtime.common import engine_adapter
    problems = []
    owned = libsircl.owned_settings(image_environment(image))
    if owned:
        problems.append(f"the image sets {owned}, which the libsircl transport owns")
    if size is not None:
        validation = engine_adapter.get_engine_adapter("generic").validate_parallelism(
            arguments, size=size, positions=positions, ring_only=ring_only,
        )
        problems.extend(validation.problems)
    return problems


def preflight(image, facts, arguments, *, packs=None, manifest=None, size=None, positions=None, ring_only=False,
              engine=None):
    """What stops ``image`` with ``facts`` (``stock_image_probe.probe``) from running ``arguments`` on libsircl;
    empty when nothing does.

    When ``engine`` is omitted, ``framework(facts)`` selects ``vllm`` or ``sglang`` and refuses images with neither
    or both. Passing ``engine="generic"`` validates arbitrary PyTorch/ExLlamaV3/NCCL containers (no vLLM/SGLang
    package required); passing ``engine="vllm"`` or ``engine="sglang"`` selects that runtime explicitly.
    """
    packs = architectures() if packs is None else packs
    manifest = api_manifest() if manifest is None else manifest
    selected_engine = None
    if engine is not None:
        from runtime.common import engine_adapter
        selected_engine = engine_adapter.get_engine_adapter(engine).name
    problems = []
    if image.get("Architecture") != "arm64" or facts.get("machine") != "aarch64":
        problems.append(f"the image is {image.get('Architecture')}/{facts.get('machine')}, not arm64/aarch64")
    library = facts.get("library") or {}
    if library.get("error") or library.get("load") != "ok":
        problems.append(f"the host libsircl does not load in the image: {library.get('error') or library.get('load')}")
    required, present = library.get("glibc_required"), facts.get("glibc")
    if required and (not present or _version(present) < _version(required)):
        problems.append(f"the host libsircl needs glibc {required}, and the image has {present or 'none'}")
    if library.get("soname") != libsircl.SONAME:
        problems.append(f"the host library's SONAME is {library.get('soname')}, not {libsircl.SONAME}")
    if library.get("load") == "ok":
        if library.get("nccl_version") != libsircl.NCCL_API_VERSION:
            problems.append(f"the host library reports NCCL API level {library.get('nccl_version')}, not "
                            f"{libsircl.NCCL_API_VERSION}")
        if (library.get("identity") or {}).get("library") != libsircl.PLUGIN_NAME:
            problems.append("the host library does not identify itself as libsircl (sirclGetInfo)")
    if not library.get("fail_stop"):
        problems.append(libsircl.fail_stop_missing("the host libsircl build"))
    cuda = facts.get("cuda") or {}
    if not cuda.get("driver_api"):
        problems.append(f"the image finds no CUDA driver: {cuda.get('error')}")
    elif cuda["driver_api"] < REQUIRED_DRIVER_API:
        problems.append(f"the CUDA driver API is {cuda['driver_api']}; libsircl's kernel packs, sm_120 and sm_121 code "
                        f"built by a CUDA 13 nvcc without PTX, need {REQUIRED_DRIVER_API} or later")
    capabilities = cuda.get("compute_capabilities") or []
    if cuda.get("driver_api") and not capabilities:
        problems.append(f"the container sees no GPU: {cuda.get('error') or 'no device'}")
    for capability in capabilities:
        if "sm_" + capability.replace(".", "") not in packs:
            problems.append(f"a GPU of compute capability {capability} runs none of the kernel packs' "
                            f"architectures ({', '.join(packs)})")
    torch = facts.get("torch")
    if selected_engine == "generic":
        # Generic containers may link libnccl.so.2 directly (C++/ExLlamaV3) or via dynamic PyTorch.
        if torch and torch.get("nccl") not in ("dynamic", "absent", None):
            problems.append(f"the image's torch NCCL is {torch.get('nccl')}: only a torch whose "
                            "libtorch_cuda.so needs libnccl.so.2 can be pointed at libsircl, and torch's own "
                            "collectives would otherwise reach another NCCL")
        problems += _check_generic(image, facts, arguments, size=size, positions=positions, ring_only=ring_only)
        return problems
    if not torch or torch.get("nccl") != "dynamic":
        problems.append(f"the image's torch NCCL is {(torch or {}).get('nccl', 'missing')}: only a torch whose "
                        "libtorch_cuda.so needs libnccl.so.2 can be pointed at libsircl, and torch's own collectives "
                        "would otherwise reach another NCCL")
    runtime = selected_engine if selected_engine is not None else framework(facts)
    if runtime is None:
        problems.append("the image has no vllm or sglang package")
    elif runtime == "both":
        problems.append("the image has both vllm and sglang packages; stock-image plans require one serving runtime")
    elif runtime == "sglang":
        if not (facts or {}).get("sglang"):
            problems.append("the image has no sglang package")
        else:
            problems += _check_sglang(image, facts, arguments, library, manifest, size=size, positions=positions,
                                      ring_only=ring_only)
    else:
        if not (facts or {}).get("vllm"):
            problems.append("the image has no vllm package")
        else:
            problems += _check_vllm(image, facts, arguments, library, manifest, size=size, positions=positions,
                                    ring_only=ring_only)
    return problems


def binding_environment(image, version, facts=None, *, engine=None):
    env = {"LD_PRELOAD": preloads(image, version), "LIBSIRCL_NCCL_API_VERSION": str(libsircl.NCCL_API_VERSION)}
    variable = nccl_so_path_variable(facts, engine=engine)
    if variable:
        env[variable] = library_target(version)
    return env


def binding_problems(found, version, facts=None, *, engine=None):
    """What the binding probe (``stock_image_probe.binding``) found bound to another library than libsircl."""
    target = library_target(version)
    if engine is not None:
        from runtime.common import engine_adapter
        selected = engine_adapter.get_engine_adapter(engine)
        variable = selected.nccl_so_path_var
    else:
        variable = (nccl_so_path_variable(facts) if facts is not None
                    else ("SGLANG_NCCL_SO_PATH" if found.get("sglang_nccl_so_path") else "VLLM_NCCL_SO_PATH"))
    problems = []
    if variable and found.get("pynccl_provider") != target:
        problems.append(f"PyNccl's load of {variable} resolves ncclGetVersion in "
                        f"{found.get('pynccl_provider') or found.get('pynccl_error')}, not {target}")
    if found.get("global_provider") != target:
        problems.append(f"the process's global scope resolves ncclGetVersion in {found.get('global_provider')}, "
                        f"not {target}")
    has_torch = (facts or {}).get("torch") is not None if (facts is not None and engine == "generic") else True
    if has_torch:
        if found.get("torch_error"):
            problems.append(f"importing torch with libsircl failed: {found['torch_error']}")
        else:
            if found.get("torch_provider") != target:
                problems.append(f"torch's libtorch_cuda.so resolves ncclGetVersion in {found.get('torch_provider')}, "
                                f"not {target}")
            if found.get("torch_runtime_nccl_version") != libsircl.NCCL_API_VERSION:
                problems.append(f"torch's runtime ncclGetVersion reports {found.get('torch_runtime_nccl_version')}, "
                                f"not libsircl's {libsircl.NCCL_API_VERSION}")
    if found.get("mapped") != [target]:
        problems.append(f"the files mapped with the SONAME libnccl.so.2 are {found.get('mapped')}, not libsircl alone")
    return problems


def serve_command(entrypoint, arguments):
    """The command after the image's own entrypoint that runs ``vllm serve`` with ``arguments``."""
    words = [PurePosixPath(word).name for word in entrypoint or ()]
    if words[-2:] == ["vllm", "serve"]:
        return list(arguments)
    if words[-1:] == ["vllm"]:
        return ["serve", *arguments]
    return ["vllm", "serve", *arguments]


def sglang_command(entrypoint, arguments):
    """The command after the image's own entrypoint that runs ``python3 -m sglang.launch_server``."""
    words = [PurePosixPath(word).name for word in entrypoint or ()]
    if words[-2:] == ["-m", "sglang.launch_server"]:
        return list(arguments)
    if words[-1:] in (["python3"], ["python"]):
        return ["-m", "sglang.launch_server", *arguments]
    return ["python3", "-m", "sglang.launch_server", *arguments]


def compilation_arguments(arguments, facts):
    """``--compilation-config`` turning off the communication fusions the image's vLLM has, unless the arguments
    give their own (which ``libsircl.refusals`` checks)."""
    if libsircl.argument(arguments, "--compilation-config", "-cc") is not None:
        return []
    fusions = (facts.get("vllm") or {}).get("fusions") or []
    if not fusions:
        return []
    return ["--compilation-config", json.dumps({"pass_config": {name: False for name in fusions}},
                                               separators=(",", ":"))]


def rank_command(image, facts, arguments, *, rank, size, master, positions=None, ring_only=False, engine=None):
    from runtime.common import engine_adapter
    runtime = engine if engine is not None else (framework(facts) or "vllm")
    return engine_adapter.get_engine_adapter(runtime).build_rank_command(
        image, facts, arguments, rank=rank, size=size, master=master,
        positions=positions, ring_only=ring_only,
    )


def loader_policy_needed(facts, arguments):
    """Whether the image's loader needs io_uring, which SparkRing's loader seccomp policy admits."""
    load_format = libsircl.argument(arguments, "--load-format")
    plugins = (facts.get("vllm") or {}).get("general_plugins") or []
    return load_format in IO_URING_FORMATS or "b12x_loader" in plugins


def rank_spec(image, facts, arguments, *, name, reference, rank, row, master, size, routes, host_library, version,
              model_path, directory, gid=None, gid_index=None, positions=None, ring_only=False, engine=None,
              extra_env=None):
    """Rank ``rank``'s container: the image's own entrypoint with libsircl as its NCCL.

    ``row`` is the rank's site row (``host``, ``fabric_ip``, ``interface``,
    and optional ``gid`` / ``gid_index``); ``directory`` is the plan's
    directory on every Spark, which holds the receipts and, when the loader
    needs it, the seccomp policy. ``engine`` selects the ``EngineAdapter``
    (``vllm``, ``sglang``, ``generic``); when omitted it is inferred from
    ``facts``.
    """
    from runtime.common import engine_adapter
    runtime = engine if engine is not None else (framework(facts) or "vllm")
    return engine_adapter.get_engine_adapter(runtime).build_container_spec(
        image, facts, arguments, name=name, reference=reference, rank=rank, row=row,
        master=master, size=size, routes=routes, host_library=host_library, version=version,
        model_path=model_path, directory=directory, gid=gid, gid_index=gid_index,
        positions=positions, ring_only=ring_only, extra_env=extra_env,
    )


def compose_text(spec, reference):
    from runtime.common import compose
    text = compose.compose_text(spec, reference)
    first, _, rest = text.partition("\n")
    return ("# Generated by sparkring install --image REF --transport libsircl --plan; research-only.\n" + rest)
