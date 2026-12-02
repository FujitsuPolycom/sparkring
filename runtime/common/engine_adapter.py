"""Engine adapter abstraction for running vLLM, SGLang, and generic NCCL containers on SparkRing.

SparkRing runs heterogeneous serving and compute runtimes (vLLM, SGLang, and
arbitrary PyTorch/ExLlamaV3/NCCL containers) over switchless rings and chains
of DGX Sparks via ``libsircl``. Each runtime differs in how it:

- constructs per-rank commands and distributed launch arguments;
- binds ``libsircl`` into PyNccl and/or ``torch``'s ProcessGroupNCCL (using
  ``LD_PRELOAD`` plus read-only ``libnccl.so.2`` shadow mounts from
  ``stock_image.nccl_shadow_paths``);
- exposes liveness/readiness HTTP endpoints and signals fatal engine crashes
  (such as vLLM's ``503`` ``EngineDeadError`` on ``/health``);
- lays out process groups (TP, PP, DP, EP, CP) on the physical Spark ring
  (validated via ``runtime/common/parallel_groups.py``).

``EngineAdapter`` encapsulates those per-engine rules behind one crisp interface
with three concrete implementations: ``VllmAdapter``, ``SglangAdapter``, and
``GenericContainerAdapter``. Use ``get_engine_adapter(name)`` or
``adapter_for_facts(facts)`` to obtain an adapter instance.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
from pathlib import PurePosixPath
from typing import Any
import urllib.parse

from runtime.common import libsircl, parallel_groups, stock_image, transport
from runtime.common.container_spec import Bind, ContainerSpec

HEALTH_URL_ENV = "SPARKRING_HEALTH_URL"
DROP_CACHES_ENV = "SPARKRING_DROP_CACHES"
ENGINE_LABEL = "io.sparkring.engine"


@dataclass(frozen=True)
class NcclInjectionPlan:
    """Host-library mounts and environment needed to redirect NCCL calls to ``libsircl``."""

    library_target: str
    env: dict[str, str]
    mounts: tuple[Bind, ...]
    shadow_paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class HealthEndpoint:
    """One HTTP health or readiness probe endpoint for a serving rank."""

    path: str
    url: str
    method: str = "GET"
    expected_status: tuple[int, ...] = (200,)
    role: str = "liveness"


@dataclass(frozen=True)
class HealthVerdict:
    """Structured classification of an HTTP health response."""

    state: str
    detail: str
    fatal: bool = False


@dataclass(frozen=True)
class HealthProbeSpec:
    """How host recovery and status probe liveness/readiness for an engine deployment."""

    engine: str
    mode: str
    endpoints: tuple[HealthEndpoint, ...] = ()
    health_url: str | None = None
    fatal_status_codes: tuple[int, ...] = ()
    fatal_body_markers: tuple[str, ...] = ()
    bare_503_is_fatal: bool = False
    silence_timeout_s: int = 300


@dataclass(frozen=True)
class MemorySettleContract:
    """How ``runtime.host.memory_settle`` evaluates pre-start unified memory for an engine."""

    engine: str
    display_name: str
    drop_caches: bool = True
    enforce_utilization: bool = True
    utilization_flags: tuple[str, ...] = ()
    kv_cache_bytes_flags: tuple[str, ...] = ()
    supports_sparkcache: bool = False
    requested_utilization: float | None = None
    requested_kv_cache_bytes: int | None = None
    pinned_bytes: int = 0
    skip_reason: str | None = None


@dataclass(frozen=True)
class ParallelValidation:
    """Result of validating a runtime's parallelism widths against ``parallel_groups``."""

    runtime: str
    world_size: int
    tp: int
    pp: int = 1
    dp: int = 1
    ep: int = 1
    groups: tuple[parallel_groups.Group, ...] = ()
    problems: tuple[str, ...] = ()
    ring_assignment: dict[int, int] | None = None

    @property
    def ok(self) -> bool:
        return not self.problems


def _flag_value(command: list[str] | tuple[str, ...] | None, *flags: str) -> str | None:
    """Return the last value passed for any flag in ``flags`` (supporting ``--flag val`` and ``--flag=val``)."""
    if not command:
        return None
    tokens = [str(token) for token in command]
    found: str | None = None
    for index, token in enumerate(tokens):
        flag, equals, value = token.partition("=")
        if flag in flags:
            found = value if equals else (tokens[index + 1] if index + 1 < len(tokens) else None)
    return found


def _float_flag(command: list[str] | tuple[str, ...] | None, *flags: str) -> float | None:
    raw = _flag_value(command, *flags)
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _int_flag(command: list[str] | tuple[str, ...] | None, *flags: str) -> int | None:
    raw = _flag_value(command, *flags)
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _vllm_pinned_bytes(command: list[str] | tuple[str, ...] | None) -> int:
    """Pinned host memory, in bytes, allocated by a vLLM SparkCache connector beside vLLM's share."""
    raw = _flag_value(command, "--kv-transfer-config")
    if not raw:
        return 0
    try:
        extra = json.loads(raw).get("kv_connector_extra_config") or {}
    except (ValueError, AttributeError):
        return 0
    total = 0
    if extra.get("spark_cache_async_page_capture"):
        total += int(extra.get("spark_cache_async_page_capture_slot_bytes") or 0) * int(
            extra.get("spark_cache_async_page_capture_slot_count") or 2
        )
    if extra.get("spark_cache_cuda_restore"):
        budget = extra.get("spark_cache_cuda_restore_arena_budget_bytes")
        total += int(budget) if budget else 2 * int(extra.get("spark_cache_cuda_placement_arena_bytes") or 0)
    return total


def _base_url(api_url: str) -> str:
    return api_url.removesuffix("/").removesuffix("/v1")


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _extract_parallelism(
    deployment: dict[str, Any] | None,
    status: dict[str, Any] | None,
    *,
    default_tp_from_count: bool = True,
) -> dict[str, Any]:
    """Extract TP/PP/DP/EP/DCP widths from status/deployment metadata and compute a concise summary."""
    deployment = deployment or {}
    status = status or {}
    launch = deployment.get("launch") if isinstance(deployment.get("launch"), dict) else {}
    settings = status.get("settings") if isinstance(status.get("settings"), dict) else {}
    parallel = deployment.get("parallelism") if isinstance(deployment.get("parallelism"), dict) else {}
    command = deployment.get("command") if isinstance(deployment.get("command"), (list, tuple)) else ()
    positions = deployment.get("positions")
    ranks = (deployment.get("site") or {}).get("ranks") if isinstance(deployment.get("site"), dict) else None
    count = (
        len(positions)
        if isinstance(positions, (list, tuple)) and positions
        else len(ranks)
        if isinstance(ranks, (list, tuple)) and ranks
        else None
    )

    def pick(key: str, *cmd_flags: str, setting_key: str | None = None) -> int | None:
        for candidate in (
            status.get(key),
            settings.get(setting_key) if setting_key else None,
            parallel.get(key),
            launch.get(key),
            _int_flag(command, *cmd_flags) if cmd_flags else None,
        ):
            parsed = _positive_int(candidate)
            if parsed is not None:
                return parsed
        return None

    tp = pick("tp", "--tensor-parallel-size", "-tp", "--tp-size", "--tp")
    pp = pick("pp", "--pipeline-parallel-size", "-pp", "--pp-size", "--pp")
    dp = pick("dp", "--data-parallel-size", "-dp", "--dp-size", "--dp")
    ep = pick("ep", "--ep-size", "--expert-parallel-size", "--ep")
    dcp = pick("dcp", "--decode-context-parallel-size", "-dcp", setting_key="decode_context_parallel_size")

    if ep is None and command and stock_image._has_flag(command, "--enable-expert-parallel", "-ep"):
        ep = tp or count
    if tp is None and default_tp_from_count and count is not None:
        enable_dp_attn = bool(command and stock_image._has_flag(command, "--enable-dp-attention"))
        divisor = (pp or 1) * (1 if enable_dp_attn else (dp or 1))
        tp = count // divisor if divisor > 0 and count % divisor == 0 else count

    parts = []
    if tp is not None:
        parts.append(f"TP{tp}")
    if ep is not None and ep > 1:
        parts.append(f"EP{ep}")
    if dcp is not None and dcp > 1:
        parts.append(f"DCP{dcp}")
    if pp is not None and pp > 1:
        parts.append(f"PP{pp}")
    if dp is not None and dp > 1:
        parts.append(f"DP{dp}")
    if not parts:
        if count is not None:
            parts.append(f"{count} rank" if count == 1 else f"{count} ranks")
        else:
            parts.append("single")
    return {
        "tp": tp,
        "pp": pp,
        "dp": dp,
        "ep": ep,
        "dcp": dcp,
        "world_size": count,
        "summary": " / ".join(parts),
    }


class EngineAdapter(ABC):
    """Protocol/ABC for engine-specific launch, NCCL injection, health, memory settle, and parallelism checks."""

    name: str
    display_name: str
    nccl_so_path_var: str | None = None
    profile_args_key: str = "vllm_args"
    api_kind: str = "openai"
    supports_metrics: bool = True
    supports_runtime_status: bool = False

    @abstractmethod
    def build_rank_command(
        self,
        image: dict[str, Any],
        facts: dict[str, Any] | None,
        arguments: list[str] | tuple[str, ...],
        *,
        rank: int,
        size: int,
        master: str,
        model_target: str = stock_image.MODEL_TARGET,
        api_port: int = stock_image.API_PORT,
        master_port: int = stock_image.MASTER_PORT,
        positions: list[int] | tuple[int, ...] | None = None,
        ring_only: bool = False,
    ) -> list[str]:
        """Construct the rank command passed after the container's entrypoint."""

    @abstractmethod
    def build_env(
        self,
        image: dict[str, Any],
        facts: dict[str, Any] | None,
        *,
        rank: int,
        row: dict[str, Any],
        routes: dict[str, str],
        version: str,
        size: int | None = None,
        master: str | None = None,
        master_port: int = stock_image.MASTER_PORT,
        gid: int | None = None,
        gid_index: int | None = None,
        extra_env: dict[str, str] | None = None,
        arguments: list[str] | tuple[str, ...] | None = None,
    ) -> dict[str, str]:
        """Construct the rank container's environment including ``libsircl`` and route variables."""

    @abstractmethod
    def health_endpoints(
        self,
        *,
        host: str = "127.0.0.1",
        port: int | None = stock_image.API_PORT,
        rank: int = 0,
    ) -> tuple[HealthEndpoint, ...]:
        """Return HTTP health/readiness endpoints for ``rank`` (empty for headless workers)."""

    @abstractmethod
    def health_probe_spec(
        self,
        *,
        host: str = "127.0.0.1",
        port: int | None = None,
        rank: int = 0,
        api_url: str | None = None,
        health_url: str | None = None,
        environment: dict[str, str] | None = None,
    ) -> HealthProbeSpec:
        """Describe how recovery/status probes this engine (HTTP endpoints vs process liveness)."""

    @abstractmethod
    def classify_health_response(
        self,
        status_code: int,
        body: str = "",
        *,
        assume_running: bool = False,
    ) -> HealthVerdict:
        """Classify an HTTP health check response into healthy/starting/unhealthy/dead."""

    @abstractmethod
    def memory_settle_contract(
        self,
        command: list[str] | tuple[str, ...] | None = None,
        *,
        environment: dict[str, str] | None = None,
    ) -> MemorySettleContract:
        """Describe how ``runtime.host.memory_settle`` validates pre-start unified memory for this engine."""

    def dashboard_summary(
        self,
        deployment: dict[str, Any] | None = None,
        status: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Engine display metadata (badge, API kind, metrics/status capability, TP/PP/EP summary)."""
        parallelism = _extract_parallelism(
            deployment,
            status,
            default_tp_from_count=self.name != "generic",
        )
        return {
            "engine": self.name,
            "label": self.display_name,
            "badge": self.display_name,
            "api_kind": self.api_kind,
            "supports_metrics": self.supports_metrics,
            "supports_runtime_status": self.supports_runtime_status,
            "parallelism": parallelism,
        }

    def nccl_injection_plan(
        self,
        image: dict[str, Any],
        facts: dict[str, Any] | None,
        *,
        host_library: str,
        version: str,
    ) -> NcclInjectionPlan:
        """Plan ``LD_PRELOAD``, optional PyNccl path variable, and ``libnccl.so.2`` shadow mounts."""
        target = stock_image.library_target(version)
        shadows = stock_image.nccl_shadow_paths(facts, version)
        env = {
            "LD_PRELOAD": stock_image.preloads(image, version),
            "LIBSIRCL_NCCL_API_VERSION": str(libsircl.NCCL_API_VERSION),
        }
        if self.nccl_so_path_var:
            env[self.nccl_so_path_var] = target
        mounts = (
            Bind(host_library, target, True),
            *(Bind(host_library, path, True) for path in shadows),
        )
        return NcclInjectionPlan(
            library_target=target,
            env=env,
            mounts=mounts,
            shadow_paths=shadows,
        )

    @abstractmethod
    def validate_parallelism(
        self,
        arguments: list[str] | tuple[str, ...],
        *,
        size: int,
        positions: list[int] | tuple[int, ...] | None = None,
        ring_only: bool = False,
    ) -> ParallelValidation:
        """Validate process-group widths and ring closure via ``parallel_groups``."""

    def _base_libsircl_env(
        self,
        image: dict[str, Any],
        row: dict[str, Any],
        routes: dict[str, str],
        version: str,
        *,
        gid: int | None = None,
        gid_index: int | None = None,
    ) -> dict[str, str]:
        resolved_gid = stock_image.resolve_gid_index(gid_index=gid_index, gid=gid, row=row)
        library = {
            libsircl.FAIL_STOP_VARIABLE: "1",
            "LIBSIRCL_NCCL_API_VERSION": str(libsircl.NCCL_API_VERSION),
            "LIBSIRCL_TRANSPORT": "verbs",
            "LIBSIRCL_RECEIPT": libsircl.RECEIPT_PREFIX,
        }
        return {
            **stock_image.image_environment(image),
            **library,
            **routes,
            "LD_PRELOAD": stock_image.preloads(image, version),
            "SIRCL_BOOTSTRAP_ADDR": row["fabric_ip"],
            "SIRCL_GID_INDEX": str(resolved_gid),
            "GLOO_SOCKET_IFNAME": row["interface"],
            "NCCL_SOCKET_IFNAME": row["interface"],
            "NCCL_DEBUG": "INFO",
            "NCCL_DEBUG_SUBSYS": "INIT",
        }

    def _extra_container_mounts(
        self,
        arguments: list[str] | tuple[str, ...],
        *,
        host_library: str,
        version: str,
        extra_env: dict[str, str] | None = None,
    ) -> tuple[Bind, ...]:
        """Optional read-only mounts needed by engine-specific opt-in extensions."""
        return ()

    def build_container_spec(
        self,
        image: dict[str, Any],
        facts: dict[str, Any] | None,
        arguments: list[str] | tuple[str, ...],
        *,
        name: str,
        reference: str,
        rank: int,
        row: dict[str, Any],
        master: str,
        size: int,
        routes: dict[str, str],
        host_library: str,
        version: str,
        model_path: str | None,
        directory: str,
        gid: int | None = None,
        gid_index: int | None = None,
        positions: list[int] | tuple[int, ...] | None = None,
        ring_only: bool = False,
        extra_env: dict[str, str] | None = None,
    ) -> ContainerSpec:
        """Build a complete ``ContainerSpec`` for ``rank`` using this adapter's rules."""
        injection = self.nccl_injection_plan(image, facts, host_library=host_library, version=version)
        environment = self.build_env(
            image,
            facts,
            rank=rank,
            row=row,
            routes=routes,
            version=version,
            size=size,
            master=master,
            gid=gid,
            gid_index=gid_index,
            extra_env=extra_env,
            arguments=arguments,
        )
        mounts: list[Bind] = list(injection.mounts)
        mounts.extend(
            self._extra_container_mounts(
                arguments, host_library=host_library, version=version, extra_env=extra_env,
            )
        )
        if model_path is not None:
            mounts.append(Bind(model_path, stock_image.MODEL_TARGET, True))
        mounts.append(Bind(str(PurePosixPath(directory) / stock_image.RECEIPTS), transport.RECEIPT_TARGET, False))
        security = ()
        if stock_image.loader_policy_needed(facts or {}, arguments):
            security = ("seccomp=" + str(PurePosixPath(directory) / "loader-seccomp.json"),)
        command = self.build_rank_command(
            image,
            facts,
            arguments,
            rank=rank,
            size=size,
            master=master,
            positions=positions,
            ring_only=ring_only,
        )
        return ContainerSpec(
            name=f"{name}-r{rank}",
            image_id=reference,
            entrypoint=tuple((image.get("Config") or {}).get("Entrypoint") or ()),
            command=tuple(command),
            environment=environment,
            mounts=tuple(mounts),
            cap_add=("IPC_LOCK",),
            security_opt=security,
            labels={
                "io.sparkring.stock-plan": name,
                "io.sparkring.rank": str(rank),
                "io.sparkring.status": libsircl.STATUS,
                ENGINE_LABEL: self.name,
            },
        )


class VllmAdapter(EngineAdapter):
    """Adapter for vLLM serving runtimes (``vllm serve``, ``VLLM_PLUGINS``, ``--headless``)."""

    name = "vllm"
    display_name = "vLLM"
    nccl_so_path_var = "VLLM_NCCL_SO_PATH"
    profile_args_key = "vllm_args"
    api_kind = "openai"
    supports_metrics = True
    supports_runtime_status = True
    fatal_health_markers = ("EngineDeadError", "EngineCore encountered an issue")
    managed_flags = (
        "--nnodes",
        "--node-rank",
        "--headless",
        "--gpu-memory-utilization",
        "--tensor-parallel-size",
        "--disable-custom-all-reduce",
    )
    plugin_env_var = "VLLM_PLUGINS"

    def build_rank_command(
        self,
        image: dict[str, Any],
        facts: dict[str, Any] | None,
        arguments: list[str] | tuple[str, ...],
        *,
        rank: int,
        size: int,
        master: str,
        model_target: str = stock_image.MODEL_TARGET,
        api_port: int = stock_image.API_PORT,
        master_port: int = stock_image.MASTER_PORT,
        positions: list[int] | tuple[int, ...] | None = None,
        ring_only: bool = False,
    ) -> list[str]:
        entrypoint = (image.get("Config") or {}).get("Entrypoint") or []
        try:
            pp = libsircl._count(arguments, "--pipeline-parallel-size", "-pp")
            dp = libsircl._count(arguments, "--data-parallel-size", "-dp")
        except libsircl.LibsirclError:
            pp = dp = 1
        tp = size // (pp * dp) if pp > 0 and dp > 0 and size % (pp * dp) == 0 else size
        distributed = [
            "--tensor-parallel-size", str(tp),
            "--nnodes", str(size),
            "--node-rank", str(rank),
            "--master-addr", master,
            "--master-port", str(master_port),
            libsircl.CUSTOM_ALL_REDUCE_OFF,
        ]
        distributed += ["--headless"] if rank else ["--host", "0.0.0.0", "--port", str(api_port)]
        return stock_image.serve_command(
            entrypoint,
            [model_target, *arguments, *distributed, *stock_image.compilation_arguments(arguments, facts or {})],
        )

    def build_env(
        self,
        image: dict[str, Any],
        facts: dict[str, Any] | None,
        *,
        rank: int,
        row: dict[str, Any],
        routes: dict[str, str],
        version: str,
        size: int | None = None,
        master: str | None = None,
        master_port: int = stock_image.MASTER_PORT,
        gid: int | None = None,
        gid_index: int | None = None,
        extra_env: dict[str, str] | None = None,
        arguments: list[str] | tuple[str, ...] | None = None,
    ) -> dict[str, str]:
        switches = ((facts or {}).get("vllm") or {}).get("switches") or []
        off = {key: value for key, value in libsircl.INDEPENDENT_TRANSPORTS_OFF.items() if key in switches}
        if "VLLM_ENABLE_ROCE_ALLREDUCE" in switches:
            off["VLLM_ENABLE_ROCE_ALLREDUCE"] = "0"
        base = self._base_libsircl_env(image, row, routes, version, gid=gid, gid_index=gid_index)
        env = {
            **base,
            **off,
            "VLLM_NCCL_SO_PATH": stock_image.library_target(version),
            "VLLM_HOST_IP": row["fabric_ip"],
        }
        if extra_env:
            env.update(extra_env)
        return env

    def health_endpoints(
        self,
        *,
        host: str = "127.0.0.1",
        port: int | None = stock_image.API_PORT,
        rank: int = 0,
    ) -> tuple[HealthEndpoint, ...]:
        if rank != 0 or port is None:
            return ()
        return (
            HealthEndpoint(path="/health", url=f"http://{host}:{port}/health", role="liveness"),
            HealthEndpoint(path="/v1/models", url=f"http://{host}:{port}/v1/models", role="api"),
        )

    def health_probe_spec(
        self,
        *,
        host: str = "127.0.0.1",
        port: int | None = stock_image.API_PORT,
        rank: int = 0,
        api_url: str | None = None,
        health_url: str | None = None,
        environment: dict[str, str] | None = None,
    ) -> HealthProbeSpec:
        if rank != 0:
            return HealthProbeSpec(engine=self.name, mode="process", endpoints=())
        if api_url:
            base = _base_url(api_url)
            endpoints = (
                HealthEndpoint(path="/health", url=f"{base}/health", role="liveness"),
                HealthEndpoint(path="/v1/models", url=f"{base}/v1/models", role="api"),
            )
        else:
            endpoints = self.health_endpoints(host=host, port=port, rank=rank)
        return HealthProbeSpec(
            engine=self.name,
            mode="http" if endpoints else "process",
            endpoints=endpoints,
            health_url=endpoints[0].url if endpoints else None,
            fatal_status_codes=(503,),
            fatal_body_markers=self.fatal_health_markers,
            bare_503_is_fatal=True,
        )

    def classify_health_response(
        self,
        status_code: int,
        body: str = "",
        *,
        assume_running: bool = False,
    ) -> HealthVerdict:
        if status_code == 200:
            return HealthVerdict(state="healthy", detail="vLLM /health returned 200 OK", fatal=False)
        if status_code in (500, 503) and any(marker in body for marker in self.fatal_health_markers):
            return HealthVerdict(
                state="dead",
                detail=f"vLLM reported fatal EngineDeadError (HTTP {status_code})",
                fatal=True,
            )
        if status_code == 503 and assume_running and not body.strip():
            return HealthVerdict(
                state="dead",
                detail="HTTP 503 from /health: the model engine has stopped",
                fatal=True,
            )
        if status_code == 503:
            return HealthVerdict(
                state="starting",
                detail="vLLM /health returned 503 (starting or temporarily unavailable)",
                fatal=False,
            )
        return HealthVerdict(state="unhealthy", detail=f"vLLM health returned HTTP {status_code}", fatal=False)

    def memory_settle_contract(
        self,
        command: list[str] | tuple[str, ...] | None = None,
        *,
        environment: dict[str, str] | None = None,
    ) -> MemorySettleContract:
        return MemorySettleContract(
            engine=self.name,
            display_name=self.display_name,
            drop_caches=True,
            enforce_utilization=True,
            utilization_flags=("--gpu-memory-utilization",),
            kv_cache_bytes_flags=("--kv-cache-memory-bytes",),
            supports_sparkcache=True,
            requested_utilization=_float_flag(command, "--gpu-memory-utilization"),
            requested_kv_cache_bytes=_int_flag(command, "--kv-cache-memory-bytes"),
            pinned_bytes=_vllm_pinned_bytes(command),
        )

    def validate_parallelism(
        self,
        arguments: list[str] | tuple[str, ...],
        *,
        size: int,
        positions: list[int] | tuple[int, ...] | None = None,
        ring_only: bool = False,
    ) -> ParallelValidation:
        problems: list[str] = []
        try:
            pp = libsircl._count(arguments, "--pipeline-parallel-size", "-pp")
            dp = libsircl._count(arguments, "--data-parallel-size", "-dp")
            pcp = libsircl._count(arguments, "--prefill-context-parallel-size")
            dcp = libsircl._count(arguments, "--decode-context-parallel-size", "-dcp")
        except libsircl.LibsirclError as error:
            return ParallelValidation(runtime=self.name, world_size=size, tp=size, problems=(str(error),))
        enable_ep = stock_image._has_flag(arguments, "--enable-expert-parallel", "-ep")
        problems.extend(libsircl.capability_problems(list(arguments)))
        divisor = pp * dp * pcp
        if size < 1 or divisor < 1 or size % divisor != 0:
            problems.append(
                f"group of {size} Sparks is not divisible by pp={pp} x dp={dp} x pcp={pcp}"
            )
            return ParallelValidation(
                runtime=self.name, world_size=size, tp=max(1, size), pp=pp, dp=dp,
                ep=size if enable_ep else 1, problems=tuple(problems),
            )
        tp = size // divisor
        world = parallel_groups.vllm_world_size(tp=tp, pp=pp, dp=dp, pcp=pcp)
        if world != size:
            problems.append(f"vLLM world size {world} differs from group size {size}")
        try:
            groups = tuple(parallel_groups.vllm_groups(
                tp=tp, pp=pp, dp=dp, pcp=pcp, dcp=dcp, enable_expert_parallel=enable_ep,
            ))
        except ValueError as error:
            problems.append(str(error))
            return ParallelValidation(
                runtime=self.name, world_size=size, tp=tp, pp=pp, dp=dp,
                ep=dp * pcp * tp if enable_ep else 1, problems=tuple(problems),
            )
        pos = list(range(size)) if positions is None else list(positions)
        try:
            ring_issues = parallel_groups.arc_problems(groups, pos)
            ring_assignment = parallel_groups.assignment(groups, size)
        except ValueError as error:
            problems.append(str(error))
            ring_issues, ring_assignment = [], None
        if ring_only and ring_issues:
            problems.extend(ring_issues)
        return ParallelValidation(
            runtime=self.name,
            world_size=size,
            tp=tp,
            pp=pp,
            dp=dp,
            ep=dp * pcp * tp if enable_ep else 1,
            groups=groups,
            problems=tuple(problems),
            ring_assignment=ring_assignment,
        )


def _prepend_pythonpath(existing: str, entries: tuple[str, ...]) -> str:
    """Prepend ``entries`` (in order, deduplicated) ahead of colon-separated ``existing`` entries."""
    ordered = list(entries)
    for item in existing.split(":"):
        if item and item not in ordered:
            ordered.append(item)
    return ":".join(ordered)


class SglangAdapter(EngineAdapter):
    """First-class adapter for SGLang (``python3 -m sglang.launch_server``, shadow mounts, ``parallel_groups``)."""

    name = "sglang"
    display_name = "SGLang"
    nccl_so_path_var = "SGLANG_NCCL_SO_PATH"
    profile_args_key = "sglang_args"
    api_kind = "openai"
    supports_metrics = True
    supports_runtime_status = False
    fatal_health_markers = (
        "SchedulerDead",
        "EngineDead",
        "TokenizerManager is dead",
        "ProcessExitedException",
        "worker died",
    )

    def build_rank_command(
        self,
        image: dict[str, Any],
        facts: dict[str, Any] | None,
        arguments: list[str] | tuple[str, ...],
        *,
        rank: int,
        size: int,
        master: str,
        model_target: str = stock_image.MODEL_TARGET,
        api_port: int = stock_image.API_PORT,
        master_port: int = stock_image.MASTER_PORT,
        positions: list[int] | tuple[int, ...] | None = None,
        ring_only: bool = False,
    ) -> list[str]:
        entrypoint = (image.get("Config") or {}).get("Entrypoint") or []
        plan = stock_image.sglang_parallel_plan(arguments, size, positions=positions, ring_only=ring_only)
        distributed = [
            "--model-path", model_target,
            "--tp-size", str(plan.tp),
            "--nnodes", str(size),
            "--node-rank", str(rank),
            "--dist-init-addr", f"{master}:{master_port}",
            libsircl.CUSTOM_ALL_REDUCE_OFF,
        ]
        if plan.pp > 1 and not stock_image._has_flag(arguments, *stock_image.SGLANG_PP_FLAGS):
            distributed += ["--pp-size", str(plan.pp)]
        if plan.dp > 1 and not stock_image._has_flag(arguments, *stock_image.SGLANG_DP_FLAGS):
            distributed += ["--dp-size", str(plan.dp)]
        if plan.ep > 1 and not stock_image._has_flag(arguments, *stock_image.SGLANG_EP_FLAGS):
            distributed += ["--ep-size", str(plan.ep)]
        if rank == 0:
            distributed += ["--host", "0.0.0.0", "--port", str(api_port)]
        cli_arguments = (
            stock_image.sglang_rewrite_sircl_ep_arguments(arguments)
            if stock_image.sglang_uses_sircl_ep(arguments)
            else list(arguments)
        )
        return stock_image.sglang_command(entrypoint, [*distributed, *cli_arguments])

    def _extra_container_mounts(
        self,
        arguments: list[str] | tuple[str, ...],
        *,
        host_library: str,
        version: str,
        extra_env: dict[str, str] | None = None,
    ) -> tuple[Bind, ...]:
        if not stock_image.sglang_uses_sircl_ep(arguments, extra_env):
            return ()
        return (
            Bind(
                stock_image.ep_host_library_path(host_library, version),
                stock_image.ep_library_target(version),
                True,
            ),
            Bind(
                stock_image.ep_adapter_source(),
                stock_image.SGLANG_EP_ADAPTER_TARGET,
                True,
            ),
        )

    def build_env(
        self,
        image: dict[str, Any],
        facts: dict[str, Any] | None,
        *,
        rank: int,
        row: dict[str, Any],
        routes: dict[str, str],
        version: str,
        size: int | None = None,
        master: str | None = None,
        master_port: int = stock_image.MASTER_PORT,
        gid: int | None = None,
        gid_index: int | None = None,
        extra_env: dict[str, str] | None = None,
        arguments: list[str] | tuple[str, ...] | None = None,
    ) -> dict[str, str]:
        base = self._base_libsircl_env(image, row, routes, version, gid=gid, gid_index=gid_index)
        env = {
            **base,
            "SGLANG_NCCL_SO_PATH": stock_image.library_target(version),
            # SGLang unconditionally imports deep_ep at server startup; deep_ep.check_nccl_so scans
            # /proc/self/maps for the literal substring "libnccl" and crashes when only libsircl is mapped.
            "EP_SUPPRESS_NCCL_CHECK": "1",
        }
        uses_sircl_ep = stock_image.sglang_uses_sircl_ep(arguments, extra_env)
        sircl_py_entries = (
            stock_image.SGLANG_EP_BOOTSTRAP_PYTHONPATH,
            stock_image.SGLANG_EP_PYTHONPATH,
        )
        if (arguments and stock_image.sglang_needs_p2p_channels(arguments)) or uses_sircl_ep:
            env["LIBSIRCL_P2P_CHANNELS"] = "on"
        if uses_sircl_ep:
            env["SIRCL_EP_ALL2ALL"] = "1"
            env["SIRCL_EP_LIB"] = stock_image.ep_library_target(version)
            env["PYTHONPATH"] = _prepend_pythonpath(env.get("PYTHONPATH", ""), sircl_py_entries)
        if extra_env:
            env.update(extra_env)
            if uses_sircl_ep and "PYTHONPATH" in extra_env:
                env["PYTHONPATH"] = _prepend_pythonpath(env["PYTHONPATH"], sircl_py_entries)
        return env

    def health_endpoints(
        self,
        *,
        host: str = "127.0.0.1",
        port: int | None = stock_image.API_PORT,
        rank: int = 0,
    ) -> tuple[HealthEndpoint, ...]:
        if rank != 0 or port is None:
            return ()
        return (
            HealthEndpoint(path="/health", url=f"http://{host}:{port}/health", role="liveness"),
            HealthEndpoint(path="/health_generate", url=f"http://{host}:{port}/health_generate", role="readiness"),
            HealthEndpoint(path="/v1/models", url=f"http://{host}:{port}/v1/models", role="api"),
        )

    def health_probe_spec(
        self,
        *,
        host: str = "127.0.0.1",
        port: int | None = stock_image.API_PORT,
        rank: int = 0,
        api_url: str | None = None,
        health_url: str | None = None,
        environment: dict[str, str] | None = None,
    ) -> HealthProbeSpec:
        if rank != 0:
            return HealthProbeSpec(engine=self.name, mode="process", endpoints=())
        if api_url:
            base = _base_url(api_url)
            endpoints = (
                HealthEndpoint(path="/health", url=f"{base}/health", role="liveness"),
                HealthEndpoint(path="/health_generate", url=f"{base}/health_generate", role="readiness"),
                HealthEndpoint(path="/v1/models", url=f"{base}/v1/models", role="api"),
            )
        else:
            endpoints = self.health_endpoints(host=host, port=port, rank=rank)
        return HealthProbeSpec(
            engine=self.name,
            mode="http" if endpoints else "process",
            endpoints=endpoints,
            health_url=endpoints[0].url if endpoints else None,
            fatal_status_codes=(503,),
            fatal_body_markers=self.fatal_health_markers,
            bare_503_is_fatal=True,
        )

    def classify_health_response(
        self,
        status_code: int,
        body: str = "",
        *,
        assume_running: bool = False,
    ) -> HealthVerdict:
        if status_code == 200:
            return HealthVerdict(state="healthy", detail="SGLang server returned 200 OK", fatal=False)
        if status_code in (500, 503) and any(marker in body for marker in self.fatal_health_markers):
            return HealthVerdict(
                state="dead",
                detail=f"SGLang reported fatal runtime crash (HTTP {status_code})",
                fatal=True,
            )
        if status_code == 503 and assume_running and not body.strip():
            return HealthVerdict(
                state="dead",
                detail="HTTP 503 from /health: SGLang server has stopped",
                fatal=True,
            )
        if status_code == 503:
            return HealthVerdict(
                state="starting",
                detail="SGLang returned 503 (warming up or loading weights)",
                fatal=False,
            )
        return HealthVerdict(state="unhealthy", detail=f"SGLang health returned HTTP {status_code}", fatal=False)

    def memory_settle_contract(
        self,
        command: list[str] | tuple[str, ...] | None = None,
        *,
        environment: dict[str, str] | None = None,
    ) -> MemorySettleContract:
        return MemorySettleContract(
            engine=self.name,
            display_name=self.display_name,
            drop_caches=True,
            enforce_utilization=True,
            utilization_flags=("--mem-fraction-static",),
            kv_cache_bytes_flags=(),
            supports_sparkcache=False,
            requested_utilization=_float_flag(command, "--mem-fraction-static"),
            requested_kv_cache_bytes=None,
            pinned_bytes=0,
        )

    def validate_parallelism(
        self,
        arguments: list[str] | tuple[str, ...],
        *,
        size: int,
        positions: list[int] | tuple[int, ...] | None = None,
        ring_only: bool = False,
    ) -> ParallelValidation:
        problems = stock_image.sglang_parallel_problems(
            arguments, size, positions=positions, ring_only=ring_only,
        )
        try:
            plan = stock_image.sglang_parallel_plan(
                arguments, size, positions=positions, ring_only=ring_only,
            )
            return ParallelValidation(
                runtime=self.name,
                world_size=plan.world_size,
                tp=plan.tp,
                pp=plan.pp,
                dp=plan.dp,
                ep=plan.ep,
                groups=plan.groups,
                problems=tuple(problems),
                ring_assignment=plan.ring_assignment,
            )
        except stock_image.StockImageError as error:
            combined = list(problems)
            if not combined:
                combined.append(str(error))
            return ParallelValidation(
                runtime=self.name,
                world_size=size,
                tp=size,
                problems=tuple(combined),
            )


class GenericContainerAdapter(EngineAdapter):
    """Adapter for ExLlamaV3, custom PyTorch DDP/FSDP, or arbitrary NCCL containers over ``libsircl``.

    Injects ``LD_PRELOAD``, ``libnccl.so.2`` shadow mounts, and ``SIRCL_*`` /
    ``LIBSIRCL_*`` route variables without injecting any vLLM or SGLang CLI flags
    or environment variables.
    """

    name = "generic"
    display_name = "Generic"
    nccl_so_path_var = None
    profile_args_key = "container_args"
    api_kind = "process"
    supports_metrics = False
    supports_runtime_status = False

    def build_rank_command(
        self,
        image: dict[str, Any],
        facts: dict[str, Any] | None,
        arguments: list[str] | tuple[str, ...],
        *,
        rank: int,
        size: int,
        master: str,
        model_target: str = stock_image.MODEL_TARGET,
        api_port: int = stock_image.API_PORT,
        master_port: int = stock_image.MASTER_PORT,
        positions: list[int] | tuple[int, ...] | None = None,
        ring_only: bool = False,
    ) -> list[str]:
        # Pass the container's command/arguments through verbatim; never inject vLLM or SGLang flags.
        return list(arguments)

    def build_env(
        self,
        image: dict[str, Any],
        facts: dict[str, Any] | None,
        *,
        rank: int,
        row: dict[str, Any],
        routes: dict[str, str],
        version: str,
        size: int | None = None,
        master: str | None = None,
        master_port: int = stock_image.MASTER_PORT,
        gid: int | None = None,
        gid_index: int | None = None,
        extra_env: dict[str, str] | None = None,
        arguments: list[str] | tuple[str, ...] | None = None,
    ) -> dict[str, str]:
        env = self._base_libsircl_env(image, row, routes, version, gid=gid, gid_index=gid_index)
        env["RANK"] = str(rank)
        if size is not None:
            env["WORLD_SIZE"] = str(size)
        if master is not None:
            env["MASTER_ADDR"] = str(master)
            env["MASTER_PORT"] = str(master_port)
        if extra_env:
            env.update(extra_env)
        return env

    def health_endpoints(
        self,
        *,
        host: str = "127.0.0.1",
        port: int | None = None,
        rank: int = 0,
        health_url: str | None = None,
    ) -> tuple[HealthEndpoint, ...]:
        if rank != 0:
            return ()
        if health_url:
            parsed = urllib.parse.urlsplit(health_url)
            path = parsed.path or "/health"
            return (HealthEndpoint(path=path, url=health_url, role="liveness"),)
        if port is None:
            return ()
        return (HealthEndpoint(path="/health", url=f"http://{host}:{port}/health", role="liveness"),)

    def health_probe_spec(
        self,
        *,
        host: str = "127.0.0.1",
        port: int | None = None,
        rank: int = 0,
        api_url: str | None = None,
        health_url: str | None = None,
        environment: dict[str, str] | None = None,
    ) -> HealthProbeSpec:
        if rank != 0:
            return HealthProbeSpec(engine=self.name, mode="process", endpoints=())
        resolved_url = health_url or (environment or {}).get(HEALTH_URL_ENV) or None
        if resolved_url:
            endpoints = self.health_endpoints(rank=rank, health_url=resolved_url)
        elif port is not None:
            endpoints = self.health_endpoints(host=host, port=port, rank=rank)
        elif api_url:
            base = _base_url(api_url)
            endpoints = (HealthEndpoint(path="/health", url=f"{base}/health", role="liveness"),)
        else:
            endpoints = ()
        return HealthProbeSpec(
            engine=self.name,
            mode="http" if endpoints else "process",
            endpoints=endpoints,
            health_url=endpoints[0].url if endpoints else None,
            fatal_status_codes=(),
            fatal_body_markers=(),
            bare_503_is_fatal=False,
        )

    def classify_health_response(
        self,
        status_code: int,
        body: str = "",
        *,
        assume_running: bool = False,
    ) -> HealthVerdict:
        if 200 <= status_code < 300:
            return HealthVerdict(state="healthy", detail=f"endpoint returned HTTP {status_code}", fatal=False)
        if status_code == 503:
            return HealthVerdict(state="starting", detail="endpoint returned 503", fatal=False)
        return HealthVerdict(state="unhealthy", detail=f"endpoint returned HTTP {status_code}", fatal=False)

    def memory_settle_contract(
        self,
        command: list[str] | tuple[str, ...] | None = None,
        *,
        environment: dict[str, str] | None = None,
    ) -> MemorySettleContract:
        env = environment or {}
        drop = str(env.get(DROP_CACHES_ENV, "")).strip().lower() in ("1", "true", "yes")
        return MemorySettleContract(
            engine=self.name,
            display_name="generic container",
            drop_caches=drop,
            enforce_utilization=False,
            utilization_flags=(),
            kv_cache_bytes_flags=(),
            supports_sparkcache=False,
            requested_utilization=None,
            requested_kv_cache_bytes=None,
            pinned_bytes=0,
            skip_reason=None if drop else "generic container uses process liveness without managed KV-cache utilization",
        )

    def dashboard_summary(
        self,
        deployment: dict[str, Any] | None = None,
        status: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        summary = super().dashboard_summary(deployment, status)
        dep = deployment or {}
        has_http = bool(dep.get("health_url") or (dep.get("api_host") and dep.get("api_port")))
        summary["api_kind"] = "http" if has_http else "process"
        return summary

    def validate_parallelism(
        self,
        arguments: list[str] | tuple[str, ...],
        *,
        size: int,
        positions: list[int] | tuple[int, ...] | None = None,
        ring_only: bool = False,
    ) -> ParallelValidation:
        if not isinstance(size, int) or isinstance(size, bool) or size < 1:
            return ParallelValidation(
                runtime=self.name, world_size=0, tp=1,
                problems=(f"generic container parallelism requires a positive world size, got {size!r}",),
            )
        groups = (parallel_groups.Group("world", tuple(range(size))),)
        pos = list(range(size)) if positions is None else list(positions)
        try:
            ring_issues = parallel_groups.arc_problems(groups, pos)
            ring_assignment = parallel_groups.assignment(groups, size)
        except ValueError as error:
            return ParallelValidation(
                runtime=self.name, world_size=size, tp=size, groups=groups, problems=(str(error),),
            )
        problems = tuple(ring_issues) if ring_only else ()
        return ParallelValidation(
            runtime=self.name,
            world_size=size,
            tp=size,
            groups=groups,
            problems=problems,
            ring_assignment=ring_assignment,
        )


ADAPTERS: dict[str, EngineAdapter] = {
    "vllm": VllmAdapter(),
    "sglang": SglangAdapter(),
    "generic": GenericContainerAdapter(),
}


def get_engine_adapter(engine_name: str) -> EngineAdapter:
    """Return the registered ``EngineAdapter`` for ``engine_name`` (``vllm``, ``sglang``, ``generic``)."""
    if not isinstance(engine_name, str):
        raise ValueError(f"Unknown engine adapter: {engine_name!r}; expected one of {', '.join(sorted(ADAPTERS))}")
    key = engine_name.strip().lower()
    adapter = ADAPTERS.get(key)
    if adapter is None:
        raise ValueError(f"Unknown engine adapter: {engine_name!r}; expected one of {', '.join(sorted(ADAPTERS))}")
    return adapter


def adapter_for_facts(facts: dict[str, Any] | None) -> EngineAdapter:
    """Select the ``EngineAdapter`` corresponding to ``stock_image.framework(facts)``."""
    detected = stock_image.framework(facts)
    if detected == "both":
        raise stock_image.StockImageError("the image has both vllm and sglang packages; select one serving runtime")
    return get_engine_adapter(detected or "generic")


def _engine_from_command(command: list[str] | tuple[str, ...]) -> str | None:
    """Infer an engine name from a container command argv, or None when ambiguous/empty."""
    tokens = [str(item) for item in command if item is not None]
    if not tokens:
        return None
    joined = " ".join(tokens).lower()
    if any(
        marker in joined
        for marker in ("sglang", "--mem-fraction-static", "--dist-init-addr", "--tp-size", "--ep-size")
    ):
        return "sglang"
    first_name = PurePosixPath(tokens[0]).name.lower()
    if (
        first_name in ("vllm", "serve")
        or any(
            PurePosixPath(tok).name.lower() == "vllm"
            or tok.startswith(("--gpu-memory-utilization", "--kv-cache-memory-bytes", "--kv-transfer-config", "--headless"))
            for tok in tokens
        )
    ):
        return "vllm"
    return "generic"


def _engine_from_env(environment: dict[str, Any]) -> str | None:
    keys = {str(k) for k in environment}
    if "SGLANG_NCCL_SO_PATH" in keys or any(k.startswith("SGLANG_") for k in keys):
        return "sglang"
    if any(k in keys for k in ("VLLM_NCCL_SO_PATH", "VLLM_HOST_IP", "VLLM_PLUGINS")):
        return "vllm"
    if HEALTH_URL_ENV in keys or ({"RANK", "WORLD_SIZE"} <= keys):
        return "generic"
    return None


def _normalize_engine_name(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    low = value.strip().lower()
    if low in ADAPTERS:
        return low
    if low in ("unknown", "gpu-job", "custom", "torch", "pytorch", "exllamav3"):
        return "generic"
    return None


def detect_engine(deployment_or_facts: Any = None) -> EngineAdapter:
    """Resolve the ``EngineAdapter`` for a deployment lock, site row, stock plan, probe facts, or command.

    Resolution order:
    1. An existing ``EngineAdapter`` instance.
    2. An explicit engine name string (``vllm``, ``sglang``, ``generic``; ``unknown`` maps to ``generic``).
    3. Explicit metadata fields on a dict: ``engine``, ``framework``, ``labels["io.sparkring.engine"]``,
       ``selection["engine"]``, ``stock["engine"]``, or ``launch["engine"]``.
    4. Stock-image probe facts (``vllm`` / ``sglang`` / ``torch`` / ``library`` keys).
    5. Container command tokens (``command`` / ``argv``, or a bare list/tuple of tokens).
    6. Container environment hints (``SGLANG_*``, ``VLLM_*``, ``SPARKRING_HEALTH_URL``).
    7. Default ``VllmAdapter`` for legacy deployments that carry no engine metadata.
    """
    if isinstance(deployment_or_facts, EngineAdapter):
        return deployment_or_facts
    if deployment_or_facts is None:
        return ADAPTERS["vllm"]
    if isinstance(deployment_or_facts, str):
        normalized = _normalize_engine_name(deployment_or_facts)
        if normalized is not None:
            return ADAPTERS[normalized]
        inferred = _engine_from_command(deployment_or_facts.split())
        return ADAPTERS[inferred or "vllm"]
    if isinstance(deployment_or_facts, (list, tuple)):
        inferred = _engine_from_command(deployment_or_facts)
        return ADAPTERS[inferred or "vllm"]
    if not isinstance(deployment_or_facts, dict):
        return ADAPTERS["vllm"]

    # 1. Explicit engine/framework fields (most authoritative)
    candidates = [
        deployment_or_facts.get("engine"),
        deployment_or_facts.get("framework"),
    ]
    for nested_key in ("stock", "selection", "launch"):
        nested = deployment_or_facts.get(nested_key)
        if isinstance(nested, dict):
            candidates.append(nested.get("engine"))
            candidates.append(nested.get("framework"))
    labels = deployment_or_facts.get("labels")
    if isinstance(labels, dict):
        candidates.append(labels.get(ENGINE_LABEL))
    for raw in candidates:
        normalized = _normalize_engine_name(raw)
        if normalized is not None:
            return ADAPTERS[normalized]

    # 2. Probe facts record (from stock_image_probe)
    if any(key in deployment_or_facts for key in ("vllm", "sglang", "torch", "library")):
        return adapter_for_facts(deployment_or_facts)

    # 3. Container command tokens
    for cmd_key in ("command", "argv"):
        cmd = deployment_or_facts.get(cmd_key)
        if isinstance(cmd, (list, tuple)) and cmd:
            inferred = _engine_from_command(cmd)
            if inferred is not None:
                return ADAPTERS[inferred]

    # 4. Container environment hints
    for env_key in ("environment", "env"):
        env = deployment_or_facts.get(env_key)
        if isinstance(env, dict) and env:
            inferred = _engine_from_env(env)
            if inferred is not None:
                return ADAPTERS[inferred]

    # 5. Legacy deployment records without engine metadata default to vLLM
    return ADAPTERS["vllm"]
