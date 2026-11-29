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
from pathlib import PurePosixPath
from typing import Any

from runtime.common import libsircl, parallel_groups, stock_image, transport
from runtime.common.container_spec import Bind, ContainerSpec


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


class EngineAdapter(ABC):
    """Protocol/ABC for engine-specific launch, NCCL injection, health, and parallelism checks."""

    name: str
    nccl_so_path_var: str | None = None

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
    def classify_health_response(self, status_code: int, body: str = "") -> HealthVerdict:
        """Classify an HTTP health check response into healthy/starting/unhealthy/dead."""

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
        )
        mounts: list[Bind] = list(injection.mounts)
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
            },
        )


class VllmAdapter(EngineAdapter):
    """Adapter for vLLM serving runtimes (``vllm serve``, ``VLLM_PLUGINS``, ``--headless``)."""

    name = "vllm"
    nccl_so_path_var = "VLLM_NCCL_SO_PATH"
    profile_args_key = "vllm_args"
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

    def classify_health_response(self, status_code: int, body: str = "") -> HealthVerdict:
        if status_code == 200:
            return HealthVerdict(state="healthy", detail="vLLM /health returned 200 OK", fatal=False)
        if status_code in (500, 503) and ("EngineDeadError" in body or "EngineCore encountered an issue" in body):
            return HealthVerdict(
                state="dead",
                detail=f"vLLM reported fatal EngineDeadError (HTTP {status_code})",
                fatal=True,
            )
        if status_code == 503:
            return HealthVerdict(
                state="starting",
                detail="vLLM /health returned 503 (starting or temporarily unavailable)",
                fatal=False,
            )
        return HealthVerdict(state="unhealthy", detail=f"vLLM health returned HTTP {status_code}", fatal=False)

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


class SglangAdapter(EngineAdapter):
    """First-class adapter for SGLang (``python3 -m sglang.launch_server``, shadow mounts, ``parallel_groups``)."""

    name = "sglang"
    nccl_so_path_var = "SGLANG_NCCL_SO_PATH"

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
        if plan.ep > 1 and not stock_image._has_flag(arguments, *stock_image.SGLANG_EP_FLAGS):
            distributed += ["--ep-size", str(plan.ep)]
        if rank == 0:
            distributed += ["--host", "0.0.0.0", "--port", str(api_port)]
        return stock_image.sglang_command(entrypoint, [*distributed, *arguments])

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
    ) -> dict[str, str]:
        base = self._base_libsircl_env(image, row, routes, version, gid=gid, gid_index=gid_index)
        env = {
            **base,
            "SGLANG_NCCL_SO_PATH": stock_image.library_target(version),
            # SGLang unconditionally imports deep_ep at server startup; deep_ep.check_nccl_so scans
            # /proc/self/maps for the literal substring "libnccl" and crashes when only libsircl is mapped.
            "EP_SUPPRESS_NCCL_CHECK": "1",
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
            HealthEndpoint(path="/health_generate", url=f"http://{host}:{port}/health_generate", role="readiness"),
            HealthEndpoint(path="/v1/models", url=f"http://{host}:{port}/v1/models", role="api"),
        )

    def classify_health_response(self, status_code: int, body: str = "") -> HealthVerdict:
        if status_code == 200:
            return HealthVerdict(state="healthy", detail="SGLang server returned 200 OK", fatal=False)
        if status_code in (500, 503) and any(
            marker in body for marker in ("SchedulerDead", "EngineDead", "TokenizerManager is dead")
        ):
            return HealthVerdict(
                state="dead",
                detail=f"SGLang reported fatal runtime crash (HTTP {status_code})",
                fatal=True,
            )
        if status_code == 503:
            return HealthVerdict(
                state="starting",
                detail="SGLang returned 503 (warming up or loading weights)",
                fatal=False,
            )
        return HealthVerdict(state="unhealthy", detail=f"SGLang health returned HTTP {status_code}", fatal=False)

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
    nccl_so_path_var = None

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
    ) -> tuple[HealthEndpoint, ...]:
        if rank != 0 or port is None:
            return ()
        return (HealthEndpoint(path="/health", url=f"http://{host}:{port}/health", role="liveness"),)

    def classify_health_response(self, status_code: int, body: str = "") -> HealthVerdict:
        if 200 <= status_code < 300:
            return HealthVerdict(state="healthy", detail=f"endpoint returned HTTP {status_code}", fatal=False)
        if status_code == 503:
            return HealthVerdict(state="starting", detail="endpoint returned 503", fatal=False)
        return HealthVerdict(state="unhealthy", detail=f"endpoint returned HTTP {status_code}", fatal=False)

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
