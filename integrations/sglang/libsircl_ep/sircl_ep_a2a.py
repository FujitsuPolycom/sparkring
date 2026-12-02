"""Opt-in SIRCL-EP GPU-driven MoE All-to-All adapter for SGLang over ``libsircl_ep.so``.

Activated only when explicitly requested via ``--moe-a2a-backend sircl`` in SparkRing's
SGLang stock-image planner or ``SIRCL_EP_ALL2ALL=1`` in the container environment.
Importing this module never requires SGLang or CUDA so CPU-only test environments and
default SGLang deployments remain unaffected.

Wraps the three C entry points of ``spark_transport/libsircl/include/sircl_ep.h`` over
``ctypes`` with explicit ``argtypes``/``restype`` bindings and ``ncclResult_t`` error
translation:

- ``sirclEpWorkspaceBytes(world, max_tokens, hidden_bytes) -> size_t``
- ``sirclEpDispatch(...) -> ncclResult_t``
- ``sirclEpCombine(...) -> ncclResult_t``

Two exchange modes share the same ``libsircl_ep.so`` entry points:

``dynamic`` (default)
    Every rank synchronizes the per-step capacity ``max_tokens = max(per_rank_tokens, 1)``
    via a rank-uniform size exchange before dispatching, so no padded rows are wasted
    beyond the largest rank's batch. Because the size exchange reads a host-visible count,
    it is not CUDA-graph capturable.

``static`` (``SIRCL_EP_STATIC_A2A=1``)
    Uses a single run-wide constant capacity ``SIRCL_EP_STATIC_A2A_MAX_TOKENS`` (capped by
    ``SIRCL_EP_MAX_TOKENS``) and reuses grow-only device buffers from an arena. Dispatch
    and combine perform no collective, no host synchronization, and no device allocation
    during CUDA graph capture. All ranks MUST pass the same ``max_tokens`` stride on a
    given layer: during CUDA graph capture ranks capture identical batch sizes in lockstep;
    on eager steps static mode is used only when rank-uniform CPU metadata proves every
    rank's token count fits within ``SIRCL_EP_STATIC_A2A_MAX_TOKENS``, otherwise every
    rank takes the dynamic path together.
"""
from __future__ import annotations

import atexit
import ctypes
from dataclasses import dataclass
import inspect
import logging
import os
from pathlib import Path
import weakref
from typing import Any, Callable

try:
    import torch
except ImportError:  # pragma: no cover - CPU tests with torch skip this branch
    torch = None  # type: ignore[assignment]

logger = logging.getLogger("sglang.libsircl_ep")

# Environment controls (aligned with integrations/vllm/libsircl/sircl_ep_all2all.py).
ENV_FLAG = "SIRCL_EP_ALL2ALL"
ENV_EP_LIB = "SIRCL_EP_LIB"
ENV_SGLANG_NCCL_SO_PATH = "SGLANG_NCCL_SO_PATH"
ENV_MAX_TOKENS = "SIRCL_EP_MAX_TOKENS"
ENV_PREALLOC_TOKENS = "SIRCL_EP_PREALLOC_TOKENS"
ENV_STATIC_A2A = "SIRCL_EP_STATIC_A2A"
ENV_STATIC_MAX_TOKENS = "SIRCL_EP_STATIC_A2A_MAX_TOKENS"
ENV_MAX_RETIRED_BUFFERS = "SIRCL_EP_MAX_RETIRED_BUFFERS"
ENV_MAX_RETIRED_BYTES = "SIRCL_EP_MAX_RETIRED_BYTES"

DEFAULT_MAX_TOKENS = 4096
DEFAULT_PREALLOC_TOKENS = 512
DEFAULT_STATIC_MAX_TOKENS = 96
DEFAULT_MAX_RETIRED_BUFFERS = 16
DEFAULT_MAX_RETIRED_BYTES = 256 * 1024 * 1024

# Kernel / bridge invariants from spark_transport/libsircl/src/ep.c and engine_p2p.c.
SIRCL_EP_MIN_WORLD = 3
SIRCL_EP_MAX_WORLD = 8
SIRCL_EP_MAX_TOPK = 16
SIRCL_EP_PACK_BYTES = 16

STATS_TAG = "SIRCL_EP_STATS"
STATS_INTERVAL = 5000

# ncclResult_t enum from spark_transport/libsircl/include/nccl.h
NCCL_SUCCESS = 0
NCCL_RESULT_NAMES: dict[int, str] = {
    0: "ncclSuccess",
    1: "ncclUnhandledCudaError",
    2: "ncclSystemError",
    3: "ncclInternalError",
    4: "ncclInvalidArgument",
    5: "ncclInvalidUsage",
    6: "ncclRemoteError",
    7: "ncclInProgress",
    8: "ncclTimeout",
}

# ncclDataType_t enum from spark_transport/libsircl/include/nccl.h
NCCL_FLOAT16 = 6
NCCL_FLOAT32 = 7
NCCL_BFLOAT16 = 9

if torch is not None:
    TORCH_TO_NCCL_DTYPE: dict[Any, int] = {
        torch.float16: NCCL_FLOAT16,
        torch.float32: NCCL_FLOAT32,
        torch.bfloat16: NCCL_BFLOAT16,
    }
else:  # pragma: no cover
    TORCH_TO_NCCL_DTYPE = {}

_INSTALLED = False
_LIVE_DISPATCHERS: "weakref.WeakSet[Any]" = weakref.WeakSet()
_ATEXIT_REGISTERED = False


class SirclEpError(RuntimeError):
    """Structured error raised when ``libsircl_ep.so`` fails or a contract invariant is violated."""

    def __init__(self, message: str, *, rc: int | None = None, result_name: str | None = None):
        super().__init__(message)
        self.rc = rc
        self.result_name = result_name


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in ("1", "true", "on", "yes")


def enabled(environ: dict[str, str] | os._Environ[str] | None = None) -> bool:
    """Return True when ``SIRCL_EP_ALL2ALL`` explicitly opts into the SIRCL-EP adapter."""
    env = os.environ if environ is None else environ
    return _truthy(env.get(ENV_FLAG))


def static_enabled(environ: dict[str, str] | os._Environ[str] | None = None) -> bool:
    """Return True when ``SIRCL_EP_STATIC_A2A`` enables constant-stride static arena mode."""
    env = os.environ if environ is None else environ
    return _truthy(env.get(ENV_STATIC_A2A))


def _parse_int_env(
    name: str,
    default: int,
    environ: dict[str, str] | os._Environ[str] | None = None,
) -> int:
    env = os.environ if environ is None else environ
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        return val if val > 0 else default
    except ValueError:
        return default


def shared_capacity(bound: int, cap: int) -> int:
    """Return the rank-uniform static capacity ``cap`` when ``0 < bound <= cap``, else ``0``.

    ``max_tokens`` is the row stride of every rank's slice in both ``sirclEpDispatch`` and
    ``sirclEpCombine``. Using a single run-wide constant guarantees every rank selects the
    same stride on eager steps and across CUDA graph replays of different batch sizes.
    """
    return cap if cap > 0 and 0 < bound <= cap else 0


def nccl_result_name(rc: int) -> str:
    """Translate an integer ``ncclResult_t`` code to its symbolic NCCL enum name."""
    return NCCL_RESULT_NAMES.get(int(rc), f"ncclUnknownResult({rc})")


def format_nccl_error(rc: int, nccl_lib: Any = None, comm: Any = None) -> str:
    """Format an ``ncclResult_t`` code with optional ``ncclGetErrorString`` and ``ncclGetLastError``."""
    name = nccl_result_name(rc)
    parts = [f"{name} ({int(rc)})"]
    if nccl_lib is not None and hasattr(nccl_lib, "ncclGetErrorString"):
        try:
            raw_err = nccl_lib.ncclGetErrorString(int(rc))
            if raw_err:
                text = raw_err.decode("utf-8", errors="replace") if isinstance(raw_err, bytes) else str(raw_err)
                if text and text.lower() != name.lower():
                    parts.append(text)
        except Exception:
            pass
    if nccl_lib is not None and hasattr(nccl_lib, "ncclGetLastError"):
        try:
            raw_last = nccl_lib.ncclGetLastError(comm)
            if raw_last:
                last = raw_last.decode("utf-8", errors="replace") if isinstance(raw_last, bytes) else str(raw_last)
                if last:
                    parts.append(last)
        except Exception:
            pass
    return ": ".join(parts)


def has_ep_symbols(lib: Any) -> bool:
    """Return True when ``lib`` exposes all three ``sirclEp*`` C entry points."""
    return bool(
        hasattr(lib, "sirclEpWorkspaceBytes")
        and hasattr(lib, "sirclEpDispatch")
        and hasattr(lib, "sirclEpCombine")
    )


def bind_ep_prototypes(lib: Any, nccl_lib: Any = None) -> bool:
    """Bind exact ``ctypes`` ``argtypes`` and ``restype`` for ``sircl_ep.h`` symbols."""
    if not has_ep_symbols(lib):
        return False
    if not getattr(lib, "_sircl_ep_bound", False):
        lib.sirclEpWorkspaceBytes.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_size_t]
        lib.sirclEpWorkspaceBytes.restype = ctypes.c_size_t

        lib.sirclEpDispatch.argtypes = [
            ctypes.c_void_p,  # hidden_in
            ctypes.c_void_p,  # topk_ids_in
            ctypes.c_void_p,  # topk_weights_in
            ctypes.c_void_p,  # hidden_out
            ctypes.c_void_p,  # topk_ids_out
            ctypes.c_void_p,  # topk_weights_out
            ctypes.c_void_p,  # recv_counts_out
            ctypes.c_void_p,  # workspace
            ctypes.c_size_t,  # workspace_bytes
            ctypes.c_int,     # num_tokens
            ctypes.c_int,     # max_tokens
            ctypes.c_size_t,  # hidden_bytes
            ctypes.c_int,     # top_k
            ctypes.c_int,     # num_experts
            ctypes.c_void_p,  # comm
            ctypes.c_void_p,  # stream
        ]
        lib.sirclEpDispatch.restype = ctypes.c_int

        lib.sirclEpCombine.argtypes = [
            ctypes.c_void_p,  # expert_out_in
            ctypes.c_void_p,  # hidden_out
            ctypes.c_void_p,  # workspace
            ctypes.c_size_t,  # workspace_bytes
            ctypes.c_int,     # num_tokens
            ctypes.c_int,     # max_tokens
            ctypes.c_size_t,  # hidden_dim
            ctypes.c_int,     # datatype
            ctypes.c_void_p,  # comm
            ctypes.c_void_p,  # stream
        ]
        lib.sirclEpCombine.restype = ctypes.c_int
        lib._sircl_ep_bound = True

    err_lib = nccl_lib if nccl_lib is not None else lib
    if hasattr(err_lib, "ncclGetLastError"):
        err_lib.ncclGetLastError.argtypes = [ctypes.c_void_p]
        err_lib.ncclGetLastError.restype = ctypes.c_char_p
    if hasattr(err_lib, "ncclGetErrorString"):
        err_lib.ncclGetErrorString.argtypes = [ctypes.c_int]
        err_lib.ncclGetErrorString.restype = ctypes.c_char_p
    return True


def _ep_library_candidates(
    nccl_lib: Any = None,
    environ: dict[str, str] | os._Environ[str] | None = None,
) -> list[str]:
    env = os.environ if environ is None else environ
    candidates: list[str] = []
    seen: set[str] = set()

    def _add_siblings(raw_path: str) -> None:
        if not raw_path:
            return
        lib_path = Path(raw_path)
        if lib_path.parent != Path(".") or os.sep in raw_path or "/" in raw_path:
            bases = [lib_path]
            try:
                real = Path(os.path.realpath(raw_path))
                if real != lib_path:
                    bases.append(real)
            except OSError:
                pass
            for base in bases:
                # Try versioned sibling when base is libsircl.so.<version>, plus unversioned libsircl_ep.so.
                names: list[str] = []
                if base.name.startswith("libsircl.so."):
                    suffix = base.name[len("libsircl.so."):]
                    names.append(f"libsircl_ep.so.{suffix}")
                names.append("libsircl_ep.so")
                for name in names:
                    sibling = str(base.with_name(name))
                    if sibling not in seen:
                        seen.add(sibling)
                        candidates.append(sibling)

    raw_name = getattr(nccl_lib, "_name", "") if nccl_lib is not None else ""
    if isinstance(raw_name, str):
        _add_siblings(raw_name)
    _add_siblings(env.get(ENV_SGLANG_NCCL_SO_PATH, "").strip())

    if "libsircl_ep.so" not in seen:
        candidates.append("libsircl_ep.so")
    return candidates


def load_ep_library(
    nccl_lib: Any = None,
    environ: dict[str, str] | os._Environ[str] | None = None,
    loader: Callable[[str], Any] = ctypes.CDLL,
) -> Any:
    """Load and bind companion ``libsircl_ep.so`` (fail-closed if missing or incomplete).

    Resolution order:
    1. ``SIRCL_EP_LIB`` when set (exact path; fails closed if missing or incomplete).
    2. Sibling ``libsircl_ep.so.<version>`` / ``libsircl_ep.so`` beside ``nccl_lib`` or
       ``SGLANG_NCCL_SO_PATH`` (and their realpaths).
    3. Dynamic linker search path (``libsircl_ep.so``).
    """
    env = os.environ if environ is None else environ
    explicit = env.get(ENV_EP_LIB, "").strip()
    if explicit:
        try:
            ep_lib = loader(explicit)
        except OSError as exc:
            raise SirclEpError(
                f"SIRCL-EP companion library {ENV_EP_LIB}={explicit!r} could not be loaded: {exc}"
            ) from exc
        if not bind_ep_prototypes(ep_lib, nccl_lib=nccl_lib):
            raise SirclEpError(
                f"SIRCL-EP companion library {ENV_EP_LIB}={explicit!r} lacks "
                "sirclEpWorkspaceBytes/sirclEpDispatch/sirclEpCombine"
            )
        return ep_lib

    errors: list[str] = []
    candidates = _ep_library_candidates(nccl_lib=nccl_lib, environ=env)
    for candidate in candidates:
        if candidate != "libsircl_ep.so" and not Path(candidate).exists():
            errors.append(f"{candidate} (not found)")
            continue
        try:
            ep_lib = loader(candidate)
        except OSError as exc:
            errors.append(f"{candidate} ({exc})")
            continue
        if not bind_ep_prototypes(ep_lib, nccl_lib=nccl_lib):
            raise SirclEpError(
                f"SIRCL-EP companion library {candidate!r} lacks "
                "sirclEpWorkspaceBytes/sirclEpDispatch/sirclEpCombine"
            )
        return ep_lib

    searched = ", ".join(errors) if errors else ", ".join(candidates)
    raise SirclEpError(
        "SIRCL-EP requires companion library libsircl_ep.so (split from libnccl.so.2), "
        f"but it could not be loaded (searched: {searched}); set {ENV_EP_LIB}=/path/to/libsircl_ep.so "
        "or place libsircl_ep.so beside libsircl.so"
    )


def _log_at_exit() -> None:
    for dispatcher in list(_LIVE_DISPATCHERS):
        try:
            dispatcher.log_stats("atexit")
        except Exception:
            continue


def _register_for_exit(dispatcher: Any) -> None:
    global _ATEXIT_REGISTERED
    try:
        _LIVE_DISPATCHERS.add(dispatcher)
    except TypeError:
        return
    if not _ATEXIT_REGISTERED:
        _ATEXIT_REGISTERED = True
        atexit.register(_log_at_exit)


def _is_linear_expert_map(expert_map: Any, world: int, rank: int) -> bool:
    if torch is None:
        return False
    if expert_map.ndim != 1 or expert_map.dtype != torch.int32:
        return False
    num_experts = int(expert_map.numel())
    if num_experts < world or (num_experts % world) != 0:
        return False
    per_rank = num_experts // world
    expected = torch.full((num_experts,), -1, dtype=torch.int32, device=expert_map.device)
    lo = rank * per_rank
    expected[lo : lo + per_rank] = torch.arange(per_rank, dtype=torch.int32, device=expert_map.device)
    return bool(torch.equal(expert_map, expected))


class _EpArena:
    """Grow-only device buffers for one exchange geometry: ``(world, hidden_dim, dtype, top_k, device)``.

    ``hidden`` / ``ids`` / ``weights`` hold ``world * max_tokens`` rows: peer ``p`` occupies
    rows ``[p * max_tokens, (p + 1) * max_tokens)``, with routed tokens first and padded
    tail rows masked by the kernel to a non-local expert ID and zero weight.
    ``combine_out`` holds ``max_tokens`` rows for this rank's own reduced tokens.
    """

    __slots__ = (
        "world",
        "hidden_dim",
        "dtype",
        "top_k",
        "device",
        "rows",
        "combine_rows",
        "hidden",
        "ids",
        "weights",
        "combine_out",
        "counts",
    )

    def __init__(self, world: int, hidden_dim: int, dtype: Any, top_k: int, device: Any):
        self.world = world
        self.hidden_dim = hidden_dim
        self.dtype = dtype
        self.top_k = top_k
        self.device = device
        self.rows = 0
        self.combine_rows = 0
        self.hidden: Any = None
        self.ids: Any = None
        self.weights: Any = None
        self.combine_out: Any = None
        self.counts = torch.empty((world,), dtype=torch.int32, device=device)

    def covers(self, rows: int, combine_rows: int) -> bool:
        return rows <= self.rows and combine_rows <= self.combine_rows

    def grow(self, rows: int, combine_rows: int) -> list[Any]:
        """Allocate buffers covering these row counts; return displaced tensors to retire."""
        displaced: list[Any] = []
        if rows > self.rows:
            displaced += [t for t in (self.hidden, self.ids, self.weights) if t is not None]
            self.hidden = torch.empty((rows, self.hidden_dim), dtype=self.dtype, device=self.device)
            self.ids = torch.empty((rows, self.top_k), dtype=torch.int32, device=self.device)
            self.weights = torch.empty((rows, self.top_k), dtype=torch.float32, device=self.device)
            self.rows = rows
        if combine_rows > self.combine_rows:
            if self.combine_out is not None:
                displaced.append(self.combine_out)
            self.combine_out = torch.empty((combine_rows, self.hidden_dim), dtype=self.dtype, device=self.device)
            self.combine_rows = combine_rows
        return displaced


@dataclass(frozen=True)
class SirclEpCommunicator:
    """Normalized view of a PyNccl / ``libsircl`` communicator for an EP process group."""

    nccl_lib: Any
    comm: Any
    world_size: int
    rank: int
    cpu_group: Any = None
    ep_group: Any = None


def resolve_sglang_communicator(ep_group: Any = None) -> SirclEpCommunicator | None:
    """Extract a ``SirclEpCommunicator`` from an SGLang ``GroupCoordinator`` or active EP group."""
    group = ep_group
    if group is None:
        try:
            from sglang.srt.distributed.parallel_state import get_moe_ep_group

            group = get_moe_ep_group()
        except Exception:
            return None
    if group is None:
        return None
    if isinstance(group, SirclEpCommunicator):
        return group

    dcomm = getattr(group, "device_communicator", None)
    pynccl = getattr(dcomm, "pynccl_comm", None) if dcomm is not None else getattr(group, "pynccl_comm", None)
    if pynccl is None or getattr(pynccl, "disabled", False):
        return None
    nccl_wrap = getattr(pynccl, "nccl", None)
    nccl_lib = getattr(nccl_wrap, "lib", None) if nccl_wrap is not None else None
    comm = getattr(pynccl, "comm", None)
    if nccl_lib is None or comm is None:
        return None

    world_size = int(getattr(pynccl, "world_size", getattr(group, "world_size", 0)))
    rank = int(getattr(pynccl, "rank", getattr(group, "rank_in_group", getattr(group, "rank", 0))))
    cpu_group = getattr(group, "cpu_group", None)
    return SirclEpCommunicator(
        nccl_lib=nccl_lib,
        comm=comm,
        world_size=world_size,
        rank=rank,
        cpu_group=cpu_group,
        ep_group=group,
    )


@dataclass(frozen=True)
class SirclEpDispatchOutput:
    """Structured result of ``SirclEpA2ADispatcher.dispatch``."""

    hidden_states: Any
    topk_ids: Any
    topk_weights: Any
    recv_counts: Any
    num_tokens: int
    max_tokens: int
    used_sircl: bool = True
    is_static: bool = False
    fallback_output: Any = None

    def as_tuple(self) -> tuple[Any, Any, Any]:
        """Return ``(hidden_states, topk_weights, topk_ids)``."""
        return (self.hidden_states, self.topk_weights, self.topk_ids)


@dataclass
class _ActiveEpCall:
    used_sircl: bool
    num_tokens: int = 0
    max_tokens: int = 0
    hidden_dim: int = 0
    dtype: Any = None
    device: Any = None
    lib: Any = None
    nccl_lib: Any = None
    comm: Any = None
    arena: _EpArena | None = None
    workspace: Any = None
    workspace_bytes: int = 0
    static: bool = False
    rank: int = 0
    world: int = 0


def _extract_topk_tensors(
    topk_output: Any,
    topk_ids: Any,
    topk_weights: Any,
) -> tuple[Any, Any]:
    """Accept either explicit ``(topk_ids, topk_weights)`` or SGLang's ``topk_output`` object."""
    if topk_output is not None:
        if topk_ids is None:
            topk_ids = getattr(topk_output, "topk_ids", None)
        if topk_weights is None:
            topk_weights = getattr(topk_output, "topk_weights", None)
    return topk_ids, topk_weights


def _sglang_shared_tokens_from_forward_batch() -> int | None:
    """Read a rank-uniform token count upper bound from SGLang's active forward batch, if present."""
    try:
        from sglang.srt.model_executor.forward_batch_info import get_forward_batch  # type: ignore

        batch = get_forward_batch()
    except Exception:
        return None
    if batch is None:
        return None
    bound = 0
    for attr in ("global_num_tokens_cpu", "global_num_tokens_for_logprob_cpu"):
        value = getattr(batch, attr, None)
        if value is None:
            continue
        if hasattr(value, "device") and getattr(value.device, "type", "cpu") != "cpu":
            return None
        try:
            if isinstance(value, (list, tuple)):
                if value:
                    bound = max(bound, max(int(v) for v in value))
            elif hasattr(value, "max"):
                bound = max(bound, int(value.max()))
            else:
                bound = max(bound, int(value))
        except Exception:
            return None
    return bound or None


class SirclEpA2ADispatcher:
    """Opt-in SGLang MoE All-to-All dispatcher backed by ``libsircl_ep.so``.

    Parameters
    ----------
    communicator:
        A ``SirclEpCommunicator`` or SGLang ``GroupCoordinator`` carrying ``pynccl_comm``.
    num_experts:
        Total global expert count across all EP ranks (must be a positive multiple of
        ``world_size``). Can also be overridden per-call on ``dispatch``.
    ep_lib:
        Optional pre-loaded ``ctypes.CDLL`` (or test fake) exporting
        ``sirclEpWorkspaceBytes``, ``sirclEpDispatch``, and ``sirclEpCombine``. When
        omitted, resolved lazily via ``load_ep_library``.
    size_exchanger:
        Optional callable ``(num_tokens: int) -> Sequence[int]`` returning every rank's
        token count for dynamic mode. When omitted, falls back to ``torch.distributed``
        all-gather on ``communicator.cpu_group`` when initialized.
    shared_tokens_provider:
        Optional callable ``() -> int | None`` returning a rank-uniform CPU upper bound
        on token count for eager static-mode eligibility.
    fallback:
        Optional fallback dispatcher implementing ``dispatch(...)`` and ``combine(...)``.
        When provided and ``strict=False``, ineligible calls (for example ``world_size == 2``,
        unsupported dtypes, non-linear expert maps, or capacities above ``max_tokens_cap``)
        and first-call ``sirclEpDispatch`` refusals fall back cleanly.
    strict:
        When True (or when ``fallback is None``), ineligible calls raise ``SirclEpError``
        with an explicit diagnostic instead of delegating to a fallback.
    environ:
        Optional environment mapping used to read ``SIRCL_EP_*`` tuning variables.
    """

    def __init__(
        self,
        communicator: SirclEpCommunicator | Any = None,
        *,
        num_experts: int | None = None,
        ep_lib: Any = None,
        size_exchanger: Callable[[int], Any] | None = None,
        shared_tokens_provider: Callable[[], int | None] | None = None,
        fallback: Any = None,
        strict: bool = False,
        environ: dict[str, str] | os._Environ[str] | None = None,
        static_mode: bool | None = None,
        static_max_tokens: int | None = None,
        max_tokens_cap: int | None = None,
        prealloc_tokens: int | None = None,
    ):
        if torch is None:
            raise SirclEpError("SirclEpA2ADispatcher requires PyTorch to manage device tensors")
        self._communicator_source = communicator
        self._num_experts = num_experts
        self._ep_lib = ep_lib
        self._size_exchanger = size_exchanger
        self._shared_tokens_provider = shared_tokens_provider or _sglang_shared_tokens_from_forward_batch
        self._fallback = fallback
        self._strict = bool(strict)
        self._environ = dict(environ) if environ is not None else None

        self._max_tokens_cap = (
            int(max_tokens_cap)
            if max_tokens_cap is not None
            else _parse_int_env(ENV_MAX_TOKENS, DEFAULT_MAX_TOKENS, self._environ)
        )
        self._prealloc_tokens = (
            int(prealloc_tokens)
            if prealloc_tokens is not None
            else _parse_int_env(ENV_PREALLOC_TOKENS, DEFAULT_PREALLOC_TOKENS, self._environ)
        )
        use_static = static_enabled(self._environ) if static_mode is None else bool(static_mode)
        raw_static_cap = (
            int(static_max_tokens)
            if static_max_tokens is not None
            else _parse_int_env(ENV_STATIC_MAX_TOKENS, DEFAULT_STATIC_MAX_TOKENS, self._environ)
        )
        self._static_max_tokens = min(raw_static_cap, self._max_tokens_cap) if use_static else 0

        self._max_retired_buffers = _parse_int_env(
            ENV_MAX_RETIRED_BUFFERS, DEFAULT_MAX_RETIRED_BUFFERS, self._environ
        )
        self._max_retired_bytes = _parse_int_env(
            ENV_MAX_RETIRED_BYTES, DEFAULT_MAX_RETIRED_BYTES, self._environ
        )

        self._workspace: Any = None
        self._workspace_bytes: int = 0
        self._retired: list[Any] = []
        self._retired_bytes: int = 0
        self._has_captured: bool = False
        self.retired_evictions: int = 0
        self._arenas: dict[tuple[int, int, Any, int, Any], _EpArena] = {}
        self._linear_map_cache: dict[tuple[int, int, int, int], bool] = {}
        self._active_call: _ActiveEpCall | None = None
        self._logged_static_buckets: set[int] = set()
        self._warned_oversized_captures: set[int] = set()
        self._disabled_reason: str | None = None

        self.sircl_dispatches: int = 0
        self.sircl_combines: int = 0
        self.fallback_dispatches: int = 0
        self.static_dispatches: int = 0
        self.dynamic_dispatches: int = 0
        self.size_exchanges: int = 0
        self.arena_allocations: int = 0
        self.last_num_tokens: int = 0
        self.last_max_tokens: int = 0
        _register_for_exit(self)

    # -- device / runtime hooks (overridable in offline CPU unit tests) ---------------------

    def _capturing(self) -> bool:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())

    def _on_device(self, tensor: Any) -> bool:
        return bool(tensor.is_cuda)

    def _stream_ptr(self, device: Any, stream: Any = None) -> ctypes.c_void_p:
        if stream is not None:
            if isinstance(stream, ctypes.c_void_p):
                return stream
            if isinstance(stream, int):
                return ctypes.c_void_p(stream)
            if hasattr(stream, "cuda_stream"):
                return ctypes.c_void_p(int(stream.cuda_stream))
        return ctypes.c_void_p(int(torch.cuda.current_stream(device).cuda_stream))

    def _synchronize_device(self, device: Any) -> None:
        if getattr(device, "type", None) == "cuda" and torch.cuda.is_available() and not self._capturing():
            torch.cuda.synchronize(device)

    def _exchange_sizes(self, num_tokens: int, comm_info: SirclEpCommunicator) -> list[int]:
        if self._size_exchanger is not None:
            return [int(v) for v in self._size_exchanger(num_tokens)]
        if comm_info.cpu_group is not None and torch.distributed.is_available() and torch.distributed.is_initialized():
            local = torch.tensor([num_tokens], dtype=torch.int64, device="cpu")
            gathered = [torch.zeros(1, dtype=torch.int64, device="cpu") for _ in range(comm_info.world_size)]
            torch.distributed.all_gather(gathered, local, group=comm_info.cpu_group)
            return [int(t.item()) for t in gathered]
        raise SirclEpError(
            "SIRCL-EP dynamic mode needs a rank-uniform max_tokens or a size_exchanger / initialized cpu_group"
        )

    # -- buffer retirement & stats ----------------------------------------------------------

    def _retire_buffers(self, tensors: list[Any]) -> None:
        if not tensors:
            return
        for tensor in tensors:
            self._retired.append(tensor)
            self._retired_bytes += int(tensor.numel()) * int(tensor.element_size())
        if self._capturing():
            return
        evicted: list[Any] = []
        while len(self._retired) > self._max_retired_buffers or (
            self._retired_bytes > self._max_retired_bytes and len(self._retired) > 1
        ):
            oldest = self._retired.pop(0)
            self._retired_bytes = max(
                0, self._retired_bytes - int(oldest.numel()) * int(oldest.element_size())
            )
            evicted.append(oldest)
        if evicted:
            synced: set[Any] = set()
            for tensor in evicted:
                if tensor.device not in synced:
                    self._synchronize_device(tensor.device)
                    synced.add(tensor.device)
            self.retired_evictions += len(evicted)
            if self._has_captured:
                logger.warning(
                    "SIRCL-EP evicted %d retired buffer(s) after CUDA graph capture to stay within "
                    "budget (%d buffers / %d bytes); recapture graphs if old shapes are replayed",
                    len(evicted),
                    self._max_retired_buffers,
                    self._max_retired_bytes,
                )

    def release_retired(self) -> int:
        """Synchronize device streams and release all retired arena/workspace buffers."""
        if self._capturing() or not self._retired:
            return 0
        synced: set[Any] = set()
        for tensor in self._retired:
            if tensor.device not in synced:
                self._synchronize_device(tensor.device)
                synced.add(tensor.device)
        count = len(self._retired)
        self._retired.clear()
        self._retired_bytes = 0
        self.retired_evictions += count
        return count

    def stats(self) -> dict[str, int]:
        """Return dispatch/combine path and arena allocation counters."""
        return {
            "dispatches": self.sircl_dispatches,
            "combines": self.sircl_combines,
            "static_dispatches": self.static_dispatches,
            "dynamic_dispatches": self.dynamic_dispatches,
            "size_exchanges": self.size_exchanges,
            "fallback_dispatches": self.fallback_dispatches,
            "arena_allocations": self.arena_allocations,
            "retired_buffers": len(self._retired),
            "retired_bytes": self._retired_bytes,
            "retired_evictions": self.retired_evictions,
            "last_num_tokens": self.last_num_tokens,
            "last_max_tokens": self.last_max_tokens,
        }

    def log_stats(self, reason: str) -> None:
        counters = " ".join(f"{key}={value}" for key, value in self.stats().items())
        logger.info("%s reason=%s static_cap=%d %s", STATS_TAG, reason, self._static_max_tokens, counters)

    # -- communicator, library & arena management -------------------------------------------

    def _resolve_communicator(self) -> tuple[SirclEpCommunicator | None, Any, str | None]:
        if self._disabled_reason is not None:
            return None, None, self._disabled_reason
        comm_info = resolve_sglang_communicator(self._communicator_source)
        if comm_info is None:
            return None, None, "no active SGLang PyNccl/libsircl communicator available"
        if comm_info.world_size < SIRCL_EP_MIN_WORLD or comm_info.world_size > SIRCL_EP_MAX_WORLD:
            return (
                None,
                None,
                f"libsircl_ep requires world_size in {SIRCL_EP_MIN_WORLD}..{SIRCL_EP_MAX_WORLD} "
                f"with LIBSIRCL_P2P_CHANNELS=on (got world_size={comm_info.world_size})",
            )
        ep_lib = self._ep_lib
        if ep_lib is None:
            if not isinstance(comm_info.nccl_lib, ctypes.CDLL) and has_ep_symbols(comm_info.nccl_lib):
                ep_lib = comm_info.nccl_lib
            else:
                ep_lib = load_ep_library(nccl_lib=comm_info.nccl_lib, environ=self._environ)
            self._ep_lib = ep_lib
        if not bind_ep_prototypes(ep_lib, nccl_lib=comm_info.nccl_lib):
            raise SirclEpError(
                "SIRCL-EP companion library lacks sirclEpWorkspaceBytes/sirclEpDispatch/sirclEpCombine"
            )
        return comm_info, ep_lib, None

    def _ensure_workspace(
        self,
        ep_lib: Any,
        world: int,
        max_tokens: int,
        hidden_bytes: int,
        device: Any,
    ) -> Any | None:
        need = int(ep_lib.sirclEpWorkspaceBytes(world, max_tokens, hidden_bytes))
        if need <= 0:
            return None
        if self._workspace is not None and self._workspace_bytes >= need and self._workspace.device == device:
            return self._workspace
        if self._capturing():
            return None
        alloc_tokens = max(max_tokens, min(self._prealloc_tokens, self._max_tokens_cap))
        alloc_bytes = int(ep_lib.sirclEpWorkspaceBytes(world, alloc_tokens, hidden_bytes))
        if alloc_bytes < need:
            alloc_bytes = need
        if self._workspace is not None:
            self._retire_buffers([self._workspace])
            self.arena_allocations += 1
        self._workspace = torch.empty((alloc_bytes,), dtype=torch.uint8, device=device)
        self._workspace_bytes = alloc_bytes
        return self._workspace

    def _ensure_arena(
        self,
        world: int,
        max_tokens: int,
        hidden_dim: int,
        dtype: Any,
        top_k: int,
        device: Any,
    ) -> _EpArena | None:
        rows = world * max_tokens
        key = (world, hidden_dim, dtype, top_k, device)
        arena = self._arenas.get(key)
        if arena is None:
            if self._capturing():
                return None
            arena = _EpArena(world, hidden_dim, dtype, top_k, device)
            self._arenas[key] = arena
        if arena.covers(rows, max_tokens):
            return arena
        if self._capturing():
            return None
        self._retire_buffers(arena.grow(rows, max_tokens))
        self.arena_allocations += 1
        return arena

    def _check_linear_map(self, expert_map: Any, world: int, rank: int) -> bool:
        if expert_map is None:
            return True
        key = (int(expert_map.data_ptr()), int(expert_map.numel()), world, rank)
        cached = self._linear_map_cache.get(key)
        if cached is not None:
            return cached
        if self._capturing():
            return False
        ok = _is_linear_expert_map(expert_map, world, rank)
        self._linear_map_cache[key] = ok
        return ok

    def preallocate(
        self,
        *,
        max_tokens: int,
        hidden_dim: int,
        dtype: Any,
        top_k: int,
        device: Any = "cuda",
    ) -> None:
        """Eagerly allocate workspace and arena buffers before CUDA graph capture."""
        if self._capturing():
            raise SirclEpError("preallocate() cannot be called during CUDA graph capture")
        comm_info, ep_lib, reason = self._resolve_communicator()
        if comm_info is None or ep_lib is None:
            raise SirclEpError(f"cannot preallocate SIRCL-EP buffers: {reason}")
        if dtype not in TORCH_TO_NCCL_DTYPE:
            raise SirclEpError(f"unsupported hidden dtype {dtype!r} for SIRCL-EP")
        if max_tokens < 1 or max_tokens > self._max_tokens_cap:
            raise SirclEpError(
                f"preallocate max_tokens={max_tokens} outside 1..{self._max_tokens_cap}"
            )
        if top_k < 1 or top_k > SIRCL_EP_MAX_TOPK:
            raise SirclEpError(f"preallocate top_k={top_k} outside 1..{SIRCL_EP_MAX_TOPK}")
        elem_bytes = int(torch.empty((), dtype=dtype).element_size())
        hidden_bytes = int(hidden_dim) * elem_bytes
        if hidden_bytes < SIRCL_EP_PACK_BYTES or (hidden_bytes % SIRCL_EP_PACK_BYTES) != 0:
            raise SirclEpError(
                f"preallocate hidden_bytes={hidden_bytes} must be a positive multiple of {SIRCL_EP_PACK_BYTES}"
            )
        dev = torch.device(device)
        ws = self._ensure_workspace(ep_lib, comm_info.world_size, max_tokens, hidden_bytes, dev)
        arena = self._ensure_arena(comm_info.world_size, max_tokens, hidden_dim, dtype, top_k, dev)
        if ws is None or arena is None:
            raise SirclEpError("failed to preallocate SIRCL-EP workspace or arena buffers")

    # -- fallback helper --------------------------------------------------------------------

    def _handle_ineligible(
        self,
        reason: str,
        hidden_states: Any,
        topk_output: Any,
        topk_ids: Any,
        topk_weights: Any,
        fallback_kwargs: dict[str, Any],
    ) -> SirclEpDispatchOutput:
        if self._fallback is None or self._strict:
            raise SirclEpError(f"SIRCL-EP dispatch ineligible: {reason}")
        self.fallback_dispatches += 1
        self._active_call = _ActiveEpCall(used_sircl=False)
        if topk_output is not None:
            fb_out = self._fallback.dispatch(hidden_states, topk_output, **fallback_kwargs)
        else:
            fb_out = self._fallback.dispatch(
                hidden_states,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                **fallback_kwargs,
            )
        return SirclEpDispatchOutput(
            hidden_states=getattr(fb_out, "hidden_states", fb_out),
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            recv_counts=None,
            num_tokens=int(hidden_states.shape[0]) if hasattr(hidden_states, "shape") else 0,
            max_tokens=0,
            used_sircl=False,
            is_static=False,
            fallback_output=fb_out,
        )

    # -- dispatch & combine -----------------------------------------------------------------

    def dispatch(
        self,
        hidden_states: Any,
        topk_output: Any = None,
        *,
        topk_ids: Any = None,
        topk_weights: Any = None,
        num_experts: int | None = None,
        expert_map: Any = None,
        max_tokens: int | None = None,
        shared_max_tokens: int | None = None,
        extra_tensors: list[Any] | None = None,
        stream: Any = None,
        **fallback_kwargs: Any,
    ) -> SirclEpDispatchOutput:
        """Dispatch routed MoE tokens across EP ranks via ``sirclEpDispatch``."""
        ids, weights = _extract_topk_tensors(topk_output, topk_ids, topk_weights)
        comm_info, ep_lib, comm_reason = self._resolve_communicator()
        if comm_info is None or ep_lib is None:
            return self._handle_ineligible(
                comm_reason or "communicator unavailable",
                hidden_states,
                topk_output,
                ids,
                weights,
                fallback_kwargs,
            )

        if extra_tensors is not None:
            return self._handle_ineligible(
                "extra_tensors is not supported by sirclEpDispatch",
                hidden_states,
                topk_output,
                ids,
                weights,
                fallback_kwargs,
            )
        if ids is None or weights is None:
            return self._handle_ineligible(
                "both topk_ids and topk_weights are required",
                hidden_states,
                topk_output,
                ids,
                weights,
                fallback_kwargs,
            )
        if not self._on_device(hidden_states):
            return self._handle_ineligible(
                f"hidden_states must reside on CUDA device (got {hidden_states.device})",
                hidden_states,
                topk_output,
                ids,
                weights,
                fallback_kwargs,
            )
        if hidden_states.ndim != 2 or ids.ndim != 2 or weights.ndim != 2:
            return self._handle_ineligible(
                f"expected 2D tensors (got hidden={hidden_states.ndim}D ids={ids.ndim}D weights={weights.ndim}D)",
                hidden_states,
                topk_output,
                ids,
                weights,
                fallback_kwargs,
            )
        if hidden_states.dtype not in TORCH_TO_NCCL_DTYPE:
            return self._handle_ineligible(
                f"unsupported hidden_states dtype {hidden_states.dtype} (expected bf16, fp16, or fp32)",
                hidden_states,
                topk_output,
                ids,
                weights,
                fallback_kwargs,
            )

        num_tokens = int(hidden_states.shape[0])
        hidden_dim = int(hidden_states.shape[1])
        hidden_bytes = hidden_dim * int(hidden_states.element_size())
        top_k = int(ids.shape[1])
        if int(ids.shape[0]) != num_tokens or int(weights.shape[0]) != num_tokens or int(weights.shape[1]) != top_k:
            return self._handle_ineligible(
                f"shape mismatch: hidden={tuple(hidden_states.shape)} ids={tuple(ids.shape)} "
                f"weights={tuple(weights.shape)}",
                hidden_states,
                topk_output,
                ids,
                weights,
                fallback_kwargs,
            )

        resolved_experts = self._num_experts if num_experts is None else int(num_experts)
        world = comm_info.world_size
        rank = comm_info.rank
        if resolved_experts is None or resolved_experts < world or (resolved_experts % world) != 0:
            return self._handle_ineligible(
                f"num_experts={resolved_experts} must be a positive multiple of world_size={world}",
                hidden_states,
                topk_output,
                ids,
                weights,
                fallback_kwargs,
            )
        if hidden_bytes < SIRCL_EP_PACK_BYTES or (hidden_bytes % SIRCL_EP_PACK_BYTES) != 0:
            return self._handle_ineligible(
                f"hidden_bytes={hidden_bytes} must be a positive multiple of {SIRCL_EP_PACK_BYTES}",
                hidden_states,
                topk_output,
                ids,
                weights,
                fallback_kwargs,
            )
        if top_k < 1 or top_k > SIRCL_EP_MAX_TOPK:
            return self._handle_ineligible(
                f"top_k={top_k} must be in 1..{SIRCL_EP_MAX_TOPK}",
                hidden_states,
                topk_output,
                ids,
                weights,
                fallback_kwargs,
            )
        if not self._check_linear_map(expert_map, world, rank):
            return self._handle_ineligible(
                "non-linear expert_map is not supported by sirclEpDispatch",
                hidden_states,
                topk_output,
                ids,
                weights,
                fallback_kwargs,
            )

        # Resolve rank-uniform exchange capacity (max_tokens stride).
        is_static = False
        if max_tokens is not None:
            resolved_max = int(max_tokens)
            if resolved_max < max(num_tokens, 1):
                return self._handle_ineligible(
                    f"explicit max_tokens={resolved_max} < num_tokens={num_tokens}",
                    hidden_states,
                    topk_output,
                    ids,
                    weights,
                    fallback_kwargs,
                )
            is_static = bool(self._static_max_tokens and resolved_max == self._static_max_tokens)
        else:
            capacity = 0
            if self._static_max_tokens:
                if self._capturing():
                    self._has_captured = True
                    capacity = max(num_tokens, self._static_max_tokens)
                    if (
                        num_tokens > self._static_max_tokens
                        and num_tokens not in self._warned_oversized_captures
                    ):
                        self._warned_oversized_captures.add(num_tokens)
                        logger.warning(
                            "SIRCL-EP static capacity: capture size %d exceeds %s=%d; raise it to %d so "
                            "every captured graph shares one exchange stride",
                            num_tokens,
                            ENV_STATIC_MAX_TOKENS,
                            self._static_max_tokens,
                            num_tokens,
                        )
                else:
                    bound = (
                        shared_max_tokens
                        if shared_max_tokens is not None
                        else self._shared_tokens_provider()
                    )
                    if bound is not None:
                        capacity = shared_capacity(max(int(bound), num_tokens), self._static_max_tokens)
            if capacity:
                resolved_max, is_static = capacity, True
            else:
                if self._capturing():
                    return self._handle_ineligible(
                        "dynamic size exchange is illegal during CUDA graph capture; enable "
                        f"{ENV_STATIC_A2A}=1 or pass a rank-uniform max_tokens",
                        hidden_states,
                        topk_output,
                        ids,
                        weights,
                        fallback_kwargs,
                    )
                sizes = self._exchange_sizes(num_tokens, comm_info)
                self.size_exchanges += 1
                resolved_max = max(max(int(s) for s in sizes), 1)

        if resolved_max > self._max_tokens_cap:
            if self._workspace is None and not self._capturing():
                self._ensure_workspace(
                    ep_lib,
                    world,
                    min(self._prealloc_tokens, self._max_tokens_cap),
                    hidden_bytes,
                    hidden_states.device,
                )
            return self._handle_ineligible(
                f"max_tokens={resolved_max} exceeds {ENV_MAX_TOKENS}={self._max_tokens_cap}",
                hidden_states,
                topk_output,
                ids,
                weights,
                fallback_kwargs,
            )

        ws = self._ensure_workspace(ep_lib, world, resolved_max, hidden_bytes, hidden_states.device)
        arena = (
            self._ensure_arena(world, resolved_max, hidden_dim, hidden_states.dtype, top_k, hidden_states.device)
            if ws is not None
            else None
        )
        if ws is None or arena is None:
            reason = (
                "cannot allocate workspace/arena during CUDA graph capture; call preallocate() before capture"
                if self._capturing()
                else f"sirclEpWorkspaceBytes returned 0 for world={world} max_tokens={resolved_max} "
                f"hidden_bytes={hidden_bytes}"
            )
            return self._handle_ineligible(
                reason,
                hidden_states,
                topk_output,
                ids,
                weights,
                fallback_kwargs,
            )

        h_in = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
        ids_in = (
            ids if (ids.dtype == torch.int32 and ids.is_contiguous()) else ids.to(torch.int32).contiguous()
        )
        wts_in = (
            weights
            if (weights.dtype == torch.float32 and weights.is_contiguous())
            else weights.to(torch.float32).contiguous()
        )

        total_rows = world * resolved_max
        h_out = arena.hidden[:total_rows]
        ids_out = arena.ids[:total_rows]
        wts_out = arena.weights[:total_rows]

        if (ws.data_ptr() % SIRCL_EP_PACK_BYTES) != 0 or (h_out.data_ptr() % SIRCL_EP_PACK_BYTES) != 0:
            raise SirclEpError("SIRCL-EP workspace and hidden_out buffers must be 16-byte aligned")
        if num_tokens > 0 and (h_in.data_ptr() % SIRCL_EP_PACK_BYTES) != 0:
            h_in = h_in.clone()
            if (h_in.data_ptr() % SIRCL_EP_PACK_BYTES) != 0:
                raise SirclEpError("SIRCL-EP hidden_in buffer must be 16-byte aligned")

        stream_ptr = self._stream_ptr(hidden_states.device, stream=stream)

        rc = int(
            ep_lib.sirclEpDispatch(
                ctypes.c_void_p(h_in.data_ptr() if num_tokens > 0 else 0),
                ctypes.c_void_p(ids_in.data_ptr() if num_tokens > 0 else 0),
                ctypes.c_void_p(wts_in.data_ptr() if num_tokens > 0 else 0),
                ctypes.c_void_p(h_out.data_ptr()),
                ctypes.c_void_p(ids_out.data_ptr()),
                ctypes.c_void_p(wts_out.data_ptr()),
                ctypes.c_void_p(arena.counts.data_ptr()),
                ctypes.c_void_p(ws.data_ptr()),
                ctypes.c_size_t(self._workspace_bytes),
                ctypes.c_int(num_tokens),
                ctypes.c_int(resolved_max),
                ctypes.c_size_t(hidden_bytes),
                ctypes.c_int(top_k),
                ctypes.c_int(resolved_experts),
                comm_info.comm,
                stream_ptr,
            )
        )
        if rc != NCCL_SUCCESS:
            err_detail = format_nccl_error(rc, comm_info.nccl_lib, comm_info.comm)
            if self.sircl_dispatches == 0 and self._fallback is not None and not self._strict:
                self._disabled_reason = f"sirclEpDispatch refused on first call: {err_detail}"
                logger.warning("SirclEpA2ADispatcher falling back (%s)", self._disabled_reason)
                return self._handle_ineligible(
                    self._disabled_reason,
                    hidden_states,
                    topk_output,
                    ids,
                    weights,
                    fallback_kwargs,
                )
            raise SirclEpError(
                f"sirclEpDispatch failed: {err_detail} "
                f"(rank={rank} world={world} num_tokens={num_tokens} max_tokens={resolved_max} "
                f"static={is_static} hidden_bytes={hidden_bytes} top_k={top_k} "
                f"num_experts={resolved_experts} dispatches={self.sircl_dispatches} "
                f"combines={self.sircl_combines})",
                rc=rc,
                result_name=nccl_result_name(rc),
            )

        self.sircl_dispatches += 1
        self.last_num_tokens = num_tokens
        self.last_max_tokens = resolved_max
        if is_static:
            self.static_dispatches += 1
            if resolved_max not in self._logged_static_buckets:
                self._logged_static_buckets.add(resolved_max)
                logger.info(
                    "SIRCL-EP static all-to-all: capacity %d tokens (%d exchange rows) for %d routed tokens",
                    resolved_max,
                    total_rows,
                    num_tokens,
                )
                self.log_stats("first-static")
        else:
            self.dynamic_dispatches += 1
        if self.sircl_dispatches % STATS_INTERVAL == 0:
            self.log_stats("interval")

        self._active_call = _ActiveEpCall(
            used_sircl=True,
            num_tokens=num_tokens,
            max_tokens=resolved_max,
            hidden_dim=hidden_dim,
            dtype=h_in.dtype,
            device=hidden_states.device,
            lib=ep_lib,
            nccl_lib=comm_info.nccl_lib,
            comm=comm_info.comm,
            arena=arena,
            workspace=ws,
            workspace_bytes=self._workspace_bytes,
            static=is_static,
            rank=rank,
            world=world,
        )
        return SirclEpDispatchOutput(
            hidden_states=h_out,
            topk_ids=ids_out,
            topk_weights=wts_out,
            recv_counts=arena.counts,
            num_tokens=num_tokens,
            max_tokens=resolved_max,
            used_sircl=True,
            is_static=is_static,
        )

    def combine(
        self,
        hidden_states: Any,
        *,
        stream: Any = None,
        **fallback_kwargs: Any,
    ) -> Any:
        """Return processed expert outputs to originating ranks via ``sirclEpCombine``."""
        call = self._active_call
        self._active_call = None
        if call is None:
            raise SirclEpError("combine() called without a matching preceding dispatch()")
        if not call.used_sircl or call.arena is None or call.workspace is None:
            if self._fallback is None:
                raise SirclEpError("combine() expected fallback dispatcher after ineligible dispatch()")
            return self._fallback.combine(hidden_states, **fallback_kwargs)

        h_in = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
        expected_rows = call.world * call.max_tokens
        if h_in.ndim != 2 or int(h_in.shape[0]) != expected_rows or int(h_in.shape[1]) != call.hidden_dim:
            raise SirclEpError(
                f"sirclEpCombine input shape mismatch: expected ({expected_rows}, {call.hidden_dim}), "
                f"got {tuple(h_in.shape)}"
            )
        if h_in.dtype != call.dtype:
            raise SirclEpError(
                f"sirclEpCombine dtype mismatch: expected {call.dtype}, got {h_in.dtype}"
            )
        if (h_in.data_ptr() % SIRCL_EP_PACK_BYTES) != 0:
            raise SirclEpError("sirclEpCombine expert_out_in buffer must be 16-byte aligned")

        h_out = call.arena.combine_out[: call.num_tokens]
        nccl_dt = TORCH_TO_NCCL_DTYPE[call.dtype]
        stream_ptr = self._stream_ptr(call.device, stream=stream)

        rc = int(
            call.lib.sirclEpCombine(
                ctypes.c_void_p(h_in.data_ptr()),
                ctypes.c_void_p(h_out.data_ptr() if call.num_tokens > 0 else 0),
                ctypes.c_void_p(call.workspace.data_ptr()),
                ctypes.c_size_t(call.workspace_bytes),
                ctypes.c_int(call.num_tokens),
                ctypes.c_int(call.max_tokens),
                ctypes.c_size_t(call.hidden_dim),
                ctypes.c_int(nccl_dt),
                call.comm,
                stream_ptr,
            )
        )
        if rc != NCCL_SUCCESS:
            err_detail = format_nccl_error(rc, call.nccl_lib or call.lib, call.comm)
            raise SirclEpError(
                f"sirclEpCombine failed: {err_detail} "
                f"(rank={call.rank} world={call.world} num_tokens={call.num_tokens} "
                f"max_tokens={call.max_tokens} static={call.static} hidden_dim={call.hidden_dim} "
                f"dispatches={self.sircl_dispatches} combines={self.sircl_combines})",
                rc=rc,
                result_name=nccl_result_name(rc),
            )
        self.sircl_combines += 1
        return h_out


def is_installed() -> bool:
    """Return True if the SGLang SIRCL-EP runtime hook has been installed in this process."""
    return _INSTALLED


def install_sglang_sircl_ep(
    *,
    force: bool = False,
    environ: dict[str, str] | os._Environ[str] | None = None,
) -> bool:
    """Install the opt-in ``SirclEpA2ADispatcher`` hook on SGLang's MoE token dispatcher.

    No-op returning ``False`` when neither ``SIRCL_EP_ALL2ALL=1`` nor ``force=True`` is
    set. When explicitly enabled, fails closed with ``RuntimeError`` if SGLang's
    ``StandardDispatcher`` interface is unavailable or has drifted.
    """
    global _INSTALLED
    if not force and not enabled(environ):
        return False
    if _INSTALLED:
        return True

    try:
        from sglang.srt.layers.moe.token_dispatcher import StandardDispatcher  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            f"{ENV_FLAG}=1 requested but sglang.srt.layers.moe.token_dispatcher."
            f"StandardDispatcher could not be imported: {exc}"
        ) from exc

    for method_name in ("dispatch", "combine"):
        if not callable(getattr(StandardDispatcher, method_name, None)):
            raise RuntimeError(
                f"{ENV_FLAG}=1: StandardDispatcher.{method_name} is missing (upstream SGLang API drift)"
            )

    orig_init = StandardDispatcher.__init__
    orig_dispatch = StandardDispatcher.dispatch
    orig_combine = StandardDispatcher.combine
    dispatch_sig = inspect.signature(orig_dispatch)

    class _StandardFallbackProxy:
        def __init__(self, target: Any):
            self._target = target

        def dispatch(self, *args: Any, **kwargs: Any) -> Any:
            return orig_dispatch(self._target, *args, **kwargs)

        def combine(self, *args: Any, **kwargs: Any) -> Any:
            return orig_combine(self._target, *args, **kwargs)

    def _wrapped_init(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        num_experts = getattr(self, "num_experts", None) or getattr(self, "num_global_experts", None)
        ep_group = getattr(self, "ep_group", None)
        self._sircl_ep_dispatcher = SirclEpA2ADispatcher(
            ep_group,
            num_experts=num_experts,
            fallback=_StandardFallbackProxy(self),
            environ=environ,
        )

    def _wrapped_dispatch(self: Any, *args: Any, **kwargs: Any) -> Any:
        dispatcher: SirclEpA2ADispatcher | None = getattr(self, "_sircl_ep_dispatcher", None)
        if dispatcher is None:
            return orig_dispatch(self, *args, **kwargs)
        bound = dispatch_sig.bind_partial(self, *args, **kwargs)
        hidden_states = bound.arguments.get("hidden_states", args[0] if args else kwargs.get("hidden_states"))
        topk_output = bound.arguments.get("topk_output", args[1] if len(args) > 1 else kwargs.get("topk_output"))
        topk_ids = kwargs.get("topk_ids")
        topk_weights = kwargs.get("topk_weights")
        expert_map = getattr(self, "expert_map", None)
        num_experts = getattr(self, "num_experts", None) or getattr(self, "num_global_experts", None)
        result = dispatcher.dispatch(
            hidden_states,
            topk_output=topk_output,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            num_experts=num_experts,
            expert_map=expert_map,
        )
        return result.fallback_output if not result.used_sircl else result

    def _wrapped_combine(self: Any, *args: Any, **kwargs: Any) -> Any:
        dispatcher: SirclEpA2ADispatcher | None = getattr(self, "_sircl_ep_dispatcher", None)
        if dispatcher is None:
            return orig_combine(self, *args, **kwargs)
        hidden_states = args[0] if args else kwargs.get("hidden_states")
        return dispatcher.combine(hidden_states)

    StandardDispatcher.__init__ = _wrapped_init
    StandardDispatcher.dispatch = _wrapped_dispatch
    StandardDispatcher.combine = _wrapped_combine
    _INSTALLED = True
    logger.info("Installed SGLang SIRCL-EP all-to-all hook (%s=1)", ENV_FLAG)
    return True
