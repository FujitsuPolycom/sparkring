"""Free the page cache and wait for settled memory on a deployment's Sparks before an engine starts.

On GB10 the CPU and GPU share one memory, so the page cache that checkpoint reads and the previous model's
teardown leave behind counts against the free memory serving engines check at startup: vLLM refuses to start
when free memory is below ``--gpu-memory-utilization`` of the total, and SGLang checks ``--mem-fraction-static``.
Generic containers (ExLlamaV3, PyTorch DDP/FSDP, custom NCCL jobs) dispatch through
``EngineAdapter.memory_settle_contract`` and settle or skip cleanly without requiring vLLM flags.

Before every start of a deployment, ``settle`` therefore:

1. writes back dirty pages and drops the page, dentry and inode caches on each of its Sparks
   (``sync; echo 3 > /proc/sys/vm/drop_caches``, which frees caches only and changes no setting), unless
   the engine's contract skips cache-dropping;
2. reads ``MemTotal`` and ``MemAvailable`` from ``/proc/meminfo`` every 5 s until two readings differ by
   less than 256 MiB on every Spark, for at most 180 s;
3. refuses the start, naming each Spark's settled available memory and the share the engine asks for, when
   utilization enforcement is active and any Spark has less available than that share.

Before it waits, it also refuses a start whose engine share (``--gpu-memory-utilization`` /
``--mem-fraction-static`` of the total) plus the pinned host memory of a SparkCache connector
(``pinned_bytes``: its page-capture slots and CUDA restore arenas, which it allocates beside vLLM's share)
exceeds a Spark's total less HEADROOM_GIB for the system.

The serving A/B runner (performance/harnesses/serving_ab) applies the same steps before each of its starts.
"""
import concurrent.futures
import time

from runtime.common import engine_adapter

DROP_CACHES = ["sudo", "-n", "sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"]
MEMINFO = ["awk", "/^MemTotal:|^MemAvailable:/ {print $2}", "/proc/meminfo"]
SETTLE_SECONDS, SETTLE_STEP, STABLE_KIB = 180, 5, 256 * 1024
# Memory a Spark keeps for DGX OS, Docker and SparkRing's host services beside a model. With caches dropped and
# no model running, GB10 Sparks report 116.4-116.7 GiB MemAvailable of their 121.69 GiB MemTotal (5.0-5.3 GiB
# held); this rounds that up.
HEADROOM_GIB = 6.0


class MemoryShort(RuntimeError):
    """A Spark has less settled available memory than the serving engine asks for at startup."""


def contract_for(command=None, *, engine=None, environment=None):
    """Resolve the ``MemorySettleContract`` for ``command`` via ``EngineAdapter``."""
    adapter = (
        engine_adapter.get_engine_adapter(engine)
        if isinstance(engine, str)
        else (engine if isinstance(engine, engine_adapter.EngineAdapter) else engine_adapter.detect_engine(command))
    )
    return adapter.memory_settle_contract(command, environment=environment)


def requested(command, *, engine=None):
    """``(utilization, kv_cache_bytes)`` extracted via ``EngineAdapter.memory_settle_contract``.

    Reads ``--gpu-memory-utilization`` / ``--kv-cache-memory-bytes`` for vLLM,
    ``--mem-fraction-static`` for SGLang, and ``(None, None)`` for generic containers.
    """
    contract = contract_for(command, engine=engine)
    return contract.requested_utilization, contract.requested_kv_cache_bytes


def pinned_bytes(command, *, engine=None):
    """Pinned host memory, in bytes, allocated beside the engine's share (vLLM SparkCache connector; 0 for others)."""
    return contract_for(command, engine=engine).pinned_bytes


def _gib(kib):
    return round(kib / 2 ** 20, 2)


def _contract_labels(contract=None, engine=None):
    if contract is None and engine is not None:
        contract = contract_for(engine=engine)
    if contract is None:
        return "vLLM", "--gpu-memory-utilization", True
    flag = contract.utilization_flags[0] if contract.utilization_flags else "--gpu-memory-utilization"
    return contract.display_name, flag, contract.supports_sparkcache


def budget_problem(rows, utilization, pinned, *, contract=None, engine=None):
    """The refusal text when the engine's share plus ``pinned`` bytes exceed a Spark's total less HEADROOM_GIB, or
    None. ``rows`` are ``(host, total KiB)``."""
    if contract is not None and not contract.enforce_utilization:
        return None
    if not utilization:
        return None
    display_name, flag_name, supports_sparkcache = _contract_labels(contract, engine)
    over = []
    for host, total in rows:
        total_gib = total / 2 ** 20
        share, pinned_gib = utilization * total_gib, pinned / 2 ** 30
        if share + pinned_gib > total_gib - HEADROOM_GIB:
            if supports_sparkcache:
                over.append(
                    f"{host} ({display_name}'s share {utilization:g} of {total_gib:.2f} GiB is {share:.2f} GiB, "
                    f"SparkCache pins {pinned_gib:.2f} GiB, together {share + pinned_gib:.2f} GiB, above "
                    f"{total_gib - HEADROOM_GIB:.2f} GiB: the total less {HEADROOM_GIB:g} GiB for the system)"
                )
            else:
                over.append(
                    f"{host} ({display_name}'s share {utilization:g} of {total_gib:.2f} GiB is {share:.2f} GiB, "
                    f"above {total_gib - HEADROOM_GIB:.2f} GiB: the total less {HEADROOM_GIB:g} GiB for the system)"
                )
    if not over:
        return None
    if supports_sparkcache:
        return (
            "Not starting: the model's memory does not fit on " + ", ".join(over) + f". Lower the profile's "
            f"{flag_name} or its SparkCache capture slots (spark_cache_async_page_capture_slot_bytes)."
        )
    return (
        "Not starting: the model's memory does not fit on " + ", ".join(over)
        + f". Lower {flag_name} so the allocation leaves at least {HEADROOM_GIB:g} GiB for the system."
    )


def settle(
    hosts,
    utilization,
    *,
    run,
    pinned_bytes=0,
    sleep=time.sleep,
    now=time.monotonic,
    say=print,
    engine=None,
    contract=None,
):
    """Drop caches on each of ``hosts`` (each once, in parallel), wait for settled memory and return one row
    per host in input order: ``host``, ``total_gib``, ``available_gib``, ``asks_gib`` (None without
    ``utilization``) and whether the readings ``settled``.

    Dispatches engine-specific memory rules through ``contract`` (or ``engine`` via
    ``EngineAdapter.memory_settle_contract``): vLLM enforces ``--gpu-memory-utilization`` and SparkCache
    pinned bytes; SGLang enforces ``--mem-fraction-static``; generic containers skip cache-drop and
    utilization refusal by default so arbitrary Torch/NCCL/ExLlamaV3 containers start cleanly.
    """
    if contract is None and engine is not None:
        contract = contract_for(engine=engine)
    if contract is not None and not contract.drop_caches and not contract.enforce_utilization:
        say(f"Memory settle skipped: {contract.skip_reason or contract.display_name}.")
        return []
    display_name, flag_name, _ = _contract_labels(contract, engine)
    effective_utilization = None if (contract is not None and not contract.enforce_utilization) else utilization
    hosts = list(dict.fromkeys(hosts))
    max_workers = max(1, min(len(hosts), 8))

    def read_host(host):
        total, available = run(host, MEMINFO).split()
        return int(total), int(available)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        if hosts and (contract is None or contract.drop_caches):
            for future in [pool.submit(run, host, DROP_CACHES) for host in hosts]:
                future.result()

        def reading():
            if not hosts:
                return []
            futures = [pool.submit(read_host, host) for host in hosts]
            return [future.result() for future in futures]

        previous, deadline = reading(), now() + SETTLE_SECONDS
        problem = budget_problem(
            [(host, total) for host, (total, _) in zip(hosts, previous)],
            effective_utilization,
            pinned_bytes,
            contract=contract,
            engine=engine,
        )
        if problem:
            raise MemoryShort(problem)
        while True:
            sleep(SETTLE_STEP)
            current = reading()
            settled = all(abs(a[1] - b[1]) < STABLE_KIB for a, b in zip(previous, current))
            previous = current
            if settled or now() > deadline:
                break
    rows = [{"host": host, "total_gib": _gib(total), "available_gib": _gib(available),
             "asks_gib": _gib(effective_utilization * total) if effective_utilization else None, "settled": settled}
            for host, (total, available) in zip(hosts, current)]
    say("Memory before the start (" + ("settled" if settled else f"not settled after {SETTLE_SECONDS} s")
        + (f"; {display_name} asks for {effective_utilization:g} of the total" if effective_utilization else "")
        + "): " + ", ".join(f"{row['host']} {row['available_gib']:.2f} GiB available" for row in rows) + ".")
    short = [row for row in rows if row["asks_gib"] is not None and row["available_gib"] < row["asks_gib"]]
    if short:
        after = " after dropping caches" if (contract is None or contract.drop_caches) else ""
        raise MemoryShort(
            f"Not starting: available memory{after} is below what {display_name} asks for at startup "
            f"({flag_name} of the total) on " + ", ".join(
                f"{row['host']} ({row['available_gib']:.2f} of {row['total_gib']:.2f} GiB available, {display_name} "
                f"asks {row['asks_gib']:.2f} GiB)" for row in short)
            + ". A process outside this deployment holds the memory; stop it and install again.")
    return rows
