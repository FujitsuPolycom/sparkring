"""Quiet-mode holds and low-priority process placement for ``sparkring dashboard``.

Quiet mode pauses all network requests from the next one-second cycle on, either
through the operator's quiet file (``QUIET_PATH``) or through per-measurement
holder files (``quiet_hold`` / ``quiet_release``) with PID and TTL expiry.
``lower_priority`` moves the process to ``SCHED_IDLE``, nice 19, and the
efficiency cores reported by ``runtime.host.host_load``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import socket
import time

QUIET_PATH = Path("/run/sparkring/dashboard.quiet")
# One file per measurement that holds quiet mode, beside QUIET_PATH (quiet_holders_directory).
QUIET_HOLDERS = "dashboard-quiet"
QUIET_SCHEMA = "sparkring-dashboard-quiet/v1"
QUIET_TTL_SECONDS = 12 * 3600
QUIET_LABEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,39}")


def efficiency_cpus(root: Path | None = None, cpuinfo: Path | None = None) -> set | None:
    """The CPUs outside the fastest class (on GB10 the Cortex-A725 cores), or None on a host whose
    cores are all of one class: runtime.host.host_load.efficiency_cpus, which the host agent's and
    the recovery timer's placement drop-ins use too."""
    from runtime.host import host_load
    return host_load.efficiency_cpus(root, cpuinfo)


def lower_priority(cpu_list: str | None = None) -> list:
    """Move this thread, and the threads it starts later, to idle CPU scheduling, nice 19 and the
    efficiency cores (or `cpu_list`); returns what changed.

    Call it before any other thread starts: Linux applies each setting to the calling thread and
    new threads inherit it. Each step is skipped where the platform lacks it. The systemd unit
    (packaging/debian/sparkring-dashboard.service) sets the same limits; doing it here as well
    covers a dashboard started by hand or on another host."""
    done = []
    if hasattr(os, "sched_setscheduler") and hasattr(os, "SCHED_IDLE"):
        try:
            os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
            done.append("idle scheduling")
        except OSError:
            pass
    if hasattr(os, "nice"):
        try:
            os.nice(max(0, 19 - os.nice(0)))
            done.append("nice 19")
        except OSError:
            pass
    if hasattr(os, "sched_setaffinity"):
        from runtime.host import host_load
        chosen = set(host_load.parse_cpu_list(cpu_list)) if cpu_list else efficiency_cpus()
        if chosen:
            try:
                os.sched_setaffinity(0, chosen)
                done.append("CPUs " + host_load.format_cpu_list(chosen))
            except OSError:
                pass
    return done


def quiet_holders_directory(quiet_path: Path) -> Path:
    return Path(quiet_path).parent / QUIET_HOLDERS


def _process_alive(pid) -> bool:
    """Whether process `pid` of this host runs. Only POSIX can ask without side effects; elsewhere
    a holder's process counts as running and its time to live ends it."""
    if os.name != "posix":
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True        # another user's process, such as a root harness seen by the dashboard's user
    return True


def quiet_state(quiet_path: Path, now: float, *, alive=_process_alive) -> dict:
    """{"quiet", "operator", "holders"}: whether quiet mode is held, by the operator's quiet file and
    by which live measurement holders."""
    operator = Path(quiet_path).exists()
    holders = []
    try:
        entries = sorted(quiet_holders_directory(quiet_path).glob("*.json"))
    except OSError:
        entries = []
    for entry in entries:
        try:
            holder = json.loads(entry.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(holder, dict) or holder.get("schema") != QUIET_SCHEMA:
            continue
        until, pid = holder.get("until"), holder.get("pid")
        if not isinstance(until, (int, float)) or until <= now:
            continue
        if type(pid) is int and pid > 0 and holder.get("host") == socket.gethostname() and not alive(pid):
            continue
        holders.append({"id": entry.stem, "label": holder.get("label"), "pid": pid, "since": holder.get("since"),
                        "until": until})
    return {"quiet": operator or bool(holders), "operator": operator, "holders": holders}


def quiet_hold(quiet_path: Path, label: str, *, pid=None, ttl=QUIET_TTL_SECONDS, now=None) -> dict:
    """Hold quiet mode for one measurement; returns its holder id and whether quiet mode was already held."""
    if not QUIET_LABEL_RE.fullmatch(label or ""):
        raise ValueError(f"a holder label is 1 to 40 letters, digits, '.', '_' or '-', not {label!r}")
    if not (type(ttl) is int and 1 <= ttl <= 7 * 24 * 3600):
        raise ValueError("a holder's time to live is 1 s to 7 days")
    now = time.time() if now is None else now
    before = quiet_state(quiet_path, now)
    directory = quiet_holders_directory(quiet_path)
    directory.mkdir(parents=True, exist_ok=True)
    holder_id = f"{label}-{pid or 0}-{os.urandom(4).hex()}"
    path = directory / f"{holder_id}.json"
    temporary = path.with_name(path.name + ".writing")
    temporary.write_text(json.dumps({"schema": QUIET_SCHEMA, "label": label, "pid": pid, "host": socket.gethostname(),
                                     "since": now, "until": now + ttl}) + "\n", encoding="utf-8")
    temporary.replace(path)
    return {"holder": holder_id, "was_quiet": before["quiet"], "until": now + ttl}


def quiet_release(quiet_path: Path, holder_id: str) -> dict:
    """End one measurement's hold; quiet mode stays on while the operator or another holder holds it."""
    if not QUIET_LABEL_RE.fullmatch(holder_id.split("-", 1)[0]) or "/" in holder_id or "\\" in holder_id:
        raise ValueError(f"not a quiet holder id: {holder_id!r}")
    (quiet_holders_directory(quiet_path) / f"{holder_id}.json").unlink(missing_ok=True)
    return {"released": holder_id, "still_quiet": quiet_state(quiet_path, time.time())["quiet"]}


def quiet(args) -> int:
    path = Path(args.quiet_file)
    if args.state == "on":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("The SparkRing dashboard sends no request while this file exists.\n", encoding="utf-8")
        print(f"Dashboard paused: {path} exists; it sends no request until sparkring dashboard quiet off.")
    elif args.state == "off":
        path.unlink(missing_ok=True)
        holders = quiet_state(path, time.time())["holders"]
        print("Dashboard collecting again." if not holders else
              "The operator's pause is off; the dashboard stays quiet while these measurements hold it: "
              + ", ".join(f"{h['label']} (pid {h['pid']})" for h in holders))
    elif args.state == "status":
        print(json.dumps(quiet_state(path, time.time()), indent=2))
    elif args.state == "hold":
        print(json.dumps(quiet_hold(path, args.label, pid=args.pid, ttl=args.ttl)))
    else:
        print(json.dumps(quiet_release(path, args.holder)))
    return 0
