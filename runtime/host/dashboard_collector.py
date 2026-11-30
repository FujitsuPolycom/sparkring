"""Periodic snapshot collector, history ring-buffer, and ring/member state assembly."""
from __future__ import annotations

import collections
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
import sys
import threading
import time

from runtime.common import engine_adapter, thinking
from runtime.host import startup
from runtime.host.dashboard_client import Fetched, ReadOnlyClient
from runtime.host.dashboard_parsers import (
    FLARE_METRICS_PROBLEM,
    LABELS,
    capacity_from_cache_info,
    layout_label,
    parse_flare_as_metrics,
    parse_flare_metrics,
    parse_metrics,
    read_runtime_status,
    run_name,
    short_model,
)
from runtime.host.dashboard_quiet import QUIET_PATH, quiet_state
from runtime.host.dashboard_rates import number, plugin_fresh
from runtime.host.dashboard_sources import (
    EXTERNAL_PATH,
    SITE_SCHEMA,
    Source,
    deployments_from_site,
    log_commands,
    parallelism,
    read_external,
    read_json,
    recovery_findings,
    spark_cached_details,
    start_command,
    thinking_state,
    unmanaged_groups,
)

SCHEMA = "sparkring-dashboard/v1"
NODE_STATUS_PATH = Path("/run/sparkring/status.json")
NODE_REPORTS_PATH = Path("/var/lib/sparkring/dashboard/nodes.json")
RECOVERY_PATH = Path("/var/lib/sparkring/recovery.json")

METRICS_VIEWED_SECONDS = 2.0
HISTORY_SECONDS = 3 * 3600
HISTORY_SAMPLES = 2161
HISTORY_SPACING = 5.0
HISTORY_DEPLOYMENTS = 8
HISTORY_DELTA_SAMPLES = 120
HISTORY_VALUES = (
    "gen", "prompt", "accepted", "drafts", "draft_tokens", "steps", "ttft_sum", "ttft_count",
    "pc_hits", "pc_queries", "step_seconds", "step_accepted", "running", "waiting", "kv",
)
MODELS_SECONDS = 60.0
VIEWER_SECONDS = 6.0
FILES_SECONDS = 30.0
RUNTIME_REFRESH_SECONDS = 300.0
FAILED_SECONDS = 15.0         # a model API that does not answer is asked again after this long
MAX_EVENTS = 200
CLOCK_STEP_SECONDS = 2.0      # a cycle whose clock reads this much earlier than the last one's saw a step back


class Model:
    """One deployment's API endpoint: raw observations and state."""

    def __init__(self, source: Source, row: dict):
        self.source = source
        self.row = row
        self.key = (source.ring_id(), row["id"])
        self.id = f"{source.ring_id()}:{row['id']}"
        self.state = None
        self.state_since = None
        self.model = row.get("model")
        self.max_model_len = None
        self.metrics = None
        self.capacity = None
        self.runtime = None
        self.run_key = None           # identifies the model run whose runtime status was read
        self.runtime_due = True
        self.runtime_requested_at = None
        self.next_metrics = 0.0
        self.next_models = 0.0
        self.last_ok = None
        self.models_ok_at = None
        self.metrics_at = None
        self.history_sample = None

    def observe_metrics(self, metrics: dict, now: float) -> None:
        self.metrics = metrics
        self.metrics_at = now
        self.capacity = capacity_from_cache_info(metrics.get("cache_info")) or self.capacity
        if metrics.get("model_name"):
            self.model = metrics["model_name"]
        run_key = (self.model, metrics.get("started"))
        if run_key != self.run_key:
            self.run_key, self.runtime_due = run_key, True
        self.last_ok = now


class External:
    """One endpoint of the external list: what its /metrics and /v1/models said, and its state."""

    def __init__(self, row: dict):
        self.row = row
        self.id = "external:" + row["id"]
        self.state = None
        self.state_since = None
        self.model = None
        self.root = None
        self.max_model_len = None
        self.metrics = None
        self.metrics_at = None
        self.sample = None            # (generated_tokens, at) of the previous /metrics read
        self.output_tps = None
        self.next_metrics = 0.0
        self.next_models = 0.0

    def observe_metrics(self, metrics: dict, now: float) -> None:
        generated = metrics.get("generated_tokens")
        if generated is not None and self.sample is not None and now > self.sample[1] and generated >= self.sample[0]:
            self.output_tps = (generated - self.sample[0]) / (now - self.sample[1])
        if generated is not None:
            self.sample = (generated, now)
        else:
            self.sample, self.output_tps = None, None
        self.metrics, self.metrics_at = metrics, now


class HistoryStore:
    """Bounded per-deployment raw counter ring-buffer with restart/gap boundaries."""

    def __init__(self):
        self.rows: dict = {}
        self.seq: int = 0
        self.gaps: set = set()

    def prune(self, active_models, now: float) -> None:
        for model_id in list(self.rows):
            if model_id not in active_models:
                del self.rows[model_id]
                continue
            rows = self.rows[model_id]
            while rows and rows[0]["counters"]["at"] < now - HISTORY_SECONDS:
                rows.popleft()
            while rows and rows[-1]["observed_at"] > now:
                rows.pop()
        self.gaps.intersection_update(active_models)

    def remember(self, model: Model, plugin: dict | None, now: float) -> None:
        """Retain only bounded raw numeric fields, never rates or mutable source documents.

        Each sample carries exactly one source. A fresh stat-logger snapshot is
        stored as the plugin payload alone; only a cycle without one stores the
        /metrics read, so the label and the values can never diverge and no
        sample mixes plugin and /metrics counters.
        """
        if model.id not in self.rows:
            if len(self.rows) >= HISTORY_DEPLOYMENTS:
                return
            self.rows[model.id] = collections.deque(maxlen=HISTORY_SAMPLES)
        rows = self.rows[model.id]
        if model.state != "serving" or (not plugin and not number(model.metrics_at)):
            self.gaps.add(model.id)
            return
        metrics = model.metrics or {}
        if plugin:
            sample = {k: plugin[k] for k in (*HISTORY_VALUES, "at", "monotonic") if number(plugin.get(k))} | {
                "source": "plugin", "schema": "sparkring-stats/v1", "run_id": plugin["run_id"],
                "step_timing": bool(plugin.get("step_timing"))}
        else:
            sample = {"source": "metrics", "at": model.metrics_at, "run_id": metrics.get("started"),
                      "values": {k: metrics[k] for k in HISTORY_VALUES if number(metrics.get(k))}}
        at = sample["at"]
        if not number(at) or now - at > (180 if plugin else 125):
            self.gaps.add(model.id)
            return
        # Inspect every live observation before thinning the archive. A reset
        # between retained rows still creates a boundary, even if its counters
        # have already exceeded the last archived value by the next archive tick.
        last = model.history_sample
        if last:
            before = last.get("values", last)
            values = sample.get("values", sample)
            if ((last["source"], last["run_id"]) != (sample["source"], sample["run_id"])
                    or sample.get("monotonic", at) < last.get("monotonic", last["at"])
                    or any(number(values.get(k)) and number(before.get(k)) and values[k] < before[k]
                           for k in HISTORY_VALUES if k not in ("running", "waiting", "kv"))):
                self.gaps.add(model.id)
        model.history_sample = sample
        # Snapshot identity is independent of the collector's read time and fallback reads.
        previous = rows[-1]["counters"] if rows else None
        if previous and (rows[-1]["source"], previous["run_id"],
                         previous.get("monotonic", previous["at"])) == (
                             sample["source"], sample["run_id"], sample.get("monotonic", at)):
            return
        if previous and model.id not in self.gaps and 0 <= at - previous["at"] < HISTORY_SPACING:
            return
        self.seq += 1
        rows.append({"seq": self.seq, "observed_at": now, "source": sample["source"],
                     "counters": sample, "boundary": model.id in self.gaps})
        self.gaps.discard(model.id)

    def delta(self, model_id: str, since: int | None) -> list:
        rows = self.rows.get(model_id, ())
        items = list(rows)[-1:] if since is None else [r for r in rows if r["seq"] > since]
        if len(items) > HISTORY_DELTA_SAMPLES:
            items = items[-HISTORY_DELTA_SAMPLES:]
            items[0] = {**items[0], "boundary": True}
        return items

    def snapshot(self, active_models, now: float, service_started: float) -> dict:
        self.prune(active_models, now)
        return {"generated_at": now, "service_started": service_started, "history_cursor": self.seq,
                "counter_history": {key: list(rows) for key, rows in self.rows.items()}}


class Collector:
    """Decides which reads are due, sends them through the client and keeps the results."""

    def __init__(self, sources, client: ReadOnlyClient, *, quiet_path: Path = QUIET_PATH,
                 node_status_path: Path | None = NODE_STATUS_PATH, recovery_path: Path | None = RECOVERY_PATH,
                 node_reports_path: Path | None = NODE_REPORTS_PATH,
                 live_path=Path("/run/sparkring/dashboard-live.json"),
                 viewer_path=Path("/run/sparkring-dashboard/viewer"),
                 external_path: Path | None = EXTERNAL_PATH,
                 clock=time.time, cpu_clock=time.process_time):
        self.sources = list(sources)
        self.client = client
        self.external_path = Path(external_path) if external_path else None
        self.externals: dict = {}     # endpoint id -> External, from the external list file
        self.external_stamp = None
        self.external_problem = None
        self.quiet_path = Path(quiet_path) if quiet_path else None
        self.node_status_path = Path(node_status_path) if node_status_path else None
        self.recovery_path = Path(recovery_path) if recovery_path else None
        self.node_reports_path = Path(node_reports_path) if node_reports_path else None
        self.node_reports = []
        self.live_path, self.viewer_path = live_path, viewer_path
        self.live_telemetry = {}
        self.live_startup, self.operations = {}, []
        self.next_lease = 0
        self.recovery: dict = {}      # deployment directory name -> the recovery timer's latest finding
        self.clock, self.cpu_clock = clock, cpu_clock
        self.lock = threading.Lock()
        self.models: dict = {}
        self.events: collections.deque = collections.deque(maxlen=MAX_EVENTS)
        self.started = clock()
        self.last_view = None
        self.next_files = 0.0
        self.reload_requested = threading.Event()   # SIGHUP: re-read the host files at the next cycle
        self.last_cycle = None
        self.quiet = False
        self.node_status = None
        self.cycles = 0
        self.cycle_cpu = collections.deque(maxlen=120)   # CPU seconds of recent cycles that sent requests
        self.history_store = HistoryStore()
        self.history = self.history_store.rows
        self.history_gaps = self.history_store.gaps

    @property
    def history_seq(self) -> int:
        return self.history_store.seq

    @history_seq.setter
    def history_seq(self, value: int) -> None:
        self.history_store.seq = value

    # -- inputs ----------------------------------------------------------------------------
    def viewed(self, now) -> bool:
        return self.last_view is not None and now - self.last_view <= VIEWER_SECONDS

    def mark_viewed(self, now=None) -> None:
        """A browser fetched the status: poll at the viewed cadence from now on."""
        now = self.clock() if now is None else now
        with self.lock:
            was = self.viewed(now)
            self.last_view = now
            if self.viewer_path and now >= self.next_lease:
                try:
                    self.viewer_path.touch()
                except OSError:
                    pass
                self.next_lease = now + METRICS_VIEWED_SECONDS
            if not was:
                for model in self.models.values():
                    model.next_metrics = min(model.next_metrics, now)

    def request_runtime(self, model_id: str, now=None) -> bool:
        """Read one model's runtime status again at the next cycle; at most once per RUNTIME_REFRESH_SECONDS."""
        now = self.clock() if now is None else now
        with self.lock:
            model = self.models.get(model_id)
            if model is None or (model.runtime_requested_at is not None
                                 and now - model.runtime_requested_at < RUNTIME_REFRESH_SECONDS):
                return False
            model.runtime_requested_at, model.runtime_due = now, True
            return True

    def request_reload(self) -> None:
        """Re-read every host file at the next cycle (the SIGHUP handler; systemctl reload)."""
        self.reload_requested.set()

    def read_status_files(self) -> None:
        self.node_reports = []
        if self.node_reports_path is not None:
            try:
                doc = read_json(self.node_reports_path)
                if doc.get("schema") == "sparkring-dashboard-nodes/v1" and isinstance(doc.get("nodes"), list):
                    self.node_reports = doc["nodes"][:256]
            except (OSError, ValueError, AttributeError):
                pass
        if self.node_status_path is not None:
            try:
                self.node_status = read_json(self.node_status_path)
            except (OSError, ValueError):
                self.node_status = None
        if self.recovery_path is not None:
            self.recovery = recovery_findings(self.recovery_path)
        self.reload_externals()

    def reload_externals(self) -> None:
        """Re-read the external list when its stamp changed; keep each listed endpoint's state across re-reads."""
        if self.external_path is None:
            return
        try:
            stat = self.external_path.stat()
            stamp = (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)
        except OSError:
            stamp = None
        if stamp == self.external_stamp and self.external_stamp is not None:
            return
        self.external_stamp = stamp
        try:
            rows = read_external(self.external_path)
            self.external_problem = None
        except (OSError, ValueError) as error:
            rows, self.external_problem = [], str(error)
        with self.lock:
            wanted = {row["id"]: row for row in rows}
            for identifier in [i for i in self.externals if i not in wanted]:
                del self.externals[identifier]
            for identifier, row in wanted.items():
                current = self.externals.get(identifier)
                if current is None or (current.row["host"], current.row["port"]) != (row["host"], row["port"]):
                    self.externals[identifier] = External(row)
                else:
                    current.row = row

    def reload_sources(self, force: bool = False) -> None:
        """Re-read each fabric's document and site file whose stamp changed (all of them when
        `force`), and follow the deployments they list: a model per row, kept across re-reads."""
        for source in self.sources:
            source.refresh(force)
        hosts, wanted = set(), {}
        for source in self.sources:
            unmanaged = unmanaged_groups(source.fabric, [*self.node_reports, self.node_status], source.deployments,
                                         self.last_cycle if self.last_cycle is not None else self.clock()) if source.fabric else []
            hidden = {r["id"] for group in unmanaged for r in group["stopped_records"]}
            pending = deployments_from_site({"schema": SITE_SCHEMA, "deployments": [op["deployment"] for op in self.operations]},
                                            len(source.fabric["positions"])) if source is self.sources[0] and source.fabric else []
            occupied = {p for row in pending for p in row["positions"]}
            rows = [r for r in source.deployments if r["id"] not in hidden and not occupied.intersection(r["positions"])]
            for row in rows + pending + [r for r in unmanaged if not occupied.intersection(r["positions"])]:
                if row["api_host"]:
                    hosts.add(row["api_host"])
                wanted[(source.ring_id(), row["id"])] = (source, row)
        with self.lock:
            hosts.update(external.row["host"] for external in self.externals.values())
        self.client.allow(hosts)
        with self.lock:
            for model_id in [m for m, model in self.models.items() if model.key not in wanted]:
                del self.models[model_id]
            known = {model.key: model for model in self.models.values()}
            for key, (source, row) in wanted.items():
                if key in known:
                    if (known[key].row.get("api_host"), known[key].row.get("api_port"), known[key].row.get("containers")) != (
                            row.get("api_host"), row.get("api_port"), row.get("containers")) and row.get("unmanaged"):
                        fresh = Model(source, row)
                        self.models[fresh.id] = fresh
                        self.history_gaps.add(fresh.id)
                    known[key].row = row
                else:
                    model = Model(source, row)
                    self.models[model.id] = model

    # -- one cycle -------------------------------------------------------------------------
    def clock_went_back(self, now: float) -> None:
        """The wall clock stepped back, as an NTP correction after boot or a manual date does.

        Every schedule here is kept in that clock, so each read would otherwise wait out the whole
        step: the reads fall due now. Raw observations from the clock's future are invalidated,
        and a viewer or a state that the old clock dated later than now is dated now."""
        print(f"sparkring dashboard: the clock went back by {self.last_cycle - now:.0f} s; reads rescheduled",
              file=sys.stderr, flush=True)
        self.next_files = now
        self.next_lease = now
        with self.lock:
            self.history_gaps.update(self.models)
            if self.last_view is not None and self.last_view > now:
                self.last_view = now
            for model in self.models.values():
                model.next_metrics = min(model.next_metrics, now)
                model.next_models = min(model.next_models, now)
                if model.runtime_requested_at is not None and model.runtime_requested_at > now:
                    model.runtime_requested_at = None
                if model.state_since is not None and model.state_since > now:
                    model.state_since = now
                model.metrics_at = None

    def cycle(self, now=None) -> None:
        now = self.clock() if now is None else now
        if self.last_cycle is not None and now < self.last_cycle - CLOCK_STEP_SECONDS:
            self.clock_went_back(now)
        self.last_cycle = now
        # Host files first, in quiet mode too: two stats a second, and no request to any Spark.
        forced = self.reload_requested.is_set()
        if forced:
            self.reload_requested.clear()
        if forced or now >= self.next_files:
            self.read_status_files()
            self.next_files = now + FILES_SECONDS
        self.read_live(now)
        self.reload_sources(forced)
        # Quiet mode is checked on every cycle (a stat and a small directory listing a second), so a
        # hold takes effect before a measurement that starts right after it.
        self.quiet = bool(self.quiet_path and quiet_state(self.quiet_path, now)["quiet"])
        with self.lock:
            self.prune_history(now)
        if self.quiet:
            with self.lock:
                self.history_gaps.update(self.models)
            return
        before = self.cpu_clock()
        sent = False
        with self.lock:
            models = list(self.models.values())
            viewed = self.viewed(now)
        # One outstanding request per group, at most eight workers. Independent
        # heads cannot serialize healthy samples behind a slow head's timeout.
        if len(models) > 1 and viewed:
            with ThreadPoolExecutor(max_workers=8, thread_name_prefix="dashboard-metrics") as pool:
                sent = any(list(pool.map(lambda model: self.poll(model, now, viewed), models)))
        else:
            for model in models:
                sent = self.poll(model, now, viewed) or sent
        with self.lock:
            externals = list(self.externals.values())
        for external in externals:
            sent = self.poll_external(external, now, viewed) or sent
        with self.lock:
            for model in models:
                if viewed:
                    self.remember(model, now)
                else:
                    self.history_gaps.add(model.id)
        if sent:
            self.cycle_cpu.append(self.cpu_clock() - before)
            self.cycles += 1

    def read_live(self, now):
        self.live_telemetry, self.live_startup, self.operations = {}, {}, []
        if not self.viewed(now) or not self.live_path or (self.quiet_path and quiet_state(self.quiet_path, now)["quiet"]):
            return
        try:
            live = read_json(self.live_path)
            if number(live.get("at")) and -5 <= now - live["at"] <= 6:
                self.live_telemetry = live.get("telemetry", {})
                raw = live.get("startup", {})
                self.live_startup = startup.project(raw, list(raw)[:8], now)
                self.operations = [op for op in live.get("operations", [])[:8]
                                   if isinstance(op, dict) and isinstance(op.get("deployment"), dict)
                                   and op.get("phase") in startup.PHASES and number(op.get("started_at"))
                                   and number(op.get("at")) and -5 <= now - op["at"] <= 6]
        except (OSError, ValueError, AttributeError, TypeError):
            pass

    def startup_status(self, model):
        deployment = model.row.get("deployment_id")
        ranks = startup.group(self.live_startup.get(deployment, []), model.row["positions"])
        operation = next((op for op in self.operations if op["deployment"].get("deployment_id") == deployment), None)
        if operation:
            # A previous run's containers must not hide checkpoint preparation.
            if not ranks or ranks["started_at"] < operation["started_at"] or ranks["phase"] == "starting":
                return {k: v for k, v in operation.items() if k != "deployment"}
            ranks["started_at"] = min(operation["started_at"], ranks["started_at"])
        return ranks

    def poll(self, model: Model, now: float, viewed: bool) -> bool:
        """Send the reads that are due for one model; True when any request was sent.

        A model whose /metrics answer is serving: vLLM's API server listens only once its engine
        is ready. A refused connection is a stopped model, a timeout an unreachable Spark and an
        HTTP error a model still starting. A /metrics answer that names a different model means
        another deployment of an overlapping slot holds the port, and this one is idle. A deployment
        whose last recorded operation stopped it is stopped whatever its port does."""
        row = model.row
        host, port = row["api_host"], row["api_port"]
        raw_engine = (row.get("launch") or {}).get("engine") or row.get("engine")
        adapter = None if raw_engine == "flare" else engine_adapter.detect_engine(row)
        if row.get("unmanaged") and (host is None or port is None):
            self.set_state(model, "busy", now)
            return False
        if row["stopped"]:
            self.set_state(model, "stopped", now)
            model.metrics = model.metrics_at = None
            return False
        if host is None or port is None:
            # Managed generic container with no HTTP API: track running state without HTTP probes.
            self.set_state(model, "serving", now)
            return False
        if not viewed:
            return False
        starting = self.startup_status(model)
        if starting and (starting["phase"] == "failed" or starting["started_at"] > (model.metrics_at or 0)) and model.state == "serving":
            model.next_metrics = min(model.next_metrics, now)
        sent = False
        cadence = METRICS_VIEWED_SECONDS
        if model.state == "serving" and model.metrics_at is not None:
            model.next_metrics = min(model.next_metrics, model.metrics_at + cadence)
        if now >= model.next_metrics:
            sent = True
            fetched = self.client.get(host, port, "/metrics")
            if fetched.ok:
                text = fetched.body.decode("utf-8", "replace")
                metrics = parse_flare_as_metrics(text) if raw_engine == "flare" else parse_metrics(text)
                if not row.get("unmanaged") and row.get("model") and metrics.get("model_name") and metrics["model_name"] != row["model"]:
                    state = "idle"
                    with self.lock:
                        model.metrics = None
                        model.metrics_at = None
                else:
                    state = "serving"
                    with self.lock:
                        model.observe_metrics(metrics, now)
                model.next_metrics = now + cadence
            else:
                state = {"refused": "stopped", "timeout": "offline", "unreachable": "offline"}.get(
                    fetched.failure, "not_ready")
                if row["stopped"]:
                    state = "stopped"  # the records say its last operation stopped it
                if row.get("unmanaged") or (adapter is not None and adapter.name == "sglang" and fetched.failure == "http"):
                    if row.get("unmanaged"):
                        state = ("serving" if fetched.failure == "http" and model.models_ok_at is not None
                                 and 0 <= now - model.models_ok_at < MODELS_SECONDS else "busy")
                    elif model.models_ok_at is not None and 0 <= now - model.models_ok_at < MODELS_SECONDS:
                        state = "serving"
                    # SGLang can serve without --enable-metrics. Retain the same
                    # read paths and cadence even when its counters are absent.
                    if now >= model.next_models:
                        model.next_models = now + MODELS_SECONDS
                        listed = self.models_listed(self.client.get(host, port, "/v1/models"))
                        if listed:
                            state = "serving"
                            with self.lock:
                                model.models_ok_at = now
                                model.model = listed.get("id") or model.model
                                model.max_model_len = listed.get("max_model_len") or model.max_model_len
                with self.lock:
                    model.metrics = None
                    model.metrics_at = None
                model.next_metrics = now + max(cadence, FAILED_SECONDS)
            model.api_state = state
        state = getattr(model, "api_state", model.state)
        if starting and (state != "serving" or starting["phase"] in ("installing", "failed")):
            state = "starting" if starting["phase"] == "ready" else starting["phase"]
        self.set_state(model, state, now)
        if model.state == "serving" and now >= model.next_models:
            sent = True
            model.next_models = now + MODELS_SECONDS
            listed = self.models_listed(self.client.get(host, port, "/v1/models"))
            if listed:
                with self.lock:
                    model.models_ok_at = now
                    model.model = listed.get("id") or model.model
                    model.max_model_len = listed.get("max_model_len") or model.max_model_len
        if (model.state == "serving" and model.runtime_due and raw_engine != "flare"
                and (adapter is None or adapter.supports_runtime_status)):
            sent = True
            model.runtime_due = False
            fetched = self.client.get(host, port, "/v1/sparkring/status")
            runtime = None
            if fetched.ok:
                try:
                    runtime = read_runtime_status(json.loads(fetched.body))
                except (ValueError, AttributeError, TypeError):
                    runtime = None
            with self.lock:
                model.runtime = runtime
        return sent

    def poll_external(self, external: External, now: float, viewed: bool) -> bool:
        """Send the reads due for one external endpoint; True when any request was sent.

        An endpoint whose /metrics answers is serving; a refused connection means nothing listens,
        a timeout an unreachable host and an HTTP error a server that is not ready. /v1/models is
        read once a minute while it serves, for the model's name, root and context length."""
        if not viewed:
            return False
        row = external.row
        host, port = row["host"], row["port"]
        sent = False
        if external.state == "serving" and external.metrics_at is not None:
            external.next_metrics = min(external.next_metrics, external.metrics_at + METRICS_VIEWED_SECONDS)
        if now >= external.next_metrics:
            sent = True
            fetched = self.client.get(host, port, "/metrics")
            if fetched.ok:
                metrics = parse_flare_metrics(fetched.body.decode("utf-8", "replace")) if row["kind"] == "flare" else {}
                with self.lock:
                    external.observe_metrics(metrics, now)
                state = "serving"
                external.next_metrics = now + METRICS_VIEWED_SECONDS
            else:
                state = {"refused": "stopped", "timeout": "offline", "unreachable": "offline"}.get(fetched.failure, "not_ready")
                with self.lock:
                    external.metrics, external.metrics_at, external.output_tps, external.sample = None, None, None, None
                external.next_metrics = now + max(METRICS_VIEWED_SECONDS, FAILED_SECONDS)
            self.set_external_state(external, state, now)
        if external.state == "serving" and now >= external.next_models:
            sent = True
            external.next_models = now + MODELS_SECONDS
            listed = self.models_listed(self.client.get(host, port, "/v1/models"))
            if listed:
                with self.lock:
                    external.model = listed.get("id") or external.model
                    external.root = listed.get("root") or external.root
                    external.max_model_len = listed.get("max_model_len") or external.max_model_len
        return sent

    def set_external_state(self, external: External, state: str, now: float) -> None:
        with self.lock:
            if state == external.state:
                return
            previous, external.state, external.state_since = external.state, state, now
            if previous is not None or state == "serving":
                self.events.append({"at": now, "stack": external.row["label"], "text": LABELS[state],
                                    "kind": state})

    def external_member(self, external: External, now: float) -> dict:
        """One external endpoint as the page shows it: identity, state and the figures of its last read."""
        row, metrics = external.row, external.metrics or {}
        serving = external.state == "serving"

        def ratio(numerator, denominator):
            top, bottom = metrics.get(numerator), metrics.get(denominator)
            return (top / bottom) if top is not None and bottom else None

        stats = None
        if serving and metrics:
            kv_total, kv_free = metrics.get("kv_tokens_total"), metrics.get("kv_tokens_free")
            stats = {"output_tps": external.output_tps,
                     "tokens_last_minute": metrics.get("tokens_last_minute"),
                     "active_requests": metrics.get("active_requests"), "pending_requests": metrics.get("pending_requests"),
                     "request_capacity": metrics.get("request_capacity"),
                     "kv_in_use": ((kv_total - kv_free) / kv_total) if kv_total and kv_free is not None else None,
                     "kv_tokens_total": kv_total, "kv_tokens_cached": metrics.get("kv_tokens_cached"),
                     "uptime_seconds": metrics.get("uptime_seconds"),
                     "generated_tokens": metrics.get("generated_tokens"), "prefill_tokens": metrics.get("prefill_tokens"),
                     "requests_completed": metrics.get("requests_completed"), "requests_failed": metrics.get("requests_failed"),
                     "http_requests": metrics.get("http_requests"),
                     "draft_acceptance": ratio("drafts_accepted", "drafts_offered"),
                     "row_cache_hit_rate": (metrics["row_cache_hits"] / (metrics["row_cache_hits"] + metrics["row_cache_misses"])
                                            if metrics.get("row_cache_hits") is not None and metrics.get("row_cache_misses") is not None
                                            and metrics["row_cache_hits"] + metrics["row_cache_misses"] else None),
                     "prefix_hit_rate": ratio("prefix_hits", "prefix_lookups")}
        return {"id": external.id, "label": row["label"], "kind": row["kind"], "host": row["host"], "port": row["port"],
                "position": row.get("position"),
                "endpoint": f"http://{row['host']}:{row['port']}/v1", "metrics_url": f"http://{row['host']}:{row['port']}/metrics",
                "state": external.state, "state_label": LABELS[external.state], "state_since": external.state_since,
                "model": external.model, "root": external.root, "max_model_len": external.max_model_len,
                "metrics_problem": FLARE_METRICS_PROBLEM if serving and row["kind"] == "flare" and not metrics else None,
                "metrics_at": external.metrics_at, "stats": stats}

    def external_ring_member(self, external: External, source: Source, now: float, color: int) -> dict:
        """An external endpoint placed on a ring, in the shape of member(): a one-Spark group at its listed
        position, with the endpoint's figures as ``live`` and its card document under the same keys as
        external_member()."""
        card = self.external_member(external, now)
        row, stats = external.row, card["stats"]
        position = row["position"]
        spark = next((p for p in source.fabric["positions"] if p["position"] == position), {})
        serving = external.state == "serving"
        runtime_name = "Flare" if row["kind"] == "flare" else "OpenAI API"
        return {
            **card,
            "name": run_name([position]), "profile": None, "start_command": None,
            "unmanaged": False, "gpu_job": False, "launch": {},
            "ownership_label": "Not installed by SparkRing: no automatic recovery, no install record",
            "group_note": None, "containers": [], "stopped_records": [],
            "startup": None, "spark_startup": None,
            "model_short": short_model(external.model), "details_url": None,
            "layout": {"label": runtime_name, "count": 1, "tp": 1, "dcp": None},
            "live": {"output_tps": stats["output_tps"], "running": stats["active_requests"],
                     "waiting": stats["pending_requests"], "kv": stats["kv_in_use"], "read_at": external.metrics_at}
            if stats else None,
            "counters": None, "plugin_counters": None, "counter_samples": [],
            "totals": {"finished": stats["requests_completed"], "preemptions": None,
                       "output_tokens": stats["generated_tokens"], "prompt_tokens": stats["prefill_tokens"]}
            if stats else None,
            "thinking": None, "thinking_default": None, "thinking_provenance": None,
            "settings": None, "nodes": [], "capacity": None, "workers": None, "image": None, "transport": None,
            "sparks": [{"name": spark.get("hostname", str(position)), "address": spark.get("address"),
                        "lan_address": spark.get("lan_address"), "up": True if serving else None,
                        "position": position, "container": None}],
            "history": [],
            "arc": {"positions": [position], "first": position, "last": position, "size": 1,
                    "run": run_name([position]), "source": "external", "source_label": "external endpoint list",
                    "inferred": False, "detail": None, "color": color},
            "ring": source.ring_id(),
            "head": {"position": position, "name": spark.get("hostname"), "address": row["host"], "port": row["port"],
                     "container": None},
            "logs": log_commands(spark.get("hostname"), None),
            "runtime_read": False, "recovery": None, "external": True,
        }

    @staticmethod
    def models_listed(fetched: Fetched) -> dict | None:
        if not fetched.ok:
            return None
        try:
            data = json.loads(fetched.body).get("data") or []
        except (ValueError, AttributeError):
            return None
        return data[0] if data and isinstance(data[0], dict) else None

    def set_state(self, model: Model, state: str, now: float) -> None:
        with self.lock:
            if state == model.state:
                return
            previous, model.state, model.state_since = model.state, state, now
            if state != "serving":
                model.runtime = None if state != "not_ready" else model.runtime
            text = LABELS[state] + (f": {model.model}" if state == "serving" and model.model else "")
            if previous is not None or state == "serving":
                self.events.append({"at": now, "stack": run_name(model.row["positions"]), "text": text,
                                    "kind": state})

    def run(self, stop: threading.Event) -> None:
        while not stop.is_set():
            cycle_started = time.monotonic()
            try:
                self.cycle()
            except Exception as error:  # one bad response must not stop the page
                print(f"sparkring dashboard: collection failed: {error!r}", file=sys.stderr, flush=True)
            stop.wait(max(0.05, 1.0 - (time.monotonic() - cycle_started)))

    # -- the status document -----------------------------------------------------------------
    def plugin_snapshot(self, model, now):
        fallback = {"run_id": (model.metrics or {}).get("started")}
        deployment = model.row.get("deployment_id")
        # The root agent forwards head snapshots through the existing SSH path.
        # This service reads only its local projection and the inventory cache.
        reports = [self.node_status, *self.node_reports]
        candidates = [self.live_telemetry.get(deployment)] + [report["telemetry"].get(deployment) for report in reports
                      if isinstance(report, dict) and isinstance(report.get("telemetry"), dict)]
        candidates.append((self.recovery.get(model.row["id"]) or {}).get("telemetry"))
        fresh = [p for p in candidates if plugin_fresh(p, fallback, now)
                 and (not self.viewed(now) or now - p["at"] <= 12)]
        chosen = max(fresh, key=lambda p: p["at"], default=None)
        metrics = model.metrics or {}
        if (chosen and number(model.metrics_at) and model.metrics_at > chosen["at"]
                and metrics.get("running") == 0 and metrics.get("waiting") == 0
                and (chosen["running"] != 0 or chosen["waiting"] != 0)):
            return None  # a newer idle observation must not inherit a busy plugin interval
        return chosen

    def prune_history(self, now):
        self.history_store.prune(self.models, now)

    def remember(self, model, now):
        self.history_store.remember(model, self.plugin_snapshot(model, now), now)

    def history_snapshot(self, now=None):
        now = self.clock() if now is None else now
        with self.lock:
            return self.history_store.snapshot(self.models, now, self.started)

    def snapshot(self, now=None, since=None) -> dict:
        """The sparkring-dashboard/v1 document: the fields the page reads, in the shape it reads them."""
        now = self.clock() if now is None else now
        with self.lock:
            models = list(self.models.values())
            groups, rings = [], []
            color = 0
            externals = sorted(self.externals.values(), key=lambda e: e.row["id"])
            placed: set = set()
            for source in self.sources:
                fabric = source.fabric
                members = []
                for model in sorted(models, key=lambda m: (min(m.row["positions"]), m.id)):
                    if model.source is source:
                        member = self.member(model, now, color)
                        member["counter_samples"] = self.history_store.delta(model.id, since)
                        members.append(member)
                        color += 1
                # An endpoint listed with a position joins the first ring whose fabric has that position. A
                # container the host agents saw on that Spark without a known engine is that endpoint's own
                # server, so its "GPU in use" row gives way to the endpoint's card, which then also names the
                # stopped install records that row carried for the Spark.
                here: dict = {}
                for external in externals:
                    position = external.row.get("position")
                    if fabric and position is not None and external.id not in placed and position < fabric["size"]:
                        here[position] = self.external_ring_member(external, source, now, color)
                        placed.add(external.id)
                        color += 1
                kept = []
                for member in members:
                    if member["gpu_job"] and set(member["arc"]["positions"]) <= set(here):
                        for position in member["arc"]["positions"]:
                            known = {r["id"] for r in here[position]["stopped_records"]}
                            here[position]["stopped_records"] += [r for r in member["stopped_records"]
                                                                  if r["id"] not in known]
                    else:
                        kept.append(member)
                members = kept + list(here.values())
                members.sort(key=lambda m: m["arc"]["first"])
                groups.append({"id": source.ring_id(), "name": self.ring_name(source), "kind": "ring",
                               "members": members})
                if fabric:
                    rings.append(self.ring(source, members, now))
            events = list(self.events)[::-1][:60]
            quiet, viewed = self.quiet, self.viewed(now)
            cpu = list(self.cycle_cpu)
            cursor = self.history_seq
            externals = [self.external_member(e, now) for e in externals if e.id not in placed]
            external_problem = self.external_problem
        problems = [s.problem for s in self.sources if s.problem]
        topology = {"source": "fabric" if rings else "none", "detail": "; ".join(problems) or None,
                    "rings": len(rings)}
        counters = self.client.counters()
        return {"schema": SCHEMA, "title": rings[0]["name"] if len(rings) == 1 else "SparkRing",
                "generated_at": now, "service_started": self.started,
                "history_cursor": cursor,
                "poll_seconds": METRICS_VIEWED_SECONDS, "groups": groups, "rings": rings,
                "ring": rings[0] if len(rings) == 1 else None, "topology": topology, "events": events,
                "node": self.node_summary(),
                "external": externals, "external_problem": external_problem,
                "collector": {"quiet": quiet, "viewed": viewed, "cycles": self.cycles,
                              "metrics_seconds": METRICS_VIEWED_SECONDS if viewed else None,
                              "models_seconds": MODELS_SECONDS,
                              "cpu_ms_per_cycle": round(sum(cpu) / len(cpu) * 1000, 2) if cpu else None,
                              "requests": counters["requests"], "received_bytes": counters["received_bytes"],
                              "uptime_seconds": now - self.started}}

    def ring_name(self, source) -> str:
        fabric = source.fabric
        if not fabric:
            return "fabric"
        return source.display_name or fabric.get("cluster") or "sparkring"

    def member(self, model: Model, now: float, color: int) -> dict:
        row, fabric = model.row, model.source.fabric or {"positions": []}
        hostnames = {p["position"]: p for p in fabric["positions"]}
        positions = row["positions"]
        runtime = model.runtime or {}
        metrics = model.metrics or {}
        serving = model.state == "serving"
        nodes = runtime.get("nodes") or []
        head_position = row.get("head_position", positions[0])
        head = hostnames.get(head_position, {})
        port = row["api_port"] or row.get("head_port")
        endpoint = row.get("display_url") or f"http://{row['api_host']}:{port}/v1"
        if not row["api_host"] or not port:
            endpoint = None
        spark_starting = self.startup_status(model) if not row["stopped"] else None
        starting = spark_starting if not serving else None
        if starting:
            since = starting.get("started_at")
            since = since if number(since) and since > 0 else None
        elif serving:
            # Runtime startup and process start are recorded events. An older
            # runtime snapshot must not carry a prior run's age across a restart.
            starts = [t for t in (runtime.get("started_at"), metrics.get("started"))
                      if number(t) and t > 0]
            since = max(starts) if starts else row.get("serving_at")
        elif model.state == "stopped":
            since = row.get("stopped_at") if row["stopped"] else None
        elif model.state in startup.PHASES or model.state == "not_ready":
            since = None
        else:
            since = model.state_since
        capacity = dict(model.capacity) if model.capacity else None
        if capacity and runtime.get("settings"):
            capacity["max_num_seqs"] = runtime["settings"].get("max_num_seqs")
        launch = row.get("launch") or {}
        raw_engine = launch.get("engine") or row.get("engine")
        flare = raw_engine == "flare"
        if flare:
            engine_info = {
                "engine": "flare",
                "label": "Flare",
                "badge": "Flare",
                "api_kind": "openai",
                "supports_metrics": True,
                "supports_runtime_status": False,
                "parallelism": {"tp": len(positions), "pp": None, "dp": None, "ep": None, "dcp": None,
                                "world_size": len(positions), "summary": f"TP{len(positions)}"},
            }
        else:
            adapter = engine_adapter.detect_engine(row)
            engine_info = adapter.dashboard_summary(row, runtime)
        container = None if flare else next(
            (c["name"] for c in row["containers"] if c["position"] == head_position), None)
        gpu_job = bool(row.get("unmanaged") and launch.get("engine") == "unknown")
        process_only_generic = (not row.get("unmanaged") and engine_info["engine"] == "generic"
                                and engine_info["api_kind"] == "process")
        sparks = []
        for position in positions:
            spark = hostnames.get(position, {})
            up = True if serving else (False if model.state == "offline" and position == positions[0] else None)
            sparks.append({"name": spark.get("hostname", str(position)), "address": spark.get("address"),
                           "lan_address": spark.get("lan_address"), "up": up, "position": position,
                           "container": None if flare else next(
                               (c["name"] for c in row["containers"] if c["position"] == position), None)})
        thought = None if (gpu_job or engine_info["engine"] == "generic") else thinking_state(row, runtime.get("settings"))
        managed_layout_label = (
            engine_info["parallelism"]["summary"]
            if engine_info["engine"] != "vllm"
            else layout_label(len(positions))
        )
        return {
            "id": model.id, "name": ("Spark " if len(positions) == 1 else "Sparks ") + ", ".join(map(str, positions))
            if row.get("unmanaged") else run_name(positions),
            "profile": row.get("profile"),
            "engine": engine_info["engine"],
            "engine_summary": engine_info,
            "start_command": start_command(row),
            "unmanaged": bool(row.get("unmanaged")), "gpu_job": gpu_job, "flare": flare,
            "api_local": bool(row.get("api_local")), "launch": launch,
            "ownership_label": "Not installed by SparkRing: no automatic recovery, no install record" if row.get("unmanaged") else None,
            "group_note": row.get("group_note"), "containers": row["containers"] if row.get("unmanaged") else [],
            "stopped_records": row.get("stopped_records", []),
            "startup": starting,
            "spark_startup": spark_starting,
            "state": model.state,
            "state_label": ("GPU in use" if gpu_job else "Running" if process_only_generic and serving
                            else LABELS.get(model.state, "Checking")),
            "state_since": since,
            "model": model.model, "model_short": short_model(model.model), "max_model_len": model.max_model_len,
            "metrics_problem": metrics.get("metrics_problem") if serving else None,
            "endpoint": endpoint,
            # The runtime-status view asks the workers for a report every 5 s while it is open.
            "details_url": f"http://{row['api_host']}:{port}/v1/sparkring/status/view" if model.runtime else None,
            "layout": {"label": "Flare" if flare else parallelism(launch)
                       if row.get("unmanaged") else managed_layout_label if serving else None, "count": len(positions),
                       "tp": len(positions) if flare else launch.get("tp") if row.get("unmanaged") else (
                           runtime.get("tp") if runtime.get("tp") is not None else engine_info["parallelism"]["tp"]
                       ),
                       "pp": launch.get("pp") if row.get("unmanaged") else engine_info["parallelism"]["pp"],
                       "ep": launch.get("ep") if row.get("unmanaged") else engine_info["parallelism"]["ep"],
                       "dcp": launch.get("dcp") if row.get("unmanaged") else
                       (runtime.get("settings") or {}).get("decode_context_parallel_size")},
            "live": {key: metrics.get(key) for key in ("running", "waiting", "kv")} if model.metrics else None,
            "counters": {"source": "metrics", "at": model.metrics_at, "run_id": metrics.get("started"),
                         "values": {key: value for key, value in metrics.items()
                                    if isinstance(value, (int, float))}} if model.metrics else None,
            "plugin_counters": self.plugin_snapshot(model, now),
            "totals": {"finished": metrics.get("finished"), "preemptions": metrics.get("preemptions"),
                       "output_tokens": metrics.get("gen"), "prompt_tokens": metrics.get("prompt")}
            if model.metrics else None,
            "thinking": thinking.deployment_text(thought) if thought else None,
            "thinking_default": thought, "thinking_provenance": thinking.provenance_text(thought),
            "settings": runtime.get("settings"), "nodes": nodes, "capacity": capacity if serving else None,
            "workers": ({"received": len(positions), "expected": row.get("expected_sparks") or len(positions)}
                        if flare else runtime.get("workers")),
            "image": runtime.get("image"), "transport": runtime.get("transport"),
            "sparks": sparks,
            "history": [],
            "arc": {"positions": positions, "first": positions[0], "last": positions[-1], "size": len(positions),
                    "run": run_name(positions), "source": "agent" if row.get("unmanaged") else "deployment",
                    "source_label": "agent launch facts" if row.get("unmanaged") else "deployment record",
                    "inferred": False, "detail": None, "color": color},
            "ring": model.source.ring_id(),
            "head": {"position": head_position, "name": head.get("hostname"), "address": row["api_host"], "port": port,
                     "container": container},
            "logs": log_commands(head.get("hostname"), container),
            "runtime_read": model.runtime is not None,
            "recovery": {k: v for k, v in self.recovery[row["id"]].items() if k != "telemetry"}
            if row["id"] in self.recovery else None,
        }

    def ring(self, source: Source, members: list, now: float) -> dict:
        fabric = source.fabric
        owners: dict = {}
        for member in members:
            for position in member["arc"]["positions"]:
                owners.setdefault(position, []).append(member["id"])
        local = socket.gethostname()
        # A position's first member is the one that serves it; a stopped record sharing the position follows.
        states = {m["id"]: m["state"] for m in members}
        positions = []
        for row in fabric["positions"]:
            reports = [d for d in [self.node_status, *self.node_reports] if isinstance(d, dict)
                       and row.get("node_id") and d.get("node_id") == row["node_id"]
                       and number(d.get("observed_at"))]
            cached = max(reports, key=lambda d: d["observed_at"], default={})
            busy = sorted(owners.get(row["position"]) or [], key=lambda i: states.get(i) != "serving")
            serving = any(m["state"] == "serving" and m["id"] in busy for m in members)
            up = True if serving or row["hostname"] == local else None
            positions.append({"position": row["position"], "name": row["hostname"],
                              "short": row["hostname"].removeprefix("spark-"), "address": row["address"],
                              "up": up, "since": None, "member": busy[0] if busy else None, "members": busy,
                              "run": None, "ports": row.get("ports", {}),
                              "observed_at": cached.get("observed_at"),
                              **spark_cached_details(cached)})
        first = fabric["positions"][0]["hostname"]
        return {"id": source.ring_id(), "name": self.ring_name(source), "node_a": first,
                "short": first.removeprefix("spark-"), "size": fabric["size"], "closed": fabric["closed"],
                "source": "fabric",
                "fabric": {"id": fabric["id"], "cluster": fabric["cluster"], "shape": fabric["shape"],
                           "verified": fabric["verified"], "read_from": [str(source.fabric_path)]},
                "positions": positions, "runs": [],
                "discovery": {"ports": sorted({m["head"]["port"] for m in members if m["head"]["port"]}),
                              "every_seconds": METRICS_VIEWED_SECONDS if self.last_view and self.viewed(now)
                              else None, "at": now}}

    def node_summary(self) -> dict | None:
        status = self.node_status
        if not isinstance(status, dict):
            return None
        return {key: status.get(key) for key in ("hostname", "state", "next_action", "observed_at", "warnings", "error")}
