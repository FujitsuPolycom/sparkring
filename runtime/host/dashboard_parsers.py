"""Pure metric, Flare, and runtime-status parsers for ``sparkring dashboard``.

Zero network I/O, zero filesystem I/O, and zero mutable state: every function
translates Prometheus exposition text, Flare JSON/text snapshots, or
``sparkring-runtime-status/v1`` documents into plain dictionaries and labels.
"""
from __future__ import annotations

import json
import re

from runtime.common.transport_names import collective_name
from runtime.host.dashboard_rates import number

COUNTERS = {
    "vllm:generation_tokens_total": "gen",
    "vllm:prompt_tokens_total": "prompt",
    "vllm:spec_decode_num_accepted_tokens_total": "accepted",
    "vllm:spec_decode_num_drafts_total": "drafts",
    "vllm:spec_decode_num_draft_tokens_total": "draft_tokens",
    "vllm:num_preemptions_total": "preemptions",
    "vllm:time_to_first_token_seconds_sum": "ttft_sum",
    "vllm:time_to_first_token_seconds_count": "ttft_count",
    "vllm:prefix_cache_queries_total": "pc_queries",
    "vllm:prefix_cache_hits_total": "pc_hits",
    "sglang:generation_tokens_total": "gen",
    "sglang:prompt_tokens_total": "prompt",
    "sglang:time_to_first_token_seconds_sum": "ttft_sum",
    "sglang:time_to_first_token_seconds_count": "ttft_count",
}
SETTING_KEYS = (
    "tensor_parallel_size", "decode_context_parallel_size", "max_model_len", "max_num_seqs", "max_num_batched_tokens",
    "cache_dtype", "quantization", "speculative_method", "num_speculative_tokens",
    "reasoning_parser", "tool_call_parser", "default_chat_template_kwargs",
    "kv_cache_memory_bytes", "prefix_caching_enabled",
)
LABELS = {
    "busy": "Busy: API unavailable", "serving": "Serving", "not_ready": "Not ready", "stopped": "No model running",
    "offline": "Offline", "idle": "Idle", None: "Checking",
    "installing": "Installing", "starting": "Starting", "loading": "Loading weights",
    "compiling": "Compiling", "tuning": "Tuning B12X", "graphs": "Capturing CUDA graphs", "failed": "Failed",
}
MODEL_TAIL_WORDS = {
    "csf", "nvfp4", "fp8", "fp4", "mxfp8", "mxfp4", "int4", "int8", "awq", "gptq", "bf16",
    "fp16", "qad", "spark", "attention", "gguf", "nf3", "exl3",
}
LABEL_RE = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:[^"\\]|\\.)*)"')
LABEL_ESCAPE_RE = re.compile(r"\\(.)")

# Flare's /metrics series the external cards show (ghcr.io/local-inference-lab/flare). Gauges are read as
# they are; counters are read as they are and the generation counter also gives a rate between two reads.
FLARE_GAUGES = {
    "flare_active_requests": "active_requests",
    "flare_pending_requests": "pending_requests",
    "flare_http_request_capacity": "request_capacity",
    "flare_uptime_seconds": "uptime_seconds",
    "flare_generated_tokens_last_minute": "tokens_last_minute",
    "flare_total_kv_tokens": "kv_tokens_total",
    "flare_free_kv_tokens": "kv_tokens_free",
    "flare_cached_kv_tokens": "kv_tokens_cached",
}
FLARE_COUNTERS = {
    "flare_generated_tokens_total": "generated_tokens",
    "flare_prefill_tokens_total": "prefill_tokens",
    "flare_requests_completed_total": "requests_completed",
    "flare_requests_failed_total": "requests_failed",
    "flare_requests_cancelled_total": "requests_cancelled",
    "flare_preemptions_total": "preemptions",
    "flare_speculative_offered_drafts_total": "drafts_offered",
    "flare_speculative_accepted_drafts_total": "drafts_accepted",
    "flare_verification_draft_tokens_total": "draft_tokens",
    "flare_engram_row_cache_hits_total": "row_cache_hits",
    "flare_engram_row_cache_misses_total": "row_cache_misses",
    "flare_cache_lookups_total": "prefix_lookups",
    "flare_cache_hits_total": "prefix_hits",
    "flare_http_requests_total": "http_requests",
}
FLARE_SERIES = {**FLARE_GAUGES, **FLARE_COUNTERS}
# Helios JSON snapshots use field names rather than Prometheus series names.
FLARE_JSON_KEYS = {
    "flare_generated_tokens_total": "generated_tokens",
    "flare_prefill_tokens_total": "prefill_tokens",
    "flare_active_requests": "active",
    "flare_pending_requests": "pending",
    "flare_requests_completed_total": "completed",
    "flare_requests_failed_total": "failed",
    "flare_speculative_accepted_drafts_total": "accepted_drafts",
    "flare_verification_draft_tokens_total": "verification_drafts",
}
FLARE_METRICS_PROBLEM = "No recognized numeric Flare metrics in /metrics response."


def parse_labels(text: str) -> dict:
    """'a="x",b="y"' -> {"a": "x", "b": "y"}, with the exposition format's escapes undone."""
    return {key: LABEL_ESCAPE_RE.sub(lambda m: "\n" if m.group(1) == "n" else m.group(1), value)
            for key, value in LABEL_RE.findall(text)}


def _iter_prometheus_lines(text: str):
    """Yield ``(name, labels, rest)`` for each non-comment Prometheus exposition line."""
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        brace = line.find("{")
        if brace != -1:
            end = line.rfind("}")
            if end < brace:
                continue
            yield line[:brace], line[brace + 1:end], line[end + 1:]
        else:
            name, _, rest = line.partition(" ")
            yield name, "", rest


def _parse_sample_value(rest: str) -> float | None:
    parts = rest.split()
    if not parts:
        return None
    try:
        return float(parts[0])
    except ValueError:
        return None


def parse_metrics(text: str) -> dict:
    """Serving-engine series the page uses, summed across engines; KV use takes the maximum.

    `cache_info` holds the first engine's vllm:cache_config_info labels; `model_name` the
    model_name label of the first vLLM series; `started` the API process's
    process_start_time_seconds, which identifies one model run."""
    out: dict = {"finished": {}, "cache_info": None, "model_name": None, "started": None}
    kv = None
    for name, labels, rest in _iter_prometheus_lines(text):
        if name == "vllm:cache_config_info":
            if out["cache_info"] is None:
                out["cache_info"] = parse_labels(labels)
            continue
        value = _parse_sample_value(rest)
        if value is None:
            continue
        if out["model_name"] is None and name.startswith(("vllm:", "sglang:")) and 'model_name="' in labels:
            out["model_name"] = parse_labels(labels).get("model_name")
        if name in COUNTERS:
            key = COUNTERS[name]
            out[key] = out.get(key, 0.0) + value
        elif name in ("vllm:num_requests_running", "sglang:num_running_reqs"):
            out["running"] = out.get("running", 0.0) + value
        elif name in ("vllm:num_requests_waiting", "sglang:num_queue_reqs"):
            out["waiting"] = out.get("waiting", 0.0) + value
        elif name in ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc", "sglang:token_usage"):
            kv = value if kv is None else max(kv, value)
        elif name == "vllm:request_success_total":
            reason = parse_labels(labels).get("finished_reason") or "other"
            out["finished"][reason] = out["finished"].get(reason, 0.0) + value
        elif name == "process_start_time_seconds":
            out["started"] = value
    out["kv"] = kv
    return out


def parse_flare_metrics(text: str) -> dict:
    """Flare's Prometheus series or JSON snapshot mapped to the same short names.

    Labelled text series are summed over labels. Only recognized numeric JSON fields
    are used; absent series stay absent, including fields that only the text API emits."""
    out: dict = {}
    try:
        document = json.loads(text)
    except (ValueError, RecursionError):
        pass
    else:
        if not isinstance(document, dict):
            return out
        for name, key in FLARE_SERIES.items():
            value = document.get(name, document.get(FLARE_JSON_KEYS.get(name)))
            if number(value):
                out[key] = value
        page_tokens = document.get("page_tokens")
        if number(page_tokens):
            for field, series in (("total_pages", "flare_total_kv_tokens"),
                                  ("free_pages", "flare_free_kv_tokens"),
                                  ("cached_pages", "flare_cached_kv_tokens")):
                pages = document.get(field)
                if number(pages):
                    out.setdefault(FLARE_SERIES[series], pages * page_tokens)
        return out
    for name, _, rest in _iter_prometheus_lines(text):
        key = FLARE_SERIES.get(name)
        if key is None:
            continue
        value = _parse_sample_value(rest)
        if value is None:
            continue
        out[key] = out.get(key, 0.0) + value
    return out


def parse_flare_as_metrics(text: str) -> dict:
    """Flare's series in the shape the model cards and history already read.

    ``parse_metrics`` serves vLLM and SGLang; this adapter keeps Flare's own
    names as separate series where they are useful and maps the shared
    counters. ``started`` stays None: Flare publishes uptime but no start
    time, and deriving one would split history on every restart.
    """
    flare = parse_flare_metrics(text)
    out: dict = {"finished": {}, "cache_info": None, "model_name": None, "started": None}
    out["metrics_problem"] = None if flare else FLARE_METRICS_PROBLEM
    for source, key in (("generated_tokens", "gen"), ("prefill_tokens", "prompt"),
                        ("drafts_accepted", "accepted"), ("drafts_offered", "drafts"),
                        ("draft_tokens", "draft_tokens"), ("prefix_hits", "pc_hits"),
                        ("prefix_lookups", "pc_queries"), ("preemptions", "preemptions"),
                        ("active_requests", "running"), ("pending_requests", "waiting"),
                        ("request_capacity", "request_capacity"), ("uptime_seconds", "uptime_seconds"),
                        ("tokens_last_minute", "tokens_last_minute"), ("kv_tokens_total", "kv_tokens_total"),
                        ("kv_tokens_free", "kv_tokens_free"), ("kv_tokens_cached", "kv_tokens_cached")):
        if source in flare:
            out[key] = flare[source]
    total, free = flare.get("kv_tokens_total"), flare.get("kv_tokens_free")
    if total and free is not None:
        out["kv"] = (total - free) / total
    for source, key in (("requests_completed", "stop"), ("requests_failed", "error"),
                        ("requests_cancelled", "abort")):
        if source in flare:
            out["finished"][key] = flare[source]
    return out


def capacity_from_cache_info(info: dict | None) -> dict | None:
    """The KV cache budget from vllm:cache_config_info, or None when the gauge lacks it.

    The gauge carries kv_cache_size_tokens, kv_cache_max_concurrency and kv_cache_memory_bytes,
    the figures of the engine's "GPU KV cache size" startup line; no log needs to be read."""
    if not info:
        return None

    def coerce(key, cast):
        try:
            return cast(info[key])
        except (KeyError, TypeError, ValueError):
            return None  # absent, or vLLM's "None" for an unset value

    tokens = coerce("kv_cache_size_tokens", int)
    if tokens is None:
        return None
    return {"kv_tokens": tokens, "concurrency": coerce("kv_cache_max_concurrency", float),
            "kv_bytes": coerce("kv_cache_memory_bytes", int),
            "gpu_memory_utilization": coerce("gpu_memory_utilization", float),
            "block_size": coerce("block_size", int), "max_num_seqs": None, "max_model_len": None,
            "mm": None, "source": "metrics"}


def known(field):
    return field.get("value") if isinstance(field, dict) and field.get("state") == "known" else None


def read_transport(doc: dict) -> dict | None:
    """The transport of the TP group's collectives and the b12x bundle the image carries.

    runtime-status 0.3.6 and later report `tp_collective_transport` per worker; for older
    images the label comes from the TP group's resident backend facts. `label` is the
    transport's display name (``runtime.common.transport_names``).

    `bundle` (and its older alias `profile`) names the b12x RoCEnante bundle in the image,
    whichever transport runs; `bundle_in_use` is True when RoCEnante carries the
    collectives, False when another transport does and None when that is not known. The
    page and the terminal view show the transport, never the bundle name."""
    backend = rocenante = nccl_available = nccl_disabled = collective = sircl_version = None
    for rank in (doc.get("workers") or {}).get("ranks") or []:
        transport = rank.get("transport") or {}
        tp_group = (transport.get("groups") or {}).get("TP") or {}
        backend = backend or known(tp_group.get("b12x_backend"))
        if rocenante is None:
            rocenante = known((tp_group.get("rocenante") or {}).get("enabled"))
        nccl = tp_group.get("nccl") or {}
        if nccl_available is None:
            nccl_available = known(nccl.get("available"))
        if nccl_disabled is None:
            nccl_disabled = known(nccl.get("disabled"))
        for effective in (rank.get("effective") or {}, transport.get("effective") or {}):
            collective = collective or known(effective.get("tp_collective_transport"))
            sircl_version = sircl_version or known(effective.get("tp_sircl_version"))
    provenance = doc.get("provenance") or {}
    bundle = known((provenance.get("b12x_comm_bundle") or {}).get("name")) or known(provenance.get("transport_profile"))
    running = collective
    if collective is None:
        if isinstance(backend, str) and "sircl" in backend.lower():
            running = "sircl"
        elif rocenante is True:
            running = "rocenante"
        elif not backend and nccl_available and not nccl_disabled:
            running = "nccl"
    label = collective_name(running) if running is not None else (str(backend) if backend else None)
    if label is None and bundle is None:
        return None
    nccl_on = None if nccl_available is None and nccl_disabled is None else bool(nccl_available) and not nccl_disabled
    in_use = None if running is None else running == "rocenante"
    return {"label": label, "collective": collective, "sircl_version": sircl_version if collective == "sircl" else None,
            "nccl": nccl_on, "bundle": bundle, "profile": bundle, "bundle_in_use": in_use, "source": "runtime"}


def read_runtime_status(doc: dict) -> dict:
    """The fields of a sparkring-runtime-status/v1 document the page shows."""
    effective = doc.get("effective") or {}
    arguments = (doc.get("configured") or {}).get("arguments") or {}

    def value(key):
        found = known(effective.get(key))
        return known(arguments.get(key)) if found is None else found

    workers = doc.get("workers") or {}
    nodes, image = [], None
    for rank in workers.get("ranks") or []:
        identity = rank.get("identity") or {}
        image = image or known(identity.get("image_id"))
        resources = rank.get("resources") or {}
        memory = resources.get("memory") or {}
        root = next((fs for fs in resources.get("filesystems") or [] if "/" in (fs.get("paths") or [])), {})
        nodes.append({"rank": known(identity.get("rank")), "node": resources.get("node"),
                      "memory_total": memory.get("total_bytes"), "memory_available": memory.get("available_bytes"),
                      "disk_total": root.get("total_bytes"),
                      "disk_available": root.get("available_bytes", root.get("free_bytes"))})
    started = doc.get("startup_snapshot_at_unix_ns")
    return {"settings": {key: value(key) for key in SETTING_KEYS}, "nodes": nodes,
            "workers": {"expected": workers.get("expected_count"), "received": workers.get("received_count")},
            "image": image.split(":")[-1][:12] if isinstance(image, str) else None,
            "started_at": started / 1e9 if isinstance(started, (int, float)) else None,
            "tp": value("tensor_parallel_size"), "dp": value("data_parallel_size"),
            "pp": value("pipeline_parallel_size"), "transport": read_transport(doc)}


def short_model(model) -> str | None:
    """Model family without its packaging tail: 'GLM-5.3-Flash-NVFP4-Spark-TP2' -> 'GLM-5.3-Flash'."""
    if not model:
        return None
    kept = []
    for part in str(model).split("/")[-1].split("-"):
        low = part.lower()
        if kept and (low in MODEL_TAIL_WORDS or re.fullmatch(r"(tp|dcp)\d+", low) or re.fullmatch(r"[\d.]+bpw", low)):
            break
        kept.append(part)
    return "-".join(kept) or str(model)


def layout_label(size) -> str | None:
    if not isinstance(size, int) or size < 1:
        return None
    return f"TP{size} {'ring' if size >= 4 else 'pair'}"


def run_name(positions) -> str:
    """'tp4-7-2' for the arc 7, 0, 1, 2; the run naming the lab tooling and SIRCL use."""
    return f"tp{len(positions)}-{positions[0]}-{positions[-1]}"
