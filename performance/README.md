# Performance evidence

See the [benchmark summaries](benchmarks.md) for model-throughput results and
links to the exact measured configurations.

`performance/` contains measurement programs and evidence records for model
serving and transport. Each record identifies the measured configuration;
the [profile catalog](../profiles/README.md) lists deployment options.

The [enhancement catalog](enhancements.json) lists every speed, memory and
startup enhancement once, with the models and sizes it applies to, how to
enable it, the images that carry it and its measured gain with evidence;
[enhancements.md](enhancements.md) is its generated per-model view. Check a
deployment against it with `python scripts/check_enhancements.py PROFILE`.

Public model-throughput summaries link to their evidence records. Normalized
profile records support qualified summaries; explicitly labeled single-run
records may support research-only observations. Functional checks alone do not establish throughput. Each summary must
identify the measurements supporting it.

## Layout

| Path | Purpose |
|---|---|
| `enhancements.json` | Enhancement catalog (`sparkring-enhancements/v1`); `scripts/generate_enhancements.py` renders `enhancements.md` from it |
| `harnesses/acceptance/` | Installer profile acceptance: optional installation, functional checks, correctness screen, throughput, and a drafted evidence record |
| `harnesses/bench/` | Python programs and tests for roofline, collective-attribution, and expert-bitwidth accounting |
| `harnesses/q2r_phase_timing/` | CUDA-event phase timing and the optional Q-to-route probe bridge |
| `harnesses/vllm/` | vLLM timing, payload-planning, flight-recording, and prefill-capacity research |
| `harnesses/moe_round_floor/` | Routed-expert timing, route reuse, and capture diagnostics |
| `harnesses/transport/` | Model-loop replay and direct-link payload sweeps |
| `harnesses/indexer_barrier/` | Fused-indexer CUDA-graph correctness stress |
| `methodology/` | Measurement definitions, attribution rules, and CUDA-graph correctness requirements |
| `records/glm-3.5bpw/` | GLM-5.2 EXL3 R7 evidence records |
| `records/glm53-flash/` | GLM-5.3 Flash functional cache evidence, KV capacity and memory measurements, and research-only throughput observations |
| `records/deepseek-v4-flash/` | DeepSeek-V4-Flash-0731 evidence records |
| `records/deepseek-v41-flash/` | DeepSeek-V4.1-Flash evidence records |
| `records/qwen38-27b/` | Qwen3.8-27B EXL3 K5/K6 evidence records |
| `records/transport/` | Transport evidence records independent of a model result |
| `records/research-material/` | Incomplete observations without model or transport attribution |
| `receipts/` | Sanitized benchmark receipts and recorded commands |

Run harness tests offline from the repository root:

```bash
python -m pytest performance/harnesses/bench -q
```

The tests validate program logic and record-processing boundaries. They do not
measure a GPU, fabric, image, or serving stack.

## Methodology

A harness must produce machine-readable output that preserves the input
configuration and raw observations needed to recompute its reported summary.
Use the methodology documents to define timing scope, collective attribution,
and CUDA-graph admissibility before comparing configurations.

A measurement compares only runs with the same relevant model revision, image
identity, topology, rank count, tensor-parallel and decode-context-parallel
degrees, request shape, concurrency, cache state, and timing method. If a
variable differs, identify it as the comparison variable or report the runs
separately.

Treat warm-up, graph capture, request errors, transport-counter changes, and
missing ranks as gates. A rejected or incomplete capture is not a zero-valued
observation and must not be averaged into a result.

## Evidence record format

Evidence records use the following sections; summaries link the complete
record instead of repeating its methodology:

1. **Conditions** — supported model configuration, immutable image or artifact
   identity, hardware and topology, rank layout, harness revision, input
   shape, concurrency, cache state, repetitions, and all changed variables.
2. **Measurement** — metric definition, clock or event source, aggregation,
   warm-up policy, gate outcomes, raw-record location, and uncertainty or
   variability calculation.
3. **Result** — observed values with units and the precise population or run
   window they summarize.
4. **Conclusion** — the narrow claim warranted by the result, including the
   compared configurations when applicable.
5. **Limitations** — unmeasured behavior, failed or omitted gates, sampling
   limits, topology limits, and reasons the result cannot be generalized.

A record without all five sections is research material, not a published model
benchmark. Do not describe a number from one model configuration as a result
for another model configuration.

Research material whose source summary does not identify the compared arms is
kept separate from transport or model claims:

- [`Prefill Arm A/B single-observation comparison`](records/research-material/prefill-arm-ab-single-observation-20260903.md)
  preserves five context-size observations and their limitations without
  assigning either arm to a collective implementation.

## Status and retention

Evidence applies only to the conditions written in its record. Human-readable
Markdown summary records and active measurement harnesses remain tracked in
this tree; bulky raw historical run dumps (multi-MB JSON/JSONL traces, raw log
captures, unreferenced PNGs, and raw receipt batches) were retired during the
post-Flare repository diet and remain archived in full in the pre-diet Git
bundle (`sparkring-pre-diet-20261129.bundle`).

[Profile validation: performance, accuracy, and restart checks](../docs/operations/profile-validation.md).
