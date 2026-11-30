# DeepSeek V4.1 Flash on SGLang

Status: **Development**. This source-pinned adapter and launcher support a
four-Spark direct cycle. The [controlled prefill comparison](../../performance/records/deepseek-v41-flash/sglang-decoder-replay-20260911.md)
passed its bounded quality checks. A separate [six-hour streaming record](../../performance/records/deepseek-v41-flash/sglang-soak-20260912.md)
covers a 430080-context site configuration; the recipe retains its 262144-context
default. Rebuilt images and unattended recovery require separate validation.
No public image is published.

| Input | Contract |
|---|---|
| Hardware | Four GB10 Sparks, Linux ARM64, local NVMe checkpoint and packed Engram files on every rank |
| Runtime | Standalone Mia adapter `79f656a6` and SGLang base from [pins.json](pins.json); opt-in [shared composition](#shared-sparkring-image) retains its independently pinned adapter |
| Default settings | TP4/EP4, context 262144, chunk 4096, eight requests, memory fraction 0.90, DSpark block five |
| Transport | SparkRing patched NCCL 2.30.7, both RoCE devices, four ring channels |
| Authentication | Required file containing one distinct bearer key per nonempty line |
| Deployment | Operator-managed rank startup; start workers 3, 2, 1, then rank 0 |
| Fallback | [vLLM profile](../../profiles/deepseek-v41-flash-cycle/README.md) |

## Build and prepare

On an ARM64 build host, choose a build directory that does not already exist:

```bash
WORK=/absolute/new-build-directory IMAGE=local/sparkring-deepseek-v41:sglang \
  runtime/deepseek-v41-sglang/build-image.sh
```

The builder clones Mia's repository at the recorded commit and replaces the
floating SGLang base tag with the recorded ARM64 digest. It builds the external
Dockerfile and prints the resulting image ID. Distribute that image to all four
ranks and record its ID in each private environment file. Source and base pins
do not guarantee byte-identical compiler output on independently built hosts.

Copy the environment template (`profiles/deepseek-v41-flash-sglang-cycle/recipe.json`)
once per rank outside the checkout. Resolve all placeholders. Values are literal
`KEY=VALUE` entries and are passed without shell expansion. Inline credentials
and unknown settings are rejected. Keep node-local paths and credentials out of version control.

For `RUNTIME_COMPOSITION=standalone`, obtain SparkRing's patched `libnccl.so.2` as described in the
[vLLM library setup](../../profiles/deepseek-v41-flash-cycle/README.md#patches-and-nccl), resolve any symlink,
and record `sha256sum` of that library as `NCCL_SO_SHA256`. The launcher mounts
it **over the image's pip NCCL library**. Do not add `LD_PRELOAD`: loading a second
NCCL runtime triggers SGLang's runtime check. This substitution assumes the
required NCCL 2.x ABI; the host checksum identifies the actual library, while
Torch's compiled header version may still report 2.29.7.

### Shared SparkRing image

Status: **Development**, with [bounded TP4 serving evidence](../../performance/records/deepseek-v41-flash/sglang-shared-bounded-prefill.json).
The
[`sglang-deepseek-bounded-prefill` composition](combined-image/manifest.json)
adds SGLang alongside the Qwen-capable vLLM image. SGLang has a separate Python
environment, CUDA toolkit, compiler caches and NCCL library. The image keeps
vLLM as its default runtime; the SGLang launcher selects
`/opt/sparkring/bin/sglang-python` explicitly. This composition includes the
SGLang #39068 execution changes and a #39187 memory backport. Its recorded local
image passed authentication, generation, structured output and exact retrieval
from a 639831-token prompt; these checks do not establish general quality or
long-duration stability.

On an ARM64 Docker host with the manifest's vLLM parent image installed, prepare
the external Mia source and SparkRing NCCL library, then build:

```bash
git clone https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-DGX-Sparks.git /absolute/mia-source
git -C /absolute/mia-source checkout --detach e59e6eb67479aa68f6fa700c600dc90a0729b5ec
python3 runtime/images/sglang_extension.py \
  --mia-source /absolute/mia-source \
  --nccl /absolute/patched/libnccl.so.2 \
  --output /absolute/unused-build-context
docker build --platform linux/arm64 -t local/sparkring:vllm-sglang /absolute/unused-build-context
docker image inspect local/sparkring:vllm-sglang --format '{{.Id}}'
```

The builder checks the source commit and exact NCCL checksum in the composition
manifest. Distribute one built image to all ranks. In each private environment,
set `IMAGE`, its complete `IMAGE_ID`, and
`RUNTIME_COMPOSITION=sglang-deepseek-bounded-prefill`. Remove
`NCCL_SO_HOST_PATH` and `NCCL_SO_SHA256`; the shared composition supplies its own
patched NCCL 2.30.7 and rejects host NCCL overrides. It does not replace vLLM's
NCCL library.

The same `--prepare`, `--pack` and `--run` actions apply. Before creating output
or starting a rank, they check the image identity and run its CPU-only payload
verifier. The installed composition must match this checkout's manifest.
SGLang uses the image's credential-reading entrypoint; prepared authentication
remains private and bound to the selected image and composition.

The shared image retains Mia adapter `e59e6eb6`, recorded separately in
[adapter-pins.json](combined-image/adapter-pins.json). The standalone builder
uses `79f656a6` from [pins.json](pins.json). Selecting the shared image does not
install the standalone adapter's completion cap, loop abort or NVFP4 support.
The launcher rejects those controls for this composition instead of silently
ignoring them. Its prepared authentication receipts remain bound to the adapter
pins used by the built image.

Both image selections inherit `MIN_FREE_SLOTS_DELAY=1` from the canonical
recipe. The [admission comparison](../../performance/records/deepseek-v41-flash/sglang-single-slot-admission.md)
covers that setting on the shared image. The 640K retrieval record used automatic
admission; the long-context check was not repeated for the admission override.

The default context remains 262144. With this admitted composition,
`CONTEXT_LENGTH=655360` selects the recorded larger-context configuration; retain
`MAX_TOTAL_TOKENS=1500000`, `CHUNKED_PREFILL_SIZE=4096` and
`MAX_RUNNING_REQUESTS=8`. The recorded image allocated 1499904 KV tokens and
retained at least 22.68 GiB sampled host memory headroom. Rebuilt images need
their own checks using the [bounded API harness](../../performance/harnesses/validation/README.md#deepseek-sglang-api-checks).
Changing context in the standalone image does not add the memory backport.

### Prepare rank data

Render a launch plan without Docker or GPU access:

```bash
python3 scripts/deepseek_v41_sglang_cycle_serve.py --check /private/rank-0.env
```

On each rank, prepare the CPU-only authentication patch, then pack that rank's
Engram files into an empty directory:

```bash
python3 scripts/deepseek_v41_sglang_cycle_serve.py --prepare /private/rank-0.env
python3 scripts/deepseek_v41_sglang_cycle_serve.py --pack /private/rank-0.env
```

Packing uses local checkpoint shards and approximately 48 GiB per rank for two
files named `engram-l1-r0of4.bin` and `engram-l14-r0of4.bin` on rank 0. Other ranks
use their own rank index. These are Mia's packed layout, incompatible with the
vLLM packed files. A directory containing existing files is refused.

The authentication patch checks the pinned upstream source shape before writing
a private generated module under the state directory. Its
`operator/auth-receipt.json` binds the generated source to the
selected image, patcher and source pins; the shared image also binds its
composition manifest. Rerun `--prepare` after changing the
image or patch inputs, or when using state prepared without this receipt.
Startup rejects missing or mismatched authentication receipts. Each key is
accepted. SGLang's internal caller can use the complete joined value. Separately
configured admin credentials retain exact matching; ordinary keys cannot unlock
endpoints that require an admin key. Health and metrics keep SGLang's existing
unauthenticated behavior. The entrypoint reads the mounted key file, so keys
never appear in Docker arguments or the launch receipt. Restrict access to the
state directory, which also holds the external launcher's internal key file.

## Serve and validate

Remove the backend from public routing and stop its existing model owner. The
launcher refuses an occupied GPU, an existing `sgl_dsv41` container, less than
100 GiB available host memory, missing shards, or an image/NCCL identity mismatch.
Reboot idle ranks if necessary to recover unified-memory headroom.

Start ranks 3, 2, 1, then 0 with their respective files:

```bash
python3 scripts/deepseek_v41_sglang_cycle_serve.py --run /private/rank-0.env
```

Allow approximately 9–11 minutes for weights, the draft model, and graph capture.
Verify rank 0 `/health`, each configured key against `/v1/models` and an actual
generation, and rejection of missing/invalid credentials. The served name is
`deepseek-v4.1-flash`; the external launcher sets the `deepseekv41` tool parser
and `deepseek-v41` reasoning parser. Clients can request non-thinking responses
with `chat_template_kwargs: {"thinking": false}`.

The external image enables decoder bounded replay: layers 0–20 process the
whole chunk, then layers 21–39 process the final 128 extend tokens per request.
Global KV memory is retained, but local late-layer SWA visibility changes.
This is not a demonstrated mathematical equivalence to full prefill. Prompt
logprobs and full prompt hidden-state capture are not supported by that shortcut.
See the [controlled replay evidence](../../performance/records/deepseek-v41-flash/sglang-decoder-replay-20260911.md).

Before adopting a site deployment, validate long-context retrieval, tools and
vision, mixed prefill/decode, tail/chunk boundaries, sampled responses, and a
20-minute followed by six-hour C8 soak with per-rank memory observations. Test
coordinated restart under the site's service owner. The launcher does not
install services, alter routing, or provide unattended recovery after a partial
rank failure.

Increasing `CONTEXT_LENGTH` to 430080 permits testing a roughly 400K prompt, but
is outside the recorded 262144-context A/B profile. Inspect the actual KV pool;
`MAX_TOTAL_TOKENS` alone does not establish that a request fits. Do not describe
an untested context setting as a measured result.

DSpark uses the verify-all schedule when the SPS table is absent. Table paths
refer to files inside the mounted state directory. Profile SPS/STS on the
running configuration before enabling them and compare decode throughput and
quality independently. vLLM's adaptive verification and Engram tuning do not
transfer automatically to this implementation.

## Serving controls

The completion-cap, loop-abort and NVFP4 controls in this section require the
standalone `79f656a6` adapter. The shared composition supports admission control
with its independently pinned adapter; see [shared image selection](#shared-sparkring-image).

The environment settings below select serving controls. Admission defaults to
one free slot; the other settings retain the image defaults. Contributor measurements
are in the [2026-09-17 record](../../performance/records/deepseek-v41-flash/sglang-79f656a6-nvfp4-20260917.md).

| Setting | Default | Effect |
|---|---|---|
| `MOE_RUNNER_BACKEND` | `flashinfer_mxfp4` | MoE runner for the routed experts. `flashinfer_cutlass` is required for the NVFP4 checkpoint below: `ModelOptNvFp4FusedMoEMethod` only slices the per-expert `input_scale` to the EP-local experts on the CUTLASS/TRT-LLM branch, and the MXFP4 runner fails at weight post-processing with a 384-vs-96 shape error |
| `MIN_FREE_SLOTS_DELAY` | `1` (single-slot admission) | Disables admission batching so one free slot can accept a prefill. `0` omits the flag and restores SGLang's automatic policy, which waits for two free slots at eight DFlash-family requests. Larger values request an explicit threshold. The contributor measured eight-stream decode at 86 → 106 tok/s and worst first-token wait at 17 → 1.1 s with single-slot admission; see the linked record for scope |
| `DSV41_MAX_NEW_TOKENS` | `32768` (image default) | Fills an omitted `max_tokens` and clamps larger values. The image default was sized for short trials; the recorded site uses 131072 because thinking-on audit traces exceed 32768. `0` restores the engine's fill-the-remaining-context behaviour, which let one request run to 714K tokens upstream |
| `DSV41_LOOP_ABORT` | `1` (image default) | Finishes a request whose output cycles (four copies of a ≥32-token n-gram, 64 identical tokens, or eight identical lines) with `finish_reason=stop`, `matched=repetition`. `--watchdog-timeout` never fires on a live stream |
| `NVFP4_DRAFT_OVERLAY` | `0` | Mounts the prepared overlay described below. Requires `--prepare` with the same value |

The contributor's [stock-checkpoint output comparison](../../performance/records/deepseek-v41-flash/sglang-79f656a6-nvfp4-20260917/stock-cutover-quality.json)
reports 20/20 first-token and 20/20 greedy-continuation matches to its reference.
In the recorded workload, prefills were serialised (`max_prefill_tokens` 16384, FCFS), and decode made no progress
while another request prefills: with eight concurrent 262K prompts the last caller waited 11–14
minutes for its first token and every request's short answer landed only when the batch's prefill
was done. A larger token pool removes the capacity failure, not that latency; `--enable-mixed-chunk`
is the untested SGLang knob for it.

## NVFP4 checkpoint variant

`nvidia/DeepSeek-V4.1-Flash-NVFP4` @ `3431dde3247c13b5957f682b1e3c6fcae2566079` (MIT, 491 GiB,
48 shards) re-encodes only the 384 routed experts of each layer from MXFP4 to NVFP4 W4A4
(group 16, ModelOpt); attention, shared experts, Engram tables and the bundled DSpark draft keep
source precision, and the Engram shards stay 47 and 48, so `--pack` works unchanged. Loading it:

1. SGLang auto-detects the `MIXED_PRECISION` + `moe_quant_algo=NVFP4` map and wraps the FP8 config
   in `HybridFp8NvFp4Config`. Its automatic runner is `flashinfer_trtllm_routed`, which has no
   SM120 kernel; set `MOE_RUNNER_BACKEND=flashinfer_cutlass`.
2. The hybrid config sends the draft's MXFP4 experts to the TRT-LLM MoE method unconditionally.
   Set `NVFP4_DRAFT_OVERLAY=1` and run `--prepare`: [patch-nvfp4-draft.py](patch-nvfp4-draft.py)
   reads `modelopt_quant.py` from the selected image, refuses if the surrounding source has
   changed, and writes a module that selects the CUTLASS MXFP8×MXFP4 method on SM90/SM120 — the
   same choice SGLang's `fp8.py` already makes for the stock checkpoint. The launcher binds the
   generated module to the image, patcher and pins in `operator/overlay-receipt.json` and mounts
   it read-only over the image's copy. This launcher fixes `SPEC_ALGO=DSPARK`, so the
   NVFP4 variant requires the overlay. The contributor's no-speculation measurements
   used a separate manual launch; they are not an option exposed by this launcher.
3. Read the boot log's `DSV4 memory calculation ... full_token=` line before pinning
   `MAX_TOTAL_TOKENS`: the NVFP4 weights take ~4 GiB more per rank and a pin above the budget is
   **silently clamped**, not rejected. At memory fraction 0.80 with the draft loaded the recorded
   budget was 5,448,448 tokens (stock checkpoint: 8,235,520).

On the recorded cycle the variant was faster than the stock checkpoint at every prompt depth
(prefill +6–8 % at 16–64K, needle time-to-first-token 262K 88.9 s vs 104.8 s and 655K 268.6 s vs
386.9 s) with decode within a few percent, and it passed the same functional gates. Its output
distribution differs from the stock checkpoint's: quantising the MoE activations to 4 bits moved
the bounded exact-output gate to 16/20 first tokens and 10/20 greedy continuations. The record
includes a 1,440-position top-20 comparison against the stock checkpoint on the same image and
profile; treat the variant as a different model until a site has judged that comparison against
its own workload. NVIDIA reports benchmark parity on GB300; this runtime has not measured it.

## Source ownership

Mia's adapter, launcher, and packer remain in the external AGPL-3.0 repository
and the operator-built image. They are not vendored here. This directory holds
SparkRing's original wrapper, a source-checked modification to SGLang's auth
module, and source pins. See [third-party notices](../../THIRD_PARTY_NOTICES.md).
