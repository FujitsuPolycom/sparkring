# Serve GLM-5.3 Flash with BF16 DFlash2 without an external KV cache

Status: **Validated** for startup, semantic generation, and runtime health
using the immutable image, model revisions, and TP4/DCP1 settings in this
guide. The configured 524,288-token request limit and 32-sequence limit were
not exercised at their limits. The image is a FujitsuPolycom community
derivative.

This profile is the controlled comparison for the SparkCache-enabled service.
It uses the same image, target checkpoint, BF16 DFlash2 draft with seven
proposal tokens, 12 GiB FP8
GPU KV memory per rank, scheduler, CUDA graphs, asynchronous scheduling,
chunked prefill, native prefix caching, Triton KDA prefill, and source-built
NCCL. It omits only `--kv-transfer-config`.

## Prepare the four-rank service

Complete the prerequisites, qualification-client checkout and SparkRing checkout in
[`GLM53_FLASH_DFLASH2_BF16_SPARKCACHE_TP4_QUICKSTART.md`](GLM53_FLASH_DFLASH2_BF16_SPARKCACHE_TP4_QUICKSTART.md).
The recorded service image is:

```bash
image='ghcr.io/fujitsupolycom/sparkring-glm53-sparkcache@sha256:cd4045bba2a0f3dc55361560f8c3a3f171939854db28d48dfdae58eed9c44943'
docker pull "${image}"
```

The source-built parent runtime is available separately at
`ghcr.io/fujitsupolycom/sparkring-glm53-runtime@sha256:864adfe68f458223e186a19844ac80c7adc7365e5db1f25e109b85fc19850dcd`.
The service uses the SparkCache image because it contains the complete parent
runtime and lets both profiles share one byte-identical artifact.

Copy and edit the sanitized inputs:

```bash
sparkring_root="$PWD/sparkring"
sparkcache_root="$PWD/sparkcache"
cp "${sparkring_root}/scripts/config/glm53-flash-dflash2-bf16-tp4-dcp1-site.example.yaml" site.yaml
cp "${sparkring_root}/scripts/config/glm53-flash-dflash2-bf16-tp4-dcp1.example.json" profile.json
```

Set every SSH, management, RoCE, interface, device, GID, peer, and host-path
placeholder. The required host paths are the target checkpoint, BF16 DFlash2
checkpoint, and a rank-local compilation-cache root. No SparkCache storage is
read or written by this profile.

Validate the fabric and distribute one digest:

```bash
python "${sparkring_root}/scripts/preflight.py" \
  --site site.yaml --strict-placeholders --json preflight.json
python "${sparkring_root}/scripts/pull_glm53_image_cluster.py" \
  --site site.yaml --image "${image}" \
  --execute --confirmation PULL_GLM53_IMAGE \
  --output cluster-image.json
```

## Start and verify

Keep this profile's TP4/DCP1 and fixed seven-token DFlash settings.
Dynamic-depth DFlash on TP4/DCP4 is unsupported because it can hang graph
capture ([issue #221](https://github.com/FujitsuPolycom/sparkring/issues/221)):
the `num_speculative_tokens_per_batch_size` and
`adaptive_speculative_tokens_window` controls. The
[launcher guard](../scripts/sparkring_runtime.py) rejects them during offline
planning for this model family at TP4/DCP4; it cannot inspect configuration
hidden in an image entrypoint or external vLLM config file.

```bash
python "${sparkring_root}/scripts/sparkring_generic_launcher.py" \
  --site site.yaml --profile profile.json plan > start-plan.json
python "${sparkring_root}/scripts/sparkring_generic_launcher.py" \
  --site site.yaml --profile profile.json \
  --execute --confirmation START_GLM53_FLASH_DFLASH2_TP4 start
```

Tail the API rank using the container name in `profile.json`. Replace the SSH
target and API endpoint below with rank zero's management address and configured
API port:

```bash
ssh operator@rank0.example.net \
  'docker logs --follow --tail 120 glm53-flash-dflash2-bf16-tp4-r0 2>&1'
```

Wait for health and run the deterministic semantic canary:

```bash
api_endpoint='http://rank0.example.net:8015'
served_model='glm-5.3-flash-nvfp4-dflash7-bf16-tp4'
startup_timeout=$(python -c 'import json; print(json.load(open("profile.json", encoding="utf-8"))["startup_timeout_seconds"])')
timeout "$startup_timeout" bash -c 'until curl --fail --silent --show-error --max-time 10 "$1/health" >/dev/null; do sleep 5; done' _ "$api_endpoint" || {
  echo "Readiness failed or timed out; inspect all rank logs before retrying" >&2; exit 1;
}
python "${sparkcache_root}/deploy/glm53_flash/qualification_request.py" \
  --endpoint "${api_endpoint}" --model "${served_model}" \
  --kind semantic --output no-external-cache-semantic.json
curl --fail --silent --show-error --max-time 10 "${api_endpoint}/metrics" > no-external-cache-metrics.prom
```

Require `semantic_match: true`, `finish_reason: stop`,
`draft_tokens = 7 Ã— drafts`, zero external-cache queries, zero preemptions,
the same image ID on all ranks, no SparkCache connector log lines, no restarts
or OOMs, and 24 RTS `VLLM::Worker` queue pairs per rank.

The qualified observation completed the semantic request in 2.703 seconds,
produced 231 draft tokens from 33 drafts, and satisfied all health conditions.
It is a functional startup result, not a throughput or soak result.

## Provenance and limitations

The target is
`local-inference-lab/GLM-5.3-Flash-NVFP4@520de24eabf507659eaef7c70f14fd584527facc`.
Its published ModelOpt configuration uses NVFP4 target experts and an MXFP8
embedded MTP expert; the unquantized base-checkpoint revision is not recorded.
The draft is
`incoai/GLM-5.3-Flash-DFlash2@dc77ff1c99eeb2df044ee3d4f0094eb033fee410`,
BF16, under CC BY-NC-ND 4.0. vLLM is
`local-inference-lab/vllm` at
`dev/jovian-judgement@da4d7be6c97434f6942292ed8abbf4b32dc44355`;
The B12X kernel library (`local-inference-lab/b12x`) is at
`2fcf23a0ce269be27b2e03fece73d46e90e6aeea`.

Complete source, pull-request, patch, quantization, image, SBOM, and license
attribution is in
`runtime/glm53-flash/pins.json`. The
functional record is
[`performance/records/glm53-flash/sparkcache-dflash2-bf16-tp4-20260828.md`](../performance/records/glm53-flash/sparkcache-dflash2-bf16-tp4-20260828.md).

FlashKDA prefill, InstantTensor checkpoint loading, MTP drafting, other
topologies, and other model revisions are unsupported by this image record.
Report runtime or transport problems at
<https://github.com/FujitsuPolycom/sparkring/issues> and SparkCache-specific
problems at <https://github.com/FujitsuPolycom/sparkcache/issues>.

[Profile validation: performance, accuracy, and restart checks](operations/profile-validation.md).
