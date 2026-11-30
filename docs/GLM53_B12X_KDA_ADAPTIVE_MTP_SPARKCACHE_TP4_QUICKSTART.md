# Serve GLM-5.3 with adaptive MTP, live-tensor B12X KDA, and SparkCache

Status: **Development**; four-rank serving is not validated. This guide builds vLLM commit
`0b67266a0f37d6146a8403fb8482403c62f412d5` and the SparkCache overlay from
commit `20838ace3ebda570ca039cb7f1976c29da554b39` for four DGX Spark systems at
TP4/DCP1.

The serving profile uses embedded MTP with maximum depth five, initial depth
three, and a 32-step acceptance window. Fastsafetensors uses queue size one.
TP4 makes the pinned vLLM loader select `nogds=True`, so model loading uses
pipelined host I/O without GPU Direct Storage.

The profile reserves 20 GiB of FP8 KV per rank and enables SparkCache native
restore, tail-only publication, shared restore trunks, and bounded shared GPU
prefix leases. Image construction and distribution do not require stopping an
existing service. Do not run the launch command until all four ranks have the
same verified image ID.

## Build the runtime and SparkCache overlay

Use Linux ARM64 with Docker BuildKit and at least 250 GiB of free local
storage. The operator host needs Python 3.11 or newer with PyYAML. Clone both
repositories beside each other and replace the checkout placeholder with a
reviewed 40-character SparkRing commit:

```bash
git clone https://github.com/FujitsuPolycom/sparkring.git sparkring
git -C sparkring checkout --detach '<revision-containing-this-guide>'
git clone https://github.com/FujitsuPolycom/sparkcache.git sparkcache
git -C sparkcache checkout --detach 20838ace3ebda570ca039cb7f1976c29da554b39

IMAGE='sparkring-glm53-runtime:b12x-kda-adaptive-mtp-0b67266a-arm64' \
BUILD_RECEIPT="$PWD/glm53-b12x-kda-adaptive-mtp-runtime-receipt.json" \
bash sparkring/runtime/glm53-flash-b12x-kda-adaptive-mtp/build-image.sh

runtime_image='sparkring-glm53-runtime:b12x-kda-adaptive-mtp-0b67266a-arm64'
runtime_image_id="$(docker image inspect --format '{{.Id}}' "${runtime_image}")"
python sparkcache/deploy/glm53_flash/build_image.py \
  --repository "$PWD/sparkcache" \
  --containerfile deploy/glm53_flash/Containerfile.b12x-kda-adaptive-mtp \
  --base-image "${runtime_image}" \
  --base-image-id "${runtime_image_id}" \
  --source-sha256 4998b24f4f504aeeb9bf92769ec720e282f546e6726d89fdfd06c4efa8d17c10 \
  --sparkcache-revision 20838ace3ebda570ca039cb7f1976c29da554b39 \
  --output-image sparkring-glm53-sparkcache:b12x-kda-adaptive-mtp-0b67266a-arm64
```

Record immutable local identities:

```bash
sparkcache_image='sparkring-glm53-sparkcache:b12x-kda-adaptive-mtp-0b67266a-arm64'
sparkcache_image_id="$(docker image inspect --format '{{.Id}}' "${sparkcache_image}")"
native_sha256="$(docker run --rm --entrypoint sha256sum "${sparkcache_image}" \
  /opt/sparkcache-src/sparkcache/native/build-cuda/libspark_cache_placement.so \
  | cut -d ' ' -f1)"
test "${#native_sha256}" -eq 64
```

The historical runtime source lock (`runtime/glm53-flash-b12x-kda-adaptive-mtp/pins.json`)
identifies the vLLM commits and trees checked by the runtime builder. The
SparkCache build checks its pinned patch inputs and resulting source files;
retain both build receipts with the image IDs.

## Resolve the TP4 profile

```bash
profile_template='sparkring/scripts/config/glm53-flash-b12x-kda-mtp5-adaptive-fastsafetensors-sparkcache-tp4-dcp1.example.json'
site_template='sparkring/scripts/config/glm53-flash-b12x-kda-adaptive-mtp-tp4-site.example.yaml'
python sparkring/scripts/prepare_glm53_b12x_kda_adaptive_mtp_profile.py \
  --profile-template "${profile_template}" \
  --site-template "${site_template}" \
  --image "${sparkcache_image}" \
  --image-id "${sparkcache_image_id}" \
  --parent-image "${runtime_image}" \
  --parent-image-id "${runtime_image_id}" \
  --native-library-sha256 "${native_sha256}" \
  --profile-output profile.json \
  --site-output site.yaml
```

Replace the documentation-only addresses, interfaces, RDMA devices, model
path, and rank-local cache roots. Each rank needs its own local SparkCache
storage; identical path strings on separate hosts are acceptable. Do not use a
shared cache directory. Do not change MTP depths, the observation window,
loader queue, source identities, or attestation command.

Distribute the built SparkCache image to all four hosts before launch. Use the
[image archive fanout procedure](DIRECT_FABRIC_IMAGE_ARCHIVE_FANOUT.md) with
the resolved site file, or copy a `docker image save` archive and load it on
each host. Require the same exact image ID and selected tag on every rank;
the profile resolver does not distribute images.

The one-shot clear token is recorded only after a successful SparkCache-owned
cache removal. Restarting this unchanged profile does not clear again.

## Verify and launch

```bash
python sparkring/scripts/preflight.py \
  --site site.yaml --strict-placeholders --json preflight.json
python sparkring/scripts/sparkring_generic_launcher.py \
  --site site.yaml --profile profile.json plan > start-plan.json
python sparkring/scripts/sparkring_generic_launcher.py \
  --site site.yaml --profile profile.json \
  --execute \
  --confirmation START_GLM53_FLASH_MTP5_ADAPTIVE_FASTSAFETENSORS_TP4 \
  start
```

The final command changes the four-rank serving deployment. Tail rank zero,
replacing the SSH target and API endpoint below with the configured management
address and API port:

```bash
ssh operator@rank0.example.net \
  'docker logs --follow --tail 120 glm53-flash-b12x-kda-mtp5-adaptive-fastsafetensors-sparkcache-tp4-r0 2>&1'
```

Wait for health, then run the exact semantic request:

```bash
api_endpoint='http://rank0.example.net:8015'
served_model='glm-5.3-flash-nvfp4-b12x-kda-mtp5-adaptive-fastsafetensors-0b67266a-tp4'
startup_timeout=$(python -c 'import json; print(json.load(open("profile.json", encoding="utf-8"))["startup_timeout_seconds"])')
timeout "$startup_timeout" bash -c 'until curl --fail --silent --show-error --max-time 10 "$1/health" >/dev/null; do sleep 5; done' _ "$api_endpoint" || {
  echo "Readiness failed or timed out; inspect all rank logs before retrying" >&2; exit 1;
}
python sparkcache/deploy/glm53_flash/qualification_request.py \
  --endpoint "${api_endpoint}" --model "${served_model}" \
  --kind semantic --output semantic.json
```

Construction support does not prove four-rank serving. Qualification requires
health, exact visible output, adaptive-MTP activity, successful model loading,
persistent restore, shared-prefix checks with 2, 8 and 16 concurrent requests,
and no engine exit, OOM,
NCCL error, or traceback.

## Cache namespace impact

The overlay does not change SparkCache wire fields, digest salts, 256-token
geometry, or stored object schemas. Its embedded-MTP digest is SHA-256 over
`glm53-embedded-mtp-runtime-v1`, the target identity, the full vLLM commit,
maximum depth five, and `adaptive:3:32`, separated by zero bytes.

The digest domain and inclusion of the vLLM revision distinguish this cache
identity from the adaptive embedded-MTP composition at vLLM revision `e10536a` (archived in `sparkring-pre-diet-20261129.bundle`),
which uses the domain `glm53-embedded-mtp-v1` without a runtime revision.
Stored entries therefore
recompute instead of crossing the KDA source boundary without byte-equivalence
evidence.

[Profile validation: performance, accuracy, and restart checks](operations/profile-validation.md).
