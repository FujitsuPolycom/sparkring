#!/usr/bin/env bash
# Run from the SparkRing repository root on an ARM64 build host with the pinned
# dev-20261016-sparkcache-4a17f1f5198e-status038 image loaded locally.
set -euo pipefail

build_dir="${1:-}"
if [ -z "$build_dir" ]; then
  build_dir=$(mktemp -d "${TMPDIR:-/tmp}/sparkring-v010.XXXXXXXX")
else
  mkdir -p "$build_dir"
fi
final_lock="${2:-$build_dir/final-installer-image.json}"
if [ -e "$final_lock" ]; then
  echo "Output lock already exists: $final_lock" >&2
  exit 2
fi

parent_lock="runtime/releases/dev-20261016-sparkcache-4a17f1f5198e-status038/installer-image.json"
parent_id="sha256:f625053225d4b57bfd7d0bb2e8348fea38e69472b10cef87c4701928abc7c4a8"
docker image inspect "$parent_id" >/dev/null

python3 runtime/images/derive_ds41_moe_mxfp8.py prepare \
  --parent-lock "$parent_lock" \
  --output "$build_dir/ctx-step1-moe"
python3 runtime/images/derive_ds41_moe_mxfp8.py build \
  --context "$build_dir/ctx-step1-moe" \
  --tag "sparkring:v010-step1-moe" \
  --name "v010-step1-moe" \
  --output "$build_dir/step1-moe.json"

python3 runtime/images/derive_ds41_prefill_b12x.py prepare \
  --restack \
  --parent-lock "$build_dir/step1-moe.json" \
  --output "$build_dir/ctx-step2-prefill"
python3 runtime/images/derive_ds41_prefill_b12x.py build \
  --context "$build_dir/ctx-step2-prefill" \
  --tag "sparkring:v010-step2-prefill" \
  --name "v010-step2-prefill" \
  --output "$build_dir/step2-prefill.json"

python3 runtime/images/sircl_layer.py wheel --output "$build_dir/sircl-wheel"
wheels=("$build_dir"/sircl-wheel/sparkring_sircl-*.whl)
sircl_wheel="${wheels[0]}"
test -f "$sircl_wheel"

python3 runtime/images/sircl_layer.py natives \
  --parent-lock "$build_dir/step2-prefill.json" \
  --wheel "$sircl_wheel" \
  --output "$build_dir/sircl-natives"
python3 runtime/images/sircl_layer.py prepare \
  --parent-lock "$build_dir/step2-prefill.json" \
  --wheel "$sircl_wheel" \
  --natives "$build_dir/sircl-natives" \
  --output "$build_dir/ctx-step3-sircl"
python3 runtime/images/sircl_layer.py build \
  --context "$build_dir/ctx-step3-sircl" \
  --tag "sparkring:v010-step3-sircl" \
  --name "v010-step3-sircl" \
  --output "$build_dir/step3-sircl.json"

python3 runtime/images/libsircl_layer.py natives \
  --parent-lock "$build_dir/step3-sircl.json" \
  --output "$build_dir/libsircl-natives"
python3 runtime/images/libsircl_layer.py prepare \
  --parent-lock "$build_dir/step3-sircl.json" \
  --natives "$build_dir/libsircl-natives" \
  --output "$build_dir/ctx-step4-libsircl"
python3 runtime/images/libsircl_layer.py build \
  --context "$build_dir/ctx-step4-libsircl" \
  --tag "sparkring:ds41-prefill-sircl-libsircl-status038" \
  --name "dev-20261218-ds41-prefill-sircl-libsircl-status038" \
  --output "$final_lock"

docker run --rm --pull never --network none --read-only --tmpfs /tmp \
  --entrypoint python3 \
  "sparkring:ds41-prefill-sircl-libsircl-status038" \
  /opt/sparkring/bin/external-base.py verify

docker run --rm --pull never --network none --read-only --tmpfs /tmp \
  --entrypoint python3 \
  "sparkring:ds41-prefill-sircl-libsircl-status038" \
  -I -c "import sparkring_fabric.routes, sparkring_sircl.routes, sparkring_sircl.vllm.plugin, sparkring_sircl.vllm.communicator; print('SIRCL_IMPORT_OK')"

printf 'Built v0.1.0 image lock: %s\n' "$final_lock"
