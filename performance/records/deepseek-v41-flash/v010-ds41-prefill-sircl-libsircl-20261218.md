# SparkRing `v0.1.0` Performance & Qualification Record

## 1. Release Image & Layer Metadata

- **Release:** `v0.1.0` (`dev-20261218-ds41-prefill-sircl-libsircl-status038`)
- **Registry reference:** `ghcr.io/fujitsupolycom/sparkring@sha256:4ef2ece8cf3d8671ed977998584bad792bec664e62ebd46e05a7c07e36f22df4`
- **Tagged reference:** `ghcr.io/fujitsupolycom/sparkring:dev-20261218-ds41-prefill-sircl-libsircl-status038`
- **Platform & size:** `linux/arm64`, `31,937,908,632` B unpacked, `15,293,594,908` B compressed across `63` layers (`58` shared with `2026.10.5`, `5` new layers totaling `9,849,471` B / `9.4 MiB`)
- **Anonymous GHCR verification:** manifest HTTP `200`, config blob HTTP `200` matching `sha256:68bb90e5f871f26b40fc8fa467b03c3bc6b5406e2dd6f821dd5b552d2bc5789b`
- **Built image IDs (per-host rebuild from identical contexts during qualification):**
  - `spark-r0` (pushed image config ID): `sha256:68bb90e5f871f26b40fc8fa467b03c3bc6b5406e2dd6f821dd5b552d2bc5789b`
  - `spark-r1`: `sha256:0ecb14df437184116cbba23c07e0c85de6ee677dfb7fac5a3e78ee26701f3de5`
  - `spark-r2`: `sha256:95177def00c345147247495824158394531e781e66f5bac6b11a40f616df4bc1`
  - `spark-r3`: `sha256:c0439aa3531dbcfa049d9eaf26a196ab53504aaa84a0000ff6c51acd4a0055b8`
- **Parent image (rollback `2026.10.5`):** `dev-20261016-sparkcache-4a17f1f5198e-status038` (`sha256:f625053225d4b57bfd7d0bb2e8348fea38e69472b10cef87c4701928abc7c4a8`, `ghcr.io/fujitsupolycom/sparkring@sha256:ac313f040fe3e04238ad8ff152cf7fb427a050f40e0848c2e326c5b6b8717dfd`)
- **External-base verification (`r0..r3`):** `files_verified: 6350`, `composition_sha256: 104545500d1a7d0999b393fecdd2af3b281f94d4a883faea4736a132bd3b81f1`, `framework_native_rebuilt: false`
- **Isolated import check (`r0..r3`):** `python3 -I -c "import sparkring_fabric.routes, sparkring_sircl.routes, sparkring_sircl.vllm.plugin, sparkring_sircl.vllm.communicator; print('SIRCL_IMPORT_OK')"` -> `SIRCL_IMPORT_OK`
- **SIRCL `0.3.2` (ABI `9`, wheel `162` files):**
  - `roce_proxy-6b367e194b9f6b58.so` SHA-256: `1172d984ecd78dae1a148e6bf880b31a870a9e9b58e25121308bc2d209c4dde3`
  - `p2p_proxy-c8ccfcb93ffa2d6a.so` SHA-256: `f3719a24fa424cd98d05109641a5cfeaae4e5e54a8e59c11093167617a457ead`
  - `tuning_key`: `{"kernels": "00f8d50c2cc5d98c", "native": "6b367e194b9f6b58", "sircl": "0.3.2/abi9"}`
- **`libsircl` `0.6.0` (`source_tree: bd048e86847ba3be717cec0ef00b332aa4f4597f`, `sm_120`/`sm_121`, `nccl_api_version: 22705`, `fail_stop: true`):**
  - `libsircl.so.0.6.0` SHA-256: `539b3406abb73f52489cfee60e7ee2d69f5a5c8faf7dc992d0a9e91bed5a56be`
  - `libsircl_ep.so.0.6.0` SHA-256: `4035d78b0be6b49f2e689c695b2c8524b4718e06a9ff666e00115cf1448bc9f6`
- **Merged `main` PRs landed for `v0.1.0`:**
  - PR #436 (`8355d924`): Tier 1 DS4.1-1214 polish, P-core proxy pinning, `--checkpoint 1214` gating, `SIRCL_ALLGATHER_MAX_BYTES=262144` scoped to `sircl_env`.
  - PR #437 (`227f8dff`): v3-to-v3 `libsircl_layer.py` upgrade + obsolete-file removal.
  - PR #438 (`b7287993`): Bundle `sparkring_fabric` in SIRCL wheel, `staging.py`, and `ring/plan.py` (fixed live `ModuleNotFoundError: No module named 'sparkring_fabric'`).
  - PR #439 (`cf0054f5`): Add measured `runtime/common/sircl-tuning/cycle-4-6b367e19.json` (`0faab74bd96d73d2`), update `sircl-tuning-defaults.json` (`fe9b6471135dbe7bf5d95ed9a6a803066cc375d1a5e0397b460fb5bc409435f3`), keep `cycle-4.json` untouched for `2026.10.5` rollback.

## 2. Cluster & Hardware Environment (`ring8c`)

- **Fabric:** `cycle:4`, `id: sha256:8772e024683e6285b527f860c9ef9440029ac4c32bdf6a0a0cdd5ba67894d37f`
- **Hosts (`positions 0-3`):** `spark-edfd` (`10.253.255.1`), `spark-ebb8` (`10.253.255.2`), `spark-ebee` (`10.253.255.4`), `spark-931e` (`10.253.255.3`)
- **Uniform software stack (`positions 0-3`):** GPU driver `580.173.02`, kernel `6.17.0-1029-nvidia`
- **GB10 CPU layout:** E-cores `0-4` (`cap=718`, `2.808 GHz`), `10-14` (`cap=731`, `2.808 GHz`); P-cores `5-9` (`cap=997`, `3.9 GHz`), `15-18` (`cap=1017`, `3.9 GHz`), `19` (`cap=1024`, `3.9 GHz`)
- **Measured SIRCL tuning table (`runtime/common/sircl-tuning/cycle-4-6b367e19.json`):**
  - Table hash: `0faab74bd96d73d2`
  - File SHA-256: `c3ce59edc118849e162613fe63bbb39c872be3016bb34aac7a0f9f6f7e5c2dcc`
  - Runs: `v010-tune4-ring8c` (`1,085` exact before `1500s` watchdog) + `v010-tune4-ring8c-w2` (`1,262/1,262` exact, `STATUS: passed`, `--worker-timeout 3000`) -> min-merged `1,263` exact measurements (`rotate_buffers: 8`, `SIRCL_LINK_SLOTS: 8`, `SIRCL_LINK_SLOT_BYTES: 1048576`)

## 3. Live Qualification Matrix (`DeepSeek-V4.1-Flash-1214`, TP4, `ring8c`)

All final-image runs used **zero `/opt/ab_sircl_hook`** and **no `SIRCL_PROGRESS_CPU` env var**, proving baked `adapter.py`, `sparkring_fabric`, automatic P-core pinning, and `libsircl_ep.so.0.6.0` live.

| Metric | Run C1 (parent + hook + `SIRCL_PROGRESS_CPU=9` + `df333d97`) | Final Image Untuned (`tuning=None`) | Final Image Single-Run (`cd1c02ab`) | **Final Image Merged (`0faab74bd96d73d2`)** |
|---|---:|---:|---:|---:|
| Functional | `7/7` | `7/7` | `7/7` | **`7/7`** |
| Stress (`256` reqs) | `0/0/0` (`61.9s`) | `0/0/0` (`65.2s`) | `0/0/0` (`62.6s`) | **`0/0/0` (`66.8s`)** |
| Container ERROR/Traceback | `0` | `0` | `0` | **`0`** |
| Ready / init engine | — | `270.2s` / `148.96s` | `232.6s` / `127.71s` | **`239.0s` / `128.38s`** |
| Available KV / tokens | `15.47 GiB` / `6,366,706` | `15.33 GiB` / `6,363,622` | `15.44 GiB` / `6,401,688` | **`15.59 GiB` / `6,349,876` (`24.22x`)** |
| `proxy_cpu` (migrations) | `9` (`0`) | `19` (`0`) | `19` (`0`) | **`19` (`0`)** |
| `column_gather` calls | `ring: 1880` | `chain: 657` | `ring: 864` | **`ring: 1736` (100% ring)** |
| `link_bytes_posted` | `410.00 GB` | `28.16 GB` | `407.42 GB` | **`406.72 GB` (`chain: 0`)** |
| `forward_waits` / wait time | `9,072` / `65.76 ms` | `985,113` / `6.48 s` | `8,093` / `55.75 ms` | **`5,373` / `39.77 ms` (`-40%` vs C1)** |
| Decode `C=1` (tps / st/s / acc) | `61.20` / `25.80` / `2.372` | `63.30` / `27.05` / `2.340` | `66.70` / `26.71` / `2.497` | **`63.50` / `25.63` / `2.478`** |
| Decode `C=8` (tps / st/s / acc) | `187.99` / `82.11` / `2.294` | `200.34` / `87.21` / `2.313` | `190.99` / `81.10` / `2.359` | **`190.45` / `81.35` / `2.358`** |
| Decode `C=16` (tps / st/s / acc) | `270.94` / `116.24` / `2.355` | `272.46` / `116.43` / `2.351` | `267.03` / `112.18` / `2.390` | **`269.28` / `115.63` / `2.356`** |
| Prefill `8K` (tok/s, `n=1`) | `8,463` (`0.968s`) | `7,824` (`1.047s`) | `8,192` (`1.000s`) | `5,761` (1-sample outlier) |
| Prefill `16K` (tok/s, `n=1`) | `8,963` (`1.828s`) | `8,669` (`1.890s`) | `9,117` (`1.797s`) | **`9,042`** |
| Prefill `64K` (tok/s, `n=1`) | `9,621` (`6.812s`) | `8,962` (`7.313s`) | `8,982` (`7.296s`) | **`9,490`** |
| Prefill `128K` (tok/s, `n=1`) | `9,310` (`14.078s`) | `8,684` (`15.093s`) | `9,078` (`14.438s`) | `8,297` (1-sample outlier) |

DS4.1 counters on final merged-tuned run: `engram_rs=2`, `encoder_only=1`, `ffn_mxfp8_gathers=20`, `shared_mxfp8=20`, `shared_swiglu_mxfp8=20`, `column_gather staging_bytes=83886080`.

*(Note: `llm_decode_bench.py` prefill rows above are `samples=1` `scout_only`; multi-sample `n=3` prefill confirmation is scheduled as part of the `v0.1.0-rc.1` `install.sh` rehearsal on `ring8c`.)*

## 4. Rollback (`2026.10.5`)

- `dev-20261016-sparkcache-4a17f1f5198e-status038` (`sha256:f625053225d4b57bfd7d0bb2e8348fea38e69472b10cef87c4701928abc7c4a8`, `ghcr.io/fujitsupolycom/sparkring@sha256:ac313f040fe3e04238ad8ff152cf7fb427a050f40e0848c2e326c5b6b8717dfd`) remains intact in `runtime/releases/` and selectable via `sudo sparkring install --profile PROFILE --image 2026.10.5`.
- `runtime/common/sircl-tuning/cycle-4.json` (`df333d97acb1a4b2`, `native: 09db871538819191`) remains untouched in `runtime/common/sircl-tuning-defaults.json`, so `2026.10.5` rollback continues to select its exact original tuning table.
