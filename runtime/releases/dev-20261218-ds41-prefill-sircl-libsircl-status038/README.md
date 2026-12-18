# Release v0.1.0: DeepSeek-V4.1 prefill, SIRCL fabric packaging, and `libsircl_ep`

GitHub release `v0.1.0` publishes installer image release
`dev-20261218-ds41-prefill-sircl-libsircl-status038`. It stacks four logical
layers (five container layers, `9,849,471` bytes / `9.4 MiB` compressed delta)
over release `2026.10.5` (`dev-20261016-sparkcache-4a17f1f5198e-status038`),
which remains intact as the rollback target (`--image 2026.10.5`).

## Identity

| Item | Value |
|---|---|
| GitHub release tag | `v0.1.0` (`2026.10.5` precedes it and publishes the parent rollback image) |
| Image release name | `dev-20261218-ds41-prefill-sircl-libsircl-status038` |
| Image configuration ID | `sha256:68bb90e5f871f26b40fc8fa467b03c3bc6b5406e2dd6f821dd5b552d2bc5789b` |
| Registry reference | `ghcr.io/fujitsupolycom/sparkring@sha256:4ef2ece8cf3d8671ed977998584bad792bec664e62ebd46e05a7c07e36f22df4` |
| Tagged reference | `ghcr.io/fujitsupolycom/sparkring:dev-20261218-ds41-prefill-sircl-libsircl-status038` |
| Size | `31,937,908,632` bytes unpacked; `15,293,594,908` bytes compressed across `63` layers (`58` shared with `2026.10.5`, `5` new layers totaling `9,849,471` bytes) |
| Anonymous pull check | Verified: manifest HTTP 200, config blob HTTP 200 matching `image_id` |
| Builder | [build.sh](../../images/compositions/v010-ds41-sircl-libsircl/build.sh) (`v010-ds41-sircl-libsircl`) |
| Lock & metadata | [installer-image.json](installer-image.json), [publication.json](publication.json), [release.json](release.json) |
| Tuning defaults SHA-256 | `fe9b6471135dbe7bf5d95ed9a6a803066cc375d1a5e0397b460fb5bc409435f3` (`cycle-4-6b367e19.json`, table hash `0faab74bd96d73d2`, preserving `cycle-4.json` for `2026.10.5`) |
| Rollback image | `2026.10.5`: `ghcr.io/fujitsupolycom/sparkring@sha256:ac313f040fe3e04238ad8ff152cf7fb427a050f40e0848c2e326c5b6b8717dfd` (`sudo sparkring install --profile PROFILE --image 2026.10.5`) |

## Layers

| Layer | Builder | Adds |
|---|---|---|
| Parent | `2026.10.5` (`sha256:f625053225d4…`) | SparkCache `4a17f1f5198e`, runtime-status `0.3.8`, vLLM `sparkring-kraken-bc9ea774-tp2-dcp2-prefill`, and the GLM-5.3 plugins |
| `ds41-moe-mxfp8` | [derive_ds41_moe_mxfp8.py](../../images/derive_ds41_moe_mxfp8.py) | DeepSeek-V4.1 MoE and dense MXFP8/W4A8 B12X updates |
| `ds41-prefill-b12x` | [derive_ds41_prefill_b12x.py](../../images/derive_ds41_prefill_b12x.py) | MLA prefill, vectorized ratio-2 `mla_compress`, fused lagged `tf32_tma` mHC, and SM12x TMA fencing updates |
| SIRCL `0.3.2` | [sircl_layer.py](../../images/sircl_layer.py) | Reproducible `sparkring_sircl` wheel bundling `sparkring_fabric` (PR #438), automatic P-core proxy pinning (PR #436), `roce_proxy-6b367e194b9f6b58.so`, and `p2p_proxy-c8ccfcb93ffa2d6a.so` |
| `libsircl` `0.6.0` | [libsircl_layer.py](../../images/libsircl_layer.py) | `libsircl.so.0.6.0` and companion `libsircl_ep.so.0.6.0` (`sm_120`/`sm_121`, `source_tree: bd048e86847ba3be717cec0ef00b332aa4f4597f`, v3-to-v3 layer upgrade PR #437) |

## Evidence & Qualification

The lock admits the same 20 installer profiles as `2026.10.5`. Hardware
qualification ran `DeepSeek-V4.1-Flash-1214` (TP4) on `ring8c` (`spark-r0..r3`,
tuning table `0faab74bd96d73d2`, zero hooks, automatic `proxy_cpu=19`), passing
`7/7` functional, `256/256` stress (`0/0/0`), `0` ERROR/Traceback lines,
`column_gather` 100% ring (`1,736/1,736`), and `-40%` `forward_waits` vs the
prior parent+hook baseline. See the full record in
[v010-ds41-prefill-sircl-libsircl-20261218.md](../../../performance/records/deepseek-v41-flash/v010-ds41-prefill-sircl-libsircl-20261218.md).

## Rollback

To roll back any profile to `2026.10.5`:

```bash
sudo sparkring install --profile PROFILE --image 2026.10.5
```

`runtime/common/sircl-tuning/cycle-4.json` (`df333d97acb1a4b2`,
`native: 09db871538819191`) remains intact in
`runtime/common/sircl-tuning-defaults.json`, so `2026.10.5` continues to select
its original measured tuning table.
