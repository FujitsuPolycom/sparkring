# SparkRing `v0.1.0`

SparkRing `v0.1.0` transitions release numbering from CalVer (`2026.10.5`) to
SemVer (`0.1.0`) and ships the stacked `dev-20261218-ds41-prefill-sircl-libsircl-status038`
ARM64 runtime image (`9.4 MiB` compressed delta over `2026.10.5`), combining:

- **DeepSeek-V4.1 prefill & MoE B12X layers** (`ds41-moe-mxfp8` and `ds41-prefill-b12x`).
- **SIRCL `0.3.2` packaging & P-core pinning**: bundles `sparkring_fabric` in the
  `sparkring_sircl` wheel and staged trees (PR #438), enables automatic P-core
  proxy pinning (PR #436), and adds measured tuning table
  `cycle-4-6b367e19.json` (`0faab74bd96d73d2`, PR #439).
- **`libsircl` `0.6.0` + `libsircl_ep.so.0.6.0`** built from source tree
  `bd048e86847ba3be717cec0ef00b332aa4f4597f` for `sm_120`/`sm_121` with v3-to-v3
  layer upgrade support (PR #437).
- **Decoupled recipes & slim ARM64 `.deb`**: ships the slim host package paired
  with `FujitsuPolycom/sparkring-recipes` and automatic CalVer-to-SemVer
  upgrade support in `install.sh`.

## Rollback

Release `2026.10.5` and `runtime/common/sircl-tuning/cycle-4.json` remain intact:

```bash
sudo sparkring install --profile PROFILE --image 2026.10.5
```
