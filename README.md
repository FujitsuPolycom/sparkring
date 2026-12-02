# SparkRing

SparkRing is a switchless ring and chain RDMA collective transport (`libsircl`,
a drop-in `libnccl.so.2` library) and ConnectX-7 host fabric + launcher layer
for accelerating **vLLM, SGLang, and custom PyTorch/NCCL workloads** across two
to eight directly cabled NVIDIA DGX Sparks with no switch.

> **SparkRing & Companion Projects**
> - **SparkRing (this repo):** Switchless ring & chain RDMA fabric ([`sparkring_fabric`](sparkring_fabric/README.md)), drop-in `libnccl.so.2` ([`libsircl`](spark_transport/libsircl/README.md)), and multi-Spark cluster stack for vLLM, SGLang, and PyTorch/NCCL ([compatibility matrix](COMPATIBILITY.md)).
> - **[Hyperflare](https://github.com/NVIDIA/hyperflare-inference):** Standalone native inference engine if you don't want vLLM, SGLang, or custom NCCL containers.
> - **[net-sircl](https://github.com/FujitsuPolycom/net-sircl):** Standalone NCCL network plugin if you only want stock NVIDIA NCCL over a switchless Spark fabric.

One command cables, enrolls, and configures a pair, line, or ring of two to
eight DGX Sparks over ConnectX-7, then deploys one model across all of them or
several models on separate groups.

## Quick start

1. Cable two to eight Sparks directly: a pair from p0 to p0, or a line or
   ring from each Spark's p0 to the next Spark's p1
   ([requirements](docs/operations/install.md#requirements)).
2. Pick a `--profile` from the [table below](#profiles), or build the commands
   in the [Install Builder](https://fujitsupolycom.github.io/sparkring/).
3. On the Spark connected to your network, run:

```bash
curl -fsSL https://fujitsupolycom.github.io/sparkring/install.sh | bash -s -- --profile PROFILE
```

This installs the release the [Install Builder](https://fujitsupolycom.github.io/sparkring/)
describes; the [pinned install command](docs/operations/install-package.md#get-the-package)
installs `main` or another commit.

The installer asks before it changes anything: `--plan` previews and `--yes`
approves, and running it again updates or switches models. `--on 0-3` places
a model on part of the Sparks. Node A restarts a model that stops serving;
`--no-auto-recover` turns that off.

More: [compatibility matrix](COMPATIBILITY.md) · [documentation](docs/README.md) · [commands](docs/operations/commands.md) ·
[status dashboard](docs/operations/dashboard.md) ·
[Docker Compose files](docs/operations/compose-files.md) ·
[pinned install command](docs/operations/install-package.md#get-the-package)

## SIRCL

SIRCL (the Switchless Inference RDMA Collective Layer) carries collectives and
point-to-point exchanges between directly cabled Sparks, including peers
reached through another Spark's ConnectX-7 hardware relay
([architecture](docs/architecture/sircl.md)).

- **[`libsircl`](spark_transport/libsircl/README.md)** is SparkRing's primary
  drop-in `libnccl.so.2` implementation: preload it into stock vLLM, SGLang, or
  PyTorch `ProcessGroupNCCL` containers to run switchless pair, chain, and ring
  RDMA collectives over ConnectX-7.
- **[net-sircl](https://github.com/FujitsuPolycom/net-sircl)** exposes SIRCL as
  an NCCL network plugin for custom NCCL applications (research-only).

## Profiles

| Model | Checkpoint | Sparks | `--profile` value | Context | KV tokens | Thinking |
|---|---|---|---|---|---|---|
| Qwen3.8-Flash-Next | [CSF (NVFP4/MXFP8), Local Inference Lab](https://huggingface.co/local-inference-lab/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD) | 2 | `qwen38-flash-next-tp2` | 262K | [2.5M](performance/records/images/dev-20261010-kraken-csf-sircl032-libsircl060cd-plugins-status036-kv-pools-20261012.md) | on · xhigh |
| Qwen3.8-Flash-Next | [NVFP4 QAD, Local Inference Lab](https://huggingface.co/local-inference-lab/Qwen3.8-Flash-Next-NVFP4) | 4 | `qwen38-flash-next-tp4` | 262K | [2.8M](performance/records/images/dev-20261010-kraken-csf-sircl032-libsircl060cd-plugins-status036-release-2026.10.3-plain-tp4-20261013.md) | on · xhigh |
| GLM-5.3-Flash | [CSF (NVFP4/MXFP8)](https://huggingface.co/local-inference-lab/GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD) | 2 | `glm53-flash-tp2` | 1M | [1.5M](performance/records/images/dev-20261010-kraken-csf-sircl032-libsircl060cd-plugins-status036-glm53-flash-nvfp4-spark-tp2-dcp2-pair-20261013.md) | always · high |
| GLM-5.3-Flash | [CSF (NVFP4/MXFP8)](https://huggingface.co/local-inference-lab/GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD), DCP2 | 2 | `glm53-flash-tp2-dcp2` | 1M | [4.1M](performance/records/images/dev-20261010-kraken-csf-sircl032-libsircl060cd-plugins-status036-glm53-flash-nvfp4-spark-tp2-dcp2-pair-20261013.md) | always · high |
| GLM-5.3-Flash | [CSF (NVFP4/MXFP8)](https://huggingface.co/local-inference-lab/GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD) | 4 | `glm53-flash-tp4` | 1M | [5.7M](performance/records/images/dev-20261010-kraken-csf-sircl032-libsircl060cd-plugins-status036-release-2026.10.3-plain-tp4-20261013.md) | always · high |
| GLM-5.3 | [NVFP4, Local Inference Lab](https://huggingface.co/local-inference-lab/GLM-5.3-NVFP4) | 8 | `glm53-nvfp4-tp8` | 1M | [3.4M](performance/records/images/dev-20261010-kraken-csf-sircl032-libsircl060cd-plugins-status036-kv-pools-20261012.md) | always · high |
| MiMo-V2.6-Flash-MOPD | [Xiaomi MiMo](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD) | 2 | `mimo-v26-flash-mopd-tp2` | 262K | [656K](performance/records/images/dev-20261004-kraken-matrix-20261004.md) | on |
| MiMo-V2.6-Flash-MOPD | [Xiaomi MiMo](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD) | 4 | `mimo-v26-flash-mopd-tp4` | 262K | [2.2M](performance/records/images/dev-20261004-kraken-matrix-20261004.md) | on |
| DeepSeek-V4.1-Flash | [FP8/MXFP4, DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | 4 | `deepseek-v41-flash-tp4` | 1M | [12.8M](performance/records/images/dev-20261013-dcp2prefill-status038-sircl-tp6-deepseek-v41-flash-tp4-kv-ring8-20261014.md) | on · high |
| Swift-1.5-Qwen3.8-Flash-Next | [NVFP4 experts/BF16, UkisAI](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-NVFP4) | 2 | `swift15-qwen38-flash-next-tp2` | 262K | [2.9M](performance/records/images/dev-20261004-kraken-matrix-20261004.md) | on · xhigh |
| Swift-1.5-Qwen3.8-Flash-Next | [NVFP4 experts/BF16, UkisAI](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-NVFP4) | 4 | `swift15-qwen38-flash-next-tp4` | 262K | [3.1M](performance/records/images/dev-20261004-kraken-matrix-20261004.md) | on · xhigh |

`glm53-flash-tp2-dcp2` splits the KV cache across the pair (decode-context
parallelism 2). It, `glm53-nvfp4-tp8` and `swift15-qwen38-flash-next-tp4` are
research-only; the other rows are implemented. The six-Spark GLM-5.3 profile
`glm53-nvfp4-csf-tp6` runs on positions 0-5 of an eight-Spark ring
(research-only). More profiles and options: [profile catalog](profiles/README.md).

## Speed

> **Historical baseline (release `2026.10.2` only):** The table below records
> output tok/s measured with `llm-inference-bench 0.7.6` at temperature 1 and
> 32K context on release `2026.10.2`'s image (one start per profile without
> research options). Releases `2026.10.4` and `2026.10.5` do not have a
> matching full-matrix speed sweep yet; treat these numbers as a historical
> reference for `2026.10.2`, not current release benchmarks. See
> [Benchmarks and test results](performance/benchmarks.md) for methodology and
> per-profile receipts.

Records:
[every cell's raw source](performance/records/images/release-2026.10.2-speed-32k-20261012.md),
[rings of four](performance/records/images/dev-20261010-kraken-csf-sircl032-libsircl060cd-plugins-status036-release-2026.10.3-plain-ring4-20261012.md),
[ring of eight](performance/records/images/dev-20261010-kraken-csf-sircl032-libsircl060cd-plugins-status036-release-2026.10.3-plain-ring8-20261012.md),
[paths of four](performance/records/images/dev-20261010-kraken-csf-sircl032-libsircl060cd-plugins-status036-release-2026.10.3-plain-tp4-20261013.md).

| Model | Checkpoint | Sparks | `--profile` | Decode, 1 / 4 / 8 streams | Prefill, 32K prompt | Coding peak | Layout |
|---|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash | FP8/MXFP4 | 8 | `deepseek-v41-flash-tp8` | 74 / 174 / 259 | 4,851 | 134 | ring of eight |
| DeepSeek-V4.1-Flash | FP8/MXFP4 | 4 | `deepseek-v41-flash-tp4` | 71 / 137 / 194 | 4,388 | 102 | ring of four |
| DeepSeek-V4.1-Flash | FP8/MXFP4 | 4 | `deepseek-v41-flash-tp4` | 70 / 139 / 198 | 4,426 | 102 | path of four |
| GLM-5.3 | NVFP4 | 8 | `glm53-nvfp4-tp8` | 46 / 94 / 129 | 1,387 | 51 | ring of eight |
| GLM-5.3-Flash | CSF | 4 | `glm53-flash-tp4` | 68 / 135 / 204 | 3,165 | 80 | path of four |
| GLM-5.3-Flash | CSF | 2 | `glm53-flash-tp2` | 38 / 83 / 113 | 2,420 | 49 | pair |
| Qwen3.8-Flash-Next | QAD step 5500 | 4 | `qwen38-flash-next-tp4` | 73 / 204 / 288 | 4,553 | 112 | ring of four |
| Qwen3.8-Flash-Next | QAD step 5500 | 4 | `qwen38-flash-next-tp4` | 78 / 210 / 274 | 4,377 | 111 | path of four |
| Qwen3.8-Flash-Next | CSF | 2 | `qwen38-flash-next-tp2` | 68 / 150 / 219 | 3,716 | 91 | pair |

## Documentation

- [Compatibility matrix (What works on SparkRing)](COMPATIBILITY.md)
- [Benchmarks and test results](performance/benchmarks.md)
- [Architecture](docs/architecture/overview.md)
- [Container images](runtime/images/README.md#container-images)
- [Contributing](CONTRIBUTING.md) and [repository layout](docs/development/layout.md)
- [Community discussions](https://github.com/FujitsuPolycom/sparkring/discussions)

## Attribution & Licenses

SparkRing's profiles reference three models created by Local Inference Lab, Inc.
and licensed under the Local Inference Lab License, Version 1.0
(https://local-inference-lab.ai/):
[GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD](https://huggingface.co/local-inference-lab/GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD)
(`glm53-flash-tp2`, `glm53-flash-tp4`, `glm53-flash-tp2-dcp2`),
[GLM-5.3-NVFP4-CSF](https://huggingface.co/local-inference-lab/GLM-5.3-NVFP4-CSF)
(`glm53-nvfp4-csf-tp6`, `glm53-nvfp4-csf-tp8`), and
[Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD](https://huggingface.co/local-inference-lab/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD)
(`qwen38-flash-next-tp2`).

SparkRing builds on [Local Inference Lab](https://local-inference-lab.ai/)
([GitHub](https://github.com/local-inference-lab) ·
[Hugging Face](https://huggingface.co/local-inference-lab) ·
[Discord](https://discord.com/invite/localinferencelab)): the
[B12X](https://github.com/local-inference-lab/b12x) kernel library, the
[Qwen3.8-Flash-Next](https://huggingface.co/local-inference-lab/Qwen3.8-Flash-Next-NVFP4)
and [GLM-5.3-Flash Spark](https://huggingface.co/local-inference-lab/GLM-5.3-Flash-NVFP4-Spark)
NVFP4 checkpoints,
[llm-inference-bench](https://github.com/local-inference-lab/llm-inference-bench)
and their [vLLM fork](https://github.com/local-inference-lab/vllm).

SparkRing includes software derived from RoCEnante (`b12x/comm/roce`, Local
Inference Lab), written by Jason (`original-el8`) in local-inference-lab/b12x
[PR 295](https://github.com/local-inference-lab/b12x/pull/295), with
dual-rail striping and graph-collective work by Luke Alonso (`lukealonso`),
licensed under Apache-2.0; b12x now lives in FlashInfer at
`flashinfer/experimental/b12x`
([third-party notices](THIRD_PARTY_NOTICES.md)).

SparkRing's NCCL patches follow Joseph Rose's
[nccl-spark-switchless](https://github.com/josephdrose/nccl-spark-switchless).
Thanks to Eugene Rakhmatulin for the `eugr/spark-vllm-b12x` base image, and to
the vLLM, SGLang, NVIDIA NCCL and ExLlamaV3 contributors. The
[third-party notices](THIRD_PARTY_NOTICES.md) give origins and licenses.

### License

SparkRing code is [Apache-2.0](LICENSE). Model weights and bundled components
keep their own terms; check the model cards and
[third-party notices](THIRD_PARTY_NOTICES.md).
