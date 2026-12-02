# SGLang opt-in `libsircl_ep` MoE All-to-All adapter

Status: **Verified on CI / Emulation** (CPU contract tests + local 2-rank and 4-rank RTX 5090 GPU emulation; live 4x/8x GB10 serving qualification pending).

[sircl_ep_a2a.py](sircl_ep_a2a.py) wraps SparkRing's companion MoE All-to-All library (`libsircl_ep.so`, header [sircl_ep.h](../../../spark_transport/libsircl/include/sircl_ep.h)) for SGLang Expert Parallelism over `libsircl`'s point-to-point RDMA channels.

## Activation (opt-in)

Stock SGLang behavior is unchanged unless you explicitly opt in:

- **Through SparkRing stock-image planning** (`runtime/common/stock_image.py`, `SglangAdapter`): pass `--moe-a2a-backend sircl` together with `--ep-size` between `3` and `8` on a full ring (with ConnectX relays enabled when `ep > 3`).
  - Sets `LIBSIRCL_P2P_CHANNELS=on`, `SIRCL_EP_ALL2ALL=1`, `SIRCL_EP_LIB=/opt/sparkring/libsircl/lib/libsircl_ep.so.<version>`, and prepends `/opt/sparkring/integrations/sglang/libsircl_ep/bootstrap:/opt/sparkring/integrations/sglang` to `PYTHONPATH`.
  - Mounts the host companion `libsircl_ep.so.<version>` and the host adapter directory (default `/usr/lib/sparkring/integrations/sglang/libsircl_ep`, overridable via `SPARKRING_SGLANG_EP_ADAPTER_SOURCE`) read-only into each rank container.
  - Translates `--moe-a2a-backend sircl` to `--moe-a2a-backend none` on the `sglang.launch_server` CLI so unmodified stock SGLang images pass argument validation while [bootstrap/sitecustomize.py](bootstrap/sitecustomize.py) chain-loads any downstream `sitecustomize.py` and installs a lazy `sys.meta_path` hook that calls `install_sglang_sircl_ep()` as soon as `sglang.srt.layers.moe.token_dispatcher` is imported (in both the launcher and spawned TP/EP workers).
  - Staging sibling `libsircl_ep.so.<version>` in `runtime/images/libsircl_layer.py host-library` is a separate follow-up prior to live 4x/8x GB10 hardware qualification.
- **Directly in Python**: set `SIRCL_EP_ALL2ALL=1` and call `install_sglang_sircl_ep()`, or instantiate `SirclEpA2ADispatcher` with a `SirclEpCommunicator` / SGLang `GroupCoordinator`.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `SIRCL_EP_ALL2ALL` | off | Set to `1` (`true`/`on`/`yes`) to activate the SGLang SIRCL-EP hook |
| `SIRCL_EP_LIB` | auto | Explicit path to `libsircl_ep.so` (fails closed if missing or incomplete); otherwise resolved beside `libsircl.so` / `SGLANG_NCCL_SO_PATH` or via dynamic linker search |
| `SIRCL_EP_MAX_TOKENS` | `4096` | Maximum per-rank exchange capacity before delegating to fallback or refusing |
| `SIRCL_EP_PREALLOC_TOKENS` | `512` | Workspace preallocation size (in tokens) outside CUDA graph capture |
| `SIRCL_EP_STATIC_A2A` | off | Set to `1` for CUDA-graph-safe constant-stride static arena mode |
| `SIRCL_EP_STATIC_A2A_MAX_TOKENS` | `96` | Rank-uniform constant capacity stride in static mode (capped by `SIRCL_EP_MAX_TOKENS`) |
| `SIRCL_EP_MAX_RETIRED_BUFFERS` | `16` | Maximum displaced arena/workspace buffers kept alive for captured graphs |
| `SIRCL_EP_MAX_RETIRED_BYTES` | `268435456` | Maximum total bytes of retired buffers kept alive |

## Exchange modes & invariants

- **Dynamic mode** (default): synchronizes `max_tokens = max(per_rank_tokens, 1)` across the EP group via `size_exchanger` / `cpu_group` so every rank passes the same row stride to `sirclEpDispatch` and `sirclEpCombine`.
- **Static arena mode** (`SIRCL_EP_STATIC_A2A=1`): uses the single run-wide constant `SIRCL_EP_STATIC_A2A_MAX_TOKENS` and grow-only device buffers so dispatch and combine perform zero collectives, zero host synchronization, and zero allocations during CUDA graph capture. On eager steps, static mode runs only when rank-uniform CPU metadata proves every rank fits within the cap; otherwise every rank falls back to dynamic mode together so strides never diverge.
- **Supported contract**:
  - `world_size` in `3..8` with `LIBSIRCL_P2P_CHANNELS=on` and channels to all EP peers (`world_size == 2` uses native pair exchange / `--moe-a2a-backend none`, or delegates to the configured fallback).
  - Hidden dtypes: `bfloat16`, `float16`, `float32`; `hidden_bytes` a positive multiple of `16`; `1 <= top_k <= 16`; `num_experts` a positive multiple of `world_size` with linear per-rank expert placement.
  - Empty ranks (`num_tokens == 0`) pass `NULL` input pointers to `sirclEpDispatch` and a `NULL` output pointer to `sirclEpCombine`.

## Verification

Offline CPU unit tests (no SGLang or CUDA required):

```bash
python -m pytest integrations/sglang/ runtime/common/test_stock_image.py runtime/common/test_engine_adapter.py -q
```

Multi-rank GPU emulation against compiled `libsircl.so` + `libsircl_ep.so` (single CUDA GPU):

```bash
python integrations/sglang/libsircl_ep/emulate_gpu.py --library /path/to/libsircl.so --world 2
python integrations/sglang/libsircl_ep/emulate_gpu.py --library /path/to/libsircl.so --world 4
```
