# Spark Transport

`spark_transport` is SparkRing's switchless RDMA communication layer for
directly connected ConnectX-7 RoCE fabrics across two to eight DGX Sparks. Its
primary transport is **[`libsircl/`](libsircl/README.md)** (Gen 4), a drop-in
`libnccl.so.2` C library with embedded CUDA kernel packs that accelerates vLLM,
SGLang, and PyTorch `ProcessGroupNCCL` workloads on pairs, paths, and rings.
Earlier generations (`sircl/`, `src/`, `nccl/`) remain in this tree to support
route planning, retained images, and legacy profiles.

The transport exchanges tensor buffers between ranks. Model profiles select
the runtime adapter, tensor signatures, topology, and verified artifacts needed
for their workload. GLM, DeepSeek, and Qwen profiles use different combinations
of these components; a profile's validation does not establish support for
every model or tensor shape.

Status: **implemented** components. **Qualified** results apply only to the
artifacts and conditions in the linked [profile records](../docs/profiles/README.md).
Hardware-forwarded mesh composition and six-node model profiles remain
**research-only**.

## Communication components

| Component | Generation / role | Purpose | Implementation and contract |
|---|---|---|---|
| **[`libsircl`](libsircl/README.md)** | **Primary (Gen 4)** | Drop-in `libnccl.so.2` C library with embedded CUDA kernel packs for pair, chain, and ring collectives plus point-to-point channels over RoCE verbs (and shared-memory emulation for single-GPU testing); powers stock vLLM, SGLang, and PyTorch `ProcessGroupNCCL`. | [`libsircl/README.md`](libsircl/README.md) and [status](libsircl/STATUS.md) |
| **SIRCL ring sessions** | Legacy (Gen 3) | Python/C ring-session package (`sparkring_sircl`) for 2 to 8 Sparks on pairs, paths, and cycles, with route planning, standalone ring harness, and vLLM adapter. Status per component: [status table](sircl/STATUS.md#component-status). | [Ring sessions](sircl/README.md) and their [design section](../docs/architecture/sircl.md#ring-sessions) |
| **SIRCL four-rank native sessions** | Legacy (Gen 2) | Collectives for exactly four ranks on a four-Spark cycle (`libspark_transport_capi.so`), with persistent RDMA sessions, CUDA-graph submission, and eager prefill paths; kept for retained images and profiles. | [SIRCL overview](../docs/SIRCL.md), [C/C++ interfaces](include/spark_transport/), and [native source](src/) |
| **Patched NVIDIA NCCL** | Legacy (Gen 1) | Pair/cycle NCCL patches and topology-specific environments for profiles that use patched NCCL directly or as fallback outside custom transport admission. | [Library patches, topology-specific environments, and invariants](nccl/README.md) |
| **RoCEnante integration** | Specialized mesh | Selected all-reduces over direct and hardware-forwarded opposite-peer paths in the four-rank mesh composition. | [Runtime overlay](../integrations/vllm/rocenante/README.md) and [adapted Local Inference Lab source and attribution](../third_party/b12x_roce/README.md) |
| **Runtime adapters** | Integration | Select a collective implementation by process group, tensor geometry, execution mode, and enabled profile capabilities. | [vLLM adapter contract](../integrations/vllm/README.md) and [mesh composition](../runtime/glm53-spark-mtp3-mesh/README.md) |

SIRCL's native library is `libspark_transport_capi.so`. It provides BF16
all-reduce and specialized vocabulary all-gather interfaces. Its native
sessions serve exactly four ranks; groups of other sizes use the ring
sessions in [`sircl/`](sircl/README.md). The versioned all-reduce API
accepts tensor geometry, while fused prefill and vocabulary gathering retain
their own narrower shape contracts. Adapter admission can be narrower than
the native API.

The mesh overlay composes RoCEnante with SIRCL and NCCL rather than replacing
every collective. It handles selected tensor-parallel all-reduces and delegates
other calls to the saved backend. Decode-context-parallel and sparse-indexer
collectives retain their original NCCL dispatch in these maintained adapters.
The profile's bundle configuration determines the exact dispatch rules.

Patched NCCL has separate configurations for two-rank pairs and four- or
six-rank direct-cable cycles. That scope does not extend SIRCL's four-rank
native interfaces to other rank counts; SIRCL ring sessions cover 2 to 8 ranks. Model support and six-rank research
limits are recorded by the deployment profiles.

## Physical links and hardware forwarding

The four-rank native cycle uses two direct neighbors per rank. Dual-rail
prefill uses both RDMA device functions associated with each cabled edge;
device, address, GID, and control-port assignments must agree across ranks.

The mesh composition adds communication with opposite ranks over the existing
physical ring. Packets cross two physical links through an intermediate
ConnectX-7 ASIC. The forwarding hop uses the NIC hardware; endpoints still
perform CPU posting and use GPU-mapped pinned host buffers. These paths share
the bandwidth of the physical cables.

See the [hardware-forwarding contract](fabric/cx7_hairpin_diagonal/README.md)
and [managed mesh operations](../runtime/glm53-spark-mtp3-mesh/MANAGED_MESH.md).
Fabric provisioning and model lifecycle are separate from a collective call.

Setup installs one relay table for the whole fabric of a pair, line or ring of
up to eight Sparks, which carries these two-hop paths too
([relay table](../docs/operations/install-reference.md#the-relay-table)). Its
sender tags come from [`fabric/relay_marker.c`](fabric/relay_marker.c), which
the SparkRing package ships prebuilt for arm64
([`fabric/relay-marker-artifact.json`](fabric/relay-marker-artifact.json)
names the published binary of the source): per RDMA device it rewrites the EtherType of
RDMA packets by destination address and, for the four-Spark transport above,
by UDP source port 65535.

## Dispatch and failure handling

- All ranks must agree on the selected library identity, protocol, group,
  tensor signature, and complementary peer configuration.
- A collective outside custom admission uses its configured NCCL backend.
  Shadow mode returns the reference result while checking the custom result;
  custom mode returns the native result only under its admission contract.
- All-reduce session-construction and enqueue failures terminate the worker.
  Vocabulary session construction permits fallback before enqueue. The
  selected adapter defines this boundary; it is not a general recovery rule.
- Failure after native work is enqueued terminates the worker. Retrying
  through NCCL in that process could reuse a CUDA stream with an unfulfilled
  wait or unfinished native operation.

The [adapter contract](../integrations/vllm/README.md) specifies supported modes,
tensor geometry, environment variables, and failure boundaries. Serving
instructions belong to the selected [profile quickstart](../docs/profiles/README.md).

## Directory map

| Path | Role | Contents |
|---|---|---|
| [`libsircl/`](libsircl/) | **Primary (Gen 4)** | Drop-in `libnccl.so.2` C library, embedded CUDA kernel packs, RoCE verbs & emulation transports, MPI shim, and Make/CMake CPU test suites ([README](libsircl/README.md)) |
| [`fabric/`](fabric/) | Maintained host fabric | Hardware-forwarding topology, relay-table planning, and `relay_marker.c` |
| [`../integrations/vllm/`](../integrations/vllm/) | Maintained adapters | Framework tensor admission, dispatch, and native-session checks (`spark_transport/integrations/vllm/` holds compatibility exports) |
| [`sircl/`](sircl/) | Legacy (Gen 3) | SIRCL ring sessions: Python package `sparkring_sircl`, route planner, native progress thread, CPU simulator, and ring harness (`pyproject.toml`, `RUNBOOK.md`) |
| [`src/`](src/) and [`include/spark_transport/`](include/spark_transport/) | Legacy (Gen 2) | Four-rank native `libspark_transport_capi.so` sessions, verbs endpoints, CUDA operations, command rings, and public C/C++ interfaces |
| [`nccl/`](nccl/) | Legacy (Gen 1) | Patched NVIDIA NCCL source patches, topology configurations, and compatibility probes |
| [`app/`](app/) and [`scripts/`](scripts/) | Probes & tools | Collective probes and cable/rank qualification tools |
| [`tests/`](tests/) | Contract tests | Protocol, ABI, configuration, and source-contract checks |
| [`experiments/`](experiments/) | Retained kernels | Transport variants and retained experimental interfaces linked into legacy targets |

Selected kernels under `experiments/tiled_prefill/` are linked into the legacy
Gen-2 native library by [CMakeLists.txt](CMakeLists.txt). Directory placement
alone does not identify whether code participates in a serving artifact; use
its build targets and profile receipts.

## Build and validation

### Primary Gen-4 drop-in (`libsircl`)

On a Linux host with `gcc`, `libibverbs-dev`, and `nvcc` 13.3:

```bash
make -C spark_transport/libsircl -j BUILD=build
make -C spark_transport/libsircl check BUILD=build
```

See [`libsircl/README.md`](libsircl/README.md) for CMake builds, ASan checks,
and single-GPU emulation runs.

### Legacy Gen-2 native library (`libspark_transport_capi.so`)

Run these commands from the repository root on an ARM64 CUDA environment with
CMake, a C++17 compiler, and libibverbs development headers:

```bash
cmake -S spark_transport -B build/spark-transport \
  -DBUILD_TESTING=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=121
cmake --build build/spark-transport --target \
  spark_transport_capi \
  tp4_c_api_test \
  tp4_vocab_allgather_c_api_test \
  --parallel
ctest --test-dir build/spark-transport \
  -R "tp4_c_api_test|tp4_vocab_allgather_c_api_test" \
  --output-on-failure
```

This builds the native sources in this directory. A reproducible serving image
must use its profile's pinned sources, bundle configuration, and library hashes;
building the directory alone does not reconstruct every published image.

Run [cable qualification](CABLE_QUALIFICATION.md) and the relevant collective
probes in a stopped-model test window. Probes generate GPU/RDMA traffic.
Contract tests and cable checks do not establish model correctness or serving
performance; those require the profile's
[validation procedure](../docs/PROFILE_VALIDATION.md).


### Four-rank probe device mapping

The PowerShell probe controllers require PowerShell 7. Their SSH/SCP
operations have a 60-second deadline, adjustable
with `-RemoteTimeoutSeconds`, followed by
at most five seconds for local process cleanup. This is separate from the
probe's `-WatchdogSeconds`. A timed-out launch fails the run and triggers
cleanup attempts for its invocation-specific container names; losing the
reply does not establish that remote creation failed.
The tiled-prefill matrix forwards the same deadline to each arm. Each
invocation uses unique container names and cleans up only attempted launches.

The basic, tensor, vocabulary, and vocabulary-graph probe runners in `scripts/` require an
explicit RDMA device mapping. For the [documented direct-cable cycle](../docs/operations/bootstrap.md#4-cable-and-initialize-the-ring),
pass `-DevicePreset documented-cycle`:

```powershell
./spark_transport/scripts/run_tp4_probe.ps1 -Image my-vllm-image -DevicePreset documented-cycle
./spark_transport/scripts/run_tp4_tensor_probe.ps1 -Image my-vllm-image -DevicePreset documented-cycle
./spark_transport/scripts/run_tp4_vocab_allgather_probe.ps1 -Image my-vllm-image -DevicePreset documented-cycle
./spark_transport/scripts/run_tp4_vocab_graph_probe.ps1 -Image my-vllm-image -DevicePreset documented-cycle
./spark_transport/scripts/run_tp4_vocab_graph_stream_switch_probe.ps1 -Image my-vllm-image -DevicePreset documented-cycle
```

Set `SPARKRING_TARGETS` and `SPARKRING_RANK_HOSTS` to four comma-separated SSH
targets and control-channel addresses in rank order. The preset assumes rank
N physical port f0 connects to rank N+1 port f1, wrapping after rank 3.
It selects f1 before f0 on odd ranks because device slot 0 reaches rank XOR 1
and slot 1 reaches rank XOR 3. These runners use GID index 3.

For another device naming or cabling arrangement, supply four rank-ordered
values for each slot instead of a preset. For example, a topology where
every rank reaches its XOR-1 peer through `mlx5_0` and its XOR-3 peer through
`mlx5_1` uses `-Device0 mlx5_0,mlx5_0,mlx5_0,mlx5_0 -Device1 mlx5_1,mlx5_1,mlx5_1,mlx5_1`.
The runners print the resolved mapping before launch. Hostnames do not imply
RDMA device wiring.
