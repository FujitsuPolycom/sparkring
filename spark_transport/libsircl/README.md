# libsircl

Status: **research-only**. No serving or training claim rests on libsircl; `STATUS.md` states what is
implemented and the evidence for it.

libsircl is SIRCL's NCCL-compatible C API: a Linux shared library that implements the public C
interface of NVIDIA NCCL 2.32 (the 73 functions of the NCCL 2.32.3 header and their `pnccl`
profiling twins) on SIRCL, SparkRing's Switchless Inference RDMA Collective Layer for clusters of
NVIDIA DGX Spark systems. A program written against NCCL's C API, such as PyTorch, vLLM, SGLang or
nccl-tests, loads libsircl in place of NCCL's `libnccl.so.2` without modification.

Compatibility is at the C API and ABI. libsircl implements 36 of the header's 73 functions
(`tests/api_manifest.json` marks each one implemented or not; the other 37 return `ncclInvalidUsage`) and
does not exchange data with NVIDIA NCCL processes. libsircl is an independent
implementation: it contains no NCCL implementation source, it is not NVIDIA NCCL, and it is not
sponsored or endorsed by NVIDIA. `STATUS.md` states what is implemented and the evidence; `RUNBOOK.md`
gives the build, emulation and hardware commands.

## Names and versions

- File: `libsircl.so.<version>` (the version is in `VERSION`; the build also makes the development
  link `libsircl.so`). ELF SONAME: `libnccl.so.2`, the interface name the dynamic linker and
  `ctypes.CDLL("libnccl.so.2")` resolve. Load it with `LD_PRELOAD=<path>/libsircl.so.<version>`. A
  `libnccl.so.2` link belongs only in a private image directory, never in a directory that `ldconfig`
  scans or in a system package.
- `ncclGetVersion` reports 22705, an NCCL API level chosen to pass framework feature gates (at least
  2.22 and 2.27.3, below 2.30.4); it does not mean NCCL 2.27.5 is present.
  `LIBSIRCL_NCCL_API_VERSION` overrides it. `sirclGetInfo` reports libsircl's own version. With
  `NCCL_DEBUG` set to `VERSION`, `WARN`, `INFO` or `TRACE`, the first communicator creation of a
  process writes one stderr line, `libsircl <version> (SIRCL's NCCL-compatible C API; not NVIDIA NCCL),
  NCCL API level <level>`, so a framework log that prints an NCCL version can be traced to libsircl.
- A communicator runs on the CUDA context current on the thread that creates it. When none is current,
  it runs on the current CUDA device's primary context, as NVIDIA NCCL does: the device the
  application's CUDA runtime has selected for that thread (its `cudaGetDevice`, when the runtime is in
  the process's global scope; libsircl loads no runtime of its own), else the only visible device.
  libsircl retains that primary context once per process and device, keeps the reference for the life
  of the process, and makes it current on the creating thread, so the application's later runtime calls
  use the same context. Frameworks reach this case: vLLM's PyNccl creates its first communicator after
  `torch.accelerator.set_device_index` (which creates no context for the device already current) and
  before its first allocation. With several devices and no runtime to report the thread's selected
  device, the creation is refused with `ncclInvalidUsage`, naming the reason.
- A communicator that cannot be created (`ncclCommInitRank`, `ncclCommInitRankConfig` in blocking mode,
  `ncclCommSplit`) writes one stderr line, `libsircl: communicator creation failed (<result>): <reason>`,
  the text `ncclGetLastError` returns, whatever `NCCL_DEBUG` says: frameworks commonly report only
  `ncclGetErrorString`. With `NCCL_DEBUG` set to `WARN`, `INFO` or `TRACE`, every failed call writes
  `libsircl: <result>: <reason>`. A creation that fails after the handle was allocated (the bootstrap or the
  session setup failed) still returns the handle, whose `ncclCommGetAsyncError` and `ncclGetLastError` give
  the result and reason; the failed communicator holds no bootstrap connection or session, but the caller
  must still destroy or abort the handle to free it.
- Result codes have NVIDIA NCCL's values and meaning. `ncclGetErrorString` returns short texts ("invalid
  usage", "remote error", ...) without NVIDIA NCCL's hints to rerun with `NCCL_DEBUG`; the reason of a
  failed call is in `ncclGetLastError`. `ncclCommDestroy(NULL)` and `ncclCommAbort(NULL)` return
  `ncclSuccess`, as in NVIDIA NCCL 2.32.3; `ncclCommFinalize(NULL)` returns `ncclInvalidArgument`, where
  NVIDIA NCCL 2.32.3 returns `ncclSuccess`.
- `include/nccl.h` is NVIDIA's 2.32.3 header with marked changes (`NCCL_VERSION_CODE` 23203), used
  only to build libsircl.
- The name `libsircl` without a suffix means this library; SIRCL's own test libraries are named
  `libsircl_sim-<digest>.so` and `libsircl_p2p_sim-<digest>.so`.
- Settings named `LIBSIRCL_*` are libsircl's own. Until release 0.7.0 each is also read under its
  earlier name `SIRCL_CCL_*` (and `SIRCL_NCCLAPI_VERSION_CODE` for `LIBSIRCL_NCCL_API_VERSION`) when the
  `LIBSIRCL_*` name is unset. `SIRCL_*` settings shared with SIRCL's package keep SIRCL's names.

NVIDIA, NCCL, CUDA, DGX and DGX Spark are trademarks and/or registered trademarks of NVIDIA
Corporation in the United States and other countries. Other names may be trademarks of their
respective owners.

## What carries a call

A communicator of W ranks (1 to 8) owns one SIRCL ring session:

- **Bootstrap**: a 128-byte unique id carrying the root's address and port, a nonce and an optional site
  hash; TCP rendezvous over loopback or the wired LAN (`SIRCL_BOOTSTRAP_ADDR`, `SIRCL_BOOTSTRAP_IFNAME`
  or `NCCL_SOCKET_IFNAME`); all-gather rounds through the root for setup, splits and teardown. The root
  runs in the process that created the id and lives until every rank's connection to it closes (each rank's
  communicator is destroyed or aborted) or, before every rank joined, until its join window ends
  (`SIRCL_BOOTSTRAP_TIMEOUT_MS`, default 10 s, counted from `ncclGetUniqueId`, not from the first rank's
  join; a rank that arrives later is told the root rejected the id or disconnected, and the message names
  the window). A connection that has not sent its join request within 1 s of being accepted is dropped.
  Each all-gather round waits at most `LIBSIRCL_SETUP_TIMEOUT_MS` (1 ms to 1 h, default 600 s); another
  value is refused, naming the variable. A process holds at most 64 roots at once: `ncclGetUniqueId`
  beyond that returns `ncclInvalidUsage`, naming the limit, until a communicator whose id it created is
  destroyed.
- **Session engine** (`src/engine.c`): settings agreed across ranks, the pinned arena, device counters,
  SIRCL's native progress thread (`src/transport/sircl_roce_proxy.c`, a byte-identical copy of SIRCL's
  `oneshot/_roce_proxy.c` with change LF, its SHA-256 checked by the build and its local feature word,
  bits 0, 1 and 2, at setup), queue-pair connection and the lane check, stream ordering, CUDA graph capture
  rules and receipts.
- **Kernel packs** (`kernels/`): the transport pack, SIRCL's one-shot and two-shot all-reduce, all-gather
  and scatter kernels ported to CUDA C++ (`sircl_kernels.cu`); the fold pack, a local rank-ordered
  reduction of gathered rows for every NCCL datatype and built-in op (`sircl_fold.cu`); and the link
  pack, SIRCL's chain all-reduce and link collectives (chain and ring all-gather and reduce-scatter, ring
  all-reduce) for groups whose ranks form a chain of cable neighbors (`sircl_links.cu`); and the
  point-to-point pack, the send and receive kernels of SIRCL's point-to-point channels (`sircl_p2p.cu`).
  All four are compiled by nvcc for `sm_120` and `sm_121` as part of the library's build (into
  `build/packs/`), embedded as fatbins and launched from C through the CUDA driver API. `KERNEL_ROUTE.md` records why
  the kernels are CUDA C++ rather than extracted DSL output.
- **Point-to-point channels** (communicators of three or more ranks created with
  `LIBSIRCL_P2P_CHANNELS=on`): SIRCL's point-to-point native library (`src/transport/sircl_p2p_proxy.c`, a
  byte-identical copy of SIRCL's `p2p/_p2p_proxy.c`, its SHA-256 recorded beside it and checked by the
  build) with an arena, queue pairs and a progress thread of its own (below).
- **Transport**: libibverbs (`LIBSIRCL_TRANSPORT=verbs`, the default), loaded at run time; or the
  shared-memory verbs stand-in (`LIBSIRCL_TRANSPORT=emulation`), with which several processes act as
  the ranks of a group on one GPU.

Collectives carried, for every NCCL datatype: `ncclAllReduce`, `ncclReduceScatter` and `ncclReduce`
(the all-reduce, kept on the root) with `ncclSum`, `ncclProd`, `ncclMax`, `ncclMin` and `ncclAvg`;
`ncclAllGather`, `ncclBroadcast`, `ncclBcast`, `ncclAlltoAll`, `ncclGather` and `ncclScatter`;
`ncclSend` and `ncclRecv` between the two ranks of a two-rank communicator, between any two ranks of a
larger communicator that has point-to-point channels (below), and from a rank to itself on any
communicator, inside and outside groups; `ncclCommSplit`.

Pipeline parallelism runs on two-rank communicators. torch's ProcessGroupNCCL, initialized lazily (without
`device_id`, as vLLM initializes it), gives an unbatched send or receive on a group of more than two ranks
a two-rank communicator of its own pair, so vLLM's pipeline exchange (`isend_tensor_dict` and
`irecv_tensor_dict`, one send or receive per tensor to the next or from the previous stage) reaches the
library as two-rank point-to-point at any pipeline depth; a pipeline group of two ranks (TP 4 x PP 2 on a
ring of eight: positions i and i + 4) is itself such a communicator. Point-to-point between two ranks of a
larger communicator (PyNccl's `send` and `recv` on such a group; torch initialized eagerly, which issues its
sends and receives on the group's communicator) runs on that communicator's point-to-point channels, and is
refused with `ncclInvalidUsage` on a communicator created without them.

Point-to-point channels: a communicator of three or more ranks created with `LIBSIRCL_P2P_CHANNELS=on` on
every rank carries `ncclSend` and `ncclRecv` between its ranks on SIRCL's point-to-point channels. Every
ordered pair of ranks with a channel is first in, first out: the k-th send from rank a to rank b matches
b's k-th receive from a, and a receive must name the byte count of the matching send (a mismatch is an
asynchronous error on every rank). A message of n bytes is one launch of the point-to-point pack carrying
max(1, ceil(n rounded up to 16 bytes / slot bytes)) items of the channel through `SIRCL_P2P_SLOTS` slots of
`SIRCL_P2P_SLOT_BYTES` (8 of 512 KiB) on both ends, paced by credits; nothing depends on the collective
session's sequence, so pairs proceed independently while other ranks idle. Each direction of each channel
has a stream of its own, so a receive waiting for its peer holds back only later items of its own channel;
a group's sends are queued before its receives, each channel stream starts after the caller's stream reached
the group, and the caller's stream then waits for every channel stream the group used. A buffer that is
not 16-byte aligned, or a size that is not whole 16-byte packs, goes through staging. Channel items are
capturable in CUDA graphs: each channel direction advances its item counter in device memory at replay
time (via an atomic counter update on the GPU), so replays advance through the channel's slots without
reusing item numbers fixed at enqueue; unaligned or non-pack sizes under capture use stream-ordered
staging allocations on the channel stream (forked from and joined back to the capturing stream with
graph events). On communicators with point-to-point channels, the SIRCL-EP extension
(`sirclEpWorkspaceBytes`, `sirclEpDispatch`, `sirclEpCombine`) carries GPU-driven dynamic
variable-length MoE token dispatch and combine over the same RDMA channels and arena: dispatch computes
per-peer token counts on the GPU, sends variable-length payloads only to peers that receive tokens (with
zero RDMA payload bytes for local-only routing), and combine scatters expert outputs back to each source
rank with top-k weighted reduction, both capturable in CUDA graphs with routing that changes on every
replay; receipts record EP dispatch and combine counts under `channels.ep`. A pair has a channel when every lane between them in both directions is direct or
has a point-to-point window (`LIBSIRCL_P2P_WINDOWS`, which `tools/site_routes.py` prints from SIRCL's
point-to-point budget): relayed lanes post within their windows, and a pair without one is refused on both
ranks, naming the lane. A kernel that times out or meets a message of another size, or a failure to enqueue
a channel op, poisons the channels, and the channels' progress thread stops every rank's channels (an
abort notice naming the origin): an asynchronous error of the communicator on every rank, so
`LIBSIRCL_FAIL_STOP` ends every process. The channels are created with the communicator, inside its setup
exchanges, not at the first send or receive: connecting them is collective (every rank's connection record
is validated against every other's and every rank connects every lane of its channels), and a first
`ncclSend` involves two ranks only. A communicator with channels holds an arena of 4 KiB plus one block of
2 x slots x slot bytes (and lines) per rank, 32 MiB for four ranks and 64 MiB for eight at the defaults,
pinned and registered with every RDMA device, a queue pair per lane of every channel and one more progress
thread; off (the default), it holds none of them.

- float16, bfloat16 and float32 sums run in the transport kernels: the float32 sum in rank order rounded
  once, equal to the SIRCL Python session's one-shot and two-shot bits. Under the chain and ring schedules
  (below) large all-reduces and reduce-scatters round at every hop in chain or ring order instead, as
  SIRCL's chain and ring ops do; the schedule, not the buffers' alignment, decides which ops run, so
  every rank of a call runs the same ops (op selection, below).
- Every other datatype and op is an all-gather (all-reduce, reduce) or all-to-all (reduce-scatter) of the
  ranks' bytes, then the fold pack: the rank-ordered fold, integers in their own type with wrap-around,
  16-bit and 8-bit floats in float32 rounded once, float32 and float64 in their own type.
- Every reduction gives identical bits on every rank, deterministically, independent of the message's
  split into ops.

Op selection and staging: the ops of a call (schedule, op kinds and count, pieces, blocks per role and
the link op words) follow from its shape, datatype, root and the settings agreed at setup, never from one
rank's buffers, so every rank of a call launches ops that match its peers'. A rank whose buffers are not
16-byte aligned, overlap where an op needs them apart, or whose output is discarded (`ncclReduce` and
`ncclGather` off the root under the chain and ring schedules) copies through the transport kernels'
scratch or a staging buffer around those same ops. Outside CUDA graph capture the staging buffer grows to
the largest such call and keeps every earlier buffer until destroy, since queued work and captured graphs
may still use them. Under capture, a call that needs more staging than the communicator holds takes a
graph allocation on the capturing stream (`cuMemAllocAsync`), freed on that stream when the call returns,
so the graph owns its staging; such a graph contains memory allocation and free nodes, and CUDA's rules
for those apply (for example, one executable instance of the graph at a time). Whether the driver and
device have stream-ordered allocation is agreed at setup (`LIBSIRCL_STREAM_ORDERED_ALLOC=off` declines it);
without it, such a capture is refused with `ncclInvalidUsage` on the rank that needs the staging until one
eager call of that size has run there. Point-to-point channel messages stage through a stream-ordered
allocation on their channel's stream where there is one, else through their channel's own staging buffer.

Teardown: `ncclCommDestroy` and `ncclCommFinalize` of a ready or revoked communicator of two or more ranks
wait for every rank. This rank's enqueued work completes; a first bootstrap round proves that every rank's work
completed, so every item and flag any kernel waits for has landed (a kernel completes once it has its
inbound items, while its progress thread may still owe a forward or a last item to a peer); the progress
thread then stops, and a second round proves that every rank's progress thread stopped before any queue
pair, registration or arena is freed. Each round is bounded by the session's wait limit plus 5 s; a rank that does
not arrive in time makes the call return `ncclRemoteError` after the local teardown. The first round
also carries each rank's health: a rank whose own work failed (a flag wait that timed out, a failed progress
thread, an earlier asynchronous error) returns that error, and every other rank returns `ncclRemoteError`
naming it. The close is terminal: from its start the communicator refuses new work, a failed close becomes
its error, and a second `ncclCommFinalize` or the destroy that follows returns the same result. When the
transport's queue pairs or registrations cannot be released, destroy keeps the communicator's memory
allocated and returns `ncclSystemError`. Ranks destroy their communicators in the same order, as they issue
collectives. Finalize runs the rounds once and destroy then only frees; `ncclCommAbort` does not wait. When an abort finds a
kernel of the communicator still running, its memory stays allocated (quarantined) until a later communicator
creation or destroy in the process finds that kernel finished and frees it; every receipt's `quarantined_bytes`
says how much memory is held so. Finalize is
synchronous for every communicator: a non-blocking one (`blocking` 0 in its config) also runs both rounds
before `ncclCommFinalize` returns, which never returns `ncclInProgress`; a caller that must not block runs
finalize on a thread of its own.

Errors of single calls: a collective or point-to-point call refused with `ncclInvalidArgument` did nothing
and leaves the calling thread's group as it was (the group's other calls still run at `ncclGroupEnd`); other
errors of a collective, point-to-point or communicator-creation call inside a group become the group's
result. A failed call that enqueues nothing (a query, a registration, `ncclGetUniqueId`, a lifecycle call, an
unsupported function) returns its error and leaves the group as it was. Inside a group the point-to-point
calls on one communicator must use one stream and number at most 1,024; the call that breaks either rule is
refused with `ncclInvalidUsage`, which becomes the group's result. A point-to-point call queued in a group holds no reference
on its communicator, so `ncclCommAbort` from another thread returns at once, and that group's
`ncclGroupEnd` then fails its calls with `ncclInvalidUsage`. `ncclCommSplit` with a NULL config (or a config
whose `blocking` is undefined) takes the parent's blocking mode.

`ncclMemAlloc` and `ncclMemFree` allocate and free device memory of the current CUDA context; buffer and
window registration are accepted as hints (the collectives move data through the session's arena
whatever the buffer). The header's functions this library does not implement (among them
`ncclRedOpCreatePreMulSum`, `ncclCommShrink` and the per-call `nccl*Config` collectives) and the device
API's device communicator and device pointers return `ncclInvalidUsage` (`ncclRedOpCreatePreMulSum` also
sets the op it returns to `ncclNumOps`, which every collective refuses, so a caller that ignores the refusal
gets an error, never a plain sum); a reduction op that is not built in returns `ncclInvalidArgument` and is counted in
the receipt. Nothing is forwarded to another NCCL. `tests/api_manifest.json` marks every function of the
header implemented or not.

## Threading, streams and graphs

These are caller contracts; libsircl does not detect every violation.

- One communicator is not used from several threads at once without ordering between them. The guards
  for concurrent use (bootstrap rounds that run one after another, a second close that waits for the
  first) make misuse fail safe, not correct.
- A stream passed to a collective or point-to-point call stays valid until the next call on that
  communicator or its teardown: libsircl orders later calls after it and waits for the communicator's
  work at finalize and destroy.
- CUDA graph replays of one communicator do not overlap its eager calls or each other; they share the
  communicator's sequence and scratch.
- `ncclGetLastError(NULL)` returns the calling thread's last error text (NVIDIA NCCL's is per process);
  `ncclGetLastError(comm)` returns the communicator's.
- `ncclConfig_t`: only `blocking` is honored. Every other field is accepted and ignored; under
  `NCCL_DEBUG` (`WARN`, `INFO` or `TRACE`) the first config of the process that sets one writes one line
  naming it. The `nccl*Config` collectives are unsupported.
- Groups: collectives inside a group run at the call; point-to-point calls are queued and run at the
  outermost `ncclGroupEnd`, at most 1,024 per communicator, all on one stream; a group's pending
  initializations start at `ncclGroupEnd`. A thread that ends inside its group fails its pending
  initializations.
- `SIRCL_SITE_HASH` (64 hexadecimal digits) goes into every unique id this process creates, and a rank
  refuses to join an id whose hash differs from its own, so processes of different sites never form a
  communicator.
- An unsupported function returns `ncclInvalidUsage`, writes `libsircl: <function> unsupported by this
  build` to stderr once per process, and zeroes its handle and value outputs.

## Build and test

```sh
make -j                 # build/libsircl.so; needs a C11 compiler, make, Python 3, rdma-core headers
                        # and nvcc (NVCC=<nvcc>, CUDA 13.3 or later) for the four kernel packs
make check              # CPU suites; no GPU or RDMA device
make kernels            # the four kernel packs alone, into build/packs/
```

The library loads without CUDA or libibverbs; it resolves both at communicator creation. The source holds
the kernel packs' CUDA C++ only: every build compiles the packs and embeds them with their SHA-256, which
the setup agreement compares, so ranks whose packs differ (built by another nvcc version, for example)
refuse to form a communicator and name the pack. The build refuses a copy of SIRCL's point-to-point library whose
SHA-256 differs from `src/transport/sircl_p2p_proxy.c.sha256`. By default (`P2P_FEATURES=1`; CMake
`LIBSIRCL_P2P_FEATURES=ON`) the build also compiles the channels' setup check of the library's local
feature word (`p2p_local_features` bit 0: `p2p_destroy` counts the verbs calls that failed, SIRCL change
LF), and refuses a vendored copy that does not define the word; `P2P_FEATURES=0` builds without the check. GPU emulation and the hardware runs are in `RUNBOOK.md`.

## Settings

| Variable | Meaning |
|---|---|
| `LIBSIRCL_TRANSPORT` | `verbs` (default) or `emulation` |
| `SIRCL_PEER_ROUTES` | verbs: `<position>=<device>[/<device>],...`, the devices toward each other process (SIRCL's route map); a communicator uses the entries of its members' positions |
| `LIBSIRCL_POSITION` | this process's position (0-63) in the route map, the same in every communicator it joins; unset, the rank in each communicator created by `ncclCommInitRank` (split communicators keep their parent's) |
| `SIRCL_GID_INDEX`, `NCCL_IB_GID_INDEX` | RoCE GID index for every device; unset, each device's single RoCE v2 IPv4 GID |
| `SIRCL_TRAFFIC_CLASS`, `NCCL_IB_TC` | traffic class of the queue pairs |
| `LIBSIRCL_MAX_SIZE` | all-reduce capacity of one op (default 2 MiB) |
| `SIRCL_LARGE_PIECE_BYTES` | op size of large messages (default the larger of 4 MiB and the capacity); the arena's slot holds it |
| `SIRCL_ONESHOT_MAX_BYTES` | largest one-shot all-reduce (default 131072); larger ops are two-shot |
| `SIRCL_ALLREDUCE_ALGORITHM` | `auto`, `oneshot` or `twoshot` |
| `SIRCL_THREADS`, `SIRCL_BLOCKS`, `SIRCL_LARGE_BLOCKS`, `SIRCL_PACKS_PER_THREAD`, `SIRCL_FLAG_POLLERS`, `SIRCL_SPIN_LIMIT` | kernel geometry and polling, as in SIRCL; the link pack's kernels run at most 512 threads per block |
| `SIRCL_LARGE_SCHEDULE` | large float16, bfloat16 and float32 all-reduces: `pieces` (ops of `SIRCL_LARGE_PIECE_BYTES`), `chain` (one chain op for the 16-byte-aligned body), `auto` (chain from `SIRCL_CHAIN_MIN_BYTES`) or `ring` (one ring op for the largest prefix of W equal chunks, from `SIRCL_RING_MIN_BYTES`; below it as `auto`). Unset: the pair default (below) on two ranks, the cycle default (below) on three or more whose ring closes over cables, `pieces` otherwise |
| `SIRCL_GATHER_SCHEDULE`, `SIRCL_SCATTER_SCHEDULE` | all-gathers of 16-byte-multiple shards and float16, bfloat16 and float32 reduce-scatters of 16-byte-multiple chunks: `pieces` (default: tiles and scatter ops), `chain`, `auto` or `ring`, as above |
| `SIRCL_BCAST_SCHEDULE` | `ncclBroadcast` / `ncclBcast` on 3+ ranks: `pieces` (default without `cycle_plan`: all-gather of root tiles), `auto` (pipelined ring broadcast over link 2 when a ring plan is active, else `pieces`) or `ring` (pipelined ring broadcast from `SIRCL_RING_MIN_BYTES`, default 1 MiB; requires `LIBSIRCL_RING_WINDOW` or `LIBSIRCL_RING_ONLY=1`). Under `cycle_plan` or `LIBSIRCL_RING_ONLY=1`, unset defaults to `ring` (from 1 MiB on `cycle_plan`, from 0 B on `LIBSIRCL_RING_ONLY=1`); 2-rank pairs keep their pair-exchange path |
| `SIRCL_CHAIN_MIN_BYTES`, `SIRCL_RING_MIN_BYTES` | one minimum for all collectives (all-reduce message, all-gather output, reduce-scatter input, ring broadcast message); unset, SIRCL's: chain 8, 8 and 4 MiB, ring 4, 8, 4 and 1 MiB (the pair and cycle defaults set their own: cycle default uses 8 MiB for reduce/gather/scatter and 1 MiB for broadcast) |
| `LIBSIRCL_CHAIN_ORDER` | positions in chain order (cable neighbors), the layout's; a communicator of some of its positions (a split child, a two-rank communicator) takes its members in the listed order, the other positions skipped; unset, the ranks by position |
| `SIRCL_CHAIN_SLOTS`, `SIRCL_CHAIN_SLOT_BYTES`, `SIRCL_CHAIN_CHUNK_BYTES`, `SIRCL_CHAIN_BLOCKS`, `SIRCL_CHAIN_UNROLL` | the chain all-reduce's area and kernel geometry, SIRCL's names and defaults (4 slots of 1 MiB, chunks of 512 KiB, 4 blocks per role, unroll 4) |
| `SIRCL_LINK_SLOTS`, `SIRCL_LINK_SLOT_BYTES`, `SIRCL_LINK_CHUNK_BYTES`, `SIRCL_GATHER_LINK_CHUNK_BYTES`, `SIRCL_SCATTER_LINK_CHUNK_BYTES`, `SIRCL_REDUCE_LINK_CHUNK_BYTES`, `SIRCL_LINK_BLOCKS`, `SIRCL_LINK_UNROLL`, `SIRCL_RING_STAGGER`, `SIRCL_RING_GATHER_STAGGER` | the link area and link kernels, SIRCL's names and defaults (2 W slots, 8 to 32; slots of 512 KiB growing to the largest configured piece up to 1 MiB; pieces of 512 KiB; 4 blocks per role; unroll 4; staggers of one round when the slots hold them) |
| `LIBSIRCL_REDUCE_LINK_BLOCKS`, `LIBSIRCL_GATHER_LINK_BLOCKS`, `LIBSIRCL_SCATTER_LINK_BLOCKS` (or SIRCL's `SIRCL_REDUCE_LINK_BLOCKS`, `SIRCL_GATHER_LINK_BLOCKS`, `SIRCL_SCATTER_LINK_BLOCKS`) | blocks per link role (1-64) of every chain and ring link op of that collective (pair exchanges count as all-gathers); unset, `SIRCL_LINK_BLOCKS` when set, else the pair plan's on a pair, else 4. The chain all-reduce's blocks are `SIRCL_CHAIN_BLOCKS`. Ops of one kernel type may use different blocks: a launch's last block is the one whose arrival completes its own grid |
| `LIBSIRCL_LINK_DUMP` | a diagnostic: a file prefix; one JSON line in `<prefix>.rank<r>.<pid>.c<n>.links.json` when a wait of a communicator first times out or its native progress thread fails, and at destroy: the time (CLOCK_REALTIME nanoseconds, the clock of the native event trace), the link area's words (credit, sent, ready, consumed and inbound flag words of every link), the native counters, the device link counters, the native event trace since the previous dump, whether the progress thread failed and its message, and on the emulation transport the stand-in's report (every queue pair's posted, executed and completed writes; every failed write with the resolution check that failed); after destroy, a line with the times the progress thread's stop was requested and completed and the transport was destroyed |
| `LIBSIRCL_LINK_BLOCKS_CYCLE` | a test hook: `<n>[,<n>...]` gives successive link ops these blocks per role in turn, to exercise launches of one kernel type with different grids |
| `LIBSIRCL_RING_REDUCE_PASSES` | the ring all-reduce's relay: `2` (default) stores each pack of its finished piece to link 3's slot, then copies the slot to the output; `1` stores both in one pass (the same protocol, one read of the slot fewer; research-only, see `STATUS.md`, and refused unless `LIBSIRCL_RING_REDUCE_ONE_PASS_RESEARCH=1`); agreed at setup, so every rank sets the same value |
| `LIBSIRCL_LINK_TILE_BYTES` | bytes of every chunk one link reduce-scatter op carries (default 16 MiB); a call's chunks split into column tiles, which leave every element's arithmetic unchanged |
| `LIBSIRCL_RING_WINDOW` | the ring plan: set on every rank when the ring that closes the chain can run, to the bytes this rank's ring lanes keep unacknowledged through relays (0 for cables); the ring schedules need it. One value per process serves every communicator it joins: a communicator whose ring next is reached through relays (a forward window toward it) while this gives 0, such as a pipeline pair of positions i and i + 4 of a ring of eight, keeps the smallest forward window toward that rank in flight on its ring lanes (the receipt's `ring_window_bytes`) |
| `LIBSIRCL_RING_ONLY` | `0` (default) or `1`, the same on every rank: `1` connects only each rank's immediate ring neighbors in `LIBSIRCL_CHAIN_ORDER` (1 or 2 lanes per neighbor, no ConnectX relay table, no diagonal queue pairs) and runs every collective over ring links (zero arena one-shot/two-shot/scatter ops); requires `LIBSIRCL_RING_WINDOW` 0 or unset, no relayed lanes (`LIBSIRCL_RELAYED_LANES`/`LIBSIRCL_FORWARD_WINDOWS`), and no conflicting `SIRCL_*_SCHEDULE` (must be unset or `ring`). `tools/site_routes.py --ring-only` prints the neighbor-only per-rank environment for a direct-cable cycle; the receipt's `ring_only` records it |
| `LIBSIRCL_RELAYED_LANES` | the lanes that cross relays: `<position>=<flag>[/<flag>],...` per lane, flag 1 for a relayed lane and 0 for a cable; a lane counts as relayed when this marks it or `LIBSIRCL_FORWARD_WINDOWS` gives it a window, so a relayed lane without a forward window keeps the cycle plan off and gets no unwindowed point-to-point channel. `tools/site_routes.py` prints it on every rank of a layout with relays |
| `LIBSIRCL_FORWARD_WINDOWS`, `SIRCL_FORWARD_CHUNK_BYTES` | forward windows of relayed lanes: `<position>=<bytes>[/<bytes>],...` per lane, 0 for a direct lane, and the chunk a windowed stripe posts in (default 32,768) |
| `LIBSIRCL_P2P_CHANNELS` | `off` (default) or `on`, the same on every rank: a communicator of three or more ranks created with `on` has point-to-point channels and carries `ncclSend` and `ncclRecv` between its ranks on them (above); without them such a call is refused |
| `SIRCL_P2P_SLOTS`, `SIRCL_P2P_SLOT_BYTES`, `SIRCL_P2P_BLOCKS`, `SIRCL_P2P_THREADS`, `SIRCL_P2P_UNROLL`, `SIRCL_P2P_CHUNK_BYTES` | the channels' geometry, SIRCL's names and defaults, agreed at setup: 8 slots (a power of two, 2-32) of 512 KiB (a multiple of 4096) per channel end, 4 blocks per launch (each taking every fourth item), 512 threads per block (a multiple of 32 from 64 to 512; SIRCL's kernels allow 1024), 4 packs per thread per pass, and a windowed stripe posted in chunks of 32,768 bytes |
| `LIBSIRCL_P2P_WINDOWS` | windows of this process's channel lanes through relays: `<position>=<bytes>[/<bytes>],...` per lane, 0 or a multiple of 16 holding 1 to 120 chunks; a lane counts as relayed when `LIBSIRCL_RELAYED_LANES` marks it or `LIBSIRCL_FORWARD_WINDOWS` gives it a window, and a pair with a relayed lane in either direction without one has no channel. `tools/site_routes.py` prints them from SIRCL's point-to-point budget: `--p2p-reserve session` (the default, SIRCL's rule) leaves the collective session's forward windows, and with `--ring-schedules` (the site runs the ring schedules) its ring windows, their room in every relay queue first; `--session-share F` (default 1) sizes the session against F of every queue's share, so the channels get the rest; `none` sizes the channels as the only relayed traffic. On ring:8 the session's forward windows at the default share leave no relayed pair a channel; windows are whole 32 KiB chunks, so any share below 1 (0.95 to 0.05 checked) takes at least one chunk from every relayed session lane (at 0.95: 64-128 KiB become 32-96 KiB) and gives all 40 relayed ordered pairs a channel, as does `--max-window 32768` (every session lane one chunk) |
| `SIRCL_P2P_PROGRESS_CPU` | read by the channels' progress thread, as in SIRCL: a CPU list that pins it; unset, it runs where `LIBSIRCL_CPU_POLICY` places the transport's progress thread |
| `LIBSIRCL_STREAM_ORDERED_ALLOC` | `auto` (default): staging uses stream-ordered allocation (`cuMemAllocAsync`) where the driver and device have it; `off` declines it (the communicator's own staging buffers; captured calls that need more are refused), the same on every rank, for comparisons and tests |
| `SIRCL_STARTUP_WAIT_S`, `SIRCL_SERVING_WAIT_S`, `LIBSIRCL_WAIT_REGIME` | flag-wait limits and the regime a communicator starts in (`startup`, default, or `serving`; every rank of a communicator must start in the same regime, or setup fails naming the variable); `sirclSetWaitRegime` switches it |
| `LIBSIRCL_FAIL_STOP` | `0` (default), `1` or `abort`, per process and the same on every rank of a communicator (setup fails naming the variable otherwise): with `1` or `abort` the process ends at the first asynchronous error (a flag wait that timed out, a failed progress thread, a failed point-to-point channel) of any communicator of two or more ranks. The error is found by a watcher thread that checks every such communicator every `LIBSIRCL_FAIL_STOP_POLL_MS`, or by the first library call that would report it to the caller (`ncclCommGetAsyncError`, a collective or point-to-point enqueue, `ncclCommFinalize`, `ncclCommDestroy`, `ncclCommAbort`), whichever comes first. The library writes a line to stderr (`libsircl: LIBSIRCL_FAIL_STOP: ending the process at <Unix time> (Unix time; CLOCK_MONOTONIC <seconds> s) on an asynchronous error of communicator <n> (rank <r> of <w>, found by <the watcher, a library call, or ncclCommDestroy or ncclCommAbort>): <error>`) and the communicator's receipt, then ends the process: `1` at once with exit status 70 (no atexit handlers, no core dump), `abort` by `abort()` (SIGABRT, after the system's core-dump handling). A caller that only checks the codes of enqueue calls keeps a failed collective's output at most for the wait limit plus one poll, and a caller that reads the error and tears the communicator down never returns from that call; a read of the output within one poll after its stream wait returns, without a library call, is not prevented. Receipts read the error without ending the process |
| `LIBSIRCL_FAIL_STOP_POLL_MS` | the fail-stop watcher's period, 1 to 3,600,000 ms (default 5); the tests set it long to show that the library calls alone end the process |
| `SIRCL_POST_ORDER`, `SIRCL_PROGRESS_CPU`, `SIRCL_FORWARD_PROOF` | read by the native progress thread, as in SIRCL; `SIRCL_PROGRESS_CPU` pins it to a CPU list |
| `LIBSIRCL_CPU_POLICY` | where the progress thread runs without `SIRCL_PROGRESS_CPU`: `performance` (default: on the fastest CPU class the creating thread may use, the Cortex-X925 cores of a GB10, found by `/proc/cpuinfo` part numbers or sysfs `cpu_capacity`) or `none` (where the scheduler puts it). The library never changes the affinity of the application's own threads; receipts name the progress thread's CPUs (`progress_cpus`) |
| `SIRCL_BOOTSTRAP_ADDR`, `SIRCL_BOOTSTRAP_IFNAME`, `NCCL_SOCKET_IFNAME` | the root's LAN address; a rank contacts a non-loopback root only when one is set. An interface list (at most 255 characters) takes NCCL's syntax: `prefix` and `=name` select, `^prefix` and `^=name` exclude; a list of exclusions only never selects a loopback interface |
| `SIRCL_BOOTSTRAP_TIMEOUT_MS`, `LIBSIRCL_SETUP_TIMEOUT_MS`, `LIBSIRCL_LANE_CHECK_MS` | rendezvous, setup-exchange and lane-check deadlines |
| `LIBSIRCL_RECEIPT`, `LIBSIRCL_RECEIPT_INTERVAL_S` | prefix of the receipt files, one per communicator (`<prefix>.rank<r>.<pid>.c<n>.json`, n the communicator's number in the process), written when the communicator forms, refreshed after calls at most every `LIBSIRCL_RECEIPT_INTERVAL_S` seconds (default 10; 0: only at creation and destroy) and at destroy, each replaced whole; `sirclGetReceipt` returns the same JSON in process |
| `LIBSIRCL_EMU_LANES`, `SIRCL_EMU_FABRIC`, `SIRCL_EMU_SEED`, `SIRCL_EMU_LATENCY_NS` | emulation transport |
| `LIBSIRCL_BOOTSTRAP_ONLY=1` | CPU-only test communicators (bootstrap and lifecycle; no collectives) |
| `LIBSIRCL_NCCL_API_VERSION` | the NCCL API level `ncclGetVersion` reports (default 22705) |
| `LIBSIRCL_SYSFS_INFINIBAND` | the sysfs directory of RDMA devices read for RoCE v2 GID resolution (default `/sys/class/infiniband`; a test hook) |

Pair default (the pair plan): a two-rank communicator without `SIRCL_LARGE_SCHEDULE` that is joined by
cables (no forward window toward the peer) or given a ring plan runs, with one block per link role:

- every all-reduce from 2 MiB as one ring op in pieces of 256 KiB;
- every all-gather from 1 MiB shards as one ring op, in pieces of 128 KiB below 2 MiB shards, 256 KiB from
  2 MiB and 512 KiB from 16 MiB;
- every float16, bfloat16 and float32 reduce-scatter sum from 4 MiB of input as ring ops (column tiles of
  `LIBSIRCL_LINK_TILE_BYTES`) in pieces of 256 KiB, 512 KiB from 64 MiB of input;
- every block that moves between the two ranks in one direction or both, from 1 MiB of whole packs, as one
  pair exchange: an all-to-all (the peer's block sent, the own block copied), a point-to-point exchange
  whose two directions carry equal bytes or one carries none (with a send to and a receive from the
rank itself of the same size beside it, the receive blocks adjacent in rank order, as torch's all-to-all
issues them, the own block is copied in the same kernel), a broadcast and a scatter (the root's own
  block copied in the same kernel), a gather (the other rank's shard sent to the root, the root's own
  copied), and a float16, bfloat16 or float32 ncclReduce sum (the other rank's values sent to the root,
  whose kernel adds them to its own as each piece lands). A pair exchange is the ring all-gather on the
  wire (the same items, op word and native proxy work) with the all-gather's pieces for a shard of that
  size; a direction that carries nothing posts its items as flags only (bit 24 of SIRCL's link op word)
  and the receiver discards them.

Smaller messages keep their earlier paths. A pair joined through relays
without a ring plan runs all-reduces from 8 MiB as one chain op. On two ranks the ring and the chain add
the same two values once, so every result's bits equal the pieces'. A variable set in the environment
keeps its value and takes precedence over the plan: `SIRCL_GATHER_SCHEDULE`, `SIRCL_RING_MIN_BYTES`,
`SIRCL_CHAIN_MIN_BYTES`, the link chunk variables (the piece of every op of that collective), the link
block variables (below) and `LIBSIRCL_RING_WINDOW`. RUNBOOK.md section 3.6 gives the measurement behind the
plan.

Cycle default (the cycle plan): a communicator of three or more ranks without `SIRCL_LARGE_SCHEDULE`,
given a ring plan (`LIBSIRCL_RING_WINDOW`), whose ring in chain order closes over cables only (no rank of a
ring edge reaches the other through relays, by every rank's `LIBSIRCL_FORWARD_WINDOWS`, exchanged with the
ranks' positions before the settings, so every rank decides alike) runs every all-reduce (message bytes), all-gather (output
bytes) and float16, bfloat16 and float32 reduce-scatter (input bytes) from 8 MiB as one ring op each, with
the ring's general geometry, and the pieces below (the chain minimums rise to 8 MiB). `tools/site_routes.py`'s
`ring:8` lines make the eight-Spark cycle such a communicator; `path:0-3`'s closing edge crosses relays and
keeps the pieces, and so does a split child whose ring closes through relays. Variables set in the
environment take precedence as for the pair plan; the receipt's `cycle_plan` says whether the plan applies.
The ring rounds to the dtype at every hop in ring order, so on more than two ranks its sums differ from the
pieces' rank-order sum in the last bit; both are exact for their schedule. STATUS.md ("the path of four ...
and the cycle of eight") gives the measurement behind the plan.

What the plan's settings reach: setting `SIRCL_LARGE_SCHEDULE` to any value, `ring` included, turns the
pair plan off, so its ring minima, pieces and blocks no longer apply and the schedule runs with the general
defaults (`SIRCL_RING_MIN_BYTES`, `SIRCL_LARGE_PIECE_BYTES`, 4 blocks per role); a measurement of the pair
plan leaves it unset. Every pair exchange, whatever its collective, takes its eligibility and its pieces from
the all-gather (the gather plan step, `LIBSIRCL_GATHER_LINK_BLOCKS` and the gather link chunk);
`LIBSIRCL_RING_REDUCE_PASSES` selects the ring all-reduce's relay, not the pair `ncclReduce` (its exchange
has a reduce kernel of its own). Link kernels run at most 512 threads per block, whatever `SIRCL_THREADS`
says. Reductions other than float16, bfloat16 and float32 sums (for example float32 max or avg) run as an
all-gather and the fold pack, so the link and pair settings do not reach them.

`tools/site_routes.py --layout <layout> --lanes <n>` prints every rank's route map, chain order, forward
windows and ring plan from SIRCL's route planner for a layout such as `path:0-3` or `ring:8`.

Extension API (`include/sircl.h`), exported by exact name: `sirclGetInfo`, `sirclSetWaitRegime`,
`sirclGetReceipt`, `sirclEpWorkspaceBytes`, `sirclEpDispatch`, `sirclEpCombine`.

## Sources, licences and boundaries

libsircl is licensed under the Apache License, Version 2.0 (`LICENSE`); `NOTICE` lists its components
and their terms, and every source or binary copy carries `LICENSE`, `NOTICE`, `vendor/NCCL-LICENSE.txt`,
`vendor/SIRCL-NOTICE` and `LICENSES/`.

- The interface follows NVIDIA NCCL's public header `src/nccl.h.in` at tag v2.32.3-1 (Apache-2.0;
  unmodified in `vendor/`, adapted with marked changes in `include/nccl.h`) and the NCCL user guide;
  no NCCL implementation source is used.
- The SIRCL implementation this library follows is SIRCL's package in this repository
  (`spark_transport/sircl`, `sparkring_sircl` 0.3.2); its tests run against that package
  (`SIRCL_PACKAGE`). `SOURCE_SNAPSHOT.json` records the SHA-256 of each of the 200 files of the SIRCL tree
  that the evidence in `STATUS.md` was taken against (captured 2026-10-08 06:00 UTC). A change the
  library needs inside SIRCL is a change to `spark_transport/sircl`.
- The RDMA transport contains code from rdma-core's `<infiniband/verbs.h>` inline functions, under the
  OpenIB.org BSD option (`LICENSES/rdma-core-verbs.txt`).
- The kernel packs a build compiles (`build/packs/*.fatbin`, embedded in the library) contain object code
  that nvcc generated from NVIDIA CUDA Toolkit headers; in a built library that object code is under
  NVIDIA's CUDA Toolkit End User License Agreement, not Apache-2.0 (`LICENSES/CUDA-NOTICE.txt`). The
  source holds no compiled pack.
- The MPI shim for nccl-tests (`tools/mpi-shim`) was written from nccl-tests v2.21.1's sources, read to
  list the MPI calls they make; nccl-tests is NVIDIA's BSD-3-Clause test program, not NCCL's
  implementation.

This repository is libsircl's source of record: the library is developed in `spark_transport/libsircl/`
of SparkRing, under the Apache License, Version 2.0, and its git history is its provenance. Status:
research-only as a serving transport (no serving A/B on Sparks has measured it); STATUS.md labels each
component.
