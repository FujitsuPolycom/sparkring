/* Engine collectives, call framing, health checks, and ring/chain/link/fold dispatch. */
#include "engine_internal.h"

static const plan_step pair_reduce_plan[] = {{0, 256u << 10, 1}};
static const plan_step pair_gather_plan[] = {{0, 128u << 10, 1}, {2u << 20, 256u << 10, 1}, {16u << 20, 512u << 10, 1}};
static const plan_step pair_scatter_plan[] = {{0, 256u << 10, 1}, {64u << 20, 512u << 10, 1}};
static const unsigned link_roles[SCCL_LINK_KINDS] = {4, 2, 2, 2, 3, 2};

/* -- collectives ----------------------------------------------------------------------------- */

static int kernel_dtype(ncclDataType_t datatype, size_t *size) {
  switch (datatype) {
    case ncclFloat32: *size = 4; return SCCL_DT_F32;
    case ncclFloat16: *size = 2; return SCCL_DT_F16;
    case ncclBfloat16: *size = 2; return SCCL_DT_BF16;
    default: return -1;
  }
}

static size_t nccl_type_size(ncclDataType_t datatype) {
  switch (datatype) {
    case ncclInt8: case ncclUint8: case ncclFloat8e4m3: case ncclFloat8e5m2: return 1;
    case ncclFloat16: case ncclBfloat16: return 2;
    case ncclInt32: case ncclUint32: case ncclFloat32: return 4;
    case ncclInt64: case ncclUint64: case ncclFloat64: return 8;
    default: return 0;
  }
}

static unsigned grid_blocks(uint64_t packs, unsigned threads, unsigned cap, unsigned per_thread) {
  uint64_t per_block = (uint64_t)threads * per_thread;
  uint64_t required = (packs + per_block - 1) / per_block;
  if (required < 1) required = 1;
  uint64_t grid = 1;
  while (grid < required) grid <<= 1;
  return grid < cap ? (unsigned)grid : cap;
}

static int grid_class(unsigned grid) {
  int c = 0;
  while ((1u << (c + 1)) <= grid) ++c;
  return c;
}

/* The flag-wait failure recorded in the command ring, as text; 0 when none. */
static int timed_out(const sccl_engine *e, char *message, size_t len) {
  uint32_t seq = __atomic_load_n(&e->ctrl[CTRL_ERROR_SEQ], __ATOMIC_ACQUIRE);
  if (!seq) return 0;
  int serving = __atomic_load_n(&e->serving, __ATOMIC_ACQUIRE);
  put_error(message, len,
            "rank %d: a flag wait for rank %u lane %u timed out at sequence %u (wait limit %.6g s, %s regime); "
            "the session is poisoned",
            e->rank, e->ctrl[CTRL_MISSING_PEER], e->ctrl[CTRL_MISSING_LANE], seq,
            (serving ? e->shared.serving_wait_us : e->shared.startup_wait_us) / 1e6,
            serving ? "serving" : "startup");
  return 1;
}


/* A failed native progress thread is reported ahead of a timed-out wait, and both when both hold: a progress
 * thread that stopped leaves the flags its peers and its own kernels wait for unwritten, so the timeout is
 * usually its consequence and never hides it. */
SCCL_INTERNAL ncclResult_t session_error(sccl_engine *e, char *message, size_t len) {
  if (!e || e->world == 1) return ncclSuccess;
  int failed = e->proxy && e->transport->failed(e->proxy);
  char waited[400] = {0};
  int timeout = timed_out(e, waited, sizeof waited);
  if (failed) {
    put_error(message, len, "rank %d: native progress thread failed: %s%s%s", e->rank, e->transport->error(e->proxy),
              timeout ? "; then " : "", timeout ? waited : "");
    if (!atomic_exchange(&e->link_dumped, 1)) dump_links(e, "the native progress thread failed", 0);
    return e->transport->stat(e->proxy, ROCE_STAT_ABORT_FROM) ? ncclRemoteError : ncclSystemError;
  }
  if (timeout) {
    put_error(message, len, "%s", waited);
    if (!atomic_exchange(&e->link_dumped, 1)) dump_links(e, "a wait of the session timed out", 0);
    return ncclRemoteError;
  }
  return p2p_health(e, message, len);
}

/* The asynchronous error as the caller learns of it (ncclCommGetAsyncError, the checks of enqueues and of
 * teardown): under fail-stop, a watched communicator's error ends the process instead (see "fail-stop"). */
ncclResult_t sccl_engine_async_error(sccl_engine *e, char *message, size_t len) {
  ncclResult_t result = session_error(e, message, len);
  if (result != ncclSuccess) fail_stop_observed(e, message);
  return result;
}

/* Bytes of every rank's data in one all-gather op, and of every rank's chunk in one all-to-all or
 * reduce-scatter op. Both depend only on agreed settings, so every rank splits a call into the same ops
 * whatever its buffers' alignment. */
static uint64_t gather_tile(const sccl_engine *e) {
  uint64_t tile = e->shared.large_piece < e->shared.slot_bytes ? e->shared.large_piece : e->shared.slot_bytes;
  return tile / PACK * PACK;
}
static uint64_t scatter_tile(const sccl_engine *e) { return gather_tile(e) / (uint64_t)e->world / PACK * PACK; }

/* Pre-multiply `count` elements of `datatype` from `in` into `out` by `premul`'s per-rank scalar. */
static ncclResult_t premul_into(sccl_engine *e, ncclDataType_t datatype, const sccl_premul_op *premul,
                                sccl_CUdeviceptr in, sccl_CUdeviceptr out, uint64_t count, sccl_CUstream stream,
                                char *err, size_t len) {
  enum { PREMUL_THREADS = 256, PREMUL_MAX_GRID = 4096 };
  if (!e->premul[datatype]) {
    put_error(err, len, "PreMulSum kernel for %s is not loaded", type_names[datatype]);
    return ncclInternalError;
  }
  uint64_t blocks = (count + PREMUL_THREADS - 1) / PREMUL_THREADS;
  unsigned grid = blocks < 1 ? 1u : blocks < PREMUL_MAX_GRID ? (unsigned)blocks : (unsigned)PREMUL_MAX_GRID;
  sccl_CUresult r = sccl_kp_launch_premul(e->premul[datatype], in, out, (int64_t)count, premul->scalar_bits,
                                          premul->scalar_ptr, premul->is_device, grid, PREMUL_THREADS, stream);
  if (r != SCCL_CUDA_SUCCESS) {
    put_error(err, len, "launching the %s premul: %s", type_names[datatype], sccl_cuda_result_text(r));
    return ncclUnhandledCudaError;
  }
  atomic_fetch_add_explicit(&e->premul_ops, 1, memory_order_relaxed);
  return ncclSuccess;
}

/* Fold the W rows of `count` elements at `rows` (`pitch` bytes apart) into `out`, through scratch[0]
 * when `out` is not aligned to the element. */
static ncclResult_t fold_into(sccl_engine *e, ncclDataType_t datatype, ncclRedOp_t op, int is_premul, size_t item,
                              sccl_CUdeviceptr rows, uint64_t pitch, sccl_CUdeviceptr out, uint64_t count,
                              sccl_CUstream stream, char *err, size_t len) {
  enum { FOLD_THREADS = 256, FOLD_MAX_GRID = 4096 };
  sccl_CUdeviceptr target = out % item ? e->scratch[0] : out;
  uint64_t blocks = (count + FOLD_THREADS - 1) / FOLD_THREADS;
  unsigned grid = blocks < 1 ? 1u : blocks < FOLD_MAX_GRID ? (unsigned)blocks : (unsigned)FOLD_MAX_GRID;
  sccl_CUresult r = sccl_kp_launch_fold(e->fold[datatype][op], rows, (int64_t)pitch, target, (int64_t)count,
                                        e->world, grid, FOLD_THREADS, stream);
  if (r != SCCL_CUDA_SUCCESS) {
    put_error(err, len, "launching the %s %s fold: %s", type_names[datatype], op_names[op], sccl_cuda_result_text(r));
    return ncclUnhandledCudaError;
  }
  if (!is_premul) atomic_fetch_add_explicit(&e->folds[datatype][op], 1, memory_order_relaxed);
  if (target != out && cuda_check(copy_async(e, out, target, count * item, stream), "copying to an unaligned output",
                                  err, len))
    return ncclUnhandledCudaError;
  return ncclSuccess;
}

/* One op of at most one slot: `nbytes` a positive multiple of 16, pointers 16-byte aligned. */
static ncclResult_t launch_op(sccl_engine *e, int dtype, sccl_CUdeviceptr src, sccl_CUdeviceptr dst,
                              uint64_t nbytes, sccl_CUstream stream, char *err, size_t len) {
  int algorithm = e->algorithm;
  if (algorithm == ALG_AUTO) algorithm = nbytes <= e->shared.oneshot_max ? SCCL_ALG_ONESHOT : SCCL_ALG_TWOSHOT;
  uint64_t packs = nbytes / PACK;
  unsigned cap = algorithm == SCCL_ALG_ONESHOT ? e->shared.blocks : e->shared.large_blocks;
  unsigned grid = grid_blocks(packs, e->shared.threads, cap, e->shared.packs_per_thread);
  int cls = grid_class(grid);
  sccl_allreduce_args a;
  memset(&a, 0, sizeof a);
  a.input = src;
  a.output = dst;
  a.size_packs = (int32_t)packs;
  a.nbytes = (int32_t)nbytes;
  a.recv_base = e->dev_base + e->recv_off;
  a.flag_base = e->dev_base + e->flag_off;
  a.send_base = e->dev_base + e->send_off;
  a.ctrl_base = e->dev_base + e->ctrl_off;
  a.slot_bytes = e->shared.slot_bytes;
  a.epoch = e->counters;
  a.stage_counter = e->counters + 4u * (unsigned)(1 + cls);
  a.tail_counter = e->counters + 4u * (unsigned)(1 + e->classes + cls);
  a.poison = e->counters + 4u * (unsigned)(1 + 2 * e->classes);
  a.phase_counter = e->counters + 4u * (unsigned)(2 + 2 * e->classes + cls);
  a.arrival = e->arrival;
  a.spin_limit = e->shared.spin_limit;
  a.rank = e->rank;
  a.lanes = e->lanes;
  a.one_block = (int32_t)e->shared.one_block;
  sccl_CUresult r = sccl_kp_launch_allreduce(e->fn[algorithm][dtype], algorithm, &a, grid, e->shared.threads, stream);
  if (r != SCCL_CUDA_SUCCESS) {
    put_error(err, len, "launching the %s all-reduce: %s", algorithm == SCCL_ALG_ONESHOT ? "one-shot" : "two-shot",
              sccl_cuda_result_text(r));
    return ncclUnhandledCudaError;
  }
  atomic_fetch_add_explicit(&e->ops[algorithm][dtype], 1, memory_order_relaxed);
  return ncclSuccess;
}

/* Threads per block of the link pack's kernels: the session's, at most SCCL_LINK_MAX_THREADS. */
static unsigned link_threads(const sccl_engine *e) {
  return e->shared.threads < SCCL_LINK_MAX_THREADS ? e->shared.threads : SCCL_LINK_MAX_THREADS;
}

/* The pair plan's step for a call of collective `coll` whose size key (all-reduce: message bytes; all-gather:
 * shard bytes; reduce-scatter: input bytes) is `key`. */
static const plan_step *pair_step(int coll, uint64_t key) {
  if (coll == COLL_BCAST) return NULL;
  const plan_step *plan = coll == COLL_REDUCE ? pair_reduce_plan : coll == COLL_GATHER ? pair_gather_plan
                                                                                       : pair_scatter_plan;
  size_t steps = coll == COLL_REDUCE   ? sizeof pair_reduce_plan / sizeof pair_reduce_plan[0]
                 : coll == COLL_GATHER ? sizeof pair_gather_plan / sizeof pair_gather_plan[0]
                                       : sizeof pair_scatter_plan / sizeof pair_scatter_plan[0];
  const plan_step *chosen = NULL;
  for (size_t i = 0; i < steps; ++i)
    if (key >= plan[i].from) chosen = &plan[i];
  return chosen;
}

/* The piece of one link op of collective `coll` for size key `key`: the configured piece
 * (SIRCL_*LINK_CHUNK_BYTES), else the pair plan's (within the link slot), else the session's. Agreed
 * settings and sizes only, so every rank cuts the same pieces. */
static uint32_t link_piece(const sccl_engine *e, int coll, uint64_t key) {
  const shared_settings *s = &e->shared;
  const plan_step *step = s->pair_plan && !s->chunk_set[coll] ? pair_step(coll, key) : NULL;
  if (!step) return s->link_chunk[coll];
  return step->piece <= s->link_slot_bytes ? step->piece : (uint32_t)(s->link_slot_bytes / PACK * PACK);
}

/* Blocks per role of one link op of collective `coll` for size key `key`: LIBSIRCL_<collective>_LINK_BLOCKS
 * (or SIRCL_<collective>_LINK_BLOCKS), else SIRCL_LINK_BLOCKS, else the pair plan's, else DEFAULT_LINK_BLOCKS
 * (the test hook LIBSIRCL_LINK_BLOCKS_CYCLE before all of them). */
static uint32_t link_blocks_for(sccl_engine *e, int coll, uint64_t key) {
  const shared_settings *s = &e->shared;
  if (e->blocks_cycle_n)
    return e->blocks_cycle[atomic_fetch_add_explicit(&e->blocks_cycle_next, 1, memory_order_relaxed) %
                           (uint64_t)e->blocks_cycle_n];
  if (s->coll_blocks[coll]) return s->coll_blocks[coll];
  if (s->blocks_set) return s->link_blocks;
  const plan_step *step = s->pair_plan ? pair_step(coll, key) : NULL;
  return step ? step->blocks : s->link_blocks;
}

/* One link collective op (kernels/sircl_links.cu): `chunk` bytes per rank's block or chunk, chunks `stride`
 * bytes apart, in pieces of `piece` bytes, `blocks` blocks per role; src and dst 16-byte aligned. */
static ncclResult_t launch_link_entry(sccl_engine *e, sccl_CUfunction fn, unsigned roles, const char *what,
                                      sccl_CUdeviceptr src, sccl_CUdeviceptr dst, sccl_CUdeviceptr scratch,
                                      uint64_t chunk, uint64_t stride, uint32_t piece, uint32_t blocks, int32_t flags,
                                      sccl_CUstream stream, char *err, size_t len) {
  if (!sccl_packs_fit(chunk) || !sccl_packs_fit(stride) || !sccl_packs_fit(piece)) {
    put_error(err, len, "%s: chunk %" PRIu64 " or stride %" PRIu64 " bytes: the pack count exceeds the kernel's int32 "
              "argument", what, chunk, stride);
    return ncclInvalidArgument;
  }
  sccl_link_args a;
  memset(&a, 0, sizeof a);
  a.input = src;
  a.output = dst;
  a.scratch = scratch;
  a.reserved = flags;
  a.chunk_packs = (int32_t)(chunk / PACK);
  a.stride_packs = (int32_t)(stride / PACK);
  a.piece_packs = (int32_t)(piece / PACK);
  a.stagger = (int32_t)e->shared.ring_stagger;
  a.gather_stagger = (int32_t)e->shared.ring_gather_stagger;
  a.world = e->world;
  a.index = e->chain_index;
  a.prev = e->chain_prev;
  a.next = e->chain_next;
  a.rank = e->rank;
  a.lanes = e->lanes;
  a.slots = (int32_t)e->shared.link_slots;
  a.blocks_per_role = (int32_t)blocks;
  a.link_base = e->dev_base + e->link_off;
  a.counters = e->link_counters;
  a.piece_counters = e->piece_counters;
  a.ctrl_base = e->dev_base + e->ctrl_off;
  a.poison = e->counters + 4u * (unsigned)(1 + 2 * e->classes);
  a.slot_bytes = e->shared.link_slot_bytes;
  a.spin_limit = e->shared.spin_limit;
  for (int i = 0; i < SCCL_LINK_MAX_WORLD; ++i) a.order[i] = e->shared.chain_order[i] < 0 ? 0 : e->shared.chain_order[i];
  sccl_CUresult r = sccl_kp_launch_link(fn, &a, roles * blocks, link_threads(e), stream);
  if (r != SCCL_CUDA_SUCCESS) {
    put_error(err, len, "launching the %s: %s", what, sccl_cuda_result_text(r));
    return ncclUnhandledCudaError;
  }
  if (blocks <= 64) atomic_fetch_add_explicit(&e->ops_by_blocks[blocks], 1, memory_order_relaxed);
  return ncclSuccess;
}

static ncclResult_t launch_link(sccl_engine *e, int kind, int dtype, sccl_CUdeviceptr src, sccl_CUdeviceptr dst,
                                uint64_t chunk, uint64_t stride, uint32_t piece, uint32_t blocks, sccl_CUstream stream,
                                char *err, size_t len) {
  ncclResult_t result = launch_link_entry(e, e->link_fn[kind][dtype], link_roles[kind], link_kind_names[kind], src,
                                          dst, e->link_scratch, chunk, stride, piece, blocks, 0, stream, err, len);
  if (result != ncclSuccess) return result;
  atomic_fetch_add_explicit(&e->link_ops[kind], 1, memory_order_relaxed);
  atomic_fetch_add_explicit(&e->link_bytes, chunk * (uint64_t)e->world, memory_order_relaxed);
  return ncclSuccess;
}

/* Whether a block of `chunk` bytes per rank goes as one pair exchange: two ranks, the exchange entry
 * loaded, and the block an all-gather shard that the ring all-gather would carry (whole packs, the ring
 * schedule from its minimum). Agreed settings and sizes only, so both ranks decide alike. */
static ncclResult_t exchange_staged(sccl_engine *e, sccl_CUdeviceptr sent, sccl_CUdeviceptr received, uint64_t chunk,
                                    int capturing, sccl_CUstream stream, char *err, size_t len);
static ncclResult_t exchange_root(sccl_engine *e, sccl_CUdeviceptr sent, sccl_CUdeviceptr own, sccl_CUdeviceptr dst,
                                  uint64_t chunk, int capturing, sccl_CUstream stream, char *err, size_t len);

/* One pair exchange op (sircl_ring_exchange): `chunk` bytes each way, in the all-gather plan's pieces and
 * blocks for a shard of that size. `input` goes to the peer (0: the slot goes out unchanged), the peer's
 * block lands at output + peer * stride (output 0, or EXCHANGE_DISCARD in `flags`: discarded), and
 * `local` (0: none) is copied to output + rank * stride by a role of its own. `reduce_dtype` >= 0 selects
 * the reduce-to-root form instead: output = the dtype rounding of `local` + the peer's block. Buffers
 * 16-byte aligned. */
enum { EXCHANGE_DISCARD = 1 };
SCCL_INTERNAL ncclResult_t launch_exchange(sccl_engine *e, sccl_CUdeviceptr input, sccl_CUdeviceptr output,
                                           sccl_CUdeviceptr local, uint64_t chunk, uint64_t stride, int32_t flags,
                                           int reduce_dtype, sccl_CUstream stream, char *err, size_t len) {
  sccl_CUfunction fn = reduce_dtype >= 0 ? e->exchange_reduce_fn[reduce_dtype] : e->exchange_fn;
  ncclResult_t result = launch_link_entry(e, fn, 3, reduce_dtype >= 0 ? "pair reduce exchange" : "pair exchange",
                                          input, output, local, chunk, stride, link_piece(e, COLL_GATHER, chunk),
                                          link_blocks_for(e, COLL_GATHER, chunk), flags, stream, err, len);
  if (result != ncclSuccess) return result;
  atomic_fetch_add_explicit(&e->exchange_ops, 1, memory_order_relaxed);
  atomic_fetch_add_explicit(&e->exchange_bytes, chunk, memory_order_relaxed);
  return ncclSuccess;
}


/* The schedule `schedule` as it runs for a collective of `nbytes` (COLL_*): ring runs as auto without the
 * ring or below its ring minimum (SIRCL's _schedule); the same on every rank for the same size. */
static uint32_t effective_schedule(const sccl_engine *e, uint32_t schedule, uint64_t nbytes, int collective) {
  if (schedule == SCHEDULE_RING && (!e->shared.ring_on || nbytes < e->shared.ring_mins[collective]))
    return SCHEDULE_AUTO;
  return schedule;
}

static int gather_link_kind(const sccl_engine *e, uint64_t shard);
SCCL_INTERNAL int pair_exchange_ok(const sccl_engine *e, uint64_t chunk) {
  return e->world == 2 && e->exchange_fn && gather_link_kind(e, chunk) == SCCL_RING_GATHER;
}

/* The link op an all-gather of `shard` bytes per rank runs as (SCCL_RING_GATHER, SCCL_LINK_GATHER), or -1:
 * every rank's shard a positive multiple of 16 bytes with an output below 2^31 bytes (SIRCL's gather shape);
 * then the ring schedule from its minimum, the chain schedule, or auto from the chain minimum. Decided from
 * agreed settings and sizes only. */
static int gather_link_kind(const sccl_engine *e, uint64_t shard) {
  uint64_t output = shard * (uint64_t)e->world;
  if (!e->link_on || shard == 0 || shard % PACK || output >= (1ull << 31)) return -1;
  uint32_t schedule = effective_schedule(e, e->shared.gather_schedule, output, COLL_GATHER);
  if (schedule == SCHEDULE_RING) return SCCL_RING_GATHER;
  if (schedule == SCHEDULE_PIECES) return -1;
  return schedule == SCHEDULE_CHAIN || output >= e->shared.chain_mins[COLL_GATHER] ? SCCL_LINK_GATHER : -1;
}

/* The link op a reduce-scatter of `chunk` bytes per rank runs as (SCCL_RING_SCATTER, SCCL_LINK_SCATTER), or
 * -1; chunks a multiple of 16 bytes. */
static int scatter_link_kind(const sccl_engine *e, uint64_t chunk) {
  uint64_t input = chunk * (uint64_t)e->world;
  /* The chunk is also the ops' stride, a pack count of the kernels' int32 arguments. */
  if (!e->link_on || chunk == 0 || chunk % PACK || !sccl_packs_fit(chunk)) return -1;
  uint32_t schedule = effective_schedule(e, e->shared.scatter_schedule, input, COLL_SCATTER);
  if (schedule == SCHEDULE_RING) return SCCL_RING_SCATTER;
  if (schedule == SCHEDULE_PIECES) return -1;
  return schedule == SCHEDULE_CHAIN || input >= e->shared.chain_mins[COLL_SCATTER] ? SCCL_LINK_SCATTER : -1;
}

/* The all-gather as one link op: unaligned buffers through the staging buffer (the shard, then the output). */
static ncclResult_t gather_link(sccl_engine *e, int kind, sccl_CUdeviceptr src, sccl_CUdeviceptr dst, uint64_t shard,
                                int capturing, sccl_CUstream stream, char *err, size_t len) {
  uint64_t output = shard * (uint64_t)e->world;
  uint32_t piece = link_piece(e, COLL_GATHER, shard), blocks = link_blocks_for(e, COLL_GATHER, shard);
  if (src % PACK == 0 && dst % PACK == 0)
    return launch_link(e, kind, 0, src, dst, shard, shard, piece, blocks, stream, err, len);
  sccl_CUdeviceptr stage;
  ncclResult_t result = stage_buffer(e, shard + output, capturing, stream, &stage, err, len);
  if (result != ncclSuccess) return result;
  if (cuda_check(copy_async(e, stage, src, shard, stream), "staging the shard", err, len))
    return ncclUnhandledCudaError;
  result = launch_link(e, kind, 0, stage, stage + shard, shard, shard, piece, blocks, stream, err, len);
  if (result == ncclSuccess &&
      cuda_check(copy_async(e, dst, stage + shard, output, stream), "returning the gathered shards", err, len))
    result = ncclUnhandledCudaError;
  return result;
}

/* The reduce-scatter as link ops over column tiles of every chunk (LIBSIRCL_LINK_TILE_BYTES); each
 * element's arithmetic does not depend on the tiles. Unaligned buffers, and an output inside the input (in
 * place), go through the staging buffer per tile. */
static ncclResult_t scatter_link(sccl_engine *e, int kind, int dtype, sccl_CUdeviceptr src, sccl_CUdeviceptr dst,
                                 uint64_t chunk, int capturing, sccl_CUstream stream, char *err, size_t len) {
  uint64_t input = chunk * (uint64_t)e->world, tile = e->shared.link_tile;
  uint32_t piece = link_piece(e, COLL_SCATTER, input), blocks = link_blocks_for(e, COLL_SCATTER, input);
  int direct = src % PACK == 0 && dst % PACK == 0 && (dst + chunk <= src || src + input <= dst);
  ncclResult_t result = ncclSuccess;
  sccl_CUdeviceptr stage = 0;
  if (!direct) {
    uint64_t width = chunk < tile ? chunk : tile;
    result = stage_buffer(e, width * (uint64_t)(e->world + 1), capturing, stream, &stage, err, len);
  }
  for (uint64_t column = 0; result == ncclSuccess && column < chunk; column += tile) {
    uint64_t width = chunk - column < tile ? chunk - column : tile;
    if (direct) {
      result = launch_link(e, kind, dtype, src + column, dst + column, width, chunk, piece, blocks, stream, err, len);
      continue;
    }
    /* Every rank's column of the tile, `width` bytes apart in the staging buffer, then the output. */
    for (int r = 0; result == ncclSuccess && r < e->world; ++r)
      if (cuda_check(copy_async(e, stage + (uint64_t)r * width, src + (uint64_t)r * chunk + column, width, stream),
                     "staging a chunk", err, len))
        result = ncclUnhandledCudaError;
    sccl_CUdeviceptr staged_out = stage + width * (uint64_t)e->world;
    if (result == ncclSuccess)
      result = launch_link(e, kind, dtype, stage, staged_out, width, width, piece, blocks, stream, err, len);
    if (result == ncclSuccess &&
        cuda_check(copy_async(e, dst + column, staged_out, width, stream), "returning the chunk", err, len))
      result = ncclUnhandledCudaError;
  }
  return result;
}

/* One chain or ring all-reduce op over `nbytes` (whole packs; for the ring W equal chunks): unaligned buffers
 * through the staging buffer. Both ops tolerate their input and output being one buffer. */
static ncclResult_t launch_chain(sccl_engine *e, int dtype, sccl_CUdeviceptr src, sccl_CUdeviceptr dst,
                                 uint64_t nbytes, sccl_CUstream stream, char *err, size_t len);
static ncclResult_t reduce_link(sccl_engine *e, int ring, int dtype, sccl_CUdeviceptr src, sccl_CUdeviceptr dst,
                                uint64_t nbytes, int capturing, sccl_CUstream stream, char *err, size_t len) {
  uint64_t chunk = nbytes / (uint64_t)e->world;
  sccl_CUdeviceptr in = src, out = dst;
  ncclResult_t result = ncclSuccess;
  /* A zero dst (ncclReduce off the root) or unaligned buffers: the op runs in place in the staging buffer
   * (a zero dst's result stays there, unread). */
  if (!dst || src % PACK || dst % PACK) {
    result = stage_buffer(e, nbytes, capturing, stream, &in, err, len);
    if (result != ncclSuccess) return result;
    out = in;
    if (cuda_check(copy_async(e, in, src, nbytes, stream), "staging the message", err, len))
      return ncclUnhandledCudaError;
  }
  result = ring ? launch_link(e, SCCL_RING_REDUCE, dtype, in, out, chunk, chunk, link_piece(e, COLL_REDUCE, nbytes),
                              link_blocks_for(e, COLL_REDUCE, nbytes), stream, err, len)
                : launch_chain(e, dtype, in, out, nbytes, stream, err, len);
  if (result == ncclSuccess && dst && out != dst &&
      cuda_check(copy_async(e, dst, out, nbytes, stream), "returning the message", err, len))
    result = ncclUnhandledCudaError;
  return result;
}

/* One chain op over `nbytes` (a positive multiple of 16) from src to dst, both 16-byte aligned. */
static ncclResult_t launch_chain(sccl_engine *e, int dtype, sccl_CUdeviceptr src, sccl_CUdeviceptr dst,
                                 uint64_t nbytes, sccl_CUstream stream, char *err, size_t len) {
  if (!sccl_packs_fit(nbytes)) {
    put_error(err, len, "chain op of %" PRIu64 " bytes: its pack count exceeds the kernel's int32 argument", nbytes);
    return ncclInvalidArgument;
  }
  int32_t packs = (int32_t)(nbytes / PACK);
  sccl_chain_args a;
  memset(&a, 0, sizeof a);
  a.input = src;
  a.output = dst;
  a.a_packs = packs / 2;
  a.b_packs = packs - packs / 2;
  a.chunk_packs = (int32_t)(e->shared.chain_chunk / PACK);
  a.chain_base = e->dev_base + e->chain_off;
  a.counters = e->chain_counters;
  a.ctrl_base = e->dev_base + e->ctrl_off;
  a.poison = e->counters + 4u * (unsigned)(1 + 2 * e->classes);
  a.spin_limit = e->shared.spin_limit;
  a.world = e->world;
  a.index = e->chain_index;
  a.prev = e->chain_prev;
  a.next = e->chain_next;
  a.rank = e->rank;
  a.lanes = e->lanes;
  a.slots = (int32_t)e->shared.chain_slots;
  a.blocks_per_role = (int32_t)e->shared.chain_blocks;
  a.slot_bytes = e->shared.chain_slot_bytes;
  sccl_CUresult r = sccl_kp_launch_chain(e->chain_fn[dtype], &a, 4u * e->shared.chain_blocks, link_threads(e),
                                         stream);
  if (r != SCCL_CUDA_SUCCESS) {
    put_error(err, len, "launching the chain all-reduce: %s", sccl_cuda_result_text(r));
    return ncclUnhandledCudaError;
  }
  atomic_fetch_add_explicit(&e->chain_ops[dtype], 1, memory_order_relaxed);
  atomic_fetch_add_explicit(&e->chain_bytes, nbytes, memory_order_relaxed);
  return ncclSuccess;
}

/* One piece: stage unaligned pointers through scratch; a zero `dst` discards the result. */
static ncclResult_t launch_piece(sccl_engine *e, int dtype, sccl_CUdeviceptr src, sccl_CUdeviceptr dst,
                                 uint64_t nbytes, sccl_CUstream stream, char *err, size_t len) {
  sccl_CUdeviceptr kin = src, kout = dst;
  if (src % PACK) {
    atomic_fetch_add_explicit(&e->staged_unaligned, 1, memory_order_relaxed);
    if (cuda_check(copy_async(e, e->scratch[0], src, nbytes, stream), "staging an unaligned input", err, len))
      return ncclUnhandledCudaError;
    kin = e->scratch[0];
  }
  if (!dst || dst % PACK) kout = e->scratch[1];
  ncclResult_t result = launch_op(e, dtype, kin, kout, nbytes, stream, err, len);
  if (result == ncclSuccess && dst && kout != dst &&
      cuda_check(copy_async(e, dst, kout, nbytes, stream), "copying to an unaligned output", err, len))
    return ncclUnhandledCudaError;
  return result;
}


/* Lock the communicator, make its context current, read the stream's capture state and order the
 * call: outside a capture, a launch on another stream than the previous one waits for everything
 * queued on that stream; inside a capture, every collective of one capture uses one stream. */
SCCL_INTERNAL ncclResult_t begin_call(sccl_engine *e, const char *what, sccl_CUstream stream, call_state *call, char *err,
                               size_t len) {
  call->pushed = call->capturing = 0;
  pthread_mutex_lock(&e->lock);
  if (e->closing) {
    put_error(err, len, "%s: communicator is closing", what);
    pthread_mutex_unlock(&e->lock);
    return ncclInvalidUsage;
  }
  if (__atomic_load_n(&e->suspended, __ATOMIC_ACQUIRE)) {
    put_error(err, len, "%s: communicator is suspended; call ncclCommResume first", what);
    pthread_mutex_unlock(&e->lock);
    return ncclInvalidUsage;
  }
  sccl_CUcontext current = NULL;
  if (cu->CtxGetCurrent(&current) != SCCL_CUDA_SUCCESS || current != e->ctx) {
    if (cuda_check(cu->CtxPushCurrent(e->ctx), "making the communicator's context current", err, len)) {
      pthread_mutex_unlock(&e->lock);
      return ncclUnhandledCudaError;
    }
    call->pushed = 1;
  }
  int status = SCCL_CU_STREAM_CAPTURE_STATUS_NONE;
  unsigned long long capture = 0;
  ncclResult_t result = ncclSuccess;
  if (cuda_check(cu->StreamGetCaptureInfo(stream, &status, &capture), "querying the stream's capture state", err,
                 len)) {
    result = ncclUnhandledCudaError;
  } else if (status == SCCL_CU_STREAM_CAPTURE_STATUS_INVALIDATED) {
    __atomic_store_n(&e->ever_captured, 1, __ATOMIC_RELEASE);
    put_error(err, len, "%s: the stream's capture is invalidated", what);
    result = ncclInvalidUsage;
  } else if (status == SCCL_CU_STREAM_CAPTURE_STATUS_ACTIVE) {
    __atomic_store_n(&e->ever_captured, 1, __ATOMIC_RELEASE);
    call->capturing = 1;
    if (capture != e->capture_id) {
      e->capture_id = capture;
      e->capture_stream = stream;
    } else if (stream != e->capture_stream) {
      atomic_fetch_add_explicit(&e->refused_capture, 1, memory_order_relaxed);
      put_error(err, len, "%s: the collectives of one CUDA graph capture must use one stream", what);
      result = ncclInvalidUsage;
    }
  } else if (e->world > 1) {
    if (e->have_last && stream != e->last_stream &&
        (cuda_check(cu->EventRecord(e->order_event, e->last_stream), "recording the order event", err, len) ||
         cuda_check(cu->StreamWaitEvent(stream, e->order_event, 0), "ordering the stream", err, len)))
      result = ncclUnhandledCudaError;
    e->have_last = result == ncclSuccess;
    if (e->have_last) e->last_stream = stream;
  }
  if (result != ncclSuccess) {
    sccl_CUcontext popped;
    if (call->pushed) cu->CtxPopCurrent(&popped);
    pthread_mutex_unlock(&e->lock);
  }
  return result;
}

/* End a call begun by begin_call: the call's graph staging allocation is freed on the capturing stream
 * (a free node after the call's ops), the receipt refreshed, the context restored and the communicator
 * unlocked. Returns `result`, or the free's failure. */

SCCL_INTERNAL ncclResult_t end_call(sccl_engine *e, call_state *call, ncclResult_t result, char *err, size_t len) {
  if (e->call_stage) {
    sccl_CUresult freed = cu->MemFreeAsync(e->call_stage, e->call_stage_stream);
    e->call_stage = 0;
    if (freed != SCCL_CUDA_SUCCESS && result == ncclSuccess) {
      put_error(err, len, "freeing a graph staging allocation: %s", sccl_cuda_result_text(freed));
      result = ncclUnhandledCudaError;
    }
  }
  refresh_receipt(e);
  sccl_CUcontext popped;
  if (call->pushed) cu->CtxPopCurrent(&popped);
  pthread_mutex_unlock(&e->lock);
  return result;
}

static ncclResult_t check_args(sccl_engine *e, const char *what, const void *sendbuff, void *recvbuff, size_t count,
                               size_t item, char *err, size_t len) {
  if (count > SIZE_MAX / item / (size_t)e->world) {
    put_error(err, len, "%s: count overflows", what);
    return ncclInvalidArgument;
  }
  if (!sendbuff || !recvbuff) {
    put_error(err, len, "%s: NULL buffer", what);
    return ncclInvalidArgument;
  }
  char message[400];
  ncclResult_t health = sccl_engine_async_error(e, message, sizeof message);
  if (health != ncclSuccess) put_error(err, len, "%s", message);
  return health;
}

/* One all-gather tile: `piece` bytes (a multiple of 16) of every rank's shard, starting at column `column`
 * of shards that sit `shard_stride` bytes apart in the output. */
static ncclResult_t launch_gather(sccl_engine *e, sccl_CUdeviceptr src, sccl_CUdeviceptr dst, uint64_t piece,
                                  uint64_t shard_stride, unsigned cap, sccl_CUstream stream, char *err, size_t len) {
  uint64_t packs = piece / PACK;
  unsigned grid = grid_blocks(packs, e->shared.threads, cap, e->shared.packs_per_thread);
  int cls = grid_class(grid);
  sccl_allgather_args a;
  memset(&a, 0, sizeof a);
  a.input = src;
  a.output = dst;
  a.shard_packs = (int32_t)packs;
  a.nbytes = (int32_t)piece;
  a.tile_cols = (int32_t)packs;
  a.in_row_stride = (int64_t)packs;
  a.out_row_stride = (int64_t)(shard_stride / PACK) * e->world;
  a.out_src_stride = (int64_t)(shard_stride / PACK);
  a.recv_base = e->dev_base + e->recv_off;
  a.flag_base = e->dev_base + e->flag_off;
  a.send_base = e->dev_base + e->send_off;
  a.ctrl_base = e->dev_base + e->ctrl_off;
  a.slot_bytes = e->shared.slot_bytes;
  a.epoch = e->counters;
  a.stage_counter = e->counters + 4u * (unsigned)(1 + cls);
  a.tail_counter = e->counters + 4u * (unsigned)(1 + e->classes + cls);
  a.poison = e->counters + 4u * (unsigned)(1 + 2 * e->classes);
  a.arrival = e->arrival;
  a.spin_limit = e->shared.spin_limit;
  a.rank = e->rank;
  a.lanes = e->lanes;
  a.one_block = (int32_t)e->shared.one_block;
  sccl_CUresult r = sccl_kp_launch_allgather(e->fn[SCCL_K_ALLGATHER][0], &a, grid, e->shared.threads, stream);
  if (r != SCCL_CUDA_SUCCESS) {
    put_error(err, len, "launching the all-gather: %s", sccl_cuda_result_text(r));
    return ncclUnhandledCudaError;
  }
  atomic_fetch_add_explicit(&e->gather_ops, 1, memory_order_relaxed);
  return ncclSuccess;
}

static int overlaps(sccl_CUdeviceptr a, sccl_CUdeviceptr b, uint64_t bytes) { return a < b + bytes && b < a + bytes; }

/* One ring all-gather of `padded` bytes per rank (a positive multiple of 16, at most slot_bytes) from
 * 16-byte-aligned `in` into 16-byte-aligned `out` (rank r at out + r * padded), using only ring links. */
static ncclResult_t ring_gather_padded(sccl_engine *e, sccl_CUdeviceptr in, sccl_CUdeviceptr out, uint64_t padded,
                                       sccl_CUstream stream, char *err, size_t len) {
  return launch_link(e, SCCL_RING_GATHER, 0, in, out, padded, padded, link_piece(e, COLL_GATHER, padded),
                     link_blocks_for(e, COLL_GATHER, padded), stream, err, len);
}

ncclResult_t sccl_engine_allgather(sccl_engine *e, const void *sendbuff, void *recvbuff, size_t count,
                                   ncclDataType_t datatype, cudaStream_t stream_handle, char *err, size_t len) {
  size_t item = nccl_type_size(datatype);
  if (!item) {
    put_error(err, len, "ncclAllGather: invalid datatype %d", (int)datatype);
    return ncclInvalidArgument;
  }
  if (count == 0) return ncclSuccess;
  ncclResult_t result = check_args(e, "ncclAllGather", sendbuff, recvbuff, count, item, err, len);
  if (result != ncclSuccess) return result;
  sccl_CUstream stream = (sccl_CUstream)stream_handle;
  uint64_t shard = (uint64_t)count * item;
  sccl_CUdeviceptr src = (sccl_CUdeviceptr)(uintptr_t)sendbuff, dst = (sccl_CUdeviceptr)(uintptr_t)recvbuff;
  call_state call;
  result = begin_call(e, "ncclAllGather", stream, &call, err, len);
  if (result != ncclSuccess) return result;
  int link = e->world > 1 ? gather_link_kind(e, shard) : -1;
  if (e->world == 1) {
    if (src != dst && cuda_check(copy_async(e, dst, src, shard, stream), "one-rank all-gather copy", err, len))
      result = ncclUnhandledCudaError;
  } else if (link >= 0) {
    result = gather_link(e, link, src, dst, shard, call.capturing, stream, err, len);
  } else {
    /* Tiles of at most one slot of every rank's shard. A tile that is not whole 16-byte packs, or not
     * aligned, travels from scratch[0] padded to 16 bytes; an output that cannot take whole packs at
     * every shard's place receives the gathered rows in scratch[1], copied to their places. */
    uint64_t tile = gather_tile(e);
    unsigned cap = shard <= tile ? e->shared.blocks : e->shared.large_blocks;
    int direct_out = !e->shared.ring_only && dst % PACK == 0 && shard % PACK == 0;
    if (!direct_out || src % PACK) atomic_fetch_add_explicit(&e->gather_padded, 1, memory_order_relaxed);
    for (uint64_t column = 0; result == ncclSuccess && column < shard; column += tile) {
      uint64_t piece = shard - column < tile ? shard - column : tile;
      uint64_t padded = (piece + PACK - 1) / PACK * PACK;
      sccl_CUdeviceptr in = src + column;
      if (in % PACK || piece % PACK) {
        if (cuda_check(copy_async(e, e->scratch[0], in, piece, stream), "staging the shard", err, len)) {
          result = ncclUnhandledCudaError;
          break;
        }
        in = e->scratch[0];
      }
      if (direct_out) {
        result = launch_gather(e, in, dst + column, piece, shard, cap, stream, err, len);
        continue;
      }
      result = e->shared.ring_only ? ring_gather_padded(e, in, e->scratch[1], padded, stream, err, len)
                                   : launch_gather(e, in, e->scratch[1], padded, padded, cap, stream, err, len);
      for (int r = 0; result == ncclSuccess && r < e->world; ++r)
        if (cuda_check(copy_async(e, dst + (uint64_t)r * shard + column, e->scratch[1] + (uint64_t)r * padded, piece,
                                  stream),
                       "placing a gathered shard", err, len))
          result = ncclUnhandledCudaError;
    }
  }
  if (result == ncclSuccess) {
    atomic_fetch_add_explicit(&e->gather_calls, 1, memory_order_relaxed);
    if (call.capturing) atomic_fetch_add_explicit(&e->captured_calls, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&e->gather_bytes, shard * (uint64_t)e->world, memory_order_relaxed);
  }
  return end_call(e, &call, result, err, len);
}

/* One scatter op over `piece` bytes (a multiple of 16) of every rank's chunk, input chunks `src_stride` bytes
 * apart: the reduce-scatter kernel of a dtype reduces the own chunk into `dst`; the all-to-all kernel places
 * the chunk from rank s at `dst` + s * `dst_stride`. */
static ncclResult_t launch_scatter(sccl_engine *e, sccl_CUfunction fn, _Atomic uint64_t *counter, sccl_CUdeviceptr src,
                                   sccl_CUdeviceptr dst, uint64_t piece, uint64_t src_stride, uint64_t dst_stride,
                                   sccl_CUstream stream, char *err, size_t len) {
  uint64_t packs = piece / PACK * (uint64_t)e->world;
  unsigned grid = grid_blocks(packs, e->shared.threads, e->shared.large_blocks, e->shared.packs_per_thread);
  int cls = grid_class(grid);
  sccl_scatter_args a;
  memset(&a, 0, sizeof a);
  a.input = src;
  a.output = dst;
  a.size_packs = (int32_t)packs;
  a.nbytes = (int32_t)(packs * PACK);
  a.chunk_packs = (int32_t)(piece / PACK);
  a.src_stride = (int64_t)src_stride;
  a.dst_stride = (int64_t)dst_stride;
  a.recv_base = e->dev_base + e->recv_off;
  a.flag_base = e->dev_base + e->flag_off;
  a.send_base = e->dev_base + e->send_off;
  a.ctrl_base = e->dev_base + e->ctrl_off;
  a.slot_bytes = e->shared.slot_bytes;
  a.epoch = e->counters;
  a.stage_counter = e->counters + 4u * (unsigned)(1 + cls);
  a.tail_counter = e->counters + 4u * (unsigned)(1 + e->classes + cls);
  a.poison = e->counters + 4u * (unsigned)(1 + 2 * e->classes);
  a.spin_limit = e->shared.spin_limit;
  a.rank = e->rank;
  a.lanes = e->lanes;
  sccl_CUresult r = sccl_kp_launch_scatter(fn, &a, grid, e->shared.threads, stream);
  if (r != SCCL_CUDA_SUCCESS) {
    put_error(err, len, "launching a scatter op: %s", sccl_cuda_result_text(r));
    return ncclUnhandledCudaError;
  }
  atomic_fetch_add_explicit(counter, 1, memory_order_relaxed);
  return ncclSuccess;
}

/* Stage the `piece` bytes at column `column` of each of the W chunks (`chunk` bytes apart from `src`) into
 * scratch[0] at a pitch of `padded` bytes. */
static ncclResult_t stage_chunks(sccl_engine *e, sccl_CUdeviceptr src, uint64_t chunk, uint64_t column, uint64_t piece,
                                 uint64_t padded, sccl_CUstream stream, char *err, size_t len) {
  for (int r = 0; r < e->world; ++r)
    if (cuda_check(copy_async(e, e->scratch[0] + (uint64_t)r * padded, src + (uint64_t)r * chunk + column, piece,
                              stream),
                   "staging a chunk", err, len))
      return ncclUnhandledCudaError;
  return ncclSuccess;
}

/* The generic reduce-scatter: tiles of every rank's chunks exchanged by the all-to-all kernel (or ring
 * all-gathers per target chunk when LIBSIRCL_RING_ONLY=1) into the rows of scratch[1], then folded in rank
 * order into `dst`. When `premul` is set, each rank pre-multiplies its own input tile into scratch[0] before
 * the exchange, then folds with ncclSum. */
static ncclResult_t fold_scatter(sccl_engine *e, ncclDataType_t datatype, ncclRedOp_t op, const sccl_premul_op *premul,
                                 size_t item, sccl_CUdeviceptr src, sccl_CUdeviceptr dst, uint64_t chunk,
                                 int capturing, sccl_CUstream stream, char *err, size_t len) {
  ncclRedOp_t fold_op = premul ? ncclSum : op;
  if (e->shared.ring_only) {
    ncclResult_t result = ncclSuccess;
    sccl_CUdeviceptr in_src = src;
    uint64_t total = chunk * (uint64_t)e->world;
    if (overlaps(src, dst, total)) {
      result = stage_buffer(e, total, capturing, stream, &in_src, err, len);
      if (result == ncclSuccess &&
          cuda_check(copy_async(e, in_src, src, total, stream), "staging the input", err, len))
        result = ncclUnhandledCudaError;
    }
    uint64_t tile = gather_tile(e);
    for (uint64_t column = 0; result == ncclSuccess && column < chunk; column += tile) {
      uint64_t piece = chunk - column < tile ? chunk - column : tile;
      uint64_t padded = (piece + PACK - 1) / PACK * PACK;
      for (int target = 0; result == ncclSuccess && target < e->world; ++target) {
        sccl_CUdeviceptr in = in_src + (uint64_t)target * chunk + column;
        if (premul) {
          result = premul_into(e, datatype, premul, in, e->scratch[0], piece / item, stream, err, len);
          if (result != ncclSuccess) break;
          in = e->scratch[0];
        } else if (in % PACK || piece % PACK) {
          if (cuda_check(copy_async(e, e->scratch[0], in, piece, stream), "staging a chunk", err, len)) {
            result = ncclUnhandledCudaError;
            break;
          }
          in = e->scratch[0];
        }
        result = ring_gather_padded(e, in, e->scratch[1], padded, stream, err, len);
        if (result == ncclSuccess && target == e->rank)
          result = fold_into(e, datatype, fold_op, premul != NULL, item, e->scratch[1], padded, dst + column,
                             piece / item, stream, err, len);
      }
    }
    return result;
  }
  uint64_t tile = scatter_tile(e);
  int direct_in = !premul && src % PACK == 0 && chunk % PACK == 0;
  ncclResult_t result = ncclSuccess;
  for (uint64_t column = 0; result == ncclSuccess && column < chunk; column += tile) {
    uint64_t piece = chunk - column < tile ? chunk - column : tile;
    uint64_t padded = (piece + PACK - 1) / PACK * PACK;
    sccl_CUdeviceptr in = src + column;
    uint64_t stride = chunk;
    if (premul) {
      for (int r = 0; result == ncclSuccess && r < e->world; ++r)
        result = premul_into(e, datatype, premul, src + (uint64_t)r * chunk + column,
                             e->scratch[0] + (uint64_t)r * padded, piece / item, stream, err, len);
      in = e->scratch[0];
      stride = padded;
    } else if (!direct_in) {
      result = stage_chunks(e, src, chunk, column, piece, padded, stream, err, len);
      in = e->scratch[0];
      stride = padded;
    }
    if (result == ncclSuccess)
      result = launch_scatter(e, e->fn[SCCL_K_ALLTOALL][0], &e->scatter_ops, in, e->scratch[1], padded, stride,
                              padded, stream, err, len);
    if (result == ncclSuccess)
      result = fold_into(e, datatype, fold_op, premul != NULL, item, e->scratch[1], padded, dst + column,
                         piece / item, stream, err, len);
  }
  return result;
}

/* The generic all-reduce: tiles of every rank's bytes all-gathered into the rows of scratch[1], then folded
 * in rank order into `dst` (a zero `dst` discards). When `premul` is set, each rank pre-multiplies its own
 * input tile into scratch[0] before the all-gather, then folds with ncclSum. */
static ncclResult_t fold_reduce(sccl_engine *e, ncclDataType_t datatype, ncclRedOp_t op, const sccl_premul_op *premul,
                                size_t item, sccl_CUdeviceptr src, sccl_CUdeviceptr dst, uint64_t nbytes,
                                sccl_CUstream stream, char *err, size_t len) {
  ncclRedOp_t fold_op = premul ? ncclSum : op;
  uint64_t tile = gather_tile(e);
  unsigned cap = nbytes <= tile ? e->shared.blocks : e->shared.large_blocks;
  ncclResult_t result = ncclSuccess;
  for (uint64_t column = 0; result == ncclSuccess && column < nbytes; column += tile) {
    uint64_t piece = nbytes - column < tile ? nbytes - column : tile;
    uint64_t padded = (piece + PACK - 1) / PACK * PACK;
    sccl_CUdeviceptr in = src + column;
    if (premul) {
      result = premul_into(e, datatype, premul, in, e->scratch[0], piece / item, stream, err, len);
      if (result != ncclSuccess) break;
      in = e->scratch[0];
    } else if (in % PACK || piece % PACK) {
      if (cuda_check(copy_async(e, e->scratch[0], in, piece, stream), "staging the input", err, len))
        return ncclUnhandledCudaError;
      in = e->scratch[0];
    }
    result = e->shared.ring_only ? ring_gather_padded(e, in, e->scratch[1], padded, stream, err, len)
                                 : launch_gather(e, in, e->scratch[1], padded, padded, cap, stream, err, len);
    if (result == ncclSuccess && dst)
      result = fold_into(e, datatype, fold_op, premul != NULL, item, e->scratch[1], padded, dst + column,
                         piece / item, stream, err, len);
  }
  return result;
}

/* The reduction a call names: the transport kernels' own (float16, bfloat16, float32 sum) or the fold
 * pack's (including PreMulSum). Returns the transport dtype, SCCL_FOLD_PATH for the fold, or -1 with an
 * error for an invalid op or datatype mismatch. */
enum { SCCL_FOLD_PATH = 100 };
static int reduction_path(sccl_engine *e, const char *what, ncclDataType_t datatype, ncclRedOp_t op,
                          const sccl_premul_op *premul, size_t *item, char *err, size_t len) {
  *item = nccl_type_size(datatype);
  if (!*item) {
    put_error(err, len, "%s: invalid datatype %d", what, (int)datatype);
    return -1;
  }
  if (premul) {
    if (premul->datatype != datatype) {
      atomic_fetch_add_explicit(&e->refused_op, 1, memory_order_relaxed);
      put_error(err, len, "%s: PreMulSum op datatype %d does not match collective datatype %d", what,
                (int)premul->datatype, (int)datatype);
      return -1;
    }
    return SCCL_FOLD_PATH;
  }
  if ((int)op < 0 || (int)op >= SCCL_FOLD_OPS) {
    atomic_fetch_add_explicit(&e->refused_op, 1, memory_order_relaxed);
    put_error(err, len, "%s: reduction op %d is not a valid built-in or PreMulSum op", what, (int)op);
    return -1;
  }
  size_t size = 0;
  int dtype = kernel_dtype(datatype, &size);
  return dtype >= 0 && op == ncclSum ? dtype : SCCL_FOLD_PATH;
}

ncclResult_t sccl_engine_reducescatter(sccl_engine *e, const void *sendbuff, void *recvbuff, size_t count,
                                       ncclDataType_t datatype, ncclRedOp_t op, const sccl_premul_op *premul,
                                       cudaStream_t stream_handle, char *err, size_t len) {
  size_t item = 0;
  int dtype = reduction_path(e, "ncclReduceScatter", datatype, op, premul, &item, err, len);
  if (dtype < 0) return ncclInvalidArgument;
  if (count == 0) return ncclSuccess;
  ncclResult_t result = check_args(e, "ncclReduceScatter", sendbuff, recvbuff, count, item, err, len);
  if (result != ncclSuccess) return result;
  sccl_CUstream stream = (sccl_CUstream)stream_handle;
  uint64_t chunk = (uint64_t)count * item;
  sccl_CUdeviceptr src = (sccl_CUdeviceptr)(uintptr_t)sendbuff, dst = (sccl_CUdeviceptr)(uintptr_t)recvbuff;
  call_state call;
  result = begin_call(e, "ncclReduceScatter", stream, &call, err, len);
  if (result != ncclSuccess) return result;
  /* An op carries the same byte range of every chunk; its W pieces fit one slot and the large-message piece. */
  uint64_t op_bytes = e->shared.large_piece < e->shared.slot_bytes ? e->shared.large_piece : e->shared.slot_bytes;
  uint64_t tile = op_bytes / (uint64_t)e->world / PACK * PACK;
  if (e->world == 1) {
    if (premul) {
      result = premul_into(e, datatype, premul, src, dst, count, stream, err, len);
    } else if (src != dst && cuda_check(copy_async(e, dst, src, chunk, stream), "one-rank reduce-scatter copy", err,
                                        len)) {
      result = ncclUnhandledCudaError;
    }
  } else if (dtype == SCCL_FOLD_PATH) {
    result = fold_scatter(e, datatype, op, premul, item, src, dst, chunk, call.capturing, stream, err, len);
  } else if (scatter_link_kind(e, chunk) >= 0) {
    result = scatter_link(e, scatter_link_kind(e, chunk), dtype, src, dst, chunk, call.capturing, stream, err, len);
  } else if (e->shared.ring_only) {
    result = fold_scatter(e, datatype, op, premul, item, src, dst, chunk, call.capturing, stream, err, len);
  } else if (chunk % PACK == 0 && src % PACK == 0 && dst % PACK == 0) {
    for (uint64_t column = 0; result == ncclSuccess && column < chunk; column += tile) {
      uint64_t piece = chunk - column < tile ? chunk - column : tile;
      result = launch_scatter(e, e->fn[SCCL_K_SCATTER][dtype], &e->scatter_ops, src + column, dst + column, piece,
                              chunk, piece, stream, err, len);
    }
  } else {
    /* Padded: every rank's slice of the tile is staged in scratch at a 16-byte pitch; the reduced own
     * slice is copied back. */
    atomic_fetch_add_explicit(&e->scatter_padded, 1, memory_order_relaxed);
    for (uint64_t column = 0; result == ncclSuccess && column < chunk; column += tile) {
      uint64_t piece = chunk - column < tile ? chunk - column : tile;
      uint64_t padded = (piece + PACK - 1) / PACK * PACK;
      result = stage_chunks(e, src, chunk, column, piece, padded, stream, err, len);
      if (result == ncclSuccess)
        result = launch_scatter(e, e->fn[SCCL_K_SCATTER][dtype], &e->scatter_ops, e->scratch[0], e->scratch[1],
                                padded, padded, padded, stream, err, len);
      if (result == ncclSuccess &&
          cuda_check(copy_async(e, dst + column, e->scratch[1], piece, stream), "returning the chunk", err, len))
        result = ncclUnhandledCudaError;
    }
  }
  if (result == ncclSuccess) {
    atomic_fetch_add_explicit(&e->scatter_calls, 1, memory_order_relaxed);
    if (call.capturing) atomic_fetch_add_explicit(&e->captured_calls, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&e->scatter_bytes, chunk * (uint64_t)e->world, memory_order_relaxed);
  }
  return end_call(e, &call, result, err, len);
}

/* The reduction of every rank's `count` elements into `recvbuff`, or discarded when `discard` is set
 * (ncclReduce on a rank other than the root, whose output stays in scratch). */
static ncclResult_t reduce_into(sccl_engine *e, const char *what, const void *sendbuff, void *recvbuff, size_t count,
                                ncclDataType_t datatype, ncclRedOp_t op, const sccl_premul_op *premul, int discard,
                                cudaStream_t stream_handle, char *err, size_t len) {
  size_t item = 0;
  int dtype = reduction_path(e, what, datatype, op, premul, &item, err, len);
  if (dtype < 0) return ncclInvalidArgument;
  if (count == 0) return ncclSuccess;
  if (count > SIZE_MAX / item) {
    put_error(err, len, "%s: count overflows", what);
    return ncclInvalidArgument;
  }
  if (!sendbuff || (!recvbuff && !discard)) {
    put_error(err, len, "%s: NULL buffer", what);
    return ncclInvalidArgument;
  }
  char message[400];
  ncclResult_t health = sccl_engine_async_error(e, message, sizeof message);
  if (health != ncclSuccess) {
    put_error(err, len, "%s", message);
    return health;
  }
  sccl_CUstream stream = (sccl_CUstream)stream_handle;
  uint64_t nbytes = (uint64_t)count * item;
  sccl_CUdeviceptr src = (sccl_CUdeviceptr)(uintptr_t)sendbuff;
  sccl_CUdeviceptr dst = discard ? 0 : (sccl_CUdeviceptr)(uintptr_t)recvbuff;
  call_state call;
  ncclResult_t result = begin_call(e, what, stream, &call, err, len);
  if (result != ncclSuccess) return result;
  int capturing = call.capturing;
  if (e->world == 1) {
    if (premul) {
      if (dst) result = premul_into(e, datatype, premul, src, dst, count, stream, err, len);
    } else if (dst && src != dst && cuda_check(copy_async(e, dst, src, nbytes, stream), "one-rank copy", err, len)) {
      result = ncclUnhandledCudaError;
    }
    goto counted;
  }
  if (dtype == SCCL_FOLD_PATH) {
    result = fold_reduce(e, datatype, op, premul, item, src, dst, nbytes, stream, err, len);
    goto counted;
  }
  if (!strcmp(what, "ncclReduce") && op == ncclSum && nbytes % PACK == 0 && pair_exchange_ok(e, nbytes)) {
    /* A pair: the other rank streams its values one way; the root's kernel stores the dtype rounding of its
     * own values plus each arriving piece (two operands, the rank-order sum's bits). Unaligned root buffers
     * go through the staging buffer. */
    if (discard) {
      result = exchange_staged(e, src, 0, nbytes, capturing, stream, err, len);
    } else {
      sccl_CUdeviceptr own = src, out = dst, stage = 0;
      if (src % PACK || dst % PACK) {
        result = stage_buffer(e, nbytes, capturing, stream, &stage, err, len);
        if (result == ncclSuccess &&
            cuda_check(copy_async(e, stage, src, nbytes, stream), "staging the root's values", err, len))
          result = ncclUnhandledCudaError;
        own = out = stage;
      }
      if (result == ncclSuccess) result = launch_exchange(e, 0, out, own, nbytes, 0, 0, dtype, stream, err, len);
      if (result == ncclSuccess && out != dst &&
          cuda_check(copy_async(e, dst, out, nbytes, stream), "returning the sum", err, len))
        result = ncclUnhandledCudaError;
    }
    goto counted;
  }
  uint64_t body = nbytes / PACK * PACK, tail = nbytes - body, start = 0;
  /* SIRCL's plan (pieces.reduce_plan, _large_reduce_plan): under the ring schedule (from its minimum) one
   * ring op for the largest prefix of W equal chunks of whole packs; else under the chain schedule (or auto
   * from the chain minimum) one chain op for the 16-byte-aligned body; the rest in pieces, then the
   * zero-padded tail. Decided from agreed settings and sizes only, for calls that keep their result on
   * every rank and for ncclReduce alike: off the root its destination is 0 and the link op runs in place in the
   * staging buffer (reduce_link); unaligned buffers go through the staging buffer. */
  if (body && e->shared.large_schedule != SCHEDULE_PIECES) {
    uint32_t schedule = effective_schedule(e, e->shared.large_schedule, nbytes, COLL_REDUCE);
    uint64_t link_bytes = 0;
    int plan = sccl_large_reduce_plan(body, (uint64_t)e->world, schedule == SCHEDULE_RING, e->link_on,
                                      e->chain_on && (schedule == SCHEDULE_CHAIN ||
                                                      body >= e->shared.chain_mins[COLL_REDUCE]), &link_bytes);
    if (plan != SCCL_LARGE_PIECES) {
      result = reduce_link(e, plan == SCCL_LARGE_RING, dtype, src, dst, link_bytes, capturing, stream, err, len);
      start = link_bytes;
    }
  }
  if (e->shared.ring_only) {
    if (result == ncclSuccess && start < nbytes)
      result = fold_reduce(e, datatype, op, premul, item, src + start, dst ? dst + start : 0, nbytes - start, stream,
                           err, len);
    goto counted;
  }
  for (uint64_t offset = start; result == ncclSuccess && offset < body; offset += e->shared.large_piece) {
    uint64_t piece = body - offset < e->shared.large_piece ? body - offset : e->shared.large_piece;
    /* A zero dst (ncclReduce off the root) discards every piece; it never becomes an offset address. */
    result = launch_piece(e, dtype, src + offset, dst ? dst + offset : 0, piece, stream, err, len);
  }
  body = nbytes / PACK * PACK;
  if (result == ncclSuccess && tail) {
    /* A tail below 16 bytes travels zero-padded as a one-shot op. */
    atomic_fetch_add_explicit(&e->padded_tails, 1, memory_order_relaxed);
    if (cuda_check(cu->MemsetD8Async(e->scratch[0], 0, PACK, stream), "padding the tail", err, len) ||
        cuda_check(copy_async(e, e->scratch[0], src + body, tail, stream), "staging the tail", err, len)) {
      result = ncclUnhandledCudaError;
    } else {
      result = launch_op(e, dtype, e->scratch[0], e->scratch[1], PACK, stream, err, len);
      if (result == ncclSuccess && dst &&
          cuda_check(copy_async(e, dst + body, e->scratch[1], tail, stream), "returning the tail", err, len))
        result = ncclUnhandledCudaError;
    }
  }
counted:
  if (result == ncclSuccess) {
    atomic_fetch_add_explicit(strcmp(what, "ncclReduce") ? &e->calls : &e->reduce_calls, 1, memory_order_relaxed);
    if (capturing) atomic_fetch_add_explicit(&e->captured_calls, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&e->bytes, nbytes, memory_order_relaxed);
  }
  return end_call(e, &call, result, err, len);
}

ncclResult_t sccl_engine_allreduce(sccl_engine *e, const void *sendbuff, void *recvbuff, size_t count,
                                   ncclDataType_t datatype, ncclRedOp_t op, const sccl_premul_op *premul,
                                   cudaStream_t stream, char *err, size_t len) {
  return reduce_into(e, "ncclAllReduce", sendbuff, recvbuff, count, datatype, op, premul, 0, stream, err, len);
}

ncclResult_t sccl_engine_reduce(sccl_engine *e, const void *sendbuff, void *recvbuff, size_t count,
                                ncclDataType_t datatype, ncclRedOp_t op, const sccl_premul_op *premul, int root,
                                cudaStream_t stream, char *err, size_t len) {
  if (root < 0 || root >= e->world) {
    put_error(err, len, "ncclReduce: root %d is outside 0-%d", root, e->world - 1);
    return ncclInvalidArgument;
  }
  return reduce_into(e, "ncclReduce", sendbuff, recvbuff, count, datatype, op, premul, e->rank != root, stream, err,
                     len);
}

/* Ring/chain order index of `rank` (agreed at setup in chain_order[]). */
static int ring_index_of(const sccl_engine *e, int rank) {
  for (int i = 0; i < e->world; ++i)
    if (e->shared.chain_order[i] == rank) return i;
  return 0;
}

/* Whether a broadcast of `bytes` runs as pipelined ring broadcast ops over link 2: three or more ranks, the
 * link area and ring plan active, and the broadcast schedule (ring, or auto with a ring plan) from its
 * minimum. Decided from agreed settings and message size only, never from rank-local buffer state. */
static int bcast_use_ring(const sccl_engine *e, uint64_t bytes) {
  if (e->world < 3 || !e->link_on || !e->shared.ring_on || bytes == 0) return 0;
  uint32_t schedule = e->shared.bcast_schedule;
  if (schedule != SCHEDULE_RING && schedule != SCHEDULE_AUTO) return 0;
  return bytes >= e->shared.ring_mins[COLL_BCAST];
}

/* One pipelined ring broadcast op of `body` bytes (a positive multiple of 16, at most
 * SCCL_RING_BCAST_MAX_TILE) from ring index `root_index`. Buffers 16-byte aligned; `src` 0 on non-root,
 * `dst` 0 on root when in-place or staged. */
static ncclResult_t launch_ring_bcast(sccl_engine *e, sccl_CUdeviceptr src, sccl_CUdeviceptr dst, uint64_t body,
                                      int root_index, uint32_t piece, uint32_t blocks, sccl_CUstream stream, char *err,
                                      size_t len) {
  uint64_t chunk = sccl_ring_bcast_chunk(body, (uint64_t)e->world);
  if (!chunk) {
    put_error(err, len, "ring_bcast: invalid tile of %" PRIu64 " bytes for %d ranks", body, e->world);
    return ncclInvalidArgument;
  }
  ncclResult_t result = launch_link_entry(e, e->link_fn[SCCL_RING_BCAST][0], link_roles[SCCL_RING_BCAST],
                                          link_kind_names[SCCL_RING_BCAST], src, dst, 0, chunk, body, piece, blocks,
                                          root_index, stream, err, len);
  if (result != ncclSuccess) return result;
  atomic_fetch_add_explicit(&e->link_ops[SCCL_RING_BCAST], 1, memory_order_relaxed);
  atomic_fetch_add_explicit(&e->link_bytes, body, memory_order_relaxed);
  return ncclSuccess;
}

/* Pipelined ring broadcast of `bytes` from `root`: 16-byte-aligned body in tiles up to
 * SCCL_RING_BCAST_MAX_TILE (1 GiB), plus a zero-padded 16-byte ring broadcast via scratch for any odd tail.
 * Unaligned or partially-overlapping buffers stage locally (using cuMemAllocAsync under CUDA graph capture)
 * so every rank launches identical ring_bcast ops regardless of rank-local buffer alignment or in-place use. */
static ncclResult_t bcast_ring(sccl_engine *e, sccl_CUdeviceptr src, sccl_CUdeviceptr dst, uint64_t bytes, int root,
                               int capturing, sccl_CUstream stream, char *err, size_t len) {
  uint64_t body = bytes / PACK * PACK, tail = bytes - body;
  int root_index = ring_index_of(e, root);
  uint32_t piece = link_piece(e, COLL_BCAST, bytes);
  uint32_t blocks = link_blocks_for(e, COLL_BCAST, bytes);
  ncclResult_t result = ncclSuccess;
  int tail_staged = 0;
  if (body) {
    uint64_t max_tile = SCCL_RING_BCAST_MAX_TILE;
    int is_root = e->rank == root;
    int inplace = is_root && src == dst;
    int partial_overlap = is_root && !inplace && overlaps(src, dst, bytes);
    int need_stage = is_root ? (src % PACK != 0 || (!inplace && (dst % PACK != 0 || partial_overlap)))
                             : (dst % PACK != 0);
    uint64_t stage_need = partial_overlap ? body : (body < max_tile ? body : max_tile);
    sccl_CUdeviceptr stage = 0;
    if (need_stage) result = stage_buffer(e, stage_need, capturing, stream, &stage, err, len);
    if (result == ncclSuccess && partial_overlap &&
        cuda_check(copy_async(e, stage, src, body, stream), "staging overlapping broadcast input", err, len))
      result = ncclUnhandledCudaError;
    /* Preserve the root's odd tail before any copy into an overlapping dst can overwrite src + body. */
    if (result == ncclSuccess && partial_overlap && tail) {
      if (cuda_check(cu->MemsetD8Async(e->scratch[0], 0, PACK, stream), "padding the broadcast tail", err, len) ||
          cuda_check(copy_async(e, e->scratch[0], src + body, tail, stream), "staging the broadcast tail", err, len))
        result = ncclUnhandledCudaError;
      else
        tail_staged = 1;
    }
    for (uint64_t offset = 0; result == ncclSuccess && offset < body; offset += max_tile) {
      uint64_t tile = body - offset < max_tile ? body - offset : max_tile;
      sccl_CUdeviceptr kin = 0, kout = 0;
      if (is_root) {
        if (!need_stage) {
          kin = src + offset;
          kout = inplace ? 0 : dst + offset;
        } else if (partial_overlap) {
          kin = stage + offset;
          kout = 0;
        } else {
          if (cuda_check(copy_async(e, stage, src + offset, tile, stream), "staging the root's broadcast bytes", err,
                         len)) {
            result = ncclUnhandledCudaError;
            break;
          }
          kin = stage;
          kout = 0;
        }
      } else {
        kin = 0;
        kout = need_stage ? stage : dst + offset;
      }
      result = launch_ring_bcast(e, kin, kout, tile, root_index, piece, blocks, stream, err, len);
      if (result == ncclSuccess && need_stage && !inplace && !partial_overlap &&
          cuda_check(copy_async(e, dst + offset, stage, tile, stream), "returning the broadcast bytes", err, len))
        result = ncclUnhandledCudaError;
    }
    if (result == ncclSuccess && partial_overlap &&
        cuda_check(copy_async(e, dst, stage, body, stream), "returning overlapping broadcast bytes", err, len))
      result = ncclUnhandledCudaError;
  }
  if (result == ncclSuccess && tail) {
    if (e->rank == root && !tail_staged &&
        (cuda_check(cu->MemsetD8Async(e->scratch[0], 0, PACK, stream), "padding the broadcast tail", err, len) ||
         cuda_check(copy_async(e, e->scratch[0], src + body, tail, stream), "staging the broadcast tail", err, len)))
      return ncclUnhandledCudaError;
    result = launch_ring_bcast(e, e->rank == root ? e->scratch[0] : 0, e->rank == root ? 0 : e->scratch[1], PACK,
                               root_index, piece, blocks, stream, err, len);
    if (result == ncclSuccess) {
      if (e->rank == root) {
        if (src != dst &&
            cuda_check(copy_async(e, dst + body, e->scratch[0], tail, stream), "placing the root's broadcast tail", err,
                       len))
          result = ncclUnhandledCudaError;
      } else if (cuda_check(copy_async(e, dst + body, e->scratch[1], tail, stream), "placing the broadcast tail", err,
                            len)) {
        result = ncclUnhandledCudaError;
      }
    }
  }
  return result;
}

ncclResult_t sccl_engine_broadcast(sccl_engine *e, const void *sendbuff, void *recvbuff, size_t count,
                                   ncclDataType_t datatype, int root, cudaStream_t stream_handle, char *err,
                                   size_t len) {
  size_t item = nccl_type_size(datatype);
  if (!item) {
    put_error(err, len, "ncclBroadcast: invalid datatype %d", (int)datatype);
    return ncclInvalidArgument;
  }
  if (root < 0 || root >= e->world) {
    put_error(err, len, "ncclBroadcast: root %d is outside 0-%d", root, e->world - 1);
    return ncclInvalidArgument;
  }
  if (count == 0) return ncclSuccess;
  /* Only the root's send buffer is read; other ranks may pass NULL. */
  ncclResult_t result = check_args(e, "ncclBroadcast", e->rank == root ? sendbuff : recvbuff, recvbuff, count, item,
                                   err, len);
  if (result != ncclSuccess) return result;
  sccl_CUstream stream = (sccl_CUstream)stream_handle;
  uint64_t bytes = (uint64_t)count * item;
  sccl_CUdeviceptr src = (sccl_CUdeviceptr)(uintptr_t)sendbuff, dst = (sccl_CUdeviceptr)(uintptr_t)recvbuff;
  call_state call;
  result = begin_call(e, "ncclBroadcast", stream, &call, err, len);
  if (result != ncclSuccess) return result;
  if (e->world == 1) {
    if (src != dst && cuda_check(copy_async(e, dst, src, bytes, stream), "one-rank broadcast copy", err, len))
      result = ncclUnhandledCudaError;
  } else if (pair_exchange_ok(e, bytes)) {
    /* A pair: one one-way exchange from the root, whose kernel also copies its bytes to its own output. */
    result = e->rank == root ? exchange_root(e, src, src, dst, bytes, call.capturing, stream, err, len)
                             : exchange_staged(e, 0, dst, bytes, call.capturing, stream, err, len);
  } else if (bcast_use_ring(e, bytes)) {
    result = bcast_ring(e, src, dst, bytes, root, call.capturing, stream, err, len);
  } else {
    /* An all-gather of tiles of the root's bytes through scratch; every rank keeps the root's tile. The
     * other ranks' tiles carry whatever scratch holds and are dropped. */
    uint64_t room = e->shared.slot_bytes / (uint64_t)e->world / PACK * PACK;
    uint64_t tile = room < e->shared.large_piece ? room : e->shared.large_piece / PACK * PACK;
    for (uint64_t column = 0; result == ncclSuccess && column < bytes; column += tile) {
      uint64_t piece = bytes - column < tile ? bytes - column : tile;
      uint64_t padded = (piece + PACK - 1) / PACK * PACK;
      if (e->rank == root &&
          cuda_check(copy_async(e, e->scratch[0], src + column, piece, stream), "staging the root's bytes", err, len)) {
        result = ncclUnhandledCudaError;
        break;
      }
      result = e->shared.ring_only
                   ? ring_gather_padded(e, e->scratch[0], e->scratch[1], padded, stream, err, len)
                   : launch_gather(e, e->scratch[0], e->scratch[1], padded, padded, e->shared.large_blocks, stream, err,
                                   len);
      if (result == ncclSuccess && cuda_check(copy_async(e, dst + column, e->scratch[1] + (uint64_t)root * padded,
                                                         piece, stream),
                                              "placing the root's bytes", err, len))
        result = ncclUnhandledCudaError;
    }
  }
  if (result == ncclSuccess) {
    atomic_fetch_add_explicit(&e->broadcast_calls, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&e->broadcast_bytes, bytes, memory_order_relaxed);
    if (call.capturing) atomic_fetch_add_explicit(&e->captured_calls, 1, memory_order_relaxed);
  }
  return end_call(e, &call, result, err, len);
}

ncclResult_t sccl_engine_alltoall(sccl_engine *e, const void *sendbuff, void *recvbuff, size_t count,
                                  ncclDataType_t datatype, cudaStream_t stream_handle, char *err, size_t len) {
  size_t item = nccl_type_size(datatype);
  if (!item) {
    put_error(err, len, "ncclAlltoAll: invalid datatype %d", (int)datatype);
    return ncclInvalidArgument;
  }
  if (count == 0) return ncclSuccess;
  ncclResult_t result = check_args(e, "ncclAlltoAll", sendbuff, recvbuff, count, item, err, len);
  if (result != ncclSuccess) return result;
  sccl_CUstream stream = (sccl_CUstream)stream_handle;
  uint64_t chunk = (uint64_t)count * item, total = chunk * (uint64_t)e->world;
  sccl_CUdeviceptr src = (sccl_CUdeviceptr)(uintptr_t)sendbuff, dst = (sccl_CUdeviceptr)(uintptr_t)recvbuff;
  call_state call;
  result = begin_call(e, "ncclAlltoAll", stream, &call, err, len);
  if (result != ncclSuccess) return result;
  if (e->world == 1) {
    if (src != dst && cuda_check(copy_async(e, dst, src, chunk, stream), "one-rank all-to-all copy", err, len))
      result = ncclUnhandledCudaError;
  } else if (pair_exchange_ok(e, chunk)) {
    /* A pair: one exchange sends the peer's block and copies the own block. Unaligned or overlapping
     * buffers go through the staging buffer (the input, and the output when unaligned). */
    sccl_CUdeviceptr in = src, out = dst;
    int staged = src % PACK || dst % PACK || overlaps(src, dst, total);
    if (staged) {
      sccl_CUdeviceptr stage = 0;
      result = stage_buffer(e, 2 * total, call.capturing, stream, &stage, err, len);
      if (result == ncclSuccess && cuda_check(copy_async(e, stage, src, total, stream), "staging the input", err, len))
        result = ncclUnhandledCudaError;
      in = stage;
      if (dst % PACK) out = stage + total;
    }
    uint64_t peer = (uint64_t)(1 - e->rank), self = (uint64_t)e->rank;
    if (result == ncclSuccess)
      result = launch_exchange(e, in + peer * chunk, out, in + self * chunk, chunk, chunk, 0, -1, stream, err, len);
    if (result == ncclSuccess && out != dst &&
        cuda_check(copy_async(e, dst, out, total, stream), "returning the output", err, len))
      result = ncclUnhandledCudaError;
  } else if (e->shared.ring_only) {
    sccl_CUdeviceptr in_src = src;
    if (overlaps(src, dst, total)) {
      result = stage_buffer(e, total, call.capturing, stream, &in_src, err, len);
      if (result == ncclSuccess &&
          cuda_check(copy_async(e, in_src, src, total, stream), "staging the input", err, len))
        result = ncclUnhandledCudaError;
    }
    uint64_t tile = gather_tile(e);
    for (uint64_t column = 0; result == ncclSuccess && column < chunk; column += tile) {
      uint64_t piece = chunk - column < tile ? chunk - column : tile;
      uint64_t padded = (piece + PACK - 1) / PACK * PACK;
      for (int target = 0; result == ncclSuccess && target < e->world; ++target) {
        sccl_CUdeviceptr in = in_src + (uint64_t)target * chunk + column;
        if (in % PACK || piece % PACK) {
          if (cuda_check(copy_async(e, e->scratch[0], in, piece, stream), "staging a chunk", err, len)) {
            result = ncclUnhandledCudaError;
            break;
          }
          in = e->scratch[0];
        }
        result = ring_gather_padded(e, in, e->scratch[1], padded, stream, err, len);
        for (int r = 0; result == ncclSuccess && e->rank == target && r < e->world; ++r)
          if (cuda_check(copy_async(e, dst + (uint64_t)r * chunk + column, e->scratch[1] + (uint64_t)r * padded, piece,
                                    stream),
                         "placing a received chunk", err, len))
            result = ncclUnhandledCudaError;
      }
    }
  } else {
    /* Tiles of every chunk. Direct when every chunk is whole 16-byte packs, both buffers are aligned and they
     * do not overlap (a kernel writes received chunks while other blocks may still read the input); otherwise
     * the tiles travel through scratch. */
    uint64_t tile = scatter_tile(e);
    int direct = chunk % PACK == 0 && src % PACK == 0 && dst % PACK == 0 && !overlaps(src, dst, total);
    if (!direct) atomic_fetch_add_explicit(&e->alltoall_padded, 1, memory_order_relaxed);
    for (uint64_t column = 0; result == ncclSuccess && column < chunk; column += tile) {
      uint64_t piece = chunk - column < tile ? chunk - column : tile;
      uint64_t padded = (piece + PACK - 1) / PACK * PACK;
      if (direct) {
        result = launch_scatter(e, e->fn[SCCL_K_ALLTOALL][0], &e->alltoall_ops, src + column, dst + column, piece,
                                chunk, chunk, stream, err, len);
        continue;
      }
      result = stage_chunks(e, src, chunk, column, piece, padded, stream, err, len);
      if (result == ncclSuccess)
        result = launch_scatter(e, e->fn[SCCL_K_ALLTOALL][0], &e->alltoall_ops, e->scratch[0], e->scratch[1], padded,
                                padded, padded, stream, err, len);
      for (int r = 0; result == ncclSuccess && r < e->world; ++r)
        if (cuda_check(copy_async(e, dst + (uint64_t)r * chunk + column, e->scratch[1] + (uint64_t)r * padded, piece,
                                  stream),
                       "placing a received chunk", err, len))
          result = ncclUnhandledCudaError;
    }
  }
  if (result == ncclSuccess) {
    atomic_fetch_add_explicit(&e->alltoall_calls, 1, memory_order_relaxed);
    if (call.capturing) atomic_fetch_add_explicit(&e->captured_calls, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&e->alltoall_bytes, total, memory_order_relaxed);
  }
  return end_call(e, &call, result, err, len);
}

ncclResult_t sccl_engine_gather(sccl_engine *e, const void *sendbuff, void *recvbuff, size_t count,
                                ncclDataType_t datatype, int root, cudaStream_t stream_handle, char *err, size_t len) {
  size_t item = nccl_type_size(datatype);
  if (!item) {
    put_error(err, len, "ncclGather: invalid datatype %d", (int)datatype);
    return ncclInvalidArgument;
  }
  if (root < 0 || root >= e->world) {
    put_error(err, len, "ncclGather: root %d is outside 0-%d", root, e->world - 1);
    return ncclInvalidArgument;
  }
  if (count == 0) return ncclSuccess;
  /* Only the root's receive buffer is written; other ranks may pass NULL. */
  ncclResult_t result = check_args(e, "ncclGather", sendbuff, e->rank == root ? recvbuff : (void *)sendbuff, count,
                                   item, err, len);
  if (result != ncclSuccess) return result;
  sccl_CUstream stream = (sccl_CUstream)stream_handle;
  uint64_t shard = (uint64_t)count * item;
  sccl_CUdeviceptr src = (sccl_CUdeviceptr)(uintptr_t)sendbuff, dst = (sccl_CUdeviceptr)(uintptr_t)recvbuff;
  call_state call;
  result = begin_call(e, "ncclGather", stream, &call, err, len);
  if (result != ncclSuccess) return result;
  int link_kind = e->world > 1 ? gather_link_kind(e, shard) : -1;
  if (e->world == 1) {
    if (src != dst && cuda_check(copy_async(e, dst, src, shard, stream), "one-rank gather copy", err, len))
      result = ncclUnhandledCudaError;
  } else if (pair_exchange_ok(e, shard)) {
    /* A pair: the other rank sends its shard one way; the root's kernel receives it at its place and copies
     * the root's own shard to its place. Unaligned root buffers go through the staging buffer. */
    if (e->rank != root) {
      result = exchange_staged(e, src, 0, shard, call.capturing, stream, err, len);
    } else {
      sccl_CUdeviceptr own = src, out = dst, stage = 0;
      if (src % PACK || dst % PACK) {
        result = stage_buffer(e, 3 * shard, call.capturing, stream, &stage, err, len);
        if (result == ncclSuccess && src % PACK) {
          if (cuda_check(copy_async(e, stage + 2 * shard, src, shard, stream), "staging the root's shard", err, len))
            result = ncclUnhandledCudaError;
          own = stage + 2 * shard;
        }
        if (dst % PACK) out = stage;
      }
      if (result == ncclSuccess) result = launch_exchange(e, 0, out, own, shard, shard, 0, -1, stream, err, len);
      if (result == ncclSuccess && out != dst &&
          cuda_check(copy_async(e, dst, out, 2 * shard, stream), "returning the gathered shards", err, len))
        result = ncclUnhandledCudaError;
    }
  } else if (link_kind >= 0) {
    /* The link all-gather of the shards; the root's output is its receive buffer, another rank's lands in
     * the staging buffer, unread. */
    if (e->rank == root) {
      result = gather_link(e, link_kind, src, dst, shard, call.capturing, stream, err, len);
    } else {
      sccl_CUdeviceptr stage = 0, in = src;
      result = stage_buffer(e, shard + shard * (uint64_t)e->world, call.capturing, stream, &stage, err, len);
      if (result == ncclSuccess && src % PACK) {
        if (cuda_check(copy_async(e, stage, src, shard, stream), "staging the shard", err, len))
          result = ncclUnhandledCudaError;
        in = stage;
      }
      if (result == ncclSuccess)
        result = launch_link(e, link_kind, 0, in, stage + shard, shard, shard, link_piece(e, COLL_GATHER, shard),
                             link_blocks_for(e, COLL_GATHER, shard), stream, err, len);
    }
  } else {
    /* The all-gather's tiles; every rank receives every shard and only the root keeps them. */
    uint64_t tile = gather_tile(e);
    unsigned cap = shard <= tile ? e->shared.blocks : e->shared.large_blocks;
    int root_direct = !e->shared.ring_only && e->rank == root && dst % PACK == 0 && shard % PACK == 0;
    for (uint64_t column = 0; result == ncclSuccess && column < shard; column += tile) {
      uint64_t piece = shard - column < tile ? shard - column : tile;
      uint64_t padded = (piece + PACK - 1) / PACK * PACK;
      sccl_CUdeviceptr in = src + column;
      if (in % PACK || piece % PACK) {
        if (cuda_check(copy_async(e, e->scratch[0], in, piece, stream), "staging the shard", err, len)) {
          result = ncclUnhandledCudaError;
          break;
        }
        in = e->scratch[0];
      }
      if (root_direct) {
        result = launch_gather(e, in, dst + column, piece, shard, cap, stream, err, len);
        continue;
      }
      result = e->shared.ring_only ? ring_gather_padded(e, in, e->scratch[1], padded, stream, err, len)
                                   : launch_gather(e, in, e->scratch[1], padded, padded, cap, stream, err, len);
      for (int r = 0; result == ncclSuccess && e->rank == root && r < e->world; ++r)
        if (cuda_check(copy_async(e, dst + (uint64_t)r * shard + column, e->scratch[1] + (uint64_t)r * padded, piece,
                                  stream),
                       "placing a gathered shard", err, len))
          result = ncclUnhandledCudaError;
    }
  }
  if (result == ncclSuccess) {
    atomic_fetch_add_explicit(&e->gather_root_calls, 1, memory_order_relaxed);
    if (call.capturing) atomic_fetch_add_explicit(&e->captured_calls, 1, memory_order_relaxed);
  }
  return end_call(e, &call, result, err, len);
}

ncclResult_t sccl_engine_scatter(sccl_engine *e, const void *sendbuff, void *recvbuff, size_t count,
                                 ncclDataType_t datatype, int root, cudaStream_t stream_handle, char *err, size_t len) {
  size_t item = nccl_type_size(datatype);
  if (!item) {
    put_error(err, len, "ncclScatter: invalid datatype %d", (int)datatype);
    return ncclInvalidArgument;
  }
  if (root < 0 || root >= e->world) {
    put_error(err, len, "ncclScatter: root %d is outside 0-%d", root, e->world - 1);
    return ncclInvalidArgument;
  }
  if (count == 0) return ncclSuccess;
  /* Only the root's send buffer is read; other ranks may pass NULL. */
  ncclResult_t result = check_args(e, "ncclScatter", e->rank == root ? sendbuff : recvbuff, recvbuff, count, item,
                                   err, len);
  if (result != ncclSuccess) return result;
  sccl_CUstream stream = (sccl_CUstream)stream_handle;
  uint64_t chunk = (uint64_t)count * item;
  sccl_CUdeviceptr src = (sccl_CUdeviceptr)(uintptr_t)sendbuff, dst = (sccl_CUdeviceptr)(uintptr_t)recvbuff;
  call_state call;
  result = begin_call(e, "ncclScatter", stream, &call, err, len);
  if (result != ncclSuccess) return result;
  if (e->world == 1) {
    if (src != dst && cuda_check(copy_async(e, dst, src, chunk, stream), "one-rank scatter copy", err, len))
      result = ncclUnhandledCudaError;
  } else if (pair_exchange_ok(e, chunk)) {
    /* A pair: the root sends the peer's chunk in one one-way exchange, whose kernel also copies its own. */
    uint64_t peer = (uint64_t)(1 - root);
    result = e->rank == root ? exchange_root(e, src + peer * chunk, src + (uint64_t)root * chunk, dst, chunk,
                                             call.capturing, stream, err, len)
                             : exchange_staged(e, 0, dst, chunk, call.capturing, stream, err, len);
  } else if (e->shared.ring_only) {
    sccl_CUdeviceptr in_src = src;
    uint64_t total = chunk * (uint64_t)e->world;
    if (e->rank == root && overlaps(src, dst, total)) {
      result = stage_buffer(e, total, call.capturing, stream, &in_src, err, len);
      if (result == ncclSuccess &&
          cuda_check(copy_async(e, in_src, src, total, stream), "staging the root's chunks", err, len))
        result = ncclUnhandledCudaError;
    }
    uint64_t tile = gather_tile(e);
    for (uint64_t column = 0; result == ncclSuccess && column < chunk; column += tile) {
      uint64_t piece = chunk - column < tile ? chunk - column : tile;
      uint64_t padded = (piece + PACK - 1) / PACK * PACK;
      for (int target = 0; result == ncclSuccess && target < e->world; ++target) {
        if (e->rank == root &&
            cuda_check(copy_async(e, e->scratch[0], in_src + (uint64_t)target * chunk + column, piece, stream),
                       "staging the root's chunk", err, len)) {
          result = ncclUnhandledCudaError;
          break;
        }
        result = ring_gather_padded(e, e->scratch[0], e->scratch[1], padded, stream, err, len);
        if (result == ncclSuccess && e->rank == target &&
            cuda_check(copy_async(e, dst + column, e->scratch[1] + (uint64_t)root * padded, piece, stream),
                       "placing the root's chunk", err, len))
          result = ncclUnhandledCudaError;
      }
    }
  } else {
    /* The all-to-all's tiles: the root sends chunk p to rank p; the other ranks send whatever scratch[0]
     * holds. Every rank keeps the root's row. */
    uint64_t tile = scatter_tile(e);
    int direct_in = e->rank == root && src % PACK == 0 && chunk % PACK == 0;
    for (uint64_t column = 0; result == ncclSuccess && column < chunk; column += tile) {
      uint64_t piece = chunk - column < tile ? chunk - column : tile;
      uint64_t padded = (piece + PACK - 1) / PACK * PACK;
      sccl_CUdeviceptr in = e->scratch[0];
      uint64_t stride = padded;
      if (direct_in) {
        in = src + column;
        stride = chunk;
      } else if (e->rank == root) {
        result = stage_chunks(e, src, chunk, column, piece, padded, stream, err, len);
      }
      if (result == ncclSuccess)
        result = launch_scatter(e, e->fn[SCCL_K_ALLTOALL][0], &e->alltoall_ops, in, e->scratch[1], padded, stride,
                                padded, stream, err, len);
      if (result == ncclSuccess && cuda_check(copy_async(e, dst + column, e->scratch[1] + (uint64_t)root * padded,
                                                         piece, stream),
                                              "placing the root's chunk", err, len))
        result = ncclUnhandledCudaError;
    }
  }
  if (result == ncclSuccess) {
    atomic_fetch_add_explicit(&e->scatter_root_calls, 1, memory_order_relaxed);
    if (call.capturing) atomic_fetch_add_explicit(&e->captured_calls, 1, memory_order_relaxed);
  }
  return end_call(e, &call, result, err, len);
}

size_t sccl_engine_type_size(ncclDataType_t datatype) { return nccl_type_size(datatype); }


/* One pair exchange of `chunk` bytes each way: `sent` (0: nothing meaningful) to the peer, the peer's block
 * into `received` (0: discarded). Unaligned buffers go through the staging buffer. */
static ncclResult_t exchange_staged(sccl_engine *e, sccl_CUdeviceptr sent, sccl_CUdeviceptr received, uint64_t chunk,
                                    int capturing, sccl_CUstream stream, char *err, size_t len) {
  sccl_CUdeviceptr in = sent, out = received;
  ncclResult_t result = ncclSuccess;
  if (in % PACK || out % PACK) {
    sccl_CUdeviceptr stage = 0;
    result = stage_buffer(e, 2 * chunk, capturing, stream, &stage, err, len);
    if (result == ncclSuccess && in % PACK) {
      if (cuda_check(copy_async(e, stage, sent, chunk, stream), "staging a send", err, len))
        result = ncclUnhandledCudaError;
      in = stage;
    }
    if (out % PACK) out = stage + chunk;
  }
  if (result == ncclSuccess) result = launch_exchange(e, in, out, 0, chunk, 0, 0, -1, stream, err, len);
  if (result == ncclSuccess && out && out != received &&
      cuda_check(copy_async(e, received, out, chunk, stream), "placing a receive", err, len))
    result = ncclUnhandledCudaError;
  return result;
}

/* The sending root of a one-way pair exchange: `sent` to the peer, and its own block `own` copied to `dst`
 * (none when they are one buffer) by the kernel's local role; the peer's slots are discarded. Unaligned
 * buffers fall back to a separate copy and the staged exchange. */
static ncclResult_t exchange_root(sccl_engine *e, sccl_CUdeviceptr sent, sccl_CUdeviceptr own, sccl_CUdeviceptr dst,
                                  uint64_t chunk, int capturing, sccl_CUstream stream, char *err, size_t len) {
  if (sent % PACK == 0 && own % PACK == 0 && dst % PACK == 0)
    return launch_exchange(e, sent, own != dst ? dst : 0, own != dst ? own : 0, chunk, 0, EXCHANGE_DISCARD, -1,
                           stream, err, len);
  if (own != dst && cuda_check(copy_async(e, dst, own, chunk, stream), "the root's own block", err, len))
    return ncclUnhandledCudaError;
  return exchange_staged(e, sent, 0, chunk, capturing, stream, err, len);
}

/* One exchange between the two ranks: this rank's `sent` bytes (0 for none) travel to the peer while the
 * peer's bytes arrive into `received` (`received_bytes`, 0 for none). Both ranks derive the same op
 * geometry from the larger of the two sizes, which each of them knows (its own send and the matching
 * receive). Tiles of the all-to-all kernel carry the data: this rank's bytes travel from row `peer` of
 * scratch[0], the peer's arrive in row `peer` of scratch[1]. */
SCCL_INTERNAL ncclResult_t p2p_exchange(sccl_engine *e, sccl_CUdeviceptr sent, uint64_t sent_bytes,
                                 sccl_CUdeviceptr received, uint64_t received_bytes, int capturing,
                                 sccl_CUstream stream, char *err, size_t len) {
  uint64_t chunk = sent_bytes > received_bytes ? sent_bytes : received_bytes;
  /* One pair exchange when both directions carry the same bytes or one carries none (each rank knows both
   * sizes, so both decide alike): a one-way transfer sends the unused direction's slots unchanged and
   * discards them on arrival. Unaligned buffers go through the staging buffer. */
  if (pair_exchange_ok(e, chunk) && (sent_bytes == received_bytes || !sent_bytes || !received_bytes)) {
    ncclResult_t result = exchange_staged(e, sent_bytes ? sent : 0, received_bytes ? received : 0, chunk, capturing,
                                          stream, err, len);
    if (result == ncclSuccess) atomic_fetch_add_explicit(&e->p2p_exchanges, 1, memory_order_relaxed);
    return result;
  }
  if (e->shared.ring_only) {
    uint64_t tile = gather_tile(e);
    uint64_t peer = (uint64_t)(1 - e->rank);
    ncclResult_t result = ncclSuccess;
    for (uint64_t column = 0; result == ncclSuccess && column < chunk; column += tile) {
      uint64_t piece = chunk - column < tile ? chunk - column : tile;
      uint64_t padded = (piece + PACK - 1) / PACK * PACK;
      if (column < sent_bytes) {
        uint64_t n = sent_bytes - column < piece ? sent_bytes - column : piece;
        if (cuda_check(copy_async(e, e->scratch[0], sent + column, n, stream), "staging a send", err, len))
          return ncclUnhandledCudaError;
      }
      result = ring_gather_padded(e, e->scratch[0], e->scratch[1], padded, stream, err, len);
      if (result == ncclSuccess && column < received_bytes) {
        uint64_t n = received_bytes - column < piece ? received_bytes - column : piece;
        if (cuda_check(copy_async(e, received + column, e->scratch[1] + peer * padded, n, stream), "placing a receive",
                       err, len))
          result = ncclUnhandledCudaError;
      }
    }
    if (result == ncclSuccess) atomic_fetch_add_explicit(&e->p2p_exchanges, 1, memory_order_relaxed);
    return result;
  }
  uint64_t tile = scatter_tile(e);
  uint64_t peer = (uint64_t)(1 - e->rank);
  ncclResult_t result = ncclSuccess;
  for (uint64_t column = 0; result == ncclSuccess && column < chunk; column += tile) {
    uint64_t piece = chunk - column < tile ? chunk - column : tile;
    uint64_t padded = (piece + PACK - 1) / PACK * PACK;
    if (column < sent_bytes) {
      uint64_t n = sent_bytes - column < piece ? sent_bytes - column : piece;
      if (cuda_check(copy_async(e, e->scratch[0] + peer * padded, sent + column, n, stream), "staging a send", err,
                     len))
        return ncclUnhandledCudaError;
    }
    result = launch_scatter(e, e->fn[SCCL_K_ALLTOALL][0], &e->p2p_ops, e->scratch[0], e->scratch[1], padded, padded,
                            padded, stream, err, len);
    if (result == ncclSuccess && column < received_bytes) {
      uint64_t n = received_bytes - column < piece ? received_bytes - column : piece;
      if (cuda_check(copy_async(e, received + column, e->scratch[1] + peer * padded, n, stream), "placing a receive",
                     err, len))
        result = ncclUnhandledCudaError;
    }
  }
  if (result == ncclSuccess) atomic_fetch_add_explicit(&e->p2p_exchanges, 1, memory_order_relaxed);
  return result;
}

