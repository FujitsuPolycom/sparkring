/* Engine memory, CUDA context retention, staging buffers, quarantine, and ncclMemAlloc/Free. */
#include "engine_internal.h"

SCCL_INTERNAL void put_error(char *err, size_t len, const char *format, ...) {
  if (!err || !len) return;
  va_list args;
  va_start(args, format);
  vsnprintf(err, len, format, args);
  va_end(args);
}

sccl_CUcontext sccl_engine_current_context(void) {
  cu = sccl_cuda_get();
  sccl_CUcontext ctx = NULL;
  if (cu && cu->CtxGetCurrent(&ctx) != SCCL_CUDA_SUCCESS) ctx = NULL;
  return ctx;
}

/* A communicator created on a thread with no current CUDA context runs on the current CUDA device, as NVIDIA
 * NCCL's does (ncclCommInitRank uses the device cudaSetDevice selected): the device the application's CUDA
 * runtime has selected for this thread (sccl_cuda_runtime_device), else the only device the process sees.
 * Frameworks select the device without creating its context (torch's set_device skips cudaSetDevice when the
 * device is already current) and allocate only after the communicator exists, so no context may be current
 * yet. The device's primary context is the one the runtime itself uses: it is retained once per process and
 * device, the reference kept for the life of the process as the runtime keeps its own, and made current on
 * the calling thread, so the application's later runtime calls find the device initialized. */
#define DEVICE_CONTEXTS 64
sccl_CUcontext sccl_engine_device_context(char *err, size_t len) {
  static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
  static sccl_CUcontext retained[DEVICE_CONTEXTS];
  cu = sccl_cuda_get();
  if (!cu) {
    put_error(err, len, "no current CUDA context, and the CUDA driver is unavailable: %s", sccl_cuda_error());
    return NULL;
  }
  int ordinal = sccl_cuda_runtime_device();
  if (ordinal < 0) {
    int count = 0;
    if (cu->DeviceGetCount(&count) != SCCL_CUDA_SUCCESS) count = 0;
    if (count != 1) {
      put_error(err, len, "no current CUDA context, and the current CUDA device is unknown (no CUDA runtime in the "
                "process, %d devices visible): select the device and create its context (cudaSetDevice, then "
                "cudaFree(0)) before creating the communicator", count);
      return NULL;
    }
    ordinal = 0;
  }
  if (ordinal >= DEVICE_CONTEXTS) {
    put_error(err, len, "no current CUDA context, and the current CUDA device %d is beyond the %d this library "
              "tracks", ordinal, DEVICE_CONTEXTS);
    return NULL;
  }
  sccl_CUresult result = SCCL_CUDA_SUCCESS;
  pthread_mutex_lock(&lock);
  sccl_CUcontext ctx = retained[ordinal];
  if (!ctx) {
    sccl_CUdevice device;
    result = cu->DeviceGet(&device, ordinal);
    if (result == SCCL_CUDA_SUCCESS) result = cu->DevicePrimaryCtxRetain(&ctx, device);
    if (result == SCCL_CUDA_SUCCESS && ctx) retained[ordinal] = ctx;
  }
  pthread_mutex_unlock(&lock);
  if (result != SCCL_CUDA_SUCCESS || !ctx) {
    put_error(err, len, "no current CUDA context, and device %d's primary context cannot be retained: %s", ordinal,
              sccl_cuda_result_text(result));
    return NULL;
  }
  result = cu->CtxSetCurrent(ctx);
  if (result != SCCL_CUDA_SUCCESS) {
    put_error(err, len, "no current CUDA context, and device %d's primary context cannot be made current: %s",
              ordinal, sccl_cuda_result_text(result));
    return NULL;
  }
  return ctx;
}


/* -- setup ----------------------------------------------------------------------------------- */

SCCL_INTERNAL int cuda_check(sccl_CUresult r, const char *what, char *err, size_t len) {
  if (r == SCCL_CUDA_SUCCESS) return 0;
  put_error(err, len, "%s: %s", what, sccl_cuda_result_text(r));
  return -1;
}

SCCL_INTERNAL int allocate(sccl_engine *e, char *err, size_t len) {
  uint64_t layout[7];
  if (e->transport->layout(e->world, e->shared.slot_bytes, layout) != 0) {
    put_error(err, len, "the native layer refused an arena of %d ranks and %" PRIu64 "-byte slots", e->world,
              e->shared.slot_bytes);
    return -1;
  }
  e->recv_off = layout[0];
  e->flag_off = layout[1];
  e->send_off = layout[2];
  e->ctrl_off = layout[3];
  e->region_bytes = layout[4];
  if (e->chain_on) {
    uint64_t chain[9];
    if (e->transport->chain_layout(e->lanes, (int)e->shared.chain_slots, e->shared.chain_slot_bytes, chain) != 0) {
      put_error(err, len, "the native layer refused a chain area of %u slots of %" PRIu64 " bytes",
                e->shared.chain_slots, e->shared.chain_slot_bytes);
      return -1;
    }
    e->chain_off = round_up(e->region_bytes, SLOT_ALIGNMENT);
    e->region_bytes = e->chain_off + chain[8];
  }
  if (e->link_on) {
    uint64_t link[9];
    if (e->transport->link_layout(e->lanes, (int)e->shared.link_slots, e->shared.link_slot_bytes, link) != 0) {
      put_error(err, len, "the native layer refused a link area of %u slots of %" PRIu64 " bytes",
                e->shared.link_slots, e->shared.link_slot_bytes);
      return -1;
    }
    e->link_off = round_up(e->region_bytes, SLOT_ALIGNMENT);
    e->region_bytes = e->link_off + link[8];
    memcpy(e->link_layout, link, sizeof e->link_layout);
  }
  if (e->transport == &emulation_ops) {
    e->host = sccl_emu_segment_alloc(e->region_bytes, err, len);
    if (!e->host) return -1;
    e->host_emulated = 1;
    if (cuda_check(cu->MemHostRegister(e->host, e->region_bytes,
                                       SCCL_CU_MEMHOSTREGISTER_PORTABLE | SCCL_CU_MEMHOSTREGISTER_DEVICEMAP),
                   "registering the emulated arena with CUDA", err, len))
      return -1;
    e->host_registered = 1;
  } else {
    void *host = NULL;
    if (cuda_check(cu->MemHostAlloc(&host, e->region_bytes,
                                    SCCL_CU_MEMHOSTALLOC_PORTABLE | SCCL_CU_MEMHOSTALLOC_DEVICEMAP),
                   "allocating the pinned arena", err, len))
      return -1;
    e->host = host;
    memset(e->host, 0, e->region_bytes);
  }
  if (cuda_check(cu->MemHostGetDevicePointer(&e->dev_base, e->host, 0), "mapping the arena", err, len)) return -1;
  e->ctrl = (volatile uint32_t *)(e->host + e->ctrl_off);
  size_t counter_bytes = 4u * (2u + (1u + MAX_PHASES) * (unsigned)e->classes);
  if (cuda_check(cu->MemAlloc(&e->counters, counter_bytes), "allocating the device counters", err, len) ||
      cuda_check(cu->MemAlloc(&e->arrival, 16), "allocating the arrival words", err, len) ||
      cuda_check(cu->MemAlloc(&e->scratch[0], e->shared.slot_bytes), "allocating scratch", err, len) ||
      cuda_check(cu->MemAlloc(&e->scratch[1], e->shared.slot_bytes * (uint64_t)e->world), "allocating scratch", err,
                 len))
    return -1;
  if (e->chain_on && cuda_check(cu->MemAlloc(&e->chain_counters, 16), "allocating the chain counters", err, len))
    return -1;
  size_t piece_bytes = 4u * (SCCL_LINK_PIECE_COUNTERS + SCCL_LINK_DECISION_WORDS);
  if (e->link_on &&
      (cuda_check(cu->MemAlloc(&e->link_counters, 4u * SCCL_LINK_COUNTER_WORDS), "allocating the link counters", err,
                  len) ||
       cuda_check(cu->MemAlloc(&e->piece_counters, piece_bytes), "allocating the piece counters", err, len) ||
       (e->shared.scatter_schedule != SCHEDULE_PIECES &&
        cuda_check(cu->MemAlloc(&e->link_scratch, e->shared.link_tile), "allocating the link scratch", err, len))))
    return -1;
  if (e->link_on) {
    void *zeros = calloc(1, piece_bytes);
    int failed = !zeros ||
                 cuda_check(cu->MemcpyHtoD(e->link_counters, zeros, 4u * SCCL_LINK_COUNTER_WORDS),
                            "zeroing the link counters", err, len) ||
                 cuda_check(cu->MemcpyHtoD(e->piece_counters, zeros, piece_bytes), "zeroing the piece counters", err,
                            len);
    if (!zeros) put_error(err, len, "out of memory");
    free(zeros);
    if (failed) return -1;
  }
  void *zero = calloc(1, counter_bytes > 16 ? counter_bytes : 16);
  if (!zero) {
    put_error(err, len, "out of memory");
    return -1;
  }
  int bad = cuda_check(cu->MemcpyHtoD(e->counters, zero, counter_bytes), "zeroing the counters", err, len) ||
            cuda_check(cu->MemcpyHtoD(e->arrival, zero, 16), "zeroing the arrival words", err, len) ||
            (e->chain_on &&
             cuda_check(cu->MemcpyHtoD(e->chain_counters, zero, 16), "zeroing the chain counters", err, len));
  free(zero);
  return bad ? -1 : 0;
}

SCCL_INTERNAL void release_memory(sccl_engine *e) {
  if (!cu) return;
  if (e->counters) cu->MemFree(e->counters);
  if (e->arrival) cu->MemFree(e->arrival);
  if (e->chain_counters) cu->MemFree(e->chain_counters);
  if (e->link_counters) cu->MemFree(e->link_counters);
  if (e->piece_counters) cu->MemFree(e->piece_counters);
  if (e->link_scratch) cu->MemFree(e->link_scratch);
  if (e->stage) cu->MemFree(e->stage);
  for (int i = 0; i < e->retired; ++i) cu->MemFree(e->retired_stage[i]);
  free(e->retired_stage);
  e->retired_stage = NULL;
  e->link_counters = e->piece_counters = e->link_scratch = 0;
  __atomic_store_n(&e->stage, (sccl_CUdeviceptr)0, __ATOMIC_RELEASE);
  __atomic_store_n(&e->retired, 0, __ATOMIC_RELEASE);
  e->retired_room = 0;
  for (int i = 0; i < 2; ++i)
    if (e->scratch[i]) cu->MemFree(e->scratch[i]);
  if (e->host) {
    if (e->host_registered) cu->MemHostUnregister(e->host);
    if (e->host_emulated) {
      sccl_emu_segment_free(e->host);
    } else {
      cu->MemFreeHost(e->host);
    }
  }
  e->counters = e->arrival = e->scratch[0] = e->scratch[1] = e->chain_counters = 0;
  e->host = NULL;
  e->stage_bytes = 0;
  e->scratch_released = 0;
}

/* Free reclaimable device staging buffers while the communicator is suspended (caller holds e->lock,
 * e->ctx is current, and pending eager work has already been synchronized). If a CUDA graph was ever
 * captured without stream-ordered graph staging, eager staging buffers may be referenced by captured
 * graphs and are kept; likewise scratch buffers are only released when NCCL_SUSPEND_MEM is requested
 * and no CUDA graph was ever captured. */
SCCL_INTERNAL void release_reclaimable_memory(sccl_engine *e, int release_scratch) {
  if (!cu) return;
  int captured = __atomic_load_n(&e->ever_captured, __ATOMIC_ACQUIRE);
  if (!captured || e->shared.graph_staging) {
    if (e->stage) {
      cu->MemFree(e->stage);
      __atomic_store_n(&e->stage, (sccl_CUdeviceptr)0, __ATOMIC_RELEASE);
    }
    e->stage_bytes = 0;
    for (int i = 0; i < e->retired; ++i)
      if (e->retired_stage[i]) cu->MemFree(e->retired_stage[i]);
    free(e->retired_stage);
    e->retired_stage = NULL;
    __atomic_store_n(&e->retired, 0, __ATOMIC_RELEASE);
    e->retired_room = 0;
    for (int d = 0; d < 2; ++d)
      for (int p = 0; p < e->world && p < MAX_WORLD; ++p) {
        p2p_channel *ch = &e->p2p_ch[d][p];
        if (ch->stage) {
          cu->MemFree(ch->stage);
          ch->stage = 0;
        }
        ch->stage_bytes = 0;
      }
  }
  if (release_scratch && !captured && e->world > 1) {
    for (int i = 0; i < 2; ++i)
      if (e->scratch[i]) {
        cu->MemFree(e->scratch[i]);
        e->scratch[i] = 0;
      }
    if (e->link_scratch) {
      cu->MemFree(e->link_scratch);
      e->link_scratch = 0;
    }
    e->scratch_released = 1;
  }
}

/* Re-allocate fixed scratch buffers that release_reclaimable_memory freed under NCCL_SUSPEND_MEM
 * (caller holds e->lock and e->ctx is current). Rolls back partial allocations on failure. */
SCCL_INTERNAL int restore_scratch_memory(sccl_engine *e, char *err, size_t len) {
  if (!e->scratch_released || e->world <= 1) {
    e->scratch_released = 0;
    return 0;
  }
  sccl_CUdeviceptr s0 = 0, s1 = 0, ls = 0;
  int need_link = e->link_on && e->shared.scatter_schedule != SCHEDULE_PIECES;
  if ((!e->scratch[0] && cuda_check(cu->MemAlloc(&s0, e->shared.slot_bytes), "restoring scratch[0]", err, len)) ||
      (!e->scratch[1] &&
       cuda_check(cu->MemAlloc(&s1, e->shared.slot_bytes * (uint64_t)e->world), "restoring scratch[1]", err, len)) ||
      (need_link && !e->link_scratch &&
       cuda_check(cu->MemAlloc(&ls, e->shared.link_tile), "restoring link scratch", err, len))) {
    if (ls) cu->MemFree(ls);
    if (s1) cu->MemFree(s1);
    if (s0) cu->MemFree(s0);
    return -1;
  }
  if (s0) e->scratch[0] = s0;
  if (s1) e->scratch[1] = s1;
  if (ls) e->link_scratch = ls;
  e->scratch_released = 0;
  return 0;
}


/* Room for one more buffer on the list of staging buffers kept until destroy (release_memory frees them):
 * work queued earlier and captured graphs may still use a buffer that a larger one replaced. */
SCCL_INTERNAL int reserve_retired(sccl_engine *e, char *err, size_t len) {
  if (e->retired < e->retired_room) return 0;
  int room = e->retired_room ? 2 * e->retired_room : 8;
  sccl_CUdeviceptr *grown = realloc(e->retired_stage, (size_t)room * sizeof *grown);
  if (!grown) {
    put_error(err, len, "out of host memory for the staging buffer list");
    return -1;
  }
  e->retired_stage = grown;
  e->retired_room = room;
  return 0;
}

SCCL_INTERNAL ncclResult_t stage_buffer(sccl_engine *e, uint64_t bytes, int capturing, sccl_CUstream stream,
                                 sccl_CUdeviceptr *out, char *err, size_t len) {
  if (bytes > e->stage_bytes && capturing) {
    if (!e->shared.graph_staging) {
      put_error(err, len, "a link or chain op on unaligned or overlapping buffers needs %" PRIu64 " bytes of "
                "staging, and this driver or device has no stream-ordered allocation for CUDA graph capture; "
                "issue one such call eagerly before capturing", bytes);
      return ncclInvalidUsage;
    }
    if (e->call_stage && e->call_stage_bytes < bytes) {
      if (cuda_check(cu->MemFreeAsync(e->call_stage, e->call_stage_stream), "freeing a graph staging allocation",
                     err, len))
        return ncclUnhandledCudaError;
      e->call_stage = 0;
    }
    if (!e->call_stage) {
      if (cuda_check(cu->MemAllocAsync(&e->call_stage, bytes, stream), "allocating graph staging", err, len)) {
        e->call_stage = 0;
        return ncclUnhandledCudaError;
      }
      e->call_stage_bytes = bytes;
      e->call_stage_stream = stream;
      atomic_fetch_add_explicit(&e->graph_staged, 1, memory_order_relaxed);
    }
    atomic_fetch_add_explicit(&e->link_staged, 1, memory_order_relaxed);
    *out = e->call_stage;
    return ncclSuccess;
  }
  if (bytes > e->stage_bytes) {
    if (e->stage && reserve_retired(e, err, len)) return ncclSystemError;
    uint64_t size = e->stage_bytes * 2 > bytes ? e->stage_bytes * 2 : bytes;
    sccl_CUdeviceptr fresh = 0;
    if (cuda_check(cu->MemAlloc(&fresh, size), "allocating the link staging buffer", err, len))
      return ncclUnhandledCudaError;
    if (e->stage) {
      e->retired_stage[e->retired] = e->stage;
      __atomic_store_n(&e->retired, e->retired + 1, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&e->stage, fresh, __ATOMIC_RELEASE);
    e->stage_bytes = size;
  }
  atomic_fetch_add_explicit(&e->link_staged, 1, memory_order_relaxed);
  *out = e->stage;
  return ncclSuccess;
}


ncclResult_t sccl_engine_mem_alloc(void **ptr, size_t size, char *err, size_t len) {
  *ptr = NULL;
  if (size == 0) return ncclSuccess;
  cu = sccl_cuda_get();
  if (!cu) {
    put_error(err, len, "ncclMemAlloc: %s", sccl_cuda_error());
    return ncclSystemError;
  }
  sccl_CUcontext ctx = NULL;
  if (cu->CtxGetCurrent(&ctx) != SCCL_CUDA_SUCCESS || !ctx) {
    ctx = sccl_engine_device_context(err, len);
    if (!ctx) return ncclInvalidUsage;
  }
  sccl_CUdeviceptr memory = 0;
  if (cuda_check(cu->MemAlloc(&memory, size), "ncclMemAlloc", err, len)) return ncclUnhandledCudaError;
  *ptr = (void *)(uintptr_t)memory;
  return ncclSuccess;
}

/* The memory is freed in the context it was allocated in (CU_POINTER_ATTRIBUTE_CONTEXT), made current for
 * the call, whatever context the calling thread has, if any. */
enum { SCCL_POINTER_ATTRIBUTE_CONTEXT = 1 };
ncclResult_t sccl_engine_mem_free(void *ptr, char *err, size_t len) {
  if (!ptr) return ncclSuccess;
  cu = sccl_cuda_get();
  if (!cu) {
    put_error(err, len, "ncclMemFree: %s", sccl_cuda_error());
    return ncclSystemError;
  }
  sccl_CUdeviceptr memory = (sccl_CUdeviceptr)(uintptr_t)ptr;
  sccl_CUcontext owner = NULL;
  if (cuda_check(cu->PointerGetAttribute(&owner, SCCL_POINTER_ATTRIBUTE_CONTEXT, memory),
                 "ncclMemFree: finding the memory's context", err, len))
    return ncclInvalidArgument;
  int pushed = owner && cu->CtxPushCurrent(owner) == SCCL_CUDA_SUCCESS;
  if (owner && !pushed) {
    put_error(err, len, "ncclMemFree: the memory's context cannot be made current");
    return ncclUnhandledCudaError;
  }
  ncclResult_t result = cuda_check(cu->MemFree(memory), "ncclMemFree", err, len) ? ncclUnhandledCudaError
                                                                                  : ncclSuccess;
  if (pushed) {
    sccl_CUcontext popped;
    cu->CtxPopCurrent(&popped);
  }
  return result;
}


/* Engines whose arena a kernel may still read: an abort found a launch still running. Each holds events
 * recorded behind its last launch and its channels' work; later creations and destroys retry them
 * (quarantine_reclaim) and free every engine whose events completed, or whose context is gone (and with it
 * every allocation and kernel). Engines kept because a queue pair or registration could not be released
 * are not quarantined here and stay allocated: such an object may still be written. */
static pthread_mutex_t quarantine_lock = PTHREAD_MUTEX_INITIALIZER;
static sccl_engine *quarantined;
static _Atomic uint64_t quarantined_bytes;

SCCL_INTERNAL void quarantine_reclaim(void) {
  if (!cu) return;
  pthread_mutex_lock(&quarantine_lock);
  for (sccl_engine **at = &quarantined; *at;) {
    sccl_engine *e = *at;
    int pushed = cu->CtxPushCurrent(e->ctx) == SCCL_CUDA_SUCCESS, done = 1;
    if (pushed && __atomic_load_n(&e->ever_captured, __ATOMIC_ACQUIRE)) {
      /* Captured CUDA graphs hold raw pointers to this engine's arenas and device control
       * counters and may replay on any stream while e->ctx lives; wait until context destruction. */
      done = 0;
    }
    for (int i = 0; pushed && done && i < e->quarantine_events; ++i)
      done = cu->EventQuery(e->quarantine_done[i]) == SCCL_CUDA_SUCCESS;
    if (!done) {
      sccl_CUcontext popped;
      cu->CtxPopCurrent(&popped);
      at = &e->quarantine_next;
      continue;
    }
    *at = e->quarantine_next;
    atomic_fetch_sub_explicit(&quarantined_bytes, e->quarantine_bytes, memory_order_relaxed);
    if (pushed) {
      for (int i = 0; i < e->quarantine_events; ++i) cu->EventDestroy(e->quarantine_done[i]);
      if (e->order_event) cu->EventDestroy(e->order_event);
      p2p_close(e, 1);
      release_memory(e);
      if (e->kp_held) sccl_kp_release(e->ctx, 1);
      sccl_CUcontext popped;
      cu->CtxPopCurrent(&popped);
    } else {
      /* The context is gone, and with it every device allocation and kernel: only host bookkeeping. */
      free(e->retired_stage);
      if (e->host && e->host_emulated) sccl_emu_segment_free(e->host);
      if (e->p2p_host && e->p2p_host_emulated) sccl_emu_segment_free(e->p2p_host);
      if (e->kp_held) sccl_kp_release(e->ctx, 0);
    }
    free(e);
  }
  pthread_mutex_unlock(&quarantine_lock);
}

/* With the engine's context current: record the events quarantine_reclaim waits for (behind the last
 * launch and every channel stream) and put the engine on the quarantine list. 0 when an event could not be
 * made: the engine then stays allocated without a retry. */
SCCL_INTERNAL int quarantine_add(sccl_engine *e) {
  e->quarantine_events = 0;
  if (!__atomic_load_n(&e->ever_captured, __ATOMIC_ACQUIRE)) {
    int n = 0;
    sccl_CUstream streams[1 + 2 * MAX_WORLD];
    if (e->have_last) streams[n++] = e->last_stream;
    for (int d = 0; d < 2; ++d)
      for (int p = 0; p < e->world && p < MAX_WORLD; ++p)
        if (e->p2p_ch[d][p].stream) streams[n++] = e->p2p_ch[d][p].stream;
    for (int i = 0; i < n; ++i) {
      if (cu->EventCreate(&e->quarantine_done[i], SCCL_CU_EVENT_DISABLE_TIMING) != SCCL_CUDA_SUCCESS) return 0;
      e->quarantine_events = i + 1;
      if (cu->EventRecord(e->quarantine_done[i], streams[i]) != SCCL_CUDA_SUCCESS) return 0;
    }
  }
  e->quarantine_bytes = e->region_bytes + e->p2p_bytes + e->shared.slot_bytes * (uint64_t)(1 + e->world);
  atomic_fetch_add_explicit(&quarantined_bytes, e->quarantine_bytes, memory_order_relaxed);
  pthread_mutex_lock(&quarantine_lock);
  e->quarantine_next = quarantined;
  quarantined = e;
  pthread_mutex_unlock(&quarantine_lock);
  return 1;
}


SCCL_INTERNAL sccl_CUresult copy_async(sccl_engine *e, sccl_CUdeviceptr dst, sccl_CUdeviceptr src, size_t bytes,
                                       sccl_CUstream stream) {
  atomic_fetch_add_explicit(&e->local_copies, 1, memory_order_relaxed);
  return cu->MemcpyDtoDAsync(dst, src, bytes, stream);
}

SCCL_INTERNAL uint64_t sccl_quarantined_bytes(void) {
  return atomic_load_explicit(&quarantined_bytes, memory_order_relaxed);
}
