/* Engine point-to-point channels, health, ops, fail-stop watcher, and companion bridge. */
#include "engine_internal.h"

/* -- point-to-point channels: context ------------------------------------------------------------------

 * A communicator of three or more ranks created with LIBSIRCL_P2P_CHANNELS=on carries ncclSend and ncclRecv
 * between its ranks on SIRCL's point-to-point channels: SIRCL's native library (sircl_p2p_proxy.c, its own
 * arena, queue pairs and progress thread, nothing shared with the collective session's sequence) and the
 * point-to-point pack's kernels. Every ordered pair of ranks with a channel is a first-in first-out channel:
 * the k-th send from rank a to rank b matches b's k-th receive from a. The context is created with the
 * communicator, inside its setup exchanges, because connecting it is collective: every rank's connection
 * record is validated against every other's (geometry and a symmetric channel table) and every rank connects
 * every lane of each of its channels. A first ncclSend or ncclRecv involves two ranks only, so a context made
 * then could not take that agreement; LIBSIRCL_P2P_CHANNELS off (the default) leaves the communicator
 * without the arena, queue pairs and thread. */

/* Release the channel context: stop its progress thread and release its verbs objects, then, with
 * `free_memory` and when every verbs object was released, the arena, streams, events and staging buffers.
 * Returns the number of verbs calls that failed; the arena then stays allocated, since a queue pair or
 * registration that survived may still be written. */
SCCL_INTERNAL int p2p_close(sccl_engine *e, int free_memory) {
  int unreleased = 0;
  if (e->p2p) {
    unreleased = e->p2p_transport->destroy(e->p2p);
    e->p2p = NULL;
  }
  if (!free_memory || unreleased || !cu) return unreleased;
  for (int d = 0; d < 2; ++d)
    for (int p = 0; p < MAX_WORLD; ++p) {
      p2p_channel *ch = &e->p2p_ch[d][p];
      if (ch->stream) cu->StreamDestroy(ch->stream);
      if (ch->done) cu->EventDestroy(ch->done);
      if (ch->stage) cu->MemFree(ch->stage);
      ch->stream = NULL;
      ch->done = NULL;
      ch->stage = 0;
    }
  if (e->p2p_ready) cu->EventDestroy(e->p2p_ready);
  e->p2p_ready = NULL;
  if (e->p2p_counters) cu->MemFree(e->p2p_counters);
  e->p2p_counters = 0;
  if (e->p2p_host) {
    if (e->p2p_host_registered) cu->MemHostUnregister(e->p2p_host);
    if (e->p2p_host_emulated) {
      sccl_emu_segment_free(e->p2p_host);
    } else {
      cu->MemFreeHost(e->p2p_host);
    }
  }
  e->p2p_host = NULL;
  e->p2p_ctrl = NULL;
  return 0;
}

/* Stop the point-to-point channels so that every peer learns of it: poison the control line, so this rank's
 * channel kernels return and its progress thread takes its failure path, which writes an abort notice into
 * every peer's abort word (SIRCL's post_aborts); wait up to P2P_NOTICE_WAIT_NS for the thread to report the
 * failure, then stop it, which joins it after the notices were posted. A thread that has not reported by
 * then is stopped without notices; peers then fall back to their own wait limits. Not after the progress
 * thread was stopped (teardown_stop), when no thread is left to post. */
enum { P2P_NOTICE_WAIT_NS = 50000000 };
SCCL_INTERNAL void p2p_stop_with_notices(sccl_engine *e, const char *why) {
  if (!e->p2p || !e->p2p_ctrl || e->stopped) return;
  p2p_fault(e, why);
  uint64_t until = monotonic_ns() + P2P_NOTICE_WAIT_NS;
  const struct timespec pause = {0, 100000};
  while (!e->p2p_transport->failed(e->p2p) && monotonic_ns() < until) nanosleep(&pause, NULL);
  e->p2p_transport->stop(e->p2p);
}

/* Stop the collective proxy so every peer learns of a local abort or fatal failure: write this rank's
 * abort word (rank + 1) into the control line, wait up to P2P_NOTICE_WAIT_NS for the progress thread
 * to post peer abort notices and fail, then stop it. */
SCCL_INTERNAL void roce_stop_with_notices(sccl_engine *e) {
  if (!e->proxy || !e->ctrl || e->stopped) return;
  __atomic_store_n((uint32_t *)&e->ctrl[CTRL_ABORT], (uint32_t)e->rank + 1u, __ATOMIC_RELEASE);
  uint64_t until = monotonic_ns() + P2P_NOTICE_WAIT_NS;
  const struct timespec pause = {0, 100000};
  while (!e->transport->failed(e->proxy) && monotonic_ns() < until) nanosleep(&pause, NULL);
  e->transport->stop(e->proxy);
}

/* After the first setup exchange gave every rank's p2p_out: ranks a and b have a channel when each one's lanes
 * toward the other can carry items, so every rank derives the same table. A rank without a channel still
 * opens a context (every rank's connection record is validated together); when no pair of the group has one,
 * no rank opens a context. The arena (control line, then one block per rank: SIRCL's p2p_layout) is pinned
 * host memory that the GPU addresses and every RDMA device registers, zeroed: every tag word starts at 0 and
 * the first item's tag is 1. */
SCCL_INTERNAL int p2p_open(sccl_engine *e, const route_table *routes, char *err, size_t len) {
  const shared_settings *s = &e->shared;
  int any = 0;
  e->p2p_channels = 0;
  for (int a = 0; a < e->world; ++a)
    for (int b = 0; b < e->world; ++b)
      if (a != b && (e->p2p_masks[a] >> b & 1u) && (e->p2p_masks[b] >> a & 1u)) {
        any = 1;
        if (a == e->rank) e->p2p_channels |= 1u << b;
      }
  if (!any) return 0;
  if (e->p2p_transport->layout(e->world, e->lanes, (int)s->p2p_slots, s->p2p_slot_bytes, e->p2p_layout) != 0) {
    put_error(err, len, "the point-to-point native layer refused %d ranks, %d lanes and %u slots of %" PRIu64
              " bytes", e->world, e->lanes, s->p2p_slots, s->p2p_slot_bytes);
    return -1;
  }
  e->p2p_bytes = e->p2p_layout[P2P_L_TOTAL];
  if (e->transport == &emulation_ops) {
    e->p2p_host = sccl_emu_segment_alloc(e->p2p_bytes, err, len);
    if (!e->p2p_host) return -1;
    e->p2p_host_emulated = 1;
    if (cuda_check(cu->MemHostRegister(e->p2p_host, e->p2p_bytes,
                                       SCCL_CU_MEMHOSTREGISTER_PORTABLE | SCCL_CU_MEMHOSTREGISTER_DEVICEMAP),
                   "registering the emulated point-to-point arena with CUDA", err, len))
      return -1;
    e->p2p_host_registered = 1;
  } else {
    void *host = NULL;
    if (cuda_check(cu->MemHostAlloc(&host, e->p2p_bytes, SCCL_CU_MEMHOSTALLOC_PORTABLE | SCCL_CU_MEMHOSTALLOC_DEVICEMAP),
                   "allocating the pinned point-to-point arena", err, len))
      return -1;
    e->p2p_host = host;
    memset(e->p2p_host, 0, e->p2p_bytes);
  }
  if (cuda_check(cu->MemHostGetDevicePointer(&e->p2p_dev, e->p2p_host, 0), "mapping the point-to-point arena", err,
                 len))
    return -1;
  uint32_t counter_zeros[2 * MAX_WORLD * 2] = {0};
  if (cuda_check(cu->MemAlloc(&e->p2p_counters, sizeof counter_zeros), "allocating the point-to-point counters", err,
                 len) ||
      cuda_check(cu->MemcpyHtoD(e->p2p_counters, counter_zeros, sizeof counter_zeros),
                 "zeroing the point-to-point counters", err, len))
    return -1;
  e->p2p_ctrl = (volatile uint32_t *)e->p2p_host;
  uint32_t p2p_wait = __atomic_load_n(&e->serving, __ATOMIC_ACQUIRE) ? s->serving_wait_us : s->startup_wait_us;
  __atomic_store_n((uint32_t *)&e->p2p_ctrl[P2P_C_WAIT_LIMIT_US], p2p_wait, __ATOMIC_RELEASE);
  if (sccl_kp_p2p_function(e->ctx, 1, (int)s->p2p_unroll, &e->p2p_fn[1]) ||
      sccl_kp_p2p_function(e->ctx, 0, (int)s->p2p_unroll, &e->p2p_fn[0])) {
    put_error(err, len, "%s", sccl_kp_error());
    return -1;
  }
  if (cuda_check(cu->EventCreate(&e->p2p_ready, SCCL_CU_EVENT_DISABLE_TIMING), "creating the point-to-point "
                 "order event", err, len))
    return -1;
  /* Eagerly create every enabled channel's stream and join event here (outside CUDA graph capture), so a
   * first send or receive inside a CUDA graph capture never creates CUDA objects. */
  for (int d = 0; d < 2; ++d)
    for (int p = 0; p < e->world; ++p) {
      if (!(e->p2p_channels >> p & 1u)) continue;
      p2p_channel *ch = &e->p2p_ch[d][p];
      if (cuda_check(cu->StreamCreate(&ch->stream, SCCL_CU_STREAM_NON_BLOCKING),
                     "creating a point-to-point channel stream", err, len)) {
        ch->stream = NULL;
        return -1;
      }
      if (cuda_check(cu->EventCreate(&ch->done, SCCL_CU_EVENT_DISABLE_TIMING),
                     "creating a point-to-point channel event", err, len)) {
        ch->done = NULL;
        return -1;
      }
    }
  const char *names[MAX_DEVICES];
  for (int d = 0; d < routes->n_devices; ++d) names[d] = routes->devices[d];
  int lane_devices[MAX_WORLD * MAX_LANES], channels[MAX_WORLD];
  for (int p = 0; p < e->world; ++p) {
    channels[p] = (int)(e->p2p_channels >> p & 1u);
    for (int l = 0; l < e->lanes; ++l) lane_devices[p * e->lanes + l] = channels[p] ? routes->lane_device[p][l] : -1;
  }
  char native[512] = {0};
  e->p2p = e->p2p_transport->create(e->world, e->rank, names, routes->n_devices, lane_devices, e->lanes,
                                    routes->gid_index, e->traffic_class, channels, e->p2p_host, e->p2p_bytes,
                                    (int)s->p2p_slots, s->p2p_slot_bytes, native, sizeof native);
  if (!e->p2p) {
    put_error(err, len, "point-to-point native setup: %s", native);
    return -1;
  }
#ifdef SCCL_P2P_LOCAL_FEATURES
  if (!(e->p2p_transport->local_features() & 1u)) {
    put_error(err, len, "the point-to-point native library's p2p_destroy does not count failed verbs calls "
                        "(p2p_local_features bit 0)");
    return -1;
  }
#endif
  return 0;
}

/* The windows of this rank's lanes toward its channels' peers (none toward a rank without a channel, which
 * the native layer refuses), set before the channels' progress thread starts. */
SCCL_INTERNAL int p2p_apply_windows(sccl_engine *e) {
  if (!e->p2p_windowed) return 0;
  uint32_t table[MAX_WORLD * MAX_LANES] = {0};
  for (int p = 0; p < e->world; ++p)
    for (int l = 0; l < e->lanes; ++l)
      table[p * e->lanes + l] = (e->p2p_channels >> p & 1u) ? e->p2p_window[p][l] : 0;
  return e->p2p_transport->set_windows(e->p2p, table, e->shared.p2p_chunk);
}

/* One all-gather round of fixed-size records; returns the records or NULL. */

/* -- fail-stop ----------------------------------------------------------------------------------- */

/* LIBSIRCL_FAIL_STOP=1 (or abort) ends the process at the first asynchronous error (a flag wait that timed
 * out, a failed progress thread, a failed point-to-point channel) of any watched communicator of two or more
 * ranks: it writes the error to stderr and the communicator's receipt, then ends the process, with 1 at once
 * with exit status FAIL_STOP_STATUS (_exit: no atexit handlers, no core dump, so the end is bounded), with
 * abort by abort() (SIGABRT; the system's core-dump handling may delay the end). The error is found by
 * whichever comes first:
 *  - the watcher thread, which checks every watched communicator every LIBSIRCL_FAIL_STOP_POLL_MS (default
 *    FAIL_STOP_POLL_MS), so a caller that only checks the codes of enqueue calls cannot keep using a failed
 *    collective's output beyond the wait limit plus one poll;
 *  - a library call through which the caller would learn of it: ncclCommGetAsyncError and the checks of
 *    collective and point-to-point enqueues and of ncclCommFinalize (sccl_engine_async_error), and
 *    ncclCommDestroy and ncclCommAbort (watch_remove checks once more before the communicator leaves the
 *    list). A caller that reads the error and destroys the communicator within one poll still ends here.
 * A caller that reads the output within one poll after its stream wait returns, without calling the
 * library, can still read it. A communicator joins the list when its creation succeeds and leaves it before
 * destroy or abort releases anything (under watch_lock, which every check holds); library unload stops the
 * watcher first. Receipts (sccl_engine_receipt) read the error without ending the process. */
enum { FAIL_STOP_POLL_MS = 5, FAIL_STOP_STATUS = 70 };
static pthread_mutex_t watch_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t watch_wake; /* on CLOCK_MONOTONIC; initialized by watch_cond_init */
static sccl_engine *watch_list;
static pthread_t watcher;
static int watcher_started;
static atomic_int watcher_stop;
static atomic_int watch_poll_ms = FAIL_STOP_POLL_MS;
/* The line names the time twice: the wall clock for logs, and CLOCK_MONOTONIC (the clock of the host's own
 * timeouts and of Python's time.monotonic), which a stepped wall clock (a VM's time synchronization) does
 * not move; and what found the error. */
/* fail_stop's backstop: whatever the steps before _exit wait for (a stalled stderr pipe, a receipt or link
 * dump on a stalled filesystem, a FIFO without a reader), the process ends FAIL_STOP_BACKSTOP_MS after
 * fail_stop began, with the fail-stop status. */
enum { FAIL_STOP_BACKSTOP_MS = 1000 };
static void *fail_stop_backstop(void *unused) {
  (void)unused;
  const struct timespec delay = {FAIL_STOP_BACKSTOP_MS / 1000, (FAIL_STOP_BACKSTOP_MS % 1000) * 1000000L};
  nanosleep(&delay, NULL);
  _exit(FAIL_STOP_STATUS);
  return NULL;
}

static void fail_stop(sccl_engine *e, const char *found_by, const char *message) {
  /* The backstop first, before any step that can block. A failure to start it leaves the steps unbounded,
   * as they are without it. */
  pthread_t backstop;
  pthread_attr_t attributes;
  if (!pthread_attr_init(&attributes)) {
    pthread_attr_setdetachstate(&attributes, PTHREAD_CREATE_DETACHED);
    (void)pthread_create(&backstop, &attributes, fail_stop_backstop, NULL);
    pthread_attr_destroy(&attributes);
  }
  /* Before the process ends, both progress threads post their abort notices, so peers stop
   * now instead of waiting out their wait limits (bounded; see p2p_stop_with_notices / roce_stop_with_notices). */
  p2p_stop_with_notices(e, message);
  roce_stop_with_notices(e);
  char line[1200];
  uint64_t now = realtime_ns(), mono = monotonic_ns();
  int n = snprintf(line, sizeof line,
                   "libsircl: LIBSIRCL_FAIL_STOP: ending the process at %" PRIu64 ".%03u (Unix time; "
                   "CLOCK_MONOTONIC %" PRIu64 ".%03u s) on an asynchronous error of communicator %d (rank %d of "
                   "%d, found by %s): %s\n",
                   now / 1000000000u, (unsigned)(now % 1000000000u / 1000000u), mono / 1000000000u,
                   (unsigned)(mono % 1000000000u / 1000000u), e->receipt_id, e->rank, e->world, found_by, message);
  if (n < 0) n = 0;
  if (n > (int)sizeof line - 1) n = (int)sizeof line - 1;
  if (write(STDERR_FILENO, line, (size_t)n) < 0) {
    /* Nothing else can report it; the process ends either way. */
  }
  write_receipt(e);
  if (e->fail_stop == FAIL_STOP_ABORT) abort();
  _exit(FAIL_STOP_STATUS);
}

/* With watch_lock held: ends the process when the watched communicator has an asynchronous error. */
static void fail_stop_check_locked(sccl_engine *e, const char *found_by) {
  char message[900];
  if (e->watched && session_error(e, message, sizeof message) != ncclSuccess) fail_stop(e, found_by, message);
}

static void *fail_stop_watch(void *unused) {
  (void)unused;
  pthread_mutex_lock(&watch_lock);
  while (!atomic_load(&watcher_stop)) {
    struct timespec until;
    clock_gettime(CLOCK_MONOTONIC, &until);
    long ms = atomic_load(&watch_poll_ms);
    until.tv_sec += ms / 1000;
    until.tv_nsec += (ms % 1000) * 1000000L;
    if (until.tv_nsec >= 1000000000L) {
      until.tv_sec += 1;
      until.tv_nsec -= 1000000000L;
    }
    /* Returns at the poll period, or at once when unload stops the watcher. */
    pthread_cond_timedwait(&watch_wake, &watch_lock, &until);
    for (sccl_engine *e = watch_list; e && !atomic_load(&watcher_stop); e = e->watch_next)
      fail_stop_check_locked(e, "the watcher");
  }
  pthread_mutex_unlock(&watch_lock);
  return NULL;
}

static void watch_cond_init(void) {
  pthread_condattr_t attr;
  pthread_condattr_init(&attr);
  pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
  pthread_cond_init(&watch_wake, &attr);
  pthread_condattr_destroy(&attr);
}

/* A forked child has no watcher thread and none of the parent's communicators (they are invalid there):
 * it starts empty, and its first communicator that asks for fail-stop starts its own watcher. */
static void watch_after_fork(void) {
  pthread_mutex_init(&watch_lock, NULL);
  watch_cond_init();
  watch_list = NULL;
  watcher_started = 0;
}

static void watch_once(void) {
  watch_cond_init();
  pthread_atfork(NULL, NULL, watch_after_fork);
}

/* The watcher, started by the first communicator that asks for it, before the setup verdict (so a rank
 * that cannot start it fails setup with every other rank). LIBSIRCL_FAIL_STOP_POLL_MS sets its period. */
SCCL_INTERNAL int watch_start(char *err, size_t len) {
  uint64_t poll;
  if (env_u64("LIBSIRCL_FAIL_STOP_POLL_MS", FAIL_STOP_POLL_MS, 1, 3600000, &poll, err, len)) return -1;
  static pthread_once_t once = PTHREAD_ONCE_INIT;
  pthread_once(&once, watch_once);
  pthread_mutex_lock(&watch_lock);
  atomic_store(&watch_poll_ms, (int)poll);
  int rc = watcher_started || atomic_load(&watcher_stop) ? 0 : pthread_create(&watcher, NULL, fail_stop_watch, NULL);
  if (!rc) watcher_started = 1;
  pthread_mutex_unlock(&watch_lock);
  if (rc) put_error(err, len, "LIBSIRCL_FAIL_STOP: starting the watcher thread: %s", strerror(rc));
  return rc ? -1 : 0;
}

SCCL_INTERNAL void watch_add(sccl_engine *e) {
  pthread_mutex_lock(&watch_lock);
  e->watch_next = watch_list;
  watch_list = e;
  e->watched = 1;
  pthread_mutex_unlock(&watch_lock);
}

/* Before destroy or abort releases anything: an asynchronous error that arose while the communicator was
 * watched ends the process here even when the watcher has not polled since. */
SCCL_INTERNAL void watch_remove(sccl_engine *e) {
  if (!e->fail_stop) return;
  pthread_mutex_lock(&watch_lock);
  fail_stop_check_locked(e, "ncclCommDestroy or ncclCommAbort");
  for (sccl_engine **at = &watch_list; *at; at = &(*at)->watch_next)
    if (*at == e) {
      *at = e->watch_next;
      break;
    }
  e->watched = 0;
  pthread_mutex_unlock(&watch_lock);
}

/* A library call that reports the asynchronous error to its caller ends the process first. */
SCCL_INTERNAL void fail_stop_observed(sccl_engine *e, const char *message) {
  if (!e->fail_stop) return;
  pthread_mutex_lock(&watch_lock);
  if (e->watched) fail_stop(e, "a library call", message);
  pthread_mutex_unlock(&watch_lock);
}

void sccl_engine_fail_stop_shutdown(void) {
  pthread_mutex_lock(&watch_lock);
  int started = watcher_started;
  atomic_store(&watcher_stop, 1);
  for (sccl_engine *e = watch_list; e; e = e->watch_next) e->watched = 0;
  watch_list = NULL;
  if (started) pthread_cond_signal(&watch_wake);
  pthread_mutex_unlock(&watch_lock);
  if (started) pthread_join(watcher, NULL);
}


/* A point-to-point header in words (SIRCL's protocol.describe_header). */
static void describe_header(uint32_t word, char *out, size_t len) {
  int n = snprintf(out, len, "%u bytes", word & P2P_HEADER_BYTES);
  if ((word & P2P_HEADER_LAST) && n >= 0 && (size_t)n < len) {
    if (word & 15u)
      snprintf(out + n, len - (size_t)n, ", last item of a message of 16k+%u bytes", word & 15u);
    else
      snprintf(out + n, len - (size_t)n, ", last item");
  }
}

/* The channels' failure: a failed progress thread (its own completion error, or a peer's abort notice) or a
 * kernel's record in the control line, as SIRCL's session describes them; ncclSuccess when healthy. */
SCCL_INTERNAL ncclResult_t p2p_health(sccl_engine *e, char *message, size_t len) {
  if (!e->p2p_ctrl) return ncclSuccess;
  uint32_t tag = __atomic_load_n((const uint32_t *)&e->p2p_ctrl[P2P_C_ERROR_TAG], __ATOMIC_ACQUIRE);
  uint32_t poison = __atomic_load_n((const uint32_t *)&e->p2p_ctrl[P2P_C_POISON], __ATOMIC_ACQUIRE);
  int failed = e->p2p && e->p2p_transport->failed(e->p2p);
  if (!tag && !poison && !failed) return ncclSuccess;
  char kernel[400] = {0};
  ncclResult_t code = ncclRemoteError;
  int serving = __atomic_load_n(&e->serving, __ATOMIC_ACQUIRE);
  double limit = (serving ? e->shared.serving_wait_us : e->shared.startup_wait_us) / 1e6;
  const char *regime = serving ? "serving" : "startup";
  int has_fault = __atomic_load_n(&e->p2p_fault_state, __ATOMIC_ACQUIRE) == 2;
  if (tag) {
    uint32_t kind = e->p2p_ctrl[P2P_C_ERROR_KIND], peer = e->p2p_ctrl[P2P_C_ERROR_PEER];
    uint32_t lane = e->p2p_ctrl[P2P_C_ERROR_LANE], item = tag - 1u;
    if (kind == P2P_KIND_FLAG) {
      snprintf(kernel, sizeof kernel, "a receive timed out waiting for item %u from rank %u lane %u (wait limit "
               "%.6g s, %s regime)", item, peer, lane, limit, regime);
    } else if (kind == P2P_KIND_SLOT) {
      snprintf(kernel, sizeof kernel, "a send timed out waiting for a free slot for item %u toward rank %u: rank "
               "%u did not receive the earlier items (wait limit %.6g s, %s regime)", item, peer, peer, limit, regime);
    } else if (kind == P2P_KIND_SIZE) {
      char expected[96], got[96];
      describe_header(e->p2p_ctrl[P2P_C_ERROR_EXPECTED], expected, sizeof expected);
      describe_header(e->p2p_ctrl[P2P_C_ERROR_GOT], got, sizeof got);
      snprintf(kernel, sizeof kernel, "received item %u from rank %u as %s, but the receive expected %s: the two "
               "ranks issued messages of different sizes on this channel", item, peer, got, expected);
      code = ncclInvalidUsage;
    } else {
      snprintf(kernel, sizeof kernel, "a kernel stopped (error kind %u)", kind);
    }
  } else if (has_fault) {
    snprintf(kernel, sizeof kernel, "a channel op could not be enqueued: %s", e->p2p_fault);
    code = ncclUnhandledCudaError;
  }
  if (failed) {
    if (!tag && !has_fault && !e->p2p_transport->stat(e->p2p, P2P_STAT_ABORT_FROM)) code = ncclSystemError;
    put_error(message, len, "rank %d: point-to-point channels failed: %s%s%s", e->rank, e->p2p_transport->error(e->p2p),
              kernel[0] ? "; on this rank " : "", kernel);
  } else {
    put_error(message, len, "rank %d: point-to-point channels: %s; the channels are poisoned and received data is "
              "untrustworthy", e->rank, kernel[0] ? kernel : "poisoned");
  }
  return code;
}


/* -- point-to-point channels: ops ---------------------------------------------------------------------- */

/* Why rank `peer` has no channel with this rank (NULL when it has one). The channel table and
 * LIBSIRCL_P2P_CHANNELS are the same on every rank, so a call refused here is refused on its peer too. */
static const char *p2p_refusal(const sccl_engine *e, int peer, char *out, size_t len) {
  if (!e->shared.p2p_on) {
    snprintf(out, len, "point-to-point between ranks of a communicator of %d ranks runs on SIRCL's point-to-point "
             "channels, and this communicator was created without them: set LIBSIRCL_P2P_CHANNELS=on on every "
             "rank before creating it", e->world);
    return out;
  }
  if (e->p2p && (e->p2p_channels >> peer & 1u)) return NULL;
  if (e->shared.ring_only && peer != e->ring_prev && peer != e->ring_next) {
    snprintf(out, len, "no point-to-point channel with rank %d (position %d): LIBSIRCL_RING_ONLY=1 connects only "
             "ring neighbors", peer, e->positions[peer]);
    return out;
  }
  if (!(e->p2p_masks[e->rank] >> peer & 1u)) {
    int lane = 0;
    while (lane < e->lanes - 1 && !(e->forward[peer][lane] && !e->p2p_window[peer][lane])) ++lane;
    snprintf(out, len, "no point-to-point channel with rank %d (position %d): this rank's lane %d toward it crosses "
             "relays (LIBSIRCL_FORWARD_WINDOWS) and LIBSIRCL_P2P_WINDOWS gives it no window", peer,
             e->positions[peer], lane);
  } else {
    snprintf(out, len, "no point-to-point channel with rank %d (position %d): a lane of that rank toward this one "
             "crosses relays and its LIBSIRCL_P2P_WINDOWS gives it no window", peer, e->positions[peer]);
  }
  return out;
}

/* Poison the channels after a failure to enqueue a channel op: this rank's item counters may no longer match
 * its peers', so the progress thread stops every rank's channels (the abort notices) instead of letting a
 * later message land in the wrong receive. */
SCCL_INTERNAL void p2p_fault(sccl_engine *e, const char *why) {
  if (!e->p2p_ctrl) return;
  int expected = 0;
  if (__atomic_compare_exchange_n(&e->p2p_fault_state, &expected, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
    snprintf(e->p2p_fault, sizeof e->p2p_fault, "%s", why && *why ? why : "unknown failure");
    __atomic_store_n(&e->p2p_fault_state, 2, __ATOMIC_RELEASE);
  }
  __atomic_store_n((uint32_t *)&e->p2p_ctrl[P2P_C_POISON], 1u, __ATOMIC_RELEASE);
}

/* The channel's stream (non-blocking, so it never waits for the legacy default stream) and join event,
 * created on first use. */
static ncclResult_t p2p_channel_ready(sccl_engine *e, p2p_channel *ch, char *err, size_t len) {
  (void)e;
  if (!ch->stream && cuda_check(cu->StreamCreate(&ch->stream, SCCL_CU_STREAM_NON_BLOCKING),
                                "creating a point-to-point channel stream", err, len)) {
    ch->stream = NULL;
    return ncclUnhandledCudaError;
  }
  if (!ch->done && cuda_check(cu->EventCreate(&ch->done, SCCL_CU_EVENT_DISABLE_TIMING),
                              "creating a point-to-point channel event", err, len)) {
    ch->done = NULL;
    return ncclUnhandledCudaError;
  }
  return ncclSuccess;
}

/* A staging buffer of `bytes` on the channel's stream, for a message that is not 16-byte aligned or not whole
 * packs (SIRCL's session stages these too): a stream-ordered allocation that the caller frees on the stream
 * after the launch where the driver and device have them (`*ordered` set), else the channel's own buffer,
 * grown when too small (the old one is kept until destroy: work queued on the stream may still use it). Under
 * CUDA graph capture without stream-ordered allocation, a size larger than the channel's existing buffer is
 * refused until an eager call grows it. */
static ncclResult_t p2p_stage(sccl_engine *e, p2p_channel *ch, uint64_t bytes, int capturing, sccl_CUdeviceptr *out,
                              int *ordered, char *err, size_t len) {
  *ordered = 0;
  if (e->shared.graph_staging) {
    if (cuda_check(cu->MemAllocAsync(out, bytes, ch->stream), "allocating point-to-point staging", err, len))
      return ncclUnhandledCudaError;
    *ordered = 1;
    return ncclSuccess;
  }
  if (bytes > ch->stage_bytes) {
    if (capturing) {
      put_error(err, len, "a point-to-point channel op on unaligned or non-pack-multiple buffers needs %" PRIu64
                " bytes of staging, and this driver or device has no stream-ordered allocation for CUDA graph "
                "capture; issue one such call eagerly before capturing", bytes);
      return ncclInvalidUsage;
    }
    if (ch->stage && reserve_retired(e, err, len)) return ncclSystemError;
    uint64_t size = ch->stage_bytes * 2 > bytes ? ch->stage_bytes * 2 : bytes;
    sccl_CUdeviceptr fresh = 0;
    if (cuda_check(cu->MemAlloc(&fresh, size), "allocating point-to-point staging", err, len))
      return ncclUnhandledCudaError;
    if (ch->stage) {
      e->retired_stage[e->retired] = ch->stage;
      __atomic_store_n(&e->retired, e->retired + 1, __ATOMIC_RELEASE);
    }
    ch->stage = fresh;
    ch->stage_bytes = size;
  }
  *out = ch->stage;
  return ncclSuccess;
}

/* One message on its channel's stream: items(n) items from the channel's device sequence counter (SIRCL's
 * protocol.items), one launch of min(SIRCL_P2P_BLOCKS, items) blocks; a buffer that is not 16-byte aligned or
 * not whole packs goes through staging (a send copies into it first, a receive lands in it and copies out).
 * The kernel reads and advances the channel's device counter on every execution (eager or CUDA-graph replay). */
static ncclResult_t p2p_launch(sccl_engine *e, int send, const sccl_p2p_op *op, int capturing, char *err, size_t len) {
  const shared_settings *s = &e->shared;
  p2p_channel *ch = &e->p2p_ch[send][op->peer];
  uint64_t n = op->bytes, padded = round_up(n, PACK);
  uint64_t items = padded ? (padded + s->p2p_slot_bytes - 1) / s->p2p_slot_bytes : 1;
  sccl_CUdeviceptr buffer = (sccl_CUdeviceptr)(uintptr_t)op->buff, data = buffer, stage = 0;
  int ordered = 0, direct = n == 0 || (buffer % PACK == 0 && n % PACK == 0);
  ncclResult_t result = ncclSuccess;
  if (!direct) {
    result = p2p_stage(e, ch, padded, capturing, &stage, &ordered, err, len);
    if (result != ncclSuccess) return result;
    if (send && cuda_check(copy_async(e, stage, buffer, n, ch->stream), "staging a channel send", err, len))
      result = ncclUnhandledCudaError;
    data = stage;
    atomic_fetch_add_explicit(&e->p2p_staged, 1, memory_order_relaxed);
  }
  sccl_p2p_args a;
  memset(&a, 0, sizeof a);
  a.data = data;
  a.block_base = e->p2p_dev + e->p2p_layout[P2P_L_CONTROL] + (uint64_t)op->peer * e->p2p_layout[P2P_L_BLOCK];
  a.ctrl_base = e->p2p_dev;
  a.slot_bytes = s->p2p_slot_bytes;
  a.counter_ptr = e->p2p_counters + (uint64_t)(send * MAX_WORLD + op->peer) * 8u;
  a.packs = (int32_t)(padded / PACK);
  a.tail = (int32_t)(n % PACK);
  a.items = (int32_t)items;
  a.peer = op->peer;
  a.slots = s->p2p_slots;
  a.lanes = (uint32_t)e->lanes;
  a.recv_off = e->p2p_layout[P2P_L_RECV];
  a.send_off = e->p2p_layout[P2P_L_SEND];
  a.flag_off = e->p2p_layout[P2P_L_FLAG];
  a.desc_off = e->p2p_layout[P2P_L_DESC];
  a.ready_off = e->p2p_layout[P2P_L_READY];
  a.consumed_off = e->p2p_layout[P2P_L_CONSUMED];
  a.sent_off = e->p2p_layout[P2P_L_SENT];
  unsigned grid = items < s->p2p_blocks ? (unsigned)items : s->p2p_blocks;
  if (result != ncclSuccess) {
    /* The staging copy failed: nothing launched. */
  } else if (cuda_check(sccl_kp_launch_p2p(e->p2p_fn[send], &a, grid, s->p2p_threads, ch->stream),
                        send ? "launching a channel send" : "launching a channel receive", err, len)) {
    result = ncclUnhandledCudaError;
  } else {
    atomic_fetch_add_explicit(&ch->messages, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&ch->bytes, n, memory_order_relaxed);
    atomic_fetch_add_explicit(&ch->items, items, memory_order_relaxed);
  }
  if (result == ncclSuccess && !direct && !send &&
      cuda_check(copy_async(e, buffer, stage, n, ch->stream), "placing a channel receive", err, len))
    result = ncclUnhandledCudaError;
  if (ordered) {
    sccl_CUresult freed = cu->MemFreeAsync(stage, ch->stream);
    if (freed != SCCL_CUDA_SUCCESS && result == ncclSuccess) {
      put_error(err, len, "freeing point-to-point staging: %s", sccl_cuda_result_text(freed));
      result = ncclUnhandledCudaError;
    }
  }
  return result;
}

/* The channel ops of one group (or one call outside a group) on `stream`: the sends, then the receives, each in
 * issue order on its channel's stream after `stream` reached the group (so a receive waiting for its peer holds
 * back nothing but later items of its own channel, and every send of the group is queued ahead of the group's
 * receives); then `stream` waits for every channel stream the group used, so later work on it, and the
 * stream's completion, follow the group's transfers. Under CUDA graph capture, the event fork/join captures
 * every channel stream's work into `stream`'s graph. A failure to enqueue poisons the channels. */
static ncclResult_t p2p_group(sccl_engine *e, const sccl_p2p_op *ops, unsigned count, int capturing,
                              sccl_CUstream stream, char *err, size_t len) {
  if (cuda_check(cu->EventRecord(e->p2p_ready, stream), "recording the point-to-point order event", err, len)) {
    p2p_fault(e, err);
    return ncclUnhandledCudaError;
  }
  ncclResult_t result = ncclSuccess;
  for (int send = 1; send >= 0 && result == ncclSuccess; --send)
    for (unsigned i = 0; i < count && result == ncclSuccess; ++i) {
      const sccl_p2p_op *op = &ops[i];
      if (op->send != send || op->peer == e->rank) continue;
      p2p_channel *ch = &e->p2p_ch[send][op->peer];
      result = p2p_channel_ready(e, ch, err, len);
      if (result == ncclSuccess && !ch->joined) {
        if (cuda_check(cu->StreamWaitEvent(ch->stream, e->p2p_ready, 0), "ordering a channel stream", err, len))
          result = ncclUnhandledCudaError;
        else
          ch->joined = 1;
      }
      if (result == ncclSuccess) result = p2p_launch(e, send, op, capturing, err, len);
    }
  for (int d = 0; d < 2; ++d)
    for (int p = 0; p < e->world; ++p) {
      p2p_channel *ch = &e->p2p_ch[d][p];
      if (!ch->joined) continue;
      ch->joined = 0;
      sccl_CUresult joined = cu->EventRecord(ch->done, ch->stream);
      if (joined == SCCL_CUDA_SUCCESS) joined = cu->StreamWaitEvent(stream, ch->done, 0);
      if (joined != SCCL_CUDA_SUCCESS && result == ncclSuccess) {
        put_error(err, len, "joining a channel stream: %s", sccl_cuda_result_text(joined));
        result = ncclUnhandledCudaError;
      }
    }
  if (result != ncclSuccess) p2p_fault(e, err);
  return result;
}

ncclResult_t sccl_engine_p2p(sccl_engine *e, const sccl_p2p_op *ops, unsigned count, char *err, size_t len) {
  if (!count) return ncclSuccess;
  sccl_CUstream stream = (sccl_CUstream)ops[0].stream;
  for (unsigned i = 0; i < count; ++i) {
    if ((sccl_CUstream)ops[i].stream != stream) {
      put_error(err, len, "%s: the point-to-point calls of one group on one communicator must use one stream",
                ops[i].send ? "ncclSend" : "ncclRecv");
      return ncclInvalidUsage;
    }
    char why[400];
    if (ops[i].peer != e->rank && e->world > 2 && p2p_refusal(e, ops[i].peer, why, sizeof why)) {
      atomic_fetch_add_explicit(&e->p2p_refused, 1, memory_order_relaxed);
      put_error(err, len, "%s to rank %d: %s", ops[i].send ? "ncclSend" : "ncclRecv", ops[i].peer, why);
      return ncclInvalidUsage;
    }
    if (ops[i].peer != e->rank && e->world > 2 && round_up(ops[i].bytes, PACK) / PACK > INT32_MAX) {
      put_error(err, len, "%s: a channel message carries at most %llu bytes", ops[i].send ? "ncclSend" : "ncclRecv",
                (unsigned long long)INT32_MAX * PACK);
      return ncclInvalidUsage;
    }
  }
  /* Calls to one peer match in issue order: the k-th send to the peer with the peer's k-th receive from
   * this rank. Exchange k pairs this rank's k-th send with its k-th receive. */
  enum { MAX_OPS = 1024 };
  if (count > MAX_OPS) {
    put_error(err, len, "ncclGroupEnd: more than %d point-to-point calls on one communicator in one group", MAX_OPS);
    return ncclInvalidUsage;
  }
  unsigned sends[2][MAX_OPS], recvs[2][MAX_OPS], nsend[2] = {0, 0}, nrecv[2] = {0, 0};
  for (unsigned i = 0; i < count; ++i) {
    int self = ops[i].peer == e->rank;
    if (ops[i].send)
      sends[self][nsend[self]++] = i;
    else
      recvs[self][nrecv[self]++] = i;
  }
  if (nsend[1] != nrecv[1]) {
    put_error(err, len, "ncclGroupEnd: %u sends to this rank itself and %u receives from it do not match", nsend[1],
              nrecv[1]);
    return ncclInvalidUsage;
  }
  for (unsigned k = 0; k < nsend[1]; ++k)
    if (ops[sends[1][k]].bytes != ops[recvs[1][k]].bytes) {
      put_error(err, len, "ncclGroupEnd: send %u to this rank itself carries %zu bytes, the receive %zu", k,
                ops[sends[1][k]].bytes, ops[recvs[1][k]].bytes);
      return ncclInvalidUsage;
    }
  /* A channel item's message is a pack count of the point-to-point kernels' int32 arguments. */
  for (unsigned i = 0; e->world > 2 && i < count; ++i)
    if (ops[i].peer != e->rank && !sccl_packs_fit(round_up(ops[i].bytes, PACK))) {
      put_error(err, len, "%s of %zu bytes: a point-to-point channel message holds at most %" PRIu64 " bytes",
                ops[i].send ? "ncclSend" : "ncclRecv", ops[i].bytes, (uint64_t)INT32_MAX * PACK);
      return ncclInvalidArgument;
    }
  char message[400];
  ncclResult_t health = sccl_engine_async_error(e, message, sizeof message);
  if (health != ncclSuccess) {
    put_error(err, len, "%s", message);
    return health;
  }
  call_state call;
  ncclResult_t result = begin_call(e, ops[0].send ? "ncclSend" : "ncclRecv", stream, &call, err, len);
  if (result != ncclSuccess) return result;
  /* Communicators of more than two ranks: the calls to other ranks as channel items (eager or CUDA-graph
   * captured; each channel advances its device sequence counter on every launch/replay), the sends to the
   * rank itself as copies. Pre-check graph staging without stream-ordered allocation before touching any
   * channel stream so a refusal never poisons the communicator. */
  if (e->world > 2 && nsend[0] + nrecv[0]) {
    if (call.capturing && !e->shared.graph_staging) {
      for (unsigned i = 0; i < count && result == ncclSuccess; ++i) {
        const sccl_p2p_op *op = &ops[i];
        if (op->peer == e->rank) continue;
        uint64_t n = op->bytes, padded = round_up(n, PACK);
        sccl_CUdeviceptr buffer = (sccl_CUdeviceptr)(uintptr_t)op->buff;
        int direct = n == 0 || (buffer % PACK == 0 && n % PACK == 0);
        if (!direct && padded > e->p2p_ch[op->send][op->peer].stage_bytes) {
          atomic_fetch_add_explicit(&e->p2p_refused, 1, memory_order_relaxed);
          put_error(err, len, "a point-to-point channel op on unaligned or non-pack-multiple buffers needs %" PRIu64
                    " bytes of staging, and this driver or device has no stream-ordered allocation for CUDA graph "
                    "capture; issue one such call eagerly before capturing", padded);
          result = ncclInvalidUsage;
        }
      }
    }
    if (result == ncclSuccess) result = p2p_group(e, ops, count, call.capturing, stream, err, len);
  }
  /* The all-to-all of two ranks as point-to-point calls (torch's pattern, and nccl-tests' below NCCL API
   * level 22800): one send to and one receive from the peer and one send to and receive from this rank
   * itself, every block `chunk` bytes, the two receive blocks adjacent in rank order and neither send block
   * overlapping their span. One pair exchange carries it, its local role copying the own block in parallel
   * with the transfer (as ncclAlltoAll's exchange does) instead of a copy ahead of the exchange. */
  int fused = 0;
  if (e->world == 2 && result == ncclSuccess && nsend[1] == 1 && nsend[0] == 1 && nrecv[0] == 1) {
    const sccl_p2p_op *own_send = &ops[sends[1][0]], *own_recv = &ops[recvs[1][0]];
    const sccl_p2p_op *peer_send = &ops[sends[0][0]], *peer_recv = &ops[recvs[0][0]];
    uint64_t chunk = peer_send->bytes, rank = (uint64_t)e->rank;
    sccl_CUdeviceptr sent = (sccl_CUdeviceptr)(uintptr_t)peer_send->buff;
    sccl_CUdeviceptr own_in = (sccl_CUdeviceptr)(uintptr_t)own_send->buff;
    sccl_CUdeviceptr own_out = (sccl_CUdeviceptr)(uintptr_t)own_recv->buff;
    sccl_CUdeviceptr peer_out = (sccl_CUdeviceptr)(uintptr_t)peer_recv->buff;
    sccl_CUdeviceptr base = own_out - rank * chunk;
    if (chunk && peer_recv->bytes == chunk && own_send->bytes == chunk && own_out >= rank * chunk &&
        peer_out == base + (1 - rank) * chunk && pair_exchange_ok(e, chunk) && base % PACK == 0 &&
        sent % PACK == 0 && own_in % PACK == 0 && !(sent < base + 2 * chunk && base < sent + chunk) &&
        (own_in == own_out || !(own_in < base + 2 * chunk && base < own_in + chunk))) {
      result = launch_exchange(e, sent, base, own_in != own_out ? own_in : 0, chunk, chunk, 0, -1, stream, err, len);
      if (result == ncclSuccess) atomic_fetch_add_explicit(&e->p2p_exchanges, 1, memory_order_relaxed);
      fused = 1;
    }
  }
  for (unsigned k = 0; !fused && result == ncclSuccess && k < nsend[1]; ++k) {
    const sccl_p2p_op *from = &ops[sends[1][k]], *to = &ops[recvs[1][k]];
    if (from->bytes && from->buff != to->buff &&
        cuda_check(copy_async(e, (sccl_CUdeviceptr)(uintptr_t)to->buff, (sccl_CUdeviceptr)(uintptr_t)from->buff,
                              from->bytes, stream),
                   "a send to this rank itself", err, len))
      result = ncclUnhandledCudaError;
  }
  unsigned exchanges = fused || e->world != 2 ? 0 : nsend[0] > nrecv[0] ? nsend[0] : nrecv[0];
  for (unsigned k = 0; result == ncclSuccess && k < exchanges; ++k) {
    const sccl_p2p_op *send = k < nsend[0] ? &ops[sends[0][k]] : NULL;
    const sccl_p2p_op *recv = k < nrecv[0] ? &ops[recvs[0][k]] : NULL;
    result = p2p_exchange(e, send ? (sccl_CUdeviceptr)(uintptr_t)send->buff : 0, send ? send->bytes : 0,
                      recv ? (sccl_CUdeviceptr)(uintptr_t)recv->buff : 0, recv ? recv->bytes : 0, call.capturing,
                      stream, err, len);
  }
  if (result == ncclSuccess) {
    for (unsigned i = 0; i < count; ++i) {
      atomic_fetch_add_explicit(ops[i].send ? &e->p2p_sends : &e->p2p_recvs, 1, memory_order_relaxed);
      atomic_fetch_add_explicit(ops[i].send ? &e->p2p_bytes_sent : &e->p2p_bytes_received, ops[i].bytes,
                                memory_order_relaxed);
    }
    if (call.capturing) atomic_fetch_add_explicit(&e->captured_calls, count, memory_order_relaxed);
  }
  return end_call(e, &call, result, err, len);
}

/* -- Generic P2P channel execution bridge for companion libraries ------------------------------------- */

ncclResult_t sccl_engine_p2p_channel_exec(sccl_engine *e, cudaStream_t stream_handle, const char *op_name,
                                          int min_world, int require_all_peers, unsigned counter_slot,
                                          sircl_p2p_channel_fn fn, void *user_ctx, char *err, size_t len) {
  const char *what = op_name && *op_name ? op_name : "sirclP2pChannelExec";
  if (!fn) {
    put_error(err, len, "%s: callback is NULL", what);
    return ncclInvalidArgument;
  }
  int min_w = min_world > 2 ? min_world : 2;
  if (e->world < min_w || !e->shared.p2p_on || !e->p2p) {
    put_error(err, len, "%s: requires a communicator of %d to %d ranks created with LIBSIRCL_P2P_CHANNELS=on", what,
              min_w, MAX_WORLD);
    return ncclInvalidUsage;
  }
  if (require_all_peers) {
    for (int p = 0; p < e->world; ++p) {
      if (p == e->rank) continue;
      char why[400];
      if (p2p_refusal(e, p, why, sizeof why)) {
        atomic_fetch_add_explicit(&e->p2p_refused, 1, memory_order_relaxed);
        put_error(err, len, "%s: rank %d: %s", what, p, why);
        return ncclInvalidUsage;
      }
    }
  }
  char message[400];
  ncclResult_t health = sccl_engine_async_error(e, message, sizeof message);
  if (health != ncclSuccess) {
    put_error(err, len, "%s", message);
    return health;
  }
  sccl_CUstream stream = (sccl_CUstream)stream_handle;
  call_state call;
  ncclResult_t result = begin_call(e, what, stream, &call, err, len);
  if (result != ncclSuccess) return result;
  sircl_p2p_channel_info info;
  memset(&info, 0, sizeof info);
  info.abi_version = SIRCL_P2P_CHANNEL_ABI_VERSION;
  info.struct_size = (uint32_t)sizeof info;
  info.cuda_ctx = (void *)e->ctx;
  info.device = e->device;
  info.world = e->world;
  info.rank = e->rank;
  info.lanes = e->lanes;
  info.slots = e->shared.p2p_slots;
  info.slot_bytes = e->shared.p2p_slot_bytes;
  info.p2p_dev = e->p2p_dev;
  info.p2p_counters = e->p2p_counters;
  info.layout_control = e->p2p_layout[P2P_L_CONTROL];
  info.layout_block = e->p2p_layout[P2P_L_BLOCK];
  info.recv_off = e->p2p_layout[P2P_L_RECV];
  info.send_off = e->p2p_layout[P2P_L_SEND];
  info.flag_off = e->p2p_layout[P2P_L_FLAG];
  info.desc_off = e->p2p_layout[P2P_L_DESC];
  info.ready_off = e->p2p_layout[P2P_L_READY];
  info.consumed_off = e->p2p_layout[P2P_L_CONSUMED];
  info.sent_off = e->p2p_layout[P2P_L_SENT];
  info.capturing = call.capturing;
  int faulted = 0;
  result = fn(&info, user_ctx, err, len, &faulted);
  if (result != ncclSuccess) {
    if (faulted) p2p_fault(e, err);
  } else {
    if (counter_slot == SIRCL_P2P_EXT_OP_0)
      atomic_fetch_add_explicit(&e->p2p_ext_ops[0], 1, memory_order_relaxed);
    else if (counter_slot == SIRCL_P2P_EXT_OP_1)
      atomic_fetch_add_explicit(&e->p2p_ext_ops[1], 1, memory_order_relaxed);
    if (call.capturing) atomic_fetch_add_explicit(&e->captured_calls, 1, memory_order_relaxed);
  }
  return end_call(e, &call, result, err, len);
}

