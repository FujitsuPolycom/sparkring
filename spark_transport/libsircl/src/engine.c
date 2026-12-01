/* SIRCL session engine lifecycle (engine.h): transport dispatch tables, communicator
 * initialization (sccl_engine_create), teardown, wait regime, shutdown, and destroy.
 * Focused subsystems live in engine_env.c, engine_topo.c, engine_mem.c,
 * engine_collectives.c, engine_p2p.c, and engine_receipt.c. */
#include "engine_internal.h"

#define PROXY_OPS(tag, label)                                                                          \
  {label, sccl_##tag##_roce_abi_version, sccl_##tag##_roce_layout, sccl_##tag##_roce_blob_bytes,         \
   sccl_##tag##_roce_create, sccl_##tag##_roce_local_blob, sccl_##tag##_roce_connect,                    \
   sccl_##tag##_roce_lane_check, sccl_##tag##_roce_start, sccl_##tag##_roce_stop, sccl_##tag##_roce_failed, \
   sccl_##tag##_roce_error, sccl_##tag##_roce_stat, sccl_##tag##_roce_destroy,                           \
   sccl_##tag##_roce_chain_layout, sccl_##tag##_roce_set_chain, sccl_##tag##_roce_set_forward,           \
   sccl_##tag##_roce_link_layout, sccl_##tag##_roce_set_links, sccl_##tag##_roce_set_trace,               \
   sccl_##tag##_roce_trace_take, sccl_##tag##_roce_local_features}
SCCL_INTERNAL const transport_ops verbs_ops = PROXY_OPS(hw, "verbs");
SCCL_INTERNAL const transport_ops emulation_ops = PROXY_OPS(emu, "emulation");


#define P2P_OPS(tag)                                                                                      \
  {sccl_##tag##_p2p_abi_version, sccl_##tag##_p2p_layout, sccl_##tag##_p2p_blob_bytes, sccl_##tag##_p2p_create, \
   sccl_##tag##_p2p_local_blob, sccl_##tag##_p2p_connect, sccl_##tag##_p2p_lane_check,                    \
   sccl_##tag##_p2p_set_windows, sccl_##tag##_p2p_start, sccl_##tag##_p2p_stop, sccl_##tag##_p2p_failed,  \
   sccl_##tag##_p2p_error, sccl_##tag##_p2p_stat, sccl_##tag##_p2p_peer_stat,                             \
   sccl_##tag##_p2p_destroy P2P_FEATURES_ENTRY(tag)}
SCCL_INTERNAL const p2p_ops p2p_verbs_ops = P2P_OPS(hw);
SCCL_INTERNAL const p2p_ops p2p_emulation_ops = P2P_OPS(emu);


SCCL_INTERNAL const char *const link_kind_names[SCCL_LINK_KINDS] = {
    "chain_gather", "chain_scatter", "ring_gather", "ring_scatter", "ring_reduce", "ring_bcast"};
SCCL_INTERNAL const char *const type_names[SCCL_FOLD_DTYPES] = {
    "int8",    "uint8",   "int32",    "uint32",     "int64",      "uint64",
    "float16", "float32", "float64",  "bfloat16",   "float8e4m3", "float8e5m2"};
SCCL_INTERNAL const char *const op_names[SCCL_FOLD_OPS] = {"sum", "prod", "max", "min", "avg"};
SCCL_INTERNAL const sccl_cuda *cu;

static void *exchange(sccl_bootstrap *b, const void *mine, unsigned bytes, int world, const atomic_int *cancelled,
                      char *err, size_t len) {
  void *all = NULL;
  unsigned lengths[MAX_WORLD];
  int result = sccl_bootstrap_allgather(b, mine, bytes, &all, lengths, cancelled);
  if (result != 0) {
    put_error(err, len, "setup exchange: %s", sccl_bootstrap_error());
    return NULL;
  }
  for (int r = 0; r < world; ++r) {
    if (lengths[r] != bytes) {
      free(all);
      put_error(err, len, "setup exchange: rank %d sent %u bytes, expected %u", r, lengths[r], bytes);
      return NULL;
    }
  }
  return all;
}

/* Every rank's verdict on a setup step; fails on every rank with every rank's reason. */
static int verdict(sccl_bootstrap *b, int world, int rank, int ok, const char *message,
                   const atomic_int *cancelled, char *err, size_t len) {
  verdict_record mine;
  memset(&mine, 0, sizeof mine);
  mine.ok = (uint32_t)ok;
  snprintf(mine.message, sizeof mine.message, "%s", ok ? "" : message);
  verdict_record *all = exchange(b, &mine, sizeof mine, world, cancelled, err, len);
  if (!all) return -1;
  char text[1024] = {0};
  size_t used = 0;
  int failed = 0;
  for (int r = 0; r < world; ++r) {
    if (all[r].ok) continue;
    failed = 1;
    used += (size_t)snprintf(text + used, used < sizeof text ? sizeof text - used : 0, "%srank %d: %.300s",
                             used ? "; " : "", r, all[r].message);
    if (used >= sizeof text) used = sizeof text - 1;
  }
  free(all);
  (void)rank;
  if (failed) put_error(err, len, "SIRCL session setup failed: %s", text);
  return failed ? -1 : 0;
}


int sccl_engine_create(sccl_bootstrap *bootstrap, int nranks, int rank, int position, sccl_CUcontext ctx,
                       const atomic_int *cancelled, sccl_engine **out, char *err, size_t err_len) {
  *out = NULL;
  cu = sccl_cuda_get();
  /* Engines quarantined by earlier aborts whose kernels have finished since are freed first. */
  quarantine_reclaim();
  sccl_engine *e = calloc(1, sizeof *e);
  if (!e) {
    put_error(err, err_len, "out of memory");
    return ncclSystemError;
  }
  e->world = nranks;
  e->rank = rank;
  e->ctx = ctx;
  e->position = position;
  e->positions[0] = position;
  pthread_mutex_init(&e->lock, NULL);
  char local[400] = {0};
  /* Exchange 0: every rank's position, which keys the route map (SIRCL_PEER_ROUTES), and the positions it
   * reaches through relays (LIBSIRCL_FORWARD_WINDOWS), which the cycle plan reads. */
  if (nranks > 1 && nranks <= MAX_WORLD) {
    position_record mine = {position, 0, relayed_positions()};
    position_record *all = exchange(bootstrap, &mine, sizeof mine, nranks, cancelled, err, err_len);
    if (!all) {
      pthread_mutex_destroy(&e->lock);
      free(e);
      return ncclRemoteError;
    }
    for (int r = 0; r < nranks; ++r) {
      if (all[r].position < 0 || all[r].position >= MAX_POSITIONS) {
        if (!local[0]) put_error(local, sizeof local, "rank %d position %d is outside 0-63", r, all[r].position);
        continue;
      }
      e->positions[r] = all[r].position;
      e->relayed[r] = all[r].relayed;
    }
    free(all);
    for (int r = 0; r < nranks && !local[0]; ++r)
      for (int q = 0; q < r; ++q)
        if (e->positions[q] == e->positions[r]) {
          put_error(local, sizeof local, "ranks %d and %d have the same position %d (LIBSIRCL_POSITION)", q, r,
                    e->positions[r]);
          break;
        }
  }
  int pushed = 0;
  const char *transport = sccl_env("LIBSIRCL_TRANSPORT");
  int emulation = transport && !strcmp(transport, "emulation");
  route_table routes;
  memset(&routes, 0, sizeof routes);
  /* Local preparation; a failure is reported to every rank in the first exchange. */
  do {
    if (local[0]) break;
    if (transport && *transport && strcmp(transport, "verbs") && !emulation) {
      put_error(local, sizeof local, "LIBSIRCL_TRANSPORT=%s: verbs or emulation", transport);
      break;
    }
    e->transport = emulation ? &emulation_ops : &verbs_ops;
    e->p2p_transport = emulation ? &p2p_emulation_ops : &p2p_verbs_ops;
    if (!cu) {
      put_error(local, sizeof local, "%s", sccl_cuda_error());
      break;
    }
    if (!ctx) {
      put_error(local, sizeof local, "no current CUDA context: select the device before creating the communicator");
      break;
    }
    if (cuda_check(cu->CtxPushCurrent(ctx), "making the communicator's context current", local, sizeof local)) break;
    pushed = 1;
    sccl_CUdevice device;
    if (cuda_check(cu->CtxGetDevice(&device), "cuCtxGetDevice", local, sizeof local)) break;
    e->device = device;
    if (read_settings(e, emulation, local, sizeof local)) break;
    if (nranks == 1) e->fail_stop = 0;
    e->shared.fail_stop = (uint32_t)e->fail_stop;
    if (e->fail_stop && watch_start(local, sizeof local)) break;
    e->shared.proxy_abi = (uint32_t)e->transport->abi_version();
    /* Before the setup verdict, so a rank whose native proxy lacks a feature fails setup with every rank. */
    unsigned features = e->transport->local_features();
    if ((features & ROCE_FEATURES_NEEDED) != ROCE_FEATURES_NEEDED) {
      put_error(local, sizeof local,
                "the native proxy's local feature word is 0x%x and this library needs 0x%x (bit 0: roce_destroy "
                "counts failed verbs calls; bit 1: flags-only own items; bit 2: sparse neighbor-only peers)",
                features, (unsigned)ROCE_FEATURES_NEEDED);
      break;
    }
    if (e->shared.p2p_on) e->shared.p2p_abi = (uint32_t)e->p2p_transport->abi_version();
    /* LIBSIRCL_STREAM_ORDERED_ALLOC=off keeps the staging of a driver without stream-ordered allocation
     * (the communicator's own staging buffers; captured calls that need more are refused), for comparisons
     * and tests; auto (the default) uses it where the driver and device have it. */
    int pools = 0;
    const char *ordered = sccl_env("LIBSIRCL_STREAM_ORDERED_ALLOC");
    if (ordered && *ordered && strcmp(ordered, "auto") && strcmp(ordered, "off")) {
      put_error(local, sizeof local, "LIBSIRCL_STREAM_ORDERED_ALLOC=%s: auto or off", ordered);
      break;
    }
    e->shared.graph_staging =
        !(ordered && !strcmp(ordered, "off")) && cu->MemAllocAsync &&
        cu->DeviceGetAttribute(&pools, SCCL_CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED, device) == SCCL_CUDA_SUCCESS &&
        pools == 1;
    if (nranks == 1) {
      e->shared.lanes = 0;
      break;
    }
    if (nranks > SCCL_KP_MAX_WORLD) {
      put_error(local, sizeof local, "libsircl carries groups of 2 to %d ranks", SCCL_KP_MAX_WORLD);
      break;
    }
    if (emulation) {
      if (emulated_routes(nranks, rank, (int)e->shared.ring_only, e->ring_prev, e->ring_next, &routes, local,
                          sizeof local))
        break;
    } else {
      if (!sccl_verbs_available()) {
        put_error(local, sizeof local, "libibverbs.so.1 is not loadable; the verbs transport needs rdma-core");
        break;
      }
      if (parse_routes(nranks, rank, e->positions, (int)e->shared.ring_only, e->ring_prev, e->ring_next, &routes,
                       local, sizeof local) ||
          gid_indices(&routes, local, sizeof local))
        break;
    }
    e->lanes = routes.lanes;
    e->shared.lanes = (uint32_t)routes.lanes;
    if (e->shared.threads < (uint32_t)(nranks * routes.lanes)) {
      put_error(local, sizeof local, "SIRCL_THREADS must be at least world * lanes");
      break;
    }
    if (sccl_kp_load(ctx)) {
      put_error(local, sizeof local, "%s", sccl_kp_error());
      break;
    }
    e->kp_held = 1;
    /* Every entry the engine launches, looked up once; a lookup that fails refuses setup here, naming the
     * entry, instead of leaving a NULL function for the first launch. */
    int missing = 0;
    for (int a = 0; a < SCCL_ALG_COUNT; ++a)
      for (int d = 0; d < SCCL_DT_COUNT; ++d) missing |= sccl_kp_function(ctx, a, d, nranks, &e->fn[a][d]);
    for (int k = SCCL_K_SCATTER; k < SCCL_K_COUNT; ++k)
      for (int d = 0; d < SCCL_DT_COUNT; ++d) missing |= sccl_kp_function(ctx, k, d, nranks, &e->fn[k][d]);
    for (int d = 0; d < SCCL_FOLD_DTYPES; ++d)
      for (int o = 0; o < SCCL_FOLD_OPS; ++o) missing |= sccl_kp_fold_function(ctx, d, o, &e->fold[d][o]);
    for (int d = 0; d < SCCL_FOLD_DTYPES; ++d) missing |= sccl_kp_premul_function(ctx, d, &e->premul[d]);
    for (int d = 0; d < SCCL_DT_COUNT; ++d)
      missing |= sccl_kp_chain_function(ctx, d, (int)e->shared.chain_unroll, &e->chain_fn[d]);
    for (int k = 0; k < SCCL_LINK_KINDS; ++k)
      for (int d = 0; d < SCCL_DT_COUNT; ++d)
        missing |= sccl_kp_link_function(ctx, k, d, (int)e->shared.link_unroll, &e->link_fn[k][d]);
    for (int d = 0; e->ring_reduce_passes == 2 && d < SCCL_DT_COUNT; ++d)
      missing |= sccl_kp_ring_reduce_two_pass_function(ctx, d, (int)e->shared.link_unroll,
                                                       &e->link_fn[SCCL_RING_REDUCE][d]);
    missing |= sccl_kp_ring_exchange_function(ctx, (int)e->shared.link_unroll, &e->exchange_fn);
    for (int d = 0; d < SCCL_DT_COUNT; ++d)
      missing |= sccl_kp_ring_exchange_reduce_function(ctx, d, (int)e->shared.link_unroll, &e->exchange_reduce_fn[d]);
    if (missing) {
      put_error(local, sizeof local, "kernel pack lookup: %s", sccl_kp_error());
      break;
    }
    if (allocate(e, local, sizeof local)) break;
    uint32_t wait_us = __atomic_load_n(&e->serving, __ATOMIC_ACQUIRE) ? e->shared.serving_wait_us
                                                                     : e->shared.startup_wait_us;
    __atomic_store_n((uint32_t *)&e->ctrl[CTRL_WAIT_LIMIT_US], wait_us, __ATOMIC_RELEASE);
    const char *names[MAX_DEVICES];
    for (int d = 0; d < routes.n_devices; ++d) names[d] = routes.devices[d];
    int lane_devices[MAX_WORLD * MAX_LANES];
    for (int p = 0; p < nranks; ++p)
      for (int l = 0; l < routes.lanes; ++l) lane_devices[p * routes.lanes + l] = routes.lane_device[p][l];
    char proxy_error[512] = {0};
    e->proxy = e->transport->create(nranks, rank, names, routes.n_devices, lane_devices, routes.lanes,
                                    routes.gid_index, e->traffic_class, e->host, e->region_bytes,
                                    e->shared.slot_bytes, proxy_error, sizeof proxy_error);
    if (!e->proxy) {
      put_error(local, sizeof local, "native setup: %s", proxy_error);
    } else if (e->chain_on &&
               e->transport->set_chain(e->proxy, e->chain_prev, e->chain_next, (int)e->shared.chain_slots,
                                       e->shared.chain_slot_bytes, e->chain_off) != 0) {
      put_error(local, sizeof local, "chain schedule: %s", e->transport->error(e->proxy));
    } else if (forward_windows(e, local, sizeof local) == 0) {
      /* The forward windows first: the ring lanes' window may come from them (ring_lane_window). */
      if (e->link_on && ring_lane_window(e, local, sizeof local) != 0) {
        /* refused: `local` says why */
      } else if (e->link_on &&
          e->transport->set_links(e->proxy, e->chain_prev, e->chain_next, e->chain_index, e->ring_prev,
                                  e->ring_next, e->ring_window, (int)e->shared.link_slots,
                                  e->shared.link_slot_bytes, e->link_off) != 0) {
        put_error(local, sizeof local, "link collectives: %s", e->transport->error(e->proxy));
      } else if (e->forward_lanes) {
        uint32_t table[MAX_WORLD * MAX_LANES];
        for (int p = 0; p < nranks; ++p)
          for (int l = 0; l < e->lanes; ++l) table[p * e->lanes + l] = e->forward[p][l];
        if (e->transport->set_forward(e->proxy, table, e->forward_chunk) != 0)
          put_error(local, sizeof local, "forward windows: %s", e->transport->error(e->proxy));
      }
    }
    if (!local[0] && e->shared.p2p_on) p2p_windows(e, local, sizeof local);
  } while (0);

  int status = ncclSuccess;
  if (nranks == 1) {
    if (local[0]) {
      put_error(err, err_len, "rank 0: %s", local);
      status = ncclSystemError;
      goto fail;
    }
    if (pushed) cu->CtxPopCurrent(&ctx);
    start_receipts(e);
    *out = e;
    return ncclSuccess;
  }
  /* Exchange 1: local errors and shared settings. */
  setup_record record;
  memset(&record, 0, sizeof record);
  snprintf(record.error, sizeof record.error, "%s", local);
  record.settings = e->shared;
  record.p2p_out = e->p2p_out;
  setup_record *records = exchange(bootstrap, &record, sizeof record, nranks, cancelled, err, err_len);
  if (!records) {
    status = ncclRemoteError;
    goto fail;
  }
  {
    char text[1024] = {0};
    size_t used = 0;
    /* Settings are compared only when every rank prepared without a local error: a failed rank's record
     * holds the settings it read before failing. */
    int any_error = 0;
    for (int r = 0; r < nranks; ++r) any_error |= records[r].error[0] != 0;
    for (int r = 0; r < nranks; ++r) e->p2p_masks[r] = records[r].p2p_out;
    for (int r = 0; r < nranks; ++r) {
      const char *why = records[r].error[0] ? records[r].error : NULL;
      const char *field = why || any_error ? NULL : settings_difference(&records[r].settings, &records[0].settings);
      if (!why && !field) continue;
      /* A peer's error field is a fixed 400-byte array from the wire: printed at most 399 bytes, so a
       * record without a terminating zero is never read past its end. */
      used += (size_t)snprintf(text + used, used < sizeof text ? sizeof text - used : 0, "%srank %d: %.399s%s",
                               used ? "; " : "", r, why ? why : field, why ? "" : " differs from rank 0");
      if (used >= sizeof text) used = sizeof text - 1;
    }
    free(records);
    if (text[0]) {
      put_error(err, err_len, "SIRCL session setup failed: %s", text);
      status = local[0] ? ncclSystemError : ncclInvalidUsage;
      goto fail;
    }
  }
  /* Exchange 2: connection records of the session and of the point-to-point channels (each rank's link
   * header says whether its channel context opened); connect every lane. */
  {
    link_header header;
    memset(&header, 0, sizeof header);
    if (e->shared.p2p_on) {
      char why[sizeof header.p2p_error] = {0};
      header.p2p_state = p2p_open(e, &routes, why, sizeof why) ? 2u : e->p2p ? 1u : 0u;
      snprintf(header.p2p_error, sizeof header.p2p_error, "%s", why);
    }
    uint64_t blob_bytes = e->transport->blob_bytes();
    uint64_t p2p_bytes = e->shared.p2p_on ? e->p2p_transport->blob_bytes() : 0;
    uint64_t record_bytes = sizeof header + blob_bytes + p2p_bytes;
    uint8_t *blob = calloc(1, record_bytes);
    if (!blob || e->transport->local_blob(e->proxy, blob + sizeof header, blob_bytes) != 0 ||
        (e->p2p && e->p2p_transport->local_blob(e->p2p, blob + sizeof header + blob_bytes, p2p_bytes) != 0)) {
      free(blob);
      put_error(err, err_len, "connection record");
      status = ncclInternalError;
      goto fail;
    }
    memcpy(blob, &header, sizeof header);
    uint8_t *gathered = exchange(bootstrap, blob, (unsigned)record_bytes, nranks, cancelled, err, err_len);
    free(blob);
    uint8_t *blobs = gathered ? malloc((size_t)(blob_bytes + p2p_bytes) * (size_t)nranks) : NULL;
    if (!blobs) {
      status = gathered ? ncclSystemError : ncclRemoteError;
      if (gathered) put_error(err, err_len, "out of memory");
      free(gathered);
      goto fail;
    }
    char why[400] = {0};
    for (int r = 0; r < nranks; ++r) {
      const uint8_t *at = gathered + (size_t)r * record_bytes;
      link_header theirs;
      memcpy(&theirs, at, sizeof theirs);
      memcpy(blobs + (size_t)r * blob_bytes, at + sizeof header, blob_bytes);
      memcpy(blobs + (size_t)nranks * blob_bytes + (size_t)r * p2p_bytes, at + sizeof header + blob_bytes, p2p_bytes);
      if (theirs.p2p_state == 2 && !why[0])
        snprintf(why, sizeof why, "point-to-point channels of rank %d: %.296s", r, theirs.p2p_error);
    }
    free(gathered);
    int rc = e->transport->connect(e->proxy, blobs, blob_bytes * (uint64_t)nranks);
    if (rc) {
      snprintf(why, sizeof why, "queue-pair connection: %s", e->transport->error(e->proxy));
    } else if (!why[0] && e->p2p &&
               e->p2p_transport->connect(e->p2p, blobs + (size_t)nranks * blob_bytes, p2p_bytes * (uint64_t)nranks)) {
      snprintf(why, sizeof why, "point-to-point queue-pair connection: %s", e->p2p_transport->error(e->p2p));
    }
    free(blobs);
    if (verdict(bootstrap, nranks, rank, !why[0], why, cancelled, err, err_len)) {
      status = ncclSystemError;
      goto fail;
    }
  }
  /* Exchange 3: prove every lane with one write, then start the progress thread. */
  {
    int check_ms = e->lane_check_ms;
    char why[400] = {0};
    int rc = e->transport->lane_check(e->proxy, check_ms);
    if (rc) snprintf(why, sizeof why, "lane check: %s", e->transport->error(e->proxy));
    if (!rc && e->p2p) {
      uint64_t started = monotonic_ns();
      rc = e->p2p_transport->lane_check(e->p2p, check_ms) || p2p_apply_windows(e);
      e->p2p_check_ns = monotonic_ns() - started;
      if (rc) snprintf(why, sizeof why, "point-to-point lane check: %s", e->p2p_transport->error(e->p2p));
    }
    const char *dump = sccl_env("LIBSIRCL_LINK_DUMP");
    if (rc == 0 && dump && *dump) e->transport->set_trace(e->proxy, 1u << 20);
    if (rc == 0) {
      rc = start_progress(e);
      if (rc) snprintf(why, sizeof why, "%s", rc == 1 ? e->transport->error(e->proxy) : e->p2p_transport->error(e->p2p));
    }
    /* Every local step before the last verdict, so that no rank fails alone after its peers succeeded. */
    if (rc == 0 && cuda_check(cu->EventCreate(&e->order_event, SCCL_CU_EVENT_DISABLE_TIMING),
                              "creating the order event", why, sizeof why))
      rc = -1;
    if (verdict(bootstrap, nranks, rank, rc == 0, why, cancelled, err, err_len)) {
      status = ncclSystemError;
      goto fail;
    }
  }
  cu->CtxPopCurrent(&ctx);
  start_receipts(e);
  if (e->fail_stop) watch_add(e);
  *out = e;
  return ncclSuccess;
fail:;
  /* A queue pair or registration that could not be released may still be written: keep the memory. */
  p2p_close(e, pushed);
  int unreleased = e->proxy ? e->transport->destroy(e->proxy) : 0;
  e->proxy = NULL;
  if (e->kp_held) sccl_kp_release(e->ctx, pushed);
  if (pushed) {
    if (!unreleased) release_memory(e);
    cu->CtxPopCurrent(&ctx);
  }
  pthread_mutex_destroy(&e->lock);
  free(e);
  return status;
}


ncclResult_t sccl_engine_teardown_sync(sccl_engine *e) {
  if (!e || !cu) return ncclSuccess;
  pthread_mutex_lock(&e->lock);
  e->closing = 1;
  pthread_mutex_unlock(&e->lock);
  ncclResult_t result = ncclSuccess;
  int pushed = e->ctx && cu->CtxPushCurrent(e->ctx) == SCCL_CUDA_SUCCESS;
  /* Without the creating context the enqueued work cannot be waited for: a failure, not a skipped wait. */
  if (e->ctx && !pushed) result = ncclUnhandledCudaError;
  if (pushed && cu->CtxSynchronize() != SCCL_CUDA_SUCCESS)
    result = ncclUnhandledCudaError;
  if (pushed) {
    sccl_CUcontext popped;
    cu->CtxPopCurrent(&popped);
  }
  return result;
}

int sccl_engine_wait_limit_ms(const sccl_engine *e) {
  int serving = __atomic_load_n(&e->serving, __ATOMIC_ACQUIRE);
  uint64_t us = serving ? e->shared.serving_wait_us : e->shared.startup_wait_us;
  uint64_t ms = (us + 999) / 1000;
  return ms < 1 ? 1 : ms > INT32_MAX ? INT32_MAX : (int)ms;
}

ncclResult_t sccl_engine_finalize(sccl_engine *e) {
  return sccl_engine_teardown_sync(e);
}

ncclResult_t sccl_engine_set_wait_regime(sccl_engine *e, const char *regime) {
  if (!regime || (strcmp(regime, "startup") && strcmp(regime, "serving"))) return ncclInvalidArgument;
  int serving = !strcmp(regime, "serving");
  uint32_t limit = serving ? e->shared.serving_wait_us : e->shared.startup_wait_us;
  __atomic_store_n(&e->serving, serving, __ATOMIC_RELEASE);
  /* Atomic release store: the next launch's kernels read it, eager or replayed. */
  if (e->ctrl) __atomic_store_n((uint32_t *)&e->ctrl[CTRL_WAIT_LIMIT_US], limit, __ATOMIC_RELEASE);
  if (e->p2p_ctrl) __atomic_store_n((uint32_t *)&e->p2p_ctrl[P2P_C_WAIT_LIMIT_US], limit, __ATOMIC_RELEASE);
  return ncclSuccess;
}

int sccl_engine_device(const sccl_engine *e) { return e ? e->device : -1; }
int sccl_engine_position(const sccl_engine *e) { return e ? e->position : -1; }

void sccl_engine_note_refused_op(sccl_engine *e) {
  if (e) atomic_fetch_add_explicit(&e->refused_op, 1, memory_order_relaxed);
}

ncclResult_t sccl_engine_prepare_premul(sccl_engine *e, char *err, size_t len) {
  if (!e) return ncclSuccess;
  pthread_mutex_lock(&e->lock);
  if (e->closing) {
    pthread_mutex_unlock(&e->lock);
    put_error(err, len, "ncclRedOpCreatePreMulSum: communicator is closing");
    return ncclInvalidUsage;
  }
  if (e->premul[0]) {
    pthread_mutex_unlock(&e->lock);
    return ncclSuccess;
  }
  if (!cu) {
    pthread_mutex_unlock(&e->lock);
    put_error(err, len, "ncclRedOpCreatePreMulSum: CUDA driver is unavailable");
    return ncclSystemError;
  }
  int pushed = 0;
  sccl_CUcontext current = NULL;
  if (cu->CtxGetCurrent(&current) != SCCL_CUDA_SUCCESS || current != e->ctx) {
    if (cuda_check(cu->CtxPushCurrent(e->ctx), "ncclRedOpCreatePreMulSum: making the communicator's context current",
                   err, len)) {
      pthread_mutex_unlock(&e->lock);
      return ncclUnhandledCudaError;
    }
    pushed = 1;
  }
  ncclResult_t result = ncclSuccess;
  if (!e->kp_held) {
    if (sccl_kp_load(e->ctx) != 0) {
      put_error(err, len, "ncclRedOpCreatePreMulSum: %s", sccl_kp_error());
      result = ncclUnhandledCudaError;
    } else {
      e->kp_held = 1;
    }
  }
  for (int d = 0; result == ncclSuccess && d < SCCL_FOLD_DTYPES; ++d) {
    if (sccl_kp_premul_function(e->ctx, d, &e->premul[d]) != 0) {
      put_error(err, len, "ncclRedOpCreatePreMulSum: kernel pack lookup: %s", sccl_kp_error());
      memset(e->premul, 0, sizeof e->premul);
      result = ncclInternalError;
    }
  }
  if (pushed) {
    sccl_CUcontext popped;
    cu->CtxPopCurrent(&popped);
  }
  pthread_mutex_unlock(&e->lock);
  return result;
}

ncclResult_t sccl_engine_suspend(sccl_engine *e, int flags, char *err, size_t len) {
  if (!e) return ncclSuccess;
  if (!cu) {
    put_error(err, len, "ncclCommSuspend: CUDA driver is unavailable");
    return ncclSystemError;
  }
  pthread_mutex_lock(&e->lock);
  if (e->closing) {
    pthread_mutex_unlock(&e->lock);
    put_error(err, len, "ncclCommSuspend: communicator is closing");
    return ncclInvalidUsage;
  }
  if (__atomic_load_n(&e->suspended, __ATOMIC_ACQUIRE)) {
    pthread_mutex_unlock(&e->lock);
    put_error(err, len, "ncclCommSuspend: communicator is already suspended");
    return ncclInvalidUsage;
  }
  int pushed = 0;
  sccl_CUcontext current = NULL;
  if (cu->CtxGetCurrent(&current) != SCCL_CUDA_SUCCESS || current != e->ctx) {
    if (cuda_check(cu->CtxPushCurrent(e->ctx), "ncclCommSuspend: making the communicator's context current",
                   err, len)) {
      pthread_mutex_unlock(&e->lock);
      return ncclUnhandledCudaError;
    }
    pushed = 1;
  }
  sccl_CUresult synced = cu->CtxSynchronize();
  if (synced != SCCL_CUDA_SUCCESS) {
    put_error(err, len, "ncclCommSuspend: synchronizing pending work failed: %s", sccl_cuda_result_text(synced));
    if (pushed) {
      sccl_CUcontext popped;
      cu->CtxPopCurrent(&popped);
    }
    pthread_mutex_unlock(&e->lock);
    return ncclUnhandledCudaError;
  }
  e->have_last = 0;
  e->last_stream = NULL;
  release_reclaimable_memory(e, (flags & NCCL_SUSPEND_MEM) != 0);
  __atomic_store_n(&e->suspended, 1, __ATOMIC_RELEASE);
  if (pushed) {
    sccl_CUcontext popped;
    cu->CtxPopCurrent(&popped);
  }
  pthread_mutex_unlock(&e->lock);
  return ncclSuccess;
}

ncclResult_t sccl_engine_resume(sccl_engine *e, char *err, size_t len) {
  if (!e) return ncclSuccess;
  if (!cu) {
    put_error(err, len, "ncclCommResume: CUDA driver is unavailable");
    return ncclSystemError;
  }
  pthread_mutex_lock(&e->lock);
  if (e->closing) {
    pthread_mutex_unlock(&e->lock);
    put_error(err, len, "ncclCommResume: communicator is closing");
    return ncclInvalidUsage;
  }
  if (!__atomic_load_n(&e->suspended, __ATOMIC_ACQUIRE)) {
    pthread_mutex_unlock(&e->lock);
    put_error(err, len, "ncclCommResume: communicator is not suspended");
    return ncclInvalidUsage;
  }
  int pushed = 0;
  sccl_CUcontext current = NULL;
  if (cu->CtxGetCurrent(&current) != SCCL_CUDA_SUCCESS || current != e->ctx) {
    if (cuda_check(cu->CtxPushCurrent(e->ctx), "ncclCommResume: making the communicator's context current",
                   err, len)) {
      pthread_mutex_unlock(&e->lock);
      return ncclUnhandledCudaError;
    }
    pushed = 1;
  }
  ncclResult_t result = ncclSuccess;
  if (e->scratch_released && restore_scratch_memory(e, err, len) != 0) {
    result = ncclUnhandledCudaError;
  } else {
    __atomic_store_n(&e->suspended, 0, __ATOMIC_RELEASE);
  }
  if (pushed) {
    sccl_CUcontext popped;
    cu->CtxPopCurrent(&popped);
  }
  pthread_mutex_unlock(&e->lock);
  return result;
}

void sccl_engine_shutdown(sccl_engine *e) {
  if (!e) return;
  if (e->p2p) {
    e->p2p_transport->destroy(e->p2p);
    e->p2p = NULL;
  }
  if (!e->proxy) return;
  e->transport->stop(e->proxy);
  e->transport->destroy(e->proxy);
  e->proxy = NULL;
}


void sccl_engine_teardown_stop(sccl_engine *e) {
  if (!e) return;
  pthread_mutex_lock(&e->lock);
  e->closing = 1;
  int stopped = e->stopped;
  pthread_mutex_unlock(&e->lock);
  if (stopped) return;
  write_receipt(e);
  int pushed = cu && e->ctx && cu->CtxPushCurrent(e->ctx) == SCCL_CUDA_SUCCESS;
  dump_links(e, "destroy", pushed);
  if (pushed) {
    sccl_CUcontext popped;
    cu->CtxPopCurrent(&popped);
  }
  e->stop_ns = realtime_ns();
  if (e->proxy) e->transport->stop(e->proxy);
  if (e->p2p) e->p2p_transport->stop(e->p2p);
  e->stopped_ns = realtime_ns();
  e->stopped = 1;
}


ncclResult_t sccl_engine_destroy(sccl_engine *e, int abort, char *err, size_t len) {
  if (!e) return ncclSuccess;
  quarantine_reclaim();
  pthread_mutex_lock(&e->lock);
  e->closing = 1;
  pthread_mutex_unlock(&e->lock);
  watch_remove(e);
  ncclResult_t result = ncclSuccess;
  int stopped = e->stopped;
  if (!stopped) write_receipt(e);
  int pushed = cu && e->ctx && cu->CtxPushCurrent(e->ctx) == SCCL_CUDA_SUCCESS;
  int idle = pushed;
  if (pushed && !abort && cu->CtxSynchronize() != SCCL_CUDA_SUCCESS) {
    idle = 0;
    result = ncclUnhandledCudaError;
    put_error(err, len, "waiting for the communicator's context failed; its arena stays allocated");
  }
  /* Abort stops the channels and collective proxy first with peer abort notices so peers fail fast
   * instead of waiting out their wait limits. Any still-running kernel (or any communicator that
   * ever captured a CUDA graph, whose replay stream is unknown) keeps its arenas quarantined. */
  if (abort) {
    p2p_stop_with_notices(e, "ncclCommAbort");
    roce_stop_with_notices(e);
  }
  if (pushed && abort) {
    if (__atomic_load_n(&e->ever_captured, __ATOMIC_ACQUIRE)) {
      idle = 0;
    } else {
      if (e->have_last) idle = cu->StreamQuery(e->last_stream) == SCCL_CUDA_SUCCESS;
      for (int d = 0; d < 2; ++d)
        for (int p = 0; p < e->world && p < MAX_WORLD; ++p)
          if (e->p2p_ch[d][p].stream)
            idle = idle && cu->StreamQuery(e->p2p_ch[d][p].stream) == SCCL_CUDA_SUCCESS;
    }
  }
  if (!stopped) {
    dump_links(e, "destroy", pushed && idle);
    e->stop_ns = realtime_ns();
    if (e->proxy) e->transport->stop(e->proxy);
    if (e->p2p) e->p2p_transport->stop(e->p2p);
    e->stopped_ns = realtime_ns();
  }
  /* The channels first: their arena, streams and staging stay allocated when a verbs object survived, or
   * after an abort with a channel kernel still running. */
  int p2p_unreleased = p2p_close(e, pushed && idle);
  if (p2p_unreleased) {
    result = ncclSystemError;
    put_error(err, len, "rank %d: releasing the point-to-point channels' queue pairs or registrations failed (%d "
              "verbs calls); their arena stays allocated", e->rank, p2p_unreleased);
  }
  /* A queue pair, completion queue or registration whose release failed may still be live: the arena
   * and device memory stay allocated until the process exits (no retry frees them). */
  int unreleased = e->proxy ? e->transport->destroy(e->proxy) : 0;
  e->proxy = NULL;
  int released = unreleased == 0 && p2p_unreleased == 0;
  if (unreleased) {
    result = ncclSystemError;
    put_error(err, len, "rank %d: releasing the native transport's queue pairs or registrations failed (%d verbs "
              "calls); the arena stays allocated", e->rank, unreleased);
  }
  dump_teardown(e, e->stop_ns, e->stopped_ns, realtime_ns());
  /* After an abort with a launch still running, its kernel may read the arena and counters
   * until its wait limit; they stay allocated, quarantined, until a later creation or destroy finds that
   * kernel finished (quarantine_reclaim). */
  int freed = pushed && idle && released;
  if (freed) {
    if (e->order_event) cu->EventDestroy(e->order_event);
    release_memory(e);
    /* No kernel of the packs runs any more: the context's pack entry may go (its last reference unloads). */
    if (e->kp_held) sccl_kp_release(e->ctx, 1);
  } else if (!pushed && released) {
    if (e->kp_held) sccl_kp_release(e->ctx, 0);
    /* The communicator's context could not be made current: it was destroyed (or the driver is shutting
     * down), and with it every device and pinned allocation and every kernel that could read them. Only the
     * host bookkeeping is left: the retired staging list, the shared-memory segments of the emulation
     * transport, and the engine itself. */
    free(e->retired_stage);
    e->retired_stage = NULL;
    if (e->host && e->host_emulated) sccl_emu_segment_free(e->host);
    if (e->p2p_host && e->p2p_host_emulated) sccl_emu_segment_free(e->p2p_host);
    e->host = e->p2p_host = NULL;
    freed = 1;
  }
  /* The lock goes before quarantine_add: once the engine is on the quarantine list, another thread's
   * quarantine_reclaim may free it, so nothing here may touch it after a successful add. */
  pthread_mutex_destroy(&e->lock);
  int queued = !freed && pushed && released && quarantine_add(e);
  if (pushed) {
    sccl_CUcontext popped;
    cu->CtxPopCurrent(&popped);
  }
  if (freed && !queued) free(e);
  return result;
}
