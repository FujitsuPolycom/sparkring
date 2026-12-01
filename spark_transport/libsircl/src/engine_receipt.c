/* Engine growable JSON receipts, periodic refresh, and diagnostic link/teardown dumps. */
#include "engine_internal.h"

/* `text` as a JSON string literal (quoted, escaped) into out, or null when text is NULL. */
static void json_string(char *out, size_t len, const char *text) {
  if (!len) return;
  if (!text) {
    snprintf(out, len, "null");
    return;
  }
  size_t n = 0;
  out[n++] = '"';
  for (const unsigned char *c = (const unsigned char *)text; *c && n + 8 < len; ++c) {
    if (*c == '"' || *c == '\\') {
      out[n++] = '\\';
      out[n++] = (char)*c;
    } else if (*c < 0x20) {
      n += (size_t)snprintf(out + n, len - n, "\\u%04x", *c);
    } else {
      out[n++] = (char)*c;
    }
  }
  out[n++] = '"';
  out[n] = 0;
}

SCCL_INTERNAL uint64_t realtime_ns(void) {
  struct timespec t;
  clock_gettime(CLOCK_REALTIME, &t);
  return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

/* Growable JSON string builder for receipts: never truncates mid-object in a fixed intermediate buffer,
 * and falls back cleanly to valid minimal JSON on OOM. */
typedef struct {
  char *data;
  size_t len, cap;
  int oom;
} json_buf;

static void jb_init(json_buf *b) {
  b->data = NULL;
  b->len = 0;
  b->cap = 0;
  b->oom = 0;
}

static void jb_free(json_buf *b) {
  free(b->data);
  b->data = NULL;
  b->len = b->cap = 0;
}

static int jb_reserve(json_buf *b, size_t extra) {
  if (b->oom) return -1;
  if (extra > SIZE_MAX - b->len - 1) {
    b->oom = 1;
    return -1;
  }
  size_t need = b->len + extra + 1;
  if (need <= b->cap) return 0;
  size_t cap = b->cap ? b->cap : 4096;
  while (cap < need) {
    if (cap > SIZE_MAX / 2) {
      cap = need;
      break;
    }
    cap *= 2;
  }
  char *grown = realloc(b->data, cap);
  if (!grown) {
    b->oom = 1;
    return -1;
  }
  b->data = grown;
  b->cap = cap;
  return 0;
}

static void jb_appendf(json_buf *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void jb_appendf(json_buf *b, const char *fmt, ...) {
  if (b->oom) return;
  va_list ap, copy;
  va_start(ap, fmt);
  va_copy(copy, ap);
  int n = vsnprintf(NULL, 0, fmt, copy);
  va_end(copy);
  if (n < 0) {
    va_end(ap);
    b->oom = 1;
    return;
  }
  if (jb_reserve(b, (size_t)n) == 0) {
    vsnprintf(b->data + b->len, b->cap - b->len, fmt, ap);
    b->len += (size_t)n;
  }
  va_end(ap);
}

static void jb_append_json_string(json_buf *b, const char *text) {
  if (b->oom) return;
  if (!text) {
    jb_appendf(b, "null");
    return;
  }
  jb_appendf(b, "\"");
  for (const unsigned char *c = (const unsigned char *)text; *c && !b->oom; ++c) {
    if (*c == '"' || *c == '\\') {
      jb_appendf(b, "\\%c", (char)*c);
    } else if (*c < 0x20) {
      jb_appendf(b, "\\u%04x", *c);
    } else if (jb_reserve(b, 1) == 0) {
      b->data[b->len++] = (char)*c;
      b->data[b->len] = 0;
    }
  }
  jb_appendf(b, "\"");
}

/* The receipt's "channels" object: the setting, geometry and arena, this rank's channel peers and the windows
 * of its lanes toward them, the lane check, per peer the messages, bytes and items sent and received, the
 * messages staged, the calls refused, and the native counters (SIRCL's p2p_stat). */
static void p2p_receipt_append(sccl_engine *e, json_buf *b) {
  if (!e->shared.p2p_on) {
    jb_appendf(b, "{\"on\":false,\"refused\":%" PRIu64 "}", atomic_load(&e->p2p_refused));
    return;
  }
  void *c = e->p2p;
  const p2p_ops *t = e->p2p_transport;
  jb_appendf(b, "{\"on\":true,\"context\":%s,\"peers\":[", c ? "true" : "false");
  int first = 1;
  for (int p = 0; p < e->world; ++p) {
    if (!(e->p2p_channels >> p & 1u)) continue;
    jb_appendf(b, "%s%d", first ? "" : ",", p);
    first = 0;
  }
  jb_appendf(b, "],\"slots\":%u,\"slot_bytes\":%" PRIu64 ",\"blocks\":%u,\"threads\":%u,\"unroll\":%u,"
                "\"chunk_bytes\":%u,\"arena_bytes\":%" PRIu64 ",\"windows\":{",
             e->shared.p2p_slots, e->shared.p2p_slot_bytes, e->shared.p2p_blocks, e->shared.p2p_threads,
             e->shared.p2p_unroll, e->shared.p2p_chunk, e->p2p_bytes);
  first = 1;
  for (int p = 0; p < e->world; ++p) {
    if (!(e->p2p_channels >> p & 1u)) continue;
    if (e->p2p_window[p][0] || (e->lanes > 1 && e->p2p_window[p][1])) {
      jb_appendf(b, "%s\"%d\":[%u,%u]", first ? "" : ",", p, e->p2p_window[p][0],
                 e->lanes > 1 ? e->p2p_window[p][1] : 0);
      first = 0;
    }
  }
  jb_appendf(b, "},\"lane_check_s\":%.4f,\"staged\":%" PRIu64 ",\"refused\":%" PRIu64 ",\"sent\":{",
             e->p2p_check_ns / 1e9, atomic_load(&e->p2p_staged), atomic_load(&e->p2p_refused));
  for (int pass = 0; pass < 2; ++pass) {
    int d = pass == 0 ? 1 : 0;
    if (pass == 1) jb_appendf(b, "},\"received\":{");
    first = 1;
    for (int p = 0; p < e->world; ++p) {
      const p2p_channel *ch = &e->p2p_ch[d][p];
      uint64_t messages = atomic_load_explicit(&ch->messages, memory_order_relaxed);
      if (!messages) continue;
      jb_appendf(b, "%s\"%d\":{\"messages\":%" PRIu64 ",\"bytes\":%" PRIu64 ",\"items\":%" PRIu64 "}",
                 first ? "" : ",", p, messages, atomic_load_explicit(&ch->bytes, memory_order_relaxed),
                 atomic_load_explicit(&ch->items, memory_order_relaxed));
      first = 0;
    }
  }
  jb_appendf(b, "},\"ep\":{\"dispatches\":%" PRIu64 ",\"combines\":%" PRIu64 "},\"native\":{"
                "\"items_posted\":%" PRIu64 ",\"bytes_posted\":%" PRIu64 ",\"items_released\":%" PRIu64
                ",\"credits_sent\":%" PRIu64 ",\"writes_completed\":%" PRIu64 ",\"window_waits\":%" PRIu64
                ",\"window_wait_max_ns\":%" PRIu64 ",\"window_max_unacked_bytes\":%" PRIu64
                ",\"proven_bytes\":%" PRIu64 ",\"abort_from_rank\":%d}}",
             atomic_load(&e->p2p_ext_ops[0]), atomic_load(&e->p2p_ext_ops[1]),
             c ? t->stat(c, 0) : 0, c ? t->stat(c, 1) : 0, c ? t->stat(c, 2) : 0, c ? t->stat(c, 3) : 0,
             c ? t->stat(c, 4) : 0, c ? t->stat(c, 5) : 0, c ? t->stat(c, 7) : 0, c ? t->stat(c, 8) : 0,
             c ? t->stat(c, 9) : 0, c ? (int)t->stat(c, P2P_STAT_ABORT_FROM) - 1 : -1);
}


size_t sccl_engine_receipt(sccl_engine *e, char *out, size_t len) {
  static const char *const dt[SCCL_DT_COUNT] = {"float32", "float16", "bfloat16"};
  char health[900] = {0};
  ncclResult_t status = session_error(e, health, sizeof health);
  int serving = __atomic_load_n(&e->serving, __ATOMIC_ACQUIRE);
  int stage_buffers = __atomic_load_n(&e->retired, __ATOMIC_ACQUIRE) +
                      (__atomic_load_n(&e->stage, __ATOMIC_ACQUIRE) != 0);
  json_buf jb;
  jb_init(&jb);
  jb_appendf(&jb,
             "{\"schema\":\"libsircl-receipt/v1\",\"library\":\"libsircl " LIBSIRCL_VERSION "\",\"pid\":%d,"
             "\"communicator\":%d,\"rank\":%d,\"world\":%d,\"position\":%d,\"lanes\":%d,"
             "\"device\":%d,\"quarantined_bytes\":%" PRIu64 ","
             "\"transport\":\"%s\",\"kernel_pack\":\"%s\",\"fold_pack\":\"%s\",\"links_pack\":\"%s\","
             "\"slot_bytes\":%" PRIu64 ",\"capacity\":%" PRIu64 ",\"large_piece_bytes\":%" PRIu64
             ",\"oneshot_max_bytes\":%" PRIu64 ",\"wait_regime\":\"%s\",\"fail_stop\":%s,"
             "\"progress_cpus\":\"%s\",\"pair_exchange\":{\"ops\":%" PRIu64 ",\"bytes\":%" PRIu64
             "},\"pair_plan\":%s,\"cycle_plan\":%s,\"ring_only\":%s,\"link_blocks\":{\"session\":%u,\"reduce\":%u,"
             "\"gather\":%u,\"scatter\":%u,\"bcast\":%u,\"ops_by_blocks\":{",
             (int)getpid(), e->receipt_id, e->rank, e->world, e->position, e->lanes, e->device,
             sccl_quarantined_bytes(),
             e->world == 1 ? "none" : e->transport->name, sccl_kp_hash(), sccl_kp_fold_hash(), sccl_kp_links_hash(),
             e->shared.slot_bytes, e->shared.capacity, e->shared.large_piece, e->shared.oneshot_max,
             serving ? "serving" : "startup", e->fail_stop ? "true" : "false",
             e->progress_cpus[0] ? e->progress_cpus : "none", atomic_load(&e->exchange_ops),
             atomic_load(&e->exchange_bytes), e->shared.pair_plan ? "true" : "false",
             e->shared.cycle_plan ? "true" : "false", e->shared.ring_only ? "true" : "false", e->shared.link_blocks,
             e->shared.coll_blocks[COLL_REDUCE], e->shared.coll_blocks[COLL_GATHER],
             e->shared.coll_blocks[COLL_SCATTER], e->shared.coll_blocks[COLL_BCAST]);
  int first = 1;
  for (int b = 1; b <= 64; ++b) {
    uint64_t n = atomic_load_explicit(&e->ops_by_blocks[b], memory_order_relaxed);
    if (!n) continue;
    jb_appendf(&jb, "%s\"%d\":%" PRIu64, first ? "" : ",", b, n);
    first = 0;
  }
  jb_appendf(&jb, "}},\"all_reduce\":{\"calls\":%" PRIu64 ",\"captured_calls\":%" PRIu64 ",\"bytes\":%" PRIu64
                  ",\"ops\":{",
             atomic_load(&e->calls), atomic_load(&e->captured_calls), atomic_load(&e->bytes));
  first = 1;
  for (int a = 0; a < SCCL_ALG_COUNT; ++a)
    for (int d = 0; d < SCCL_DT_COUNT; ++d) {
      uint64_t n = atomic_load_explicit(&e->ops[a][d], memory_order_relaxed);
      if (!n) continue;
      jb_appendf(&jb, "%s\"%s/%s\":%" PRIu64, first ? "" : ",", a == SCCL_ALG_ONESHOT ? "oneshot" : "twoshot", dt[d], n);
      first = 0;
    }
  jb_appendf(&jb, "},\"padded_tails\":%" PRIu64 ",\"unaligned_staged\":%" PRIu64 ",\"local_copies\":%" PRIu64
                  "},\"all_gather\":{\"calls\":%" PRIu64 ",\"ops\":%" PRIu64 ",\"bytes\":%" PRIu64
                  ",\"padded\":%" PRIu64 "},\"reduce_scatter\":{\"calls\":%" PRIu64 ",\"ops\":%" PRIu64
                  ",\"bytes\":%" PRIu64 ",\"padded\":%" PRIu64 "},\"broadcast\":{\"calls\":%" PRIu64
                  ",\"bytes\":%" PRIu64 "},\"reduce\":{\"calls\":%" PRIu64 "},\"all_to_all\":{\"calls\":%" PRIu64 ",\"ops\":%" PRIu64
                  ",\"bytes\":%" PRIu64 ",\"padded\":%" PRIu64 "},\"gather\":{\"calls\":%" PRIu64
                  "},\"scatter\":{\"calls\":%" PRIu64 "},\"fold\":{\"ops\":{",
             atomic_load(&e->padded_tails), atomic_load(&e->staged_unaligned), atomic_load(&e->local_copies),
             atomic_load(&e->gather_calls), atomic_load(&e->gather_ops), atomic_load(&e->gather_bytes),
             atomic_load(&e->gather_padded), atomic_load(&e->scatter_calls), atomic_load(&e->scatter_ops),
             atomic_load(&e->scatter_bytes), atomic_load(&e->scatter_padded), atomic_load(&e->broadcast_calls),
             atomic_load(&e->broadcast_bytes),
             atomic_load(&e->reduce_calls), atomic_load(&e->alltoall_calls), atomic_load(&e->alltoall_ops),
             atomic_load(&e->alltoall_bytes), atomic_load(&e->alltoall_padded), atomic_load(&e->gather_root_calls),
             atomic_load(&e->scatter_root_calls));
  first = 1;
  for (int d = 0; d < SCCL_FOLD_DTYPES; ++d)
    for (int o = 0; o < SCCL_FOLD_OPS; ++o) {
      uint64_t n = atomic_load_explicit(&e->folds[d][o], memory_order_relaxed);
      if (!n) continue;
      jb_appendf(&jb, "%s\"%s/%s\":%" PRIu64, first ? "" : ",", type_names[d], op_names[o], n);
      first = 0;
    }
  jb_appendf(&jb, "},\"premul_ops\":%" PRIu64 "},\"chain\":{\"on\":%s,\"index\":%d,\"ops\":%" PRIu64 ",\"bytes\":%" PRIu64
                  "},\"links\":{\"on\":%s,\"ring\":%s,\"ring_reduce_passes\":%d,\"ops\":{",
             atomic_load(&e->premul_ops), e->chain_on ? "true" : "false", e->chain_index,
             atomic_load(&e->chain_ops[0]) + atomic_load(&e->chain_ops[1]) + atomic_load(&e->chain_ops[2]),
             atomic_load(&e->chain_bytes), e->link_on ? "true" : "false",
             e->shared.ring_on && e->link_on ? "true" : "false", e->ring_reduce_passes);
  first = 1;
  for (int k = 0; k < SCCL_LINK_KINDS; ++k) {
    uint64_t n = atomic_load_explicit(&e->link_ops[k], memory_order_relaxed);
    if (!n) continue;
    jb_appendf(&jb, "%s\"%s\":%" PRIu64, first ? "" : ",", link_kind_names[k], n);
    first = 0;
  }
  jb_appendf(&jb, "},\"bytes\":%" PRIu64 ",\"staged\":%" PRIu64 ",\"stage_buffers\":%d,\"graph_staging\":%s,"
                  "\"graph_staged\":%" PRIu64 ",\"native_ops\":%" PRIu64 ",\"native_items\":%" PRIu64
                  "},\"forward_windows\":{\"lanes\":%u,\"chunk_bytes\":%u,\"chunks_posted\":%" PRIu64
                  ",\"ring_window_bytes\":%u,\"ring_window_chunks\":%" PRIu64
                  "},\"point_to_point\":{\"sends\":%" PRIu64 ",\"receives\":%" PRIu64 ",\"exchanges\":%" PRIu64
                  ",\"ops\":%" PRIu64 ",\"bytes_sent\":%" PRIu64 ",\"bytes_received\":%" PRIu64 "},\"channels\":",
             atomic_load(&e->link_bytes), atomic_load(&e->link_staged), stage_buffers,
             e->shared.graph_staging ? "true" : "false", atomic_load(&e->graph_staged),
             e->proxy ? e->transport->stat(e->proxy, 16) : 0, e->proxy ? e->transport->stat(e->proxy, 17) : 0,
             e->forward_lanes, e->forward_chunk, e->proxy ? e->transport->stat(e->proxy, 10) : 0, e->ring_window,
             e->proxy ? e->transport->stat(e->proxy, 24) : 0, atomic_load(&e->p2p_sends),
             atomic_load(&e->p2p_recvs), atomic_load(&e->p2p_exchanges), atomic_load(&e->p2p_ops),
             atomic_load(&e->p2p_bytes_sent), atomic_load(&e->p2p_bytes_received));
  p2p_receipt_append(e, &jb);
  jb_appendf(&jb, ",\"refused\":{\"op\":%" PRIu64 ",\"capture_stream\":%" PRIu64
                  "},\"suspended\":%s,\"forwarded\":0,\"native\":{\"ops_posted\":%" PRIu64 ",\"writes_completed\":%" PRIu64
                  ",\"phases_posted\":%" PRIu64 "},\"healthy\":%s,\"error\":",
             atomic_load(&e->refused_op), atomic_load(&e->refused_capture),
             __atomic_load_n(&e->suspended, __ATOMIC_ACQUIRE) ? "true" : "false",
             e->proxy ? e->transport->stat(e->proxy, 0) : 0, e->proxy ? e->transport->stat(e->proxy, 1) : 0,
             e->proxy ? e->transport->stat(e->proxy, 5) : 0, status == ncclSuccess ? "true" : "false");
  jb_append_json_string(&jb, status == ncclSuccess ? NULL : health);
  jb_appendf(&jb, "}");
  if (jb.oom || !jb.data) {
    jb_free(&jb);
    return (size_t)snprintf(out, len, "{\"schema\":\"libsircl-receipt/v1\",\"healthy\":false,"
                                      "\"error\":\"out of memory formatting receipt\"}");
  }
  size_t need = jb.len;
  if (out && len) {
    size_t copy = need < len - 1 ? need : len - 1;
    memcpy(out, jb.data, copy);
    out[copy] = 0;
  }
  jb_free(&jb);
  return need;
}

/* A diagnostic file of this library: created by open(2) with O_NOFOLLOW (a symbolic link at the path is
 * refused, never followed) and close-on-exec; with `fresh`, also O_EXCL (the file must not exist), else
 * appended to. NULL when the path did not fit its buffer (`fits` 0) or the open failed. */
static FILE *open_diagnostic(const char *path, int fits, int fresh) {
  if (!fits) return NULL;
  int flags = O_WRONLY | O_CREAT | O_NOFOLLOW | O_CLOEXEC | (fresh ? O_EXCL : O_APPEND);
  int fd = open(path, flags, 0644);
  if (fd < 0) return NULL;
  FILE *f = fdopen(fd, fresh ? "w" : "a");
  if (!f) close(fd);
  return f;
}

/* <prefix>.rank<r>.<pid>.c<n>.json, n the communicator's number among the process's communicators, so
 * communicators of one process with the same rank keep files of their own. The file is replaced whole
 * (written beside it under a name of this writer's own, then renamed), so a reader never sees a partial
 * receipt, and two writers (the fail-stop watcher and a library call) never share a partial file. A path
 * that does not fit is not written. */
SCCL_INTERNAL void write_receipt(sccl_engine *e) {
  static atomic_uint writes;
  const char *prefix = sccl_env("LIBSIRCL_RECEIPT");
  if (!prefix || !*prefix) return;
  char path[600], partial[640];
  int n = snprintf(path, sizeof path, "%s.rank%d.%d.c%d.json", prefix, e->rank, (int)getpid(), e->receipt_id);
  int fits = n > 0 && (size_t)n < sizeof path;
  n = snprintf(partial, sizeof partial, "%s.partial.%u", path, atomic_fetch_add(&writes, 1));
  fits = fits && n > 0 && (size_t)n < sizeof partial;
  if (!fits) return;
  size_t need = sccl_engine_receipt(e, NULL, 0) + 1;
  char *text = malloc(need);
  if (!text) return;
  sccl_engine_receipt(e, text, need);
  FILE *f = open_diagnostic(partial, 1, 1);
  if (f) {
    int ok = fprintf(f, "%s\n", text) > 0;
    ok = fclose(f) == 0 && ok;
    if (!ok || rename(partial, path) != 0) unlink(partial);
  }
  free(text);
}

SCCL_INTERNAL uint64_t monotonic_ns(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

/* After a call: refresh the receipt file when its interval has passed, so a process that is killed rather
 * than finalized (a serving process, usually) still leaves a recent receipt. */
SCCL_INTERNAL void refresh_receipt(sccl_engine *e) {
  if (!e->receipt_interval_ns) return;
  uint64_t now = monotonic_ns();
  if (now < e->receipt_next_ns) return;
  e->receipt_next_ns = now + e->receipt_interval_ns;
  write_receipt(e);
}

/* At creation: the communicator's number, the refresh interval, and the first receipt file. */
SCCL_INTERNAL void start_receipts(sccl_engine *e) {
  static atomic_int communicators;
  e->receipt_id = atomic_fetch_add(&communicators, 1) + 1;
  const char *prefix = sccl_env("LIBSIRCL_RECEIPT");
  if (!prefix || !*prefix) return;
  /* e->receipt_interval_ns: LIBSIRCL_RECEIPT_INTERVAL_S, validated by read_settings (0: no refresh). */
  e->receipt_next_ns = monotonic_ns() + e->receipt_interval_ns;
  write_receipt(e);
}

/* LIBSIRCL_LINK_DUMP=<prefix>, a diagnostic: <prefix>.rank<r>.<pid>.c<n>.links.json holds, for every link of
 * the link area, the credit word, the sent word, the ready and consumed words of every slot and word 0 of
 * every inbound flag line (slot by lane), the native counters, and, when `device`, the 16 device link
 * counter words. Written when a wait of the session first times out (no device read: a kernel may still
 * run) and at destroy (`why`). */
/* On the emulation transport, the stand-in's report of this process (sccl_emu_report) as ,"emulation":{...}. */
static void dump_emulation(sccl_engine *e, FILE *f) {
  if (e->transport != &emulation_ops) return;
  size_t need = sccl_emu_report(NULL, 0);
  char *text = malloc(need);
  if (!text) return;
  sccl_emu_report(text, need);
  fprintf(f, ",\"emulation\":%s", text);
  free(text);
}

SCCL_INTERNAL void dump_links(sccl_engine *e, const char *why, int device) {
  const char *prefix = sccl_env("LIBSIRCL_LINK_DUMP");
  if (!prefix || !*prefix || !e->link_on || !e->host) return;
  char path[640];
  int n = snprintf(path, sizeof path, "%s.rank%d.%d.c%d.links.json", prefix, e->rank, (int)getpid(), e->receipt_id);
  FILE *f = open_diagnostic(path, n > 0 && (size_t)n < sizeof path, 0);
  if (!f) return;
  enum { LINKS = 4, STRIDE = 128 };
  const uint8_t *area = e->host + e->link_off;
  unsigned slots = e->shared.link_slots;
#define WORD(off) (__atomic_load_n((const uint32_t *)(area + (off)), __ATOMIC_ACQUIRE))
  int failed = e->proxy && e->transport->failed(e->proxy);
  char failure[1000];
  json_string(failure, sizeof failure, failed ? e->transport->error(e->proxy) : NULL);
  fprintf(f, "{\"why\":\"%s\",\"ns\":%" PRIu64 ",\"rank\":%d,\"position\":%d,\"chain_index\":%d,"
             "\"ring_prev\":%d,\"ring_next\":%d,\"slots\":%u,\"lanes\":%d,\"transport_failed\":%d,"
             "\"transport_error\":%s,\"links\":[",
          why, realtime_ns(), e->rank, e->position, e->chain_index, e->ring_prev, e->ring_next, slots, e->lanes,
          failed, failure);
  for (int l = 0; l < LINKS; ++l) {
    fprintf(f, "%s{\"link\":%d,\"credit\":%u,\"sent\":%u,\"ready\":[", l ? "," : "", l,
            WORD(e->link_layout[6] + (uint64_t)l * STRIDE), WORD(e->link_layout[5] + (uint64_t)l * STRIDE));
    for (unsigned m = 0; m < slots; ++m) fprintf(f, "%s%u", m ? "," : "", WORD(e->link_layout[3] + (uint64_t)l * STRIDE + 4u * m));
    fprintf(f, "],\"consumed\":[");
    for (unsigned m = 0; m < slots; ++m) fprintf(f, "%s%u", m ? "," : "", WORD(e->link_layout[4] + (uint64_t)l * STRIDE + 4u * m));
    fprintf(f, "],\"flags\":[");
    for (unsigned m = 0; m < slots; ++m) {
      fprintf(f, "%s[", m ? "," : "");
      for (int lane = 0; lane < e->lanes; ++lane)
        fprintf(f, "%s%u", lane ? "," : "",
                WORD(e->link_layout[2] + (((uint64_t)l * slots + m) * (uint64_t)e->lanes + (uint64_t)lane) * STRIDE));
      fprintf(f, "]");
    }
    fprintf(f, "]}");
  }
#undef WORD
  fprintf(f, "],\"native\":[");
  for (int k = 0; k < 32; ++k) fprintf(f, "%s%" PRIu64, k ? "," : "", e->proxy ? e->transport->stat(e->proxy, k) : 0);
  fprintf(f, "],\"device_counters\":[");
  uint32_t words[16] = {0};
  if (device && e->link_counters && cu->MemcpyDtoH(words, e->link_counters, sizeof words) == SCCL_CUDA_SUCCESS)
    for (int k = 0; k < 16; ++k) fprintf(f, "%s%u", k ? "," : "", words[k]);
  /* The native trace's records since the last dump: [nanoseconds, stream (4 + link), event, value]; events
   * 1 op taken, 2 ready, 3 posted, 4 done, 5 consumed, 6 credit out, 7 credit in. */
  fprintf(f, "],\"trace\":[");
  enum { TAKE = 4096 };
  static _Thread_local uint64_t records[2 * TAKE];
  uint64_t lost = 0, total_lost = 0;
  int first = 1;
  for (int64_t n; e->proxy && (n = e->transport->trace_take(e->proxy, records, TAKE, &lost)) > 0;) {
    total_lost += lost;
    for (int64_t i = 0; i < n; ++i) {
      uint64_t w = records[2 * i + 1];
      fprintf(f, "%s[%" PRIu64 ",%u,%u,%u]", first ? "" : ",", records[2 * i], (unsigned)(w >> 48),
              (unsigned)((w >> 32) & 0xFFFFu), (unsigned)(w & 0xFFFFFFFFu));
      first = 0;
    }
    if (n < TAKE) break;
  }
  fprintf(f, "],\"trace_lost\":%" PRIu64, total_lost);
  dump_emulation(e, f);
  fprintf(f, "}\n");
  fclose(f);
}

/* The teardown of ncclCommDestroy in the link dump: when the progress thread's stop was requested, when it
 * had stopped, and when the transport (queue pairs, registrations) was destroyed, on the trace's clock. */
SCCL_INTERNAL void dump_teardown(sccl_engine *e, uint64_t stop_ns, uint64_t stopped_ns, uint64_t destroyed_ns) {
  const char *prefix = sccl_env("LIBSIRCL_LINK_DUMP");
  if (!prefix || !*prefix || !e->link_on || !e->host) return;
  char path[640];
  int n = snprintf(path, sizeof path, "%s.rank%d.%d.c%d.links.json", prefix, e->rank, (int)getpid(), e->receipt_id);
  FILE *f = open_diagnostic(path, n > 0 && (size_t)n < sizeof path, 0);
  if (!f) return;
  fprintf(f, "{\"why\":\"proxy destroyed\",\"ns\":%" PRIu64 ",\"rank\":%d,\"position\":%d,\"stop_ns\":%" PRIu64
             ",\"stopped_ns\":%" PRIu64 ",\"destroyed_ns\":%" PRIu64,
          destroyed_ns, e->rank, e->position, stop_ns, stopped_ns, destroyed_ns);
  dump_emulation(e, f);
  fprintf(f, "}\n");
  fclose(f);
}

