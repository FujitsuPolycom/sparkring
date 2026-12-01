/* Internal shared definitions for the modularized SIRCL session engine:
 *   engine.c             — communicator init/destroy/teardown/wait-regime lifecycle
 *   engine_env.c         — environment parsing & shared settings validation
 *   engine_topo.c        — topology, progress placement, forward windows, route tables
 *   engine_mem.c         — CUDA contexts, arena/staging buffers, quarantine, ncclMemAlloc
 *   engine_collectives.c — collective dispatch, call framing, health & fold paths
 *   engine_p2p.c         — P2P channel setup, health, ops, fail-stop watcher, companion bridge
 *   engine_receipt.c     — growable JSON receipt builder & diagnostic link/teardown dumps
 *
 * Every cross-module symbol is marked SCCL_INTERNAL (hidden visibility) so libnccl.so.2's
 * strict exports.map surface stays untouched. */
#ifndef SCCL_ENGINE_INTERNAL_H
#define SCCL_ENGINE_INTERNAL_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "env_names.h"
#include "engine.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <sched.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "kernelpack.h"
#include "link_plan.h"
#include "transport/shm_verbs.h"

#define SCCL_INTERNAL __attribute__((visibility("hidden")))

/* -- SIRCL's native proxy (src/transport/sircl_roce_proxy.c), compiled once per transport ----- */

#define PROXY_DECLARE(tag)                                                                              \
  int sccl_##tag##_roce_abi_version(void);                                                              \
  int sccl_##tag##_roce_layout(int, uint64_t, uint64_t *);                                              \
  uint64_t sccl_##tag##_roce_blob_bytes(void);                                                          \
  void *sccl_##tag##_roce_create(int, int, const char *const *, int, const int *, int, const int *, int, \
                                 void *, uint64_t, uint64_t, char *, uint64_t);                          \
  int sccl_##tag##_roce_local_blob(void *, void *, uint64_t);                                           \
  int sccl_##tag##_roce_connect(void *, const void *, uint64_t);                                        \
  int sccl_##tag##_roce_lane_check(void *, int);                                                        \
  int sccl_##tag##_roce_start(void *);                                                                  \
  void sccl_##tag##_roce_stop(void *);                                                                  \
  int sccl_##tag##_roce_failed(void *);                                                                 \
  const char *sccl_##tag##_roce_error(void *);                                                          \
  uint64_t sccl_##tag##_roce_stat(void *, int);                                                         \
  int sccl_##tag##_roce_destroy(void *);                                                                \
  int sccl_##tag##_roce_chain_layout(int, int, uint64_t, uint64_t *);                                   \
  int sccl_##tag##_roce_set_chain(void *, int, int, int, uint64_t, uint64_t);                         \
  int sccl_##tag##_roce_set_forward(void *, const uint32_t *, uint32_t);                                \
  int sccl_##tag##_roce_link_layout(int, int, uint64_t, uint64_t *);                                    \
  int sccl_##tag##_roce_set_links(void *, int, int, int, int, int, uint32_t, int, uint64_t, uint64_t);     \
  int sccl_##tag##_roce_set_trace(void *, uint32_t);                                                    \
  int64_t sccl_##tag##_roce_trace_take(void *, uint64_t *, uint64_t, uint64_t *);                       \
  unsigned sccl_##tag##_roce_local_features(void);
PROXY_DECLARE(hw)
PROXY_DECLARE(emu)

typedef struct {
  const char *name;
  int (*abi_version)(void);
  int (*layout)(int, uint64_t, uint64_t *);
  uint64_t (*blob_bytes)(void);
  void *(*create)(int, int, const char *const *, int, const int *, int, const int *, int, void *, uint64_t,
                  uint64_t, char *, uint64_t);
  int (*local_blob)(void *, void *, uint64_t);
  int (*connect)(void *, const void *, uint64_t);
  int (*lane_check)(void *, int);
  int (*start)(void *);
  void (*stop)(void *);
  int (*failed)(void *);
  const char *(*error)(void *);
  uint64_t (*stat)(void *, int);
  /* Stops the progress thread and releases every verbs object; the number of verbs calls that failed. */
  int (*destroy)(void *);
  int (*chain_layout)(int, int, uint64_t, uint64_t *);
  int (*set_chain)(void *, int, int, int, uint64_t, uint64_t);
  int (*set_forward)(void *, const uint32_t *, uint32_t);
  int (*link_layout)(int, int, uint64_t, uint64_t *);
  int (*set_links)(void *, int, int, int, int, int, uint32_t, int, uint64_t, uint64_t);
  /* The native event trace (diagnostics): its capacity in records, set before the progress thread starts,
   * and taking the records written since the last take (two words each). */
  int (*set_trace)(void *, uint32_t);
  int64_t (*trace_take)(void *, uint64_t *, uint64_t, uint64_t *);
  /* The proxy's local feature word (SIRCL change LF), which the setup checks: see ROCE_FEATURES_NEEDED. */
  unsigned (*local_features)(void);
} transport_ops;

enum { ROCE_FEATURE_DESTROY_COUNT = 1u, ROCE_FEATURE_OWN_FLAGS = 2u, ROCE_FEATURE_SPARSE_PEERS = 4u,
       ROCE_FEATURES_NEEDED = ROCE_FEATURE_DESTROY_COUNT | ROCE_FEATURE_OWN_FLAGS | ROCE_FEATURE_SPARSE_PEERS };

extern SCCL_INTERNAL const transport_ops verbs_ops;
extern SCCL_INTERNAL const transport_ops emulation_ops;

int sccl_verbs_available(void);

/* -- SIRCL's point-to-point native library (src/transport/sircl_p2p_proxy.c) ------------------- */

#define P2P_DECLARE(tag)                                                                                  \
  int sccl_##tag##_p2p_abi_version(void);                                                                 \
  int sccl_##tag##_p2p_layout(int, int, int, uint64_t, uint64_t *);                                       \
  uint64_t sccl_##tag##_p2p_blob_bytes(void);                                                             \
  void *sccl_##tag##_p2p_create(int, int, const char *const *, int, const int *, int, const int *, int,   \
                                const int *, void *, uint64_t, int, uint64_t, char *, uint64_t);          \
  int sccl_##tag##_p2p_local_blob(void *, void *, uint64_t);                                              \
  int sccl_##tag##_p2p_connect(void *, const void *, uint64_t);                                           \
  int sccl_##tag##_p2p_lane_check(void *, int);                                                           \
  int sccl_##tag##_p2p_set_windows(void *, const uint32_t *, uint32_t);                                   \
  int sccl_##tag##_p2p_start(void *);                                                                     \
  void sccl_##tag##_p2p_stop(void *);                                                                     \
  int sccl_##tag##_p2p_failed(void *);                                                                    \
  const char *sccl_##tag##_p2p_error(void *);                                                             \
  uint64_t sccl_##tag##_p2p_stat(void *, int);                                                            \
  uint64_t sccl_##tag##_p2p_peer_stat(void *, int, int);                                                  \
  int sccl_##tag##_p2p_destroy(void *);
P2P_DECLARE(hw)
P2P_DECLARE(emu)
#ifdef SCCL_P2P_LOCAL_FEATURES
unsigned sccl_hw_p2p_local_features(void);
unsigned sccl_emu_p2p_local_features(void);
#define P2P_FEATURES_ENTRY(tag) , sccl_##tag##_p2p_local_features
#else
#define P2P_FEATURES_ENTRY(tag)
#endif

typedef struct {
  int (*abi_version)(void);
  int (*layout)(int, int, int, uint64_t, uint64_t *);
  uint64_t (*blob_bytes)(void);
  void *(*create)(int, int, const char *const *, int, const int *, int, const int *, int, const int *, void *,
                  uint64_t, int, uint64_t, char *, uint64_t);
  int (*local_blob)(void *, void *, uint64_t);
  int (*connect)(void *, const void *, uint64_t);
  int (*lane_check)(void *, int);
  int (*set_windows)(void *, const uint32_t *, uint32_t);
  int (*start)(void *);
  void (*stop)(void *);
  int (*failed)(void *);
  const char *(*error)(void *);
  uint64_t (*stat)(void *, int);
  uint64_t (*peer_stat)(void *, int, int);
  int (*destroy)(void *);
#ifdef SCCL_P2P_LOCAL_FEATURES
  unsigned (*local_features)(void);
#endif
} p2p_ops;

extern SCCL_INTERNAL const p2p_ops p2p_verbs_ops;
extern SCCL_INTERNAL const p2p_ops p2p_emulation_ops;

/* -- protocol constants (SIRCL protocol.py) ---------------------------------------------------- */

enum {
  PACK = 16,
  SLOT_ALIGNMENT = 4096,
  CTRL_ERROR_SEQ = 2,
  CTRL_MISSING_PEER = 3,
  CTRL_MISSING_LANE = 6,
  CTRL_WAIT_LIMIT_US = 7,
  CTRL_ABORT = 30,
  ROCE_STAT_ABORT_FROM = 30,
  MAX_PHASES = 8,
  MAX_DEVICES = 4,
  MAX_LANES = 2,
  MAX_WORLD = 8,
  MAX_POSITIONS = 64,
  RECORD_MAGIC = 0x4343534cu, /* "LSCC" */
  RECORD_VERSION = 2,
};
#define DEFAULT_CAPACITY (2u << 20)
#define DEFAULT_LARGE_PIECE (4u << 20)
#define DEFAULT_ONESHOT_MAX 131072u
#define DEFAULT_SPIN_LIMIT 20000000u
#define DEFAULT_STARTUP_WAIT_S 600.0
#define DEFAULT_SERVING_WAIT_S 20.0
#define DEFAULT_CHAIN_SLOTS 4u
#define DEFAULT_CHAIN_SLOT_BYTES (1u << 20)
#define DEFAULT_CHAIN_CHUNK_BYTES (512u << 10)
#define DEFAULT_CHAIN_BLOCKS 4u
#define DEFAULT_CHAIN_UNROLL 4u
#define DEFAULT_LINK_SLOT_BYTES (512u << 10)
#define MAX_AUTO_LINK_SLOT_BYTES (1u << 20)
#define DEFAULT_LINK_CHUNK_BYTES (512u << 10)
#define DEFAULT_LINK_BLOCKS 4u
#define DEFAULT_LINK_UNROLL 4u
#define MIN_DEFAULT_LINK_SLOTS 8u
#define LINK_MAX_SLOTS 32u
#define MAX_RING_STAGGER 4u
#define DEFAULT_LINK_TILE_BYTES (16u << 20)
enum { SCHEDULE_PIECES = 0, SCHEDULE_CHAIN = 1, SCHEDULE_AUTO = 2, SCHEDULE_RING = 3 };
enum { COLL_REDUCE = 0, COLL_GATHER = 1, COLL_SCATTER = 2, COLL_BCAST = 3, COLLECTIVES = 4 };
#define PAIR_RING_MIN_BYTES (2u << 20)
#define PAIR_GATHER_RING_MIN_BYTES (2u << 20)
#define PAIR_SCATTER_RING_MIN_BYTES (4u << 20)
#define CYCLE_RING_MIN_BYTES (8u << 20)
#define DEFAULT_BCAST_RING_MIN_BYTES (1u << 20)
#define CYCLE_BCAST_RING_MIN_BYTES (1u << 20)

typedef struct {
  uint64_t from;
  uint32_t piece, blocks;
} plan_step;

extern SCCL_INTERNAL const char *const link_kind_names[SCCL_LINK_KINDS];
extern SCCL_INTERNAL const char *const type_names[SCCL_FOLD_DTYPES];
extern SCCL_INTERNAL const char *const op_names[SCCL_FOLD_OPS];

enum {
  P2P_LAYOUT_WORDS = 11,
  P2P_L_CONTROL = 0,
  P2P_L_BLOCK = 1,
  P2P_L_RECV = 2,
  P2P_L_SEND = 3,
  P2P_L_FLAG = 4,
  P2P_L_DESC = 5,
  P2P_L_READY = 6,
  P2P_L_CONSUMED = 7,
  P2P_L_SENT = 8,
  P2P_L_CREDIT = 9,
  P2P_L_TOTAL = 10,
  P2P_C_WAIT_LIMIT_US = 0,
  P2P_C_ERROR_TAG = 1,
  P2P_C_ERROR_PEER = 2,
  P2P_C_ERROR_LANE = 3,
  P2P_C_ERROR_KIND = 4,
  P2P_C_ERROR_EXPECTED = 5,
  P2P_C_ERROR_GOT = 6,
  P2P_C_POISON = 7,
  P2P_KIND_FLAG = 1,
  P2P_KIND_SLOT = 2,
  P2P_KIND_SIZE = 3,
  P2P_STAT_ABORT_FROM = 12,
  P2P_MAX_WINDOW_CHUNKS = 120,
};
#define P2P_HEADER_LAST (1u << 31)
#define P2P_HEADER_BYTES (((1u << 30) - 1u) & ~15u)
#define P2P_DEFAULT_SLOTS 8u
#define P2P_DEFAULT_SLOT_BYTES (512u << 10)
#define P2P_DEFAULT_BLOCKS 4u
#define P2P_DEFAULT_THREADS 512u
#define P2P_DEFAULT_UNROLL 4u
#define P2P_DEFAULT_CHUNK_BYTES 32768u

enum { RING_WINDOW_CHUNK = 32768, RING_WINDOW_MAX_CHUNKS = 60 };
enum { ALG_AUTO = -1 };
enum { FAIL_STOP_EXIT = 1, FAIL_STOP_ABORT = 2 };

typedef struct {
  uint32_t magic, version, world, lanes;
  uint64_t slot_bytes, capacity, large_piece, oneshot_max;
  uint32_t threads, blocks, large_blocks, packs_per_thread;
  uint32_t spin_limit, one_block, algorithm_plus_one, transport;
  uint32_t startup_wait_us, serving_wait_us, proxy_abi, graph_staging;
  char kernel_pack[72], fold_pack[72], links_pack[72];
  uint32_t large_schedule, chain_slots, chain_chunk, chain_blocks, chain_unroll;
  uint32_t fail_stop;
  uint64_t chain_slot_bytes;
  uint64_t chain_mins[COLLECTIVES], ring_mins[COLLECTIVES];
  int32_t chain_order[8];
  uint32_t gather_schedule, scatter_schedule, bcast_schedule, link_slots, link_blocks, link_unroll, ring_on;
  uint32_t ring_stagger, ring_gather_stagger, link_chunk[COLLECTIVES];
  uint32_t wait_regime;
  uint64_t link_slot_bytes, link_tile;
  uint32_t chunk_set[COLLECTIVES], coll_blocks[COLLECTIVES], blocks_set, pair_plan;
  uint32_t cycle_plan, ring_reduce_passes, ring_only;
  uint32_t p2p_on, p2p_abi, p2p_slots, p2p_blocks, p2p_threads, p2p_unroll, p2p_chunk, p2p_reserved;
  uint64_t p2p_slot_bytes;
  char p2p_pack[72];
} shared_settings;

typedef struct {
  char error[400];
  shared_settings settings;
  uint32_t p2p_out, p2p_reserved;
} setup_record;

typedef struct {
  uint32_t p2p_state, reserved;
  char p2p_error[296];
} link_header;

typedef struct {
  sccl_CUstream stream;
  sccl_CUevent done;
  int joined;
  sccl_CUdeviceptr stage;
  uint64_t stage_bytes;
  _Atomic uint64_t messages, bytes, items;
} p2p_channel;

typedef struct {
  uint32_t ok;
  char message[300];
} verdict_record;

typedef struct {
  int32_t position;
  uint32_t reserved;
  uint64_t relayed;
} position_record;

typedef struct {
  int lanes;
  int n_devices;
  char devices[MAX_DEVICES][64];
  int lane_device[MAX_WORLD][MAX_LANES];
  int gid_index[MAX_DEVICES];
} route_table;

typedef struct {
  int pushed, capturing;
} call_state;

struct sccl_engine {
  int world, rank, lanes, device, position;
  int positions[MAX_WORLD];
  uint64_t relayed[MAX_WORLD];
  int chain_on, chain_index, chain_prev, chain_next;
  uint32_t forward[MAX_WORLD][MAX_LANES], forward_chunk, forward_lanes;
  uint64_t chain_off;
  sccl_CUdeviceptr chain_counters;
  sccl_CUfunction chain_fn[SCCL_DT_COUNT];
  int link_on, ring_prev, ring_next;
  uint32_t ring_window;
  char progress_cpus[160];
  int ring_reduce_passes;
  uint64_t link_off;
  sccl_CUdeviceptr link_counters, piece_counters, link_scratch;
  sccl_CUdeviceptr stage, *retired_stage;
  uint64_t stage_bytes;
  int retired, retired_room;
  sccl_CUdeviceptr call_stage;
  uint64_t call_stage_bytes;
  sccl_CUstream call_stage_stream;
  sccl_CUfunction link_fn[SCCL_LINK_KINDS][SCCL_DT_COUNT];
  uint64_t link_layout[9];
  _Atomic int link_dumped;
  _Atomic uint64_t ops_by_blocks[65];
  sccl_CUfunction exchange_fn, exchange_reduce_fn[SCCL_DT_COUNT];
  _Atomic uint64_t exchange_ops, exchange_bytes;
  uint32_t blocks_cycle[16];
  int blocks_cycle_n;
  _Atomic uint64_t blocks_cycle_next;
  sccl_CUcontext ctx;
  const transport_ops *transport;
  void *proxy;
  uint8_t *host;
  uint64_t region_bytes;
  sccl_CUdeviceptr dev_base;
  int host_registered, host_emulated;
  uint64_t slot_bytes, recv_off, flag_off, send_off, ctrl_off;
  volatile uint32_t *ctrl;
  sccl_CUdeviceptr counters, arrival, scratch[2];
  int classes;
  shared_settings shared;
  int algorithm;
  sccl_CUfunction fn[SCCL_K_COUNT][SCCL_DT_COUNT];
  sccl_CUfunction fold[SCCL_FOLD_DTYPES][SCCL_FOLD_OPS];
  sccl_CUfunction premul[SCCL_FOLD_DTYPES];
  pthread_mutex_t lock;
  sccl_CUstream last_stream;
  int stopped, closing, suspended, scratch_released;
  int lane_check_ms;
  int traffic_class;
  int kp_held;
  sccl_CUevent quarantine_done[1 + 2 * MAX_WORLD];
  int quarantine_events;
  uint64_t quarantine_bytes;
  struct sccl_engine *quarantine_next;
  uint64_t stop_ns, stopped_ns;
  int have_last;
  int ever_captured;
  sccl_CUevent order_event;
  unsigned long long capture_id;
  sccl_CUstream capture_stream;
  int serving;
  int fail_stop;
  int watched;
  struct sccl_engine *watch_next;
  const p2p_ops *p2p_transport;
  void *p2p;
  uint8_t *p2p_host;
  sccl_CUdeviceptr p2p_dev;
  sccl_CUdeviceptr p2p_counters;
  uint64_t p2p_bytes, p2p_layout[P2P_LAYOUT_WORDS];
  int p2p_host_registered, p2p_host_emulated;
  volatile uint32_t *p2p_ctrl;
  uint32_t p2p_out, p2p_masks[MAX_WORLD], p2p_channels;
  uint32_t p2p_window[MAX_WORLD][MAX_LANES];
  int p2p_windowed;
  sccl_CUfunction p2p_fn[2];
  p2p_channel p2p_ch[2][MAX_WORLD];
  sccl_CUevent p2p_ready;
  uint64_t p2p_check_ns;
  int p2p_fault_state;
  char p2p_fault[300];
  _Atomic uint64_t p2p_staged, p2p_refused, p2p_ext_ops[2];
  _Atomic uint64_t ops[SCCL_ALG_COUNT][SCCL_DT_COUNT];
  _Atomic uint64_t gather_calls, gather_ops, gather_bytes, gather_padded;
  _Atomic uint64_t scatter_calls, scatter_ops, scatter_bytes, scatter_padded;
  _Atomic uint64_t broadcast_calls, broadcast_bytes, reduce_calls;
  _Atomic uint64_t alltoall_calls, alltoall_ops, alltoall_bytes, alltoall_padded, gather_root_calls,
      scatter_root_calls;
  _Atomic uint64_t folds[SCCL_FOLD_DTYPES][SCCL_FOLD_OPS];
  _Atomic uint64_t premul_ops;
  _Atomic uint64_t p2p_sends, p2p_recvs, p2p_exchanges, p2p_ops, p2p_bytes_sent, p2p_bytes_received;
  _Atomic uint64_t chain_ops[SCCL_DT_COUNT], chain_bytes;
  _Atomic uint64_t link_ops[SCCL_LINK_KINDS], link_bytes, link_staged, graph_staged;
  _Atomic uint64_t calls, captured_calls, bytes, padded_tails, staged_unaligned, local_copies;
  _Atomic uint64_t refused_op, refused_capture;
  int receipt_id;
  uint64_t receipt_interval_ns, receipt_next_ns;
};

/* Shared CUDA driver table pointer (initialized in engine_mem.c / engine.c). */
extern SCCL_INTERNAL const sccl_cuda *cu;

static inline uint64_t round_up(uint64_t value, uint64_t to) { return (value + to - 1) / to * to; }
static inline int is_power_of_two(uint64_t v) { return v && !(v & (v - 1)); }

/* -- engine_mem.c ------------------------------------------------------------------------------ */
SCCL_INTERNAL void put_error(char *err, size_t len, const char *format, ...)
    __attribute__((format(printf, 3, 4)));
SCCL_INTERNAL int cuda_check(sccl_CUresult r, const char *what, char *err, size_t len);
SCCL_INTERNAL int allocate(sccl_engine *e, char *err, size_t len);
SCCL_INTERNAL void release_memory(sccl_engine *e);
SCCL_INTERNAL void release_reclaimable_memory(sccl_engine *e, int release_scratch);
SCCL_INTERNAL int restore_scratch_memory(sccl_engine *e, char *err, size_t len);
SCCL_INTERNAL int reserve_retired(sccl_engine *e, char *err, size_t len);
SCCL_INTERNAL ncclResult_t stage_buffer(sccl_engine *e, uint64_t bytes, int capturing, sccl_CUstream stream,
                                        sccl_CUdeviceptr *out, char *err, size_t len);
SCCL_INTERNAL sccl_CUresult copy_async(sccl_engine *e, sccl_CUdeviceptr dst, sccl_CUdeviceptr src, size_t bytes,
                                       sccl_CUstream stream);
SCCL_INTERNAL void quarantine_reclaim(void);
SCCL_INTERNAL int quarantine_add(sccl_engine *e);
SCCL_INTERNAL uint64_t sccl_quarantined_bytes(void);

/* -- engine_env.c ------------------------------------------------------------------------------ */
SCCL_INTERNAL int env_u64(const char *name, uint64_t fallback, uint64_t lo, uint64_t hi, uint64_t *out, char *err,
                          size_t len);
SCCL_INTERNAL int relayed_lanes(uint8_t flags[MAX_POSITIONS][MAX_LANES], char *err, size_t len);
SCCL_INTERNAL uint64_t relayed_positions(void);
SCCL_INTERNAL int read_settings(sccl_engine *e, int emulation, char *err, size_t len);
SCCL_INTERNAL const char *settings_difference(const shared_settings *a, const shared_settings *b);

/* -- engine_topo.c ----------------------------------------------------------------------------- */
SCCL_INTERNAL int start_progress(sccl_engine *e);
SCCL_INTERNAL int forward_windows(sccl_engine *e, char *err, size_t len);
SCCL_INTERNAL int ring_lane_window(sccl_engine *e, char *err, size_t len);
SCCL_INTERNAL int p2p_windows(sccl_engine *e, char *err, size_t len);
SCCL_INTERNAL int parse_routes(int world, int rank, const int *positions, int ring_only, int ring_prev, int ring_next,
                               route_table *t, char *err, size_t len);
SCCL_INTERNAL int gid_indices(route_table *t, char *err, size_t len);
SCCL_INTERNAL int traffic_class(int *out, char *err, size_t len);
SCCL_INTERNAL int emulated_routes(int world, int rank, int ring_only, int ring_prev, int ring_next, route_table *t,
                                  char *err, size_t len);

/* -- engine_collectives.c ---------------------------------------------------------------------- */
SCCL_INTERNAL ncclResult_t session_error(sccl_engine *e, char *message, size_t len);
SCCL_INTERNAL ncclResult_t begin_call(sccl_engine *e, const char *what, sccl_CUstream stream, call_state *call,
                                      char *err, size_t len);
SCCL_INTERNAL ncclResult_t end_call(sccl_engine *e, call_state *call, ncclResult_t result, char *err, size_t len);
SCCL_INTERNAL int pair_exchange_ok(const sccl_engine *e, uint64_t chunk);
SCCL_INTERNAL ncclResult_t launch_exchange(sccl_engine *e, sccl_CUdeviceptr input, sccl_CUdeviceptr output,
                                           sccl_CUdeviceptr local, uint64_t chunk, uint64_t stride, int32_t flags,
                                           int reduce_dtype, sccl_CUstream stream, char *err, size_t len);
SCCL_INTERNAL ncclResult_t p2p_exchange(sccl_engine *e, sccl_CUdeviceptr sent, uint64_t sent_bytes,
                                        sccl_CUdeviceptr received, uint64_t received_bytes, int capturing,
                                        sccl_CUstream stream, char *err, size_t len);

/* -- engine_p2p.c ------------------------------------------------------------------------------ */
SCCL_INTERNAL int p2p_close(sccl_engine *e, int free_memory);
SCCL_INTERNAL void p2p_stop_with_notices(sccl_engine *e, const char *why);
SCCL_INTERNAL void roce_stop_with_notices(sccl_engine *e);
SCCL_INTERNAL int p2p_open(sccl_engine *e, const route_table *routes, char *err, size_t len);
SCCL_INTERNAL int p2p_apply_windows(sccl_engine *e);
SCCL_INTERNAL ncclResult_t p2p_health(sccl_engine *e, char *message, size_t len);
SCCL_INTERNAL void p2p_fault(sccl_engine *e, const char *why);
SCCL_INTERNAL int watch_start(char *err, size_t len);
SCCL_INTERNAL void watch_add(sccl_engine *e);
SCCL_INTERNAL void watch_remove(sccl_engine *e);
SCCL_INTERNAL void fail_stop_observed(sccl_engine *e, const char *message);

/* -- engine_receipt.c -------------------------------------------------------------------------- */
SCCL_INTERNAL uint64_t realtime_ns(void);
SCCL_INTERNAL uint64_t monotonic_ns(void);
SCCL_INTERNAL void write_receipt(sccl_engine *e);
SCCL_INTERNAL void refresh_receipt(sccl_engine *e);
SCCL_INTERNAL void start_receipts(sccl_engine *e);
SCCL_INTERNAL void dump_links(sccl_engine *e, const char *why, int device);
SCCL_INTERNAL void dump_teardown(sccl_engine *e, uint64_t stop_ns, uint64_t stopped_ns, uint64_t destroyed_ns);

#endif
