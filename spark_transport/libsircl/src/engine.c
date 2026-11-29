/* SIRCL session engine (engine.h). */
#define _GNU_SOURCE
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

/* The local features of SIRCL's native proxy this library relies on: bit 0, roce_destroy returns the number
 * of verbs calls that failed (a failed release keeps the arena allocated); bit 1, link op word bit 24 makes
 * the proxy post the op's own items as their flags only (the pair exchange with no input); bit 2, sparse
 * peer route tables allow unconnected non-neighbor peers (-1 on every lane) for LIBSIRCL_RING_ONLY=1. */
enum { ROCE_FEATURE_DESTROY_COUNT = 1u, ROCE_FEATURE_OWN_FLAGS = 2u, ROCE_FEATURE_SPARSE_PEERS = 4u,
       ROCE_FEATURES_NEEDED = ROCE_FEATURE_DESTROY_COUNT | ROCE_FEATURE_OWN_FLAGS | ROCE_FEATURE_SPARSE_PEERS };

#define PROXY_OPS(tag, label)                                                                          \
  {label, sccl_##tag##_roce_abi_version, sccl_##tag##_roce_layout, sccl_##tag##_roce_blob_bytes,         \
   sccl_##tag##_roce_create, sccl_##tag##_roce_local_blob, sccl_##tag##_roce_connect,                    \
   sccl_##tag##_roce_lane_check, sccl_##tag##_roce_start, sccl_##tag##_roce_stop, sccl_##tag##_roce_failed, \
   sccl_##tag##_roce_error, sccl_##tag##_roce_stat, sccl_##tag##_roce_destroy,                           \
   sccl_##tag##_roce_chain_layout, sccl_##tag##_roce_set_chain, sccl_##tag##_roce_set_forward,           \
   sccl_##tag##_roce_link_layout, sccl_##tag##_roce_set_links, sccl_##tag##_roce_set_trace,               \
   sccl_##tag##_roce_trace_take, sccl_##tag##_roce_local_features}
static const transport_ops verbs_ops = PROXY_OPS(hw, "verbs");
static const transport_ops emulation_ops = PROXY_OPS(emu, "emulation");

int sccl_verbs_available(void);

/* -- SIRCL's point-to-point native library (src/transport/sircl_p2p_proxy.c), compiled once per transport --- */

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
/* The local feature word of SIRCL change LF (p2p_local_features; bit 0: p2p_destroy returns the number of
 * verbs calls that failed, which decides whether the channels' arena may be freed). The setup check is
 * compiled by default (Makefile P2P_FEATURES=1, CMake LIBSIRCL_P2P_FEATURES), which needs a vendored source
 * that defines the word; a build with the option off relies on the build's SHA-256 check of the copy. */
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
  /* Stops the progress thread and releases every verbs object; the number of verbs calls that failed. */
  int (*destroy)(void *);
#ifdef SCCL_P2P_LOCAL_FEATURES
  unsigned (*local_features)(void);
#endif
} p2p_ops;

#define P2P_OPS(tag)                                                                                      \
  {sccl_##tag##_p2p_abi_version, sccl_##tag##_p2p_layout, sccl_##tag##_p2p_blob_bytes, sccl_##tag##_p2p_create, \
   sccl_##tag##_p2p_local_blob, sccl_##tag##_p2p_connect, sccl_##tag##_p2p_lane_check,                    \
   sccl_##tag##_p2p_set_windows, sccl_##tag##_p2p_start, sccl_##tag##_p2p_stop, sccl_##tag##_p2p_failed,  \
   sccl_##tag##_p2p_error, sccl_##tag##_p2p_stat, sccl_##tag##_p2p_peer_stat,                             \
   sccl_##tag##_p2p_destroy P2P_FEATURES_ENTRY(tag)}
static const p2p_ops p2p_verbs_ops = P2P_OPS(hw);
static const p2p_ops p2p_emulation_ops = P2P_OPS(emu);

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
/* The chain schedule's defaults, SIRCL's (oneshot/runtime.py). */
#define DEFAULT_CHAIN_SLOTS 4u
#define DEFAULT_CHAIN_SLOT_BYTES (1u << 20)
#define DEFAULT_CHAIN_CHUNK_BYTES (512u << 10)
#define DEFAULT_CHAIN_BLOCKS 4u
#define DEFAULT_CHAIN_UNROLL 4u
/* The link collectives' defaults, SIRCL's: link slots 2 W (8 to 32), slots of 512 KiB that grow to the
 * largest configured piece up to 1 MiB, pieces of 512 KiB, 4 blocks per role, 4 packs per thread per pass,
 * staggers of one round when the slots hold them. */
#define DEFAULT_LINK_SLOT_BYTES (512u << 10)
#define MAX_AUTO_LINK_SLOT_BYTES (1u << 20)
#define DEFAULT_LINK_CHUNK_BYTES (512u << 10)
#define DEFAULT_LINK_BLOCKS 4u
#define DEFAULT_LINK_UNROLL 4u
#define MIN_DEFAULT_LINK_SLOTS 8u
#define LINK_MAX_SLOTS 32u
#define MAX_RING_STAGGER 4u
/* Bytes of every rank's chunk one link reduce-scatter op carries (a call's chunks are split into column
 * tiles of at most this size; each element's arithmetic does not depend on the split). */
#define DEFAULT_LINK_TILE_BYTES (16u << 20)
enum { SCHEDULE_PIECES = 0, SCHEDULE_CHAIN = 1, SCHEDULE_AUTO = 2, SCHEDULE_RING = 3 };
/* The collectives with minimums and pieces of their own: the all-reduce (message bytes), the all-gather
 * (output bytes) and the reduce-scatter (input bytes). */
enum { COLL_REDUCE = 0, COLL_GATHER = 1, COLL_SCATTER = 2, COLLECTIVES = 3 };
static const uint64_t default_chain_mins[COLLECTIVES] = {8u << 20, 8u << 20, 4u << 20};
/* The pair plan (RUNBOOK.md section 3.6 gives the measurement): a pair without SIRCL_LARGE_SCHEDULE that is
 * joined by cables, or given a ring plan, runs all-reduces from PAIR_RING_MIN_BYTES, all-gathers from
 * PAIR_GATHER_RING_MIN_BYTES of output (1 MiB shards) and reduce-scatters from PAIR_SCATTER_RING_MIN_BYTES of
 * input (link ops in column tiles) as one ring op each, with the pieces and blocks per
 * role of the plan's step for the call's size (all-reduce: message bytes; all-gather: shard bytes;
 * reduce-scatter: input bytes), one
 * block per role throughout. Below the minimums the one-shot and two-shot pieces stay (up to 1.5 MiB the
 * two-shot op is as fast or faster; from 2 MiB the ring is faster on buffers that change between calls). A
 * pair
 * joined through relays without a ring plan runs all-reduces from the chain minimum as one chain op. */
#define PAIR_RING_MIN_BYTES (2u << 20)
#define PAIR_GATHER_RING_MIN_BYTES (2u << 20)
#define PAIR_SCATTER_RING_MIN_BYTES (4u << 20)
/* The cycle plan (STATUS.md, "the path of four ... and the cycle of eight"): a communicator of three or more
 * ranks without SIRCL_LARGE_SCHEDULE, given a ring plan (LIBSIRCL_RING_WINDOW), whose ring in chain order
 * closes over cables only (no rank of a ring edge reaches the other through relays, by every rank's
 * LIBSIRCL_FORWARD_WINDOWS, exchanged at setup), runs all-reduces (message bytes), all-gathers (output bytes)
 * and reduce-scatters (input bytes) from CYCLE_RING_MIN_BYTES as one ring op each with the ring's default
 * geometry, and the pieces below. On the cycle of eight Sparks the ring overtakes the pieces between 4 and
 * 8 MiB for all three. Every variable set in the environment keeps its value; paths, pairs and groups
 * without a ring plan keep their schedules. */
#define CYCLE_RING_MIN_BYTES (8u << 20)
typedef struct {
  uint64_t from;
  uint32_t piece, blocks;
} plan_step;
static const plan_step pair_reduce_plan[] = {{0, 256u << 10, 1}};
static const plan_step pair_gather_plan[] = {{0, 128u << 10, 1}, {2u << 20, 256u << 10, 1}, {16u << 20, 512u << 10, 1}};
/* Reduce-scatters by input bytes (every rank's chunk). */
static const plan_step pair_scatter_plan[] = {{0, 256u << 10, 1}, {64u << 20, 512u << 10, 1}};
static const uint64_t default_ring_mins[COLLECTIVES] = {4u << 20, 8u << 20, 4u << 20};
static const char *const link_kind_names[SCCL_LINK_KINDS] = {"chain_gather", "chain_scatter", "ring_gather",
                                                             "ring_scatter", "ring_reduce"};
static const unsigned link_roles[SCCL_LINK_KINDS] = {4, 2, 2, 2, 3};

/* SIRCL's point-to-point channels (p2p/protocol.py and p2p/settings.py): the native p2p_layout words, the
 * control line's words, the kernels' error kinds, the header's last-item bit and SIRCL's defaults. A window
 * holds 1 to P2P_MAX_WINDOW_CHUNKS chunks (p2p_set_windows: P2P_INFLIGHT - 8). */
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

/* The native layer's ring links post through relays in chunks of 32 KiB and accept a ring window of 1 to
 * 60 such chunks (roce_set_links). */
enum { RING_WINDOW_CHUNK = 32768, RING_WINDOW_MAX_CHUNKS = 60 };
enum { ALG_AUTO = -1 };
/* LIBSIRCL_FAIL_STOP's modes (see fail_stop). */
enum { FAIL_STOP_EXIT = 1, FAIL_STOP_ABORT = 2 };

/* Settings every rank must share; compared field by field at setup. */
typedef struct {
  uint32_t magic, version, world, lanes;
  uint64_t slot_bytes, capacity, large_piece, oneshot_max;
  uint32_t threads, blocks, large_blocks, packs_per_thread;
  uint32_t spin_limit, one_block, algorithm_plus_one, transport;
  /* graph_staging: a call under CUDA graph capture that needs more staging than the communicator holds
   * takes a graph allocation (the driver and device support stream-ordered allocation). Agreed at setup,
   * so every rank stages captured calls the same way. */
  uint32_t startup_wait_us, serving_wait_us, proxy_abi, graph_staging;
  char kernel_pack[72], fold_pack[72], links_pack[72];
  /* The chain schedule: SIRCL_LARGE_SCHEDULE, geometry, and the chain order (ranks by chain index). */
  uint32_t large_schedule, chain_slots, chain_chunk, chain_blocks, chain_unroll;
  /* Fail-stop's mode (LIBSIRCL_FAIL_STOP, 0 for a communicator of one rank). */
  uint32_t fail_stop;
  uint64_t chain_slot_bytes;
  /* Smallest collective (COLL_*) that auto runs as a chain op, and that a ring schedule runs as a ring op. */
  uint64_t chain_mins[COLLECTIVES], ring_mins[COLLECTIVES];
  int32_t chain_order[8];
  /* The link collectives: schedules of the all-gather and the reduce-scatter, link geometry, pieces per
   * collective (COLL_*), staggers, whether the ring that closes the chain runs (LIBSIRCL_RING_WINDOW
   * set), the reduce-scatter's column tile. */
  uint32_t gather_schedule, scatter_schedule, link_slots, link_blocks, link_unroll, ring_on;
  uint32_t ring_stagger, ring_gather_stagger, link_chunk[COLLECTIVES];
  /* The wait regime at setup (LIBSIRCL_WAIT_REGIME: 0 startup, 1 serving). */
  uint32_t wait_regime;
  uint64_t link_slot_bytes, link_tile;
  /* Blocks per role and pieces per collective: chunk_set[c] when a link chunk variable sets the piece,
   * coll_blocks[c] from LIBSIRCL_<collective>_LINK_BLOCKS (0: unset), blocks_set when SIRCL_LINK_BLOCKS
   * sets link_blocks; pair_plan when the pair plan chooses the rest by size. */
  uint32_t chunk_set[COLLECTIVES], coll_blocks[COLLECTIVES], blocks_set, pair_plan;
  /* The cycle plan (see CYCLE_RING_MIN_BYTES) applies; the ring all-reduce's relay form
   * (LIBSIRCL_RING_REDUCE_PASSES, see sccl_engine.ring_reduce_passes); neighbor-only ring mode
   * (LIBSIRCL_RING_ONLY=1: direct ring neighbor queue pairs only, zero diagonal queue pairs or relays). */
  uint32_t cycle_plan, ring_reduce_passes, ring_only;
  /* Point-to-point channels: on (LIBSIRCL_P2P_CHANNELS on a communicator of three or more ranks), the native
   * library's ABI, SIRCL's channel geometry (SIRCL_P2P_*) and the point-to-point pack. */
  uint32_t p2p_on, p2p_abi, p2p_slots, p2p_blocks, p2p_threads, p2p_unroll, p2p_chunk, p2p_reserved;
  uint64_t p2p_slot_bytes;
  char p2p_pack[72];
} shared_settings;

typedef struct {
  char error[400];
  shared_settings settings;
  /* Bit p: this rank's lanes toward rank p can carry point-to-point channel items (every lane direct, or
   * relayed with a point-to-point window); every rank builds the same channel table from these masks. */
  uint32_t p2p_out, p2p_reserved;
} setup_record;

/* Ahead of each rank's connection records in the second setup exchange: whether its point-to-point
 * channel context opened (0: the group has no channel, 1: opened, 2: failed, `p2p_error` says why). */
typedef struct {
  uint32_t p2p_state, reserved;
  char p2p_error[296];
} link_header;

/* One direction of the channel with one peer on this rank: its own stream (a receive waits on its stream
 * until the peer sends, so no other work may queue behind it), the event that joins the stream back to the
 * caller's, whether the group being issued uses it, its staging buffer (drivers without stream-ordered
 * allocation) and its counts. The channel's item sequence counter lives on the device (e->p2p_counters), so
 * CUDA graphs captured on the channel advance it on every replay. */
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

struct sccl_engine {
  int world, rank, lanes, device, position;
  int positions[MAX_WORLD];
  /* Every rank's relayed positions (bit p: LIBSIRCL_FORWARD_WINDOWS gives that rank a nonzero window toward
   * position p), from the first setup exchange; the cycle plan reads them. */
  uint64_t relayed[MAX_WORLD];
  /* The chain schedule: on when chain_on; this rank's chain index and neighbors (-1 at an end), the
   * chain area's offset in the arena and the chain op counters (4 device words). */
  int chain_on, chain_index, chain_prev, chain_next;
  /* Forward windows (bytes in flight per lane toward each rank through relays; 0: direct) and chunk. */
  uint32_t forward[MAX_WORLD][MAX_LANES], forward_chunk, forward_lanes;
  uint64_t chain_off;
  sccl_CUdeviceptr chain_counters;
  sccl_CUfunction chain_fn[SCCL_DT_COUNT];
  /* The link collectives: on when link_on; the ring's neighbors and this rank's ring window; the link area's
   * offset, its counters (SCCL_LINK_COUNTER_WORDS device words), piece counters and decision words, the
   * reduce-scatter's partial scratch (one tile), and the staging buffers of unaligned link and chain ops
   * (grown outside graph capture; earlier ones are kept until destroy, since queued work and captured
   * graphs may still use them). */
  int link_on, ring_prev, ring_next;
  uint32_t ring_window;
  /* The CPUs the transport's progress thread may run on (a CPU list, or "unpinned"). */
  char progress_cpus[160];
  /* The ring all-reduce's form (LIBSIRCL_RING_REDUCE_PASSES, agreed at setup): 2 (default), the relay stores
   * its result to link 3's slot, then copies the slot to the output; 1, it stores both in one pass. Both
   * speak the same protocol and are designed to write the same bytes, but one run of the one-pass form on a
   * GB10 returned differing bits on one rank (STATUS.md), so 1 needs LIBSIRCL_RING_REDUCE_ONE_PASS_RESEARCH=1. */
  int ring_reduce_passes;
  uint64_t link_off;
  sccl_CUdeviceptr link_counters, piece_counters, link_scratch;
  sccl_CUdeviceptr stage, *retired_stage;
  uint64_t stage_bytes;
  int retired, retired_room;
  /* The graph allocation of the call in progress under capture (0: none), its bytes and the capturing
   * stream; freed on that stream at the call's end, so the graph owns it. */
  sccl_CUdeviceptr call_stage;
  uint64_t call_stage_bytes;
  sccl_CUstream call_stage_stream;
  sccl_CUfunction link_fn[SCCL_LINK_KINDS][SCCL_DT_COUNT];
  /* The link area's layout (the native layer's offsets: receive, own, flag lines, ready, consumed, sent,
   * credit, control, total) and whether its timed-out dump was written (LIBSIRCL_LINK_DUMP). */
  uint64_t link_layout[9];
  _Atomic int link_dumped;
  /* Link ops (pair exchanges included) by blocks per role, 1 to 64. */
  _Atomic uint64_t ops_by_blocks[65];
  /* The pair exchange entry (sircl_ring_exchange) and its op and byte counts. */
  sccl_CUfunction exchange_fn, exchange_reduce_fn[SCCL_DT_COUNT];
  _Atomic uint64_t exchange_ops, exchange_bytes;
  /* LIBSIRCL_LINK_BLOCKS_CYCLE (a test hook): blocks per role of successive link ops, cycling. */
  uint32_t blocks_cycle[16];
  int blocks_cycle_n;
  _Atomic uint64_t blocks_cycle_next;
  sccl_CUcontext ctx;
  const transport_ops *transport;
  void *proxy;
  /* arena */
  uint8_t *host;
  uint64_t region_bytes;
  sccl_CUdeviceptr dev_base;
  int host_registered, host_emulated;
  uint64_t slot_bytes, recv_off, flag_off, send_off, ctrl_off;
  volatile uint32_t *ctrl;
  /* device words: counters (epoch, stage, tail, poison, phase arrivals) and the arrival pair; scratch[0]
   * holds one slot (staged inputs, unaligned outputs), scratch[1] holds W slots (gathered rows) */
  sccl_CUdeviceptr counters, arrival, scratch[2];
  int classes;
  /* settings */
  shared_settings shared;
  int algorithm;
  sccl_CUfunction fn[SCCL_K_COUNT][SCCL_DT_COUNT];
  sccl_CUfunction fold[SCCL_FOLD_DTYPES][SCCL_FOLD_OPS];
  /* per-call state, under lock */
  pthread_mutex_t lock;
  sccl_CUstream last_stream;
  /* Teardown: the progress thread stopped (sccl_engine_teardown_stop), when its stop was requested and
   * when it had stopped (CLOCK_REALTIME nanoseconds). */
  int stopped, closing;
  int lane_check_ms;  /* LIBSIRCL_LANE_CHECK_MS: the lane check's bound */
  int traffic_class;  /* SIRCL_TRAFFIC_CLASS or NCCL_IB_TC */
  int kp_held;  /* this engine holds a reference on its context's kernel-pack entry (sccl_kp_load) */
  /* Quarantine (sccl_engine_destroy after an abort with a launch still running): the events recorded
   * behind the last launch and the channels' work, the bytes held, the next quarantined engine. */
  sccl_CUevent quarantine_done[1 + 2 * MAX_WORLD];
  int quarantine_events;
  uint64_t quarantine_bytes;
  struct sccl_engine *quarantine_next;
  uint64_t stop_ns, stopped_ns;
  int have_last;
  /* Sticky flag set whenever any collective, P2P, or EP op enters CUDA graph capture on this
   * communicator (accessed via GCC atomics). On ncclCommAbort, a captured communicator cannot
   * be proved idle via StreamQuery(last_stream) because graphs may replay on any stream. */
  int ever_captured;
  sccl_CUevent order_event;
  unsigned long long capture_id;
  sccl_CUstream capture_stream;
  int serving;
  /* Fail-stop (LIBSIRCL_FAIL_STOP): FAIL_STOP_EXIT or FAIL_STOP_ABORT when this communicator asks for it;
   * whether it is on the watcher's list (under watch_lock), and the next one on it. */
  int fail_stop;
  int watched;
  struct sccl_engine *watch_next;
  /* Point-to-point channels (see "point-to-point channels" below): the native library and context, the
   * arena (host and device addresses, bytes, p2p_layout words, control line), the per-channel device
   * counters ({seq, arrival} pairs, 2 * MAX_WORLD * 8 bytes), every rank's p2p_out mask and this rank's
   * channels, the windows of this rank's lanes (LIBSIRCL_P2P_WINDOWS), the kernels, the channels by direction
   * (0: receive, 1: send) and peer, the event that orders a group's channels after the caller's stream, the
   * lane check's duration, a failure to enqueue (which poisons the channels), the messages staged and the
   * calls refused (no channel with the peer, or graph staging without stream-ordered allocation). */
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
  sccl_CUfunction ep_dispatch_fn, ep_combine_xfer_fn, ep_combine_reduce_fn[SCCL_DT_COUNT];
  /* Cooperative co-residency verification for SIRCL-EP (computed once in p2p_open with e->ctx current). */
  int ep_coop_ok;
  char ep_coop_reason[256];
  p2p_channel p2p_ch[2][MAX_WORLD];
  sccl_CUevent p2p_ready;
  uint64_t p2p_check_ns;
  /* Lock-free safe publication of p2p_fault: 0=empty, 1=writing, 2=published (GCC atomics). */
  int p2p_fault_state;
  char p2p_fault[300];
  _Atomic uint64_t p2p_staged, p2p_refused, ep_dispatches, ep_combines;
  /* receipts */
  _Atomic uint64_t ops[SCCL_ALG_COUNT][SCCL_DT_COUNT];
  _Atomic uint64_t gather_calls, gather_ops, gather_bytes, gather_padded;
  _Atomic uint64_t scatter_calls, scatter_ops, scatter_bytes, scatter_padded;
  _Atomic uint64_t broadcast_calls, reduce_calls;
  _Atomic uint64_t alltoall_calls, alltoall_ops, alltoall_bytes, alltoall_padded, gather_root_calls,
      scatter_root_calls;
  _Atomic uint64_t folds[SCCL_FOLD_DTYPES][SCCL_FOLD_OPS];
  _Atomic uint64_t p2p_sends, p2p_recvs, p2p_exchanges, p2p_ops, p2p_bytes_sent, p2p_bytes_received;
  _Atomic uint64_t chain_ops[SCCL_DT_COUNT], chain_bytes;
  _Atomic uint64_t link_ops[SCCL_LINK_KINDS], link_bytes, link_staged, graph_staged;
  _Atomic uint64_t calls, captured_calls, bytes, padded_tails, staged_unaligned, local_copies;
  _Atomic uint64_t refused_op, refused_capture;
  /* Receipt file: this communicator's number among the process's communicators (in the file name), the
   * refresh interval (LIBSIRCL_RECEIPT_INTERVAL_S; 0: only at creation and destroy) and the next refresh. */
  int receipt_id;
  uint64_t receipt_interval_ns, receipt_next_ns;
};

static const sccl_cuda *cu;

static void put_error(char *err, size_t len, const char *format, ...) {
  if (!err || !len) return;
  va_list args;
  va_start(args, format);
  vsnprintf(err, len, format, args);
  va_end(args);
}

static uint64_t round_up(uint64_t value, uint64_t to) { return (value + to - 1) / to * to; }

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

/* -- settings -------------------------------------------------------------------------------- */

static int env_u64(const char *name, uint64_t fallback, uint64_t lo, uint64_t hi, uint64_t *out, char *err,
                   size_t len) {
  const char *text = sccl_env(name);
  if (!text || !*text) {
    *out = fallback;
    return 0;
  }
  char *end;
  errno = 0;
  /* Digits only: strtoull would also take a sign ("-1" wraps to a huge value) and leading spaces. */
  unsigned long long value = text[0] >= '0' && text[0] <= '9' ? strtoull(text, &end, 10) : (end = (char *)text, 0);
  if (errno || *end || end == text || value < lo || value > hi) {
    put_error(err, len, "%s=%s must be an integer from %" PRIu64 " to %" PRIu64, name, text, lo, hi);
    return -1;
  }
  *out = value;
  return 0;
}

static int env_seconds_us(const char *name, double fallback, uint32_t *out, char *err, size_t len) {
  const char *text = sccl_env(name);
  double seconds = fallback;
  if (text && *text) {
    char *end;
    seconds = strtod(text, &end);
    if (*end || !(seconds >= 1e-6 && seconds <= 4294.0)) {
      put_error(err, len, "%s=%s must be between 1e-6 and 4294 seconds", name, text);
      return -1;
    }
  }
  double micros = seconds * 1e6 + 0.5;
  *out = micros >= 4294967295.0 ? 0xFFFFFFFFu : micros < 1 ? 1u : (uint32_t)micros;
  return 0;
}

static int is_power_of_two(uint64_t v) { return v && !(v & (v - 1)); }

/* A schedule variable: pieces (unset), chain, auto or ring. */
static int schedule_setting(const char *name, uint32_t *out, char *err, size_t len) {
  const char *text = sccl_env(name);
  if (!text || !*text || !strcmp(text, "pieces")) {
    *out = SCHEDULE_PIECES;
  } else if (!strcmp(text, "chain")) {
    *out = SCHEDULE_CHAIN;
  } else if (!strcmp(text, "auto")) {
    *out = SCHEDULE_AUTO;
  } else if (!strcmp(text, "ring")) {
    *out = SCHEDULE_RING;
  } else {
    put_error(err, len, "%s=%s: one of pieces, chain, auto, ring", name, text);
    return -1;
  }
  return 0;
}

/* Per-collective minimums: the defaults, or the variable's value for every collective (SIRCL's rule). */
static int minimum_setting(const char *name, const uint64_t *defaults, uint64_t *out, char *err, size_t len) {
  uint64_t v;
  const char *text = sccl_env(name);
  for (int c = 0; c < COLLECTIVES; ++c) out[c] = defaults[c];
  if (!text || !*text) return 0;
  if (env_u64(name, 0, 0, UINT64_MAX >> 1, &v, err, len)) return -1;
  for (int c = 0; c < COLLECTIVES; ++c) out[c] = v;
  return 0;
}

/* Link slots a staggered ring link needs (SIRCL's protocol.ring_stagger_slots). */
static uint32_t stagger_slots(int world, uint32_t stagger) {
  return stagger ? stagger * (uint32_t)(world - 1) + 2u : 2u;
}

/* A ring stagger variable: auto (unset) gives one round when the link slots hold it, else 0. */
static int stagger_setting(const char *name, const shared_settings *s, int world, uint32_t *out, char *err,
                           size_t len) {
  const char *text = sccl_env(name);
  if (!text || !*text || !strcmp(text, "auto")) {
    *out = s->link_slots >= stagger_slots(world, 1) ? 1u : 0u;
    return 0;
  }
  uint64_t v;
  if (env_u64(name, 0, 0, MAX_RING_STAGGER, &v, err, len)) return -1;
  if (s->link_slots < stagger_slots(world, (uint32_t)v)) {
    put_error(err, len, "%s=%s needs %u link slots (SIRCL_LINK_SLOTS), the session has %u", name, text,
              stagger_slots(world, (uint32_t)v), s->link_slots);
    return -1;
  }
  *out = (uint32_t)v;
  return 0;
}

/* The link collectives' settings (SIRCL's names and defaults) and the ring plan. `pair_plan`: the pair
 * plan applies (see PAIR_RING_MIN_BYTES), which runs the ring without LIBSIRCL_RING_WINDOW (window 0,
 * cables both ways). */
static int link_settings(sccl_engine *e, shared_settings *s, int pair_plan, char *err, size_t len) {
  static const char *const piece_names[COLLECTIVES] = {"SIRCL_REDUCE_LINK_CHUNK_BYTES",
                                                       "SIRCL_GATHER_LINK_CHUNK_BYTES",
                                                       "SIRCL_SCATTER_LINK_CHUNK_BYTES"};
  uint64_t v, configured[COLLECTIVES], session_piece, wanted = 0;
  uint32_t slots_default = 2u * (uint32_t)e->world;
  if (slots_default < MIN_DEFAULT_LINK_SLOTS) slots_default = MIN_DEFAULT_LINK_SLOTS;
  if (slots_default > LINK_MAX_SLOTS) slots_default = LINK_MAX_SLOTS;
  if (env_u64("SIRCL_LINK_SLOTS", slots_default, 2, LINK_MAX_SLOTS, &v, err, len)) return -1;
  s->link_slots = (uint32_t)v;
  if (env_u64("SIRCL_LINK_CHUNK_BYTES", 0, 0, 1u << 31, &session_piece, err, len)) return -1;
  wanted = session_piece;
  for (int c = 0; c < COLLECTIVES; ++c) {
    if (env_u64(piece_names[c], 0, 0, 1u << 31, &configured[c], err, len)) return -1;
    if (configured[c] > wanted) wanted = configured[c];
  }
  /* The slot holds the largest configured piece: rounded up to 4096 bytes, at least the default and,
   * unless SIRCL_LINK_SLOT_BYTES sets it, at most 1 MiB. */
  wanted = round_up(wanted, SLOT_ALIGNMENT);
  uint64_t auto_slot = wanted > DEFAULT_LINK_SLOT_BYTES && wanted <= MAX_AUTO_LINK_SLOT_BYTES ? wanted
                                                                                              : DEFAULT_LINK_SLOT_BYTES;
  if (env_u64("SIRCL_LINK_SLOT_BYTES", auto_slot, SLOT_ALIGNMENT, 1u << 31, &v, err, len)) return -1;
  if (v % SLOT_ALIGNMENT) {
    put_error(err, len, "SIRCL_LINK_SLOT_BYTES must be a multiple of %d bytes", SLOT_ALIGNMENT);
    return -1;
  }
  s->link_slot_bytes = v;
  int session_configured = session_piece != 0;
  if (!session_piece) session_piece = DEFAULT_LINK_CHUNK_BYTES < v ? DEFAULT_LINK_CHUNK_BYTES : v;
  for (int c = 0; c < COLLECTIVES; ++c) {
    uint64_t piece = configured[c] ? configured[c] : session_piece;
    s->chunk_set[c] = configured[c] || session_configured;
    if (piece < PACK || piece % PACK || piece > s->link_slot_bytes) {
      put_error(err, len, "%s of %" PRIu64 " bytes must be a multiple of 16 up to the link slot of %" PRIu64 " bytes",
                configured[c] ? piece_names[c] : "SIRCL_LINK_CHUNK_BYTES", piece, s->link_slot_bytes);
      return -1;
    }
    s->link_chunk[c] = (uint32_t)piece;
  }
  if (env_u64("SIRCL_LINK_BLOCKS", DEFAULT_LINK_BLOCKS, 1, 64, &v, err, len)) return -1;
  s->link_blocks = (uint32_t)v;
  const char *blocks = sccl_env("SIRCL_LINK_BLOCKS");
  s->blocks_set = blocks && *blocks;
  static const char *const block_names[COLLECTIVES] = {"LIBSIRCL_REDUCE_LINK_BLOCKS", "LIBSIRCL_GATHER_LINK_BLOCKS",
                                                       "LIBSIRCL_SCATTER_LINK_BLOCKS"};
  static const char *const sircl_block_names[COLLECTIVES] = {"SIRCL_REDUCE_LINK_BLOCKS", "SIRCL_GATHER_LINK_BLOCKS",
                                                             "SIRCL_SCATTER_LINK_BLOCKS"};
  for (int c = 0; c < COLLECTIVES; ++c) {
    /* LIBSIRCL_<collective>_LINK_BLOCKS, else SIRCL's SIRCL_<collective>_LINK_BLOCKS. */
    const char *own = sccl_env(block_names[c]);
    if (env_u64(own && *own ? block_names[c] : sircl_block_names[c], 0, 0, 64, &v, err, len)) return -1;
    s->coll_blocks[c] = (uint32_t)v;
  }
  /* A test hook: LIBSIRCL_LINK_BLOCKS_CYCLE=<n>[,<n>...] gives successive link ops these blocks per role in
   * turn (every rank issues the same ops, so every rank cycles alike), to exercise launches of one kernel
   * type with different grids. */
  e->blocks_cycle_n = 0;
  const char *cycle = sccl_env("LIBSIRCL_LINK_BLOCKS_CYCLE");
  if (cycle && *cycle) {
    char copy[160];
    snprintf(copy, sizeof copy, "%s", cycle);
    for (char *save = NULL, *item = strtok_r(copy, ",", &save); item; item = strtok_r(NULL, ",", &save)) {
      char *end;
      long n = strtol(item, &end, 10);
      if (*end || n < 1 || n > 64 || e->blocks_cycle_n == 16) {
        put_error(err, len, "LIBSIRCL_LINK_BLOCKS_CYCLE=%s: up to 16 block counts of 1 to 64", cycle);
        return -1;
      }
      e->blocks_cycle[e->blocks_cycle_n++] = (uint32_t)n;
    }
  }
  s->pair_plan = (uint32_t)pair_plan;
  if (env_u64("SIRCL_LINK_UNROLL", DEFAULT_LINK_UNROLL, 1, SCCL_CHAIN_MAX_UNROLL, &v, err, len)) return -1;
  s->link_unroll = (uint32_t)v;
  if (stagger_setting("SIRCL_RING_STAGGER", s, e->world, &s->ring_stagger, err, len) ||
      stagger_setting("SIRCL_RING_GATHER_STAGGER", s, e->world, &s->ring_gather_stagger, err, len))
    return -1;
  if (env_u64("LIBSIRCL_LINK_TILE_BYTES", DEFAULT_LINK_TILE_BYTES, PACK, 1u << 30, &v, err, len)) return -1;
  if (v % PACK || (v + s->link_chunk[COLL_SCATTER] - 1) / s->link_chunk[COLL_SCATTER] > SCCL_LINK_PIECE_COUNTERS) {
    put_error(err, len, "LIBSIRCL_LINK_TILE_BYTES must be a multiple of 16 of at most %d reduce-scatter pieces",
              SCCL_LINK_PIECE_COUNTERS);
    return -1;
  }
  s->link_tile = v;
  /* The ring that closes the chain runs when the layout's ring plan says so (SIRCL's routes.ring_window,
   * printed by tools/site_routes.py): LIBSIRCL_RING_WINDOW is this rank's ring window, the bytes each lane
   * toward the next rank of the ring keeps unacknowledged through relays (0: a cable). */
  const char *ring = sccl_env("LIBSIRCL_RING_WINDOW");
  s->ring_on = (ring && *ring) || pair_plan || (s->ring_only && e->world > 1);
  e->ring_window = 0;
  if (ring && *ring) {
    if (env_u64("LIBSIRCL_RING_WINDOW", 0, 0, 0xFFFFFFFFu, &v, err, len)) return -1;
    if (v && (v < RING_WINDOW_CHUNK || v / RING_WINDOW_CHUNK > RING_WINDOW_MAX_CHUNKS)) {
      put_error(err, len, "LIBSIRCL_RING_WINDOW=%" PRIu64 " must be 0 or hold 1 to %d chunks of %d bytes", v,
                RING_WINDOW_MAX_CHUNKS, RING_WINDOW_CHUNK);
      return -1;
    }
    e->ring_window = (uint32_t)v;
  }
  return 0;
}

/* The first setup exchange's record: the rank's position and its relayed positions. */
typedef struct {
  int32_t position;
  uint32_t reserved;
  uint64_t relayed;
} position_record;

/* LIBSIRCL_RELAYED_LANES, "<position>=<0|1>[/<0|1>],...": 1 for every lane toward that position that crosses
 * relays, whatever its windows. tools/site_routes.py prints it on every rank of a layout with relays, so a
 * relayed lane is known as relayed even when no forward or point-to-point window is printed for it (for
 * example with --max-window 0). Fills `flags` (position by lane); -1 with `err` on a malformed value. */
static int relayed_lanes(uint8_t flags[MAX_POSITIONS][MAX_LANES], char *err, size_t len) {
  memset(flags, 0, sizeof(uint8_t[MAX_POSITIONS][MAX_LANES]));
  const char *text = sccl_env("LIBSIRCL_RELAYED_LANES");
  if (!text || !*text) return 0;
  if (strlen(text) >= 1024) {
    put_error(err, len, "LIBSIRCL_RELAYED_LANES is longer than 1023 characters");
    return -1;
  }
  char copy[1024];
  snprintf(copy, sizeof copy, "%s", text);
  for (char *save = NULL, *entry = strtok_r(copy, ",", &save); entry; entry = strtok_r(NULL, ",", &save)) {
    char *equals = strchr(entry, '='), *end;
    long position = equals ? strtol(entry, &end, 10) : -1;
    if (!equals || end != equals || position < 0 || position >= MAX_POSITIONS) {
      put_error(err, len, "LIBSIRCL_RELAYED_LANES entry '%s' is not <position 0-63>=<0|1>[/<0|1>]", entry);
      return -1;
    }
    int lane = 0;
    for (char *save2 = NULL, *value = strtok_r(equals + 1, "/", &save2); value;
         value = strtok_r(NULL, "/", &save2), ++lane) {
      if (lane >= MAX_LANES || (strcmp(value, "0") && strcmp(value, "1"))) {
        put_error(err, len, "LIBSIRCL_RELAYED_LANES entry for position %ld needs 1 or 2 flags of 0 or 1", position);
        return -1;
      }
      flags[position][lane] = value[0] == '1';
    }
  }
  return 0;
}

/* The positions reached through relays, as bits: those LIBSIRCL_FORWARD_WINDOWS gives a nonzero window
 * toward, and those LIBSIRCL_RELAYED_LANES marks. A malformed entry counts as none here (read_settings and
 * forward_windows() report it). */
static uint64_t relayed_positions(void) {
  uint8_t flags[MAX_POSITIONS][MAX_LANES];
  uint64_t mask = 0;
  if (relayed_lanes(flags, NULL, 0) == 0)
    for (int p = 0; p < MAX_POSITIONS; ++p)
      for (int l = 0; l < MAX_LANES; ++l)
        if (flags[p][l]) mask |= 1ull << p;
  const char *text = sccl_env("LIBSIRCL_FORWARD_WINDOWS");
  if (!text || !*text) return mask;
  char copy[1024];
  snprintf(copy, sizeof copy, "%s", text);
  for (char *save = NULL, *entry = strtok_r(copy, ",", &save); entry; entry = strtok_r(NULL, ",", &save)) {
    char *equals = strchr(entry, '='), *end;
    long position = strtol(entry, &end, 10);
    if (!equals || end != equals || position < 0 || position >= MAX_POSITIONS) continue;
    for (char *save2 = NULL, *value = strtok_r(equals + 1, "/", &save2); value; value = strtok_r(NULL, "/", &save2))
      if (strtoul(value, NULL, 10)) mask |= 1ull << position;
  }
  return mask;
}

/* Whether rank `peer` is reached through relays: LIBSIRCL_RELAYED_LANES marks a lane toward it, or
 * LIBSIRCL_FORWARD_WINDOWS gives a lane toward it a nonzero window. A malformed value counts as none here;
 * read_settings and forward_windows() report it. */
static int relayed_toward(const sccl_engine *e, int peer) {
  uint8_t flags[MAX_POSITIONS][MAX_LANES];
  int position = e->positions[peer];
  if (relayed_lanes(flags, NULL, 0) == 0 && position >= 0 && position < MAX_POSITIONS)
    for (int l = 0; l < MAX_LANES; ++l)
      if (flags[position][l]) return 1;
  const char *text = sccl_env("LIBSIRCL_FORWARD_WINDOWS");
  if (!text || !*text) return 0;
  char copy[1024];
  snprintf(copy, sizeof copy, "%s", text);
  for (char *save = NULL, *entry = strtok_r(copy, ",", &save); entry; entry = strtok_r(NULL, ",", &save)) {
    char *equals = strchr(entry, '='), *end;
    if (!equals || strtol(entry, &end, 10) != e->positions[peer] || end != equals) continue;
    for (char *save2 = NULL, *value = strtok_r(equals + 1, "/", &save2); value; value = strtok_r(NULL, "/", &save2))
      if (strtoul(value, NULL, 10)) return 1;
  }
  return 0;
}

/* LIBSIRCL_P2P_CHANNELS=on gives a communicator of three or more ranks SIRCL's point-to-point channels (see
 * "point-to-point channels" below), with SIRCL's channel geometry under SIRCL's names and defaults; the
 * point-to-point pack runs at most SCCL_P2P_MAX_THREADS threads per block (SIRCL's kernels up to 1024). */
static int p2p_settings(sccl_engine *e, shared_settings *s, char *err, size_t len) {
  const char *text = sccl_env("LIBSIRCL_P2P_CHANNELS");
  if (text && *text && strcmp(text, "on") && strcmp(text, "off")) {
    put_error(err, len, "LIBSIRCL_P2P_CHANNELS=%s: on or off", text);
    return -1;
  }
  s->p2p_on = text && !strcmp(text, "on") && e->world > 2;
  if (!s->p2p_on) return 0;
  uint64_t v;
  if (env_u64("SIRCL_P2P_SLOTS", P2P_DEFAULT_SLOTS, 2, 32, &v, err, len)) return -1;
  if (!is_power_of_two(v)) {
    put_error(err, len, "SIRCL_P2P_SLOTS must be a power of two from 2 to 32");
    return -1;
  }
  s->p2p_slots = (uint32_t)v;
  if (env_u64("SIRCL_P2P_SLOT_BYTES", P2P_DEFAULT_SLOT_BYTES, SLOT_ALIGNMENT, 1u << 29, &v, err, len)) return -1;
  if (v % SLOT_ALIGNMENT) {
    put_error(err, len, "SIRCL_P2P_SLOT_BYTES must be a multiple of %d bytes", SLOT_ALIGNMENT);
    return -1;
  }
  s->p2p_slot_bytes = v;
  if (env_u64("SIRCL_P2P_BLOCKS", P2P_DEFAULT_BLOCKS, 1, 64, &v, err, len)) return -1;
  s->p2p_blocks = (uint32_t)v;
  if (env_u64("SIRCL_P2P_THREADS", P2P_DEFAULT_THREADS, SCCL_P2P_MIN_THREADS, SCCL_P2P_MAX_THREADS, &v, err, len))
    return -1;
  if (v % 32) {
    put_error(err, len, "SIRCL_P2P_THREADS must be a multiple of 32 from %d to %d", SCCL_P2P_MIN_THREADS,
              SCCL_P2P_MAX_THREADS);
    return -1;
  }
  s->p2p_threads = (uint32_t)v;
  if (env_u64("SIRCL_P2P_UNROLL", P2P_DEFAULT_UNROLL, 1, SCCL_P2P_MAX_UNROLL, &v, err, len)) return -1;
  s->p2p_unroll = (uint32_t)v;
  if (env_u64("SIRCL_P2P_CHUNK_BYTES", P2P_DEFAULT_CHUNK_BYTES, PACK, 1u << 30, &v, err, len)) return -1;
  if (v % PACK) {
    put_error(err, len, "SIRCL_P2P_CHUNK_BYTES must be a multiple of 16 bytes");
    return -1;
  }
  s->p2p_chunk = (uint32_t)v;
  snprintf(s->p2p_pack, sizeof s->p2p_pack, "%s", sccl_kp_p2p_hash());
  return 0;
}

static int traffic_class(int *out, char *err, size_t len);
static int read_settings(sccl_engine *e, int emulation, char *err, size_t len) {
  shared_settings *s = &e->shared;
  uint64_t v;
  memset(s, 0, sizeof *s);
  s->magic = RECORD_MAGIC;
  s->version = RECORD_VERSION;
  s->world = (uint32_t)e->world;
  s->transport = (uint32_t)emulation;
  if (env_u64("LIBSIRCL_MAX_SIZE", DEFAULT_CAPACITY, PACK, 1u << 29, &v, err, len)) return -1;
  if (v % PACK) {
    put_error(err, len, "LIBSIRCL_MAX_SIZE must be a multiple of 16 bytes");
    return -1;
  }
  s->capacity = v;
  uint64_t piece_default = s->capacity > DEFAULT_LARGE_PIECE ? s->capacity : DEFAULT_LARGE_PIECE;
  if (env_u64("SIRCL_LARGE_PIECE_BYTES", piece_default, PACK, (1u << 30) - 1, &v, err, len)) return -1;
  if (v % PACK) {
    put_error(err, len, "SIRCL_LARGE_PIECE_BYTES must be a multiple of 16 bytes");
    return -1;
  }
  s->large_piece = v;
  s->slot_bytes = round_up(s->capacity > s->large_piece ? s->capacity : s->large_piece, SLOT_ALIGNMENT);
  if (env_u64("SIRCL_ONESHOT_MAX_BYTES", DEFAULT_ONESHOT_MAX, 0, 1u << 30, &v, err, len)) return -1;
  s->oneshot_max = v;
  if (env_u64("SIRCL_THREADS", 512, 32, 1024, &v, err, len)) return -1;
  if (v % 32) {
    put_error(err, len, "SIRCL_THREADS must be a multiple of 32 between 32 and 1024");
    return -1;
  }
  s->threads = (uint32_t)v;
  if (env_u64("SIRCL_BLOCKS", 8, 1, 1024, &v, err, len)) return -1;
  s->blocks = (uint32_t)v;
  if (env_u64("SIRCL_LARGE_BLOCKS", 32, 1, 1024, &v, err, len)) return -1;
  s->large_blocks = (uint32_t)v;
  if (!is_power_of_two(s->blocks) || !is_power_of_two(s->large_blocks)) {
    put_error(err, len, "SIRCL_BLOCKS and SIRCL_LARGE_BLOCKS must be powers of two");
    return -1;
  }
  if (env_u64("SIRCL_PACKS_PER_THREAD", 2, 1, 64, &v, err, len)) return -1;
  s->packs_per_thread = (uint32_t)v;
  if (env_u64("SIRCL_SPIN_LIMIT", DEFAULT_SPIN_LIMIT, 1, 0xFFFFFFFFu, &v, err, len)) return -1;
  s->spin_limit = (uint32_t)v;
  const char *pollers = sccl_env("SIRCL_FLAG_POLLERS");
  if (!pollers || !*pollers || !strcmp(pollers, "one-block")) {
    s->one_block = 1;
  } else if (!strcmp(pollers, "every-block")) {
    s->one_block = 0;
  } else {
    put_error(err, len, "SIRCL_FLAG_POLLERS=%s: one of one-block, every-block", pollers);
    return -1;
  }
  const char *algorithm = sccl_env("SIRCL_ALLREDUCE_ALGORITHM");
  if (!algorithm || !*algorithm || !strcmp(algorithm, "auto")) {
    e->algorithm = ALG_AUTO;
  } else if (!strcmp(algorithm, "oneshot")) {
    e->algorithm = SCCL_ALG_ONESHOT;
  } else if (!strcmp(algorithm, "twoshot")) {
    e->algorithm = SCCL_ALG_TWOSHOT;
  } else {
    put_error(err, len, "SIRCL_ALLREDUCE_ALGORITHM=%s: one of auto, oneshot, twoshot", algorithm);
    return -1;
  }
  s->algorithm_plus_one = (uint32_t)(e->algorithm + 1);
  if (env_seconds_us("SIRCL_STARTUP_WAIT_S", DEFAULT_STARTUP_WAIT_S, &s->startup_wait_us, err, len) ||
      env_seconds_us("SIRCL_SERVING_WAIT_S", DEFAULT_SERVING_WAIT_S, &s->serving_wait_us, err, len))
    return -1;
  const char *regime = sccl_env("LIBSIRCL_WAIT_REGIME");
  if (regime && *regime && strcmp(regime, "startup") && strcmp(regime, "serving")) {
    put_error(err, len, "LIBSIRCL_WAIT_REGIME=%s: startup or serving", regime);
    return -1;
  }
  int serving = regime && !strcmp(regime, "serving");
  __atomic_store_n(&e->serving, serving, __ATOMIC_RELAXED);
  s->wait_regime = (uint32_t)serving;
  const char *stop = sccl_env("LIBSIRCL_FAIL_STOP");
  if (stop && *stop && strcmp(stop, "0") && strcmp(stop, "1") && strcmp(stop, "abort")) {
    put_error(err, len, "LIBSIRCL_FAIL_STOP=%s: 0, 1 or abort", stop);
    return -1;
  }
  e->fail_stop = !stop || !*stop || !strcmp(stop, "0") ? 0 : !strcmp(stop, "1") ? FAIL_STOP_EXIT : FAIL_STOP_ABORT;
  uint8_t relayed[MAX_POSITIONS][MAX_LANES];
  if (relayed_lanes(relayed, err, len)) return -1;
  /* Read with the other settings, so that a bad value fails the first verdict on every rank. */
  if (env_u64("LIBSIRCL_LANE_CHECK_MS", 10000, 1, 600000, &v, err, len)) return -1;
  e->lane_check_ms = (int)v;
  if (traffic_class(&e->traffic_class, err, len)) return -1;
  /* The list variables are parsed from 1,024-byte copies: a longer value is refused, not cut. */
  static const char *const lists[] = {"SIRCL_PEER_ROUTES", "LIBSIRCL_FORWARD_WINDOWS", "LIBSIRCL_P2P_WINDOWS",
                                      "LIBSIRCL_RELAYED_LANES", "LIBSIRCL_CHAIN_ORDER", "SIRCL_GID_INDEX",
                                      SCCL_ENV_PROGRESS_CPU, SCCL_ENV_P2P_PROGRESS_CPU, "LIBSIRCL_LINK_BLOCKS_CYCLE"};
  for (size_t i = 0; i < sizeof lists / sizeof lists[0]; ++i) {
    const char *text = sccl_env(lists[i]);
    if (text && strlen(text) >= 1024) {
      put_error(err, len, "%s is longer than 1023 characters", lists[i]);
      return -1;
    }
  }
  const char *interval = sccl_env("LIBSIRCL_RECEIPT_INTERVAL_S");
  double seconds = 10.0;
  if (interval && *interval) {
    char *end;
    seconds = strtod(interval, &end);
    if (*end || !(seconds >= 0 && seconds <= 86400)) {
      put_error(err, len, "LIBSIRCL_RECEIPT_INTERVAL_S=%s must be a number of seconds from 0 to 86400", interval);
      return -1;
    }
  }
  e->receipt_interval_ns = (uint64_t)(seconds * 1e9);
  if (env_u64("LIBSIRCL_RING_REDUCE_PASSES", 2, 1, 2, &v, err, len)) return -1;
  const char *one_pass = sccl_env("LIBSIRCL_RING_REDUCE_ONE_PASS_RESEARCH");
  if (v == 1 && (!one_pass || strcmp(one_pass, "1"))) {
    put_error(err, len, "LIBSIRCL_RING_REDUCE_PASSES=1 (the one-pass ring relay) is research-only: one run returned "
              "differing bits on one rank and the cause is not isolated; set LIBSIRCL_RING_REDUCE_ONE_PASS_RESEARCH=1 "
              "to select it");
    return -1;
  }
  e->ring_reduce_passes = (int)v;
  s->ring_reduce_passes = (uint32_t)v;
  const char *policy = sccl_env("LIBSIRCL_CPU_POLICY");
  if (policy && *policy && strcmp(policy, "performance") && strcmp(policy, "none")) {
    put_error(err, len, "LIBSIRCL_CPU_POLICY=%s: performance or none", policy);
    return -1;
  }
  snprintf(s->kernel_pack, sizeof s->kernel_pack, "%s", sccl_kp_hash());
  snprintf(s->fold_pack, sizeof s->fold_pack, "%s", sccl_kp_fold_hash());
  snprintf(s->links_pack, sizeof s->links_pack, "%s", sccl_kp_links_hash());
  /* The chain schedule (SIRCL's settings and defaults); the pieces schedule unless chosen. */
  if (schedule_setting("SIRCL_LARGE_SCHEDULE", &s->large_schedule, err, len) ||
      schedule_setting("SIRCL_GATHER_SCHEDULE", &s->gather_schedule, err, len) ||
      schedule_setting("SIRCL_SCATTER_SCHEDULE", &s->scatter_schedule, err, len))
    return -1;
  if (env_u64("SIRCL_CHAIN_SLOTS", DEFAULT_CHAIN_SLOTS, 2, 32, &v, err, len)) return -1;
  s->chain_slots = (uint32_t)v;
  if (env_u64("SIRCL_CHAIN_SLOT_BYTES", DEFAULT_CHAIN_SLOT_BYTES, SLOT_ALIGNMENT, 1u << 31, &v, err, len)) return -1;
  if (v % SLOT_ALIGNMENT) {
    put_error(err, len, "SIRCL_CHAIN_SLOT_BYTES must be a multiple of %d bytes", SLOT_ALIGNMENT);
    return -1;
  }
  s->chain_slot_bytes = v;
  uint64_t chunk_default = DEFAULT_CHAIN_CHUNK_BYTES < s->chain_slot_bytes ? DEFAULT_CHAIN_CHUNK_BYTES
                                                                           : s->chain_slot_bytes;
  if (env_u64("SIRCL_CHAIN_CHUNK_BYTES", chunk_default, PACK, s->chain_slot_bytes, &v, err, len)) return -1;
  if (v % PACK) {
    put_error(err, len, "SIRCL_CHAIN_CHUNK_BYTES must be a multiple of 16 bytes");
    return -1;
  }
  s->chain_chunk = (uint32_t)v;
  if (env_u64("SIRCL_CHAIN_BLOCKS", DEFAULT_CHAIN_BLOCKS, 1, 64, &v, err, len)) return -1;
  s->chain_blocks = (uint32_t)v;
  if (env_u64("SIRCL_CHAIN_UNROLL", DEFAULT_CHAIN_UNROLL, 1, SCCL_CHAIN_MAX_UNROLL, &v, err, len)) return -1;
  s->chain_unroll = (uint32_t)v;
  if (minimum_setting("SIRCL_CHAIN_MIN_BYTES", default_chain_mins, s->chain_mins, err, len) ||
      minimum_setting("SIRCL_RING_MIN_BYTES", default_ring_mins, s->ring_mins, err, len))
    return -1;
  const char *ring_only_text = sccl_env("LIBSIRCL_RING_ONLY");
  if (ring_only_text && *ring_only_text) {
    if (!strcmp(ring_only_text, "1")) {
      s->ring_only = 1;
    } else if (!strcmp(ring_only_text, "0")) {
      s->ring_only = 0;
    } else {
      put_error(err, len, "LIBSIRCL_RING_ONLY=%s: 0 or 1", ring_only_text);
      return -1;
    }
  }
  /* Pairs without SIRCL_LARGE_SCHEDULE (see PAIR_RING_MIN_BYTES): a cabled pair, or a relayed one given a
   * ring plan, runs the ring schedule from its pair minimums; a relayed pair without one runs the chain
   * from the chain minimum. On two ranks the ring and the chain add the same two values once, so their bits
   * equal the pieces'. Every variable set in the environment keeps its value; larger groups keep the
   * pieces schedule unless configured. */
  int pair_plan = 0;
  const char *large = sccl_env("SIRCL_LARGE_SCHEDULE");
  const char *ring_plan = sccl_env("LIBSIRCL_RING_WINDOW");
  int cycle_candidate = !s->ring_only && (!large || !*large) && e->world >= 3 && ring_plan && *ring_plan &&
                        s->threads >= SCCL_LINK_MIN_THREADS;
  if (!s->ring_only && (!large || !*large) && e->world == 2 && s->threads >= SCCL_LINK_MIN_THREADS) {
    const char *ring = sccl_env("LIBSIRCL_RING_WINDOW"), *ring_min = sccl_env("SIRCL_RING_MIN_BYTES");
    const char *gather = sccl_env("SIRCL_GATHER_SCHEDULE"), *scatter = sccl_env("SIRCL_SCATTER_SCHEDULE");
    const char *chain_min = sccl_env("SIRCL_CHAIN_MIN_BYTES");
    if ((ring && *ring) || !relayed_toward(e, 1 - e->rank)) {
      pair_plan = 1;
      s->large_schedule = SCHEDULE_RING;
      if (!gather || !*gather) s->gather_schedule = SCHEDULE_RING;
      if (!scatter || !*scatter) s->scatter_schedule = SCHEDULE_RING;
      if (!ring_min || !*ring_min) {
        s->ring_mins[COLL_REDUCE] = PAIR_RING_MIN_BYTES;
        s->ring_mins[COLL_GATHER] = PAIR_GATHER_RING_MIN_BYTES;
        s->ring_mins[COLL_SCATTER] = PAIR_SCATTER_RING_MIN_BYTES;
      }
      /* Below its ring minimum a reduce-scatter keeps the pieces, not the chain (SIRCL's chain minimum of
       * 4 MiB of input is below the pair's ring minimum). */
      if (!chain_min || !*chain_min) s->chain_mins[COLL_SCATTER] = PAIR_SCATTER_RING_MIN_BYTES;
    } else {
      s->large_schedule = SCHEDULE_AUTO;
    }
  }
  if (s->ring_only && e->world > 1) {
    static const char *const sched_names[COLLECTIVES] = {"SIRCL_LARGE_SCHEDULE", "SIRCL_GATHER_SCHEDULE",
                                                         "SIRCL_SCATTER_SCHEDULE"};
    for (int c = 0; c < COLLECTIVES; ++c) {
      const char *val = sccl_env(sched_names[c]);
      if (val && *val && strcmp(val, "ring")) {
        put_error(err, len, "LIBSIRCL_RING_ONLY=1 conflicts with %s=%s (unset it or set it to ring)",
                  sched_names[c], val);
        return -1;
      }
    }
    s->large_schedule = SCHEDULE_RING;
    s->gather_schedule = SCHEDULE_RING;
    s->scatter_schedule = SCHEDULE_RING;
    for (int c = 0; c < COLLECTIVES; ++c) s->ring_mins[c] = 0;
  }
  int links = s->gather_schedule != SCHEDULE_PIECES || s->scatter_schedule != SCHEDULE_PIECES ||
              s->large_schedule == SCHEDULE_RING;
  if ((s->large_schedule != SCHEDULE_PIECES || links) && s->threads < SCCL_LINK_MIN_THREADS) {
    put_error(err, len, "the chain and link schedules need at least %d threads per block (SIRCL_THREADS)",
              SCCL_LINK_MIN_THREADS);
    return -1;
  }
  if (link_settings(e, s, pair_plan, err, len)) return -1;
  if (s->ring_only && e->world > 1) {
    if (e->ring_window != 0) {
      put_error(err, len, "LIBSIRCL_RING_ONLY=1 requires direct cable ring neighbors "
                          "(LIBSIRCL_RING_WINDOW must be 0 or unset)");
      return -1;
    }
    if (e->relayed[e->rank]) {
      put_error(err, len, "LIBSIRCL_RING_ONLY=1 does not use relays "
                          "(unset LIBSIRCL_RELAYED_LANES and LIBSIRCL_FORWARD_WINDOWS)");
      return -1;
    }
  }
  if (p2p_settings(e, s, err, len)) return -1;
  e->link_on = e->world > 1 && links;
  if (!s->ring_on && (s->large_schedule == SCHEDULE_RING || s->gather_schedule == SCHEDULE_RING ||
                      s->scatter_schedule == SCHEDULE_RING)) {
    put_error(err, len, "a ring schedule needs the ring plan of the layout: LIBSIRCL_RING_WINDOW on every rank "
                        "(tools/site_routes.py prints it when the ring can run)");
    return -1;
  }
  /* Chain order: LIBSIRCL_CHAIN_ORDER lists positions in chain order, the layout's (one setting per process
   * serves every communicator it joins); a communicator of some of the layout's positions (a split child, a
   * two-rank communicator) takes its members in the order the list gives them, the other positions skipped.
   * Unset, the ranks by position (the cable order of a path or cycle whose positions are ring positions). */
  int order[MAX_WORLD] = {0}, count = 0;
  const char *text = sccl_env("LIBSIRCL_CHAIN_ORDER");
  if (text && *text) {
    char copy[256];
    int listed[MAX_POSITIONS] = {0};
    snprintf(copy, sizeof copy, "%s", text);
    for (char *save = NULL, *item = strtok_r(copy, ",", &save); item; item = strtok_r(NULL, ",", &save)) {
      char *end;
      long position = strtol(item, &end, 10);
      if (*end || end == item || position < 0 || position >= MAX_POSITIONS || listed[position]) {
        put_error(err, len, "LIBSIRCL_CHAIN_ORDER=%s must list positions (0-%d) once each", text,
                  MAX_POSITIONS - 1);
        return -1;
      }
      listed[position] = 1;
      for (int r = 0; r < e->world; ++r)
        if (e->positions[r] == position) order[count++] = r;
    }
    if (count != e->world) {
      put_error(err, len, "LIBSIRCL_CHAIN_ORDER=%s names %d of %d ranks", text, count, e->world);
      return -1;
    }
  } else {
    for (int r = 0; r < e->world; ++r) order[r] = r;
    for (int i = 1; i < e->world; ++i)
      for (int k = i; k > 0 && e->positions[order[k - 1]] > e->positions[order[k]]; --k) {
        int t = order[k - 1];
        order[k - 1] = order[k];
        order[k] = t;
      }
  }
  for (int i = 0; i < 8; ++i) s->chain_order[i] = i < e->world ? order[i] : -1;
  for (int i = 0; i < e->world; ++i)
    if (order[i] == e->rank) e->chain_index = i;
  e->chain_prev = e->chain_index > 0 ? order[e->chain_index - 1] : -1;
  e->chain_next = e->chain_index < e->world - 1 ? order[e->chain_index + 1] : -1;
  e->ring_prev = s->ring_on ? order[(e->chain_index + e->world - 1) % e->world] : -1;
  e->ring_next = s->ring_on ? order[(e->chain_index + 1) % e->world] : -1;
  /* The cycle plan (see CYCLE_RING_MIN_BYTES): every rank decides it from the same exchanged data. */
  int cycle = cycle_candidate && s->ring_on;
  for (int i = 0; cycle && i < e->world; ++i) {
    int a = order[i], b = order[(i + 1) % e->world];
    if (e->relayed[a] >> e->positions[b] & 1u || e->relayed[b] >> e->positions[a] & 1u) cycle = 0;
  }
  if (cycle) {
    const char *gather = sccl_env("SIRCL_GATHER_SCHEDULE"), *scatter = sccl_env("SIRCL_SCATTER_SCHEDULE");
    const char *ring_min = sccl_env("SIRCL_RING_MIN_BYTES"), *chain_min = sccl_env("SIRCL_CHAIN_MIN_BYTES");
    s->cycle_plan = 1;
    s->large_schedule = SCHEDULE_RING;
    if (!gather || !*gather) s->gather_schedule = SCHEDULE_RING;
    if (!scatter || !*scatter) s->scatter_schedule = SCHEDULE_RING;
    if (!ring_min || !*ring_min)
      for (int c = 0; c < COLLECTIVES; ++c) s->ring_mins[c] = CYCLE_RING_MIN_BYTES;
    /* Below the ring minimum the pieces stay, not the chain (whose minimums are at or below it). */
    if (!chain_min || !*chain_min)
      for (int c = 0; c < COLLECTIVES; ++c)
        if (s->chain_mins[c] < s->ring_mins[c]) s->chain_mins[c] = s->ring_mins[c];
    e->link_on = 1;
  }
  e->chain_on = e->world > 1 && !s->ring_only && s->large_schedule != SCHEDULE_PIECES;
  int classes = 0;
  uint32_t largest = s->blocks > s->large_blocks ? s->blocks : s->large_blocks;
  if (largest < 32) largest = 32;
  while ((1u << classes) <= largest) ++classes;
  e->classes = classes;
  return 0;
}

static const char *settings_difference(const shared_settings *a, const shared_settings *b) {
#define SAME(field, label) \
  if (a->field != b->field) return label
  SAME(magic, "record format");
  SAME(version, "record version");
  SAME(world, "world size");
  SAME(lanes, "lane count");
  SAME(transport, "transport");
  SAME(slot_bytes, "slot bytes");
  SAME(capacity, "LIBSIRCL_MAX_SIZE");
  SAME(large_piece, "SIRCL_LARGE_PIECE_BYTES");
  SAME(oneshot_max, "SIRCL_ONESHOT_MAX_BYTES");
  SAME(threads, "SIRCL_THREADS");
  SAME(packs_per_thread, "SIRCL_PACKS_PER_THREAD");
  SAME(spin_limit, "SIRCL_SPIN_LIMIT");
  SAME(algorithm_plus_one, "SIRCL_ALLREDUCE_ALGORITHM");
  SAME(startup_wait_us, "SIRCL_STARTUP_WAIT_S");
  SAME(serving_wait_us, "SIRCL_SERVING_WAIT_S");
  SAME(wait_regime, "LIBSIRCL_WAIT_REGIME");
  SAME(fail_stop, "LIBSIRCL_FAIL_STOP");
  SAME(proxy_abi, "native proxy ABI");
  SAME(graph_staging, "stream-ordered allocation (cuMemAllocAsync and the device's memory pools), which "
                      "stages unaligned buffers under CUDA graph capture");
  SAME(large_schedule, "SIRCL_LARGE_SCHEDULE");
  SAME(chain_slots, "SIRCL_CHAIN_SLOTS");
  SAME(chain_slot_bytes, "SIRCL_CHAIN_SLOT_BYTES");
  SAME(chain_chunk, "SIRCL_CHAIN_CHUNK_BYTES");
  SAME(gather_schedule, "SIRCL_GATHER_SCHEDULE");
  SAME(scatter_schedule, "SIRCL_SCATTER_SCHEDULE");
  SAME(link_slots, "SIRCL_LINK_SLOTS");
  SAME(link_slot_bytes, "SIRCL_LINK_SLOT_BYTES");
  SAME(ring_on, "the ring plan (LIBSIRCL_RING_WINDOW)");
  SAME(ring_stagger, "SIRCL_RING_STAGGER");
  SAME(ring_gather_stagger, "SIRCL_RING_GATHER_STAGGER");
  SAME(link_tile, "LIBSIRCL_LINK_TILE_BYTES");
  SAME(link_blocks, "SIRCL_LINK_BLOCKS");
  SAME(blocks_set, "SIRCL_LINK_BLOCKS");
  SAME(pair_plan, "the pair plan (SIRCL_LARGE_SCHEDULE, LIBSIRCL_FORWARD_WINDOWS, LIBSIRCL_RING_WINDOW)");
  SAME(cycle_plan, "the cycle plan (SIRCL_LARGE_SCHEDULE, LIBSIRCL_FORWARD_WINDOWS, LIBSIRCL_RING_WINDOW)");
  SAME(ring_reduce_passes, "LIBSIRCL_RING_REDUCE_PASSES");
  SAME(ring_only, "LIBSIRCL_RING_ONLY");
  SAME(p2p_on, "LIBSIRCL_P2P_CHANNELS");
  SAME(p2p_abi, "point-to-point native ABI");
  SAME(p2p_slots, "SIRCL_P2P_SLOTS");
  SAME(p2p_slot_bytes, "SIRCL_P2P_SLOT_BYTES");
  SAME(p2p_blocks, "SIRCL_P2P_BLOCKS");
  SAME(p2p_threads, "SIRCL_P2P_THREADS");
  SAME(p2p_unroll, "SIRCL_P2P_UNROLL");
  SAME(p2p_chunk, "SIRCL_P2P_CHUNK_BYTES");
#undef SAME
  if (memcmp(a->coll_blocks, b->coll_blocks, sizeof a->coll_blocks)) return "LIBSIRCL_*_LINK_BLOCKS";
  if (memcmp(a->chunk_set, b->chunk_set, sizeof a->chunk_set)) return "link pieces (SIRCL_*LINK_CHUNK_BYTES)";
  if (memcmp(a->chain_mins, b->chain_mins, sizeof a->chain_mins)) return "SIRCL_CHAIN_MIN_BYTES";
  if (memcmp(a->ring_mins, b->ring_mins, sizeof a->ring_mins)) return "SIRCL_RING_MIN_BYTES";
  if (memcmp(a->link_chunk, b->link_chunk, sizeof a->link_chunk)) return "link pieces (SIRCL_*LINK_CHUNK_BYTES)";
  if (strcmp(a->kernel_pack, b->kernel_pack)) return "transport kernel pack";
  if (strcmp(a->fold_pack, b->fold_pack)) return "fold kernel pack";
  if (strcmp(a->links_pack, b->links_pack)) return "link kernel pack";
  if (strcmp(a->p2p_pack, b->p2p_pack)) return "point-to-point kernel pack";
  if (memcmp(a->chain_order, b->chain_order, sizeof a->chain_order)) return "chain order (LIBSIRCL_CHAIN_ORDER)";
  return NULL;
}

/* -- progress thread placement ------------------------------------------------------------------- */

/* The CPUs of the fastest class among `allowed` into `fast`: by the Arm part number of each CPU in
 * /proc/cpuinfo (Cortex-X925 0xd85 above Cortex-A725 0xd87 on a GB10), else by sysfs cpu_capacity within
 * 15% of the largest. Returns the count, or 0 when no source distinguishes classes. */
static int fastest_cpus(const cpu_set_t *allowed, cpu_set_t *fast) {
  static const struct { unsigned part; int tier; } tiers[] = {
      {0xd44, 3}, {0xd48, 3}, {0xd4e, 3}, {0xd82, 3}, {0xd85, 3},  /* Cortex-X1, X2, X3, X4, X925 */
      {0xd47, 2}, {0xd4d, 2}, {0xd81, 2}, {0xd87, 2},              /* Cortex-A710, A715, A720, A725 */
      {0xd46, 1}, {0xd80, 1}};                                     /* Cortex-A510, A520 */
  enum { CPUS = 1024 };
  int rank_of[CPUS];
  int cpu = -1, top = 0, low = 1 << 30, known = 0, count = 0;
  for (int c = 0; c < CPUS; ++c) rank_of[c] = 0;
  FILE *f = fopen("/proc/cpuinfo", "r");
  char line[256];
  while (f && fgets(line, sizeof line, f)) {
    unsigned part;
    if (sscanf(line, "processor : %d", &cpu) == 1 || sscanf(line, "processor\t: %d", &cpu) == 1) continue;
    char *colon = strchr(line, ':');
    if (!colon || strncmp(line, "CPU part", 8) || cpu < 0 || cpu >= CPUS || sscanf(colon + 1, "%x", &part) != 1)
      continue;
    rank_of[cpu] = 2;
    for (size_t t = 0; t < sizeof tiers / sizeof tiers[0]; ++t)
      if (tiers[t].part == part) rank_of[cpu] = tiers[t].tier;
  }
  if (f) fclose(f);
  for (int c = 0; c < CPUS; ++c)
    if (CPU_ISSET(c, allowed) && rank_of[c]) ++known;
  if (known != CPU_COUNT(allowed)) {
    /* No part numbers for every CPU: sysfs capacities. */
    known = 0;
    for (int c = 0; c < CPUS; ++c) {
      rank_of[c] = 0;
      if (!CPU_ISSET(c, allowed)) continue;
      char path[96];
      snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpu_capacity", c);
      FILE *g = fopen(path, "r");
      if (g && fscanf(g, "%d", &rank_of[c]) == 1 && rank_of[c] > 0) ++known;
      if (g) fclose(g);
    }
    if (known != CPU_COUNT(allowed)) return 0;
    int largest = 0;
    for (int c = 0; c < CPUS; ++c)
      if (rank_of[c] > largest) largest = rank_of[c];
    for (int c = 0; c < CPUS; ++c) rank_of[c] = rank_of[c] && rank_of[c] * 100 >= largest * 85 ? 2 : rank_of[c] ? 1 : 0;
  }
  for (int c = 0; c < CPUS; ++c)
    if (CPU_ISSET(c, allowed) && rank_of[c]) {
      if (rank_of[c] > top) top = rank_of[c];
      if (rank_of[c] < low) low = rank_of[c];
    }
  if (top == low) return 0;
  CPU_ZERO(fast);
  for (int c = 0; c < CPUS; ++c)
    if (CPU_ISSET(c, allowed) && rank_of[c] == top) {
      CPU_SET(c, fast);
      ++count;
    }
  return count;
}

static void format_cpus(const cpu_set_t *set, char *out, size_t len) {
  size_t used = 0;
  out[0] = 0;
  for (int c = 0; c < CPU_SETSIZE && used < len; ++c) {
    if (!CPU_ISSET(c, set) || (c > 0 && CPU_ISSET(c - 1, set))) continue;
    int last = c;
    while (last + 1 < CPU_SETSIZE && CPU_ISSET(last + 1, set)) ++last;
    used += (size_t)snprintf(out + used, len - used, last > c ? "%s%d-%d" : "%s%d", used ? "," : "", c, last);
  }
}

/* Start the transport's progress thread and, with point-to-point channels, the channels' progress thread.
 * SIRCL_PROGRESS_CPU (SIRCL_P2P_PROGRESS_CPU for the channels' thread), when set, pins it (the native layer
 * reads it). Otherwise LIBSIRCL_CPU_POLICY=performance (the default) keeps the threads on the fastest CPU
 * class this thread may use, so they never run on an efficiency core, where every op of the group waits for
 * them; `none` leaves them to the scheduler. A thread inherits its creator's affinity, so the starts run
 * under that set and this thread's own affinity is restored afterwards. Returns 0, 1 when the transport's
 * thread failed to start and 2 when the channels' thread did. */
static int start_progress(sccl_engine *e) {
  const char *pinned = sccl_env(SCCL_ENV_PROGRESS_CPU);
  const char *policy = sccl_env("LIBSIRCL_CPU_POLICY");
  snprintf(e->progress_cpus, sizeof e->progress_cpus, "%s", pinned && *pinned ? pinned : "unpinned");
  cpu_set_t mine, fast;
  int placed = !(pinned && *pinned) && !(policy && !strcmp(policy, "none")) &&
               pthread_getaffinity_np(pthread_self(), sizeof mine, &mine) == 0 && fastest_cpus(&mine, &fast) > 0 &&
               pthread_setaffinity_np(pthread_self(), sizeof fast, &fast) == 0;
  if (placed) format_cpus(&fast, e->progress_cpus, sizeof e->progress_cpus);
  int rc = e->transport->start(e->proxy) ? 1 : 0;
  if (!rc && e->p2p && e->p2p_transport->start(e->p2p)) rc = 2;
  if (placed) pthread_setaffinity_np(pthread_self(), sizeof mine, &mine);
  return rc;
}

/* -- forward windows of relayed lanes ------------------------------------------------------------ */

/* LIBSIRCL_FORWARD_WINDOWS: <position>=<bytes>[/<bytes>],... the forward window of each lane toward the
 * rank at that position (SIRCL's routes.forward_windows for the layout; tools/site_routes.py prints it),
 * 0 for a direct lane; positions outside the communicator are ignored. SIRCL_FORWARD_CHUNK_BYTES is the
 * chunk a windowed stripe is posted in (SIRCL's default 32,768). */
/* The native proxy accepts a forward window of 1 to 60 chunks (roce_set_forward). */
enum { FORWARD_MAX_CHUNKS = 60 };
static int forward_windows(sccl_engine *e, char *err, size_t len) {
  memset(e->forward, 0, sizeof e->forward);
  e->forward_lanes = 0;
  uint64_t chunk;
  if (env_u64("SIRCL_FORWARD_CHUNK_BYTES", 32768, PACK, 1u << 30, &chunk, err, len)) return -1;
  if (chunk % PACK) {
    put_error(err, len, "SIRCL_FORWARD_CHUNK_BYTES must be a multiple of 16 bytes");
    return -1;
  }
  e->forward_chunk = (uint32_t)chunk;
  const char *text = sccl_env("LIBSIRCL_FORWARD_WINDOWS");
  if (!text || !*text) return 0;
  char copy[1024];
  snprintf(copy, sizeof copy, "%s", text);
  for (char *save = NULL, *entry = strtok_r(copy, ",", &save); entry; entry = strtok_r(NULL, ",", &save)) {
    char *equals = strchr(entry, '=');
    char *end;
    long position = equals ? strtol(entry, &end, 10) : -1;
    if (!equals || end != equals || position < 0) {
      put_error(err, len, "LIBSIRCL_FORWARD_WINDOWS entry '%s' is not <position>=<bytes>[/<bytes>]", entry);
      return -1;
    }
    int peer = -1;
    for (int r = 0; r < e->world; ++r)
      if (e->positions[r] == position) peer = r;
    int lane = 0;
    for (char *save2 = NULL, *value = strtok_r(equals + 1, "/", &save2); value;
         value = strtok_r(NULL, "/", &save2), ++lane) {
      char *stop;
      unsigned long bytes = strtoul(value, &stop, 10);
      if (*stop || !*value || bytes > 0xFFFFFFFFul) {
        put_error(err, len, "LIBSIRCL_FORWARD_WINDOWS: '%s' toward position %ld is not a byte count", value, position);
        return -1;
      }
      if (lane >= MAX_LANES) {
        put_error(err, len, "LIBSIRCL_FORWARD_WINDOWS: the entry for position %ld has more than %d lanes", position,
                  MAX_LANES);
        return -1;
      }
      if (bytes && (bytes < chunk || bytes / chunk > FORWARD_MAX_CHUNKS)) {
        put_error(err, len, "LIBSIRCL_FORWARD_WINDOWS: the window of %lu bytes toward position %ld must be 0 or "
                  "hold 1 to %d chunks of SIRCL_FORWARD_CHUNK_BYTES (%" PRIu64 ")", bytes, position,
                  FORWARD_MAX_CHUNKS, chunk);
        return -1;
      }
      if (peer < 0 || peer == e->rank || lane >= e->lanes) continue;
      e->forward[peer][lane] = (uint32_t)bytes;
      if (bytes) e->forward_lanes += 1;
    }
  }
  return 0;
}


/* The window of this communicator's ring lanes toward its ring's next rank. LIBSIRCL_RING_WINDOW is the
 * process's layout's ring plan, the same for every communicator the process joins; for the layout's own
 * ring it is 0 where the next rank is a cable neighbor. A communicator whose ring closes over other lanes
 * (a split child, or a two-rank communicator of ranks the layout does not cable, such as pipeline stage
 * pairs i and i + 4 of a ring of eight) may have a ring next reached through relays, which the forward
 * windows name: its ring lanes then keep the smallest forward window toward that rank in flight, never
 * posting through relays unwindowed. A nonzero LIBSIRCL_RING_WINDOW is the planner's own value and is kept. */
static int ring_lane_window(sccl_engine *e, char *err, size_t len) {
  if (e->ring_window || e->ring_next < 0) return 0;
  uint32_t window = 0;
  for (int l = 0; l < e->lanes; ++l) {
    uint32_t lane = e->forward[e->ring_next][l];
    if (lane && (!window || lane < window)) window = lane;
  }
  if (!window) return 0;
  /* Never above the forward window: a forward window below one ring chunk leaves the ring lanes no window
   * within it, and the communicator is refused rather than posting past it. */
  if (window < RING_WINDOW_CHUNK) {
    put_error(err, len, "the ring lanes toward rank %d cross relays whose forward window (LIBSIRCL_FORWARD_WINDOWS) "
              "is %u bytes, below one %d-byte ring chunk", e->ring_next, window, RING_WINDOW_CHUNK);
    return -1;
  }
  window = window / RING_WINDOW_CHUNK * RING_WINDOW_CHUNK;
  if (window > RING_WINDOW_CHUNK * RING_WINDOW_MAX_CHUNKS) window = RING_WINDOW_CHUNK * RING_WINDOW_MAX_CHUNKS;
  e->ring_window = window;
  return 0;
}

/* LIBSIRCL_P2P_WINDOWS: <position>=<bytes>[/<bytes>],... the window of each of this process's lanes toward the
 * rank at that position for point-to-point channel items, the bytes posted and not yet delivered on the
 * lane's queue pair through relays (SIRCL's p2p_set_windows); positions outside the communicator are
 * ignored. tools/site_routes.py prints them from SIRCL's point-to-point budget (p2p/budget.py: the share of
 * every relay hairpin queue that the layout's collective session leaves). A lane counts as relayed when
 * LIBSIRCL_FORWARD_WINDOWS gives it a window; a peer some of whose relayed lanes have no point-to-point
 * window has no channel with this rank (bit p of p2p_out stays clear), so no item crosses relays
 * unwindowed. */
static int p2p_windows(sccl_engine *e, char *err, size_t len) {
  memset(e->p2p_window, 0, sizeof e->p2p_window);
  e->p2p_windowed = 0;
  const uint64_t chunk = e->shared.p2p_chunk;
  const char *text = sccl_env("LIBSIRCL_P2P_WINDOWS");
  if (text && *text) {
    char copy[1024];
    snprintf(copy, sizeof copy, "%s", text);
    for (char *save = NULL, *entry = strtok_r(copy, ",", &save); entry; entry = strtok_r(NULL, ",", &save)) {
      char *equals = strchr(entry, '=');
      char *end;
      long position = equals ? strtol(entry, &end, 10) : -1;
      if (!equals || end != equals || position < 0) {
        put_error(err, len, "LIBSIRCL_P2P_WINDOWS entry '%s' is not <position>=<bytes>[/<bytes>]", entry);
        return -1;
      }
      int peer = -1;
      for (int r = 0; r < e->world; ++r)
        if (e->positions[r] == position) peer = r;
      int lane = 0;
      for (char *save2 = NULL, *value = strtok_r(equals + 1, "/", &save2); value;
           value = strtok_r(NULL, "/", &save2), ++lane) {
        char *stop;
        unsigned long bytes = strtoul(value, &stop, 10);
        if (*stop || !*value || bytes > 0xFFFFFFFFul) {
          put_error(err, len, "LIBSIRCL_P2P_WINDOWS: '%s' toward position %ld is not a byte count", value, position);
          return -1;
        }
        if (lane >= MAX_LANES) {
          put_error(err, len, "LIBSIRCL_P2P_WINDOWS: the entry for position %ld has more than %d lanes", position,
                    MAX_LANES);
          return -1;
        }
        if (bytes && (bytes % PACK || bytes < chunk || bytes / chunk > P2P_MAX_WINDOW_CHUNKS)) {
          put_error(err, len, "LIBSIRCL_P2P_WINDOWS: the window of %lu bytes toward position %ld must be 0 or a "
                    "multiple of 16 holding 1 to %d chunks of SIRCL_P2P_CHUNK_BYTES (%" PRIu64 ")", bytes, position,
                    P2P_MAX_WINDOW_CHUNKS, chunk);
          return -1;
        }
        if (peer < 0 || peer == e->rank || lane >= e->lanes) continue;
        e->p2p_window[peer][lane] = (uint32_t)bytes;
        if (bytes) e->p2p_windowed += 1;
      }
    }
  }
  /* A lane is relayed when it has a forward window or LIBSIRCL_RELAYED_LANES marks it; a relayed lane without
   * a point-to-point window gives its pair no channel (SIRCL's budget refuses unwindowed relayed lanes). */
  uint8_t relayed[MAX_POSITIONS][MAX_LANES];
  if (relayed_lanes(relayed, err, len)) return -1;
  e->p2p_out = 0;
  for (int p = 0; p < e->world; ++p) {
    int ok = p != e->rank && (!e->shared.ring_only || p == e->ring_prev || p == e->ring_next);
    int position = e->positions[p];
    for (int l = 0; ok && l < e->lanes; ++l)
      if ((e->forward[p][l] || (position >= 0 && position < MAX_POSITIONS && relayed[position][l])) &&
          !e->p2p_window[p][l])
        ok = 0;
    if (ok) e->p2p_out |= 1u << p;
  }
  return 0;
}

/* -- routes and devices (hardware transport) -------------------------------------------------- */

typedef struct {
  int lanes;
  int n_devices;
  char devices[MAX_DEVICES][64];
  int lane_device[MAX_WORLD][MAX_LANES];
  int gid_index[MAX_DEVICES];
} route_table;

/* SIRCL_PEER_ROUTES: <position>=<device>[/<device>],... naming the position of every other rank of the
 * communicator (`positions[r]` is rank r's), or only the ring neighbors (`ring_prev`, `ring_next`) under
 * LIBSIRCL_RING_ONLY=1; entries for positions outside the active peer set are ignored, so one map serves
 * every communicator a process joins and ring-only mode opens zero diagonal queue pairs. */
static int parse_routes(int world, int rank, const int *positions, int ring_only, int ring_prev, int ring_next,
                        route_table *t, char *err, size_t len) {
  const char *text = sccl_env("SIRCL_PEER_ROUTES");
  memset(t, 0, sizeof *t);
  for (int p = 0; p < MAX_WORLD; ++p)
    for (int l = 0; l < MAX_LANES; ++l) t->lane_device[p][l] = -1;
  if (!text || !*text) {
    put_error(err, len, "the verbs transport needs a route map: set SIRCL_PEER_ROUTES "
                        "(<peer>=<device>[/<device>],... for every %s)",
              ring_only ? "ring neighbor" : "other rank");
    return -1;
  }
  char names[MAX_POSITIONS][MAX_LANES][64];
  int counts[MAX_POSITIONS] = {0}, seen[MAX_POSITIONS] = {0};
  char copy[1024];
  snprintf(copy, sizeof copy, "%s", text);
  for (char *save = NULL, *entry = strtok_r(copy, ",", &save); entry; entry = strtok_r(NULL, ",", &save)) {
    char *equals = strchr(entry, '=');
    char *end;
    long peer = equals ? strtol(entry, &end, 10) : -1;
    if (!equals || end != equals || peer < 0 || peer >= MAX_POSITIONS || peer == positions[rank] || seen[peer]) {
      put_error(err, len,
                "SIRCL_PEER_ROUTES entry '%s' must name another position (0-%d, this rank's is %d) once as "
                "<position>=<device>",
                entry, MAX_POSITIONS - 1, positions[rank]);
      return -1;
    }
    seen[peer] = 1;
    char *devices = equals + 1;
    for (char *save2 = NULL, *dev = strtok_r(devices, "/", &save2); dev; dev = strtok_r(NULL, "/", &save2)) {
      while (*dev == ' ') ++dev;
      if (counts[peer] == MAX_LANES || !*dev || strlen(dev) >= 64) {
        put_error(err, len, "SIRCL_PEER_ROUTES gives position %ld 1 or 2 device names", peer);
        return -1;
      }
      snprintf(names[peer][counts[peer]++], 64, "%s", dev);
    }
  }
  for (int p = 0; p < world; ++p) {
    if (p == rank) continue;
    if (ring_only && p != ring_prev && p != ring_next) continue;
    int at = positions[p];
    if (!seen[at] || !counts[at]) {
      put_error(err, len, "SIRCL_PEER_ROUTES names no device toward %srank %d (position %d)",
                ring_only ? "ring neighbor " : "", p, at);
      return -1;
    }
    if (!t->lanes) t->lanes = counts[at];
    if (counts[at] != t->lanes) {
      put_error(err, len, "SIRCL_PEER_ROUTES gives rank %d (position %d) %d lanes and another rank %d", p, at,
                counts[at], t->lanes);
      return -1;
    }
    for (int l = 0; l < counts[at]; ++l) {
      int d = 0;
      while (d < t->n_devices && strcmp(t->devices[d], names[at][l])) ++d;
      if (d == t->n_devices) {
        if (t->n_devices == MAX_DEVICES) {
          put_error(err, len, "SIRCL_PEER_ROUTES names more than %d devices", MAX_DEVICES);
          return -1;
        }
        snprintf(t->devices[t->n_devices++], 64, "%s", names[at][l]);
      }
      t->lane_device[p][l] = d;
    }
  }
  return 0;
}

static int read_text(const char *path, char *out, size_t len) {
  FILE *f = fopen(path, "r");
  if (!f) return -1;
  size_t n = fread(out, 1, len - 1, f);
  fclose(f);
  out[n] = 0;
  while (n && (out[n - 1] == '\n' || out[n - 1] == ' ')) out[--n] = 0;
  return 0;
}

/* The single RoCE v2 IPv4-mapped GID of `device` port 1, restricted to entries
 * of the device's own interface when exactly one is visible (SIRCL roce_gid). */
static int resolve_gid_index(const char *root, const char *device, int *out, char *err, size_t len) {
  char path[512], netdev[128] = {0};
  snprintf(path, sizeof path, "%s/%s/device/net", root, device);
  DIR *dir = opendir(path);
  if (dir) {
    int count = 0;
    for (struct dirent *d = readdir(dir); d; d = readdir(dir)) {
      if (d->d_name[0] == '.') continue;
      if (++count == 1) snprintf(netdev, sizeof netdev, "%s", d->d_name);
    }
    closedir(dir);
    if (count != 1) netdev[0] = 0;
  }
  snprintf(path, sizeof path, "%s/%s/ports/1/gids", root, device);
  dir = opendir(path);
  if (!dir) {
    put_error(err, len, "%s port 1 has no readable GID table under %s", device, path);
    return -1;
  }
  int found = -1, matches = 0;
  for (struct dirent *d = readdir(dir); d; d = readdir(dir)) {
    char *end;
    long index = strtol(d->d_name, &end, 10);
    if (*end || end == d->d_name) continue;
    char gid[64], type[64], owner[128];
    snprintf(path, sizeof path, "%s/%s/ports/1/gids/%ld", root, device, index);
    if (read_text(path, gid, sizeof gid)) continue;
    if (strncmp(gid, "0000:0000:0000:0000:0000:ffff:", 30) || !strcmp(gid + 30, "0000:0000")) continue;
    snprintf(path, sizeof path, "%s/%s/ports/1/gid_attrs/types/%ld", root, device, index);
    if (read_text(path, type, sizeof type) || strcasecmp(type, "RoCE v2")) continue;
    if (netdev[0]) {
      snprintf(path, sizeof path, "%s/%s/ports/1/gid_attrs/ndevs/%ld", root, device, index);
      if (read_text(path, owner, sizeof owner) || strcmp(owner, netdev)) continue;
    }
    found = (int)index;
    ++matches;
  }
  closedir(dir);
  if (matches != 1) {
    put_error(err, len, "%s port 1 has %d RoCE v2 IPv4 GIDs%s%s; set SIRCL_GID_INDEX", device, matches,
              netdev[0] ? " on " : "", netdev);
    return -1;
  }
  *out = found;
  return 0;
}

static int gid_indices(route_table *t, char *err, size_t len) {
  const char *names[] = {"SIRCL_GID_INDEX", "NCCL_IB_GID_INDEX"};
  for (int i = 0; i < 2; ++i) {
    const char *text = sccl_env(names[i]);
    if (text && *text) {
      char *end;
      long value = strtol(text, &end, 10);
      if (*end || value < 0 || value > 255) {
        put_error(err, len, "%s=%s is outside 0-255", names[i], text);
        return -1;
      }
      for (int d = 0; d < t->n_devices; ++d) t->gid_index[d] = (int)value;
      return 0;
    }
  }
  const char *root = sccl_env("LIBSIRCL_SYSFS_INFINIBAND");
  if (!root || !*root) root = "/sys/class/infiniband";
  for (int d = 0; d < t->n_devices; ++d)
    if (resolve_gid_index(root, t->devices[d], &t->gid_index[d], err, len)) return -1;
  return 0;
}

/* The IB traffic class of the queue pairs: SIRCL_TRAFFIC_CLASS, else NCCL_IB_TC, else 0; a value that is not
 * an integer from 0 to 255 is refused, naming the variable. */
static int traffic_class(int *out, char *err, size_t len) {
  const char *names[] = {"SIRCL_TRAFFIC_CLASS", "NCCL_IB_TC"};
  *out = 0;
  for (int i = 0; i < 2; ++i) {
    const char *text = sccl_env(names[i]);
    if (text && *text) {
      uint64_t value;
      if (env_u64(names[i], 0, 0, 255, &value, err, len)) return -1;
      *out = (int)value;
      return 0;
    }
  }
  return 0;
}

/* Emulation: lane l of every connected peer leaves through this process's device emu<pid>.<l>. Under
 * LIBSIRCL_RING_ONLY=1 only ring neighbors (ring_prev, ring_next) are connected, leaving diagonal peers
 * unconnected (-1) so emulation exercises the same zero-diagonal-QP graph as bare ring hardware. */
static int emulated_routes(int world, int rank, int ring_only, int ring_prev, int ring_next, route_table *t,
                           char *err, size_t len) {
  uint64_t lanes;
  if (env_u64("LIBSIRCL_EMU_LANES", 1, 1, 2, &lanes, err, len)) return -1;
  memset(t, 0, sizeof *t);
  t->lanes = (int)lanes;
  t->n_devices = (int)lanes;
  if (sccl_emu_attach(err, len)) return -1;
  for (int d = 0; d < t->n_devices; ++d) {
    snprintf(t->devices[d], 64, "emu%d.%d", (int)getpid(), d);
    uint8_t gid[16] = {0xfe, 0x80};
    uint32_t pid = (uint32_t)getpid();
    gid[8] = (uint8_t)(pid >> 24);
    gid[9] = (uint8_t)(pid >> 16);
    gid[10] = (uint8_t)(pid >> 8);
    gid[11] = (uint8_t)pid;
    gid[15] = (uint8_t)(d + 1);
    if (sccl_emu_add_device(t->devices[d], gid) < 0) {
      put_error(err, len, "the emulation fabric refused device %s", t->devices[d]);
      return -1;
    }
    t->gid_index[d] = 0;
  }
  for (int p = 0; p < MAX_WORLD; ++p) {
    int connected = p < world && p != rank && (!ring_only || p == ring_prev || p == ring_next);
    for (int l = 0; l < MAX_LANES; ++l) t->lane_device[p][l] = (connected && l < t->lanes) ? l : -1;
  }
  return 0;
}

/* -- setup ----------------------------------------------------------------------------------- */

static int cuda_check(sccl_CUresult r, const char *what, char *err, size_t len) {
  if (r == SCCL_CUDA_SUCCESS) return 0;
  put_error(err, len, "%s: %s", what, sccl_cuda_result_text(r));
  return -1;
}

static int allocate(sccl_engine *e, char *err, size_t len) {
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

static void release_memory(sccl_engine *e) {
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
}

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
static int p2p_close(sccl_engine *e, int free_memory) {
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
static void p2p_fault(sccl_engine *e, const char *why);
static uint64_t monotonic_ns(void);
static void p2p_stop_with_notices(sccl_engine *e, const char *why) {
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
static void roce_stop_with_notices(sccl_engine *e) {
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
static int p2p_open(sccl_engine *e, const route_table *routes, char *err, size_t len) {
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
      sccl_kp_p2p_function(e->ctx, 0, (int)s->p2p_unroll, &e->p2p_fn[0]) ||
      sccl_kp_ep_functions(e->ctx, &e->ep_dispatch_fn, &e->ep_combine_xfer_fn, e->ep_combine_reduce_fn)) {
    put_error(err, len, "%s", sccl_kp_error());
    return -1;
  }
  /* Verify cooperative launch and full-grid co-residency (2 * world CTAs) once here while e->ctx is
   * current, so sirclEpDispatch and sirclEpCombine can fail closed if the device cannot co-schedule
   * all sender and receiver CTAs simultaneously without risking co-scheduling deadlock. */
  e->ep_coop_ok = 0;
  if (!cu->LaunchCooperativeKernel || !cu->OccupancyMaxActiveBlocksPerMultiprocessor) {
    snprintf(e->ep_coop_reason, sizeof e->ep_coop_reason,
             "CUDA driver lacks cuLaunchCooperativeKernel or cuOccupancyMaxActiveBlocksPerMultiprocessor");
  } else {
    int coop = 0, sm_count = 0, max_dispatch = 0, max_combine = 0;
    sccl_CUresult r1 = cu->DeviceGetAttribute(&coop, SCCL_CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, e->device);
    sccl_CUresult r2 = cu->DeviceGetAttribute(&sm_count, SCCL_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, e->device);
    sccl_CUresult r3 =
        cu->OccupancyMaxActiveBlocksPerMultiprocessor(&max_dispatch, e->ep_dispatch_fn, SCCL_EP_THREADS, 0);
    sccl_CUresult r4 =
        cu->OccupancyMaxActiveBlocksPerMultiprocessor(&max_combine, e->ep_combine_xfer_fn, SCCL_EP_THREADS, 0);
    unsigned need_ctas = (unsigned)(2 * e->world);
    if (r1 != SCCL_CUDA_SUCCESS || r2 != SCCL_CUDA_SUCCESS || r3 != SCCL_CUDA_SUCCESS || r4 != SCCL_CUDA_SUCCESS) {
      snprintf(e->ep_coop_reason, sizeof e->ep_coop_reason,
               "querying cooperative launch occupancy failed (%s)",
               sccl_cuda_result_text(r1 != SCCL_CUDA_SUCCESS   ? r1
                                     : r2 != SCCL_CUDA_SUCCESS ? r2
                                     : r3 != SCCL_CUDA_SUCCESS ? r3
                                                               : r4));
    } else if (!coop) {
      snprintf(e->ep_coop_reason, sizeof e->ep_coop_reason,
               "device %d does not support cooperative kernel launch (CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH=0)",
               e->device);
    } else if (sm_count <= 0 || max_dispatch <= 0 || max_combine <= 0 ||
               (uint64_t)sm_count * (uint64_t)max_dispatch < need_ctas ||
               (uint64_t)sm_count * (uint64_t)max_combine < need_ctas) {
      snprintf(e->ep_coop_reason, sizeof e->ep_coop_reason,
               "device %d (%d SMs, dispatch=%d blocks/SM, combine=%d blocks/SM) cannot guarantee co-residency of "
               "%u cooperative CTAs required for deadlock-free SIRCL-EP",
               e->device, sm_count, max_dispatch, max_combine, need_ctas);
    } else {
      e->ep_coop_ok = 1;
    }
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
static int p2p_apply_windows(sccl_engine *e) {
  if (!e->p2p_windowed) return 0;
  uint32_t table[MAX_WORLD * MAX_LANES] = {0};
  for (int p = 0; p < e->world; ++p)
    for (int l = 0; l < e->lanes; ++l)
      table[p * e->lanes + l] = (e->p2p_channels >> p & 1u) ? e->p2p_window[p][l] : 0;
  return e->p2p_transport->set_windows(e->p2p, table, e->shared.p2p_chunk);
}

/* One all-gather round of fixed-size records; returns the records or NULL. */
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

static void start_receipts(sccl_engine *e);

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
static void write_receipt(sccl_engine *e);
static uint64_t realtime_ns(void);
static uint64_t monotonic_ns(void);
static ncclResult_t session_error(sccl_engine *e, char *message, size_t len);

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
static int watch_start(char *err, size_t len) {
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

static void watch_add(sccl_engine *e) {
  pthread_mutex_lock(&watch_lock);
  e->watch_next = watch_list;
  watch_list = e;
  e->watched = 1;
  pthread_mutex_unlock(&watch_lock);
}

/* Before destroy or abort releases anything: an asynchronous error that arose while the communicator was
 * watched ends the process here even when the watcher has not polled since. */
static void watch_remove(sccl_engine *e) {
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
static void fail_stop_observed(sccl_engine *e, const char *message) {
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

static void quarantine_reclaim(void);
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

static void dump_links(sccl_engine *e, const char *why, int device);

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
static ncclResult_t p2p_health(sccl_engine *e, char *message, size_t len) {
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

/* A failed native progress thread is reported ahead of a timed-out wait, and both when both hold: a progress
 * thread that stopped leaves the flags its peers and its own kernels wait for unwritten, so the timeout is
 * usually its consequence and never hides it. */
static ncclResult_t session_error(sccl_engine *e, char *message, size_t len) {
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

static sccl_CUresult copy_async(sccl_engine *e, sccl_CUdeviceptr dst, sccl_CUdeviceptr src, size_t bytes,
                                sccl_CUstream stream) {
  atomic_fetch_add_explicit(&e->local_copies, 1, memory_order_relaxed);
  return cu->MemcpyDtoDAsync(dst, src, bytes, stream);
}

static const char *const type_names[SCCL_FOLD_DTYPES] = {"int8",    "uint8",   "int32",    "uint32",
                                                         "int64",   "uint64",  "float16",  "float32",
                                                         "float64", "bfloat16", "float8e4m3", "float8e5m2"};
static const char *const op_names[SCCL_FOLD_OPS] = {"sum", "prod", "max", "min", "avg"};

/* Bytes of every rank's data in one all-gather op, and of every rank's chunk in one all-to-all or
 * reduce-scatter op. Both depend only on agreed settings, so every rank splits a call into the same ops
 * whatever its buffers' alignment. */
static uint64_t gather_tile(const sccl_engine *e) {
  uint64_t tile = e->shared.large_piece < e->shared.slot_bytes ? e->shared.large_piece : e->shared.slot_bytes;
  return tile / PACK * PACK;
}
static uint64_t scatter_tile(const sccl_engine *e) { return gather_tile(e) / (uint64_t)e->world / PACK * PACK; }

/* Fold the W rows of `count` elements at `rows` (`pitch` bytes apart) into `out`, through scratch[0]
 * when `out` is not aligned to the element. */
static ncclResult_t fold_into(sccl_engine *e, ncclDataType_t datatype, ncclRedOp_t op, size_t item,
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
  atomic_fetch_add_explicit(&e->folds[datatype][op], 1, memory_order_relaxed);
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
static int pair_exchange_ok(const sccl_engine *e, uint64_t chunk);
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
static ncclResult_t launch_exchange(sccl_engine *e, sccl_CUdeviceptr input, sccl_CUdeviceptr output,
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

/* A 16-byte-aligned staging buffer of at least `bytes` for a link or chain op whose buffers are not aligned
 * (or overlap where the op needs them apart, or whose output is discarded). Whether a rank stages depends
 * on its own buffers and role, so staging never decides whether a rank launches: outside capture the
 * communicator's buffer grows (the earlier one kept, see retired_stage); under capture a call it cannot
 * hold takes a graph allocation on the capturing stream, which end_call frees on that stream. Without
 * stream-ordered allocation (shared.graph_staging, agreed at setup) such a capture is refused on the rank
 * that needs the staging, until one eager call of that size has grown its buffer. */
/* Room for one more buffer on the list of staging buffers kept until destroy (release_memory frees them):
 * work queued earlier and captured graphs may still use a buffer that a larger one replaced. */
static int reserve_retired(sccl_engine *e, char *err, size_t len) {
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

static ncclResult_t stage_buffer(sccl_engine *e, uint64_t bytes, int capturing, sccl_CUstream stream,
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

/* The schedule `schedule` as it runs for a collective of `nbytes` (COLL_*): ring runs as auto without the
 * ring or below its ring minimum (SIRCL's _schedule); the same on every rank for the same size. */
static uint32_t effective_schedule(const sccl_engine *e, uint32_t schedule, uint64_t nbytes, int collective) {
  if (schedule == SCHEDULE_RING && (!e->shared.ring_on || nbytes < e->shared.ring_mins[collective]))
    return SCHEDULE_AUTO;
  return schedule;
}

static int gather_link_kind(const sccl_engine *e, uint64_t shard);
static int pair_exchange_ok(const sccl_engine *e, uint64_t chunk) {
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

/* The per-call state every collective shares: the communicator's lock, its context made current,
 * and the stream's capture state. */
typedef struct {
  int pushed, capturing;
} call_state;

/* Lock the communicator, make its context current, read the stream's capture state and order the
 * call: outside a capture, a launch on another stream than the previous one waits for everything
 * queued on that stream; inside a capture, every collective of one capture uses one stream. */
static ncclResult_t begin_call(sccl_engine *e, const char *what, sccl_CUstream stream, call_state *call, char *err,
                               size_t len) {
  call->pushed = call->capturing = 0;
  pthread_mutex_lock(&e->lock);
  if (e->closing) {
    put_error(err, len, "%s: communicator is closing", what);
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
static void refresh_receipt(sccl_engine *e);
static ncclResult_t end_call(sccl_engine *e, call_state *call, ncclResult_t result, char *err, size_t len) {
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
 * order into `dst`. */
static ncclResult_t fold_scatter(sccl_engine *e, ncclDataType_t datatype, ncclRedOp_t op, size_t item,
                                 sccl_CUdeviceptr src, sccl_CUdeviceptr dst, uint64_t chunk, int capturing,
                                 sccl_CUstream stream, char *err, size_t len) {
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
        if (in % PACK || piece % PACK) {
          if (cuda_check(copy_async(e, e->scratch[0], in, piece, stream), "staging a chunk", err, len)) {
            result = ncclUnhandledCudaError;
            break;
          }
          in = e->scratch[0];
        }
        result = ring_gather_padded(e, in, e->scratch[1], padded, stream, err, len);
        if (result == ncclSuccess && target == e->rank)
          result = fold_into(e, datatype, op, item, e->scratch[1], padded, dst + column, piece / item, stream, err,
                             len);
      }
    }
    return result;
  }
  uint64_t tile = scatter_tile(e);
  int direct_in = src % PACK == 0 && chunk % PACK == 0;
  ncclResult_t result = ncclSuccess;
  for (uint64_t column = 0; result == ncclSuccess && column < chunk; column += tile) {
    uint64_t piece = chunk - column < tile ? chunk - column : tile;
    uint64_t padded = (piece + PACK - 1) / PACK * PACK;
    sccl_CUdeviceptr in = src + column;
    uint64_t stride = chunk;
    if (!direct_in) {
      result = stage_chunks(e, src, chunk, column, piece, padded, stream, err, len);
      in = e->scratch[0];
      stride = padded;
    }
    if (result == ncclSuccess)
      result = launch_scatter(e, e->fn[SCCL_K_ALLTOALL][0], &e->scatter_ops, in, e->scratch[1], padded, stride,
                              padded, stream, err, len);
    if (result == ncclSuccess)
      result = fold_into(e, datatype, op, item, e->scratch[1], padded, dst + column, piece / item, stream, err, len);
  }
  return result;
}

/* The generic all-reduce: tiles of every rank's bytes all-gathered into the rows of scratch[1], then folded
 * in rank order into `dst` (a zero `dst` discards). */
static ncclResult_t fold_reduce(sccl_engine *e, ncclDataType_t datatype, ncclRedOp_t op, size_t item,
                                sccl_CUdeviceptr src, sccl_CUdeviceptr dst, uint64_t nbytes, sccl_CUstream stream,
                                char *err, size_t len) {
  uint64_t tile = gather_tile(e);
  unsigned cap = nbytes <= tile ? e->shared.blocks : e->shared.large_blocks;
  ncclResult_t result = ncclSuccess;
  for (uint64_t column = 0; result == ncclSuccess && column < nbytes; column += tile) {
    uint64_t piece = nbytes - column < tile ? nbytes - column : tile;
    uint64_t padded = (piece + PACK - 1) / PACK * PACK;
    sccl_CUdeviceptr in = src + column;
    if (in % PACK || piece % PACK) {
      if (cuda_check(copy_async(e, e->scratch[0], in, piece, stream), "staging the input", err, len))
        return ncclUnhandledCudaError;
      in = e->scratch[0];
    }
    result = e->shared.ring_only ? ring_gather_padded(e, in, e->scratch[1], padded, stream, err, len)
                                 : launch_gather(e, in, e->scratch[1], padded, padded, cap, stream, err, len);
    if (result == ncclSuccess && dst)
      result = fold_into(e, datatype, op, item, e->scratch[1], padded, dst + column, piece / item, stream, err, len);
  }
  return result;
}

/* The reduction a call names: the transport kernels' own (float16, bfloat16, float32 sum) or the fold
 * pack's. Returns the transport dtype, SCCL_FOLD_PATH for the fold, or -1 with an error for an op that is
 * not built in. */
enum { SCCL_FOLD_PATH = 100 };
static int reduction_path(sccl_engine *e, const char *what, ncclDataType_t datatype, ncclRedOp_t op, size_t *item,
                          char *err, size_t len) {
  *item = nccl_type_size(datatype);
  if (!*item) {
    put_error(err, len, "%s: invalid datatype %d", what, (int)datatype);
    return -1;
  }
  if ((int)op < 0 || (int)op >= SCCL_FOLD_OPS) {
    atomic_fetch_add_explicit(&e->refused_op, 1, memory_order_relaxed);
    put_error(err, len, "%s: reduction op %d is not a built-in op (ncclRedOpCreatePreMulSum is unsupported)", what,
              (int)op);
    return -1;
  }
  size_t size = 0;
  int dtype = kernel_dtype(datatype, &size);
  return dtype >= 0 && op == ncclSum ? dtype : SCCL_FOLD_PATH;
}

ncclResult_t sccl_engine_reducescatter(sccl_engine *e, const void *sendbuff, void *recvbuff, size_t count,
                                       ncclDataType_t datatype, ncclRedOp_t op, cudaStream_t stream_handle, char *err,
                                       size_t len) {
  size_t item = 0;
  int dtype = reduction_path(e, "ncclReduceScatter", datatype, op, &item, err, len);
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
    if (src != dst && cuda_check(copy_async(e, dst, src, chunk, stream), "one-rank reduce-scatter copy", err, len))
      result = ncclUnhandledCudaError;
  } else if (dtype == SCCL_FOLD_PATH) {
    result = fold_scatter(e, datatype, op, item, src, dst, chunk, call.capturing, stream, err, len);
  } else if (scatter_link_kind(e, chunk) >= 0) {
    result = scatter_link(e, scatter_link_kind(e, chunk), dtype, src, dst, chunk, call.capturing, stream, err, len);
  } else if (e->shared.ring_only) {
    result = fold_scatter(e, datatype, op, item, src, dst, chunk, call.capturing, stream, err, len);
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
                                ncclDataType_t datatype, ncclRedOp_t op, int discard, cudaStream_t stream_handle,
                                char *err, size_t len) {
  size_t item = 0;
  int dtype = reduction_path(e, what, datatype, op, &item, err, len);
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
    if (dst && src != dst && cuda_check(copy_async(e, dst, src, nbytes, stream), "one-rank copy", err, len))
      result = ncclUnhandledCudaError;
    goto counted;
  }
  if (dtype == SCCL_FOLD_PATH) {
    result = fold_reduce(e, datatype, op, item, src, dst, nbytes, stream, err, len);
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
      result = fold_reduce(e, datatype, op, item, src + start, dst ? dst + start : 0, nbytes - start, stream, err,
                           len);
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
                                   ncclDataType_t datatype, ncclRedOp_t op, cudaStream_t stream, char *err,
                                   size_t len) {
  return reduce_into(e, "ncclAllReduce", sendbuff, recvbuff, count, datatype, op, 0, stream, err, len);
}

ncclResult_t sccl_engine_reduce(sccl_engine *e, const void *sendbuff, void *recvbuff, size_t count,
                                ncclDataType_t datatype, ncclRedOp_t op, int root, cudaStream_t stream, char *err,
                                size_t len) {
  if (root < 0 || root >= e->world) {
    put_error(err, len, "ncclReduce: root %d is outside 0-%d", root, e->world - 1);
    return ncclInvalidArgument;
  }
  return reduce_into(e, "ncclReduce", sendbuff, recvbuff, count, datatype, op, e->rank != root, stream, err, len);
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

ncclResult_t sccl_engine_mem_alloc(void **ptr, size_t size, char *err, size_t len) {
  cu = sccl_cuda_get();
  if (!cu) {
    put_error(err, len, "ncclMemAlloc: %s", sccl_cuda_error());
    return ncclSystemError;
  }
  sccl_CUcontext ctx = NULL;
  if (cu->CtxGetCurrent(&ctx) != SCCL_CUDA_SUCCESS || !ctx) {
    put_error(err, len, "ncclMemAlloc: no current CUDA context: select the device (cudaSetDevice) first");
    return ncclInvalidUsage;
  }
  sccl_CUdeviceptr memory = 0;
  if (cuda_check(cu->MemAlloc(&memory, size ? size : 1), "ncclMemAlloc", err, len)) return ncclUnhandledCudaError;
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
static ncclResult_t p2p_exchange(sccl_engine *e, sccl_CUdeviceptr sent, uint64_t sent_bytes,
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
static void p2p_fault(sccl_engine *e, const char *why) {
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

/* -- SIRCL-EP: GPU-driven dynamic variable-length MoE dispatch & combine ------------------------------- */

size_t sccl_engine_ep_workspace_bytes(int world, int max_tokens, size_t hidden_bytes) {
  if (world < 1 || world > MAX_WORLD || max_tokens < 1 || hidden_bytes < PACK || (hidden_bytes % PACK) != 0) return 0;
  uint64_t w = (uint64_t)world, m = (uint64_t)max_tokens, h = (uint64_t)hidden_bytes;
  if (m > UINT64_MAX / w / 4u) return 0;
  uint64_t idx_bytes = round_up(w * m * 4u, 64u);
  if (h > (UINT64_MAX - 64u - 2u * idx_bytes) / (w * m)) return 0;
  uint64_t recv_bytes = round_up(w * m * h, 64u);
  return (size_t)(64u + 2u * idx_bytes + recv_bytes);
}

static ncclResult_t ep_check_ready(sccl_engine *e, const char *what, char *err, size_t len) {
  if (e->world < 3 || !e->shared.p2p_on || !e->p2p) {
    put_error(err, len, "%s: requires a communicator of 3 to %d ranks created with LIBSIRCL_P2P_CHANNELS=on", what,
              MAX_WORLD);
    return ncclInvalidUsage;
  }
  if (!e->ep_coop_ok) {
    put_error(err, len, "%s: cooperative co-scheduling unavailable: %s", what,
              e->ep_coop_reason[0] ? e->ep_coop_reason : "unknown reason");
    return ncclInvalidUsage;
  }
  for (int p = 0; p < e->world; ++p) {
    if (p == e->rank) continue;
    char why[400];
    if (p2p_refusal(e, p, why, sizeof why)) {
      atomic_fetch_add_explicit(&e->p2p_refused, 1, memory_order_relaxed);
      put_error(err, len, "%s: rank %d: %s", what, p, why);
      return ncclInvalidUsage;
    }
  }
  char message[400];
  ncclResult_t health = sccl_engine_async_error(e, message, sizeof message);
  if (health != ncclSuccess) {
    put_error(err, len, "%s", message);
    return health;
  }
  return ncclSuccess;
}

static void ep_fill_common(const sccl_engine *e, sccl_ep_args *a, void *workspace, int num_tokens, int max_tokens,
                           size_t hidden_bytes, int top_k, int num_experts, uint32_t wire_row_bytes) {
  memset(a, 0, sizeof *a);
  a->workspace = (sccl_CUdeviceptr)(uintptr_t)workspace;
  a->p2p_dev = e->p2p_dev;
  a->p2p_counters = e->p2p_counters;
  a->layout_control = e->p2p_layout[P2P_L_CONTROL];
  a->layout_block = e->p2p_layout[P2P_L_BLOCK];
  a->slot_bytes = e->shared.p2p_slot_bytes;
  a->recv_off = e->p2p_layout[P2P_L_RECV];
  a->send_off = e->p2p_layout[P2P_L_SEND];
  a->flag_off = e->p2p_layout[P2P_L_FLAG];
  a->desc_off = e->p2p_layout[P2P_L_DESC];
  a->ready_off = e->p2p_layout[P2P_L_READY];
  a->consumed_off = e->p2p_layout[P2P_L_CONSUMED];
  a->sent_off = e->p2p_layout[P2P_L_SENT];
  a->world = e->world;
  a->rank = e->rank;
  a->num_tokens = num_tokens;
  a->max_tokens = max_tokens;
  a->hidden_bytes = (int32_t)hidden_bytes;
  a->top_k = top_k;
  a->num_experts = num_experts;
  a->slots = e->shared.p2p_slots;
  a->lanes = (uint32_t)e->lanes;
  a->wire_row_bytes = wire_row_bytes;
}

ncclResult_t sccl_engine_ep_dispatch(sccl_engine *e, const void *hidden_in, const int *topk_ids_in,
                                     const float *topk_weights_in, void *hidden_out, int *topk_ids_out,
                                     float *topk_weights_out, int *recv_counts_out, void *workspace,
                                     size_t workspace_bytes, int num_tokens, int max_tokens, size_t hidden_bytes,
                                     int top_k, int num_experts, cudaStream_t stream_handle, char *err, size_t len) {
  ncclResult_t ready = ep_check_ready(e, "sirclEpDispatch", err, len);
  if (ready != ncclSuccess) return ready;
  if (max_tokens < 1 || num_tokens < 0 || num_tokens > max_tokens) {
    put_error(err, len, "sirclEpDispatch: invalid num_tokens=%d max_tokens=%d", num_tokens, max_tokens);
    return ncclInvalidArgument;
  }
  if (hidden_bytes < PACK || (hidden_bytes % PACK) != 0 || hidden_bytes > (size_t)INT32_MAX) {
    put_error(err, len, "sirclEpDispatch: hidden_bytes=%zu must be a positive multiple of 16", hidden_bytes);
    return ncclInvalidArgument;
  }
  if (top_k < 1 || top_k > SCCL_EP_MAX_TOPK) {
    put_error(err, len, "sirclEpDispatch: top_k=%d must be in 1..%d", top_k, SCCL_EP_MAX_TOPK);
    return ncclInvalidArgument;
  }
  if (num_experts < e->world || (num_experts % e->world) != 0) {
    put_error(err, len, "sirclEpDispatch: num_experts=%d must be a positive multiple of world=%d", num_experts,
              e->world);
    return ncclInvalidArgument;
  }
  uint64_t wire_row = round_up((uint64_t)hidden_bytes + (uint64_t)top_k * 8u, PACK);
  if (wire_row > e->shared.p2p_slot_bytes || wire_row > UINT32_MAX) {
    put_error(err, len, "sirclEpDispatch: wire row (%" PRIu64 " bytes) exceeds SIRCL_P2P_SLOT_BYTES (%" PRIu64 ")",
              wire_row, e->shared.p2p_slot_bytes);
    return ncclInvalidArgument;
  }
  size_t need = sccl_engine_ep_workspace_bytes(e->world, max_tokens, hidden_bytes);
  if (!workspace || workspace_bytes < need || ((uintptr_t)workspace % PACK) != 0) {
    put_error(err, len, "sirclEpDispatch: workspace must be 16-byte aligned and at least %zu bytes (got %zu)", need,
              workspace_bytes);
    return ncclInvalidArgument;
  }
  if (!hidden_out || !topk_ids_out || !topk_weights_out || ((uintptr_t)hidden_out % PACK) != 0) {
    put_error(err, len, "sirclEpDispatch: output buffers must be non-NULL and hidden_out 16-byte aligned");
    return ncclInvalidArgument;
  }
  if (num_tokens > 0 &&
      (!hidden_in || !topk_ids_in || !topk_weights_in || ((uintptr_t)hidden_in % PACK) != 0)) {
    put_error(err, len, "sirclEpDispatch: input buffers must be non-NULL and hidden_in 16-byte aligned");
    return ncclInvalidArgument;
  }
  sccl_CUstream stream = (sccl_CUstream)stream_handle;
  call_state call;
  ncclResult_t result = begin_call(e, "sirclEpDispatch", stream, &call, err, len);
  if (result != ncclSuccess) return result;
  sccl_ep_args a;
  ep_fill_common(e, &a, workspace, num_tokens, max_tokens, hidden_bytes, top_k, num_experts, (uint32_t)wire_row);
  a.hidden_in = (sccl_CUdeviceptr)(uintptr_t)hidden_in;
  a.topk_ids_in = (sccl_CUdeviceptr)(uintptr_t)topk_ids_in;
  a.topk_weights_in = (sccl_CUdeviceptr)(uintptr_t)topk_weights_in;
  a.hidden_out = (sccl_CUdeviceptr)(uintptr_t)hidden_out;
  a.topk_ids_out = (sccl_CUdeviceptr)(uintptr_t)topk_ids_out;
  a.topk_weights_out = (sccl_CUdeviceptr)(uintptr_t)topk_weights_out;
  a.recv_counts_out = (sccl_CUdeviceptr)(uintptr_t)recv_counts_out;
  if (cuda_check(sccl_kp_launch_ep_cooperative(e->ep_dispatch_fn, &a, (unsigned)(2 * e->world), SCCL_EP_THREADS,
                                               stream),
                 "launching sircl_ep_dispatch", err, len)) {
    p2p_fault(e, err);
    result = ncclUnhandledCudaError;
  } else {
    atomic_fetch_add_explicit(&e->ep_dispatches, 1, memory_order_relaxed);
    if (call.capturing) atomic_fetch_add_explicit(&e->captured_calls, 1, memory_order_relaxed);
  }
  return end_call(e, &call, result, err, len);
}

ncclResult_t sccl_engine_ep_combine(sccl_engine *e, const void *expert_out_in, void *hidden_out, void *workspace,
                                    size_t workspace_bytes, int num_tokens, int max_tokens, size_t hidden_dim,
                                    ncclDataType_t datatype, cudaStream_t stream_handle, char *err, size_t len) {
  ncclResult_t ready = ep_check_ready(e, "sirclEpCombine", err, len);
  if (ready != ncclSuccess) return ready;
  int dt = -1;
  size_t elem_bytes = 0;
  if (datatype == ncclFloat32) {
    dt = SCCL_DT_F32;
    elem_bytes = 4;
  } else if (datatype == ncclFloat16) {
    dt = SCCL_DT_F16;
    elem_bytes = 2;
  } else if (datatype == ncclBfloat16) {
    dt = SCCL_DT_BF16;
    elem_bytes = 2;
  } else {
    put_error(err, len, "sirclEpCombine: unsupported datatype %d (expected float32, float16, or bfloat16)",
              (int)datatype);
    return ncclInvalidArgument;
  }
  if (max_tokens < 1 || num_tokens < 0 || num_tokens > max_tokens) {
    put_error(err, len, "sirclEpCombine: invalid num_tokens=%d max_tokens=%d", num_tokens, max_tokens);
    return ncclInvalidArgument;
  }
  if (hidden_dim == 0 || hidden_dim > (size_t)INT32_MAX / elem_bytes) {
    put_error(err, len, "sirclEpCombine: invalid hidden_dim=%zu", hidden_dim);
    return ncclInvalidArgument;
  }
  size_t hidden_bytes = hidden_dim * elem_bytes;
  if (hidden_bytes < PACK || (hidden_bytes % PACK) != 0 || hidden_bytes > e->shared.p2p_slot_bytes) {
    put_error(err, len, "sirclEpCombine: hidden_bytes=%zu must be a positive multiple of 16 within slot bytes",
              hidden_bytes);
    return ncclInvalidArgument;
  }
  size_t need = sccl_engine_ep_workspace_bytes(e->world, max_tokens, hidden_bytes);
  if (!workspace || workspace_bytes < need || ((uintptr_t)workspace % PACK) != 0) {
    put_error(err, len, "sirclEpCombine: workspace must be 16-byte aligned and at least %zu bytes (got %zu)", need,
              workspace_bytes);
    return ncclInvalidArgument;
  }
  if (!expert_out_in || ((uintptr_t)expert_out_in % PACK) != 0) {
    put_error(err, len, "sirclEpCombine: expert_out_in must be non-NULL and 16-byte aligned");
    return ncclInvalidArgument;
  }
  if (num_tokens > 0 && (!hidden_out || ((uintptr_t)hidden_out % PACK) != 0)) {
    put_error(err, len, "sirclEpCombine: hidden_out must be non-NULL and 16-byte aligned");
    return ncclInvalidArgument;
  }
  sccl_CUstream stream = (sccl_CUstream)stream_handle;
  call_state call;
  ncclResult_t result = begin_call(e, "sirclEpCombine", stream, &call, err, len);
  if (result != ncclSuccess) return result;
  sccl_ep_args a;
  ep_fill_common(e, &a, workspace, num_tokens, max_tokens, hidden_bytes, 0, 0, (uint32_t)hidden_bytes);
  a.hidden_in = (sccl_CUdeviceptr)(uintptr_t)expert_out_in;
  a.hidden_out = (sccl_CUdeviceptr)(uintptr_t)hidden_out;
  if (cuda_check(sccl_kp_launch_ep_cooperative(e->ep_combine_xfer_fn, &a, (unsigned)(2 * e->world), SCCL_EP_THREADS,
                                               stream),
                 "launching sircl_ep_combine_xfer", err, len)) {
    p2p_fault(e, err);
    result = ncclUnhandledCudaError;
  } else if (num_tokens > 0) {
    unsigned grid = num_tokens < 64 ? (unsigned)num_tokens : 64u;
    if (cuda_check(sccl_kp_launch_ep(e->ep_combine_reduce_fn[dt], &a, grid, SCCL_EP_THREADS, stream),
                   "launching sircl_ep_combine_reduce", err, len)) {
      p2p_fault(e, err);
      result = ncclUnhandledCudaError;
    }
  }
  if (result == ncclSuccess) {
    atomic_fetch_add_explicit(&e->ep_combines, 1, memory_order_relaxed);
    if (call.capturing) atomic_fetch_add_explicit(&e->captured_calls, 1, memory_order_relaxed);
  }
  return end_call(e, &call, result, err, len);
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

static uint64_t realtime_ns(void) {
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
             atomic_load(&e->ep_dispatches), atomic_load(&e->ep_combines),
             c ? t->stat(c, 0) : 0, c ? t->stat(c, 1) : 0, c ? t->stat(c, 2) : 0, c ? t->stat(c, 3) : 0,
             c ? t->stat(c, 4) : 0, c ? t->stat(c, 5) : 0, c ? t->stat(c, 7) : 0, c ? t->stat(c, 8) : 0,
             c ? t->stat(c, 9) : 0, c ? (int)t->stat(c, P2P_STAT_ABORT_FROM) - 1 : -1);
}

/* The bytes quarantined engines hold (see quarantine_reclaim), reported in every receipt. */
static _Atomic uint64_t quarantined_bytes;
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
             "\"gather\":%u,\"scatter\":%u,\"ops_by_blocks\":{",
             (int)getpid(), e->receipt_id, e->rank, e->world, e->position, e->lanes, e->device,
             atomic_load_explicit(&quarantined_bytes, memory_order_relaxed),
             e->world == 1 ? "none" : e->transport->name, sccl_kp_hash(), sccl_kp_fold_hash(), sccl_kp_links_hash(),
             e->shared.slot_bytes, e->shared.capacity, e->shared.large_piece, e->shared.oneshot_max,
             serving ? "serving" : "startup", e->fail_stop ? "true" : "false",
             e->progress_cpus[0] ? e->progress_cpus : "none", atomic_load(&e->exchange_ops),
             atomic_load(&e->exchange_bytes), e->shared.pair_plan ? "true" : "false",
             e->shared.cycle_plan ? "true" : "false", e->shared.ring_only ? "true" : "false", e->shared.link_blocks,
             e->shared.coll_blocks[COLL_REDUCE], e->shared.coll_blocks[COLL_GATHER],
             e->shared.coll_blocks[COLL_SCATTER]);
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
                  "},\"reduce\":{\"calls\":%" PRIu64 "},\"all_to_all\":{\"calls\":%" PRIu64 ",\"ops\":%" PRIu64
                  ",\"bytes\":%" PRIu64 ",\"padded\":%" PRIu64 "},\"gather\":{\"calls\":%" PRIu64
                  "},\"scatter\":{\"calls\":%" PRIu64 "},\"fold\":{\"ops\":{",
             atomic_load(&e->padded_tails), atomic_load(&e->staged_unaligned), atomic_load(&e->local_copies),
             atomic_load(&e->gather_calls), atomic_load(&e->gather_ops), atomic_load(&e->gather_bytes),
             atomic_load(&e->gather_padded), atomic_load(&e->scatter_calls), atomic_load(&e->scatter_ops),
             atomic_load(&e->scatter_bytes), atomic_load(&e->scatter_padded), atomic_load(&e->broadcast_calls),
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
  jb_appendf(&jb, "}},\"chain\":{\"on\":%s,\"index\":%d,\"ops\":%" PRIu64 ",\"bytes\":%" PRIu64
                  "},\"links\":{\"on\":%s,\"ring\":%s,\"ring_reduce_passes\":%d,\"ops\":{",
             e->chain_on ? "true" : "false", e->chain_index,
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
                  "},\"forwarded\":0,\"native\":{\"ops_posted\":%" PRIu64 ",\"writes_completed\":%" PRIu64
                  ",\"phases_posted\":%" PRIu64 "},\"healthy\":%s,\"error\":",
             atomic_load(&e->refused_op), atomic_load(&e->refused_capture),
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
static void write_receipt(sccl_engine *e) {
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

static uint64_t monotonic_ns(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

/* After a call: refresh the receipt file when its interval has passed, so a process that is killed rather
 * than finalized (a serving process, usually) still leaves a recent receipt. */
static void refresh_receipt(sccl_engine *e) {
  if (!e->receipt_interval_ns) return;
  uint64_t now = monotonic_ns();
  if (now < e->receipt_next_ns) return;
  e->receipt_next_ns = now + e->receipt_interval_ns;
  write_receipt(e);
}

/* At creation: the communicator's number, the refresh interval, and the first receipt file. */
static void start_receipts(sccl_engine *e) {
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

static void dump_links(sccl_engine *e, const char *why, int device) {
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
static void dump_teardown(sccl_engine *e, uint64_t stop_ns, uint64_t stopped_ns, uint64_t destroyed_ns) {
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

/* Engines whose arena a kernel may still read: an abort found a launch still running. Each holds events
 * recorded behind its last launch and its channels' work; later creations and destroys retry them
 * (quarantine_reclaim) and free every engine whose events completed, or whose context is gone (and with it
 * every allocation and kernel). Engines kept because a queue pair or registration could not be released
 * are not quarantined here and stay allocated: such an object may still be written. */
static pthread_mutex_t quarantine_lock = PTHREAD_MUTEX_INITIALIZER;
static sccl_engine *quarantined;
static _Atomic uint64_t quarantined_bytes;

static void quarantine_reclaim(void) {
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
static int quarantine_add(sccl_engine *e) {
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
