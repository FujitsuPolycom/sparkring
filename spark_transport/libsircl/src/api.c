/* Independent NCCL C interface implementation: API layer, communicator
 * lifecycle and dispatch to the SIRCL session engine (engine.c). */
#define _POSIX_C_SOURCE 200809L
#include <strings.h>
#include "env_names.h"
#ifndef LIBSIRCL_VERSION
#error "LIBSIRCL_VERSION is set by the build from the VERSION file"
#endif
#include "internal.h"
#include "bootstrap.h"
#include "engine.h"
#include "sircl.h"
#include "sircl_p2p_bridge.h"
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum comm_state { INIT, READY, SUSPENDED, FINALIZED, REVOKED, FAILED };
typedef struct sccl_reg_entry {
  struct sccl_reg_entry *next;
  void *buff;
  size_t size;
  int flags;
  int is_window;
} sccl_reg_entry;
typedef struct sccl_redop_entry {
  struct sccl_redop_entry *next;
  ncclRedOp_t op;
  sccl_premul_op desc;
} sccl_redop_entry;
struct ncclComm {
  struct ncclComm *next;
  int nranks, rank, device, blocking, refs, worker_started;
  int bootstrap_only;            /* LIBSIRCL_BOOTSTRAP_ONLY: a logical CPU communicator */
  int position;                  /* this process's route-map position (LIBSIRCL_POSITION, or a parent's) */
  unsigned char id[128];
  pthread_t worker;
  sccl_bootstrap *bootstrap;
  sccl_CUcontext ctx;            /* the creating thread's CUDA context */
  sccl_engine *engine;
  char error_message[1024];
  pthread_mutex_t error_lock;    /* an error published after the status (publish_error) with its text */
  int quiesced;                  /* the close ran (ncclCommFinalize, or ncclCommDestroy); under close_lock */
  int close_result;              /* its result, returned again by a repeated ncclCommFinalize or destroy */
  pthread_mutex_t close_lock;    /* held across suspend/resume/close transitions */
  pthread_mutex_t reg_lock;      /* protects regs and redops */
  sccl_reg_entry *regs;
  sccl_redop_entry *redops;
  uint64_t serial;               /* creation number in this process: tells a reused address apart */
  atomic_int state, error, grouped, cancelled;
};
static atomic_int next_redop_id = ncclNumOps;
static pthread_mutex_t registry_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t registry_idle = PTHREAD_COND_INITIALIZER;
static struct ncclComm *registry;
static _Thread_local char last_error[512];
static _Thread_local unsigned group_depth;
static _Thread_local ncclResult_t group_error;
static _Thread_local struct ncclComm *pending[64];
static _Thread_local unsigned pending_count;
/* Point-to-point calls issued inside the calling thread's group, each holding a reference on its
 * communicator, carried out at the outermost ncclGroupEnd. */
typedef struct {
  struct ncclComm *comm;         /* no reference held; validated with `serial` at ncclGroupEnd */
  uint64_t serial;
  sccl_p2p_op op;
} queued_p2p;
static _Thread_local queued_p2p *p2p_queue;
static _Thread_local unsigned p2p_count, p2p_capacity;

/* A thread that used group state gets a thread-exit hook (a pthread key's destructor): it frees the thread's
 * point-to-point queue and fails the initializations still pending in the thread's open group, which no
 * other thread may start or destroy, so their handles can be destroyed. The library destructor deletes the
 * key, so no hook runs into an unloaded library. */
static pthread_key_t group_key;
static pthread_once_t group_key_once = PTHREAD_ONCE_INIT;
static atomic_int group_key_ready;
static void group_thread_exit(void *unused) {
  (void)unused;
  for (unsigned i = 0; i < pending_count; ++i) {
    struct ncclComm *comm = pending[i];
    snprintf(comm->error_message, sizeof(comm->error_message),
             "the thread that initialized this communicator in a group exited before its ncclGroupEnd");
    atomic_store(&comm->state, FAILED);
    atomic_store(&comm->error, ncclInvalidUsage);
    atomic_store(&comm->grouped, 0);
  }
  pending_count = 0;
  group_depth = 0;
  free(p2p_queue);
  p2p_queue = NULL;
  p2p_count = p2p_capacity = 0;
}
static void group_key_create(void) {
  if (!pthread_key_create(&group_key, group_thread_exit)) atomic_store(&group_key_ready, 1);
}
static void group_thread_watch(void) {
  pthread_once(&group_key_once, group_key_create);
  if (atomic_load(&group_key_ready) && !pthread_getspecific(group_key)) pthread_setspecific(group_key, &group_key);
}

/* Make `result` the communicator's terminal error with `message` as its text, unless it already has one;
 * 1 when this call set it. The text is written under the error lock, and readers copy it under the same
 * lock (read_error). */
static int publish_error(struct ncclComm *comm, ncclResult_t result, const char *message) {
  pthread_mutex_lock(&comm->error_lock);
  int expected = ncclSuccess;
  int set = atomic_compare_exchange_strong(&comm->error, &expected, result);
  if (set) snprintf(comm->error_message, sizeof(comm->error_message), "%s", message);
  pthread_mutex_unlock(&comm->error_lock);
  return set;
}
static void read_error(struct ncclComm *comm, char *out, size_t len) {
  pthread_mutex_lock(&comm->error_lock);
  snprintf(out, len, "%s", comm->error_message);
  pthread_mutex_unlock(&comm->error_lock);
}
/* NCCL_DEBUG=WARN, INFO or TRACE: every failed call also writes its result and reason to stderr. */
static int debug_errors(void) {
  const char *debug = sccl_env("NCCL_DEBUG");
  return debug && (!strcasecmp(debug, "WARN") || !strcasecmp(debug, "INFO") || !strcasecmp(debug, "TRACE"));
}
/* A failed call: its result and text for this thread. A call that enqueues nothing into the thread's group
 * (a query, a registration, ncclGetUniqueId, a lifecycle call, an unsupported function) fails this way and
 * leaves the group as it was. */
static ncclResult_t fail(ncclResult_t result, const char *message) {
  snprintf(last_error, sizeof(last_error), "%s", message);
  if (debug_errors()) fprintf(stderr, "libsircl: %s: %s\n", ncclGetErrorString(result), message);
  return result;
}
/* A failed call that belongs to the thread's group (a communicator creation, a collective or point-to-point
 * call refused other than as an invalid argument, the group calls themselves): its result also becomes the
 * group's, unless the group already has one. ncclInProgress never becomes a group's result: ncclGroupEnd
 * would record it as the terminal error of the group's pending initializations, which would then read as in
 * progress forever. */
static _Thread_local char group_reason[400];  /* the text of the call that set group_error */
static ncclResult_t group_fail(ncclResult_t result, const char *message) {
  if (group_depth && group_error == ncclSuccess && result != ncclInProgress) {
    group_error = result;
    snprintf(group_reason, sizeof group_reason, "%s", message);
  }
  return fail(result, message);
}
/* A communicator that cannot be created (ncclCommInitRank*, ncclCommSplit): its reason goes to stderr
 * whatever NCCL_DEBUG says, once, because the frameworks that create communicators commonly report only
 * ncclGetErrorString, and the text ncclGetLastError keeps is otherwise lost with the process. */
static ncclResult_t creation_failed(ncclResult_t result, const char *message) {
  int printed = debug_errors();
  group_fail(result, message);
  if (!printed) fprintf(stderr, "libsircl: communicator creation failed (%s): %s\n", ncclGetErrorString(result),
                        message);
  return result;
}
/* A refused collective or point-to-point call: the error and its text for this thread. An invalid argument
 * leaves the calling thread's group as it was (the call did nothing, and the work queued before it still
 * runs at ncclGroupEnd); any other error also becomes the group's result. */
static ncclResult_t refuse(ncclResult_t result, const char *message) {
  if (result != ncclInvalidArgument) return group_fail(result, message);
  snprintf(last_error, sizeof(last_error), "%s", message);
  return result;
}
#define CHECK_PROCESS() do { \
  if (!sccl_bootstrap_process_valid()) \
    return fail(ncclInvalidUsage, "fork after libsircl API use requires exec before further calls"); \
} while (0)
ncclResult_t sccl_unsupported(const char *name) {
  CHECK_PROCESS();
  static pthread_mutex_t log_lock = PTHREAD_MUTEX_INITIALIZER;
  static const char *seen[128];
  static unsigned nseen;
  char message[384];
  pthread_mutex_lock(&log_lock);
  unsigned i;
  for (i = 0; i < nseen; ++i) if (!strcmp(seen[i], name)) break;
  if (i == nseen && nseen < 128) {
    seen[nseen++] = name;
    fprintf(stderr, "libsircl: %s unsupported by this build\n", name);
  }
  pthread_mutex_unlock(&log_lock);
  snprintf(message, sizeof(message), "%s: unsupported by this libsircl build", name);
  return fail(ncclInvalidUsage, message);
}
const char *sirclGetInfo(void) {
  return "{\"library\":\"libsircl\",\"version\":\"" LIBSIRCL_VERSION "\",\"collectives\":{\"all_reduce\":"
         "\"every datatype\",\"reduce_scatter\":\"every datatype\",\"reduce\":\"every datatype\","
         "\"ops\":[\"sum\",\"prod\",\"max\",\"min\",\"avg\",\"premul_sum\"],\"transport_reductions\":[\"float16/sum\","
         "\"bfloat16/sum\",\"float32/sum\"],\"all_gather\":\"every datatype\",\"broadcast\":"
         "\"every datatype\",\"all_to_all\":\"every datatype\",\"gather\":\"every datatype\",\"scatter\":"
         "\"every datatype\",\"send_recv\":\"two-rank communicators, a rank to itself, and point-to-point "
         "channels on communicators of three or more ranks (LIBSIRCL_P2P_CHANNELS=on)\",\"split\":true},"
         "\"schedules\":{\"large_all_reduce\":[\"pieces\",\"chain\",\"auto\",\"ring\"],\"all_gather\":"
         "[\"pieces\",\"chain\",\"auto\",\"ring\"],\"reduce_scatter\":[\"pieces\",\"chain\",\"auto\",\"ring\"],"
         "\"default\":\"pieces; the pair plan on a cabled pair; the cycle plan on a ring that closes over "
         "cables\"},"
         "\"transports\":[\"verbs\",\"emulation\"],\"kernels\":\"ahead-of-time CUDA C++ "
         "(sm_120, sm_121): transport, fold, link and point-to-point packs\",\"bootstrap\":"
         "\"tcp (loopback or SIRCL_BOOTSTRAP_ADDR/IFNAME)\",\"world\":\"1-8\"}";
}
ncclResult_t ncclGetVersion(int *version) {
  CHECK_PROCESS();
  if (!version) return fail(ncclInvalidArgument, "version output is NULL");
  const char *value = sccl_env("LIBSIRCL_NCCL_API_VERSION");
  long code = 22705;
  if (value) {
    char *end;
    errno = 0;
    code = strtol(value, &end, 10);
    if (errno || end == value || *end || code <= 0 || code > INT_MAX)
      return fail(ncclInvalidArgument, "invalid LIBSIRCL_NCCL_API_VERSION");
  }
  *version = (int)code;
  return ncclSuccess;
}
const char *ncclGetErrorString(ncclResult_t result) {
  static const char *messages[] = {
    "no error", "unhandled CUDA error", "system error", "internal error",
    "invalid argument", "invalid usage", "remote error", "operation in progress", "timeout"
  };
  return result >= 0 && result < ncclNumResults ? messages[result] : "unknown error";
}
ncclResult_t ncclGetUniqueId(ncclUniqueId *id) {
  CHECK_PROCESS();
  if (!id) return fail(ncclInvalidArgument, "unique ID output is NULL");
  ncclResult_t result = (ncclResult_t)sccl_bootstrap_id((unsigned char *)id->internal);
  return result == ncclSuccess ? result : fail(result, sccl_bootstrap_error());
}
/* Validate handles against the registry before dereferencing them. */
static struct ncclComm *acquire(ncclComm_t handle) {
  if (!sccl_bootstrap_process_valid()) return NULL;
  pthread_mutex_lock(&registry_lock);
  struct ncclComm *comm;
  for (comm = registry; comm && comm != handle; comm = comm->next) {}
  if (comm) ++comm->refs;
  pthread_mutex_unlock(&registry_lock);
  return comm;
}
static void release(struct ncclComm *comm) {
  pthread_mutex_lock(&registry_lock);
  if (--comm->refs == 0) pthread_cond_broadcast(&registry_idle);
  pthread_mutex_unlock(&registry_lock);
}
const char *ncclGetLastError(ncclComm_t handle) {
  if (!sccl_bootstrap_process_valid()) return "fork after libsircl API use requires exec before further calls";
  struct ncclComm *comm = acquire(handle);
  if (comm) {
    int error = atomic_load(&comm->error);
    if (error == ncclSuccess && comm->engine) {
      /* As ncclCommGetAsyncError: an asynchronous failure the engine found and the communicator has not yet
       * recorded becomes its terminal error, with its description. */
      char message[512];
      ncclResult_t failure = sccl_engine_async_error(comm->engine, message, sizeof message);
      if (failure != ncclSuccess && publish_error(comm, failure, message)) atomic_store(&comm->state, FAILED);
      error = atomic_load(&comm->error);
    }
    if (error != ncclSuccess && error != ncclInProgress) read_error(comm, last_error, sizeof(last_error));
    release(comm);
  }
  return last_error[0] ? last_error : "no error";
}
static void *initialize(void *arg) {
  struct ncclComm *comm = arg;
  int result = sccl_bootstrap_join_cancel(comm->id, comm->nranks, comm->rank, &comm->bootstrap, &comm->cancelled);
  if (result)
    snprintf(comm->error_message, sizeof(comm->error_message), "rank %d: %s", comm->rank, sccl_bootstrap_error());
  if (!result && !comm->bootstrap_only) {
    result = sccl_engine_create(comm->bootstrap, comm->nranks, comm->rank, comm->position, comm->ctx,
                                &comm->cancelled, &comm->engine, comm->error_message, sizeof(comm->error_message));
    if (!result) comm->device = sccl_engine_device(comm->engine);
  }
  if (result && comm->bootstrap) {
    /* A failed communicator keeps no bootstrap connection: it would hold a socket, and on the root's process
     * a broker thread and one of the 64 root slots, until the caller destroys the handle. */
    sccl_bootstrap_close(comm->bootstrap);
    comm->bootstrap = NULL;
  }
  /* The result first (both stores sequentially consistent): a reader that sees READY or FAILED also sees
   * the result that goes with it. */
  atomic_store(&comm->error, result);
  atomic_store(&comm->state, result == 0 ? READY : FAILED);
  return NULL;
}
static ncclResult_t start(struct ncclComm *comm) {
  if (pthread_create(&comm->worker, NULL, initialize, comm)) {
    atomic_store(&comm->state, FAILED);
    snprintf(comm->error_message, sizeof(comm->error_message), "cannot start bootstrap worker");
    atomic_store(&comm->error, ncclSystemError);
    return group_fail(ncclSystemError, "cannot start bootstrap worker");
  }
  comm->worker_started = 1;
  return ncclSuccess;
}
/* libsircl honors only `blocking` of ncclConfig_t. Under NCCL_DEBUG (WARN, INFO or TRACE) the first config
 * of the process that sets another field (an int not NCCL_CONFIG_UNDEF_INT, a name not NULL) within its
 * `size` writes one stderr line naming that field. */
static void log_ignored_config(const ncclConfig_t *config, size_t size) {
  static atomic_int logged;
  if (!debug_errors() || atomic_load(&logged)) return;
  static const struct { const char *name; size_t offset; int pointer; } fields[] = {
#define INT_FIELD(f) {#f, offsetof(ncclConfig_t, f), 0}
#define NAME_FIELD(f) {#f, offsetof(ncclConfig_t, f), 1}
      INT_FIELD(cgaClusterSize), INT_FIELD(minCTAs), INT_FIELD(maxCTAs), NAME_FIELD(netName),
      INT_FIELD(splitShare), INT_FIELD(trafficClass), NAME_FIELD(commName), INT_FIELD(collnetEnable),
      INT_FIELD(CTAPolicy), INT_FIELD(shrinkShare), INT_FIELD(nvlsCTAs), INT_FIELD(nChannelsPerNetPeer),
      INT_FIELD(nvlinkCentricSched), INT_FIELD(graphUsageMode), INT_FIELD(numRmaCtx), INT_FIELD(maxP2pPeers),
      INT_FIELD(graphStreamOrdering), INT_FIELD(launchOrderImplicit), INT_FIELD(numRmaSig),
      INT_FIELD(rmaEagerInit), INT_FIELD(hostCftMode), INT_FIELD(nvlsHostMode),
#undef INT_FIELD
#undef NAME_FIELD
  };
  for (size_t i = 0; i < sizeof fields / sizeof fields[0]; ++i) {
    size_t width = fields[i].pointer ? sizeof(const char *) : sizeof(int);
    if (fields[i].offset + width > size) continue;
    int set;
    if (fields[i].pointer) {
      const char *name;
      memcpy(&name, (const char *)config + fields[i].offset, sizeof name);
      set = name != NULL;
    } else {
      int value;
      memcpy(&value, (const char *)config + fields[i].offset, sizeof value);
      set = value != NCCL_CONFIG_UNDEF_INT;
    }
    if (set && !atomic_exchange(&logged, 1)) {
      fprintf(stderr, "libsircl: ncclConfig_t.%s is set and ignored: libsircl honors only blocking\n",
              fields[i].name);
      return;
    }
  }
}
/* The blocking mode of a new communicator: the config's, or `inherited` when the config is NULL or leaves the
 * field undefined (1 for ncclCommInitRank*, the parent's for ncclCommSplit). */
static ncclResult_t config_blocking(const ncclConfig_t *config, int inherited, int *blocking) {
  *blocking = inherited;
  if (!config) return ncclSuccess;
  size_t size;
  memcpy(&size, config, sizeof(size));
  /* Read only the known prefix, including for older 72-byte configurations. */
  if (size < offsetof(ncclConfig_t, blocking) + sizeof(int) || size > 4096)
    return fail(ncclInvalidArgument, "config size does not contain the ABI prefix");
  unsigned magic, version;
  memcpy(&magic, (const char *)config + offsetof(ncclConfig_t, magic), sizeof(magic));
  memcpy(&version, (const char *)config + offsetof(ncclConfig_t, version), sizeof(version));
  if (magic != NCCL_API_MAGIC || version < 21400)
    return fail(ncclInvalidArgument, "config magic or version is invalid");
  memcpy(blocking, (const char *)config + offsetof(ncclConfig_t, blocking), sizeof(*blocking));
  log_ignored_config(config, size);
  if (*blocking == NCCL_CONFIG_UNDEF_INT) *blocking = inherited;
  if (*blocking != 0 && *blocking != 1)
    return fail(ncclInvalidArgument, "config blocking must be 0, 1, or UNDEF");
  return ncclSuccess;
}
/* LIBSIRCL_POSITION, or -1 when unset (the position is then the rank in the communicator). */
static int env_position(int *out) {
  const char *text = sccl_env("LIBSIRCL_POSITION");
  *out = -1;
  if (!text || !*text) return 0;
  char *end;
  errno = 0;
  long value = strtol(text, &end, 10);
  if (errno || *end || value < 0 || value > 63) return -1;
  *out = (int)value;
  return 0;
}
static ncclResult_t init_rank(ncclComm_t *out, int nranks, ncclUniqueId id, int rank, ncclConfig_t *config,
                              int position, int inherited_blocking);
ncclResult_t ncclCommInitRankConfig(ncclComm_t *out, int nranks, ncclUniqueId id, int rank, ncclConfig_t *config) {
  CHECK_PROCESS();
  int position;
  if (env_position(&position)) return creation_failed(ncclInvalidArgument, "LIBSIRCL_POSITION must be an integer 0-63");
  return init_rank(out, nranks, id, rank, config, position < 0 ? rank : position, 1);
}
/* Under NCCL_DEBUG (VERSION, WARN, INFO or TRACE), the first communicator creation of a process writes one
 * stderr line naming libsircl and the NCCL API level ncclGetVersion reports, so that framework logs
 * which print an NCCL version can be traced to libsircl. */
static void identify_once(void) {
  static atomic_int done;
  const char *debug = sccl_env("NCCL_DEBUG");
  if (!debug || (strcasecmp(debug, "VERSION") && strcasecmp(debug, "WARN") && strcasecmp(debug, "INFO") &&
                 strcasecmp(debug, "TRACE")))
    return;
  if (atomic_exchange(&done, 1)) return;
  int level = 0;
  if (ncclGetVersion(&level) != ncclSuccess) level = 0;
  fprintf(stderr, "libsircl %s (SIRCL's NCCL-compatible C API; not NVIDIA NCCL), NCCL API level %d\n",
          LIBSIRCL_VERSION, level);
}

static ncclResult_t init_rank(ncclComm_t *out, int nranks, ncclUniqueId id, int rank, ncclConfig_t *config,
                              int position, int inherited_blocking) {
  identify_once();
  if (!out) return creation_failed(ncclInvalidArgument, "communicator output is NULL");
  *out = NULL;
  if (nranks < 1 || nranks > 8 || rank < 0 || rank >= nranks)
    return creation_failed(ncclInvalidArgument, "bootstrap supports 1 to 8 ranks with valid rank numbers");
  int blocking;
  ncclResult_t result = config_blocking(config, inherited_blocking, &blocking);
  if (result != ncclSuccess) {
    char reason[sizeof last_error];
    snprintf(reason, sizeof reason, "%s", last_error);
    return creation_failed(result, reason);
  }
  const char *optin = sccl_env("LIBSIRCL_BOOTSTRAP_ONLY");
  int bootstrap_only = optin && !strcmp(optin, "1");
  sccl_CUcontext ctx = NULL;
  if (!bootstrap_only) {
    /* The creating thread's context, else the current device's primary context (sccl_engine_device_context). */
    ctx = sccl_engine_current_context();
    char why[512];
    if (!ctx && !(ctx = sccl_engine_device_context(why, sizeof why)))
      return creation_failed(ncclInvalidUsage, why);
  }
  if (group_depth && pending_count == 64)
    return creation_failed(ncclInvalidUsage, "group exceeds 64 pending initializations");
  struct ncclComm *comm = calloc(1, sizeof(*comm));
  if (!comm) return creation_failed(ncclSystemError, "communicator allocation failed");
  pthread_mutex_init(&comm->error_lock, NULL);
  pthread_mutex_init(&comm->close_lock, NULL);
  pthread_mutex_init(&comm->reg_lock, NULL);
  comm->nranks = nranks; comm->rank = rank; comm->blocking = blocking;
  comm->bootstrap_only = bootstrap_only; comm->ctx = ctx; comm->position = position;
  memcpy(comm->id, id.internal, 128);
  atomic_init(&comm->state, INIT);
  atomic_init(&comm->error, ncclInProgress);
  atomic_init(&comm->grouped, group_depth != 0);
  atomic_init(&comm->cancelled, 0);
  pthread_mutex_lock(&registry_lock);
  static uint64_t serials;
  comm->serial = ++serials;
  comm->next = registry; registry = comm;
  pthread_mutex_unlock(&registry_lock);
  if (group_depth) {
    *out = comm;
    pending[pending_count++] = comm;
    return ncclSuccess;
  }
  result = start(comm);
  if (result != ncclSuccess) { *out = comm; return creation_failed(result, "cannot start bootstrap worker"); }
  if (!blocking) { *out = comm; return ncclInProgress; }
  pthread_join(comm->worker, NULL);
  comm->worker_started = 0;
  *out = comm;
  result = (ncclResult_t)atomic_load(&comm->error);
  if (result != ncclSuccess) {
    char message[1200];
    snprintf(message, sizeof message, "communicator initialization failed: %s", comm->error_message);
    return creation_failed(result, message);
  }
  return result;
}
ncclResult_t ncclCommInitRank(ncclComm_t *out, int nranks, ncclUniqueId id, int rank) {
  return ncclCommInitRankConfig(out, nranks, id, rank, NULL);
}

/* The result of a split whose all-gather failed, as the engine's setup exchanges report theirs: a peer that
 * did not arrive in time or a lost broker is ncclRemoteError; a cancellation (abort) ncclInvalidUsage; an
 * invalid setting ncclInvalidArgument; a local socket or allocation failure ncclSystemError. */
static ncclResult_t split_exchange_result(int bootstrap_result) {
  switch (bootstrap_result) {
    case ncclInvalidUsage: return ncclInvalidUsage;
    case ncclInvalidArgument: return ncclInvalidArgument;
    case ncclSystemError: return ncclSystemError;
    default: return ncclRemoteError;
  }
}
/* A failed split: its reason is recorded before the parent's reference is dropped, so that a library unload
 * waiting for the reference finds the call already past its library work. */
static ncclResult_t split_failed(struct ncclComm *parent, ncclResult_t result, const char *message) {
  creation_failed(result, message);
  release(parent);
  return result;
}
/* ncclCommSplit: two rounds over the parent's bootstrap. Round 1 gathers every rank's (color, key); the
 * ranks of one color form a communicator ordered by key, then parent rank. Round 2 gathers the unique id
 * each new rank 0 created; every member then joins its communicator with that id, keeping the parent's
 * route-map position. A rank passing NCCL_SPLIT_NOCOLOR takes part in both rounds and gets NULL. */
ncclResult_t ncclCommSplit(ncclComm_t handle, int color, int key, ncclComm_t *newcomm, ncclConfig_t *config) {
  CHECK_PROCESS();
  if (!newcomm) return creation_failed(ncclInvalidArgument, "ncclCommSplit: newcomm is NULL");
  *newcomm = NULL;
  if (color < NCCL_SPLIT_NOCOLOR)
    return creation_failed(ncclInvalidArgument, "ncclCommSplit: color must be >= 0 or NOCOLOR");
  struct ncclComm *parent = acquire(handle);
  if (!parent) return creation_failed(ncclInvalidArgument, "ncclCommSplit: unknown communicator handle");
  if (atomic_load(&parent->state) != READY || !parent->bootstrap) {
    release(parent);
    return creation_failed(ncclInvalidUsage, "ncclCommSplit: the parent communicator is not ready");
  }
  int32_t mine[2] = {color, key};
  void *all = NULL;
  unsigned lengths[64];
  int gathered = sccl_bootstrap_allgather(parent->bootstrap, mine, sizeof mine, &all, lengths, &parent->cancelled);
  if (gathered) {
    char message[700];
    snprintf(message, sizeof message, "ncclCommSplit: exchanging colors: %s", sccl_bootstrap_error());
    return split_failed(parent, split_exchange_result(gathered), message);
  }
  for (int r = 0; r < parent->nranks; ++r) {
    if (lengths[r] != sizeof mine) {
      free(all);
      return split_failed(parent, ncclRemoteError, "ncclCommSplit: invalid color record length");
    }
  }
  const int32_t *records = all;
  int members[64], count = 0, rank = -1;
  for (int r = 0; r < parent->nranks; ++r)
    if (color != NCCL_SPLIT_NOCOLOR && records[2 * r] == color) members[count++] = r;
  /* Order by key, then parent rank (insertion sort of at most eight ranks). */
  for (int i = 1; i < count; ++i)
    for (int j = i; j > 0; --j) {
      int a = members[j - 1], b = members[j];
      if (records[2 * a + 1] < records[2 * b + 1] || (records[2 * a + 1] == records[2 * b + 1] && a < b)) break;
      members[j - 1] = b;
      members[j] = a;
    }
  for (int i = 0; i < count; ++i)
    if (members[i] == parent->rank) rank = i;
  free(all);
  /* Every rank takes part in round 2, including a leader whose unique id could not be created: it sends a
   * failure record instead (no id magic; bytes 8-11 its result, big-endian), so its members fail with the
   * same result at once and every rank's bootstrap stays in step. */
  ncclUniqueId id;
  memset(&id, 0, sizeof id);
  ncclResult_t result = ncclSuccess;
  char reason[512] = {0};
  if (rank == 0) {
    result = ncclGetUniqueId(&id);
    if (result != ncclSuccess) {
      snprintf(reason, sizeof reason, "%s", last_error);
      memset(&id, 0, sizeof id);
      id.internal[8] = (unsigned char)((unsigned)result >> 24); id.internal[9] = (unsigned char)((unsigned)result >> 16);
      id.internal[10] = (unsigned char)((unsigned)result >> 8); id.internal[11] = (unsigned char)result;
    }
  }
  gathered = sccl_bootstrap_allgather(parent->bootstrap, id.internal, sizeof id.internal, &all, lengths,
                                      &parent->cancelled);
  if (gathered) {
    char message[700];
    snprintf(message, sizeof message, "ncclCommSplit: exchanging unique ids: %s", sccl_bootstrap_error());
    return split_failed(parent, split_exchange_result(gathered), message);
  }
  for (int r = 0; r < parent->nranks; ++r) {
    if (lengths[r] != sizeof id.internal) {
      free(all);
      return split_failed(parent, ncclRemoteError, "ncclCommSplit: invalid unique-id record length");
    }
  }
  if (rank >= 0) memcpy(id.internal, (const unsigned char *)all + 128 * (size_t)members[0], 128);
  free(all);
  if (rank > 0 && id.internal[0] == 0) {
    unsigned code = (unsigned)id.internal[8] << 24 | (unsigned)id.internal[9] << 16 | (unsigned)id.internal[10] << 8 |
                    id.internal[11];
    result = code > ncclSuccess && code < ncclNumResults && code != ncclInProgress ? (ncclResult_t)code : ncclRemoteError;
    snprintf(reason, sizeof reason, "the split leader (parent rank %d) could not create the unique id (%s)",
             members[0], ncclGetErrorString(result));
  }
  if (result != ncclSuccess) {
    char message[700];
    snprintf(message, sizeof message, "ncclCommSplit: %s", reason);
    return split_failed(parent, result, message);
  }
  int position = parent->position, blocking = parent->blocking;
  release(parent);
  if (rank < 0) return ncclSuccess;
  return init_rank(newcomm, count, id, rank, config, position, blocking);
}
static void release(struct ncclComm *comm);
static ncclResult_t collective_ready(struct ncclComm *comm, const char *what, ncclDataType_t datatype,
                                     ncclRedOp_t op, char *message, size_t len);

/* Carry out (`run` set) or drop the queued point-to-point calls: per communicator, in the order of their
 * first call, all of that communicator's calls in issue order. A queued call holds no reference on its
 * communicator, so ncclCommAbort or ncclCommDestroy in another thread never waits for this thread's group;
 * the calls of a communicator destroyed before ncclGroupEnd fail with ncclInvalidUsage. */
static ncclResult_t flush_p2p(int run) {
  ncclResult_t result = ncclSuccess;
  char message[512] = {0};
  sccl_p2p_op *ops = run && p2p_count ? malloc(sizeof(*ops) * p2p_count) : NULL;
  if (run && p2p_count && !ops) {
    result = ncclSystemError;
    snprintf(message, sizeof message, "ncclGroupEnd: out of memory for %u point-to-point calls", p2p_count);
  }
  for (unsigned i = 0; i < p2p_count; ++i) {
    struct ncclComm *queued = p2p_queue[i].comm;
    if (!queued) continue;
    uint64_t serial = p2p_queue[i].serial;
    unsigned n = 0;
    for (unsigned j = i; j < p2p_count; ++j)
      if (p2p_queue[j].comm == queued && p2p_queue[j].serial == serial) {
        if (ops) ops[n++] = p2p_queue[j].op;
        p2p_queue[j].comm = NULL;
      }
    if (!ops || result != ncclSuccess) continue;
    struct ncclComm *comm = acquire(queued);
    if (!comm || comm->serial != serial) {
      if (comm) release(comm);
      result = ncclInvalidUsage;
      snprintf(message, sizeof message, "ncclGroupEnd: the communicator of %u queued point-to-point calls was "
               "destroyed or aborted before ncclGroupEnd", n);
      continue;
    }
    ncclResult_t r = collective_ready(comm, "ncclGroupEnd", ncclUint8, ncclSum, message, sizeof message);
    if (r == ncclSuccess) r = sccl_engine_p2p(comm->engine, ops, n, message, sizeof message);
    if (r != ncclSuccess) result = r;
    release(comm);
  }
  free(ops);
  p2p_count = 0;
  return result == ncclSuccess ? result : fail(result, message);
}

static ncclResult_t point_to_point(const char *what, int send, const void *buff, size_t count,
                                   ncclDataType_t datatype, int peer, ncclComm_t handle, cudaStream_t stream) {
  CHECK_PROCESS();
  struct ncclComm *comm = acquire(handle);
  char message[512] = {0};
  if (!comm) {
    snprintf(message, sizeof message, "%s: unknown communicator handle", what);
    return refuse(ncclInvalidArgument, message);
  }
  ncclResult_t result = collective_ready(comm, what, datatype, ncclSum, message, sizeof message);
  if (result == ncclSuccess && (peer < 0 || peer >= comm->nranks)) {
    snprintf(message, sizeof message, "%s: peer %d is outside 0-%d", what, peer, comm->nranks - 1);
    result = ncclInvalidArgument;
  }
  size_t item = sccl_engine_type_size(datatype);
  if (result == ncclSuccess && item && count > SIZE_MAX / item) {
    snprintf(message, sizeof message, "%s: count overflows", what);
    result = ncclInvalidArgument;
  }
  if (result == ncclSuccess && count && !buff) {
    snprintf(message, sizeof message, "%s: NULL buffer", what);
    result = ncclInvalidArgument;
  }
  if (result != ncclSuccess) {
    release(comm);
    return refuse(result, message);
  }
  sccl_p2p_op op = {send, peer, buff, count * item, stream};
  if (group_depth) {
    /* The group rules the engine applies at ncclGroupEnd, refused at the call that breaks them: the calls of
     * one group on one communicator use one stream, and there are at most MAX_GROUP_P2P of them. */
    enum { MAX_GROUP_P2P = 1024 };
    unsigned same = 0;
    const queued_p2p *first = NULL;
    for (unsigned i = 0; i < p2p_count; ++i)
      if (p2p_queue[i].comm == comm && p2p_queue[i].serial == comm->serial) {
        if (!first) first = &p2p_queue[i];
        ++same;
      }
    if (first && first->op.stream != op.stream) {
      release(comm);
      snprintf(message, sizeof message, "%s: the point-to-point calls of one group on one communicator must use "
               "one stream", what);
      return refuse(ncclInvalidUsage, message);
    }
    if (same >= MAX_GROUP_P2P) {
      release(comm);
      snprintf(message, sizeof message, "%s: a group carries at most %d point-to-point calls on one communicator",
               what, MAX_GROUP_P2P);
      return refuse(ncclInvalidUsage, message);
    }
    if (p2p_count == p2p_capacity) {
      unsigned capacity = p2p_capacity ? 2 * p2p_capacity : 64;
      queued_p2p *grown = realloc(p2p_queue, sizeof(*grown) * capacity);
      if (!grown) {
        release(comm);
        return refuse(ncclSystemError, "out of memory queueing a point-to-point call");
      }
      p2p_queue = grown;
      p2p_capacity = capacity;
    }
    p2p_queue[p2p_count].comm = comm;
    p2p_queue[p2p_count].serial = comm->serial;
    p2p_queue[p2p_count].op = op;
    ++p2p_count;
    release(comm);
    return ncclSuccess;
  }
  result = sccl_engine_p2p(comm->engine, &op, 1, message, sizeof message);
  release(comm);
  return result == ncclSuccess ? result : refuse(result, message);
}

ncclResult_t ncclSend(const void *sendbuff, size_t count, ncclDataType_t datatype, int peer, ncclComm_t comm,
                      cudaStream_t stream) {
  return point_to_point("ncclSend", 1, sendbuff, count, datatype, peer, comm, stream);
}

ncclResult_t ncclRecv(void *recvbuff, size_t count, ncclDataType_t datatype, int peer, ncclComm_t comm,
                      cudaStream_t stream) {
  return point_to_point("ncclRecv", 0, recvbuff, count, datatype, peer, comm, stream);
}

ncclResult_t ncclGroupStart(void) {
  CHECK_PROCESS();
  if (group_depth == 256) return group_fail(ncclInvalidUsage, "group nesting exceeds 256");
  if (group_depth++ == 0) { group_error = ncclSuccess; group_reason[0] = 0; pending_count = 0; }
  group_thread_watch();
  return ncclSuccess;
}
ncclResult_t ncclGroupEnd(void) {
  CHECK_PROCESS();
  if (!group_depth) return fail(ncclInvalidUsage, "GroupEnd without GroupStart");
  if (--group_depth) return ncclSuccess;
  ncclResult_t result = group_error;
  /* The reason the group failed: the first failing call's text, else the first initialization's. */
  char reason[sizeof group_reason + 64];
  snprintf(reason, sizeof reason, "%s", group_reason);
  for (unsigned i = 0; i < pending_count; ++i) {
    if (result != ncclSuccess) {
      snprintf(pending[i]->error_message, sizeof(pending[i]->error_message), "group initialization rejected: %s",
               reason);
      atomic_store(&pending[i]->error, result);
      atomic_store(&pending[i]->state, FAILED);
    } else {
      ncclResult_t r = start(pending[i]);
      if (r != ncclSuccess) result = r;
    }
  }
  if (result != ncclSuccess) {
    for (unsigned i = 0; i < pending_count; ++i)
      if (pending[i]->worker_started) atomic_store(&pending[i]->cancelled, 1);
  }
  for (unsigned i = 0; i < pending_count; ++i) {
    struct ncclComm *comm = pending[i];
    if (comm->blocking && comm->worker_started) {
      pthread_join(comm->worker, NULL); comm->worker_started = 0;
      ncclResult_t r = (ncclResult_t)atomic_load(&comm->error);
      if (r != ncclSuccess && !atomic_load(&comm->cancelled)) {
        /* A group-deferred creation that failed reports its reason as an ungrouped one does. */
        char message[1200];
        snprintf(message, sizeof message, "communicator initialization failed: %s", comm->error_message);
        creation_failed(r, message);
        if (!reason[0]) snprintf(reason, sizeof reason, "%s", message);
      }
      if ((result == ncclSuccess || result == ncclInProgress) && r != ncclSuccess) result = r;
    } else if (!comm->blocking && result == ncclSuccess) result = ncclInProgress;
    atomic_store(&comm->grouped, 0);
  }
  pending_count = 0;
  if (result != ncclSuccess && result != ncclInProgress) {
    flush_p2p(0);
    char text[sizeof reason + 64];
    snprintf(text, sizeof text, "group initialization failed%s%s", reason[0] ? ": " : "", reason);
    return fail(result, text);
  }
  ncclResult_t sent = flush_p2p(1);
  return sent != ncclSuccess ? sent : result;
}
ncclResult_t ncclCommInitAll(ncclComm_t *out, int ndev, const int *devlist) {
  CHECK_PROCESS();
  if (!out || ndev < 1 || ndev > 8)
    return group_fail(ncclInvalidArgument, "InitAll requires 1 to 8 output handles");
  for (int i = 0; i < ndev; ++i) out[i] = NULL;
  for (int i = 0; i < ndev; ++i) if (devlist && devlist[i] < 0)
    return group_fail(ncclInvalidArgument, "negative device number");
  const char *only = sccl_env("LIBSIRCL_BOOTSTRAP_ONLY");
  if (!only || strcmp(only, "1")) {
    int device = devlist ? devlist[0] : 0;
    for (int i = 1; i < ndev; ++i)
      if ((devlist ? devlist[i] : i) != device)
        return creation_failed(ncclInvalidUsage, "InitAll with distinct devices is unsupported; initialize each rank on its device");
    char why[512];
    sccl_CUcontext ctx = sccl_engine_current_context();
    if (!ctx) ctx = sccl_engine_device_context(why, sizeof why);
    if (!ctx) return creation_failed(ncclInvalidUsage, why);
    const sccl_cuda *driver = sccl_cuda_get();
    sccl_CUdevice current = -1;
    if (!driver || driver->CtxGetDevice(&current) != SCCL_CUDA_SUCCESS || current != device)
      return creation_failed(ncclInvalidUsage, "InitAll requires the requested device's context to be current");
  }
  ncclUniqueId id;
  ncclResult_t result = ncclGetUniqueId(&id);
  if (result != ncclSuccess) return result;
  int nested = group_depth != 0;
  result = ncclGroupStart();
  if (result != ncclSuccess) return result;
  for (int i = 0; i < ndev; ++i) {
    result = ncclCommInitRank(&out[i], ndev, id, i);
    if (result != ncclSuccess) break;
    out[i]->device = devlist ? devlist[i] : i;
  }
  ncclResult_t end = ncclGroupEnd();
  if (result == ncclSuccess) result = end;
  /* A failed InitAll leaves no handle: every communicator it created is aborted and its output cleared.
   * Inside the caller's own group the handles belong to that group until its ncclGroupEnd, which reports
   * their failure. */
  if (result != ncclSuccess && result != ncclInProgress && !nested) {
    char reason[sizeof last_error];
    snprintf(reason, sizeof reason, "%s", last_error);
    for (int i = 0; i < ndev; ++i) {
      if (out[i]) ncclCommAbort(out[i]);
      out[i] = NULL;
    }
    snprintf(last_error, sizeof last_error, "%s", reason);
  }
  return result;
}
static ncclResult_t query(ncclComm_t handle, int *out, int field) {
  CHECK_PROCESS();
  if (!out) return fail(ncclInvalidArgument, "query output is NULL");
  struct ncclComm *comm = acquire(handle);
  if (!comm) return fail(ncclInvalidArgument, "unknown communicator handle");
  ncclResult_t result = (ncclResult_t)atomic_load(&comm->error);
  if (result == ncclSuccess) *out = field == 0 ? comm->nranks : field == 1 ? comm->rank : comm->device;
  /* A failed communicator's result comes with its text, so ncclGetLastError(NULL) says why. */
  char text[sizeof comm->error_message] = {0};
  if (result != ncclSuccess && result != ncclInProgress) read_error(comm, text, sizeof text);
  release(comm);
  return text[0] ? fail(result, text) : result;
}
ncclResult_t ncclCommCount(ncclComm_t comm, int *out) { return query(comm, out, 0); }

/* Device memory for buffers (nccl-tests allocates its buffers this way): cuMemAlloc in the current context. */
ncclResult_t ncclMemAlloc(void **ptr, size_t size) {
  CHECK_PROCESS();
  if (!ptr) return fail(ncclInvalidArgument, "ncclMemAlloc: pointer output is NULL");
  char message[256] = {0};
  ncclResult_t result = sccl_engine_mem_alloc(ptr, size, message, sizeof message);
  return result == ncclSuccess ? result : fail(result, message);
}
ncclResult_t ncclMemFree(void *ptr) {
  CHECK_PROCESS();
  char message[256] = {0};
  ncclResult_t result = sccl_engine_mem_free(ptr, message, sizeof message);
  return result == ncclSuccess ? result : fail(result, message);
}

/* Per-communicator buffer/window registration and custom reduction op tables. Every registration returns an
 * opaque heap handle validated against the communicator's own table; invalid, foreign, NULL, or already-
 * deregistered handles return ncclInvalidArgument, and any entries remaining at communicator destruction or
 * library unload are freed cleanly. */
static void free_comm_tables(struct ncclComm *comm) {
  pthread_mutex_lock(&comm->reg_lock);
  sccl_reg_entry *reg = comm->regs;
  comm->regs = NULL;
  sccl_redop_entry *op = comm->redops;
  comm->redops = NULL;
  pthread_mutex_unlock(&comm->reg_lock);
  while (reg) {
    sccl_reg_entry *next = reg->next;
    free(reg);
    reg = next;
  }
  while (op) {
    sccl_redop_entry *next = op->next;
    free(op);
    op = next;
  }
}

static ncclResult_t check_ready_for_api(struct ncclComm *comm, const char *what, char *message, size_t len) {
  ncclResult_t result = (ncclResult_t)atomic_load(&comm->error);
  if (result != ncclSuccess) {
    char text[sizeof comm->error_message] = "initialization in progress";
    if (result != ncclInProgress) read_error(comm, text, sizeof text);
    snprintf(message, len, "%s: communicator is not ready: %s", what, text);
    return result == ncclInProgress ? ncclInvalidUsage : result;
  }
  int state = atomic_load(&comm->state);
  if (state == SUSPENDED) {
    snprintf(message, len, "%s: communicator is suspended; call ncclCommResume first", what);
    return ncclInvalidUsage;
  }
  if (state != READY) {
    snprintf(message, len, "%s: communicator is finalized or revoked", what);
    return ncclInvalidUsage;
  }
  return ncclSuccess;
}

static ncclResult_t register_buffer(ncclComm_t handle_comm, void *buff, size_t size, int flags, int is_window,
                                    void **out_handle, const char *what) {
  CHECK_PROCESS();
  if (!out_handle) {
    char message[128];
    snprintf(message, sizeof message, "%s: handle output is NULL", what);
    return fail(ncclInvalidArgument, message);
  }
  *out_handle = NULL;
  struct ncclComm *comm = acquire(handle_comm);
  if (!comm) {
    char message[128];
    snprintf(message, sizeof message, "%s: unknown communicator handle", what);
    return fail(ncclInvalidArgument, message);
  }
  char message[512] = {0};
  ncclResult_t result = check_ready_for_api(comm, what, message, sizeof message);
  if (result == ncclSuccess && !buff) {
    snprintf(message, sizeof message, "%s: buffer is NULL", what);
    result = ncclInvalidArgument;
  }
  if (result == ncclSuccess && size == 0) {
    snprintf(message, sizeof message, "%s: size must be positive", what);
    result = ncclInvalidArgument;
  }
  if (result == ncclSuccess && is_window) {
    int valid = NCCL_WIN_COLL_SYMMETRIC | NCCL_WIN_STRICT_ORDERING | NCCL_WIN_GIN_ONLY | NCCL_WIN_CFT_COUNTED;
    if (flags & ~valid) {
      snprintf(message, sizeof message, "%s: unsupported window flags 0x%x", what, (unsigned)flags);
      result = ncclInvalidArgument;
    }
  }
  if (result != ncclSuccess) {
    release(comm);
    return fail(result, message);
  }
  sccl_reg_entry *entry = calloc(1, sizeof(*entry));
  if (!entry) {
    release(comm);
    snprintf(message, sizeof message, "%s: out of memory", what);
    return fail(ncclSystemError, message);
  }
  entry->buff = buff;
  entry->size = size;
  entry->flags = flags;
  entry->is_window = is_window;
  pthread_mutex_lock(&comm->reg_lock);
  entry->next = comm->regs;
  comm->regs = entry;
  pthread_mutex_unlock(&comm->reg_lock);
  *out_handle = entry;
  release(comm);
  return ncclSuccess;
}

static ncclResult_t deregister_buffer(ncclComm_t handle_comm, void *handle, int is_window, const char *what) {
  CHECK_PROCESS();
  struct ncclComm *comm = acquire(handle_comm);
  if (!comm) {
    char message[128];
    snprintf(message, sizeof message, "%s: unknown communicator handle", what);
    return fail(ncclInvalidArgument, message);
  }
  if (!handle) {
    release(comm);
    char message[128];
    snprintf(message, sizeof message, "%s: handle is NULL", what);
    return fail(ncclInvalidArgument, message);
  }
  if (atomic_load(&comm->state) == INIT) {
    release(comm);
    char message[128];
    snprintf(message, sizeof message, "%s: communicator initialization is still in progress", what);
    return fail(ncclInvalidUsage, message);
  }
  sccl_reg_entry *found = NULL;
  pthread_mutex_lock(&comm->reg_lock);
  for (sccl_reg_entry **link = &comm->regs; *link; link = &(*link)->next) {
    if (*link == (sccl_reg_entry *)handle && (*link)->is_window == is_window) {
      found = *link;
      *link = found->next;
      break;
    }
  }
  pthread_mutex_unlock(&comm->reg_lock);
  release(comm);
  if (!found) {
    char message[160];
    snprintf(message, sizeof message, "%s: unknown, foreign, or already-deregistered handle", what);
    return fail(ncclInvalidArgument, message);
  }
  free(found);
  return ncclSuccess;
}

ncclResult_t ncclCommRegister(const ncclComm_t comm, void *buff, size_t size, void **handle) {
  return register_buffer((ncclComm_t)comm, buff, size, 0, 0, handle, "ncclCommRegister");
}
ncclResult_t ncclCommDeregister(const ncclComm_t comm, void *handle) {
  return deregister_buffer((ncclComm_t)comm, handle, 0, "ncclCommDeregister");
}
ncclResult_t ncclCommWindowRegister(ncclComm_t comm, void *buff, size_t size, ncclWindow_t *win, int winFlags) {
  void *raw = NULL;
  ncclResult_t result = register_buffer(comm, buff, size, winFlags, 1, win ? &raw : NULL, "ncclCommWindowRegister");
  if (win) *win = (ncclWindow_t)raw;
  return result;
}
ncclResult_t ncclCommWindowDeregister(ncclComm_t comm, ncclWindow_t win) {
  return deregister_buffer(comm, (void *)win, 1, "ncclCommWindowDeregister");
}
ncclResult_t ncclWinGetUserPtr(ncclComm_t handle_comm, ncclWindow_t win, void **outUserPtr) {
  CHECK_PROCESS();
  if (!outUserPtr) return fail(ncclInvalidArgument, "ncclWinGetUserPtr: pointer output is NULL");
  *outUserPtr = NULL;
  struct ncclComm *comm = acquire(handle_comm);
  if (!comm) return fail(ncclInvalidArgument, "ncclWinGetUserPtr: unknown communicator handle");
  if (!win) {
    release(comm);
    return fail(ncclInvalidArgument, "ncclWinGetUserPtr: window handle is NULL");
  }
  void *ptr = NULL;
  int found = 0;
  pthread_mutex_lock(&comm->reg_lock);
  for (sccl_reg_entry *entry = comm->regs; entry; entry = entry->next) {
    if (entry == (sccl_reg_entry *)win && entry->is_window) {
      ptr = entry->buff;
      found = 1;
      break;
    }
  }
  pthread_mutex_unlock(&comm->reg_lock);
  release(comm);
  if (!found) return fail(ncclInvalidArgument, "ncclWinGetUserPtr: unknown or deregistered window handle");
  *outUserPtr = ptr;
  return ncclSuccess;
}

ncclResult_t ncclRedOpCreatePreMulSum(ncclRedOp_t *op, void *scalar, ncclDataType_t datatype,
                                      ncclScalarResidence_t residence, ncclComm_t handle) {
  CHECK_PROCESS();
  if (op) *op = (ncclRedOp_t)ncclNumOps;
  if (!op) return fail(ncclInvalidArgument, "ncclRedOpCreatePreMulSum: op output is NULL");
  if (!scalar) return fail(ncclInvalidArgument, "ncclRedOpCreatePreMulSum: scalar pointer is NULL");
  size_t item = sccl_engine_type_size(datatype);
  if (!item) return fail(ncclInvalidArgument, "ncclRedOpCreatePreMulSum: invalid datatype");
  if (residence != ncclScalarDevice && residence != ncclScalarHostImmediate)
    return fail(ncclInvalidArgument, "ncclRedOpCreatePreMulSum: invalid scalar residence");
  struct ncclComm *comm = acquire(handle);
  if (!comm) return fail(ncclInvalidArgument, "ncclRedOpCreatePreMulSum: unknown communicator handle");
  char message[512] = {0};
  ncclResult_t result = check_ready_for_api(comm, "ncclRedOpCreatePreMulSum", message, sizeof message);
  if (result == ncclSuccess && comm->engine)
    result = sccl_engine_prepare_premul(comm->engine, message, sizeof message);
  if (result != ncclSuccess) {
    release(comm);
    return fail(result, message);
  }
  int id = atomic_fetch_add(&next_redop_id, 1);
  if (id < (int)ncclNumOps || id >= (int)ncclMaxRedOp) {
    release(comm);
    return fail(ncclSystemError, "ncclRedOpCreatePreMulSum: custom reduction op handle space exhausted");
  }
  sccl_redop_entry *entry = calloc(1, sizeof(*entry));
  if (!entry) {
    release(comm);
    return fail(ncclSystemError, "ncclRedOpCreatePreMulSum: out of memory");
  }
  entry->op = (ncclRedOp_t)id;
  entry->desc.datatype = datatype;
  entry->desc.is_device = (residence == ncclScalarDevice);
  if (residence == ncclScalarHostImmediate) {
    uint64_t bits = 0;
    memcpy(&bits, scalar, item);
    entry->desc.scalar_bits = bits;
  } else {
    entry->desc.scalar_ptr = (uint64_t)(uintptr_t)scalar;
  }
  pthread_mutex_lock(&comm->reg_lock);
  entry->next = comm->redops;
  comm->redops = entry;
  pthread_mutex_unlock(&comm->reg_lock);
  *op = entry->op;
  release(comm);
  return ncclSuccess;
}

ncclResult_t ncclRedOpDestroy(ncclRedOp_t op, ncclComm_t handle) {
  CHECK_PROCESS();
  struct ncclComm *comm = acquire(handle);
  if (!comm) return fail(ncclInvalidArgument, "ncclRedOpDestroy: unknown communicator handle");
  if ((int)op < (int)ncclNumOps || (int)op >= (int)ncclMaxRedOp) {
    release(comm);
    return fail(ncclInvalidArgument, "ncclRedOpDestroy: built-in or out-of-range reduction op");
  }
  if (atomic_load(&comm->state) == INIT) {
    release(comm);
    return fail(ncclInvalidUsage, "ncclRedOpDestroy: communicator initialization is still in progress");
  }
  sccl_redop_entry *found = NULL;
  pthread_mutex_lock(&comm->reg_lock);
  for (sccl_redop_entry **link = &comm->redops; *link; link = &(*link)->next) {
    if ((*link)->op == op) {
      found = *link;
      *link = found->next;
      break;
    }
  }
  pthread_mutex_unlock(&comm->reg_lock);
  release(comm);
  if (!found)
    return fail(ncclInvalidArgument, "ncclRedOpDestroy: unknown, foreign, or already-destroyed reduction op");
  free(found);
  return ncclSuccess;
}

/* Resolve `op` on `comm`: built-in ops leave *is_premul = 0; valid PreMulSum ops snapshot their descriptor
 * into *out_premul and set *is_premul = 1; unknown, destroyed, foreign, or datatype-mismatched custom ops
 * return ncclInvalidArgument and increment the engine's refused_op counter. */
static ncclResult_t resolve_redop(struct ncclComm *comm, const char *what, ncclDataType_t datatype, ncclRedOp_t op,
                                  sccl_premul_op *out_premul, int *is_premul, char *message, size_t len) {
  *is_premul = 0;
  if ((int)op >= 0 && (int)op < (int)ncclNumOps) return ncclSuccess;
  int found = 0;
  sccl_premul_op desc;
  memset(&desc, 0, sizeof desc);
  pthread_mutex_lock(&comm->reg_lock);
  for (sccl_redop_entry *entry = comm->redops; entry; entry = entry->next) {
    if (entry->op == op) {
      desc = entry->desc;
      found = 1;
      break;
    }
  }
  pthread_mutex_unlock(&comm->reg_lock);
  if (!found) {
    sccl_engine_note_refused_op(comm->engine);
    snprintf(message, len, "%s: reduction op %d is unknown, destroyed, or belongs to another communicator", what,
             (int)op);
    return ncclInvalidArgument;
  }
  if (desc.datatype != datatype) {
    sccl_engine_note_refused_op(comm->engine);
    snprintf(message, len, "%s: PreMulSum op %d datatype %d does not match collective datatype %d", what, (int)op,
             (int)desc.datatype, (int)datatype);
    return ncclInvalidArgument;
  }
  *out_premul = desc;
  *is_premul = 1;
  return ncclSuccess;
}
ncclResult_t ncclCommUserRank(ncclComm_t comm, int *out) { return query(comm, out, 1); }
ncclResult_t ncclCommCuDevice(ncclComm_t comm, int *out) { return query(comm, out, 2); }
ncclResult_t ncclCommGetAsyncError(ncclComm_t handle, ncclResult_t *out) {
  CHECK_PROCESS();
  if (!out) return fail(ncclInvalidArgument, "async error output is NULL");
  struct ncclComm *comm = acquire(handle);
  if (!comm) return fail(ncclInvalidArgument, "unknown communicator handle");
  *out = (ncclResult_t)atomic_load(&comm->error);
  if (*out == ncclSuccess && comm->engine) {
    char message[512];
    ncclResult_t failure = sccl_engine_async_error(comm->engine, message, sizeof message);
    if (failure != ncclSuccess) {
      /* The first asynchronous failure is terminal and keeps its description. */
      if (publish_error(comm, failure, message)) atomic_store(&comm->state, FAILED);
      *out = (ncclResult_t)atomic_load(&comm->error);
    }
  }
  release(comm);
  return ncclSuccess;
}

/* The checks every collective makes before the engine: a ready SIRCL communicator, a valid datatype
 * and op. ncclSuccess when the call may proceed; otherwise `message` says why. */
static ncclResult_t collective_ready(struct ncclComm *comm, const char *what, ncclDataType_t datatype,
                                     ncclRedOp_t op, char *message, size_t len) {
  ncclResult_t result = (ncclResult_t)atomic_load(&comm->error);
  if (result != ncclSuccess) {
    char text[sizeof comm->error_message] = "initialization in progress";
    if (result != ncclInProgress) read_error(comm, text, sizeof text);
    snprintf(message, len, "%s: communicator is not ready: %s", what, text);
    return result == ncclInProgress ? ncclInvalidUsage : result;
  }
  int state = atomic_load(&comm->state);
  if (state == SUSPENDED) {
    snprintf(message, len, "%s: communicator is suspended; call ncclCommResume first", what);
    return ncclInvalidUsage;
  }
  if (state != READY) {
    snprintf(message, len, "%s: communicator is finalized or revoked", what);
    return ncclInvalidUsage;
  }
  if (!comm->engine) {
    snprintf(message, len, "%s: CPU-only test communicators carry no collectives", what);
    return ncclInvalidUsage;
  }
  if ((int)datatype < 0 || (int)datatype >= (int)ncclNumTypes || (int)op < 0 || (int)op >= (int)ncclMaxRedOp) {
    snprintf(message, len, "%s: invalid datatype %d or op %d", what, (int)datatype, (int)op);
    return ncclInvalidArgument;
  }
  return ncclSuccess;
}

/* Ordering invariant for ncclGroupStart/ncclGroupEnd:
 * ncclSend/ncclRecv inside a group are queued in p2p_queue and flushed at ncclGroupEnd, whereas
 * collectives launch immediately on the caller's stream. Launching a collective while P2P calls are
 * already queued on the same communicator or the same stream inside the active group would silently
 * reorder the collective ahead of the earlier P2P calls, and eagerly flushing P2P before the group
 * ends could deadlock if matching sends/recvs follow later in the group. Fail closed with
 * ncclInvalidUsage instead. (Collectives issued *before* P2P in a group preserve stream submission
 * order because they enqueue immediately and the P2P batch enqueues afterward at ncclGroupEnd.) */
static ncclResult_t collective_enqueue_ready(struct ncclComm *comm, cudaStream_t stream, const char *what,
                                             ncclDataType_t datatype, ncclRedOp_t op, char *message, size_t len) {
  ncclResult_t result = collective_ready(comm, what, datatype, op, message, len);
  if (result != ncclSuccess) return result;
  if (group_depth && p2p_count) {
    for (unsigned i = 0; i < p2p_count; ++i) {
      if ((p2p_queue[i].comm == comm && p2p_queue[i].serial == comm->serial) ||
          p2p_queue[i].op.stream == stream) {
        snprintf(message, len,
                 "%s: cannot launch a collective after queued ncclSend/ncclRecv calls on the same communicator "
                 "or stream inside one ncclGroupStart/ncclGroupEnd block; end the point-to-point group first",
                 what);
        return ncclInvalidUsage;
      }
    }
  }
  return ncclSuccess;
}

ncclResult_t ncclAllReduce(const void *sendbuff, void *recvbuff, size_t count, ncclDataType_t datatype,
                           ncclRedOp_t op, ncclComm_t handle, cudaStream_t stream) {
  CHECK_PROCESS();
  struct ncclComm *comm = acquire(handle);
  if (!comm) return refuse(ncclInvalidArgument, "ncclAllReduce: unknown communicator handle");
  char message[512] = {0};
  sccl_premul_op premul;
  int is_premul = 0;
  ncclResult_t result = collective_enqueue_ready(comm, stream, "ncclAllReduce", datatype, op, message, sizeof message);
  if (result == ncclSuccess)
    result = resolve_redop(comm, "ncclAllReduce", datatype, op, &premul, &is_premul, message, sizeof message);
  if (result == ncclSuccess)
    result = sccl_engine_allreduce(comm->engine, sendbuff, recvbuff, count, datatype, op,
                                   is_premul ? &premul : NULL, stream, message, sizeof message);
  release(comm);
  return result == ncclSuccess ? result : refuse(result, message);
}

ncclResult_t ncclAllGather(const void *sendbuff, void *recvbuff, size_t sendcount, ncclDataType_t datatype,
                           ncclComm_t handle, cudaStream_t stream) {
  CHECK_PROCESS();
  struct ncclComm *comm = acquire(handle);
  if (!comm) return refuse(ncclInvalidArgument, "ncclAllGather: unknown communicator handle");
  char message[512] = {0};
  ncclResult_t result = collective_enqueue_ready(comm, stream, "ncclAllGather", datatype, ncclSum, message, sizeof message);
  if (result == ncclSuccess)
    result = sccl_engine_allgather(comm->engine, sendbuff, recvbuff, sendcount, datatype, stream, message,
                                   sizeof message);
  release(comm);
  return result == ncclSuccess ? result : refuse(result, message);
}

ncclResult_t ncclReduce(const void *sendbuff, void *recvbuff, size_t count, ncclDataType_t datatype, ncclRedOp_t op,
                        int root, ncclComm_t handle, cudaStream_t stream) {
  CHECK_PROCESS();
  struct ncclComm *comm = acquire(handle);
  if (!comm) return refuse(ncclInvalidArgument, "ncclReduce: unknown communicator handle");
  char message[512] = {0};
  sccl_premul_op premul;
  int is_premul = 0;
  ncclResult_t result = collective_enqueue_ready(comm, stream, "ncclReduce", datatype, op, message, sizeof message);
  if (result == ncclSuccess)
    result = resolve_redop(comm, "ncclReduce", datatype, op, &premul, &is_premul, message, sizeof message);
  if (result == ncclSuccess)
    result = sccl_engine_reduce(comm->engine, sendbuff, recvbuff, count, datatype, op,
                                is_premul ? &premul : NULL, root, stream, message, sizeof message);
  release(comm);
  return result == ncclSuccess ? result : refuse(result, message);
}

ncclResult_t ncclBroadcast(const void *sendbuff, void *recvbuff, size_t count, ncclDataType_t datatype, int root,
                           ncclComm_t handle, cudaStream_t stream) {
  CHECK_PROCESS();
  struct ncclComm *comm = acquire(handle);
  if (!comm) return refuse(ncclInvalidArgument, "ncclBroadcast: unknown communicator handle");
  char message[512] = {0};
  ncclResult_t result = collective_enqueue_ready(comm, stream, "ncclBroadcast", datatype, ncclSum, message, sizeof message);
  if (result == ncclSuccess)
    result = sccl_engine_broadcast(comm->engine, sendbuff, recvbuff, count, datatype, root, stream, message,
                                   sizeof message);
  release(comm);
  return result == ncclSuccess ? result : refuse(result, message);
}

ncclResult_t ncclBcast(void *buff, size_t count, ncclDataType_t datatype, int root, ncclComm_t comm,
                       cudaStream_t stream) {
  return ncclBroadcast(buff, buff, count, datatype, root, comm, stream);
}

ncclResult_t ncclReduceScatter(const void *sendbuff, void *recvbuff, size_t recvcount, ncclDataType_t datatype,
                               ncclRedOp_t op, ncclComm_t handle, cudaStream_t stream) {
  CHECK_PROCESS();
  struct ncclComm *comm = acquire(handle);
  if (!comm) return refuse(ncclInvalidArgument, "ncclReduceScatter: unknown communicator handle");
  char message[512] = {0};
  sccl_premul_op premul;
  int is_premul = 0;
  ncclResult_t result = collective_enqueue_ready(comm, stream, "ncclReduceScatter", datatype, op, message, sizeof message);
  if (result == ncclSuccess)
    result = resolve_redop(comm, "ncclReduceScatter", datatype, op, &premul, &is_premul, message, sizeof message);
  if (result == ncclSuccess)
    result = sccl_engine_reducescatter(comm->engine, sendbuff, recvbuff, recvcount, datatype, op,
                                       is_premul ? &premul : NULL, stream, message, sizeof message);
  release(comm);
  return result == ncclSuccess ? result : refuse(result, message);
}

ncclResult_t ncclAlltoAll(const void *sendbuff, void *recvbuff, size_t count, ncclDataType_t datatype,
                          ncclComm_t handle, cudaStream_t stream) {
  CHECK_PROCESS();
  struct ncclComm *comm = acquire(handle);
  if (!comm) return refuse(ncclInvalidArgument, "ncclAlltoAll: unknown communicator handle");
  char message[512] = {0};
  ncclResult_t result = collective_enqueue_ready(comm, stream, "ncclAlltoAll", datatype, ncclSum, message, sizeof message);
  if (result == ncclSuccess)
    result = sccl_engine_alltoall(comm->engine, sendbuff, recvbuff, count, datatype, stream, message, sizeof message);
  release(comm);
  return result == ncclSuccess ? result : refuse(result, message);
}

ncclResult_t ncclGather(const void *sendbuff, void *recvbuff, size_t count, ncclDataType_t datatype, int root,
                        ncclComm_t handle, cudaStream_t stream) {
  CHECK_PROCESS();
  struct ncclComm *comm = acquire(handle);
  if (!comm) return refuse(ncclInvalidArgument, "ncclGather: unknown communicator handle");
  char message[512] = {0};
  ncclResult_t result = collective_enqueue_ready(comm, stream, "ncclGather", datatype, ncclSum, message, sizeof message);
  if (result == ncclSuccess)
    result = sccl_engine_gather(comm->engine, sendbuff, recvbuff, count, datatype, root, stream, message,
                                sizeof message);
  release(comm);
  return result == ncclSuccess ? result : refuse(result, message);
}

ncclResult_t ncclScatter(const void *sendbuff, void *recvbuff, size_t count, ncclDataType_t datatype, int root,
                         ncclComm_t handle, cudaStream_t stream) {
  CHECK_PROCESS();
  struct ncclComm *comm = acquire(handle);
  if (!comm) return refuse(ncclInvalidArgument, "ncclScatter: unknown communicator handle");
  char message[512] = {0};
  ncclResult_t result = collective_enqueue_ready(comm, stream, "ncclScatter", datatype, ncclSum, message, sizeof message);
  if (result == ncclSuccess)
    result = sccl_engine_scatter(comm->engine, sendbuff, recvbuff, count, datatype, root, stream, message,
                                 sizeof message);
  release(comm);
  return result == ncclSuccess ? result : refuse(result, message);
}

ncclResult_t sirclSetWaitRegime(ncclComm_t handle, const char *regime) {
  CHECK_PROCESS();
  struct ncclComm *comm = acquire(handle);
  if (!comm) return fail(ncclInvalidArgument, "unknown communicator handle");
  ncclResult_t result = comm->engine ? sccl_engine_set_wait_regime(comm->engine, regime) : ncclInvalidUsage;
  release(comm);
  return result == ncclSuccess ? result
                               : fail(result, "sirclSetWaitRegime: \"startup\" or \"serving\" on a SIRCL "
                                              "communicator");
}

ncclResult_t sirclGetReceipt(ncclComm_t handle, char *out, size_t length, size_t *needed) {
  CHECK_PROCESS();
  struct ncclComm *comm = acquire(handle);
  if (!comm) return fail(ncclInvalidArgument, "unknown communicator handle");
  ncclResult_t result = ncclSuccess;
  size_t need = 0;
  if (comm->engine) {
    need = sccl_engine_receipt(comm->engine, out, out ? length : 0) + 1;
  } else {
    result = ncclInvalidUsage;
  }
  release(comm);
  if (needed) *needed = need;
  return result == ncclSuccess ? result : fail(result, "sirclGetReceipt: no SIRCL session on this communicator");
}

ncclResult_t sirclP2pChannelExec(ncclComm_t handle, cudaStream_t stream, const char *op_name, ncclDataType_t datatype,
                                 int min_world, int require_all_peers, unsigned counter_slot,
                                 sircl_p2p_channel_fn fn, void *user_ctx) {
  CHECK_PROCESS();
  const char *what = op_name && *op_name ? op_name : "sirclP2pChannelExec";
  if (!fn) return refuse(ncclInvalidArgument, "sirclP2pChannelExec: callback is NULL");
  struct ncclComm *comm = acquire(handle);
  if (!comm) return refuse(ncclInvalidArgument, "sirclP2pChannelExec: unknown communicator handle");
  char message[512] = {0};
  ncclResult_t result = collective_enqueue_ready(comm, stream, what, datatype, ncclSum, message, sizeof message);
  if (result == ncclSuccess)
    result = sccl_engine_p2p_channel_exec(comm->engine, stream, what, min_world, require_all_peers, counter_slot, fn,
                                          user_ctx, message, sizeof message);
  release(comm);
  return result == ncclSuccess ? result : refuse(result, message);
}
static ncclResult_t transition(ncclComm_t handle, int next) {
  CHECK_PROCESS();
  struct ncclComm *comm = acquire(handle);
  if (!comm) return fail(ncclInvalidArgument, "unknown communicator handle");
  int state = atomic_load(&comm->state);
  ncclResult_t result = (ncclResult_t)atomic_load(&comm->error);
  const char *why = "communicator is not ready for this lifecycle operation";
  if (result == ncclInProgress) {
    /* As collective_ready refuses an enqueue: the initialization has not finished. */
    result = ncclInvalidUsage;
    why = "communicator initialization is still in progress";
  } else if (result == ncclSuccess) {
    /* Compare-exchange: a state another thread stored in between is seen, not overwritten. */
    while ((state == READY || state == next) && !atomic_compare_exchange_weak(&comm->state, &state, next)) {}
    if (state != READY && state != next) result = ncclInvalidUsage;
  }
  release(comm);
  return result == ncclSuccess ? result : fail(result, why);
}
/* Teardown of a communicator of two or more ranks, so that no rank frees what a peer still writes. This rank's
 * enqueued work completes; round 1 over the bootstrap carries every rank's status (its wait, then its health:
 * a flag wait that timed out, a failed progress thread, an earlier asynchronous error) and proves that every
 * rank's work completed, so every item and flag any rank's kernels wait for has landed; this rank's progress
 * thread stops and posts nothing more; round 2 proves every progress thread stopped, so nothing is posted
 * toward this rank's queue pairs or regions any more and destroy may free them. Each round is bounded by the
 * session's wait limit plus 5 s. The close is terminal: from its start the communicator refuses new work, and its
 * result (this rank's own error first, else ncclRemoteError naming the first rank that reported one, or a
 * round that not every rank reached) is kept, becomes the communicator's error when it failed, and is what a
 * repeated ncclCommFinalize or the destroy returns. */
static ncclResult_t quiesce_locked(struct ncclComm *comm, const char *call);
static ncclResult_t quiesce(struct ncclComm *comm, const char *call) {
  pthread_mutex_lock(&comm->close_lock);
  ncclResult_t result = quiesce_locked(comm, call);
  pthread_mutex_unlock(&comm->close_lock);
  return result;
}
static ncclResult_t quiesce_locked(struct ncclComm *comm, const char *call) {
  if (comm->quiesced) return (ncclResult_t)comm->close_result;
  if (!comm->engine || comm->bootstrap_only || comm->nranks < 2 || !comm->bootstrap) return ncclSuccess;
  /* A revoked communicator runs the rounds too: revoke stops new work, not the kernels and forwards already
   * in flight, so freeing without the rounds could pull queue pairs and regions from under a peer's writes. */
  int state = atomic_load(&comm->state);
  if (state == INIT) return ncclSuccess;
  comm->quiesced = 1;
  if (state == READY || state == SUSPENDED) atomic_compare_exchange_strong(&comm->state, &state, FINALIZED);
  char message[700] = {0};
  ncclResult_t result = (ncclResult_t)atomic_load(&comm->error);
  if (result != ncclSuccess) read_error(comm, message, sizeof message);
  ncclResult_t synced = sccl_engine_teardown_sync(comm->engine);
  if (result == ncclSuccess && synced != ncclSuccess) {
    result = synced;
    snprintf(message, sizeof message, "%s: waiting for this rank's enqueued work failed", call);
  }
  if (result == ncclSuccess) result = sccl_engine_async_error(comm->engine, message, sizeof message);
  /* The wait limit plus TEARDOWN_SLACK_MS: a rank whose own work ended at its wait limit (a timed-out flag
   * wait) reaches the round just after its peers began waiting, not before. */
  enum { TEARDOWN_SLACK_MS = 5000 };
  int wait_ms = sccl_engine_wait_limit_ms(comm->engine), arrived = 0;
  int limit_ms = wait_ms > INT_MAX - TEARDOWN_SLACK_MS ? INT_MAX : wait_ms + TEARDOWN_SLACK_MS;
  for (int round = 1; round <= 2; ++round) {
    if (round == 2) sccl_engine_teardown_stop(comm->engine);
    if (round == 2 && !arrived) break;
    int32_t mine = round == 1 ? (int32_t)result : 0;
    void *all = NULL;
    unsigned lengths[64] = {0};
    arrived = sccl_bootstrap_allgather_within(comm->bootstrap, &mine, sizeof mine, &all, lengths, limit_ms,
                                              &comm->cancelled) == 0;
    if (arrived && round == 1 && result == ncclSuccess) {
      for (int r = 0; r < comm->nranks; ++r) {
        int32_t theirs = 0;
        if (lengths[r] == sizeof theirs) memcpy(&theirs, (const char *)all + sizeof theirs * (size_t)r, sizeof theirs);
        if (theirs != ncclSuccess) {
          result = ncclRemoteError;
          snprintf(message, sizeof message, "%s: rank %d reported %s at teardown", call, r,
                   ncclGetErrorString((ncclResult_t)theirs));
          break;
        }
      }
    }
    free(all);
    if (!arrived) {
      if (result == ncclSuccess) {
        result = ncclRemoteError;
        snprintf(message, sizeof message, "%s: teardown round %d: not every rank arrived within the wait limit "
                 "plus 5 s (%d ms): %s", call, round, limit_ms, sccl_bootstrap_error());
      }
      if (round == 1) sccl_engine_teardown_stop(comm->engine);
      break;
    }
  }
  comm->close_result = result;
  if (result != ncclSuccess) {
    char text[sizeof comm->error_message];
    if (strncmp(message, "rank ", 5)) snprintf(text, sizeof text, "rank %d: %s", comm->rank, message);
    else snprintf(text, sizeof text, "%s", message);
    publish_error(comm, result, text);
    read_error(comm, text, sizeof text);
    fail(result, text);
  }
  return result;
}

ncclResult_t ncclCommSuspend(ncclComm_t handle, int flags) {
  CHECK_PROCESS();
  if (flags & ~NCCL_SUSPEND_MEM)
    return fail(ncclInvalidArgument, "ncclCommSuspend: unsupported suspend flags (expected 0 or NCCL_SUSPEND_MEM)");
  struct ncclComm *comm = acquire(handle);
  if (!comm) return fail(ncclInvalidArgument, "ncclCommSuspend: unknown communicator handle");
  char message[512] = {0};
  ncclResult_t result = ncclSuccess;
  pthread_mutex_lock(&comm->close_lock);
  ncclResult_t err = (ncclResult_t)atomic_load(&comm->error);
  if (err != ncclSuccess) {
    char text[sizeof comm->error_message] = "initialization in progress";
    if (err != ncclInProgress) read_error(comm, text, sizeof text);
    snprintf(message, sizeof message, "ncclCommSuspend: communicator is not ready: %s", text);
    result = err == ncclInProgress ? ncclInvalidUsage : err;
  } else {
    if (comm->engine) {
      ncclResult_t failure = sccl_engine_async_error(comm->engine, message, sizeof message);
      if (failure != ncclSuccess) {
        if (publish_error(comm, failure, message)) atomic_store(&comm->state, FAILED);
        result = (ncclResult_t)atomic_load(&comm->error);
        read_error(comm, message, sizeof message);
      }
    }
    if (result == ncclSuccess) {
      int state = atomic_load(&comm->state);
      if (state == SUSPENDED) {
        snprintf(message, sizeof message, "ncclCommSuspend: communicator is already suspended");
        result = ncclInvalidUsage;
      } else if (state != READY) {
        snprintf(message, sizeof message, "ncclCommSuspend: communicator is not ready");
        result = ncclInvalidUsage;
      } else if (!atomic_compare_exchange_strong(&comm->state, &state, SUSPENDED)) {
        snprintf(message, sizeof message, "ncclCommSuspend: communicator state changed concurrently");
        result = ncclInvalidUsage;
      } else if (comm->engine) {
        result = sccl_engine_suspend(comm->engine, flags, message, sizeof message);
        if (result != ncclSuccess) {
          int expected = SUSPENDED;
          atomic_compare_exchange_strong(&comm->state, &expected, READY);
        }
      }
    }
  }
  pthread_mutex_unlock(&comm->close_lock);
  release(comm);
  return result == ncclSuccess ? result : fail(result, message);
}

ncclResult_t ncclCommResume(ncclComm_t handle) {
  CHECK_PROCESS();
  struct ncclComm *comm = acquire(handle);
  if (!comm) return fail(ncclInvalidArgument, "ncclCommResume: unknown communicator handle");
  char message[512] = {0};
  ncclResult_t result = ncclSuccess;
  pthread_mutex_lock(&comm->close_lock);
  ncclResult_t err = (ncclResult_t)atomic_load(&comm->error);
  if (err != ncclSuccess) {
    char text[sizeof comm->error_message] = "initialization in progress";
    if (err != ncclInProgress) read_error(comm, text, sizeof text);
    snprintf(message, sizeof message, "ncclCommResume: communicator is not ready: %s", text);
    result = err == ncclInProgress ? ncclInvalidUsage : err;
  } else {
    int state = atomic_load(&comm->state);
    if (state != SUSPENDED) {
      snprintf(message, sizeof message, "ncclCommResume: communicator is not suspended");
      result = ncclInvalidUsage;
    } else {
      if (comm->engine) result = sccl_engine_resume(comm->engine, message, sizeof message);
      if (result == ncclSuccess) {
        int expected = SUSPENDED;
        if (!atomic_compare_exchange_strong(&comm->state, &expected, READY)) {
          snprintf(message, sizeof message, "ncclCommResume: communicator state changed concurrently");
          result = ncclInvalidUsage;
        }
      }
    }
  }
  pthread_mutex_unlock(&comm->close_lock);
  release(comm);
  return result == ncclSuccess ? result : fail(result, message);
}

ncclResult_t ncclCommFinalize(ncclComm_t handle) {
  CHECK_PROCESS();
  struct ncclComm *comm = acquire(handle);
  if (!comm) return fail(ncclInvalidArgument, "unknown communicator handle");
  if (atomic_load(&comm->state) == SUSPENDED) {
    release(comm);
    return fail(ncclInvalidUsage, "ncclCommFinalize: communicator is suspended; resume or destroy it");
  }
  ncclResult_t flushed = comm->engine && atomic_load(&comm->state) == READY ? sccl_engine_finalize(comm->engine)
                                                                             : ncclSuccess;
  /* The failure's own text: this rank's wait, else the close's result as the communicator recorded it (a
   * repeated finalize returns the first close's result and text). Copied before fail() writes the thread's
   * text, which it must not read from. */
  char reason[sizeof last_error] = "ncclCommFinalize: waiting for this rank's enqueued work failed";
  if (flushed == ncclSuccess) {
    flushed = quiesce(comm, "ncclCommFinalize");
    if (flushed != ncclSuccess) read_error(comm, reason, sizeof reason);
  }
  release(comm);
  if (flushed != ncclSuccess) return fail(flushed, reason);
  return transition(handle, FINALIZED);
}
ncclResult_t ncclCommRevoke(ncclComm_t comm, int flags) {
  CHECK_PROCESS();
  if (flags) return fail(ncclInvalidArgument, "revoke flags must be zero");
  return transition(comm, REVOKED);
}
static ncclResult_t dispose(ncclComm_t handle, int abort) {
  CHECK_PROCESS();
  /* NVIDIA NCCL 2.32.3's ncclCommDestroy and ncclCommAbort return ncclSuccess for a NULL communicator. */
  if (!handle) return ncclSuccess;
  /* Group-owned pending handles cannot be removed before GroupEnd consumes them. */
  for (unsigned i = 0; i < pending_count; ++i) if (pending[i] == handle)
    return fail(ncclInvalidUsage, "communicator initialization is pending in a group");
  pthread_mutex_lock(&registry_lock);
  struct ncclComm **link = &registry;
  while (*link && *link != handle) link = &(*link)->next;
  if (!*link) {
    pthread_mutex_unlock(&registry_lock);
    return fail(ncclInvalidArgument, "unknown communicator handle");
  }
  struct ncclComm *comm = *link;
  if (atomic_load(&comm->grouped)) {
    pthread_mutex_unlock(&registry_lock);
    return fail(ncclInvalidUsage, "communicator initialization is pending in a group");
  }
  *link = comm->next;
  if (abort) atomic_store(&comm->cancelled, 1);
  while (comm->refs) pthread_cond_wait(&registry_idle, &registry_lock);
  pthread_mutex_unlock(&registry_lock);
  if (atomic_load(&comm->state) == INIT) atomic_store(&comm->cancelled, 1);
  if (comm->worker_started) pthread_join(comm->worker, NULL);
  ncclResult_t result = abort ? ncclSuccess : quiesce(comm, "ncclCommDestroy");
  char message[sizeof comm->error_message];
  read_error(comm, message, sizeof message);
  char released[400] = {0};
  ncclResult_t freed = sccl_engine_destroy(comm->engine, abort, released, sizeof released);
  if (result == ncclSuccess && freed != ncclSuccess) {
    result = freed;
    snprintf(message, sizeof message, "%s", released);
  }
  sccl_bootstrap_close(comm->bootstrap);
  free_comm_tables(comm);
  pthread_mutex_destroy(&comm->reg_lock);
  pthread_mutex_destroy(&comm->error_lock);
  pthread_mutex_destroy(&comm->close_lock);
  free(comm);
  return result == ncclSuccess ? ncclSuccess : fail(result, message);
}
ncclResult_t ncclCommDestroy(ncclComm_t comm) { return dispose(comm, 0); }
ncclResult_t ncclCommAbort(ncclComm_t comm) { return dispose(comm, 1); }

/* A library unload (dlclose, or the destructors exit runs) must not leave a worker executing code in an
 * unmapped DSO, nor free a communicator that a call on another thread still uses. Every communicator is
 * cancelled first, which ends its bootstrap waits within one poll slice (50 ms); calls still inside the
 * library hold references, and the unload waits up to UNLOAD_WAIT_MS for them to leave. A communicator still
 * referenced after that stays allocated with its bootstrap open: freeing it would pull memory from under the
 * call. dlclose concurrent with API calls remains outside the supported caller contract, since a call that
 * has released its reference still returns through library code. */
enum { UNLOAD_WAIT_MS = 1000 };
static int referenced(const struct ncclComm *list) {
  for (const struct ncclComm *entry = list; entry; entry = entry->next)
    if (entry->refs) return 1;
  return 0;
}
__attribute__((destructor)) static void shutdown_communicators(void) {
  if (!sccl_bootstrap_process_valid()) return;
  if (atomic_exchange(&group_key_ready, 0)) pthread_key_delete(group_key);
  sccl_engine_fail_stop_shutdown();
  pthread_mutex_lock(&registry_lock);
  struct ncclComm *comm = registry;
  registry = NULL;
  for (struct ncclComm *entry = comm; entry; entry = entry->next)
    atomic_store(&entry->cancelled, 1);
  struct timespec deadline;
  clock_gettime(CLOCK_REALTIME, &deadline);
  deadline.tv_sec += UNLOAD_WAIT_MS / 1000;
  deadline.tv_nsec += (long)(UNLOAD_WAIT_MS % 1000) * 1000000L;
  if (deadline.tv_nsec >= 1000000000L) { ++deadline.tv_sec; deadline.tv_nsec -= 1000000000L; }
  while (referenced(comm))
    if (pthread_cond_timedwait(&registry_idle, &registry_lock, &deadline) == ETIMEDOUT) break;
  pthread_mutex_unlock(&registry_lock);
  while (comm) {
    struct ncclComm *next = comm->next;
    pthread_mutex_lock(&registry_lock);
    int busy = comm->refs != 0;
    pthread_mutex_unlock(&registry_lock);
    if (busy) { comm = next; continue; }
    if (comm->worker_started) pthread_join(comm->worker, NULL);
    /* At unload only the native threads stop; CUDA may already be torn down. */
    sccl_engine_shutdown(comm->engine);
    sccl_bootstrap_close(comm->bootstrap);
    free_comm_tables(comm);
    pthread_mutex_destroy(&comm->reg_lock);
    pthread_mutex_destroy(&comm->error_lock);
    pthread_mutex_destroy(&comm->close_lock);
    free(comm);
    comm = next;
  }
}
