/* Companion SIRCL-EP library (libsircl_ep.so): GPU-driven dynamic variable-length
 * MoE dispatch and combine over libsircl's generic P2P channel bridge
 * (sirclP2pChannelExec). */
#define _GNU_SOURCE

#include <dlfcn.h>
#include <inttypes.h>
#include <limits.h>
#include <link.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "cuda_api.h"
#include "ep_pack.h"
#include "sircl_ep.h"
#include "sircl_p2p_bridge.h"

enum { EP_PACK = 16, EP_COOP_CACHE_SLOTS = 32 };

static uint64_t ep_round_up(uint64_t n, uint64_t m) { return ((n + m - 1u) / m) * m; }

static void ep_put_error(char *err, size_t len, const char *fmt, ...) {
  if (!err || !len) return;
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(err, len, fmt, ap);
  va_end(ap);
}

typedef struct {
  sccl_CUcontext ctx;
  int device;
  int world;
  int ok;
  char reason[256];
  sccl_CUfunction dispatch_fn;
  sccl_CUfunction combine_xfer_fn;
  sccl_CUfunction combine_reduce_fn[SCCL_EP_DT_COUNT];
} ep_coop_entry;

static pthread_mutex_t ep_coop_lock = PTHREAD_MUTEX_INITIALIZER;
static ep_coop_entry ep_coop_cache[EP_COOP_CACHE_SLOTS];
static int ep_coop_count;

typedef ncclResult_t (*ep_p2p_exec_fn)(ncclComm_t, cudaStream_t, const char *, ncclDataType_t, int, int, unsigned,
                                       sircl_p2p_channel_fn, void *);

static pthread_mutex_t ep_bridge_lock = PTHREAD_MUTEX_INITIALIZER;
static _Atomic uintptr_t ep_p2p_exec_cached;

static int ep_find_bridge_phdr(struct dl_phdr_info *info, size_t size, void *data) {
  (void)size;
  void **out = (void **)data;
  if (!info->dlpi_name || !info->dlpi_name[0]) return 0;
  /* Skip our own shared object and virtual kernel objects. */
  if (strstr(info->dlpi_name, "libsircl_ep") || info->dlpi_name[0] == '[') return 0;
  void *h = dlopen(info->dlpi_name, RTLD_LAZY | RTLD_NOLOAD | RTLD_LOCAL);
  if (!h) return 0;
  void *sym = dlsym(h, "sirclP2pChannelExec");
  if (sym) {
    /* Keep handle reference alive so libsircl cannot be unloaded beneath libsircl_ep. */
    *out = sym;
    return 1;
  }
  dlclose(h);
  return 0;
}

/* Resolve sirclP2pChannelExec without a DT_NEEDED edge to libnccl.so.2.
 *
 * libsircl.so intentionally carries SONAME=libnccl.so.2; linking libsircl_ep.so
 * directly against it records DT_NEEDED libnccl.so.2, which collides with NVIDIA's
 * stock libnccl.so.2 whenever a process (such as `import torch` or a serving
 * container's default LD_PRELOAD) maps stock NCCL before ctypes loads libsircl.so.
 * Resolving via RTLD_DEFAULT first, then scanning already-loaded shared objects
 * via dl_iterate_phdr (matching RTLD_LOCAL loads of any filename), and finally
 * opening sibling libsircl.so avoids that SONAME collision cleanly. */
static ep_p2p_exec_fn ep_resolve_p2p_exec(void) {
  uintptr_t cached = atomic_load_explicit(&ep_p2p_exec_cached, memory_order_acquire);
  if (cached) {
    ep_p2p_exec_fn fn;
    memcpy(&fn, &cached, sizeof fn);
    return fn;
  }

  pthread_mutex_lock(&ep_bridge_lock);
  cached = atomic_load_explicit(&ep_p2p_exec_cached, memory_order_relaxed);
  if (cached) {
    pthread_mutex_unlock(&ep_bridge_lock);
    ep_p2p_exec_fn fn;
    memcpy(&fn, &cached, sizeof fn);
    return fn;
  }

  void *sym = dlsym(RTLD_DEFAULT, "sirclP2pChannelExec");
  if (!sym) dl_iterate_phdr(ep_find_bridge_phdr, &sym);
  if (!sym) {
    Dl_info dli;
    if (dladdr((const void *)&sirclEpWorkspaceBytes, &dli) && dli.dli_fname && dli.dli_fname[0]) {
      const char *slash = strrchr(dli.dli_fname, '/');
      size_t dir_len = slash ? (size_t)(slash - dli.dli_fname) : 0;
      const char *names[] = {
          "libsircl.so",
#ifdef LIBSIRCL_VERSION
          "libsircl.so." LIBSIRCL_VERSION,
#endif
      };
      for (size_t n = 0; n < sizeof(names) / sizeof(names[0]) && !sym; ++n) {
        char path[PATH_MAX];
        int written = dir_len > 0 ? snprintf(path, sizeof path, "%.*s/%s", (int)dir_len, dli.dli_fname, names[n])
                                  : snprintf(path, sizeof path, "%s", names[n]);
        if (written <= 0 || (size_t)written >= sizeof path) continue;
        void *h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
        if (!h) continue;
        sym = dlsym(h, "sirclP2pChannelExec");
        if (!sym) dlclose(h);
      }
    }
  }

  ep_p2p_exec_fn fn = NULL;
  if (sym) {
    uintptr_t raw = (uintptr_t)sym;
    memcpy(&fn, &raw, sizeof fn);
    atomic_store_explicit(&ep_p2p_exec_cached, raw, memory_order_release);
  }
  pthread_mutex_unlock(&ep_bridge_lock);
  return fn;
}

/* Ensure the EP kernel pack is loaded for info->cuda_ctx and verify cooperative
 * launch co-residency for 2 * world CTAs once per (ctx, device, world). */
static ncclResult_t ep_prepare_kernels(const sircl_p2p_channel_info *info, const char *what, ep_coop_entry *out,
                                       char *err, size_t len) {
  sccl_CUcontext ctx = (sccl_CUcontext)info->cuda_ctx;
  pthread_mutex_lock(&ep_coop_lock);
  for (int i = 0; i < ep_coop_count; ++i) {
    if (ep_coop_cache[i].ctx == ctx && ep_coop_cache[i].device == info->device &&
        ep_coop_cache[i].world == info->world) {
      *out = ep_coop_cache[i];
      pthread_mutex_unlock(&ep_coop_lock);
      if (!out->ok) {
        ep_put_error(err, len, "%s: cooperative co-scheduling unavailable: %s", what,
                     out->reason[0] ? out->reason : "unknown reason");
        return ncclInvalidUsage;
      }
      return ncclSuccess;
    }
  }
  pthread_mutex_unlock(&ep_coop_lock);

  ep_coop_entry entry;
  memset(&entry, 0, sizeof entry);
  entry.ctx = ctx;
  entry.device = info->device;
  entry.world = info->world;

  if (sccl_ep_kp_load(ctx) != 0 ||
      sccl_ep_kp_functions(ctx, &entry.dispatch_fn, &entry.combine_xfer_fn, entry.combine_reduce_fn) != 0) {
    ep_put_error(err, len, "%s: %s", what, sccl_ep_kp_error());
    return ncclUnhandledCudaError;
  }

  const sccl_cuda *cu = sccl_cuda_get();
  if (!cu || !cu->LaunchCooperativeKernel || !cu->OccupancyMaxActiveBlocksPerMultiprocessor) {
    snprintf(entry.reason, sizeof entry.reason,
             "CUDA driver lacks cuLaunchCooperativeKernel or cuOccupancyMaxActiveBlocksPerMultiprocessor");
  } else {
    int coop = 0, sm_count = 0, max_dispatch = 0, max_combine = 0;
    sccl_CUresult r1 = cu->DeviceGetAttribute(&coop, SCCL_CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, info->device);
    sccl_CUresult r2 = cu->DeviceGetAttribute(&sm_count, SCCL_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, info->device);
    sccl_CUresult r3 =
        cu->OccupancyMaxActiveBlocksPerMultiprocessor(&max_dispatch, entry.dispatch_fn, SCCL_EP_THREADS, 0);
    sccl_CUresult r4 =
        cu->OccupancyMaxActiveBlocksPerMultiprocessor(&max_combine, entry.combine_xfer_fn, SCCL_EP_THREADS, 0);
    unsigned need_ctas = (unsigned)(2 * info->world);
    if (r1 != SCCL_CUDA_SUCCESS || r2 != SCCL_CUDA_SUCCESS || r3 != SCCL_CUDA_SUCCESS || r4 != SCCL_CUDA_SUCCESS) {
      snprintf(entry.reason, sizeof entry.reason, "querying cooperative launch occupancy failed (%s)",
               sccl_cuda_result_text(r1 != SCCL_CUDA_SUCCESS   ? r1
                                     : r2 != SCCL_CUDA_SUCCESS ? r2
                                     : r3 != SCCL_CUDA_SUCCESS ? r3
                                                               : r4));
    } else if (!coop) {
      snprintf(entry.reason, sizeof entry.reason,
               "device %d does not support cooperative kernel launch (CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH=0)",
               info->device);
    } else if (sm_count <= 0 || max_dispatch <= 0 || max_combine <= 0 ||
               (uint64_t)sm_count * (uint64_t)max_dispatch < need_ctas ||
               (uint64_t)sm_count * (uint64_t)max_combine < need_ctas) {
      snprintf(entry.reason, sizeof entry.reason,
               "device %d (%d SMs, dispatch=%d blocks/SM, combine=%d blocks/SM) cannot guarantee co-residency of "
               "%u cooperative CTAs required for deadlock-free SIRCL-EP",
               info->device, sm_count, max_dispatch, max_combine, need_ctas);
    } else {
      entry.ok = 1;
    }
  }

  pthread_mutex_lock(&ep_coop_lock);
  int exists = 0;
  for (int i = 0; i < ep_coop_count; ++i) {
    if (ep_coop_cache[i].ctx == ctx && ep_coop_cache[i].device == info->device &&
        ep_coop_cache[i].world == info->world) {
      exists = 1;
      break;
    }
  }
  if (!exists && ep_coop_count < EP_COOP_CACHE_SLOTS) ep_coop_cache[ep_coop_count++] = entry;
  pthread_mutex_unlock(&ep_coop_lock);

  *out = entry;
  if (!entry.ok) {
    ep_put_error(err, len, "%s: cooperative co-scheduling unavailable: %s", what,
                 entry.reason[0] ? entry.reason : "unknown reason");
    return ncclInvalidUsage;
  }
  return ncclSuccess;
}

static void ep_fill_common(const sircl_p2p_channel_info *info, sccl_ep_args *a, void *workspace, int num_tokens,
                           int max_tokens, size_t hidden_bytes, int top_k, int num_experts, uint32_t wire_row_bytes) {
  memset(a, 0, sizeof *a);
  a->workspace = (sccl_CUdeviceptr)(uintptr_t)workspace;
  a->p2p_dev = info->p2p_dev;
  a->p2p_counters = info->p2p_counters;
  a->layout_control = info->layout_control;
  a->layout_block = info->layout_block;
  a->slot_bytes = info->slot_bytes;
  a->recv_off = info->recv_off;
  a->send_off = info->send_off;
  a->flag_off = info->flag_off;
  a->desc_off = info->desc_off;
  a->ready_off = info->ready_off;
  a->consumed_off = info->consumed_off;
  a->sent_off = info->sent_off;
  a->world = info->world;
  a->rank = info->rank;
  a->num_tokens = num_tokens;
  a->max_tokens = max_tokens;
  a->hidden_bytes = (int32_t)hidden_bytes;
  a->top_k = top_k;
  a->num_experts = num_experts;
  a->slots = info->slots;
  a->lanes = (uint32_t)info->lanes;
  a->wire_row_bytes = wire_row_bytes;
}

size_t sirclEpWorkspaceBytes(int world, int max_tokens, size_t hidden_bytes) {
  if (world < 1 || world > SCCL_EP_MAX_WORLD || max_tokens < 1 || hidden_bytes < EP_PACK ||
      (hidden_bytes % EP_PACK) != 0)
    return 0;
  uint64_t w = (uint64_t)world, m = (uint64_t)max_tokens, h = (uint64_t)hidden_bytes;
  if (m > UINT64_MAX / w / 4u) return 0;
  uint64_t idx_bytes = ep_round_up(w * m * 4u, 64u);
  if (h > (UINT64_MAX - 64u - 2u * idx_bytes) / (w * m)) return 0;
  uint64_t recv_bytes = ep_round_up(w * m * h, 64u);
  return (size_t)(64u + 2u * idx_bytes + recv_bytes);
}

typedef struct {
  const void *hidden_in;
  const int *topk_ids_in;
  const float *topk_weights_in;
  void *hidden_out;
  int *topk_ids_out;
  float *topk_weights_out;
  int *recv_counts_out;
  void *workspace;
  size_t workspace_bytes;
  int num_tokens;
  int max_tokens;
  size_t hidden_bytes;
  int top_k;
  int num_experts;
  sccl_CUstream stream;
} ep_dispatch_ctx;

static ncclResult_t ep_dispatch_cb(const sircl_p2p_channel_info *info, void *user_ctx, char *err, size_t len,
                                   int *faulted) {
  const ep_dispatch_ctx *c = (const ep_dispatch_ctx *)user_ctx;
  if (info->abi_version != SIRCL_P2P_CHANNEL_ABI_VERSION || info->struct_size < sizeof(*info)) {
    ep_put_error(err, len, "sirclEpDispatch: incompatible libsircl P2P bridge ABI (%u)", info->abi_version);
    return ncclInvalidUsage;
  }
  ep_coop_entry entry;
  ncclResult_t prep = ep_prepare_kernels(info, "sirclEpDispatch", &entry, err, len);
  if (prep != ncclSuccess) return prep;

  if (c->max_tokens < 1 || c->num_tokens < 0 || c->num_tokens > c->max_tokens) {
    ep_put_error(err, len, "sirclEpDispatch: invalid num_tokens=%d max_tokens=%d", c->num_tokens, c->max_tokens);
    return ncclInvalidArgument;
  }
  if (c->hidden_bytes < EP_PACK || (c->hidden_bytes % EP_PACK) != 0 || c->hidden_bytes > (size_t)INT32_MAX) {
    ep_put_error(err, len, "sirclEpDispatch: hidden_bytes=%zu must be a positive multiple of 16", c->hidden_bytes);
    return ncclInvalidArgument;
  }
  if (c->top_k < 1 || c->top_k > SCCL_EP_MAX_TOPK) {
    ep_put_error(err, len, "sirclEpDispatch: top_k=%d must be in 1..%d", c->top_k, SCCL_EP_MAX_TOPK);
    return ncclInvalidArgument;
  }
  if (c->num_experts < info->world || (c->num_experts % info->world) != 0) {
    ep_put_error(err, len, "sirclEpDispatch: num_experts=%d must be a positive multiple of world=%d", c->num_experts,
                 info->world);
    return ncclInvalidArgument;
  }
  uint64_t wire_row = ep_round_up((uint64_t)c->hidden_bytes + (uint64_t)c->top_k * 8u, EP_PACK);
  if (wire_row > info->slot_bytes || wire_row > UINT32_MAX) {
    ep_put_error(err, len, "sirclEpDispatch: wire row (%" PRIu64 " bytes) exceeds SIRCL_P2P_SLOT_BYTES (%" PRIu64 ")",
                 wire_row, info->slot_bytes);
    return ncclInvalidArgument;
  }
  size_t need = sirclEpWorkspaceBytes(info->world, c->max_tokens, c->hidden_bytes);
  if (!c->workspace || c->workspace_bytes < need || ((uintptr_t)c->workspace % EP_PACK) != 0) {
    ep_put_error(err, len, "sirclEpDispatch: workspace must be 16-byte aligned and at least %zu bytes (got %zu)", need,
                 c->workspace_bytes);
    return ncclInvalidArgument;
  }
  if (!c->hidden_out || !c->topk_ids_out || !c->topk_weights_out || ((uintptr_t)c->hidden_out % EP_PACK) != 0) {
    ep_put_error(err, len, "sirclEpDispatch: output buffers must be non-NULL and hidden_out 16-byte aligned");
    return ncclInvalidArgument;
  }
  if (c->num_tokens > 0 &&
      (!c->hidden_in || !c->topk_ids_in || !c->topk_weights_in || ((uintptr_t)c->hidden_in % EP_PACK) != 0)) {
    ep_put_error(err, len, "sirclEpDispatch: input buffers must be non-NULL and hidden_in 16-byte aligned");
    return ncclInvalidArgument;
  }

  sccl_ep_args a;
  ep_fill_common(info, &a, c->workspace, c->num_tokens, c->max_tokens, c->hidden_bytes, c->top_k, c->num_experts,
                 (uint32_t)wire_row);
  a.hidden_in = (sccl_CUdeviceptr)(uintptr_t)c->hidden_in;
  a.topk_ids_in = (sccl_CUdeviceptr)(uintptr_t)c->topk_ids_in;
  a.topk_weights_in = (sccl_CUdeviceptr)(uintptr_t)c->topk_weights_in;
  a.hidden_out = (sccl_CUdeviceptr)(uintptr_t)c->hidden_out;
  a.topk_ids_out = (sccl_CUdeviceptr)(uintptr_t)c->topk_ids_out;
  a.topk_weights_out = (sccl_CUdeviceptr)(uintptr_t)c->topk_weights_out;
  a.recv_counts_out = (sccl_CUdeviceptr)(uintptr_t)c->recv_counts_out;

  sccl_CUresult r = sccl_ep_kp_launch_cooperative(entry.dispatch_fn, &a, (unsigned)(2 * info->world), SCCL_EP_THREADS,
                                                  c->stream);
  if (r != SCCL_CUDA_SUCCESS) {
    ep_put_error(err, len, "launching sircl_ep_dispatch: %s", sccl_cuda_result_text(r));
    if (faulted) *faulted = 1;
    return ncclUnhandledCudaError;
  }
  return ncclSuccess;
}

ncclResult_t sirclEpDispatch(const void *hidden_in, const int *topk_ids_in, const float *topk_weights_in,
                             void *hidden_out, int *topk_ids_out, float *topk_weights_out, int *recv_counts_out,
                             void *workspace, size_t workspace_bytes, int num_tokens, int max_tokens,
                             size_t hidden_bytes, int top_k, int num_experts, ncclComm_t comm, cudaStream_t stream) {
  ep_dispatch_ctx ctx = {
      hidden_in,      topk_ids_in,    topk_weights_in, hidden_out,  topk_ids_out, topk_weights_out,
      recv_counts_out, workspace,     workspace_bytes, num_tokens,  max_tokens,   hidden_bytes,
      top_k,          num_experts,    (sccl_CUstream)stream,
  };
  ep_p2p_exec_fn exec = ep_resolve_p2p_exec();
  if (!exec) return ncclSystemError;
  return exec(comm, stream, "sirclEpDispatch", ncclUint8, 3, 1, SIRCL_P2P_EXT_OP_0, ep_dispatch_cb, &ctx);
}

typedef struct {
  const void *expert_out_in;
  void *hidden_out;
  void *workspace;
  size_t workspace_bytes;
  int num_tokens;
  int max_tokens;
  size_t hidden_dim;
  ncclDataType_t datatype;
  sccl_CUstream stream;
} ep_combine_ctx;

static ncclResult_t ep_combine_cb(const sircl_p2p_channel_info *info, void *user_ctx, char *err, size_t len,
                                  int *faulted) {
  const ep_combine_ctx *c = (const ep_combine_ctx *)user_ctx;
  if (info->abi_version != SIRCL_P2P_CHANNEL_ABI_VERSION || info->struct_size < sizeof(*info)) {
    ep_put_error(err, len, "sirclEpCombine: incompatible libsircl P2P bridge ABI (%u)", info->abi_version);
    return ncclInvalidUsage;
  }
  ep_coop_entry entry;
  ncclResult_t prep = ep_prepare_kernels(info, "sirclEpCombine", &entry, err, len);
  if (prep != ncclSuccess) return prep;

  int dt = -1;
  size_t elem_bytes = 0;
  if (c->datatype == ncclFloat32) {
    dt = SCCL_EP_DT_F32;
    elem_bytes = 4;
  } else if (c->datatype == ncclFloat16) {
    dt = SCCL_EP_DT_F16;
    elem_bytes = 2;
  } else if (c->datatype == ncclBfloat16) {
    dt = SCCL_EP_DT_BF16;
    elem_bytes = 2;
  } else {
    ep_put_error(err, len, "sirclEpCombine: unsupported datatype %d (expected float32, float16, or bfloat16)",
                 (int)c->datatype);
    return ncclInvalidArgument;
  }
  if (c->max_tokens < 1 || c->num_tokens < 0 || c->num_tokens > c->max_tokens) {
    ep_put_error(err, len, "sirclEpCombine: invalid num_tokens=%d max_tokens=%d", c->num_tokens, c->max_tokens);
    return ncclInvalidArgument;
  }
  if (c->hidden_dim == 0 || c->hidden_dim > (size_t)INT32_MAX / elem_bytes) {
    ep_put_error(err, len, "sirclEpCombine: invalid hidden_dim=%zu", c->hidden_dim);
    return ncclInvalidArgument;
  }
  size_t hidden_bytes = c->hidden_dim * elem_bytes;
  if (hidden_bytes < EP_PACK || (hidden_bytes % EP_PACK) != 0 || hidden_bytes > info->slot_bytes) {
    ep_put_error(err, len, "sirclEpCombine: hidden_bytes=%zu must be a positive multiple of 16 within slot bytes",
                 hidden_bytes);
    return ncclInvalidArgument;
  }
  size_t need = sirclEpWorkspaceBytes(info->world, c->max_tokens, hidden_bytes);
  if (!c->workspace || c->workspace_bytes < need || ((uintptr_t)c->workspace % EP_PACK) != 0) {
    ep_put_error(err, len, "sirclEpCombine: workspace must be 16-byte aligned and at least %zu bytes (got %zu)", need,
                 c->workspace_bytes);
    return ncclInvalidArgument;
  }
  if (!c->expert_out_in || ((uintptr_t)c->expert_out_in % EP_PACK) != 0) {
    ep_put_error(err, len, "sirclEpCombine: expert_out_in must be non-NULL and 16-byte aligned");
    return ncclInvalidArgument;
  }
  if (c->num_tokens > 0 && (!c->hidden_out || ((uintptr_t)c->hidden_out % EP_PACK) != 0)) {
    ep_put_error(err, len, "sirclEpCombine: hidden_out must be non-NULL and 16-byte aligned");
    return ncclInvalidArgument;
  }

  sccl_ep_args a;
  ep_fill_common(info, &a, c->workspace, c->num_tokens, c->max_tokens, hidden_bytes, 0, 0, (uint32_t)hidden_bytes);
  a.hidden_in = (sccl_CUdeviceptr)(uintptr_t)c->expert_out_in;
  a.hidden_out = (sccl_CUdeviceptr)(uintptr_t)c->hidden_out;

  sccl_CUresult r = sccl_ep_kp_launch_cooperative(entry.combine_xfer_fn, &a, (unsigned)(2 * info->world),
                                                  SCCL_EP_THREADS, c->stream);
  if (r != SCCL_CUDA_SUCCESS) {
    ep_put_error(err, len, "launching sircl_ep_combine_xfer: %s", sccl_cuda_result_text(r));
    if (faulted) *faulted = 1;
    return ncclUnhandledCudaError;
  }
  if (c->num_tokens > 0) {
    unsigned grid = c->num_tokens < 64 ? (unsigned)c->num_tokens : 64u;
    r = sccl_ep_kp_launch(entry.combine_reduce_fn[dt], &a, grid, SCCL_EP_THREADS, c->stream);
    if (r != SCCL_CUDA_SUCCESS) {
      ep_put_error(err, len, "launching sircl_ep_combine_reduce: %s", sccl_cuda_result_text(r));
      if (faulted) *faulted = 1;
      return ncclUnhandledCudaError;
    }
  }
  return ncclSuccess;
}

ncclResult_t sirclEpCombine(const void *expert_out_in, void *hidden_out, void *workspace, size_t workspace_bytes,
                            int num_tokens, int max_tokens, size_t hidden_dim, ncclDataType_t datatype,
                            ncclComm_t comm, cudaStream_t stream) {
  ep_combine_ctx ctx = {
      expert_out_in, hidden_out, workspace, workspace_bytes, num_tokens,
      max_tokens,    hidden_dim, datatype,  (sccl_CUstream)stream,
  };
  ep_p2p_exec_fn exec = ep_resolve_p2p_exec();
  if (!exec) return ncclSystemError;
  return exec(comm, stream, "sirclEpCombine", datatype, 3, 1, SIRCL_P2P_EXT_OP_1, ep_combine_cb, &ctx);
}
