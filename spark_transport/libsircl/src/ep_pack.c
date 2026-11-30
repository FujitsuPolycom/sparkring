/* Companion SIRCL-EP kernel pack loader (ep_pack.h). Embeds sccl_ep_fatbin
 * compiled from kernels/sircl_ep.cu into libsircl_ep.so. */
#define _GNU_SOURCE
#include "ep_pack.h"

#include <pthread.h>
#include <stdio.h>
#include <string.h>

extern const unsigned char sccl_ep_fatbin[];
extern const char sccl_ep_fatbin_sha256[];

#ifndef SCCL_PACK_ARCHITECTURES
#define SCCL_PACK_ARCHITECTURES "sm_120 sm_121 compute_120"
#endif

enum { EP_MAX_CONTEXTS = 16 };

typedef struct {
  sccl_CUcontext ctx;
  sccl_CUmodule module;
  sccl_CUfunction dispatch;
  sccl_CUfunction combine_xfer;
  sccl_CUfunction combine_reduce[SCCL_EP_DT_COUNT];
} ep_loaded_pack;

static pthread_mutex_t ep_lock = PTHREAD_MUTEX_INITIALIZER;
static ep_loaded_pack ep_packs[EP_MAX_CONTEXTS];
static int ep_npacks;
static _Thread_local char ep_error_text[256];

static const char *const ep_dt_names[SCCL_EP_DT_COUNT] = {"f32", "f16", "bf16"};

const char *sccl_ep_kp_error(void) { return ep_error_text; }
const char *sccl_ep_kp_hash(void) { return sccl_ep_fatbin_sha256; }

static ep_loaded_pack *ep_find(sccl_CUcontext ctx) {
  for (int i = 0; i < ep_npacks; ++i)
    if (ep_packs[i].ctx == ctx) return &ep_packs[i];
  return NULL;
}

int sccl_ep_kp_load(sccl_CUcontext ctx) {
  const sccl_cuda *cu = sccl_cuda_get();
  if (!cu) {
    snprintf(ep_error_text, sizeof ep_error_text, "%s", sccl_cuda_error());
    return -1;
  }
  pthread_mutex_lock(&ep_lock);
  if (ep_find(ctx)) {
    pthread_mutex_unlock(&ep_lock);
    return 0;
  }
  if (ep_npacks == EP_MAX_CONTEXTS) {
    pthread_mutex_unlock(&ep_lock);
    snprintf(ep_error_text, sizeof ep_error_text, "EP kernel pack loaded in %d contexts already", EP_MAX_CONTEXTS);
    return -1;
  }
  ep_loaded_pack *p = &ep_packs[ep_npacks];
  memset(p, 0, sizeof *p);
  sccl_CUresult r = cu->CtxPushCurrent(ctx);
  if (r != SCCL_CUDA_SUCCESS) {
    pthread_mutex_unlock(&ep_lock);
    snprintf(ep_error_text, sizeof ep_error_text, "cuCtxPushCurrent: %s", sccl_cuda_result_text(r));
    return -1;
  }
  r = cu->ModuleLoadData(&p->module, sccl_ep_fatbin);
  int failed = r != SCCL_CUDA_SUCCESS;
  if (failed)
    snprintf(ep_error_text, sizeof ep_error_text, "loading the EP kernel pack (built for %s): %s",
             SCCL_PACK_ARCHITECTURES, sccl_cuda_result_text(r));

  static const char *const names[2] = {"sircl_ep_dispatch", "sircl_ep_combine_xfer"};
  sccl_CUfunction *dsts[2] = {&p->dispatch, &p->combine_xfer};
  for (int i = 0; !failed && i < 2; ++i) {
    r = cu->ModuleGetFunction(dsts[i], p->module, names[i]);
    if (r != SCCL_CUDA_SUCCESS) {
      failed = 1;
      snprintf(ep_error_text, sizeof ep_error_text, "EP pack has no entry %s: %s", names[i], sccl_cuda_result_text(r));
    }
  }
  for (int d = 0; !failed && d < SCCL_EP_DT_COUNT; ++d) {
    char name[64];
    snprintf(name, sizeof name, "sircl_ep_combine_reduce_%s", ep_dt_names[d]);
    r = cu->ModuleGetFunction(&p->combine_reduce[d], p->module, name);
    if (r != SCCL_CUDA_SUCCESS) {
      failed = 1;
      snprintf(ep_error_text, sizeof ep_error_text, "EP pack has no entry %s: %s", name, sccl_cuda_result_text(r));
    }
  }
  if (failed && p->module) cu->ModuleUnload(p->module);
  sccl_CUcontext popped;
  cu->CtxPopCurrent(&popped);
  if (!failed) {
    p->ctx = ctx;
    ++ep_npacks;
  }
  pthread_mutex_unlock(&ep_lock);
  return failed ? -1 : 0;
}

int sccl_ep_kp_functions(sccl_CUcontext ctx, sccl_CUfunction *dispatch, sccl_CUfunction *combine_xfer,
                         sccl_CUfunction reduce[SCCL_EP_DT_COUNT]) {
  pthread_mutex_lock(&ep_lock);
  ep_loaded_pack *p = ep_find(ctx);
  if (p) {
    *dispatch = p->dispatch;
    *combine_xfer = p->combine_xfer;
    for (int d = 0; d < SCCL_EP_DT_COUNT; ++d) reduce[d] = p->combine_reduce[d];
  }
  pthread_mutex_unlock(&ep_lock);
  if (!p) {
    snprintf(ep_error_text, sizeof ep_error_text, "the EP kernel pack is not loaded in this context");
    return -1;
  }
  return 0;
}

sccl_CUresult sccl_ep_kp_launch(sccl_CUfunction function, const sccl_ep_args *args, unsigned grid, unsigned threads,
                                sccl_CUstream stream) {
  const sccl_cuda *cu = sccl_cuda_get();
  sccl_ep_args a = *args;
  void *params[] = {&a};
  return cu->LaunchKernel(function, grid, 1, 1, threads, 1, 1, 0, stream, params, NULL);
}

sccl_CUresult sccl_ep_kp_launch_cooperative(sccl_CUfunction function, const sccl_ep_args *args, unsigned grid,
                                            unsigned threads, sccl_CUstream stream) {
  const sccl_cuda *cu = sccl_cuda_get();
  if (!cu || !cu->LaunchCooperativeKernel) return 801; /* CUDA_ERROR_NOT_SUPPORTED */
  sccl_ep_args a = *args;
  void *params[] = {&a};
  return cu->LaunchCooperativeKernel(function, grid, 1, 1, threads, 1, 1, 0, stream, params);
}
