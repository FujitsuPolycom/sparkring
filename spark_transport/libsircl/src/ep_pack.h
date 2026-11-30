/* Companion SIRCL-EP kernel pack loader (embedded in libsircl_ep.so from
 * kernels/sircl_ep.cu). Kept strictly out of libnccl.so.2 (libsircl.so). */
#ifndef SCCL_EP_PACK_H
#define SCCL_EP_PACK_H

#include <stdint.h>

#include "cuda_api.h"

enum {
  SCCL_EP_DT_F32 = 0,
  SCCL_EP_DT_F16 = 1,
  SCCL_EP_DT_BF16 = 2,
  SCCL_EP_DT_COUNT = 3,
  SCCL_EP_THREADS = 256,
  SCCL_EP_MAX_TOPK = 16,
  SCCL_EP_MAX_WORLD = 8
};

/* Mirrors sircl_ep::EpParams in kernels/sircl_ep.cu (200 bytes). */
typedef struct {
  uint64_t hidden_in, topk_ids_in, topk_weights_in;
  uint64_t hidden_out, topk_ids_out, topk_weights_out;
  uint64_t recv_counts_out, workspace;
  uint64_t p2p_dev, p2p_counters;
  uint64_t layout_control, layout_block, slot_bytes;
  uint64_t recv_off, send_off, flag_off, desc_off, ready_off, consumed_off, sent_off;
  int32_t world, rank, num_tokens, max_tokens, hidden_bytes, top_k, num_experts;
  uint32_t slots, lanes, wire_row_bytes;
} sccl_ep_args;
_Static_assert(sizeof(sccl_ep_args) == 200, "sccl_ep_args must match kernels/sircl_ep.cu EpParams");

int sccl_ep_kp_load(sccl_CUcontext ctx);
int sccl_ep_kp_functions(sccl_CUcontext ctx, sccl_CUfunction *dispatch, sccl_CUfunction *combine_xfer,
                         sccl_CUfunction reduce[SCCL_EP_DT_COUNT]);
sccl_CUresult sccl_ep_kp_launch(sccl_CUfunction function, const sccl_ep_args *args, unsigned grid, unsigned threads,
                                sccl_CUstream stream);
sccl_CUresult sccl_ep_kp_launch_cooperative(sccl_CUfunction function, const sccl_ep_args *args, unsigned grid,
                                            unsigned threads, sccl_CUstream stream);
const char *sccl_ep_kp_hash(void);
const char *sccl_ep_kp_error(void);

#endif
