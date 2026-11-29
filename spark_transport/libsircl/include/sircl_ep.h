/* Companion SIRCL-EP library (libsircl_ep.so): GPU-driven dynamic variable-length
 * MoE token dispatch and combine over libsircl's point-to-point RDMA channels.
 *
 * Kept separate from libnccl.so.2 (libsircl.so) so the core NCCL transport stays
 * 100% engine- and MoE-agnostic. Links against libnccl.so.2 via the generic
 * sirclP2pChannelExec bridge. */
#ifndef LIBSIRCL_EP_H
#define LIBSIRCL_EP_H

#include <stddef.h>

#include "nccl.h"

#ifdef __cplusplus
extern "C" {
#endif

size_t sirclEpWorkspaceBytes(int world, int max_tokens, size_t hidden_bytes);

ncclResult_t sirclEpDispatch(const void *hidden_in, const int *topk_ids_in, const float *topk_weights_in,
                             void *hidden_out, int *topk_ids_out, float *topk_weights_out, int *recv_counts_out,
                             void *workspace, size_t workspace_bytes, int num_tokens, int max_tokens,
                             size_t hidden_bytes, int top_k, int num_experts, ncclComm_t comm, cudaStream_t stream);

ncclResult_t sirclEpCombine(const void *expert_out_in, void *hidden_out, void *workspace, size_t workspace_bytes,
                            int num_tokens, int max_tokens, size_t hidden_dim, ncclDataType_t datatype,
                            ncclComm_t comm, cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif
