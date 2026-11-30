/* Generic, MoE-agnostic P2P channel execution bridge exported by libsircl
 * (libnccl.so.2) for companion kernel libraries (such as libsircl_ep.so).
 *
 * Companion libraries execute custom CUDA kernels over a communicator's
 * existing SIRCL P2P channels without duplicating communicator locking,
 * teardown safety, CUDA-graph capture tracking, peer-channel health checks,
 * or error reporting (ncclGetLastError). The bridge carries an explicit ABI
 * version and struct size so mismatched companions fail closed. */
#ifndef LIBSIRCL_P2P_BRIDGE_H
#define LIBSIRCL_P2P_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#include "nccl.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SIRCL_P2P_CHANNEL_ABI_VERSION 1u

/* Optional generic receipt counter slot passed to sirclP2pChannelExec:
 * 0 = none, 1 = companion op counter 0, 2 = companion op counter 1. */
enum {
  SIRCL_P2P_EXT_OP_NONE = 0,
  SIRCL_P2P_EXT_OP_0 = 1,
  SIRCL_P2P_EXT_OP_1 = 2
};

typedef struct {
  uint32_t abi_version;
  uint32_t struct_size;
  void *cuda_ctx;
  int device;
  int world;
  int rank;
  int lanes;
  uint32_t slots;
  uint64_t slot_bytes;
  uint64_t p2p_dev;
  uint64_t p2p_counters;
  uint64_t layout_control;
  uint64_t layout_block;
  uint64_t recv_off;
  uint64_t send_off;
  uint64_t flag_off;
  uint64_t desc_off;
  uint64_t ready_off;
  uint64_t consumed_off;
  uint64_t sent_off;
  int capturing;
} sircl_p2p_channel_info;

/* Callback invoked while the communicator is acquired and inside begin_call /
 * end_call on `stream` (with the communicator's CUDA context current).
 * On error, write a diagnostic to `err` and set `*faulted = 1` if a device
 * launch failed and the P2P channels should be marked faulted. */
typedef ncclResult_t (*sircl_p2p_channel_fn)(const sircl_p2p_channel_info *info, void *user_ctx, char *err,
                                             size_t err_len, int *faulted);

ncclResult_t sirclP2pChannelExec(ncclComm_t comm, cudaStream_t stream, const char *op_name, ncclDataType_t datatype,
                                 int min_world, int require_all_peers, unsigned counter_slot,
                                 sircl_p2p_channel_fn fn, void *user_ctx);

#ifdef __cplusplus
}
#endif

#endif
