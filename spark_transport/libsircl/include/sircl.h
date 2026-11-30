#ifndef LIBSIRCL_H
#define LIBSIRCL_H
#include <stddef.h>
#include "nccl.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Stable capability description (JSON); no communicator or hardware access. */
const char *sirclGetInfo(void);
/* The flag-wait limit of a communicator's later launches: "startup"
 * (SIRCL_STARTUP_WAIT_S, default 600 s: peers may lag while they compile,
 * warm up or capture graphs) or "serving" (SIRCL_SERVING_WAIT_S, default 20 s:
 * a longer lag means a failed peer). Applies to eager launches and graph
 * replays from the next launch on. Every rank sets the same regime. */
ncclResult_t sirclSetWaitRegime(ncclComm_t comm, const char *regime);
/* The communicator's receipt (JSON, schema libsircl-receipt/v1): what carried
 * each call, refusals and native counters. Writes at most `length` bytes
 * including the terminator; *needed receives the size this call's receipt
 * needs. The receipt is made at each call from live counters, so it may grow
 * between a call that sizes it and the next: the output is whole only when
 * *needed <= length, and a caller retries with a larger buffer otherwise. */
ncclResult_t sirclGetReceipt(ncclComm_t comm, char *out, size_t length, size_t *needed);
/* Note: MoE-specific SIRCL-EP entry points (sirclEpWorkspaceBytes, sirclEpDispatch,
 * sirclEpCombine) live in the companion libsircl_ep.so library (see sircl_ep.h), keeping
 * libnccl.so.2 (libsircl.so) strictly pure NCCL + generic P2P/alltoall. */
#ifdef __cplusplus
}
#endif
#endif
