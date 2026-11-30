/* Shared device-side point-to-point channel protocol constants and helpers used by
 * both the core point-to-point pack (kernels/sircl_p2p.cu) and the companion
 * SIRCL-EP pack (kernels/sircl_ep.cu). */
#ifndef SIRCL_P2P_COMMON_CUH
#define SIRCL_P2P_COMMON_CUH

#include <stdint.h>

#include "sircl_common.cuh"

namespace sircl_p2p {

using namespace sircl;

constexpr int kLine = 128;
constexpr int kWaitLimitUs = 0;
constexpr int kErrorTag = 1;
constexpr int kErrorPeer = 2;
constexpr int kErrorLane = 3;
constexpr int kErrorKind = 4;
constexpr int kErrorExpected = 5;
constexpr int kErrorGot = 6;
constexpr int kPoison = 7;
constexpr uint32_t kKindFlag = 1;
constexpr uint32_t kKindSlot = 2;
constexpr uint32_t kKindSize = 3;
constexpr uint32_t kNoLane = 255;
constexpr uint32_t kLast = 1u << 31;
constexpr uint32_t kPollsPerPoisonCheck = 64;

/* Spin until the word equals `expected` (system-scope acquire loads): 0 on a match, 1 after `limit_us`
 * microseconds (0: no limit), 2 as soon as the poison word is nonzero. */
__device__ __forceinline__ uint32_t wait_eq_or_poison(uint64_t addr, uint32_t expected, uint64_t poison,
                                                      uint32_t limit_us) {
  const bool timed = limit_us != 0;
  const uint64_t budget = (uint64_t)limit_us * 1000u;
  const uint64_t start = globaltimer();
  uint32_t polls = 0;
  for (;;) {
    if (ld_acquire_sys(addr) == expected) return 0;
    polls += 1;
    if (polls & (kPollsPerPoisonCheck - 1)) continue;
    if (ld_relaxed_sys(poison) != 0) return 2;
    if ((polls & (kPollsPerClockCheck - 1)) || !timed) continue;
    if (globaltimer() - start >= budget) return 1;
  }
}

/* Spin until the counter reaches `target` ((int32)(value - target) >= 0, so counters may wrap), with the
 * results and limits of wait_eq_or_poison. */
__device__ __forceinline__ uint32_t wait_ge_or_poison(uint64_t addr, uint32_t target, uint64_t poison,
                                                      uint32_t limit_us) {
  const bool timed = limit_us != 0;
  const uint64_t budget = (uint64_t)limit_us * 1000u;
  const uint64_t start = globaltimer();
  uint32_t polls = 0;
  for (;;) {
    if ((int32_t)(ld_acquire_sys(addr) - target) >= 0) return 0;
    polls += 1;
    if (polls & (kPollsPerPoisonCheck - 1)) continue;
    if (ld_relaxed_sys(poison) != 0) return 2;
    if ((polls & (kPollsPerClockCheck - 1)) || !timed) continue;
    if (globaltimer() - start >= budget) return 1;
  }
}

/* The failure record: every detail word, then the tag, then the poison word, each step after a fence. */
__device__ __forceinline__ void fail(uint64_t ctrl, int32_t peer, uint32_t lane, uint32_t kind, uint32_t tag,
                                     uint32_t expected, uint32_t got) {
  st_relaxed_sys(ctrl + 4 * kErrorPeer, (uint32_t)peer);
  st_relaxed_sys(ctrl + 4 * kErrorLane, lane);
  st_relaxed_sys(ctrl + 4 * kErrorKind, kind);
  st_relaxed_sys(ctrl + 4 * kErrorExpected, expected);
  st_relaxed_sys(ctrl + 4 * kErrorGot, got);
  fence_sc_sys();
  st_relaxed_sys(ctrl + 4 * kErrorTag, tag);
  fence_sc_sys();
  st_relaxed_sys(ctrl + 4 * kPoison, 1u);
}

/* Copy `packs` packs from `src` to `dst`, U packs per thread per pass with the loads of a pass issued
 * together; kSystem reads pinned host memory at system scope. */
template <int U, bool kSystem>
__device__ __forceinline__ void copy_packs(uint64_t src, uint64_t dst, int32_t packs) {
  const int32_t threads = (int32_t)blockDim.x;
  const int32_t thread = (int32_t)threadIdx.x;
  const int32_t last = packs - 1;
  for (int32_t base = 0; base < packs; base += U * threads) {
    uint4 words[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int32_t index = min(base + u * threads + thread, last);
      const uint64_t at = src + (uint64_t)index * kPackBytes;
      words[u] = kSystem ? ld_relaxed_sys_v4(at) : ld_global_v4(at);
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int32_t index = base + u * threads + thread;
      if (index < packs) st_global_v4(dst + (uint64_t)index * kPackBytes, words[u]);
    }
  }
}

}  // namespace sircl_p2p

#endif
