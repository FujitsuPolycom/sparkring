#!/usr/bin/env python3
"""CPU hardening tests for libsircl P0 fixes (runs on Linux/WSL without nvcc or GPU).

Builds a temporary host test shared library from the real libsircl C sources (api.c,
engine.c, bootstrap.c, cuda_api.c, transport/*) plus a minimal kernel-pack stub and
tests/fake_cuda.c, then exercises:

1. CUDA-graph-only communicator abort quarantine (GPU UAF prevention: ever_captured).
2. ncclGroupStart/End mixed P2P + collective ordering guard (ncclInvalidUsage on
   collective after queued P2P; collective before P2P still succeeds).
3. SIRCL-EP cooperative launch verification (cuLaunchCooperativeKernel used when
   co-residency holds; fail-closed ncclInvalidUsage when cooperative launch is
   unsupported or SM occupancy cannot co-schedule 2 * world CTAs).
4. Growable JSON receipt formatting and atomic wait-regime transitions.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

KP_STUB_C = r"""
#include "kernelpack.h"
#include <stdint.h>

static const char stub_hash[] = "0000000000000000000000000000000000000000000000000000000000000000";
static int dummy_fn_tok;

const char *sccl_kp_error(void) { return "no error"; }
const char *sccl_kp_hash(void) { return stub_hash; }
const char *sccl_kp_fold_hash(void) { return stub_hash; }
const char *sccl_kp_links_hash(void) { return stub_hash; }
const char *sccl_kp_p2p_hash(void) { return stub_hash; }

int sccl_kp_load(sccl_CUcontext ctx) { (void)ctx; return 0; }
void sccl_kp_release(sccl_CUcontext ctx, int unload) { (void)ctx; (void)unload; }

int sccl_kp_function(sccl_CUcontext ctx, int kind, int dtype, int world, sccl_CUfunction *out) {
  (void)ctx; (void)kind; (void)dtype; (void)world;
  *out = (sccl_CUfunction)&dummy_fn_tok;
  return 0;
}
int sccl_kp_fold_function(sccl_CUcontext ctx, int datatype, int op, sccl_CUfunction *out) {
  (void)ctx; (void)datatype; (void)op;
  *out = (sccl_CUfunction)&dummy_fn_tok;
  return 0;
}
int sccl_kp_premul_function(sccl_CUcontext ctx, int datatype, sccl_CUfunction *out) {
  (void)ctx; (void)datatype;
  *out = (sccl_CUfunction)&dummy_fn_tok;
  return 0;
}
int sccl_kp_chain_function(sccl_CUcontext ctx, int dtype, int unroll, sccl_CUfunction *out) {
  (void)ctx; (void)dtype; (void)unroll;
  *out = (sccl_CUfunction)&dummy_fn_tok;
  return 0;
}
int sccl_kp_link_function(sccl_CUcontext ctx, int kind, int dtype, int unroll, sccl_CUfunction *out) {
  (void)ctx; (void)kind; (void)dtype; (void)unroll;
  *out = (sccl_CUfunction)&dummy_fn_tok;
  return 0;
}
int sccl_kp_ring_reduce_two_pass_function(sccl_CUcontext ctx, int dtype, int unroll, sccl_CUfunction *out) {
  (void)ctx; (void)dtype; (void)unroll;
  *out = (sccl_CUfunction)&dummy_fn_tok;
  return 0;
}
int sccl_kp_ring_exchange_function(sccl_CUcontext ctx, int unroll, sccl_CUfunction *out) {
  (void)ctx; (void)unroll;
  *out = (sccl_CUfunction)&dummy_fn_tok;
  return 0;
}
int sccl_kp_ring_exchange_reduce_function(sccl_CUcontext ctx, int dtype, int unroll, sccl_CUfunction *out) {
  (void)ctx; (void)dtype; (void)unroll;
  *out = (sccl_CUfunction)&dummy_fn_tok;
  return 0;
}
int sccl_kp_p2p_function(sccl_CUcontext ctx, int send, int unroll, sccl_CUfunction *out) {
  (void)ctx; (void)send; (void)unroll;
  *out = (sccl_CUfunction)&dummy_fn_tok;
  return 0;
}

sccl_CUresult sccl_kp_launch_allreduce(sccl_CUfunction f, int alg, const sccl_allreduce_args *a,
                                       unsigned g, unsigned t, sccl_CUstream s) {
  (void)f; (void)alg; (void)a; (void)g; (void)t; (void)s; return 0;
}
sccl_CUresult sccl_kp_launch_allgather(sccl_CUfunction f, const sccl_allgather_args *a,
                                       unsigned g, unsigned t, sccl_CUstream s) {
  (void)f; (void)a; (void)g; (void)t; (void)s; return 0;
}
sccl_CUresult sccl_kp_launch_scatter(sccl_CUfunction f, const sccl_scatter_args *a,
                                     unsigned g, unsigned t, sccl_CUstream s) {
  (void)f; (void)a; (void)g; (void)t; (void)s; return 0;
}
sccl_CUresult sccl_kp_launch_fold(sccl_CUfunction f, uint64_t r, int64_t p, uint64_t o,
                                  int64_t c, int32_t w, unsigned g, unsigned t, sccl_CUstream s) {
  (void)f; (void)r; (void)p; (void)o; (void)c; (void)w; (void)g; (void)t; (void)s; return 0;
}
sccl_CUresult sccl_kp_launch_premul(sccl_CUfunction f, uint64_t in, uint64_t out, int64_t c,
                                    uint64_t sv, uint64_t sp, int32_t is_dev, unsigned g, unsigned t, sccl_CUstream s) {
  (void)f; (void)in; (void)out; (void)c; (void)sv; (void)sp; (void)is_dev; (void)g; (void)t; (void)s; return 0;
}
sccl_CUresult sccl_kp_launch_chain(sccl_CUfunction f, const sccl_chain_args *a,
                                   unsigned g, unsigned t, sccl_CUstream s) {
  (void)f; (void)a; (void)g; (void)t; (void)s; return 0;
}
sccl_CUresult sccl_kp_launch_link(sccl_CUfunction f, const sccl_link_args *a,
                                  unsigned g, unsigned t, sccl_CUstream s) {
  (void)f; (void)a; (void)g; (void)t; (void)s; return 0;
}
sccl_CUresult sccl_kp_launch_p2p(sccl_CUfunction f, const sccl_p2p_args *a,
                                 unsigned g, unsigned t, sccl_CUstream s) {
  (void)f; (void)a; (void)g; (void)t; (void)s; return 0;
}
"""

EP_PACK_STUB_C = r"""
#include "ep_pack.h"

static const char stub_hash[] = "0000000000000000000000000000000000000000000000000000000000000000";
static int dummy_ep_tok;

const char *sccl_ep_kp_error(void) { return "no error"; }
const char *sccl_ep_kp_hash(void) { return stub_hash; }
int sccl_ep_kp_load(sccl_CUcontext ctx) { (void)ctx; return 0; }
int sccl_ep_kp_functions(sccl_CUcontext ctx, sccl_CUfunction *dispatch, sccl_CUfunction *combine_xfer,
                         sccl_CUfunction reduce[SCCL_EP_DT_COUNT]) {
  (void)ctx;
  *dispatch = (sccl_CUfunction)&dummy_ep_tok;
  *combine_xfer = (sccl_CUfunction)&dummy_ep_tok;
  for (int d = 0; d < SCCL_EP_DT_COUNT; ++d) reduce[d] = (sccl_CUfunction)&dummy_ep_tok;
  return 0;
}
sccl_CUresult sccl_ep_kp_launch(sccl_CUfunction f, const sccl_ep_args *a,
                                unsigned g, unsigned t, sccl_CUstream s) {
  const sccl_cuda *cu = sccl_cuda_get();
  sccl_ep_args copy = *a;
  void *params[] = {&copy};
  return cu->LaunchKernel(f, g, 1, 1, t, 1, 1, 0, s, params, NULL);
}
sccl_CUresult sccl_ep_kp_launch_cooperative(sccl_CUfunction f, const sccl_ep_args *a,
                                            unsigned g, unsigned t, sccl_CUstream s) {
  const sccl_cuda *cu = sccl_cuda_get();
  if (!cu || !cu->LaunchCooperativeKernel) return 801;
  sccl_ep_args copy = *a;
  void *params[] = {&copy};
  return cu->LaunchCooperativeKernel(f, g, 1, 1, t, 1, 1, 0, s, params);
}
"""

WORKER_SCRIPT = r"""
import ctypes, json, os, sys
from pathlib import Path

mode, world, rank, uid_file, lib_path, ep_lib_path, fake_cuda_path = sys.argv[1:]
world, rank = int(world), int(rank)

fake_cuda = ctypes.CDLL(fake_cuda_path, mode=ctypes.RTLD_GLOBAL)
fake_cuda.sccl_fake_cuda_set_capture.argtypes = [ctypes.c_int]
fake_cuda.sccl_fake_cuda_coop_launches.restype = ctypes.c_int

lib = ctypes.CDLL(lib_path)
ep_lib = ctypes.CDLL(ep_lib_path)

class UniqueId(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_ubyte * 128)]

lib.ncclGetUniqueId.argtypes = [ctypes.POINTER(UniqueId)]
lib.ncclGetUniqueId.restype = ctypes.c_int
lib.ncclCommInitRank.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, UniqueId, ctypes.c_int]
lib.ncclCommInitRank.restype = ctypes.c_int
lib.ncclCommDestroy.argtypes = [ctypes.c_void_p]
lib.ncclCommDestroy.restype = ctypes.c_int
lib.ncclCommAbort.argtypes = [ctypes.c_void_p]
lib.ncclCommAbort.restype = ctypes.c_int
lib.ncclGetLastError.argtypes = [ctypes.c_void_p]
lib.ncclGetLastError.restype = ctypes.c_char_p
lib.ncclAllReduce.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p
]
lib.ncclAllReduce.restype = ctypes.c_int
lib.ncclSend.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
lib.ncclSend.restype = ctypes.c_int
lib.ncclRecv.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
lib.ncclRecv.restype = ctypes.c_int
lib.ncclGroupStart.argtypes = []
lib.ncclGroupStart.restype = ctypes.c_int
lib.ncclGroupEnd.argtypes = []
lib.ncclGroupEnd.restype = ctypes.c_int
lib.sirclSetWaitRegime.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
lib.sirclSetWaitRegime.restype = ctypes.c_int
lib.sirclGetReceipt.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
lib.sirclGetReceipt.restype = ctypes.c_int
ep_lib.sirclEpWorkspaceBytes.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_size_t]
ep_lib.sirclEpWorkspaceBytes.restype = ctypes.c_size_t
ep_lib.sirclEpDispatch.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_size_t,
    ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
]
ep_lib.sirclEpDispatch.restype = ctypes.c_int
ep_lib.sirclEpCombine.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
    ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
]
ep_lib.sirclEpCombine.restype = ctypes.c_int

uid = UniqueId()
uid_path = Path(uid_file)
if rank == 0:
    rc = lib.ncclGetUniqueId(ctypes.byref(uid))
    assert rc == 0, f"GetUniqueId failed: {rc}"
    tmp = uid_path.with_suffix(".tmp")
    tmp.write_bytes(ctypes.string_at(ctypes.byref(uid), 128))
    tmp.replace(uid_path)
else:
    import time
    while not uid_path.exists():
        time.sleep(0.01)
    raw_uid = uid_path.read_bytes()
    assert len(raw_uid) == 128
    ctypes.memmove(ctypes.byref(uid), raw_uid, 128)

comm = ctypes.c_void_p()
rc = lib.ncclCommInitRank(ctypes.byref(comm), world, uid, rank)
assert rc == 0, f"rank {rank} init failed: rc={rc} err={lib.ncclGetLastError(None)}"

def read_receipt(handle):
    need = ctypes.c_size_t(0)
    assert lib.sirclGetReceipt(handle, None, 0, ctypes.byref(need)) == 0
    buf = ctypes.create_string_buffer(need.value)
    assert lib.sirclGetReceipt(handle, buf, need.value, ctypes.byref(need)) == 0
    return json.loads(buf.value.decode("utf-8"))

if mode == "capture_abort":
    fake_cuda.sccl_fake_cuda_set_capture(1)
    # Graph-only communicator: call AllReduce only while capturing (never eagerly).
    rc = lib.ncclAllReduce(0x1000, 0x2000, 64, 7, 0, comm, 0x100)
    assert rc == 0, f"captured AllReduce failed: {rc} {lib.ncclGetLastError(comm)}"
    fake_cuda.sccl_fake_cuda_set_capture(0)
    # Wait until every rank has captured before any rank triggers ncclCommAbort (which propagates
    # a peer abort over the transport).
    import time
    (uid_path.parent / f"captured-{rank}").write_text("1")
    for r in range(world):
        while not (uid_path.parent / f"captured-{r}").exists():
            time.sleep(0.005)
    rc = lib.ncclCommAbort(comm)
    assert rc == 0, f"ncclCommAbort failed: {rc}"
    # Create a single-rank communicator to inspect quarantined_bytes (triggers quarantine_reclaim too).
    uid2 = UniqueId()
    assert lib.ncclGetUniqueId(ctypes.byref(uid2)) == 0
    comm2 = ctypes.c_void_p()
    assert lib.ncclCommInitRank(ctypes.byref(comm2), 1, uid2, 0) == 0
    receipt = read_receipt(comm2)
    assert receipt["quarantined_bytes"] > 0, f"expected quarantined_bytes > 0, got {receipt}"
    assert lib.ncclCommDestroy(comm2) == 0
    print(f"rank {rank}: capture_abort quarantined_bytes={receipt['quarantined_bytes']}")

elif mode == "mixed_group":
    # Order A: P2P queued first, then collective on same comm/stream -> MUST fail with ncclInvalidUsage (5).
    peer = 1 - rank
    assert lib.ncclGroupStart() == 0
    assert lib.ncclSend(0x1000, 16, 7, peer, comm, 0x100) == 0
    rc_coll = lib.ncclAllReduce(0x1000, 0x2000, 16, 7, 0, comm, 0x100)
    err_coll = lib.ncclGetLastError(comm).decode("utf-8")
    assert rc_coll == 5, f"expected ncclInvalidUsage(5), got {rc_coll} ({err_coll})"
    assert "cannot launch a collective after queued ncclSend/ncclRecv" in err_coll, err_coll
    rc_end = lib.ncclGroupEnd()
    assert rc_end == 5, f"expected GroupEnd=5, got {rc_end}"

    # Order B: collective first, then P2P -> preserves submission order and succeeds.
    assert lib.ncclGroupStart() == 0
    assert lib.ncclAllReduce(0x1000, 0x2000, 16, 7, 0, comm, 0x100) == 0
    assert lib.ncclSend(0x1000, 16, 7, peer, comm, 0x100) == 0
    assert lib.ncclRecv(0x2000, 16, 7, peer, comm, 0x100) == 0
    assert lib.ncclGroupEnd() == 0

    # Also verify atomic wait-regime transitions + growable JSON receipt.
    assert lib.sirclSetWaitRegime(comm, b"serving") == 0
    r_serving = read_receipt(comm)
    assert r_serving["wait_regime"] == "serving"
    assert lib.sirclSetWaitRegime(comm, b"startup") == 0
    r_startup = read_receipt(comm)
    assert r_startup["wait_regime"] == "startup"
    assert r_startup["healthy"] is True

    assert lib.ncclCommDestroy(comm) == 0
    print(f"rank {rank}: mixed_group ok")

elif mode in ("ep_coop_ok", "ep_coop_disabled", "ep_coop_low_sm"):
    ws_bytes = ep_lib.sirclEpWorkspaceBytes(world, 16, 64)
    assert ws_bytes > 0
    before = fake_cuda.sccl_fake_cuda_coop_launches()
    rc_d = ep_lib.sirclEpDispatch(
        0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 0x8000,
        ws_bytes, 4, 16, 64, 2, world * 2, comm, 0x100
    )
    err_d = lib.ncclGetLastError(comm).decode("utf-8") if rc_d else ""
    rc_c = ep_lib.sirclEpCombine(
        0x4000, 0x9000, 0x8000, ws_bytes, 4, 16, 32, 9, comm, 0x100
    )
    err_c = lib.ncclGetLastError(comm).decode("utf-8") if rc_c else ""
    after = fake_cuda.sccl_fake_cuda_coop_launches()
    if mode == "ep_coop_ok":
        assert rc_d == 0, f"dispatch failed: {rc_d} {err_d}"
        assert rc_c == 0, f"combine failed: {rc_c} {err_c}"
        assert after - before == 2, f"expected 2 cooperative launches, got {after - before}"
    elif mode == "ep_coop_disabled":
        assert rc_d == 5 and "cooperative co-scheduling unavailable" in err_d, f"{rc_d} {err_d}"
        assert rc_c == 5 and "cooperative co-scheduling unavailable" in err_c, f"{rc_c} {err_c}"
        assert after == before
    elif mode == "ep_coop_low_sm":
        assert rc_d == 5 and "cannot guarantee co-residency" in err_d, f"{rc_d} {err_d}"
        assert rc_c == 5 and "cannot guarantee co-residency" in err_c, f"{rc_c} {err_c}"
        assert after == before
    assert lib.ncclCommDestroy(comm) == 0
    print(f"rank {rank}: {mode} ok (coop_delta={after - before})")

elif mode in ("multi_comm_shared", "multi_comm_dedicated"):
    import time

    def thread_count():
        return len(os.listdir("/proc/self/task"))

    # Destroy the initial comm created by the harness so we measure clean baseline -> 4 comms -> 0 comms.
    assert lib.ncclCommDestroy(comm) == 0
    # Let kernel /proc/self/task finish reaping threads from the destroyed initial comm (notably under ASan).
    prev_t = thread_count()
    for _ in range(30):
        time.sleep(0.01)
        cur_t = thread_count()
        if cur_t == prev_t:
            break
        prev_t = cur_t
    base_threads = prev_t

    comms = []
    counts_after = []
    for idx in range(4):
        u_path = uid_path.parent / f"uid_multi_{idx}.bin"
        u = UniqueId()
        if rank == 0:
            assert lib.ncclGetUniqueId(ctypes.byref(u)) == 0
            tmp_u = u_path.with_suffix(".tmp")
            tmp_u.write_bytes(ctypes.string_at(ctypes.byref(u), 128))
            tmp_u.replace(u_path)
        else:
            while not u_path.exists():
                time.sleep(0.005)
            raw_u = u_path.read_bytes()
            assert len(raw_u) == 128
            ctypes.memmove(ctypes.byref(u), raw_u, 128)
        c = ctypes.c_void_p()
        rc = lib.ncclCommInitRank(ctypes.byref(c), world, u, rank)
        assert rc == 0, f"rank {rank} comm {idx} init failed: rc={rc} err={lib.ncclGetLastError(None)}"
        comms.append(c)
        counts_after.append(thread_count())

    # Exercise collectives + EP on all 4 communicators concurrently sharing the progress runtime.
    ws_bytes = ep_lib.sirclEpWorkspaceBytes(world, 8, 64)
    for idx, c in enumerate(comms):
        assert lib.ncclAllReduce(0x1000, 0x2000, 16, 7, 0, c, 0x100) == 0
        rc_d = ep_lib.sirclEpDispatch(
            0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 0x8000,
            ws_bytes, 4, 8, 64, 2, world * 2, c, 0x100
        )
        assert rc_d == 0, f"comm {idx} dispatch failed: {rc_d} {lib.ncclGetLastError(c)}"

    peak_threads = thread_count()
    # Rank 0 owns 1 TCP bootstrap root thread per live UniqueId; non-root ranks own 0.
    # Comparing peak_threads - counts_after[0] isolates per-communicator growth from one-time threads.
    per_comm_bootstrap = 1 if rank == 0 else 0
    growth = peak_threads - counts_after[0]
    if mode == "multi_comm_shared":
        # Comms 2..4 (6 additional proxies) add ZERO progress threads in shared pool mode.
        max_growth = 3 * per_comm_bootstrap + 1
        assert growth <= max_growth, (
            f"rank {rank} shared growth {growth} > {max_growth} (base={base_threads} peak={peak_threads} counts={counts_after})"
        )
    else:
        # Opt-in dedicated mode adds 2 progress threads per communicator (+1 bootstrap on rank 0).
        min_growth = 3 * (2 + per_comm_bootstrap) - 1
        assert growth >= min_growth, (
            f"rank {rank} dedicated growth {growth} < {min_growth} (base={base_threads} peak={peak_threads} counts={counts_after})"
        )

    # Tear down out of order to verify intermediate barrier removal AND final worker join.
    for idx in (2, 0, 3, 1):
        rc_d = lib.ncclCommDestroy(comms[idx])
        assert rc_d == 0, f"rank {rank} destroy comm {idx} failed: rc={rc_d} err={lib.ncclGetLastError(None)}"

    # Allow brief kernel /proc/self/task reaping after pthread_join on loaded CI runners.
    end_threads = thread_count()
    for _ in range(100):
        if end_threads <= base_threads + 1:
            break
        time.sleep(0.01)
        end_threads = thread_count()
    assert end_threads <= base_threads + 1, (
        f"leaked progress threads after destroy: base={base_threads} counts_after={counts_after} end={end_threads}"
    )
    print(f"rank {rank}: {mode} ok (base={base_threads} peak={peak_threads} after={counts_after} end={end_threads})")
"""


class LibsirclHardeningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if sys.platform != "linux":
            raise unittest.SkipTest("libsircl C library hardening tests run on Linux/WSL")
        cls.tmp = tempfile.TemporaryDirectory(prefix="libsircl-hardening-")
        tmp = Path(cls.tmp.name)
        cls.fake_cuda_dir = tmp / "fake-cuda"
        cls.fake_cuda_dir.mkdir()
        cls.fake_cuda = cls.fake_cuda_dir / "libcuda.so.1"
        cls.lib = tmp / "libsircl_test.so"
        cls.ep_lib = tmp / "libsircl_ep.so"
        cls.worker = tmp / "worker.py"
        cls.worker.write_text(WORKER_SCRIPT, encoding="utf-8")

        kp_stub = tmp / "kp_stub.c"
        kp_stub.write_text(KP_STUB_C, encoding="utf-8")
        ep_pack_stub = tmp / "ep_pack_stub.c"
        ep_pack_stub.write_text(EP_PACK_STUB_C, encoding="utf-8")

        cc = os.environ.get("CC", "cc")
        version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
        cflags = [
            "-std=c11", "-O2", "-g", "-fPIC", "-Wall", "-Wextra", "-Werror",
            "-Wno-format-truncation", "-pthread",
        ]
        cppflags = [
            f"-I{ROOT / 'include'}", f"-I{ROOT / 'src'}",
            "-DLIBSIRCL_CPU_ONLY", "-DNCCL_OS_LINUX",
            f'-DLIBSIRCL_VERSION="{version}"', "-DSCCL_P2P_LOCAL_FEATURES",
        ]

        subprocess.run(
            [cc, "-std=c11", "-O2", "-fPIC", "-Wall", "-Wextra", "-Werror", "-fvisibility=hidden",
             "-shared", "-Wl,-soname,libcuda.so.1", "-o", str(cls.fake_cuda), str(ROOT / "tests/fake_cuda.c")],
            check=True,
        )

        objs = []
        for src in (
            "src/api.c", "src/bootstrap.c", "src/stubs.c", "src/aliases.c",
            "src/device_api.c", "src/engine.c", "src/engine_env.c", "src/engine_topo.c",
            "src/engine_mem.c", "src/engine_collectives.c", "src/engine_p2p.c",
            "src/engine_receipt.c", "src/cuda_api.c",
        ):
            obj = tmp / f"{Path(src).stem}.o"
            subprocess.run([cc, *cppflags, *cflags, "-c", str(ROOT / src), "-o", str(obj)], check=True)
            objs.append(str(obj))

        kp_obj = tmp / "kp_stub.o"
        subprocess.run([cc, *cppflags, *cflags, "-c", str(kp_stub), "-o", str(kp_obj)], check=True)
        objs.append(str(kp_obj))

        for src in ("src/transport/proxy_hw.c", "src/transport/p2p_hw.c", "src/transport/verbs_dl.c"):
            obj = tmp / f"{Path(src).stem}.o"
            subprocess.run([cc, *cflags, "-c", str(ROOT / src), "-o", str(obj)], check=True)
            objs.append(str(obj))

        for src in ("src/transport/proxy_emu.c", "src/transport/p2p_emu.c", "src/transport/shm_verbs.c"):
            obj = tmp / f"{Path(src).stem}.o"
            subprocess.run(
                [cc, f"-I{ROOT / 'src/transport/fake_verbs'}", f"-I{ROOT / 'src/transport'}",
                 *cflags, "-c", str(ROOT / src), "-o", str(obj)],
                check=True,
            )
            objs.append(str(obj))

        subprocess.run(
            [cc, "-shared", "-pthread", "-Wl,-soname,libnccl.so.2",
             f"-Wl,--version-script={ROOT / 'exports.map'}",
             "-o", str(cls.lib), *objs, "-ldl"],
            check=True,
        )

        ep_objs = []
        for src_path in (ROOT / "src/ep.c", ep_pack_stub):
            obj = tmp / f"{src_path.stem}.o"
            subprocess.run([cc, *cppflags, *cflags, "-c", str(src_path), "-o", str(obj)], check=True)
            ep_objs.append(str(obj))
        ep_objs.append(str(tmp / "cuda_api.o"))
        subprocess.run(
            [cc, "-shared", "-pthread", "-Wl,-soname,libsircl_ep.so.0",
             f"-Wl,--version-script={ROOT / 'exports_ep.map'}",
             "-Wl,-rpath,$ORIGIN",
             "-o", str(cls.ep_lib), *ep_objs, "-ldl"],
            check=True,
        )

        # Dummy competing libnccl.so.2 (without sirclP2pChannelExec) simulating NVIDIA stock NCCL.
        cls.dummy_nccl = tmp / "libnccl_stock_stub.so"
        dummy_nccl_c = tmp / "dummy_nccl.c"
        dummy_nccl_c.write_text("int ncclGetVersion(int *v) { if (v) *v = 23203; return 0; }\n", encoding="utf-8")
        subprocess.run(
            [cc, "-std=c11", "-O2", "-fPIC", "-shared", "-Wl,-soname,libnccl.so.2",
             "-o", str(cls.dummy_nccl), str(dummy_nccl_c)],
            check=True,
        )

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "tmp"):
            cls.tmp.cleanup()

    def _run_group(self, mode: str, world: int, extra_env: dict[str, str] | None = None):
        with tempfile.TemporaryDirectory(prefix=f"sircl-hard-{mode}-") as d:
            uid_file = Path(d) / "uid.bin"
            fabric = f"/sircl-emu-hard-{os.getpid()}-{mode}"
            base_env = dict(os.environ)
            # Keep only ASan runtime in LD_PRELOAD (matching test_abi.py / test_engine_cpu.py)
            # so serving containers that preload stock NVIDIA libnccl.so.2 do not pollute workers.
            preloads = [
                entry for entry in re.split(r"[:\s]+", base_env.get("LD_PRELOAD", ""))
                if entry and re.fullmatch(r"libasan\.so(?:\.\d+)*|libclang_rt\.asan.*\.so", Path(entry).name)
            ]
            if preloads:
                base_env["LD_PRELOAD"] = ":".join(preloads)
            else:
                base_env.pop("LD_PRELOAD", None)
            base_env["LD_LIBRARY_PATH"] = f"{self.fake_cuda_dir}:{base_env.get('LD_LIBRARY_PATH', '')}"
            base_env["LIBSIRCL_TRANSPORT"] = "emulation"
            base_env["SIRCL_EMU_FABRIC"] = fabric
            base_env["SIRCL_BOOTSTRAP_ADDR"] = "127.0.0.1"
            if extra_env:
                if "LD_PRELOAD" in extra_env and preloads:
                    merged = ":".join([*preloads, extra_env["LD_PRELOAD"]])
                    base_env.update(extra_env)
                    base_env["LD_PRELOAD"] = merged
                else:
                    base_env.update(extra_env)
            procs = [
                subprocess.Popen(
                    [sys.executable, str(self.worker), mode, str(world), str(rank),
                     str(uid_file), str(self.lib), str(self.ep_lib), str(self.fake_cuda)],
                    env=base_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for rank in range(world)
            ]
            results = [p.communicate(timeout=30) for p in procs]
            shm = Path("/dev/shm") / fabric.lstrip("/")
            shm.unlink(missing_ok=True)
            failures = [
                f"mode={mode} rank={rank} rc={p.returncode} stdout={out!r} stderr={err!r}"
                for rank, (p, (out, err)) in enumerate(zip(procs, results))
                if p.returncode != 0
            ]
            self.assertEqual(failures, [], "\n".join(failures))
            return [out for out, _ in results]

    def test_ep_symbols_isolated_to_companion_library(self):
        core_syms = subprocess.check_output(["nm", "-D", "--defined-only", str(self.lib)], text=True)
        core_exported = {line.split()[-1].split("@")[0] for line in core_syms.splitlines() if line.split()}
        self.assertFalse({s for s in core_exported if s.startswith("sirclEp")}, core_exported)
        self.assertEqual(
            {s for s in core_exported if not s.startswith(("nccl", "pnccl"))},
            {"sirclGetInfo", "sirclSetWaitRegime", "sirclGetReceipt", "sirclP2pChannelExec"},
        )
        ep_syms = subprocess.check_output(["nm", "-D", "--defined-only", str(self.ep_lib)], text=True)
        ep_exported = {line.split()[-1].split("@")[0] for line in ep_syms.splitlines() if line.split()}
        self.assertEqual(ep_exported, {"sirclEpWorkspaceBytes", "sirclEpDispatch", "sirclEpCombine"})
        ep_dyn = subprocess.check_output(["readelf", "-dW", str(self.ep_lib)], text=True)
        self.assertNotIn("[libnccl.so.2]", ep_dyn,
                         "libsircl_ep.so must not carry DT_NEEDED libnccl.so.2 (collides with stock NCCL)")

    def test_ep_library_survives_competing_stock_libnccl_preload(self):
        """Regression: libsircl_ep.so resolves sibling libsircl.so even when stock libnccl.so.2 is preloaded."""
        outputs = self._run_group(
            "ep_coop_ok",
            world=3,
            extra_env={
                "LD_PRELOAD": str(self.dummy_nccl),
                "LIBSIRCL_P2P_CHANNELS": "on",
                "FAKE_CUDA_COOPERATIVE_LAUNCH": "1",
                "FAKE_CUDA_SM_COUNT": "48",
                "FAKE_CUDA_MAX_ACTIVE_BLOCKS": "2",
            },
        )
        for out in outputs:
            self.assertIn("ep_coop_ok ok (coop_delta=2)", out)

    def test_captured_communicator_abort_quarantines_memory(self):
        outputs = self._run_group("capture_abort", world=2)
        for out in outputs:
            self.assertIn("capture_abort quarantined_bytes=", out)

    def test_mixed_group_p2p_and_collective_ordering_guard(self):
        outputs = self._run_group("mixed_group", world=2)
        for out in outputs:
            self.assertIn("mixed_group ok", out)

    def test_ep_cooperative_launch_succeeds_and_fails_closed_when_unsupported(self):
        out_ok = self._run_group(
            "ep_coop_ok",
            world=3,
            extra_env={
                "LIBSIRCL_P2P_CHANNELS": "on",
                "FAKE_CUDA_COOPERATIVE_LAUNCH": "1",
                "FAKE_CUDA_SM_COUNT": "48",
                "FAKE_CUDA_MAX_ACTIVE_BLOCKS": "2",
            },
        )
        for out in out_ok:
            self.assertIn("ep_coop_ok ok (coop_delta=2)", out)

        out_dis = self._run_group(
            "ep_coop_disabled",
            world=3,
            extra_env={
                "LIBSIRCL_P2P_CHANNELS": "on",
                "FAKE_CUDA_COOPERATIVE_LAUNCH": "0",
            },
        )
        for out in out_dis:
            self.assertIn("ep_coop_disabled ok (coop_delta=0)", out)

        out_low = self._run_group(
            "ep_coop_low_sm",
            world=3,
            extra_env={
                "LIBSIRCL_P2P_CHANNELS": "on",
                "FAKE_CUDA_COOPERATIVE_LAUNCH": "1",
                "FAKE_CUDA_SM_COUNT": "2",
                "FAKE_CUDA_MAX_ACTIVE_BLOCKS": "1",
            },
        )
        for out in out_low:
            self.assertIn("ep_coop_low_sm ok (coop_delta=0)", out)

    def test_multi_communicator_shared_progress_pool_and_dedicated_opt_in(self):
        out_shared = self._run_group(
            "multi_comm_shared",
            world=3,
            extra_env={
                "LIBSIRCL_P2P_CHANNELS": "on",
                "SIRCL_PROGRESS_CPU": "0",
                "SIRCL_P2P_PROGRESS_CPU": "0",
                "FAKE_CUDA_COOPERATIVE_LAUNCH": "1",
                "FAKE_CUDA_SM_COUNT": "48",
                "FAKE_CUDA_MAX_ACTIVE_BLOCKS": "2",
            },
        )
        for out in out_shared:
            self.assertIn("multi_comm_shared ok", out)

        out_ded = self._run_group(
            "multi_comm_dedicated",
            world=3,
            extra_env={
                "LIBSIRCL_P2P_CHANNELS": "on",
                "SIRCL_PROGRESS_MODE": "dedicated",
                "SIRCL_P2P_PROGRESS_MODE": "dedicated",
                "SIRCL_PROGRESS_CPU": "0",
                "SIRCL_P2P_PROGRESS_CPU": "0",
                "FAKE_CUDA_COOPERATIVE_LAUNCH": "1",
                "FAKE_CUDA_SM_COUNT": "48",
                "FAKE_CUDA_MAX_ACTIVE_BLOCKS": "2",
            },
        )
        for out in out_ded:
            self.assertIn("multi_comm_dedicated ok", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
