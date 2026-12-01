#!/usr/bin/env python3
"""CPU tests of the shared-memory verbs stand-in (src/transport/shm_verbs.c) across processes.

Each rank is a process running SIRCL's native proxy (the library's emulation build of it) on an arena
in shared memory; the host plays the one-shot kernel's part (tests/emulation/shm_verbs_probe.c). The
group sets up exactly as a communicator does (connection records, queue-pair connection, lane check,
progress thread) and runs ops of 16 B to 64 KiB, alternating slots, with every peer's bytes checked.
The probe first checks the proxy's local feature word (roce_local_features, SIRCL change LF): bits 0 and 1.
No GPU is used.
"""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ShmVerbsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build = tempfile.TemporaryDirectory(prefix="sircl-shm-verbs-")
        cls.probe = Path(cls.build.name) / "probe"
        transport = ROOT / "src" / "transport"
        cc = os.environ.get("CC", "cc")
        common = ["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread", "-I", str(transport / "fake_verbs"),
                  "-I", str(transport)]
        subprocess.run([cc, *common, str(ROOT / "tests" / "emulation" / "shm_verbs_probe.c"),
                        str(transport / "shm_verbs.c"), str(transport / "proxy_emu.c"), "-o", str(cls.probe)],
                       check=True)

    @classmethod
    def tearDownClass(cls):
        cls.build.cleanup()

    def run_group(self, world, lanes, ops):
        with tempfile.TemporaryDirectory(prefix="sircl-shm-group-") as directory:
            env = dict(os.environ, SIRCL_EMU_FABRIC=f"/sircl-emu-test-{os.getpid()}-{world}-{lanes}")
            processes = [subprocess.Popen([str(self.probe), str(world), str(rank), str(lanes), str(ops), directory],
                                          env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                         for rank in range(world)]
            results = [p.communicate(timeout=120) for p in processes]
            fabric = Path("/dev/shm") / env["SIRCL_EMU_FABRIC"].lstrip("/")
            if fabric.exists():
                fabric.unlink()
        for rank, (process, (out, err)) in enumerate(zip(processes, results)):
            self.assertEqual(process.returncode, 0, f"rank {rank}: {err}")
            self.assertIn(f"{ops} ops exact from {world - 1} peers over {lanes} lane(s)", out)
        leftovers = [p.name for p in Path("/dev/shm").glob("sircl-emu-seg-*")
                     if any(p.name.startswith(f"sircl-emu-seg-{process.pid}-") for process in processes)]
        self.assertEqual(leftovers, [])

    def test_pair_one_lane(self):
        self.run_group(2, 1, 64)

    def test_pair_two_lanes(self):
        self.run_group(2, 2, 64)

    def test_four_ranks_two_lanes(self):
        self.run_group(4, 2, 32)

    def test_eight_ranks_one_lane(self):
        self.run_group(8, 1, 16)

    def test_stale_segments_of_the_same_names_are_skipped(self):
        # Segments that a removed container left in a shared /dev/shm under the names these ranks try first
        # (SIRCL_EMU_SEGMENT_TAG fixes the <pid>-<start> part): the group still runs exact, takes other
        # names, and leaves the stale segments as they were.
        world, lanes, ops = 2, 2, 16
        tags = [f"staletest{os.getpid()}r{rank}" for rank in range(world)]
        stale = [Path("/dev/shm") / f"sircl-emu-seg-{tag}-{serial}" for tag in tags for serial in range(1, 5)]
        for path in stale:
            path.write_bytes(b"stale segment")
        try:
            with tempfile.TemporaryDirectory(prefix="sircl-shm-group-") as directory:
                fabric = f"/sircl-emu-test-stale-{os.getpid()}"
                processes = [subprocess.Popen([str(self.probe), str(world), str(rank), str(lanes), str(ops), directory],
                                              env=dict(os.environ, SIRCL_EMU_FABRIC=fabric, SIRCL_EMU_SEGMENT_TAG=tags[rank]),
                                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                             for rank in range(world)]
                results = [p.communicate(timeout=120) for p in processes]
                shared = Path("/dev/shm") / fabric.lstrip("/")
                if shared.exists():
                    shared.unlink()
            for rank, (process, (out, err)) in enumerate(zip(processes, results)):
                self.assertEqual(process.returncode, 0, f"rank {rank}: {err}")
                self.assertIn(f"{ops} ops exact from {world - 1} peers over {lanes} lane(s)", out)
            self.assertTrue(all(path.read_bytes() == b"stale segment" for path in stale))
            leftovers = [p.name for p in Path("/dev/shm").glob("sircl-emu-seg-staletest*")
                         if any(p.name.startswith(f"sircl-emu-seg-{tag}-") for tag in tags) and p not in stale]
            self.assertEqual(leftovers, [])
        finally:
            for path in stale:
                path.unlink(missing_ok=True)

    def test_four_ranks_ring_only_sparse_and_guarded(self):
        for lanes in (1, 2):
            with self.subTest(lanes=lanes):
                with tempfile.TemporaryDirectory(prefix="sircl-shm-ring-") as directory:
                    env = dict(os.environ, SIRCL_EMU_FABRIC=f"/sircl-emu-ring-{os.getpid()}-{lanes}")
                    processes = [subprocess.Popen([str(self.probe), "4", str(rank), str(lanes), "1", directory, "ring-only"],
                                                  env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                                 for rank in range(4)]
                    results = [p.communicate(timeout=120) for p in processes]
                    fabric = Path("/dev/shm") / env["SIRCL_EMU_FABRIC"].lstrip("/")
                    if fabric.exists():
                        fabric.unlink()
                for rank, (process, (out, err)) in enumerate(zip(processes, results)):
                    self.assertEqual(process.returncode, 0, f"rank {rank}: {err}")
                    self.assertIn("sparse ring-only connected and guarded", out)

    def test_asymmetric_sparse_records_are_refused(self):
        with tempfile.TemporaryDirectory(prefix="sircl-shm-asym-") as directory:
            env = dict(os.environ, SIRCL_EMU_FABRIC=f"/sircl-emu-asym-{os.getpid()}")
            processes = [subprocess.Popen([str(self.probe), "4", str(rank), "1", "1", directory, "asymmetric"],
                                          env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                         for rank in range(4)]
            results = [p.communicate(timeout=120) for p in processes]
            fabric = Path("/dev/shm") / env["SIRCL_EMU_FABRIC"].lstrip("/")
            if fabric.exists():
                fabric.unlink()
        for rank, (process, (out, err)) in enumerate(zip(processes, results)):
            self.assertEqual(process.returncode, 0, f"rank {rank}: {err}")
            self.assertIn("asymmetric rejected", out)

    def test_roce_peer_abort_propagates_to_all_ranks(self):
        with tempfile.TemporaryDirectory(prefix="sircl-shm-abort-") as directory:
            env = dict(os.environ, SIRCL_EMU_FABRIC=f"/sircl-emu-abort-{os.getpid()}")
            processes = [subprocess.Popen([str(self.probe), "4", str(rank), "1", "1", directory, "abort"],
                                          env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                         for rank in range(4)]
            results = [p.communicate(timeout=30) for p in processes]
            fabric = Path("/dev/shm") / env["SIRCL_EMU_FABRIC"].lstrip("/")
            if fabric.exists():
                fabric.unlink()
        for rank, (process, (out, err)) in enumerate(zip(processes, results)):
            self.assertEqual(process.returncode, 0, f"rank {rank}: {out}{err}")
            self.assertIn("failed=1", out)
            if rank == 1:
                self.assertIn("abort_from=0", out)
            else:
                self.assertIn("abort_from=2", out)
                self.assertIn("failure on rank 1", out)

    def test_owned_segment_rejects_uint64_wraparound(self):
        transport = ROOT / "src" / "transport"
        cc = os.environ.get("CC", "cc")
        source = Path(self.build.name) / "overflow_test.c"
        binary = Path(self.build.name) / "overflow_test"
        source.write_text(
            """
#define SCCL_RENAME_VERBS 1
#define SCCL_PROXY_TAG emu
#include "proxy_names.h"
#include <stdint.h>
#include <stdio.h>
#include "infiniband/verbs.h"
#include "shm_verbs.h"

int main(void) {
  char err[128] = {0};
  if (sccl_emu_attach(err, sizeof(err)) != 0) {
    fprintf(stderr, "attach failed: %s\\n", err);
    return 1;
  }
  uint8_t gid[16] = {0};
  gid[15] = 1;
  if (sccl_emu_add_device("mlx5_0", gid) < 0) return 2;
  int num = 0;
  struct ibv_device **list = ibv_get_device_list(&num);
  if (!list || num < 1) return 3;
  struct ibv_context *ctx = ibv_open_device(list[0]);
  if (!ctx) return 4;
  struct ibv_pd *pd = ibv_alloc_pd(ctx);
  if (!pd) return 5;
  void *base = sccl_emu_segment_alloc(4096, err, sizeof(err));
  if (!base) {
    fprintf(stderr, "alloc failed: %s\\n", err);
    return 6;
  }
  /* Wraparound: addr + length overflows uint64_t and wraps below base + bytes. */
  uint64_t addr = (uint64_t)(uintptr_t)base + 16;
  size_t wrap_len = (size_t)(UINT64_MAX - 8);
  struct ibv_mr *bad = ibv_reg_mr(pd, (void *)(uintptr_t)addr, wrap_len, IBV_ACCESS_LOCAL_WRITE);
  if (bad != NULL) {
    fprintf(stderr, "overflow length unexpectedly registered\\n");
    return 7;
  }
  struct ibv_mr *oob = ibv_reg_mr(pd, (char *)base + 4096, 1, IBV_ACCESS_LOCAL_WRITE);
  if (oob != NULL) {
    fprintf(stderr, "out-of-bounds length unexpectedly registered\\n");
    return 8;
  }
  struct ibv_mr *good = ibv_reg_mr(pd, (char *)base + 16, 4080, IBV_ACCESS_LOCAL_WRITE);
  if (good == NULL) {
    fprintf(stderr, "in-bounds registration failed\\n");
    return 9;
  }
  ibv_dereg_mr(good);
  sccl_emu_segment_free(base);
  ibv_dealloc_pd(pd);
  ibv_close_device(ctx);
  ibv_free_device_list(list);
  return 0;
}
""",
            encoding="utf-8",
        )
        subprocess.run(
            [cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
             "-I", str(transport / "fake_verbs"), "-I", str(transport),
             str(source), str(transport / "shm_verbs.c"), "-o", str(binary)],
            check=True,
        )
        env = dict(os.environ, SIRCL_EMU_FABRIC=f"/sircl-emu-overflow-{os.getpid()}")
        try:
            proc = subprocess.run([str(binary)], env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(proc.returncode, 0, proc.stderr)
        finally:
            fabric = Path("/dev/shm") / env["SIRCL_EMU_FABRIC"].lstrip("/")
            if fabric.exists():
                fabric.unlink()


if __name__ == "__main__":
    unittest.main(verbosity=2)
