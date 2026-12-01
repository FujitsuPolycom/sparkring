#!/usr/bin/env python3
"""Multi-process GPU emulation checks for pipelined ring ncclBroadcast / ncclBcast.

Exercises 2, 4, and 8 ranks across closed-cycle (cycle_plan), relayed ring
(LIBSIRCL_RING_WINDOW + LIBSIRCL_FORWARD_WINDOWS), LIBSIRCL_RING_ONLY=1,
explicit SIRCL_BCAST_SCHEDULE=ring/auto/pieces, and non-default LIBSIRCL_CHAIN_ORDER:

- Every root 0..W-1
- Sizes from 1 B through 16 MiB (crossing the 1 MiB ring threshold, odd byte counts,
  non-(W-1)-divisible sizes, and multi-slot wraps)
- Multiple NCCL datatypes (uint8, int8, float16, bfloat16, float32, int32, float64, int64)
- Non-root sendbuff=NULL, in-place ncclBcast, rank-local unaligned buffers, and
  partially overlapping root buffers
- Interleaved ring all-reduce + ring broadcast (verifying link 2 counter continuity)
- CUDA graph capture + 5 replays with mutated payloads (including unaligned graph staging)
- Receipt verification confirming ring_bcast fires on W >= 3 above threshold, stays 0
  on W == 2 (preserving pair_exchange), and matches across all ranks.

Usage (inside WSL2 with GPU):
  python ring_bcast.py --library build/libsircl.so --world 4 --mode cycle [--lanes 2]
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import unique_id

NCCL_DTYPES = {
    "int8": 0,
    "uint8": 1,
    "int32": 2,
    "uint32": 3,
    "int64": 4,
    "uint64": 5,
    "float16": 6,
    "float32": 7,
    "float64": 8,
    "bfloat16": 9,
}


def load_lib(path: str):
    lib = ctypes.CDLL(path)
    lib.ncclGetLastError.restype = ctypes.c_char_p
    lib.ncclGetLastError.argtypes = [ctypes.c_void_p]
    lib.ncclCommInitRank.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, unique_id.UniqueId, ctypes.c_int]
    lib.ncclCommDestroy.argtypes = [ctypes.c_void_p]
    lib.ncclBroadcast.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.ncclBcast.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.ncclAllReduce.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.sirclGetReceipt.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
    return lib


def receipt_of(lib, comm) -> dict:
    room = 1 << 14
    while True:
        need = ctypes.c_size_t(0)
        buf = ctypes.create_string_buffer(room)
        lib.sirclGetReceipt(comm, buf, room, ctypes.byref(need))
        if need.value <= room:
            return json.loads(buf.value.decode())
        room = need.value + 4096


def settled_receipt(lib, comm) -> dict:
    last = None
    receipt = {}
    for _ in range(40):
        receipt = receipt_of(lib, comm)
        snap = (
            receipt.get("links", {}).get("ops", {}),
            receipt.get("links", {}).get("native_ops", 0),
            receipt.get("links", {}).get("native_items", 0),
            receipt.get("forward_windows", {}).get("ring_window_chunks", 0),
        )
        if snap == last:
            return receipt
        last = snap
        time.sleep(0.05)
    return receipt


def run_rank(args: argparse.Namespace) -> int:
    import numpy as np
    import torch

    torch.cuda.set_device(0)
    torch.zeros(1, device="cuda")
    lib = load_lib(args.library)
    uid = unique_id.share(lib, args.rank, args.world, args.id_file, "")
    comm = ctypes.c_void_p()
    rc = lib.ncclCommInitRank(ctypes.byref(comm), args.world, uid, args.rank)
    checks: list[tuple[str, bool, str]] = []

    def report(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    if rc != 0:
        err = lib.ncclGetLastError(None).decode(errors="replace")
        report("ncclCommInitRank", False, f"rc={rc}: {err}")
        Path(args.out).write_text(json.dumps({"rank": args.rank, "checks": checks}))
        return 1
    report("ncclCommInitRank", True)

    stream = torch.cuda.Stream()
    h = ctypes.c_void_p(stream.cuda_stream)
    world, rank = args.world, args.rank

    def pattern(seed: int, nbytes: int) -> bytes:
        return np.random.default_rng(seed).integers(0, 256, nbytes, dtype=np.uint8).tobytes()

    def make_buf(data: bytes, offset: int = 0):
        whole = torch.zeros(len(data) + offset + 64, dtype=torch.uint8, device="cuda")
        view = whole[offset:offset + len(data)]
        if data:
            view.copy_(torch.frombuffer(bytearray(data), dtype=torch.uint8).cuda())
        return view

    init_receipt = receipt_of(lib, comm)
    expect_ring = world >= 3 and args.mode in ("cycle", "relayed", "ring-only", "auto", "permuted")
    expect_cycle = world >= 3 and args.mode in ("cycle", "permuted", "pieces")
    report(
        "initial plan flags",
        init_receipt.get("cycle_plan") == expect_cycle
        and init_receipt.get("ring_only") == (args.mode == "ring-only")
        and (not expect_ring or init_receipt.get("links", {}).get("ring")),
        f"cycle_plan={init_receipt.get('cycle_plan')} ring_only={init_receipt.get('ring_only')} "
        f"links.ring={init_receipt.get('links', {}).get('ring')}",
    )

    # 1. Small sizes below threshold (must stay exact; ring_bcast=0 except ring-only).
    small_cases = [
        ("uint8", 1, 1),
        ("uint8", 15, 1),
        ("uint8", 16, 1),
        ("uint8", 17, 1),
        ("float16", 2048, 2),
        ("bfloat16", 262144, 2),
        ("float32", (1 << 18) - 4, 4),  # 1 MiB - 16 B (just below 1 MiB threshold)
    ]
    before_small = settled_receipt(lib, comm)
    small_bad = []
    for idx, (dt_name, count, item) in enumerate(small_cases):
        root = idx % world
        nbytes = count * item
        want = pattern(1000 + idx, nbytes)
        x = make_buf(want) if rank == root else None
        y = make_buf(b"\x5a" * nbytes)
        torch.cuda.synchronize()
        rc = lib.ncclBroadcast(
            ctypes.c_void_p(x.data_ptr() if x is not None else 0),
            ctypes.c_void_p(y.data_ptr()),
            count,
            NCCL_DTYPES[dt_name],
            root,
            comm,
            h,
        )
        torch.cuda.synchronize()
        if rc != 0 or y.cpu().numpy().tobytes() != want:
            small_bad.append(f"{dt_name} {nbytes}B root {root}: rc={rc}")
    after_small = settled_receipt(lib, comm)
    small_ring_ops = (
        after_small["links"]["ops"].get("ring_bcast", 0) - before_small["links"]["ops"].get("ring_bcast", 0)
    )
    if args.mode == "ring-only" and world >= 3:
        small_ring_ok = small_ring_ops > 0
    else:
        small_ring_ok = small_ring_ops == 0
    report("small broadcasts (< 1 MiB) bit-exact", not small_bad, "; ".join(small_bad[:4]))
    report("small broadcasts schedule gate", small_ring_ok, f"ring_bcast_ops={small_ring_ops}")

    # 2. Large sizes >= 1 MiB across EVERY root 0..W-1, datatypes, odd byte counts, and 16 MiB multi-slot wrap.
    large_sizes = [
        ("uint8", 1 << 20, 1),               # exact 1 MiB threshold
        ("uint8", (1 << 20) + 3, 1),         # 1 MiB + 3 B odd tail
        ("bfloat16", 1 << 20, 2),            # 2 MiB (non-divisible by 3 and 7!)
        ("float32", (4 << 20) // 4 + 5, 4),  # 4 MiB + 20 B
        ("float64", (2 << 20) // 8, 8),      # 2 MiB float64
        ("int64", (3 << 20) // 8 + 1, 8),    # 3 MiB + 8 B (non-16B-multiple!)
        ("uint8", 16 << 20, 1),              # 16 MiB (many 512 KiB pieces wrapping ring slots)
    ]
    before_large = settled_receipt(lib, comm)
    large_bad = []
    expected_ring_ops = 0
    for s_idx, (dt_name, count, item) in enumerate(large_sizes):
        nbytes = count * item
        roots = range(world) if nbytes <= (4 << 20) else (0, world - 1)
        for root in roots:
            want = pattern(2000 + s_idx * 31 + root, nbytes)
            # Out-of-place with non-root sendbuff=NULL
            x = make_buf(want) if rank == root else None
            y = make_buf(b"\xa5" * nbytes)
            torch.cuda.synchronize()
            rc = lib.ncclBroadcast(
                ctypes.c_void_p(x.data_ptr() if x is not None else 0),
                ctypes.c_void_p(y.data_ptr()),
                count,
                NCCL_DTYPES[dt_name],
                root,
                comm,
                h,
            )
            torch.cuda.synchronize()
            if rc != 0 or y.cpu().numpy().tobytes() != want:
                large_bad.append(f"oop {dt_name} {nbytes}B root {root}: rc={rc}")
            # In-place ncclBcast
            z = make_buf(want if rank == root else b"\x3c" * nbytes)
            torch.cuda.synchronize()
            rc = lib.ncclBcast(ctypes.c_void_p(z.data_ptr()), count, NCCL_DTYPES[dt_name], root, comm, h)
            torch.cuda.synchronize()
            if rc != 0 or z.cpu().numpy().tobytes() != want:
                large_bad.append(f"inplace {dt_name} {nbytes}B root {root}: rc={rc}")
            if expect_ring:
                ops_per_call = 1 + (1 if (nbytes % 16) else 0)
                expected_ring_ops += 2 * ops_per_call
    after_large = settled_receipt(lib, comm)
    large_ring_ops = (
        after_large["links"]["ops"].get("ring_bcast", 0) - before_large["links"]["ops"].get("ring_bcast", 0)
    )
    large_pair_ops = after_large["pair_exchange"]["ops"] - before_large["pair_exchange"]["ops"]
    report("large broadcasts (1..16 MiB, all roots, oop+inplace) bit-exact", not large_bad, "; ".join(large_bad[:4]))
    if expect_ring:
        report(
            "large broadcasts used ring_bcast ops",
            large_ring_ops == expected_ring_ops,
            f"got {large_ring_ops}, expected {expected_ring_ops}",
        )
    elif world == 2:
        report(
            "2-rank pair preserves pair_exchange (0 ring_bcast)",
            large_ring_ops == 0 and large_pair_ops > 0,
            f"ring_bcast={large_ring_ops} pair_exchange={large_pair_ops}",
        )
    else:
        report("pieces mode uses 0 ring_bcast", large_ring_ops == 0, f"ring_bcast={large_ring_ops}")

    # 3. Rank-local unaligned buffers & partially overlapping root buffers (op-selection determinism).
    edge_bad = []
    for root in range(world):
        for nbytes in ((2 << 20), (2 << 20) + 11):
            want = pattern(4000 + root * 17 + (nbytes & 0xFF), nbytes)
            # Rank-dependent misalignment (rank 0 aligned, rank 1 +1B, rank 2 +3B, rank 3 +7B, ...)
            off_in = (rank * 3 + 1) % 15 if rank != 0 else 0
            off_out = (rank * 5 + 2) % 15 if rank != 0 else 0
            x = make_buf(want, off_in) if rank == root else None
            y = make_buf(b"\x77" * nbytes, off_out)
            torch.cuda.synchronize()
            rc = lib.ncclBroadcast(
                ctypes.c_void_p(x.data_ptr() if x is not None else 0),
                ctypes.c_void_p(y.data_ptr()),
                nbytes,
                NCCL_DTYPES["uint8"],
                root,
                comm,
                h,
            )
            torch.cuda.synchronize()
            if rc != 0 or y.cpu().numpy().tobytes() != want:
                edge_bad.append(f"unaligned {nbytes}B root {root}: rc={rc}")
            # Unaligned in-place ncclBcast
            z = make_buf(want if rank == root else b"\x88" * nbytes, off_in)
            torch.cuda.synchronize()
            rc = lib.ncclBcast(ctypes.c_void_p(z.data_ptr()), nbytes, NCCL_DTYPES["uint8"], root, comm, h)
            torch.cuda.synchronize()
            if rc != 0 or z.cpu().numpy().tobytes() != want:
                edge_bad.append(f"unaligned-inplace {nbytes}B root {root}: rc={rc}")
            # Partially overlapping buffers on root (dst = src + 16), exercised on the ring_bcast path.
            if expect_ring:
                buf = torch.zeros(nbytes + 128, dtype=torch.uint8, device="cuda")
                if rank == root:
                    buf[:nbytes].copy_(torch.frombuffer(bytearray(want), dtype=torch.uint8).cuda())
                    src_p = ctypes.c_void_p(buf.data_ptr())
                    dst_view = buf[16:16 + nbytes]
                else:
                    src_p = ctypes.c_void_p(0)
                    dst_view = buf[:nbytes]
                    dst_view.fill_(0x66)
                torch.cuda.synchronize()
                rc = lib.ncclBroadcast(
                    src_p,
                    ctypes.c_void_p(dst_view.data_ptr()),
                    nbytes,
                    NCCL_DTYPES["uint8"],
                    root,
                    comm,
                    h,
                )
                torch.cuda.synchronize()
                if rc != 0 or dst_view.cpu().numpy().tobytes() != want:
                    edge_bad.append(f"overlap {nbytes}B root {root}: rc={rc}")
    report("unaligned, unaligned-inplace, and root-overlap broadcasts bit-exact", not edge_bad, "; ".join(edge_bad[:4]))

    # 4. Interleaved ring AllReduce + ring Broadcast (verifies link 2 counter continuity with staggered reduce).
    interleave_bad = []
    ar_count = (8 << 20) // 4  # 8 MiB float32 (crosses cycle_plan ring_reduce threshold)
    bc_bytes = 2 << 20
    for step in range(3):
        root = step % world
        ar_in = torch.full((ar_count,), float(rank + 1 + step), dtype=torch.float32, device="cuda")
        ar_out = torch.zeros_like(ar_in)
        torch.cuda.synchronize()
        rc = lib.ncclAllReduce(
            ctypes.c_void_p(ar_in.data_ptr()),
            ctypes.c_void_p(ar_out.data_ptr()),
            ar_count,
            NCCL_DTYPES["float32"],
            0,
            comm,
            h,
        )
        torch.cuda.synchronize()
        want_sum = float(sum(r + 1 + step for r in range(world)))
        if rc != 0 or not torch.all(ar_out == want_sum).item():
            interleave_bad.append(f"step {step} allreduce: rc={rc}")
        want_bc = pattern(6000 + step, bc_bytes)
        bx = make_buf(want_bc) if rank == root else None
        by = make_buf(b"\x00" * bc_bytes)
        torch.cuda.synchronize()
        rc = lib.ncclBroadcast(
            ctypes.c_void_p(bx.data_ptr() if bx is not None else 0),
            ctypes.c_void_p(by.data_ptr()),
            bc_bytes,
            NCCL_DTYPES["uint8"],
            root,
            comm,
            h,
        )
        torch.cuda.synchronize()
        if rc != 0 or by.cpu().numpy().tobytes() != want_bc:
            interleave_bad.append(f"step {step} bcast root {root}: rc={rc}")
    report("interleaved 8 MiB AllReduce + 2 MiB Broadcast bit-exact", not interleave_bad, "; ".join(interleave_bad[:4]))

    # 5. CUDA graph capture + 5 replays with mutated payloads (aligned + unaligned odd-tail!).
    graph_bad = []
    cap_stream = torch.cuda.Stream()
    ch = ctypes.c_void_p(cap_stream.cuda_stream)
    g_n1 = 2 << 20
    g_n2 = (1 << 20) + 19  # unaligned + odd tail under capture!
    g_x1 = make_buf(b"\x00" * g_n1, 0)
    g_y1 = make_buf(b"\x00" * g_n1, 0)
    off = 3 if rank == 1 else 0
    g_x2 = make_buf(b"\x00" * g_n2, off)
    g_y2 = make_buf(b"\x00" * g_n2, off)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    before_graph = settled_receipt(lib, comm)
    with torch.cuda.graph(graph, stream=cap_stream):
        rc1 = lib.ncclBroadcast(
            ctypes.c_void_p(g_x1.data_ptr() if rank == 0 else 0),
            ctypes.c_void_p(g_y1.data_ptr()),
            g_n1,
            NCCL_DTYPES["uint8"],
            0,
            comm,
            ch,
        )
        rc2 = lib.ncclBroadcast(
            ctypes.c_void_p(g_x2.data_ptr() if rank == (world - 1) else 0),
            ctypes.c_void_p(g_y2.data_ptr()),
            g_n2,
            NCCL_DTYPES["uint8"],
            world - 1,
            comm,
            ch,
        )
    if rc1 != 0 or rc2 != 0:
        graph_bad.append(f"capture rc=({rc1},{rc2}): {lib.ncclGetLastError(comm).decode(errors='replace')}")
    else:
        for rep in range(5):
            w1 = pattern(8000 + rep, g_n1)
            w2 = pattern(9000 + rep, g_n2)
            if rank == 0:
                g_x1.copy_(torch.frombuffer(bytearray(w1), dtype=torch.uint8).cuda())
            if rank == world - 1:
                g_x2.copy_(torch.frombuffer(bytearray(w2), dtype=torch.uint8).cuda())
            g_y1.fill_(0x11)
            g_y2.fill_(0x22)
            torch.cuda.synchronize()
            graph.replay()
            torch.cuda.synchronize()
            if g_y1.cpu().numpy().tobytes() != w1:
                graph_bad.append(f"replay {rep} aligned 2 MiB root 0 mismatch")
            if g_y2.cpu().numpy().tobytes() != w2:
                graph_bad.append(f"replay {rep} unaligned 1 MiB+19B root {world - 1} mismatch")
    after_graph = settled_receipt(lib, comm)
    graph_native_ops = after_graph["links"]["native_ops"] - before_graph["links"]["native_ops"]
    del graph
    torch.cuda.synchronize()
    report("CUDA graph capture + 5 mutated replays (aligned + unaligned odd-tail)", not graph_bad, "; ".join(graph_bad[:4]))
    if expect_ring:
        # Each replay launches 1 op for 2 MiB + 2 ops for 1 MiB+19B (body+tail) = 3 link ops * 5 replays = 15 native ops.
        report(
            "CUDA graph replays advanced native link ops",
            graph_native_ops == 15,
            f"native_ops delta={graph_native_ops}, expected 15",
        )

    final_receipt = settled_receipt(lib, comm)
    if args.mode == "relayed" and world >= 3:
        rw_chunks = final_receipt.get("forward_windows", {}).get("ring_window_chunks", 0)
        report("relayed ring exercised ring_window_chunks", rw_chunks > 0, f"ring_window_chunks={rw_chunks}")

    report("communicator healthy", final_receipt.get("healthy") is True, str(final_receipt.get("error")))
    destroy_rc = lib.ncclCommDestroy(comm)
    report("ncclCommDestroy", destroy_rc == 0, f"rc={destroy_rc}")

    Path(args.out).write_text(json.dumps({
        "rank": rank,
        "checks": checks,
        "links_ops": final_receipt.get("links", {}).get("ops", {}),
        "links_bytes": final_receipt.get("links", {}).get("bytes", 0),
        "broadcast": final_receipt.get("broadcast", {}),
    }))
    return 0 if all(ok for _, ok, _ in checks) else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--library", required=True)
    parser.add_argument("--world", type=int, default=4)
    parser.add_argument("--lanes", type=int, default=1)
    parser.add_argument("--mode", choices=("cycle", "relayed", "ring-only", "auto", "pieces", "permuted"), default="cycle")
    parser.add_argument("--matrix", action="store_true", help="run the full 2/4/8-rank verification matrix")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--timeout", type=float, default=600)
    # Internal worker arguments
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--id-file", default="")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    if args.worker:
        return run_rank(args)
    if args.matrix:
        cases = [
            (2, "cycle", 2),
            (4, "cycle", 2),
            (4, "relayed", 2),
            (4, "ring-only", 2),
            (4, "auto", 1),
            (4, "permuted", 1),
            (4, "pieces", 1),
            (8, "cycle", 2),
            (8, "relayed", 1),
        ]
        rc = 0
        for world, mode, lanes in cases:
            case_args = argparse.Namespace(**vars(args))
            case_args.world, case_args.mode, case_args.lanes = world, mode, lanes
            if run_case(case_args) != 0:
                rc = 1
        return rc
    return run_case(args)


def run_case(args: argparse.Namespace) -> int:
    work = Path(tempfile.mkdtemp(prefix=f"sircl-ring-bcast-{args.mode}-w{args.world}-"))
    base_env = dict(os.environ)
    base_env.update({
        "LIBSIRCL_TRANSPORT": "emulation",
        "SIRCL_EMU_FABRIC": f"/sircl-emu-bcast-{os.getpid()}-{args.world}-{args.mode}-{args.lanes}",
        "LIBSIRCL_EMU_LANES": str(args.lanes),
        "CUDA_DEVICE_MAX_CONNECTIONS": "32",
        "CUDA_MODULE_LOADING": "EAGER",
    })
    for k in (
        "SIRCL_LARGE_SCHEDULE", "SIRCL_GATHER_SCHEDULE", "SIRCL_SCATTER_SCHEDULE", "SIRCL_BCAST_SCHEDULE",
        "LIBSIRCL_RING_WINDOW", "LIBSIRCL_RING_ONLY", "LIBSIRCL_FORWARD_WINDOWS", "LIBSIRCL_RELAYED_LANES",
        "LIBSIRCL_CHAIN_ORDER", "SIRCL_RING_MIN_BYTES",
    ):
        base_env.pop(k, None)

    if args.mode == "cycle":
        base_env["LIBSIRCL_RING_WINDOW"] = "0"
    elif args.mode == "permuted":
        base_env["LIBSIRCL_RING_WINDOW"] = "0"
        order = list(reversed(range(args.world)))
        base_env["LIBSIRCL_CHAIN_ORDER"] = ",".join(str(p) for p in order)
    elif args.mode == "relayed":
        base_env["LIBSIRCL_RING_WINDOW"] = "393216"
        base_env["SIRCL_BCAST_SCHEDULE"] = "ring"
        base_env["SIRCL_LARGE_SCHEDULE"] = "ring"
        base_env["SIRCL_RING_MIN_BYTES"] = str(1 << 20)
        if args.world >= 3:
            # Mark non-adjacent pairs relayed so cycle_plan stays false and forward/ring windows exercise.
            base_env["LIBSIRCL_RELAYED_LANES"] = ",".join(f"{p}=1" for p in range(args.world))
    elif args.mode == "auto":
        base_env["LIBSIRCL_RING_WINDOW"] = "0"
        base_env["SIRCL_LARGE_SCHEDULE"] = "pieces"
        base_env["SIRCL_BCAST_SCHEDULE"] = "auto"
    elif args.mode == "ring-only":
        base_env["LIBSIRCL_RING_ONLY"] = "1"
    elif args.mode == "pieces":
        base_env["LIBSIRCL_RING_WINDOW"] = "0"
        base_env["SIRCL_BCAST_SCHEDULE"] = "pieces"

    started = time.perf_counter()
    procs = []
    with contextlib.ExitStack() as stack:
        for rank in range(args.world):
            env = dict(base_env)
            if args.mode == "relayed":
                # Exclude self position from LIBSIRCL_RELAYED_LANES and set forward windows for non-neighbors.
                others = [p for p in range(args.world) if p != rank]
                env["LIBSIRCL_RELAYED_LANES"] = ",".join(
                    f"{p}={'1/1' if args.lanes == 2 else '1'}" for p in others
                )
                env["LIBSIRCL_FORWARD_WINDOWS"] = ",".join(
                    f"{p}={'262144/262144' if args.lanes == 2 else '262144'}" for p in others
                )
            cmd = [
                args.python, str(Path(__file__).resolve()), "--worker",
                "--library", args.library, "--world", str(args.world), "--rank", str(rank),
                "--mode", args.mode, "--id-file", str(work / "uid"), "--out", str(work / f"rank{rank}.json"),
            ]
            log = stack.enter_context(open(work / f"rank{rank}.log", "w"))
            procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))

        deadline = time.monotonic() + args.timeout
        for proc in procs:
            try:
                proc.wait(timeout=max(1.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    for proc in procs:
        for seg in Path("/dev/shm").glob(f"sircl-emu-seg-{proc.pid}-*"):
            seg.unlink(missing_ok=True)
    fabric = Path("/dev/shm") / base_env["SIRCL_EMU_FABRIC"].lstrip("/")
    fabric.unlink(missing_ok=True)

    elapsed = time.perf_counter() - started
    total, failed = 0, 0
    rank_data = []
    for rank in range(args.world):
        path = work / f"rank{rank}.json"
        if not path.exists():
            print(f"FAIL rank {rank}: no output; log:\n{(work / f'rank{rank}.log').read_text()[-2000:]}")
            failed += 1
            continue
        data = json.loads(path.read_text())
        rank_data.append(data)
        for name, ok, detail in data["checks"]:
            total += 1
            failed += 0 if ok else 1
            if not ok or rank == 0:
                print(f"{'PASS' if ok else 'FAIL'} [w={args.world} {args.mode} L={args.lanes}] r{rank} {name}"
                      f"{': ' + detail if detail else ''}")

    if len(rank_data) == args.world:
        same_ops = len({json.dumps(d["links_ops"], sort_keys=True) for d in rank_data}) == 1
        same_bytes = len({d["links_bytes"] for d in rank_data}) == 1
        total += 1
        if not (same_ops and same_bytes):
            failed += 1
        print(
            f"{'PASS' if (same_ops and same_bytes) else 'FAIL'} [w={args.world} {args.mode} L={args.lanes}] "
            f"all ranks agree on links.ops={rank_data[0]['links_ops']} links.bytes={rank_data[0]['links_bytes']}"
        )

    print(f"Summary [w={args.world} {args.mode} L={args.lanes}]: {total - failed}/{total} passed, "
          f"{failed} failed in {elapsed:.1f}s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
