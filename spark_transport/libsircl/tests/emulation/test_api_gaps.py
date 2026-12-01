#!/usr/bin/env python3
"""GPU-emulation checks for PreMulSum, ncclMemAlloc/CommRegister, and ncclCommSuspend/Resume.

Spawns W rank processes on one local GPU over the emulation transport (LIBSIRCL_TRANSPORT=emulation)
and checks bit-exact results against the host model in fold_model.py.

Usage:
  python tests/emulation/test_api_gaps.py --library build/libsircl.so --world 2
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import fold_model  # noqa: E402
import unique_id  # noqa: E402
from unique_id import UniqueId  # noqa: E402

SUCCESS, INVALID_ARGUMENT, INVALID_USAGE = 0, 4, 5
NCCL_SUSPEND_MEM = 1
SCALAR_DEVICE, SCALAR_HOST_IMMEDIATE = 0, 1


def bind_library(path: str) -> C.CDLL:
    lib = C.CDLL(path)
    lib.ncclGetLastError.argtypes = [C.c_void_p]
    lib.ncclGetLastError.restype = C.c_char_p
    lib.ncclGetUniqueId.argtypes = [C.POINTER(UniqueId)]
    lib.ncclCommInitRank.argtypes = [C.POINTER(C.c_void_p), C.c_int, UniqueId, C.c_int]
    lib.ncclCommFinalize.argtypes = [C.c_void_p]
    lib.ncclCommDestroy.argtypes = [C.c_void_p]
    lib.ncclCommAbort.argtypes = [C.c_void_p]
    lib.ncclCommSuspend.argtypes = [C.c_void_p, C.c_int]
    lib.ncclCommResume.argtypes = [C.c_void_p]
    lib.ncclMemAlloc.argtypes = [C.POINTER(C.c_void_p), C.c_size_t]
    lib.ncclMemFree.argtypes = [C.c_void_p]
    lib.ncclCommRegister.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.POINTER(C.c_void_p)]
    lib.ncclCommDeregister.argtypes = [C.c_void_p, C.c_void_p]
    lib.ncclRedOpCreatePreMulSum.argtypes = [C.POINTER(C.c_int), C.c_void_p, C.c_int, C.c_int, C.c_void_p]
    lib.ncclRedOpDestroy.argtypes = [C.c_int, C.c_void_p]
    lib.ncclAllReduce.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int, C.c_int, C.c_void_p, C.c_void_p]
    lib.ncclReduce.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int, C.c_int, C.c_int, C.c_void_p, C.c_void_p]
    lib.ncclReduceScatter.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int, C.c_int, C.c_void_p, C.c_void_p]
    lib.ncclAllGather.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int, C.c_void_p, C.c_void_p]
    lib.ncclSend.argtypes = [C.c_void_p, C.c_size_t, C.c_int, C.c_int, C.c_void_p, C.c_void_p]
    lib.sirclGetReceipt.argtypes = [C.c_void_p, C.c_char_p, C.c_size_t, C.POINTER(C.c_size_t)]
    return lib


def receipt_of(lib: C.CDLL, comm: C.c_void_p) -> dict:
    need = C.c_size_t(0)
    assert lib.sirclGetReceipt(comm, None, 0, C.byref(need)) == SUCCESS
    buf = C.create_string_buffer(need.value + 1)
    assert lib.sirclGetReceipt(comm, buf, len(buf), C.byref(need)) == SUCCESS
    return json.loads(buf.value.decode())


def scalar_for(torch, dtype_name: str, rank: int, mult: int = 1):
    """Distinct per-rank scalar encoded as raw bytes + model value."""
    import numpy as np

    _, _, kind = fold_model.TYPES[dtype_name]
    if fold_model.is_integer(dtype_name):
        raw_val = (rank + 2) * mult
        arr = np.array([raw_val], dtype=kind)
        return arr.tobytes(), arr[0]
    raw_val = (0.25 * (rank + 1)) * mult
    wide = np.float64 if dtype_name == "float64" else np.float32
    raw = fold_model.encode(torch, dtype_name, np.array([raw_val], dtype=wide))
    val = fold_model.decode(torch, dtype_name, raw)[0]
    return raw, val


def premul_model(torch, dtype_name: str, values, scalar_val):
    """Host reference for sircl_premul_d<DT>: local per-rank multiply rounded to element dtype."""
    import numpy as np

    _, _, kind = fold_model.TYPES[dtype_name]
    if fold_model.is_integer(dtype_name):
        twin = fold_model.UNSIGNED[kind]
        prod = values.view(twin) * np.array([scalar_val], dtype=kind).view(twin)[0]
        return prod.view(kind)
    wide = np.float64 if dtype_name == "float64" else np.float32
    prod = values.astype(wide) * wide(scalar_val)
    return fold_model.decode(torch, dtype_name, fold_model.encode(torch, dtype_name, prod))


def bytes_to_gpu(torch, data: bytes):
    return torch.frombuffer(bytearray(data), dtype=torch.uint8).cuda()


def gpu_to_bytes(tensor) -> bytes:
    return tensor.cpu().numpy().tobytes()


def run_rank(args) -> int:
    import torch

    torch.cuda.set_device(0)
    lib = bind_library(args.library)
    world, rank = args.world, args.rank
    stream = torch.cuda.Stream()
    sptr = C.c_void_p(stream.cuda_stream)
    results: list[tuple[str, bool, str]] = []

    def report(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, bool(ok), detail))

    uid = unique_id.share(lib, rank, world, id_file=args.id_file)
    comm = C.c_void_p()
    rc = lib.ncclCommInitRank(C.byref(comm), world, uid, rank)
    if rc != SUCCESS:
        report("init", False, f"rc={rc}: {lib.ncclGetLastError(None).decode()}")
        Path(args.out).write_text(json.dumps({"rank": rank, "checks": results}))
        return 1

    # 1. PreMulSum across all 12 datatypes (both host-immediate and device-resident, unequal per-rank scalars).
    count = 97
    for dtype_name, (dt_id, item_bytes, _) in fold_model.TYPES.items():
        all_inputs = fold_model.inputs(torch, dtype_name, "sum", world, count, seed=100 + dt_id)
        for residence_name, residence in (("host", SCALAR_HOST_IMMEDIATE), ("device", SCALAR_DEVICE)):
            mult = 1 if residence == SCALAR_HOST_IMMEDIATE else 2
            scalars = [scalar_for(torch, dtype_name, r, mult=mult) for r in range(world)]
            my_scalar_bytes, _ = scalars[rank]
            premultiplied = [premul_model(torch, dtype_name, all_inputs[r][1], scalars[r][1]) for r in range(world)]
            want_bytes = fold_model.fold(torch, dtype_name, "sum", premultiplied, world)

            op = C.c_int(0)
            if residence == SCALAR_HOST_IMMEDIATE:
                host_buf = C.create_string_buffer(my_scalar_bytes, len(my_scalar_bytes))
                c_rc = lib.ncclRedOpCreatePreMulSum(C.byref(op), host_buf, dt_id, residence, comm)
                # Overwrite host_buf immediately to verify ncclScalarHostImmediate copied the scalar at create time.
                C.memset(host_buf, 0, len(my_scalar_bytes))
            else:
                dev_scalar = torch.zeros(len(my_scalar_bytes), dtype=torch.uint8, device="cuda")
                c_rc = lib.ncclRedOpCreatePreMulSum(C.byref(op), C.c_void_p(dev_scalar.data_ptr()), dt_id,
                                                    residence, comm)
                # Populate device scalar AFTER op creation to prove device-side dereference at launch time.
                with torch.cuda.stream(stream):
                    dev_scalar.copy_(bytes_to_gpu(torch, my_scalar_bytes))

            src = bytes_to_gpu(torch, all_inputs[rank][0])
            dst = torch.empty_like(src)
            torch.cuda.synchronize()
            with torch.cuda.stream(stream):
                a_rc = lib.ncclAllReduce(C.c_void_p(src.data_ptr()), C.c_void_p(dst.data_ptr()), count, dt_id,
                                         op.value, comm, sptr)
            # Destroy immediately after enqueue (before stream sync) as NCCL permits.
            d_rc = lib.ncclRedOpDestroy(op.value, comm)
            torch.cuda.synchronize()
            got = gpu_to_bytes(dst)
            report(f"premul allreduce {dtype_name} {residence_name}",
                   c_rc == 0 and a_rc == 0 and d_rc == 0 and got == want_bytes,
                   f"c={c_rc} a={a_rc} d={d_rc} match={got == want_bytes}")

    # 2. PreMulSum ncclReduce (each root, non-root buffer untouched) and ncclReduceScatter (eager & in-place).
    for dtype_name in ("float32", "bfloat16", "int32"):
        dt_id, item_bytes, _ = fold_model.TYPES[dtype_name]
        # Reduce
        red_count = 65
        all_inputs = fold_model.inputs(torch, dtype_name, "sum", world, red_count, seed=300 + dt_id)
        scalars = [scalar_for(torch, dtype_name, r, mult=1) for r in range(world)]
        premultiplied = [premul_model(torch, dtype_name, all_inputs[r][1], scalars[r][1]) for r in range(world)]
        want_bytes = fold_model.fold(torch, dtype_name, "sum", premultiplied, world)
        host_buf = C.create_string_buffer(scalars[rank][0], len(scalars[rank][0]))
        op = C.c_int(0)
        assert lib.ncclRedOpCreatePreMulSum(C.byref(op), host_buf, dt_id, SCALAR_HOST_IMMEDIATE, comm) == 0
        for root in range(world):
            src = bytes_to_gpu(torch, all_inputs[rank][0])
            sentinel = b"\x5a" * (red_count * item_bytes)
            dst = bytes_to_gpu(torch, sentinel)
            torch.cuda.synchronize()
            with torch.cuda.stream(stream):
                rc = lib.ncclReduce(C.c_void_p(src.data_ptr()),
                                    C.c_void_p(dst.data_ptr() if rank == root else 0),
                                    red_count, dt_id, op.value, root, comm, sptr)
            torch.cuda.synchronize()
            got = gpu_to_bytes(dst)
            expected = want_bytes if rank == root else sentinel
            report(f"premul reduce {dtype_name} root={root}", rc == 0 and got == expected,
                   f"rc={rc} match={got == expected}")
        assert lib.ncclRedOpDestroy(op.value, comm) == 0

        # ReduceScatter (out-of-place and in-place)
        rs_chunk = 53
        rs_inputs = fold_model.inputs(torch, dtype_name, "sum", world, world * rs_chunk, seed=400 + dt_id)
        scalars = [scalar_for(torch, dtype_name, r, mult=2) for r in range(world)]
        rs_premul = [premul_model(torch, dtype_name, rs_inputs[r][1], scalars[r][1]) for r in range(world)]
        my_slice = [arr[rank * rs_chunk:(rank + 1) * rs_chunk] for arr in rs_premul]
        want_rs = fold_model.fold(torch, dtype_name, "sum", my_slice, world)
        dev_sc = bytes_to_gpu(torch, scalars[rank][0])
        op = C.c_int(0)
        assert lib.ncclRedOpCreatePreMulSum(C.byref(op), C.c_void_p(dev_sc.data_ptr()), dt_id,
                                            SCALAR_DEVICE, comm) == 0
        src = bytes_to_gpu(torch, rs_inputs[rank][0])
        dst = torch.empty(rs_chunk * item_bytes, dtype=torch.uint8, device="cuda")
        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            rc1 = lib.ncclReduceScatter(C.c_void_p(src.data_ptr()), C.c_void_p(dst.data_ptr()), rs_chunk, dt_id,
                                        op.value, comm, sptr)
        torch.cuda.synchronize()
        got1 = gpu_to_bytes(dst)
        # In-place ReduceScatter
        in_place = bytes_to_gpu(torch, rs_inputs[rank][0])
        in_dst_off = rank * rs_chunk * item_bytes
        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            rc2 = lib.ncclReduceScatter(C.c_void_p(in_place.data_ptr()), C.c_void_p(in_place.data_ptr() + in_dst_off),
                                        rs_chunk, dt_id, op.value, comm, sptr)
        torch.cuda.synchronize()
        got2 = gpu_to_bytes(in_place[in_dst_off:in_dst_off + rs_chunk * item_bytes])
        assert lib.ncclRedOpDestroy(op.value, comm) == 0
        report(f"premul reducescatter {dtype_name} eager+inplace",
               rc1 == 0 and rc2 == 0 and got1 == want_rs and got2 == want_rs,
               f"rc1={rc1} rc2={rc2} m1={got1 == want_rs} m2={got2 == want_rs}")

    # 3. PreMulSum device scalar inside CUDA graph capture: mutating the device scalar between replays changes output.
    g_count = 128
    gx = torch.full((g_count,), float(rank + 1), dtype=torch.float32, device="cuda")
    gy = torch.empty_like(gx)
    g_scalar = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    g_op = C.c_int(0)
    assert lib.ncclRedOpCreatePreMulSum(C.byref(g_op), C.c_void_p(g_scalar.data_ptr()), 7, SCALAR_DEVICE, comm) == 0
    graph = torch.cuda.CUDAGraph()
    cap = torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph, stream=cap):
        g_rc = lib.ncclAllReduce(C.c_void_p(gx.data_ptr()), C.c_void_p(gy.data_ptr()), g_count, 7, g_op.value, comm,
                                 C.c_void_p(cap.cuda_stream))
    assert lib.ncclRedOpDestroy(g_op.value, comm) == 0
    replay_ok = g_rc == 0
    for factor in (2.0, 5.0):
        g_scalar.fill_(factor * (rank + 1))
        torch.cuda.synchronize()
        graph.replay()
        torch.cuda.synchronize()
        want_val = sum(float(r + 1) * (factor * (r + 1)) for r in range(world))
        replay_ok = replay_ok and bool((gy == want_val).all())
    report("premul device scalar CUDA graph capture + dynamic scalar replay", replay_ok)

    # 4. 1-rank communicator PreMulSum (must multiply by scalar, not copy identity) + foreign op refusal.
    solo_uid = UniqueId()
    assert lib.ncclGetUniqueId(C.byref(solo_uid)) == 0
    solo = C.c_void_p()
    assert lib.ncclCommInitRank(C.byref(solo), 1, solo_uid, 0) == 0
    solo_op = C.c_int(0)
    solo_sc = C.c_float(3.5)
    assert lib.ncclRedOpCreatePreMulSum(C.byref(solo_op), C.byref(solo_sc), 7, SCALAR_HOST_IMMEDIATE, solo) == 0
    sx = torch.tensor([1.0, -2.0, 4.0, 0.5], dtype=torch.float32, device="cuda")
    sy = torch.empty_like(sx)
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        solo_rc = lib.ncclAllReduce(C.c_void_p(sx.data_ptr()), C.c_void_p(sy.data_ptr()), 4, 7, solo_op.value,
                                    solo, sptr)
    torch.cuda.synchronize()
    # Foreign op check: passing solo_op to multi-rank comm must fail with ncclInvalidArgument.
    foreign_rc = lib.ncclAllReduce(C.c_void_p(sx.data_ptr()), C.c_void_p(sy.data_ptr()), 4, 7, solo_op.value,
                                   comm, sptr)
    assert lib.ncclRedOpDestroy(solo_op.value, solo) == 0
    assert lib.ncclCommDestroy(solo) == 0
    report("1-rank PreMulSum scales input and foreign op refused",
           solo_rc == 0 and foreign_rc == INVALID_ARGUMENT and torch.allclose(sy, sx * 3.5))

    # 5. ncclMemAlloc / ncclMemFree + ncclCommRegister / ncclCommDeregister on real GPU memory.
    mptr = C.c_void_p()
    nbytes = 4096
    m_alloc = lib.ncclMemAlloc(C.byref(mptr), nbytes)
    reg_h = C.c_void_p()
    r_reg = lib.ncclCommRegister(comm, mptr, nbytes, C.byref(reg_h))
    # Use the allocated/registered buffer as destination of an AllReduce.
    src_f32 = torch.full((nbytes // 4,), float(rank + 1), dtype=torch.float32, device="cuda")
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        ar_reg = lib.ncclAllReduce(C.c_void_p(src_f32.data_ptr()), mptr, nbytes // 4, 7, 0, comm, sptr)
    torch.cuda.synchronize()
    r_dereg = lib.ncclCommDeregister(comm, reg_h)
    r_double = lib.ncclCommDeregister(comm, reg_h)
    m_free = lib.ncclMemFree(mptr)
    zero_p = C.c_void_p(0x1234)
    m_zero = lib.ncclMemAlloc(C.byref(zero_p), 0)
    m_null_free = lib.ncclMemFree(None)
    report("ncclMemAlloc/Free + ncclCommRegister/Deregister on real GPU",
           m_alloc == 0 and mptr.value and r_reg == 0 and reg_h.value and ar_reg == 0
           and r_dereg == 0 and r_double == INVALID_ARGUMENT and m_free == 0
           and m_zero == 0 and zero_p.value is None and m_null_free == 0)

    # 6. ncclCommSuspend / ncclCommResume on a fresh multi-rank communicator (no prior graph capture so
    #    both eager staging buffers and scratch buffers are freed under NCCL_SUSPEND_MEM, then restored!).
    uid2 = unique_id.share(lib, rank, world, id_file=args.id_file + ".s2")
    comm2 = C.c_void_p()
    assert lib.ncclCommInitRank(C.byref(comm2), world, uid2, rank) == 0
    # Run an unaligned collective to allocate eager staging buffer before suspend.
    big = torch.arange(1, 2048 + 1, dtype=torch.float32, device="cuda") * float(rank + 1)
    big_unaligned = torch.empty(2048 + 4, dtype=torch.float32, device="cuda")[1:2049]
    big_unaligned.copy_(big)
    out_before = torch.empty(2048 + 4, dtype=torch.float32, device="cuda")[1:2049]
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        assert lib.ncclAllReduce(C.c_void_p(big_unaligned.data_ptr()), C.c_void_p(out_before.data_ptr()),
                                 2048, 7, 0, comm2, sptr) == 0
    torch.cuda.synchronize()
    want_big = torch.arange(1, 2048 + 1, dtype=torch.float32, device="cuda") * float(sum(range(1, world + 1)))
    before_ok = torch.equal(out_before.cpu(), want_big.cpu())

    # Suspend with NCCL_SUSPEND_MEM -> reject collectives/P2P/double-suspend, receipt reflects suspended + 0 stage bufs.
    s_rc = lib.ncclCommSuspend(comm2, NCCL_SUSPEND_MEM)
    s_double = lib.ncclCommSuspend(comm2, NCCL_SUSPEND_MEM)
    r_susp = receipt_of(lib, comm2)
    coll_while_susp = lib.ncclAllReduce(C.c_void_p(big_unaligned.data_ptr()), C.c_void_p(out_before.data_ptr()),
                                        2048, 7, 0, comm2, sptr)
    p2p_while_susp = lib.ncclSend(C.c_void_p(big_unaligned.data_ptr()), 16, 7, (rank + 1) % world, comm2, sptr)

    # Resume -> collectives & PreMulSum work bit-exactly again!
    res_rc = lib.ncclCommResume(comm2)
    res_double = lib.ncclCommResume(comm2)
    r_res = receipt_of(lib, comm2)
    out_after = torch.empty_like(out_before)
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        ar_after = lib.ncclAllReduce(C.c_void_p(big_unaligned.data_ptr()), C.c_void_p(out_after.data_ptr()),
                                     2048, 7, 0, comm2, sptr)
    torch.cuda.synchronize()
    after_ok = ar_after == 0 and torch.equal(out_after.cpu(), want_big.cpu())
    report("ncclCommSuspend/Resume quiesces, refuses ops while suspended, restores bit-exact collectives",
           before_ok and s_rc == 0 and s_double == INVALID_USAGE and r_susp["suspended"] is True
           and r_susp["links"]["stage_buffers"] == 0 and coll_while_susp == INVALID_USAGE
           and p2p_while_susp == INVALID_USAGE and res_rc == 0 and res_double == INVALID_USAGE
           and r_res["suspended"] is False and after_ok)

    # 7. Suspend-then-destroy WITHOUT resume across all ranks must succeed cleanly with zero deadlock.
    s2_rc = lib.ncclCommSuspend(comm2, NCCL_SUSPEND_MEM)
    d2_rc = lib.ncclCommDestroy(comm2)
    report("ncclCommDestroy while suspended succeeds cleanly without resume", s2_rc == 0 and d2_rc == 0)

    # 8. Suspend-then-abort WITHOUT resume.
    uid3 = unique_id.share(lib, rank, world, id_file=args.id_file + ".s3")
    comm3 = C.c_void_p()
    assert lib.ncclCommInitRank(C.byref(comm3), world, uid3, rank) == 0
    s3_rc = lib.ncclCommSuspend(comm3, 0)
    a3_rc = lib.ncclCommAbort(comm3)
    report("ncclCommAbort while suspended succeeds cleanly without resume", s3_rc == 0 and a3_rc == 0)

    assert lib.ncclCommFinalize(comm) == 0
    assert lib.ncclCommDestroy(comm) == 0
    Path(args.out).write_text(json.dumps({"rank": rank, "checks": results}))
    return 0 if all(ok for _, ok, _ in results) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--library", required=True)
    parser.add_argument("--world", type=int, default=2)
    parser.add_argument("--rank", type=int, default=-1)
    parser.add_argument("--id-file", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()
    if args.rank >= 0:
        return run_rank(args)

    work = Path(tempfile.mkdtemp(prefix="sircl-api-gaps-"))
    env = dict(os.environ)
    env.update({
        "LIBSIRCL_TRANSPORT": "emulation",
        "SIRCL_EMU_FABRIC": f"/sircl-emu-apigaps-{os.getpid()}",
        "LIBSIRCL_EMU_LANES": "1",
        "CUDA_DEVICE_MAX_CONNECTIONS": "32",
        "CUDA_MODULE_LOADING": "EAGER",
    })
    procs = []
    for r in range(args.world):
        cmd = [args.python, str(Path(__file__).resolve()), "--library", args.library,
               "--world", str(args.world), "--rank", str(r),
               "--id-file", str(work / "uid"), "--out", str(work / f"rank{r}.json")]
        log = open(work / f"rank{r}.log", "w")
        procs.append((subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log))
    codes = []
    for p, log in procs:
        codes.append(p.wait(timeout=300))
        log.close()
    for p, _ in procs:
        for seg in Path("/dev/shm").glob(f"sircl-emu-seg-{p.pid}-*"):
            seg.unlink(missing_ok=True)
    fabric = Path("/dev/shm") / env["SIRCL_EMU_FABRIC"].lstrip("/")
    fabric.unlink(missing_ok=True)

    failed = 0
    total = 0
    for r in range(args.world):
        p = work / f"rank{r}.json"
        if not p.exists():
            print(f"FAIL rank {r} (exit {codes[r]}):\n{(work / f'rank{r}.log').read_text()[-2000:]}")
            failed += 1
            continue
        data = json.loads(p.read_text())
        for name, ok, detail in data["checks"]:
            total += 1
            if not ok:
                failed += 1
            if not ok or r == 0:
                print(f"{'PASS' if ok else 'FAIL'} rank {r} {name}{': ' + detail if detail else ''}")
    print(f"{total} checks over {args.world} ranks, {failed} failed; work {work}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
