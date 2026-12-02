#!/usr/bin/env python3
"""Multi-rank GPU emulation verifier for ``integrations/sglang/libsircl_ep`` on a single CUDA GPU.

Runs 2-rank and 4-rank multi-process emulation over ``libsircl.so`` + ``libsircl_ep.so``
(``LIBSIRCL_TRANSPORT=emulation``, ``LIBSIRCL_P2P_CHANNELS=on``), driving
``SirclEpA2ADispatcher`` through real ``ctypes`` calls and checking bit-exact dispatch +
combine outputs against a PyTorch reference:

- ``--world 4`` (or 3..8): dynamic eager rounds (BF16/FP16/FP32, empty rank ``0`` tokens,
  skewed per-rank counts, multi-top-k weights, all-local routing), static arena eager
  round with rank-uniform stride, and CUDA graph capture + 6 dynamic-routing replays.
- ``--world 2``: verifies ``libsircl_ep.so`` returns ``ncclInvalidUsage`` on 2-rank
  communicators (P2P channels require 3..8 ranks), verifies ``strict=True`` raises
  ``SirclEpError``, and verifies automatic fallback over ``libsircl`` ``ncclAllGather``
  produces bit-exact MoE outputs for skewed counts including an empty rank ``0``.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class UniqueId(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_char * 128)]


def _share_unique_id(lib: ctypes.CDLL, rank: int, id_file: Path) -> UniqueId:
    uid = UniqueId()
    lib.ncclGetUniqueId.argtypes = [ctypes.POINTER(UniqueId)]
    lib.ncclGetUniqueId.restype = ctypes.c_int
    if rank == 0:
        rc = lib.ncclGetUniqueId(ctypes.byref(uid))
        if rc != 0:
            raise RuntimeError(f"ncclGetUniqueId failed with rc={rc}")
        tmp = id_file.with_suffix(".tmp")
        tmp.write_bytes(bytes(uid))
        os.replace(tmp, id_file)
        return uid
    deadline = time.monotonic() + 30.0
    while not id_file.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(f"rank {rank} timed out waiting for {id_file}")
        time.sleep(0.01)
    raw = id_file.read_bytes()
    ctypes.memmove(ctypes.byref(uid), raw, min(len(raw), 128))
    return uid


def _bind_nccl(lib: ctypes.CDLL) -> None:
    lib.ncclCommInitRank.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, UniqueId, ctypes.c_int]
    lib.ncclCommInitRank.restype = ctypes.c_int
    lib.ncclCommDestroy.argtypes = [ctypes.c_void_p]
    lib.ncclCommDestroy.restype = ctypes.c_int
    lib.ncclGetLastError.argtypes = [ctypes.c_void_p]
    lib.ncclGetLastError.restype = ctypes.c_char_p
    lib.ncclGetErrorString.argtypes = [ctypes.c_int]
    lib.ncclGetErrorString.restype = ctypes.c_char_p
    lib.ncclAllGather.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.ncclAllGather.restype = ctypes.c_int
    lib.ncclAllReduce.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.ncclAllReduce.restype = ctypes.c_int


def _run_rank(args: argparse.Namespace) -> int:
    import numpy as np
    import torch

    from integrations.sglang.libsircl_ep import (
        NCCL_FLOAT32,
        SirclEpA2ADispatcher,
        SirclEpCommunicator,
        SirclEpError,
        load_ep_library,
    )

    torch.cuda.set_device(0)
    torch.zeros(1, device="cuda")

    lib = ctypes.CDLL(args.library)
    _bind_nccl(lib)
    uid = _share_unique_id(lib, args.rank, Path(args.id_file))
    comm = ctypes.c_void_p()
    rc = lib.ncclCommInitRank(ctypes.byref(comm), args.world, uid, args.rank)
    checks: list[tuple[str, bool, str]] = []

    def report(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    def save() -> None:
        tmp = Path(args.out + ".tmp")
        tmp.write_text(json.dumps({"rank": args.rank, "checks": checks}), encoding="utf-8")
        os.replace(tmp, args.out)

    if rc != 0:
        err = lib.ncclGetLastError(None)
        report("ncclCommInitRank", False, err.decode(errors="replace") if err else f"rc={rc}")
        save()
        return 1

    stream = torch.cuda.Stream()
    rank, world = args.rank, args.world
    ep_path = args.ep_library or str(Path(args.library).with_name("libsircl_ep.so"))
    ep_lib = load_ep_library(nccl_lib=lib, environ={"SIRCL_EP_LIB": ep_path})
    comm_info = SirclEpCommunicator(nccl_lib=lib, comm=comm, world_size=world, rank=rank)

    hidden_dim = 256
    num_experts = world * 8
    local_e = num_experts // world

    def make_inputs(seed: int, n_tok: int, top_k: int, td, *, all_local: bool = False):
        g = np.random.default_rng(seed)
        if n_tok == 0:
            return (
                torch.empty((0, hidden_dim), dtype=td, device="cuda"),
                torch.empty((0, top_k), dtype=torch.int32, device="cuda"),
                torch.empty((0, top_k), dtype=torch.float32, device="cuda"),
            )
        h = torch.from_numpy(g.normal(0.0, 1.0, (n_tok, hidden_dim)).astype(np.float32)).to(dtype=td, device="cuda")
        if all_local:
            lo = rank * local_e
            ids_np = np.stack([g.choice(local_e, size=top_k, replace=False) + lo for _ in range(n_tok)]).astype(
                np.int32
            )
        else:
            ids_np = np.stack([g.choice(num_experts, size=top_k, replace=False) for _ in range(n_tok)]).astype(
                np.int32
            )
        wts_np = g.uniform(0.1, 1.0, (n_tok, top_k)).astype(np.float32)
        wts_np /= wts_np.sum(axis=1, keepdims=True)
        return h.contiguous(), torch.from_numpy(ids_np).cuda().contiguous(), torch.from_numpy(wts_np).cuda().contiguous()

    def run_expert(h_out, ids_out, wts_out, td):
        lo, hi = rank * local_e, (rank + 1) * local_e
        mask = (ids_out >= lo) & (ids_out < hi)
        scale = (wts_out * mask.to(torch.float32)).sum(dim=1, keepdim=True) * (1.0 + 0.25 * rank)
        return (h_out.float() * scale).to(td).contiguous()

    def ref_combine(h_in, ids_in, wts_in, td):
        n_tok = h_in.shape[0]
        if n_tok == 0:
            return torch.empty((0, hidden_dim), dtype=td, device="cuda")
        acc = torch.zeros((n_tok, hidden_dim), dtype=torch.float32, device="cuda")
        h_f = h_in.float()
        for dst in range(world):
            lo, hi = dst * local_e, (dst + 1) * local_e
            mask = (ids_in >= lo) & (ids_in < hi)
            active = mask.any(dim=1)
            if active.any():
                scale = (wts_in * mask.to(torch.float32)).sum(dim=1, keepdim=True) * (1.0 + 0.25 * dst)
                contrib = (h_f * scale).to(td).float()
                acc += torch.where(active.unsqueeze(1), contrib, torch.zeros_like(contrib))
        return acc.to(td)

    if world == 2:
        # 1. Confirm libsircl_ep.so enforces 3..8 rank P2P-channel requirement directly.
        ws_b = int(ep_lib.sirclEpWorkspaceBytes(world, 4, hidden_dim * 2))
        ws = torch.empty((ws_b,), dtype=torch.uint8, device="cuda")
        h_t = torch.zeros((4, hidden_dim), dtype=torch.bfloat16, device="cuda")
        ids_t = torch.zeros((4, 4), dtype=torch.int32, device="cuda")
        wts_t = torch.full((4, 4), 0.25, dtype=torch.float32, device="cuda")
        h_o = torch.empty((8, hidden_dim), dtype=torch.bfloat16, device="cuda")
        ids_o = torch.empty((8, 4), dtype=torch.int32, device="cuda")
        wts_o = torch.empty((8, 4), dtype=torch.float32, device="cuda")
        rc_o = torch.empty((2,), dtype=torch.int32, device="cuda")
        torch.cuda.synchronize()
        direct_rc = int(
            ep_lib.sirclEpDispatch(
                ctypes.c_void_p(h_t.data_ptr()),
                ctypes.c_void_p(ids_t.data_ptr()),
                ctypes.c_void_p(wts_t.data_ptr()),
                ctypes.c_void_p(h_o.data_ptr()),
                ctypes.c_void_p(ids_o.data_ptr()),
                ctypes.c_void_p(wts_o.data_ptr()),
                ctypes.c_void_p(rc_o.data_ptr()),
                ctypes.c_void_p(ws.data_ptr()),
                ctypes.c_size_t(ws_b),
                ctypes.c_int(4),
                ctypes.c_int(4),
                ctypes.c_size_t(hidden_dim * 2),
                ctypes.c_int(4),
                ctypes.c_int(num_experts),
                comm,
                ctypes.c_void_p(stream.cuda_stream),
            )
        )
        report("2-rank direct sirclEpDispatch returns ncclInvalidUsage (5)", direct_rc == 5, f"rc={direct_rc}")

        # 2. Strict dispatcher rejects 2-rank with crisp SirclEpError.
        strict_disp = SirclEpA2ADispatcher(comm_info, num_experts=num_experts, ep_lib=ep_lib, strict=True, environ={})
        strict_ok = False
        try:
            strict_disp.dispatch(h_t, topk_ids=ids_t, topk_weights=wts_t, max_tokens=4, stream=stream)
        except SirclEpError as exc:
            strict_ok = "world_size in 3..8" in str(exc)
        report("2-rank strict SirclEpA2ADispatcher refuses cleanly", strict_ok)

        # 3. Fallback over real libsircl ncclAllGather produces bit-exact outputs (including empty rank 0).
        class TwoRankAllGatherFallback:
            def __init__(self):
                self._state = None

            def dispatch(self, hidden_states, topk_output=None, *, topk_ids=None, topk_weights=None, **kw):
                counts = kw["counts"]
                td = hidden_states.dtype
                n_tok = int(hidden_states.shape[0])
                max_tok = max(max(counts), 1)
                top_k = int(topk_ids.shape[1])
                h_pad = torch.zeros((max_tok, hidden_dim), dtype=td, device="cuda")
                ids_pad = torch.full((max_tok, top_k), -1, dtype=torch.int32, device="cuda")
                wts_pad = torch.zeros((max_tok, top_k), dtype=torch.float32, device="cuda")
                if n_tok:
                    h_pad[:n_tok].copy_(hidden_states)
                    ids_pad[:n_tok].copy_(topk_ids)
                    wts_pad[:n_tok].copy_(topk_weights)
                h_all = torch.empty((world * max_tok, hidden_dim), dtype=td, device="cuda")
                ids_all = torch.empty((world * max_tok, top_k), dtype=torch.int32, device="cuda")
                wts_all = torch.empty((world * max_tok, top_k), dtype=torch.float32, device="cuda")
                nccl_dt = {torch.bfloat16: 9, torch.float16: 6, torch.float32: 7}[td]
                torch.cuda.synchronize()
                s_ptr = ctypes.c_void_p(stream.cuda_stream)
                c_h = lib.ncclAllGather(
                    ctypes.c_void_p(h_pad.data_ptr()), ctypes.c_void_p(h_all.data_ptr()),
                    h_pad.numel(), nccl_dt, comm, s_ptr,
                )
                c_i = lib.ncclAllGather(
                    ctypes.c_void_p(ids_pad.data_ptr()), ctypes.c_void_p(ids_all.data_ptr()),
                    ids_pad.numel(), 2, comm, s_ptr,
                )
                c_w = lib.ncclAllGather(
                    ctypes.c_void_p(wts_pad.data_ptr()), ctypes.c_void_p(wts_all.data_ptr()),
                    wts_pad.numel(), NCCL_FLOAT32, comm, s_ptr,
                )
                stream.synchronize()
                assert c_h == 0 and c_i == 0 and c_w == 0
                self._state = (n_tok, max_tok, td)
                return (h_all, ids_all, wts_all)

            def combine(self, expert_out, **kw):
                n_tok, max_tok, td = self._state
                nccl_dt = {torch.bfloat16: 9, torch.float16: 6, torch.float32: 7}[td]
                reduced = torch.empty_like(expert_out)
                torch.cuda.synchronize()
                c_r = lib.ncclAllReduce(
                    ctypes.c_void_p(expert_out.data_ptr()), ctypes.c_void_p(reduced.data_ptr()),
                    expert_out.numel(), nccl_dt, 0, comm, ctypes.c_void_p(stream.cuda_stream),
                )
                stream.synchronize()
                assert c_r == 0
                lo = rank * max_tok
                return reduced[lo : lo + n_tok].contiguous()

        fb = TwoRankAllGatherFallback()
        disp2 = SirclEpA2ADispatcher(comm_info, num_experts=num_experts, ep_lib=ep_lib, fallback=fb, environ={})
        for idx, (label, td, counts, top_k) in enumerate([
            ("2rank-bf16-empty0", torch.bfloat16, [0, 5], 4),
            ("2rank-fp16-skewed-k6", torch.float16, [7, 2], 6),
        ]):
            n_tok = counts[rank]
            h_in, ids_in, wts_in = make_inputs(1000 + idx * 50 + rank, n_tok, top_k, td)
            out = disp2.dispatch(h_in, topk_ids=ids_in, topk_weights=wts_in, counts=counts)
            h_all, ids_all, wts_all = out.fallback_output
            exp_out = run_expert(h_all, ids_all, wts_all, td)
            combined = disp2.combine(exp_out)
            want = ref_combine(h_in, ids_in, wts_in, td)
            report(
                f"2-rank fallback {label} bit-exact",
                (not out.used_sircl) and torch.equal(combined, want),
                f"fallbacks={disp2.fallback_dispatches}",
            )
    else:
        # 4-rank (or 3..8-rank) full GPU emulation through SirclEpA2ADispatcher -> real libsircl_ep.so!
        # 1. Dynamic eager rounds across BF16/FP16/FP32, empty rank 0, skewed counts, multi-top-k, all-local.
        dynamic_rounds = [
            ("bf16-empty0-skewed-k4", torch.bfloat16, [0, 3, 7, 1], 4, False),
            ("fp16-empty1-skewed-k6", torch.float16, [5, 0, 2, 6], 6, False),
            ("fp32-skewed-k4", torch.float32, [4, 2, 1, 3], 4, False),
            ("bf16-all-local-k4", torch.bfloat16, [4, 4, 4, 4], 4, True),
        ]
        for idx, (label, td, counts, top_k, all_local) in enumerate(dynamic_rounds):
            n_tok = counts[rank % len(counts)]
            disp = SirclEpA2ADispatcher(
                comm_info,
                num_experts=num_experts,
                ep_lib=ep_lib,
                size_exchanger=lambda _n, _c=counts: _c,
                environ={},
            )
            h_in, ids_in, wts_in = make_inputs(2000 + idx * 100 + rank, n_tok, top_k, td, all_local=all_local)
            torch.cuda.synchronize()
            out = disp.dispatch(h_in, topk_ids=ids_in, topk_weights=wts_in, stream=stream)
            with torch.cuda.stream(stream):
                exp_out = run_expert(out.hidden_states, out.topk_ids, out.topk_weights, td)
            combined = disp.combine(exp_out, stream=stream)
            stream.synchronize()
            want = ref_combine(h_in, ids_in, wts_in, td)
            rc_list = out.recv_counts.cpu().tolist()
            local_ok = (not all_local) or all(rc_list[s] == (n_tok if s == rank else 0) for s in range(world))
            report(
                f"{world}-rank dynamic {label}",
                out.used_sircl and (not out.is_static) and local_ok and torch.equal(combined, want),
                f"max_tokens={out.max_tokens} recv_counts={rc_list}",
            )

        # 2. Static arena mode: eager skewed round (with empty rank 0) + CUDA graph capture & 6 dynamic replays.
        static_cap = 16
        static_disp = SirclEpA2ADispatcher(
            comm_info,
            num_experts=num_experts,
            ep_lib=ep_lib,
            environ={"SIRCL_EP_STATIC_A2A": "1", "SIRCL_EP_STATIC_A2A_MAX_TOKENS": str(static_cap)},
        )
        static_counts = [0, 5, 2, 1]
        n_tok_s = static_counts[rank % len(static_counts)]
        h_s, ids_s, wts_s = make_inputs(3500 + rank, n_tok_s, 4, torch.bfloat16)
        torch.cuda.synchronize()
        out_s = static_disp.dispatch(
            h_s, topk_ids=ids_s, topk_weights=wts_s, shared_max_tokens=max(static_counts), stream=stream
        )
        with torch.cuda.stream(stream):
            exp_s = run_expert(out_s.hidden_states, out_s.topk_ids, out_s.topk_weights, torch.bfloat16)
        comb_s = static_disp.combine(exp_s, stream=stream)
        stream.synchronize()
        want_s = ref_combine(h_s, ids_s, wts_s, torch.bfloat16)
        report(
            f"{world}-rank static eager empty0-skewed bit-exact (0 size exchanges)",
            out_s.used_sircl and out_s.is_static and out_s.max_tokens == static_cap
            and static_disp.size_exchanges == 0 and torch.equal(comb_s, want_s),
            f"max_tokens={out_s.max_tokens} size_exchanges={static_disp.size_exchanges}",
        )

        # CUDA graph capture + 6 replays with mutated routing (including all-local toggle on replays 2 & 5).
        g_tok = 8
        g_top_k = 4
        static_disp.preallocate(max_tokens=static_cap, hidden_dim=hidden_dim, dtype=torch.bfloat16, top_k=g_top_k)
        allocs_before = static_disp.arena_allocations
        g_hin = torch.zeros((g_tok, hidden_dim), dtype=torch.bfloat16, device="cuda")
        g_ids = torch.zeros((g_tok, g_top_k), dtype=torch.int32, device="cuda")
        g_wts = torch.full((g_tok, g_top_k), 1.0 / g_top_k, dtype=torch.float32, device="cuda")
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            g_out = static_disp.dispatch(g_hin, topk_ids=g_ids, topk_weights=g_wts, stream=stream)
            g_exp = run_expert(g_out.hidden_states, g_out.topk_ids, g_out.topk_weights, torch.bfloat16)
            g_comb = static_disp.combine(g_exp, stream=stream)
        stream.synchronize()
        report(
            f"{world}-rank CUDA graph capture zero-alloc static arena",
            g_out.is_static and g_out.max_tokens == static_cap and static_disp.arena_allocations == allocs_before,
            f"allocs_before={allocs_before} allocs_after={static_disp.arena_allocations}",
        )

        bad_replays = []
        for rep in range(6):
            all_local = rep in (2, 5)
            rh, ri, rw = make_inputs(4500 + rep * 100 + rank, g_tok, g_top_k, torch.bfloat16, all_local=all_local)
            g_hin.copy_(rh)
            g_ids.copy_(ri)
            g_wts.copy_(rw)
            g_comb.zero_()
            torch.cuda.synchronize()
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            want_g = ref_combine(g_hin, g_ids, g_wts, torch.bfloat16)
            rc_list = g_out.recv_counts.cpu().tolist()
            if all_local and any(rc_list[s] != (g_tok if s == rank else 0) for s in range(world)):
                bad_replays.append(f"replay {rep} all-local recv_counts={rc_list}")
            elif not torch.equal(g_comb, want_g):
                bad_replays.append(f"replay {rep} mismatch")
        report(
            f"{world}-rank 6 CUDA graph replays bit-exact (including all-local toggle)",
            not bad_replays,
            "; ".join(bad_replays[:4]),
        )

    destroy_rc = int(lib.ncclCommDestroy(comm))
    report("ncclCommDestroy", destroy_rc == 0, f"rc={destroy_rc}")
    save()
    return 0 if all(ok for _, ok, _ in checks) else 1


def _run_group(args: argparse.Namespace) -> int:
    work = Path(tempfile.mkdtemp(prefix=f"sglang-sircl-ep-w{args.world}-"))
    base_env = dict(os.environ)
    base_env.update(
        {
            "LIBSIRCL_TRANSPORT": "emulation",
            "SIRCL_EMU_FABRIC": f"/sircl-emu-sglang-ep-{os.getpid()}-w{args.world}",
            "LIBSIRCL_EMU_LANES": "2",
            "CUDA_MODULE_LOADING": "EAGER",
            "CUDA_DEVICE_MAX_CONNECTIONS": base_env.get("CUDA_DEVICE_MAX_CONNECTIONS", "32"),
            "LIBSIRCL_RECEIPT": str(work / "receipt"),
            "LIBSIRCL_P2P_CHANNELS": "on",
            "PYTHONPATH": str(REPO_ROOT),
        }
    )
    started = time.perf_counter()
    procs = []
    for rank in range(args.world):
        env = dict(base_env)
        env["LIBSIRCL_POSITION"] = str(rank)
        cmd = [
            args.python,
            str(Path(__file__).resolve()),
            "--rank",
            str(rank),
            "--world",
            str(args.world),
            "--library",
            args.library,
            "--id-file",
            str(work / "unique-id"),
            "--out",
            str(work / f"rank{rank}.json"),
        ]
        if args.ep_library:
            cmd += ["--ep-library", args.ep_library]
        log = open(work / f"rank{rank}.log", "w", encoding="utf-8")
        procs.append((subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log))

    deadline = time.monotonic() + args.timeout
    codes = []
    for proc, log in procs:
        try:
            codes.append(proc.wait(timeout=max(1.0, deadline - time.monotonic())))
        except subprocess.TimeoutExpired:
            proc.kill()
            codes.append(proc.wait())
        log.close()

    elapsed = time.perf_counter() - started
    for proc, _ in procs:
        for seg in Path("/dev/shm").glob(f"sircl-emu-seg-{proc.pid}-*"):
            seg.unlink(missing_ok=True)
    fabric = Path("/dev/shm") / base_env["SIRCL_EMU_FABRIC"].lstrip("/")
    if fabric.exists():
        fabric.unlink()

    total = failed = 0
    for rank in range(args.world):
        path = work / f"rank{rank}.json"
        if not path.exists():
            print(f"FAIL rank {rank}: no result (exit {codes[rank]}); see {work / f'rank{rank}.log'}")
            print((work / f"rank{rank}.log").read_text(errors="replace")[-1200:])
            failed += 1
            continue
        res = json.loads(path.read_text(encoding="utf-8"))
        for name, ok, detail in res["checks"]:
            total += 1
            failed += not ok
            if not ok or rank == 0:
                print(f"{'PASS' if ok else 'FAIL'} rank {rank} {name}{': ' + detail if detail else ''}")
        if codes[rank] != 0:
            print(f"FAIL rank {rank} exit {codes[rank]}")
            print((work / f"rank{rank}.log").read_text(errors="replace")[-1200:])
            failed += 1
    print(f"sglang libsircl_ep GPU emulation ({args.world} ranks): {total} checks, {failed} failed, {elapsed:.2f} s")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--library", required=True, help="Path to compiled libsircl.so")
    parser.add_argument("--ep-library", default=None, help="Optional path to compiled libsircl_ep.so")
    parser.add_argument("--world", type=int, default=4, choices=(2, 3, 4, 8))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--id-file", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    if args.rank is not None:
        return _run_rank(args)
    return _run_group(args)


if __name__ == "__main__":
    raise SystemExit(main())
