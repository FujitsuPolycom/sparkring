# Canonical Native RDMA Proxies (`spark_transport/libsircl/src/transport/`)

This directory is the **canonical home** for SparkRing's native C RDMA progress proxies built into `libsircl` (`libnccl.so.2`):

- `sircl_roce_proxy.c` — collective RoCEv2 progress proxy (shared multiplexed worker pool by default, adaptive idle backoff, peer abort propagation, sparse ring-only route support, local feature word `roce_local_features`).
- `sircl_p2p_proxy.c` — point-to-point channel progress proxy (shared multiplexed worker pool by default, adaptive idle backoff, credit/window tracking, local feature word `p2p_local_features`).
- `proxy_hw.c` / `proxy_emu.c` and `p2p_hw.c` / `p2p_emu.c` — thin translation units compiling each canonical proxy twice into `libsircl`: once against real `libibverbs` (`verbs_dl.c`) and once against the in-tree shared-memory verbs stand-in (`shm_verbs.c`).

## Integrity & Historical Captures

- Every modification to `sircl_roce_proxy.c` or `sircl_p2p_proxy.c` MUST keep Unix LF line endings (no `\r`) and update its companion `.sha256` file (`sircl_roce_proxy.c.sha256` / `sircl_p2p_proxy.c.sha256`), enforced by `Makefile`, `cmake/check_vendored.cmake`, and `tests/test_vendored_sources.py`.
- Legacy copies in `spark_transport/sircl/` remain solely for Gen 3 Python package tests; new proxy fixes and features land here first.
- `spark_transport/libsircl/SOURCE_SNAPSHOT.json` is a dated historical capture of the workspace used for `STATUS.md` evidence and is not a build input.
