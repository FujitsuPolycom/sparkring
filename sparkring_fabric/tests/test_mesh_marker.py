"""Compile and signal/timer wakeup tests for ``sparkring_fabric/fabric/mesh_marker.c``."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest

MARKER_SOURCE = Path(__file__).resolve().parents[1] / "sparkring_fabric" / "fabric" / "mesh_marker.c"

VERBS_STUB = r"""
#include <errno.h>
#include <infiniband/mlx5dv.h>
#include <infiniband/verbs.h>
#include <stdio.h>
#include <stdlib.h>

static struct ibv_device fake_device;
static struct ibv_device *fake_list[2] = {&fake_device, NULL};
static struct verbs_context fake_vctx;
static int matchers_open = 0;
static int actions_open = 0;
static int flows_open = 0;
static int contexts_open = 0;

static int stub_destroy_flow(struct ibv_flow *flow_id)
{
    free(flow_id);
    flows_open--;
    return 0;
}

static int stub_destroy_flow_action(struct ibv_flow_action *action)
{
    free(action);
    actions_open--;
    return 0;
}

struct ibv_device **ibv_get_device_list(int *num_devices)
{
    if (num_devices != NULL) {
        *num_devices = 1;
    }
    return fake_list;
}

void ibv_free_device_list(struct ibv_device **list)
{
    (void)list;
}

const char *ibv_get_device_name(struct ibv_device *device)
{
    (void)device;
    return "fake0";
}

struct ibv_context *ibv_open_device(struct ibv_device *device)
{
    (void)device;
    fake_vctx.sz = sizeof(fake_vctx);
    fake_vctx.context.abi_compat = __VERBS_ABI_IS_EXTENDED;
    fake_vctx.ibv_destroy_flow = stub_destroy_flow;
    fake_vctx.destroy_flow_action = stub_destroy_flow_action;
    contexts_open++;
    return &fake_vctx.context;
}

int ibv_close_device(struct ibv_context *context)
{
    (void)context;
    contexts_open--;
    fprintf(stderr, "teardown contexts=%d matchers=%d actions=%d flows=%d\n",
            contexts_open, matchers_open, actions_open, flows_open);
    return (contexts_open == 0 && matchers_open == 0 && actions_open == 0 && flows_open == 0) ? 0 : -1;
}

struct mlx5dv_flow_matcher *mlx5dv_create_flow_matcher(
    struct ibv_context *context, struct mlx5dv_flow_matcher_attr *matcher_attr)
{
    (void)context;
    (void)matcher_attr;
    matchers_open++;
    return (struct mlx5dv_flow_matcher *)calloc(1, sizeof(int));
}

int mlx5dv_destroy_flow_matcher(struct mlx5dv_flow_matcher *matcher)
{
    free(matcher);
    matchers_open--;
    return 0;
}

struct ibv_flow_action *mlx5dv_create_flow_action_modify_header(
    struct ibv_context *ctx, size_t actions_sz, uint64_t actions[],
    enum mlx5dv_flow_table_type ft_type)
{
    struct ibv_flow_action *action;
    (void)actions_sz;
    (void)actions;
    (void)ft_type;
    action = (struct ibv_flow_action *)calloc(1, sizeof(*action));
    if (action != NULL) {
        action->context = ctx;
        actions_open++;
    }
    return action;
}

struct ibv_flow *mlx5dv_create_flow(
    struct mlx5dv_flow_matcher *matcher,
    struct mlx5dv_flow_match_parameters *match_value,
    size_t num_actions,
    struct mlx5dv_flow_action_attr actions_attr[])
{
    struct ibv_flow *flow;
    (void)matcher;
    (void)match_value;
    (void)num_actions;
    (void)actions_attr;
    flow = (struct ibv_flow *)calloc(1, sizeof(*flow));
    if (flow != NULL) {
        flow->context = &fake_vctx.context;
        flows_open++;
    }
    return flow;
}
"""


def _voluntary_switches(pid: int) -> int | None:
    status = Path(f"/proc/{pid}/status")
    if not status.is_file():
        return None
    for line in status.read_text(encoding="utf-8").splitlines():
        if line.startswith("voluntary_ctxt_switches:"):
            return int(line.split(":", 1)[1].strip())
    return None


def _compile_stubbed_marker(tmp_path: Path) -> Path:
    if os.name == "nt":
        pytest.skip("POSIX signal/RDMA marker binary test runs on Linux")
    gcc = shutil.which("gcc")
    if not gcc or not Path("/usr/include/infiniband/mlx5dv.h").is_file():
        pytest.skip("gcc or libibverbs-dev headers are not installed")
    stub = tmp_path / "verbs_stub.c"
    stub.write_text(VERBS_STUB, encoding="utf-8", newline="\n")
    binary = tmp_path / "mesh-marker-test"
    built = subprocess.run(
        [gcc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", str(MARKER_SOURCE), str(stub), "-o", str(binary)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert built.returncode == 0, built.stderr
    return binary


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_mesh_marker_managed_blocks_without_polling_and_stops_on_signal(tmp_path, sig):
    binary = _compile_stubbed_marker(tmp_path)
    proc = subprocess.Popen(
        [str(binary), "--device", "fake0", "--rule", "198.18.2.2=0x88b5", "--managed"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        line = proc.stdout.readline()
        payload = json.loads(line)
        assert payload["device"] == "fake0"
        assert payload["installed"] == 1
        assert payload["managed"] is True

        # Wait briefly so the marker enters sigsuspend(), then confirm 0 periodic wakeups while idle.
        time.sleep(0.05)
        before = _voluntary_switches(proc.pid)
        time.sleep(0.35)
        after = _voluntary_switches(proc.pid)
        if before is not None and after is not None:
            assert after - before == 0, f"expected 0 idle wakeups in --managed mode, observed {after - before}"

        stopped_at = time.monotonic()
        proc.send_signal(sig)
        _, stderr = proc.communicate(timeout=2.0)
        assert time.monotonic() - stopped_at < 1.0
        assert proc.returncode == 0, stderr
        assert "teardown contexts=0 matchers=0 actions=0 flows=0" in stderr
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate(timeout=2.0)


def test_mesh_marker_run_seconds_exits_on_deadline_without_polling(tmp_path):
    binary = _compile_stubbed_marker(tmp_path)
    started = time.monotonic()
    proc = subprocess.Popen(
        [str(binary), "--device", "fake0", "--rule", "198.18.2.2=0x88b5", "--run-seconds", "1"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        payload = json.loads(proc.stdout.readline())
        assert payload["installed"] == 1
        assert payload["managed"] is False
        assert payload["run_seconds"] == 1

        time.sleep(0.05)
        before = _voluntary_switches(proc.pid)
        time.sleep(0.35)
        after = _voluntary_switches(proc.pid)
        if before is not None and after is not None:
            assert after - before == 0, f"expected 0 intermediate wakeups during --run-seconds, observed {after - before}"

        _, stderr = proc.communicate(timeout=3.0)
        elapsed = time.monotonic() - started
        assert proc.returncode == 0, stderr
        assert 0.85 <= elapsed < 2.5
        assert "teardown contexts=0 matchers=0 actions=0 flows=0" in stderr
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate(timeout=2.0)


def test_mesh_marker_run_seconds_stops_immediately_on_sigterm(tmp_path):
    binary = _compile_stubbed_marker(tmp_path)
    proc = subprocess.Popen(
        [str(binary), "--device", "fake0", "--rule", "198.18.2.2=0x88b5", "--run-seconds", "30"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        payload = json.loads(proc.stdout.readline())
        assert payload["installed"] == 1
        stopped_at = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        _, stderr = proc.communicate(timeout=2.0)
        assert time.monotonic() - stopped_at < 1.0
        assert proc.returncode == 0, stderr
        assert "teardown contexts=0 matchers=0 actions=0 flows=0" in stderr
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate(timeout=2.0)
