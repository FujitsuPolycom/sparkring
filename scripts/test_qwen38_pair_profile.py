"""GPU-free contracts for the Qwen3.8-27B two-Spark research profile."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "profiles" / "qwen38-27b-exl3-k5k6-pair" / "recipe.json"
CYCLE_RECIPE = ROOT / "profiles" / "qwen38-27b-exl3-k5k6" / "recipe.json"
ENV = ROOT / "scripts" / "config" / "qwen38-27b-exl3-k5k6-pair.env.example"
LAUNCHER = ROOT / "scripts" / "qwen38_pair_serve.sh"
QUICKSTART = ROOT / "profiles/qwen38-27b-exl3-k5k6-pair/README.md"
PROFILE = ROOT / "docs" / "profiles" / "QWEN38_27B_EXL3_K5K6_PAIR.md"
def _recipe() -> dict:
    return json.loads(RECIPE.read_text(encoding="utf-8"))


def _env_values() -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in ENV.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line and not line.startswith("#"):
            key, value = line.split("=", 1)
            values[key] = value
    return values


def test_pair_and_cycle_share_the_normalized_serving_contract() -> None:
    pair = _recipe()["serving"]
    cycle = json.loads(CYCLE_RECIPE.read_text(encoding="utf-8"))["serving"]
    topology_specific = {
        "tensor_parallel_size",
        "node_count",
        "max_num_seqs",
        "sizing_note",
    }
    assert {key: value for key, value in pair.items() if key not in topology_specific} == {
        key: value for key, value in cycle.items() if key not in topology_specific
    }


def test_recipe_declares_the_pair_research_contract() -> None:
    recipe = _recipe()
    assert recipe["schema"] == "sparkring-recipe/v1"
    assert recipe["recipe_id"] == "qwen38-27b-exl3-k5k6-pair"
    assert recipe["status"] == "implemented"
    assert recipe["hardware"] == {
        "platform": "linux/arm64",
        "cuda_arch": "sm_121",
        "ranks": 2,
        "topology": "direct-pair-2",
    }
    serving = recipe["serving"]
    assert serving["tensor_parallel_size"] == 2
    assert serving["decode_context_parallel_size"] == 1
    assert serving["distributed_executor_backend"] == "mp"
    assert serving["max_model_len"] == 1_048_576
    assert serving["context_extension"] == {
        "method": "static-yarn",
        "factor": 4.0,
        "original_max_position_embeddings": 262144,
        "rope_type": "yarn",
        "rope_theta": 10000000,
        "partial_rotary_factor": 0.25,
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
    }
    assert serving["max_num_seqs"] == 32
    assert serving["max_num_batched_tokens"] == 8192
    assert serving["gpu_memory_utilization"] == 0.7
    assert serving["kv_cache_dtype"] == "fp8"
    assert serving["external_kv_cache"] is False
    assert serving["reasoning_parser"] == "qwen3"
    assert serving["tool_call_parser"] == "qwen3_coder"
    assert serving["auto_tool_choice"] is True
    assert serving["multimodal_processor_kwargs"] == {"truncation": False}
    assert serving["exl3_prefill_fp8"] is True
    assert serving["exl3_prefill_reconstruct_m"] == 256
    assert serving["speculation"] == {
        "method": "qwen3_5_mtp",
        "num_speculative_tokens": 3,
        "attention_backend": "TRITON_ATTN",
        "draft_sample_method": "probabilistic",
        "rejection_sample_method": "standard",
    }


def test_pair_environment_is_single_hca_and_cache_free() -> None:
    text = ENV.read_text(encoding="utf-8")
    for required in (
        "NCCL_SOCKET_IFNAME=<FABRIC_IFNAME>",
        "VLLM_HOST_IP=<RANK_FABRIC_IP>",
        "NCCL_IB_HCA=<NCCL_IB_HCA>",
        "NCCL_IB_GID_INDEX=<GID_INDEX>",
        "NCCL_IB_SUBNET_AWARE_ROUTING=0",
        "NCCL_IB_MERGE_NICS=0",
        "NCCL_PROTO=LL,LL128,Simple",
        "VLLM_ALLOW_LONG_MAX_MODEL_LEN=1",
        "VLLM_EXL3_PREFILL_RECONSTRUCT_M=256",
    ):
        assert required in text
    for forbidden in (
        "NCCL_ALGO=",
        "NCCL_MIN_NCHANNELS",
        "NCCL_MAX_NCHANNELS",
        "NCCL_SKIP_TREE_CONNECT",
        "LMCACHE",
        "SPARK_CONTEXT_CACHE",
    ):
        assert forbidden not in text


def test_pair_environment_operator_defaults_match_recipe() -> None:
    values = _env_values()
    serving = _recipe()["serving"]
    assert int(values["API_PORT"]) == 8000
    assert int(values["MASTER_PORT"]) == 29500
    assert int(values["NUM_SPECULATIVE_TOKENS"]) == serving["speculation"][
        "num_speculative_tokens"
    ]
    assert int(values["MAX_MODEL_LEN"]) == serving["max_model_len"]
    assert int(values["MAX_NUM_SEQS"]) == serving["max_num_seqs"]
    assert int(values["MAX_NUM_BATCHED_TOKENS"]) == serving[
        "max_num_batched_tokens"
    ]
    assert "CACHE_HOST_PATH=/cache/qwen38-pair" in ENV.read_text(encoding="utf-8")


def test_pair_launcher_matches_recipe_and_fails_closed() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    for required in (
        "RANK must be 0 or 1",
        "--tensor-parallel-size 2",
        "--decode-context-parallel-size 1",
        "--nnodes 2",
        "--distributed-executor-backend mp",
        'max_model_len=${MAX_MODEL_LEN:-1048576}',
        'max_num_seqs=${MAX_NUM_SEQS:-32}',
        'max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS:-8192}',
        '--max-model-len "$max_model_len"',
        '--max-num-seqs "$max_num_seqs"',
        '--max-num-batched-tokens "$max_num_batched_tokens"',
        "--gpu-memory-utilization 0.70",
        "--kv-cache-dtype fp8",
        'num_speculative_tokens=${NUM_SPECULATIVE_TOKENS:-3}',
        '"draft_sample_method":"probabilistic"',
        '"rejection_sample_method":"standard"',
        '"factor":4.0',
        "verify_runtime.py --imports",
        "sha256sum --check --strict --status SHA256SUMS",
        "libibverbs.so.1",
        "torch.cuda.device_count()",
        "torch.cuda.get_device_capability(0)",
        "no infiniband uverbs device is available",
        "rank-0 rendezvous address must equal rank-0 VLLM_HOST_IP",
        "cycle-only transport value must be unset on a pair",
        "qwen38 pair preflight passed",
    ):
        assert required in text
    assert "--kv-transfer-config" not in text


def test_pair_launcher_rejects_an_invalid_rank_before_touching_runtime() -> None:
    result = subprocess.run(
        [
            "bash",
            "-c",
            "export RANK=2; bash scripts/qwen38_pair_serve.sh --check",
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert result.returncode == 20
    assert "RANK must be 0 or 1; got 2" in result.stderr


@pytest.mark.parametrize("wrapper, launcher", [("qwen38_dgx2_serve.sh", "qwen38_pair_serve.sh"),
                                               ("qwen38_dgx4_serve.sh", "qwen38_ring4_serve.sh")])
def test_the_dgx_names_run_the_pair_and_ring_launchers(wrapper: str, launcher: str) -> None:
    usage = subprocess.run(["bash", f"scripts/{wrapper}", "--bogus"], check=False,
                           capture_output=True, text=True, cwd=ROOT)
    assert usage.returncode == 64
    assert usage.stderr.strip() == f"usage: {launcher} [--check|--run]"
    rank = subprocess.run(["bash", "-c", f"export RANK=9; bash scripts/{wrapper} --check"], check=False,
                          capture_output=True, text=True, cwd=ROOT)
    direct = subprocess.run(["bash", "-c", f"export RANK=9; bash scripts/{launcher} --check"], check=False,
                            capture_output=True, text=True, cwd=ROOT)
    assert (rank.returncode, rank.stderr) == (direct.returncode, direct.stderr)


def _run_early_pair_preflight(
    tmp_path: Path,
    *,
    overrides: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    values = {
        "LD_PRELOAD": "/ws/nccl-patched/libnccl.so.2",
        "VLLM_NCCL_SO_PATH": "/ws/nccl-patched/libnccl.so.2",
        "NCCL_SOCKET_IFNAME": "lo",
        "GLOO_SOCKET_IFNAME": "lo",
        "VLLM_HOST_IP": "127.0.0.1",
        "NCCL_NET": "IB",
        "NCCL_NET_PLUGIN": "none",
        "NCCL_IB_DISABLE": "0",
        "NCCL_IB_HCA": "fakehca",
        "NCCL_IB_GID_INDEX": "3",
        "NCCL_IB_SUBNET_AWARE_ROUTING": "0",
        "NCCL_IB_MERGE_NICS": "0",
        "NCCL_PROTO": "LL,LL128,Simple",
        "NCCL_P2P_LEVEL": "SYS",
        "NCCL_CROSS_NIC": "1",
        "NCCL_CUMEM_ENABLE": "0",
        "NCCL_IGNORE_CPU_AFFINITY": "1",
        "VLLM_EXL3_GRAPH_DECODE": "1",
        "VLLM_EXL3_PREFILL_FP8": "1",
        "VLLM_EXL3_PREFILL_RECONSTRUCT_M": "256",
        "VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1",
    }
    values.update(overrides or {})
    env_file = tmp_path / "rank.env"
    env_file.write_text(
        "\n".join(f"{key}={value}" for key, value in values.items()) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    def shell_path(path: Path) -> str:
        if os.name != "nt":
            return str(path)
        resolved = path.resolve()
        drive = resolved.drive.rstrip(":").lower()
        relative = resolved.as_posix()[2:].lstrip("/")
        return f"/mnt/{drive}/{relative}"

    assignments = {
        "RANK": "0",
        "RANK0_RENDEZVOUS_ADDR": "127.0.0.1",
        "QWEN_ENV_FILE": shell_path(env_file),
        "QWEN_INFINIBAND_SYS_ROOT": shell_path(tmp_path / "infiniband"),
        "QWEN_INFINIBAND_DEV_ROOT": shell_path(tmp_path / "dev-infiniband"),
    }
    exports = "; ".join(
        f"export {key}={shlex.quote(value)}" for key, value in assignments.items()
    )
    return subprocess.run(
        ["bash", "-c", f"{exports}; bash scripts/qwen38_pair_serve.sh --check"],
        check=False,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )


def test_pair_launcher_rejects_a_preload_that_omits_patched_nccl(
    tmp_path: Path,
) -> None:
    result = _run_early_pair_preflight(
        tmp_path,
        overrides={"LD_PRELOAD": "/tmp/not-nccl.so"},
    )
    assert result.returncode == 20
    assert "LD_PRELOAD must include VLLM_NCCL_SO_PATH" in result.stderr


def test_pair_launcher_rejects_inherited_cycle_transport(
    tmp_path: Path,
) -> None:
    result = _run_early_pair_preflight(
        tmp_path,
        overrides={"NCCL_ALGO": "Ring"},
    )
    assert result.returncode == 20
    assert "cycle-only transport value must be unset" in result.stderr


@pytest.mark.parametrize("gid", ["", "::", "0000:0000:0000:0000:0000:0000:0000:0000"])
def test_pair_launcher_rejects_empty_or_zero_gid_before_runtime_checks(
    tmp_path: Path, gid: str,
) -> None:
    gid_root = tmp_path / "infiniband" / "fakehca" / "ports" / "1"
    (gid_root / "gids").mkdir(parents=True)
    (gid_root / "gid_attrs" / "types").mkdir(parents=True)
    (gid_root / "gid_attrs" / "ndevs").mkdir(parents=True)
    (gid_root / "gids" / "3").write_text(
        gid + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (gid_root / "gid_attrs" / "types" / "3").write_text(
        "RoCE v2\n",
        encoding="utf-8",
        newline="\n",
    )
    (gid_root / "gid_attrs" / "ndevs" / "3").write_text(
        "lo\n",
        encoding="utf-8",
        newline="\n",
    )
    result = _run_early_pair_preflight(tmp_path)
    assert result.returncode == 20
    assert "selected GID entry is empty" in result.stderr


def test_quickstart_separates_normalized_and_shared_prefix_benchmarks() -> None:
    text = QUICKSTART.read_text(encoding="utf-8")
    for required in (
        "runtime/qwen38/build-image.sh",
        "scripts/config/qwen38-27b-exl3-k5k6-pair.env.example",
        'MODEL_DIR="$MODEL_HOST_PATH"',
        'CACHE_DIR="$CACHE_HOST_PATH"',
        'LOG_DIR="$LOG_HOST_PATH"',
        "/ws/qwen38_dgx2_serve.sh",
        '--expected-max-model-len "$MAX_MODEL_LEN"',
        "temperature 1",
        "100% unique",
        "defer admission to the server",
        "top-p 0.95",
        "top-k 20",
    ):
        assert required in text
    assert "shared-prefix" in text
    assert "full result" in text
    assert "sanitized command receipts" in text


def test_profile_record_exists() -> None:
    assert PROFILE.is_file()


def test_pair_has_no_local_sparkcache_composition() -> None:
    composition = (
        ROOT
        / "recipes"
        / "sparkcache"
        / "qwen38-27b-exl3-k5k6-tp2-dcp1.json"
    )
    assert not composition.exists()
