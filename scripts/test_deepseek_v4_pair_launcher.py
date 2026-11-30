"""Offline contracts for the DeepSeek two-Spark env-driven launcher."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "deepseek_v4_pair_serve.sh"
TEMPLATE = ROOT / "scripts" / "config" / "deepseek-v4-flash-0731-pair.env.example"
RECIPE = ROOT / "profiles" / "deepseek-v4-flash-0731-pair" / "recipe.json"
CYCLE_LAUNCHER = ROOT / "scripts" / "deepseek_v4_cycle_serve.sh"
CYCLE_TEMPLATE = ROOT / "scripts" / "config" / "deepseek-v4-flash-0731.env.example"
CYCLE_RECIPE = ROOT / "profiles" / "deepseek-v4-flash-0731" / "recipe.json"
RUNTIME_LOCK = ROOT / "runtime" / "faststart-lock.json"


def _bash_path(path: str | Path) -> str:
    value = str(path)
    if os.name != "nt":
        return value
    drive, tail = os.path.splitdrive(value)
    assert drive, value
    return f"/mnt/{drive[0].lower()}/{tail.lstrip('\\/').replace('\\', '/')}"


def _run_launcher(
    env_file: Path,
    mode: str | None = "--check",
    launcher: Path = LAUNCHER,
    path_prefix: Path | None = None,
    allow_test_fixtures: bool = True,
) -> subprocess.CompletedProcess[str]:
    arguments = [str(env_file)] if mode is None else [mode, str(env_file)]
    environment = os.environ.copy()
    sysfs_root = env_file.parent / "infiniband"
    netdev_ipv4_root = env_file.parent / "netdev-ipv4"
    fixture_assignments: list[str] = []
    for key in ("SPARKRING_LAUNCH_ID", "SPARKRING_CONTAINER_PREFIX"):
        if key in environment:
            fixture_assignments.append(f"{key}={environment[key]}")
    if sysfs_root.exists():
        environment["SPARKRING_TEST_INFINIBAND_SYSFS_ROOT"] = _bash_path(sysfs_root)
        fixture_assignments.append(
            f"SPARKRING_TEST_INFINIBAND_SYSFS_ROOT={_bash_path(sysfs_root)}"
        )
    if netdev_ipv4_root.exists():
        environment["SPARKRING_TEST_NETDEV_IPV4_ROOT"] = _bash_path(netdev_ipv4_root)
        fixture_assignments.append(
            f"SPARKRING_TEST_NETDEV_IPV4_ROOT={_bash_path(netdev_ipv4_root)}"
        )
    if fixture_assignments and allow_test_fixtures:
        environment["SPARKRING_TEST_ONLY_GID_FIXTURES"] = "1"
        fixture_assignments.append("SPARKRING_TEST_ONLY_GID_FIXTURES=1")
        pytest_context = environment.get(
            "PYTEST_CURRENT_TEST", "sparkring GID fixture test"
        )
        environment["PYTEST_CURRENT_TEST"] = pytest_context
        fixture_assignments.append(f"PYTEST_CURRENT_TEST={pytest_context}")
    if os.name != "nt":
        command = ["bash", str(launcher), *arguments]
        if path_prefix is not None:
            environment["PATH"] = f"{path_prefix}{os.pathsep}{environment['PATH']}"
    else:
        rendered = " ".join(
            shlex.quote(value)
            for value in (
                "env",
                *fixture_assignments,
                "bash",
                _bash_path(launcher),
                *([_bash_path(env_file)] if mode is None else [mode, _bash_path(env_file)]),
            )
        )
        path_assignment = (
            f"export PATH={shlex.quote(_bash_path(path_prefix))}:$PATH; "
            if path_prefix is not None
            else ""
        )
        command = ["bash", "-lc", f"{path_assignment}exec {rendered}"]
    return subprocess.run(
        command,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )


def _env_values(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, value = line.split("=", 1)
        values[key] = value
    return values


def _launcher_image(path: Path) -> str:
    match = re.search(r"^image=(\S+)$", path.read_text(encoding="utf-8"), re.MULTILINE)
    assert match is not None
    return match.group(1)


def _ipv4_gid(address: str) -> str:
    octets = [int(value) for value in address.split(".")]
    assert len(octets) == 4
    return "0000:0000:0000:0000:0000:ffff:" + "".join(
        f"{value:02x}" for value in octets[:2]
    ) + ":" + "".join(f"{value:02x}" for value in octets[2:])


def _write_gid(
    root: Path,
    *,
    hca: str,
    port: int,
    index: int,
    address: str,
    netdev: str,
    gid_type: str = "RoCE v2",
    state: str = "4: ACTIVE",
    link_layer: str = "Ethernet",
) -> None:
    port_root = root / hca / "ports" / str(port)
    (port_root / "gids").mkdir(parents=True, exist_ok=True)
    (port_root / "gid_attrs" / "types").mkdir(parents=True, exist_ok=True)
    (port_root / "gid_attrs" / "ndevs").mkdir(parents=True, exist_ok=True)
    (port_root / "state").write_text(
        state + "\n", encoding="utf-8", newline="\n"
    )
    (port_root / "link_layer").write_text(
        link_layer + "\n", encoding="utf-8", newline="\n"
    )
    (port_root / "gids" / str(index)).write_text(
        _ipv4_gid(address) + "\n", encoding="utf-8", newline="\n"
    )
    (port_root / "gid_attrs" / "types" / str(index)).write_text(
        gid_type + "\n", encoding="utf-8", newline="\n"
    )
    (port_root / "gid_attrs" / "ndevs" / str(index)).write_text(
        netdev + "\n", encoding="utf-8", newline="\n"
    )
    netdev_root = root.parent / "netdev-ipv4"
    netdev_root.mkdir(exist_ok=True)
    (netdev_root / netdev).write_text(
        address + "\n", encoding="utf-8", newline="\n"
    )


@pytest.fixture
def pair_env(tmp_path: Path) -> Path:
    model = tmp_path / "model"
    cache = tmp_path / "cache"
    model.mkdir()
    cache.mkdir()
    content = TEMPLATE.read_text(encoding="utf-8")
    replacements = {
        "<NODE_RANK_0_OR_1>": "0",
        "<RANK0_FABRIC_IP>": "10.42.0.1",
        "<ABSOLUTE_MODEL_DIRECTORY>": _bash_path(model),
        "<ABSOLUTE_CACHE_DIRECTORY>": _bash_path(cache),
        "<FABRIC_IFNAME>": "fabric0",
        "<RANK_FABRIC_IP>": "10.42.0.1",
        "<GID_INDEX>": "3",
    }
    for placeholder, value in replacements.items():
        content = content.replace(placeholder, value)
    env_file = tmp_path / "rank-0.env"
    env_file.write_text(content, encoding="utf-8", newline="\n")
    _write_gid(
        tmp_path / "infiniband",
        hca="rocep1s0f0",
        port=1,
        index=3,
        address="10.42.0.1",
        netdev="fabric0",
    )
    return env_file


@pytest.fixture
def cycle_env(tmp_path: Path) -> Path:
    model = tmp_path / "model"
    model.mkdir()
    return _cycle_env_for_model(tmp_path, model)


def test_pair_env_defaults_match_recipe() -> None:
    values = _env_values(TEMPLATE)
    recipe = json.loads(RECIPE.read_text(encoding="utf-8"))
    assert recipe["runtime"]["launcher"] == "scripts/deepseek_v4_pair_serve.sh"
    serving = recipe["serving"]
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
    assert values["NCCL_IB_GID_AUTO"] == "1"
    assert values["NCCL_IB_GID_INDEX"] == ""


def test_pair_env_explains_host_cache_mapping() -> None:
    source = TEMPLATE.read_text(encoding="utf-8")
    assert "CACHE_HOST_PATH=/cache/test" in source
    assert "/cache/test/jit/triton" in source
    assert "/cache/test/jit/tilelang" in source
    assert "/cache/test/jit/b12x/compile" in source
    assert "/cache/test/nccl-fr" in source


@pytest.mark.parametrize("template", [TEMPLATE, CYCLE_TEMPLATE])
def test_deepseek_templates_persist_native_jit_and_flight_recorder_data(
    template: Path,
) -> None:
    values = _env_values(template)

    assert values["TILELANG_CACHE_DIR"] == "/cache/jit/tilelang"
    assert values["B12X_COMPILE_CACHE_DIR"] == "/cache/jit/b12x/compile"
    assert values["TORCH_NCCL_TRACE_BUFFER_SIZE"] == "2000"
    assert values["TORCH_NCCL_DUMP_ON_TIMEOUT"] == "1"
    assert values["TORCH_NCCL_ENABLE_MONITORING"] == "1"
    assert values["TORCH_FR_DUMP_TEMP_FILE"] == (
        "/cache/nccl-fr/comm_lib_trace_rank_"
    )
    assert values["TORCH_NCCL_DEBUG_INFO_PIPE_FILE"] == "/tmp/fr_dump_pipe_"


@pytest.mark.parametrize(
    ("launcher", "environment_fixture"),
    [(LAUNCHER, "pair_env"), (CYCLE_LAUNCHER, "cycle_env")],
)
def test_deepseek_launchers_create_persistent_cache_directories_before_run(
    launcher: Path,
    environment_fixture: str,
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    env_file = request.getfixturevalue(environment_fixture)
    cache = tmp_path / "cache"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    docker = fake_bin / "docker"
    cache_for_bash = shlex.quote(_bash_path(cache))
    docker.write_text(
        f"""#!/bin/sh
case "$1 $2" in
  "image inspect") exit 0 ;;
  "container inspect") exit 1 ;;
  "run -d")
    cache={cache_for_bash}
    test -d "$cache/jit/tilelang" || exit 91
    test -d "$cache/jit/b12x/compile" || exit 92
    test -d "$cache/nccl-fr" || exit 93
    printf '%s\n' fake-container-id
    ;;
  *) exit 94 ;;
esac
""",
        encoding="utf-8",
        newline="\n",
    )
    docker.chmod(0o755)

    result = _run_launcher(
        env_file,
        mode="--run",
        launcher=launcher,
        path_prefix=fake_bin,
    )

    assert result.returncode == 0, result.stderr
    assert "fake-container-id" in result.stdout
    assert (cache / "jit" / "tilelang").is_dir()
    assert (cache / "jit" / "b12x/compile").is_dir()
    assert (cache / "nccl-fr").is_dir()


def test_cycle_env_defaults_match_recipe() -> None:
    values = _env_values(CYCLE_TEMPLATE)
    recipe = json.loads(CYCLE_RECIPE.read_text(encoding="utf-8"))
    assert recipe["runtime"]["launcher"] == "scripts/deepseek_v4_cycle_serve.sh"
    serving = recipe["serving"]
    assert int(values["NUM_SPECULATIVE_TOKENS"]) == serving["speculation"][
        "num_speculative_tokens"
    ]
    assert int(values["MAX_MODEL_LEN"]) == serving["max_model_len"]
    assert int(values["MAX_NUM_SEQS"]) == serving["max_num_seqs"]
    assert int(values["MAX_NUM_BATCHED_TOKENS"]) == serving[
        "max_num_batched_tokens"
    ]
    assert values["SERVED_MODEL_NAME"] == serving["served_model_name"]
    assert values["NCCL_IB_GID_AUTO"] == "1"
    assert values["NCCL_IB_GID_INDEX"] == ""


def test_launchers_pin_the_hardened_image_from_the_runtime_lock() -> None:
    lock = json.loads(RUNTIME_LOCK.read_text(encoding="utf-8"))
    image = lock["deepseek_v4_flash_0731_hardened_serving_image"]
    expected = f"{image['repository']}@{image['manifest_digest']}"

    assert _launcher_image(LAUNCHER) == expected
    assert _launcher_image(CYCLE_LAUNCHER) == expected


def test_cycle_check_renders_operator_settings(cycle_env: Path) -> None:
    result = _run_launcher(cycle_env, launcher=CYCLE_LAUNCHER)

    assert result.returncode == 0, result.stderr
    assert "rocep1s0f0:1 usable RoCEv2/IPv4 indexes: 3" in result.stdout
    assert "rocep1s0f1:1 usable RoCEv2/IPv4 indexes: 5" in result.stdout
    assert "NCCL_IB_GID_INDEX will be unset in the container" in result.stdout
    assert "--env NCCL_IB_GID_INDEX" in result.stdout
    assert "--tensor-parallel-size 4" in result.stdout
    assert "--nnodes 4" in result.stdout
    assert "--node-rank 0" in result.stdout
    assert "MAX_MODEL_LEN: 1048576" in result.stdout
    assert "NUM_SPECULATIVE_TOKENS: 5" in result.stdout


def test_cycle_rank_three_is_headless(cycle_env: Path) -> None:
    content = cycle_env.read_text(encoding="utf-8")
    content = content.replace("NODE_RANK=0", "NODE_RANK=3")
    content = content.replace("VLLM_HOST_IP=10.43.0.1", "VLLM_HOST_IP=10.43.0.4")
    cycle_env.write_text(content, encoding="utf-8", newline="\n")

    result = _run_launcher(cycle_env, launcher=CYCLE_LAUNCHER)

    assert result.returncode == 0, result.stderr
    assert "--node-rank 3" in result.stdout
    assert "--headless" in result.stdout


def test_check_renders_every_operator_setting(pair_env: Path) -> None:
    content = pair_env.read_text(encoding="utf-8")
    content = content.replace("API_PORT=8000", "API_PORT=8123")
    content = content.replace(
        "NUM_SPECULATIVE_TOKENS=5", "NUM_SPECULATIVE_TOKENS=7"
    )
    content = content.replace("MAX_MODEL_LEN=1048576", "MAX_MODEL_LEN=262144")
    content = content.replace("MAX_NUM_SEQS=32", "MAX_NUM_SEQS=12")
    content = content.replace(
        "MAX_NUM_BATCHED_TOKENS=4096", "MAX_NUM_BATCHED_TOKENS=8192"
    )
    pair_env.write_text(content, encoding="utf-8", newline="\n")

    result = _run_launcher(pair_env)

    assert result.returncode == 0, result.stderr
    assert "MAX_MODEL_LEN: 262144" in result.stdout
    assert "MAX_NUM_SEQS: 12" in result.stdout
    assert "MAX_NUM_BATCHED_TOKENS: 8192" in result.stdout
    assert "NUM_SPECULATIVE_TOKENS: 7" in result.stdout
    assert "--max-model-len 262144" in result.stdout
    assert "--max-num-seqs 12" in result.stdout
    assert "--max-num-batched-tokens 8192" in result.stdout
    assert "num_speculative_tokens" in result.stdout
    assert "--port 8123" in result.stdout
    assert f"{_bash_path(pair_env.parent / 'model')}" in result.stdout
    assert f"{_bash_path(pair_env.parent / 'cache')}" in result.stdout


def test_auto_gid_mode_ignores_a_stale_pin(pair_env: Path) -> None:
    content = pair_env.read_text(encoding="utf-8").replace(
        "NCCL_IB_GID_INDEX=", "NCCL_IB_GID_INDEX=17"
    )
    pair_env.write_text(content, encoding="utf-8", newline="\n")

    result = _run_launcher(pair_env)

    assert result.returncode == 0, result.stderr
    assert "ignoring configured NCCL_IB_GID_INDEX=17" in result.stdout
    assert "--env NCCL_IB_GID_INDEX" in result.stdout


def test_auto_gid_mode_is_the_default_when_switch_is_omitted(pair_env: Path) -> None:
    content = pair_env.read_text(encoding="utf-8").replace(
        "NCCL_IB_GID_AUTO=1\n", ""
    )
    pair_env.write_text(content, encoding="utf-8", newline="\n")

    result = _run_launcher(pair_env)

    assert result.returncode == 0, result.stderr
    assert "automatic validation passed" in result.stdout


def test_operator_env_file_cannot_enable_test_fixture_roots(pair_env: Path) -> None:
    content = pair_env.read_text(encoding="utf-8")
    pair_env.write_text(
        content + "SPARKRING_TEST_ONLY_GID_FIXTURES=1\n",
        encoding="utf-8",
        newline="\n",
    )

    result = _run_launcher(pair_env, allow_test_fixtures=False)

    assert result.returncode != 0
    assert (
        "SPARKRING_TEST_INFINIBAND_SYSFS_ROOT and "
        "SPARKRING_TEST_NETDEV_IPV4_ROOT are test-only"
        in result.stderr
    )


def test_pinned_gid_escape_hatch_preserves_the_configured_index(pair_env: Path) -> None:
    content = pair_env.read_text(encoding="utf-8")
    content = content.replace("NCCL_IB_GID_AUTO=1", "NCCL_IB_GID_AUTO=0")
    content = content.replace("NCCL_IB_GID_INDEX=", "NCCL_IB_GID_INDEX=007")
    pair_env.write_text(content, encoding="utf-8", newline="\n")

    result = _run_launcher(pair_env)

    assert result.returncode == 0, result.stderr
    assert "pinned NCCL_IB_GID_INDEX=007" in result.stdout
    assert "--env NCCL_IB_GID_INDEX" not in result.stdout


def test_pinned_gid_escape_hatch_requires_a_decimal_index(pair_env: Path) -> None:
    content = pair_env.read_text(encoding="utf-8")
    content = content.replace("NCCL_IB_GID_AUTO=1", "NCCL_IB_GID_AUTO=0")
    pair_env.write_text(content, encoding="utf-8", newline="\n")

    result = _run_launcher(pair_env)

    assert result.returncode != 0
    assert "requires a decimal NCCL_IB_GID_INDEX" in result.stderr


@pytest.mark.parametrize("setting", [
    "NCCL_IB_ADDR_FAMILY=AF_INET6", "NCCL_IB_ADDR_FAMILY=invalid",
    "NCCL_IB_ROCE_VERSION_NUM=1", "NCCL_IB_ROCE_VERSION_NUM=invalid",
])
def test_auto_gid_rejects_conflicting_selection_policy(pair_env: Path, setting: str) -> None:
    with pair_env.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(setting + "\n")
    result = _run_launcher(pair_env)
    assert result.returncode == 20
    assert setting.split("=", 1)[0] in result.stderr


@pytest.mark.parametrize("address_range", ["10.42.0.0/24", "10.42.0.1/32", "0.0.0.0/0"])
def test_auto_gid_accepts_matching_address_range(pair_env: Path, address_range: str) -> None:
    with pair_env.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write("NCCL_IB_ADDR_RANGE=" + address_range + "\n")
    result = _run_launcher(pair_env)
    assert result.returncode == 0, result.stderr
    assert "usable RoCEv2/IPv4 indexes: 3" in result.stdout


def test_auto_gid_address_range_must_cover_every_cycle_member(cycle_env: Path) -> None:
    with cycle_env.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write("NCCL_IB_ADDR_RANGE=10.43.0.0/24\n")
    result = _run_launcher(cycle_env, launcher=CYCLE_LAUNCHER)
    assert result.returncode == 20
    assert "rocep1s0f0:1 usable RoCEv2/IPv4 indexes: 3" in result.stdout
    assert "rocep1s0f1:1 usable RoCEv2/IPv4 indexes: none" in result.stderr
    assert "10.43.0.0/24" in result.stdout


@pytest.mark.parametrize("address_range", ["garbage", "10.42.0.1", "10.42.0.0/33", "10.42.0.0/-1", "::/0", "10.042.0.0/24", "999999999999999999999999.1.1.1/24"])
def test_auto_gid_rejects_invalid_address_range(pair_env: Path, address_range: str) -> None:
    with pair_env.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write("NCCL_IB_ADDR_RANGE=" + address_range + "\n")
    result = _run_launcher(pair_env)
    assert result.returncode == 20
    assert "NCCL_IB_ADDR_RANGE" in result.stderr


@pytest.mark.parametrize("selector", [
    "=:", "=", ",,", "rocep1s0f0:1junk", "rocep1s0f0:-1junk",
    "rocep1s0f0:1:rail", "rocep1s0f0:1:0:plane", "rocep1s0f0:1:0:0:7",
])
def test_auto_gid_rejects_malformed_selector(pair_env: Path, selector: str) -> None:
    content = pair_env.read_text(encoding="utf-8").replace(
        "NCCL_IB_HCA=rocep1s0f0", "NCCL_IB_HCA=" + selector
    )
    pair_env.write_text(content, encoding="utf-8", newline="\n")
    result = _run_launcher(pair_env)
    assert result.returncode == 20
    assert "invalid NCCL_IB_HCA selector" in result.stderr


def test_auto_gid_does_not_accept_unspecified_ipv4(pair_env: Path) -> None:
    _write_gid(pair_env.parent / "infiniband", hca="rocep1s0f0", port=1,
               index=3, address="0.0.0.0", netdev="fabric0")
    result = _run_launcher(pair_env)
    assert result.returncode == 20
    assert "usable RoCEv2/IPv4 indexes: none" in result.stderr


@pytest.mark.parametrize("selector", ["rocep1s0f0:-1", "rocep1s0f0:+01:0:-1", "^missing", "=rocep1s0f0::0:1"])
def test_auto_gid_preserves_valid_selector_fields(pair_env: Path, selector: str) -> None:
    content = pair_env.read_text(encoding="utf-8").replace(
        "NCCL_IB_HCA=rocep1s0f0", "NCCL_IB_HCA=" + selector
    )
    pair_env.write_text(content, encoding="utf-8", newline="\n")
    result = _run_launcher(pair_env)
    assert result.returncode == 0, result.stderr
    assert "rocep1s0f0:1 usable RoCEv2/IPv4 indexes: 3" in result.stdout


def test_auto_gid_checks_requested_port_only(pair_env: Path) -> None:
    _write_gid(pair_env.parent / "infiniband", hca="rocep1s0f0", port=2,
               index=9, address="10.42.0.2", netdev="fabric1")
    content = pair_env.read_text(encoding="utf-8").replace(
        "NCCL_IB_HCA=rocep1s0f0", "NCCL_IB_HCA==rocep1s0f0:2"
    )
    pair_env.write_text(content, encoding="utf-8", newline="\n")
    result = _run_launcher(pair_env)
    assert result.returncode == 0, result.stderr
    assert "rocep1s0f0:2 usable RoCEv2/IPv4 indexes: 9" in result.stdout
    assert "rocep1s0f0:1" not in result.stdout


def test_auto_gid_mode_rejects_a_selected_member_without_rocev2(cycle_env: Path) -> None:
    gid_type = (
        cycle_env.parent
        / "infiniband"
        / "rocep1s0f1"
        / "ports"
        / "1"
        / "gid_attrs"
        / "types"
        / "5"
    )
    gid_type.write_text("RoCE v1\n", encoding="utf-8", newline="\n")

    result = _run_launcher(cycle_env, launcher=CYCLE_LAUNCHER)

    assert result.returncode != 0
    assert "rocep1s0f0:1 usable RoCEv2/IPv4 indexes: 3" in result.stdout
    assert "rocep1s0f1:1 usable RoCEv2/IPv4 indexes: none" in result.stderr
    assert "automatic RoCEv2 GID validation failed" in result.stderr


@pytest.mark.parametrize("port_state", ["1: DOWN", None], ids=["inactive", "missing"])
def test_auto_gid_mode_rejects_a_port_without_active_state(
    pair_env: Path, port_state: str | None
) -> None:
    state_path = (
        pair_env.parent
        / "infiniband"
        / "rocep1s0f0"
        / "ports"
        / "1"
        / "state"
    )
    if port_state is None:
        state_path.unlink()
    else:
        state_path.write_text(port_state + "\n", encoding="utf-8", newline="\n")

    result = _run_launcher(pair_env)

    assert result.returncode != 0
    assert "matched no active RDMA HCA/port" in result.stderr
    assert "automatic RoCEv2 GID validation failed" in result.stderr


def test_auto_gid_mode_rejects_a_rocev2_gid_without_a_reported_ipv4_match(
    pair_env: Path,
) -> None:
    (pair_env.parent / "netdev-ipv4" / "fabric0").write_text(
        "10.42.0.9\n", encoding="utf-8", newline="\n"
    )
    content = pair_env.read_text(encoding="utf-8").replace(
        "VLLM_HOST_IP=10.42.0.1", "VLLM_HOST_IP=10.42.0.8"
    )
    content = content.replace("NODE_RANK=0", "NODE_RANK=1")
    pair_env.write_text(content, encoding="utf-8", newline="\n")

    result = _run_launcher(pair_env)

    assert result.returncode != 0
    assert "RoCE v2 indexes seen: 3" in result.stderr


def test_run_fails_gid_validation_before_docker_is_consulted(pair_env: Path) -> None:
    gid_type = (
        pair_env.parent
        / "infiniband"
        / "rocep1s0f0"
        / "ports"
        / "1"
        / "gid_attrs"
        / "types"
        / "3"
    )
    gid_type.write_text("RoCE v1\n", encoding="utf-8", newline="\n")

    result = _run_launcher(pair_env, mode="--run")

    assert result.returncode != 0
    assert "automatic RoCEv2 GID validation failed" in result.stderr
    assert "docker is unavailable" not in result.stderr


def test_selector_supports_exact_port_rail_and_plane_fields(cycle_env: Path) -> None:
    _write_gid(
        cycle_env.parent / "infiniband",
        hca="rocep1s0f00",
        port=1,
        index=9,
        address="10.46.0.1",
        netdev="fabric9",
    )
    content = cycle_env.read_text(encoding="utf-8").replace(
        "NCCL_IB_HCA=rocep1s0f0,rocep1s0f1",
        "NCCL_IB_HCA==rocep1s0f0:1:0:0,rocep1s0f1::1:1",
    )
    cycle_env.write_text(content, encoding="utf-8", newline="\n")

    result = _run_launcher(cycle_env, launcher=CYCLE_LAUNCHER)

    assert result.returncode == 0, result.stderr
    assert "rocep1s0f0:1 usable RoCEv2/IPv4 indexes: 3" in result.stdout
    assert "rocep1s0f1:1 usable RoCEv2/IPv4 indexes: 5" in result.stdout


def test_selector_supports_exact_exclusion(cycle_env: Path) -> None:
    _write_gid(
        cycle_env.parent / "infiniband",
        hca="rocep1s0f2",
        port=1,
        index=7,
        address="10.45.0.1",
        netdev="fabric2",
    )
    content = cycle_env.read_text(encoding="utf-8").replace(
        "NCCL_IB_HCA=rocep1s0f0,rocep1s0f1", "NCCL_IB_HCA=^=rocep1s0f2"
    )
    cycle_env.write_text(content, encoding="utf-8", newline="\n")

    result = _run_launcher(cycle_env, launcher=CYCLE_LAUNCHER)

    assert result.returncode == 0, result.stderr
    assert "rocep1s0f0:1 usable RoCEv2/IPv4 indexes: 3" in result.stdout
    assert "rocep1s0f1:1 usable RoCEv2/IPv4 indexes: 5" in result.stdout
    assert "rocep1s0f2:1" not in result.stdout


def test_selector_prefix_matching_cannot_silently_widen_pair(pair_env: Path) -> None:
    _write_gid(
        pair_env.parent / "infiniband",
        hca="rocep1s0f00",
        port=1,
        index=9,
        address="10.46.0.1",
        netdev="fabric9",
    )

    result = _run_launcher(pair_env)

    assert result.returncode != 0
    assert "must resolve to exactly one active HCA/port; resolved 2" in result.stderr


def test_selector_ignores_entries_after_nccls_32_entry_cap(pair_env: Path) -> None:
    ignored_names = ",".join(f"missing{index}" for index in range(32))
    selector = ignored_names + ",rocep1s0f0"
    content = pair_env.read_text(encoding="utf-8").replace(
        "NCCL_IB_HCA=rocep1s0f0", f"NCCL_IB_HCA={selector}"
    )
    pair_env.write_text(content, encoding="utf-8", newline="\n")

    result = _run_launcher(pair_env)

    assert result.returncode != 0
    assert "first 32 non-empty NCCL_IB_HCA entries" in result.stderr
    assert "matched no active RDMA HCA/port" in result.stderr


def test_selector_fails_when_more_than_32_devices_match(pair_env: Path) -> None:
    for index in range(33):
        _write_gid(
            pair_env.parent / "infiniband",
            hca=f"rocecap{index:02d}",
            port=1,
            index=3,
            address=f"10.60.{index}.1",
            netdev=f"cap{index:02d}",
        )
    content = pair_env.read_text(encoding="utf-8").replace(
        "NCCL_IB_HCA=rocep1s0f0", "NCCL_IB_HCA=rocecap"
    )
    pair_env.write_text(content, encoding="utf-8", newline="\n")

    result = _run_launcher(pair_env)

    assert result.returncode != 0
    assert "resolves to more than NCCL's 32-device cap" in result.stderr
    assert "sysfs order does not prove NCCL device enumeration order" in result.stderr
    assert "automatic RoCEv2 GID validation failed" in result.stderr


def test_env_file_alone_defaults_to_check(pair_env: Path) -> None:
    result = _run_launcher(pair_env, mode=None)

    assert result.returncode == 0, result.stderr
    assert "Local rank input checks passed." in result.stdout


def test_rank_one_is_headless(pair_env: Path) -> None:
    content = pair_env.read_text(encoding="utf-8").replace("NODE_RANK=0", "NODE_RANK=1")
    content = content.replace("VLLM_HOST_IP=10.42.0.1", "VLLM_HOST_IP=10.42.0.2")
    pair_env.write_text(content, encoding="utf-8", newline="\n")

    result = _run_launcher(pair_env)

    assert result.returncode == 0, result.stderr
    assert "--node-rank 1" in result.stdout
    assert "--headless" in result.stdout


def test_unresolved_template_fails_before_launch(tmp_path: Path) -> None:
    env_file = tmp_path / "rank.env"
    env_file.write_text(TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8")

    result = _run_launcher(env_file)

    assert result.returncode != 0
    assert "unresolved placeholders" in result.stderr


def test_invalid_serving_integer_fails(pair_env: Path) -> None:
    content = pair_env.read_text(encoding="utf-8").replace(
        "MAX_NUM_SEQS=32", "MAX_NUM_SEQS=0"
    )
    pair_env.write_text(content, encoding="utf-8", newline="\n")

    result = _run_launcher(pair_env)

    assert result.returncode != 0
    assert "MAX_NUM_SEQS must be greater than zero" in result.stderr


def test_rank_zero_requires_its_own_fabric_address(pair_env: Path) -> None:
    content = pair_env.read_text(encoding="utf-8").replace(
        "MASTER_ADDR=10.42.0.1", "MASTER_ADDR=10.42.0.9"
    )
    pair_env.write_text(content, encoding="utf-8", newline="\n")

    result = _run_launcher(pair_env)

    assert result.returncode != 0
    assert "rank-0 MASTER_ADDR must equal rank-0 VLLM_HOST_IP" in result.stderr


def test_launcher_renders_host_ipc_and_16g_shm(pair_env: Path) -> None:
    result = _run_launcher(pair_env)
    assert result.returncode == 0, result.stderr
    command = shlex.split(next(line for line in result.stdout.splitlines()
                              if line.startswith("  command:")))[1:]
    assert command[command.index("--ipc") + 1] == "host"
    assert command[command.index("--shm-size") + 1] == "16g"


def _cycle_env_for_model(tmp_path: Path, model_dir: Path) -> Path:
    """Fill the cycle template for one host model directory."""
    cache = tmp_path / "cache"
    cache.mkdir()
    content = CYCLE_TEMPLATE.read_text(encoding="utf-8")
    replacements = {
        "<NODE_RANK_0_TO_3>": "0",
        "<RANK0_FABRIC_IP>": "10.43.0.1",
        "<ABSOLUTE_MODEL_DIRECTORY>": _bash_path(model_dir),
        "<ABSOLUTE_CACHE_DIRECTORY>": _bash_path(cache),
        "<NCCL_SOCKET_IFNAME>": "fabric0",
        "<RANK_FABRIC_IP>": "10.43.0.1",
    }
    for placeholder, value in replacements.items():
        content = content.replace(placeholder, value)
    env_file = tmp_path / "rank-0.env"
    env_file.write_text(content, encoding="utf-8", newline="\n")
    for hca, index, address, netdev in (
        ("rocep1s0f0", 3, "10.43.0.1", "fabric0"),
        ("rocep1s0f1", 5, "10.44.0.1", "fabric1"),
    ):
        _write_gid(
            tmp_path / "infiniband",
            hca=hca,
            port=1,
            index=index,
            address=address,
            netdev=netdev,
        )
    return env_file


def _hub_snapshot(root: Path) -> tuple[Path, Path]:
    """HF hub cache layout: <repo>/snapshots/<rev> beside <repo>/blobs."""
    snapshot = root / "snapshots" / ("a1" * 20)
    blobs = root / "blobs"
    snapshot.mkdir(parents=True)
    blobs.mkdir()
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    (blobs / "payload.bin").write_bytes(b"x")
    return snapshot, blobs


def test_cycle_served_model_name_defaults_to_recipe_name(cycle_env: Path) -> None:
    result = _run_launcher(cycle_env, launcher=CYCLE_LAUNCHER)

    assert result.returncode == 0, result.stderr
    assert "served model: deepseek-v4-flash-0731" in result.stdout
    assert "--served-model-name deepseek-v4-flash-0731" in result.stdout


def test_cycle_served_model_name_override_reaches_the_command(
    cycle_env: Path,
) -> None:
    content = cycle_env.read_text(encoding="utf-8").replace(
        "SERVED_MODEL_NAME=deepseek-v4-flash-0731",
        "SERVED_MODEL_NAME=deepseek-v4-flash-alias",
    )
    cycle_env.write_text(content, encoding="utf-8", newline="\n")

    result = _run_launcher(cycle_env, launcher=CYCLE_LAUNCHER)

    assert result.returncode == 0, result.stderr
    assert "served model: deepseek-v4-flash-alias" in result.stdout
    assert "--served-model-name deepseek-v4-flash-alias" in result.stdout


def test_cycle_hf_snapshot_model_binds_the_sibling_blobs_dir(
    tmp_path: Path,
) -> None:
    snapshot, blobs = _hub_snapshot(
        tmp_path / "hub" / "models--drowzeys--keys-DeepSeekV4-Flash"
    )
    env_file = _cycle_env_for_model(tmp_path, snapshot)

    result = _run_launcher(env_file, launcher=CYCLE_LAUNCHER)

    assert result.returncode == 0, result.stderr
    assert f"{_bash_path(blobs)}:/blobs:ro" in result.stdout
    assert _bash_path(snapshot) in result.stdout


def test_cycle_plain_model_dir_gains_no_blobs_mount(cycle_env: Path) -> None:
    result = _run_launcher(cycle_env, launcher=CYCLE_LAUNCHER)

    assert result.returncode == 0, result.stderr
    assert "/blobs:ro" not in result.stdout


def test_cycle_hf_snapshot_without_sibling_blobs_fails(tmp_path: Path) -> None:
    snapshot = tmp_path / "hub" / "models--drowzeys--keys" / "snapshots" / (
        "a1" * 20
    )
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    env_file = _cycle_env_for_model(tmp_path, snapshot)

    result = _run_launcher(env_file, launcher=CYCLE_LAUNCHER)

    assert result.returncode != 0
    assert "no sibling blobs dir" in result.stderr


# Source trace: docker/cli d306b9d6007b0e9a0ec1c7a99646fceba4f5e20e
# opts/{env,parse}.go and moby/moby f0816a8feba5d533101eaa1d27946f88b8887bfd
# daemon/commit.go, daemon/container/{container,env}.go. The initial-default
# index is intentionally not updated when overrides append a new key.
def _moby_effective_gid(env_rows, bare_override):
    user = list(env_rows) + (["NCCL_IB_GID_INDEX"] if bare_override else [])
    image = ["NCCL_IB_GID_INDEX=7"]
    user_keys = {v.split("=", 1)[0] for v in user}
    config = user + [v for v in image if v.split("=", 1)[0] not in user_keys]
    result = ["PATH=/usr/bin", "HOSTNAME=fixture"]
    initial = {v.split("=", 1)[0]: i for i, v in enumerate(result)}
    for value in config:
        key, equal, _ = value.partition("=")
        if not equal:
            if key in initial:
                result[initial[key]] = ""
        elif key in initial:
            result[initial[key]] = value
        else:
            result.append(value)
    return [v for v in result if v.startswith("NCCL_IB_GID_INDEX=")]


def test_bare_docker_override_does_not_remove_envfile_pin():
    assert _moby_effective_gid(["NCCL_IB_GID_INDEX=3"], True) == ["NCCL_IB_GID_INDEX=3"]
    assert _moby_effective_gid([], True) == []


@pytest.mark.parametrize("kind", ["pair", "cycle"])
@pytest.mark.parametrize("automatic", [True, False])
@pytest.mark.parametrize("outcome", ["success", "failure", "preflight_failure", "check"])
@pytest.mark.parametrize("policy_range", [None, "10.0.0.0/8"])
def test_docker_gid_env_file_is_filtered_and_cleaned(request, tmp_path, kind, automatic, outcome, policy_range):
    env_file = request.getfixturevalue(kind + "_env")
    content = env_file.read_text().replace("NCCL_IB_GID_INDEX=", "NCCL_IB_GID_INDEX=3")
    if policy_range:
        # Source and Docker must agree on the last assignment, including
        # duplicate keys that would otherwise survive --env-file parsing.
        content += (
            "NCCL_IB_ADDR_FAMILY=AF_INET6\nNCCL_IB_ADDR_FAMILY=AF_INET\n"
            "NCCL_IB_ROCE_VERSION_NUM=1\nNCCL_IB_ROCE_VERSION_NUM=2\n"
            "NCCL_IB_ADDR_RANGE=10.99.0.0/24\nNCCL_IB_ADDR_RANGE=" + policy_range + "\n"
        )
    if not automatic:
        content = content.replace("NCCL_IB_GID_AUTO=1", "NCCL_IB_GID_AUTO=0")
    env_file.write_text(content, encoding="utf-8", newline="\n")
    original = env_file.read_bytes()
    bin_dir = tmp_path / "fake-bin"
    bin_dir.mkdir()
    captured = tmp_path / "container-env.txt"
    fake = bin_dir / "docker"
    fake.write_text(
        "#!/usr/bin/env bash\n"
        "if [ \"$1\" = image ]; then exit " + ("1" if outcome == "preflight_failure" else "0") + "; fi\n"
        "if [ \"$1\" = container ]; then exit 1; fi\n"
        "[ \"$1\" = run ] || exit 99\n"
        "while [ $# -gt 0 ]; do\n"
        "  if [ \"$1\" = --env-file ]; then shift; cp -- \"$1\" " + shlex.quote(_bash_path(captured)) + "; break; fi\n"
        "  shift\ndone\nexit " + ("23" if outcome == "failure" else "0") + "\n",
        encoding="utf-8", newline="\n",
    )
    fake.chmod(0o755)
    launcher = LAUNCHER if kind == "pair" else CYCLE_LAUNCHER
    result = _run_launcher(env_file, "--check" if outcome == "check" else "--run", launcher, bin_dir)
    assert result.returncode == ({"failure": 23, "preflight_failure": 20}.get(outcome, 0)), result.stderr
    assert env_file.read_bytes() == original
    command = shlex.split(next(line for line in result.stdout.splitlines() if line.startswith("  command:")))[1:]
    docker_env = command[command.index("--env-file") + 1]
    if outcome not in {"check", "preflight_failure"}:
        rows = [v.strip() for v in captured.read_text().splitlines() if v.strip() and not v.lstrip().startswith("#")]
        assert _moby_effective_gid(rows, "--env" in command) == ([] if automatic else ["NCCL_IB_GID_INDEX=3"])
        if automatic:
            gid_keys = ("NCCL_IB_GID_INDEX=", "NCCL_IB_ADDR_FAMILY=", "NCCL_IB_ROCE_VERSION_NUM=", "NCCL_IB_ADDR_RANGE=")
            expected = [v for v in content.splitlines() if not v.startswith(gid_keys)]
            expected += ["NCCL_IB_ADDR_FAMILY=AF_INET", "NCCL_IB_ROCE_VERSION_NUM=2", "NCCL_IB_ADDR_RANGE=" + (policy_range or "")]
        else:
            expected = content.splitlines()
        assert captured.read_text().splitlines() == expected
    if automatic:
        assert docker_env != _bash_path(env_file)
        gone = subprocess.run(["bash", "-lc", "test ! -e " + shlex.quote(docker_env)], capture_output=True)
        assert gone.returncode == 0
    else:
        assert docker_env == _bash_path(env_file)


@pytest.mark.parametrize("kind", ["pair", "cycle"])
def test_equal_ports_with_different_zero_padding_are_rejected(kind, request):
    env_file = request.getfixturevalue(kind + "_env")
    content = env_file.read_text().replace("API_PORT=8000", "API_PORT=08000").replace("MASTER_PORT=29500", "MASTER_PORT=8000")
    env_file.write_text(content, newline="\n")
    result = _run_launcher(env_file, launcher=LAUNCHER if kind == "pair" else CYCLE_LAUNCHER)
    assert result.returncode == 20
    assert "must differ" in result.stderr


def test_cycle_controller_label_and_name_are_inherited(cycle_env, monkeypatch):
    monkeypatch.setenv("SPARKRING_LAUNCH_ID", "a" * 32)
    monkeypatch.setenv("SPARKRING_CONTAINER_PREFIX", "custom-r")
    result = _run_launcher(cycle_env, launcher=CYCLE_LAUNCHER)
    assert result.returncode == 0, result.stderr
    assert "--name custom-r0" in result.stdout
    assert "--label org.sparkring.launch-id=" + "a" * 32 in result.stdout


def _fake_docker(path_prefix: Path) -> None:
    path_prefix.mkdir()
    docker = path_prefix / "docker"
    docker.write_text(
        """#!/bin/sh
case "$1 $2" in
  "image inspect") exit 0 ;;
  "container inspect") exit 1 ;;
  "run -d") printf '%s\\n' fake-container-id ;;
  *) exit 94 ;;
esac
""",
        encoding="utf-8",
        newline="\n",
    )
    docker.chmod(0o755)


def _unused_port() -> int:
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _append_env(env_file: Path, *assignments: str) -> None:
    with env_file.open("a", encoding="utf-8", newline="\n") as stream:
        for assignment in assignments:
            stream.write(assignment + "\n")


@pytest.mark.parametrize(
    ("launcher", "environment_fixture"),
    [(LAUNCHER, "pair_env"), (CYCLE_LAUNCHER, "cycle_env")],
)
def test_shape_warmup_is_off_by_default(
    launcher: Path, environment_fixture: str, request: pytest.FixtureRequest
) -> None:
    env_file = request.getfixturevalue(environment_fixture)
    result = _run_launcher(env_file, launcher=launcher)
    assert result.returncode == 0, result.stderr
    assert "SHAPE_WARMUP: 0" in result.stdout


@pytest.mark.parametrize(
    ("launcher", "environment_fixture"),
    [(LAUNCHER, "pair_env"), (CYCLE_LAUNCHER, "cycle_env")],
)
def test_shape_warmup_gate_rejects_values_outside_zero_and_one(
    launcher: Path, environment_fixture: str, request: pytest.FixtureRequest
) -> None:
    env_file = request.getfixturevalue(environment_fixture)
    _append_env(env_file, "SHAPE_WARMUP=2")
    result = _run_launcher(env_file, launcher=launcher)
    assert result.returncode == 20
    assert "SHAPE_WARMUP must be 0 or 1: 2" in result.stderr


def test_block_size_comes_from_the_rank_env(pair_env: Path) -> None:
    _append_env(pair_env, "BLOCK_SIZE=128")
    result = _run_launcher(pair_env)
    assert result.returncode == 0, result.stderr
    assert "BLOCK_SIZE: 128" in result.stdout
    assert "--block-size 128" in result.stdout


def test_enabled_warmup_requires_a_readable_key_file(pair_env: Path) -> None:
    _append_env(
        pair_env,
        "SHAPE_WARMUP=1",
        "SHAPE_WARMUP_API_KEY_FILE=/nonexistent/api-keys",
    )
    result = _run_launcher(pair_env)
    assert result.returncode == 20
    assert "SHAPE_WARMUP_API_KEY_FILE is not readable" in result.stderr


def test_enabled_warmup_requires_positive_budgets(pair_env: Path) -> None:
    _append_env(pair_env, "SHAPE_WARMUP=1", "SHAPE_WARMUP_WAIT_SECONDS=0")
    result = _run_launcher(pair_env)
    assert result.returncode == 20
    assert "SHAPE_WARMUP_WAIT_SECONDS must be greater than zero" in result.stderr


@pytest.mark.parametrize(
    ("launcher", "environment_fixture"),
    [(LAUNCHER, "pair_env"), (CYCLE_LAUNCHER, "cycle_env")],
)
def test_run_skips_the_warmup_phase_unless_enabled(
    launcher: Path,
    environment_fixture: str,
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    env_file = request.getfixturevalue(environment_fixture)
    bin_dir = tmp_path / "bin"
    _fake_docker(bin_dir)
    result = _run_launcher(
        env_file, mode="--run", launcher=launcher, path_prefix=bin_dir
    )
    assert result.returncode == 0, result.stderr
    assert "fake-container-id" in result.stdout
    assert "Shape warmup" not in result.stdout
    assert "request-shape warmup" not in result.stderr


@pytest.mark.parametrize(
    ("launcher", "environment_fixture"),
    [(LAUNCHER, "pair_env"), (CYCLE_LAUNCHER, "cycle_env")],
)
def test_warmup_failure_does_not_fail_the_launch(
    launcher: Path,
    environment_fixture: str,
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    env_file = request.getfixturevalue(environment_fixture)
    _append_env(
        env_file,
        "SHAPE_WARMUP=1",
        f"API_PORT={_unused_port()}",
        "SHAPE_WARMUP_WAIT_SECONDS=1",
        "SHAPE_WARMUP_TIMEOUT_SECONDS=1",
    )
    bin_dir = tmp_path / "bin"
    _fake_docker(bin_dir)
    result = _run_launcher(
        env_file, mode="--run", launcher=launcher, path_prefix=bin_dir
    )
    assert result.returncode == 0, result.stderr
    assert "warning: request-shape warmup did not complete" in result.stderr
    assert "shape_warmup" in result.stdout


def test_enabled_warmup_receives_the_deployment_values(
    pair_env: Path, tmp_path: Path
) -> None:
    key_file = tmp_path / "api-keys"
    key_file.write_text("secret-key\n", encoding="utf-8")
    _append_env(
        pair_env,
        "SHAPE_WARMUP=1",
        f"SHAPE_WARMUP_API_KEY_FILE={_bash_path(key_file)}",
    )
    bin_dir = tmp_path / "bin"
    _fake_docker(bin_dir)
    recorded = tmp_path / "python3-args"
    python3 = bin_dir / "python3"
    python3.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' \"$@\" > {shlex.quote(_bash_path(recorded))}\n",
        encoding="utf-8",
        newline="\n",
    )
    python3.chmod(0o755)

    result = _run_launcher(
        pair_env, mode="--run", launcher=LAUNCHER, path_prefix=bin_dir
    )

    assert result.returncode == 0, result.stderr
    arguments = recorded.read_text(encoding="utf-8").splitlines()
    assert arguments[arguments.index("--block-size") + 1] == "256"
    assert arguments[arguments.index("--max-num-seqs") + 1] == "32"
    assert arguments[arguments.index("--num-speculative-tokens") + 1] == "5"
    assert arguments[arguments.index("--max-num-batched-tokens") + 1] == "4096"
    assert arguments[arguments.index("--max-model-len") + 1] == "1048576"
    assert arguments[arguments.index("--api-key-file") + 1] == _bash_path(key_file)
    assert arguments[0].endswith("scripts/deepseek_v4_shape_warmup.py")
    assert "warning" not in result.stderr
