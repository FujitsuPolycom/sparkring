"""A stock vLLM image with libsircl as its NCCL: the probe, the preflight and each rank's container; offline.

The image is represented by its ``docker image inspect`` record and the
probe's facts; a small ELF file built here stands in for libraries.
"""
import copy
import json
from pathlib import Path
import struct
import subprocess
import sys

import pytest
import yaml

from runtime.common import libsircl, stock_image, stock_image_probe
from runtime.common.test_transport import document

LIBRARY = "/var/lib/sparkring/libsircl/" + "a" * 64 + "/libsircl.so.0.6.0"
TARGET = "/opt/sparkring/libsircl/lib/libsircl.so.0.6.0"
REFERENCE = "ghcr.io/spark-arena/dgx-vllm-eugr-nightly@sha256:" + "5" * 64
# The functions PyNccl's NCCLLibrary binds in Local Inference Lab's integration/karmic-kraken-beta at 57a80980bb.
FUNCTIONS = ["ncclAllGather", "ncclAllReduce", "ncclBroadcast", "ncclCommAbort", "ncclCommDestroy",
             "ncclCommInitRank", "ncclCommQueryProperties", "ncclCommResume", "ncclCommSuspend",
             "ncclCommWindowDeregister", "ncclCommWindowRegister", "ncclGetErrorString", "ncclGetUniqueId",
             "ncclGetVersion", "ncclGroupEnd", "ncclGroupStart", "ncclRecv", "ncclReduce", "ncclReduceScatter",
             "ncclSend"]


def build_elf(path, *, needed=("libc.so.6",), soname="libnccl.so.2", versions=("GLIBC_2.17", "GLIBC_2.34"),
              extra=b""):
    """A minimal ELF64 shared object with .dynstr, .dynamic, .gnu.version_r and .shstrtab sections."""
    strings, offsets = b"\0", {}
    for name in (*needed, *([soname] if soname else []), *versions):
        offsets[name] = len(strings)
        strings += name.encode() + b"\0"
    dynamic = b"".join(struct.pack("<qQ", 1, offsets[name]) for name in needed)
    if soname:
        dynamic += struct.pack("<qQ", 14, offsets[soname])
    dynamic += struct.pack("<qQ", 0, 0)
    verneed = struct.pack("<HHIII", 1, len(versions), offsets[needed[0]], 16, 0)
    for index, name in enumerate(versions):
        verneed += struct.pack("<IHHII", 0, 0, 2 + index, offsets[name], 16 if index + 1 < len(versions) else 0)
    names = b"\0.dynstr\0.dynamic\0.gnu.version_r\0.shstrtab\0"
    body, sections = b"", []
    for name, data in ((b".dynstr", strings), (b".dynamic", dynamic), (b".gnu.version_r", verneed),
                       (b".shstrtab", names)):
        sections.append((names.index(name + b"\0"), 64 + len(body), len(data)))
        body += data
    body += extra
    shoff = 64 + len(body)
    header = (b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8)
              + struct.pack("<HHIQQQIHHHHHH", 3, 183, 1, 0, 0, shoff, 0, 64, 0, 0, 64, len(sections) + 1,
                            len(sections)))
    table = struct.pack("<IIQQQQIIQQ", *([0] * 10))
    for name, offset, size in sections:
        table += struct.pack("<IIQQQQIIQQ", name, 1, 0, 0, offset, size, 0, 0, 1, 0)
    Path(path).write_bytes(header + body + table)
    return path


def image(entrypoint=("/opt/nvidia/nvidia_entrypoint.sh",), preload="/usr/lib/aarch64-linux-gnu/libnccl.so.2"):
    environment = ["PATH=/usr/local/bin:/usr/bin", "CUDA_VERSION=13.0.2"] + ([f"LD_PRELOAD={preload}"] if preload else [])
    return {"Id": "sha256:" + "5" * 64, "Architecture": "arm64",
            "Config": {"Entrypoint": list(entrypoint), "Env": environment}}


def facts(**changes):
    """The probe's facts of a stock image that libsircl can run on."""
    value = {"machine": "aarch64", "python": "3.12.3", "glibc": "2.39",
             "library": {"path": TARGET, "soname": "libnccl.so.2", "needed": ["libc.so.6"], "glibc_required": "2.34",
                         "fail_stop": True, "load": "ok", "nccl_version": 22705,
                         "identity": {"library": "libsircl", "version": "0.6.0"}, "missing": []},
             "cuda": {"driver_api": 13000, "compute_capabilities": ["12.1"]},
             "vllm": {"version": "0.30.1rc1.dev723+g6bbad6acd", "root": "/usr/local/lib/python3.12/dist-packages/vllm",
                      "command": "/usr/local/bin/vllm", "nccl_so_path": True, "find_reads_nccl_so_path": True,
                      "pynccl_functions": list(FUNCTIONS), "multinode": True,
                      "switches": ["VLLM_DISABLE_PYNCCL", "VLLM_ALLREDUCE_USE_SYMM_MEM", "VLLM_USE_NCCL_SYMM_MEM",
                                   "VLLM_ALLREDUCE_USE_FLASHINFER", "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC"],
                      "fusions": ["fuse_allreduce_rms", "fuse_gemm_comms", "enable_sp"], "general_plugins": []},
             "torch": {"version": "2.13.0+cu130", "nccl": "dynamic"}, "loader": {"fastsafetensors": False}}
    for path, setting in changes.items():
        target = value
        *parents, last = path.split(".")
        for key in parents:
            target = target[key]
        target[last] = setting
    return value


def binding(**changes):
    return {"vllm_nccl_so_path": TARGET, "pynccl_provider": TARGET, "global_provider": TARGET,
            "torch_provider": TARGET, "torch_runtime_nccl_version": 22705, "torch_nccl_version": [2, 27, 5],
            "mapped": [TARGET], **changes}


# The probe.

def test_the_elf_reader_finds_the_soname_dependencies_and_newest_glibc_version(tmp_path):
    path = build_elf(tmp_path / "libsircl.so.0.6.0", needed=("libc.so.6", "libdl.so.2"),
                     versions=("GLIBC_2.17", "GLIBC_2.34", "GLIBC_2.28"))
    assert stock_image_probe.elf_facts(path) == {"soname": "libnccl.so.2", "needed": ["libc.so.6", "libdl.so.2"],
                                                 "glibc_required": "2.34"}
    plain = build_elf(tmp_path / "libtorch_cuda.so", soname=None, needed=("libnccl.so.2",), versions=())
    assert stock_image_probe.elf_facts(plain) == {"soname": None, "needed": ["libnccl.so.2"], "glibc_required": None}
    (tmp_path / "text").write_text("not elf")
    with pytest.raises(ValueError, match="not a 64-bit"):
        stock_image_probe.elf_facts(tmp_path / "text")


def test_nccl_libraries_discovers_image_libnccl_soname_realpaths_and_excludes_libsircl(tmp_path):
    wheel_dir = tmp_path / "site" / "nvidia" / "nccl" / "lib"
    sys_dir = tmp_path / "usr" / "lib"
    wheel_dir.mkdir(parents=True)
    sys_dir.mkdir(parents=True)
    wheel_nccl = build_elf(wheel_dir / "libnccl.so.2", soname="libnccl.so.2")
    sys_nccl = build_elf(sys_dir / "libnccl.so.2.32.3", soname="libnccl.so.2")
    other = build_elf(sys_dir / "libnccl.so.99", soname="libother.so.1")
    libsircl_file = build_elf(tmp_path / "libsircl.so.0.6.0", soname="libnccl.so.2")
    (sys_dir / "not_nccl.so").write_text("ignored")
    assert other.is_file()
    found = stock_image_probe.nccl_libraries(
        exclude=str(libsircl_file),
        search_dirs=[str(wheel_dir), str(sys_dir), str(tmp_path)],
    )
    assert found == sorted([str(wheel_nccl.resolve()), str(sys_nccl.resolve())])


def test_the_probe_reads_pyncclss_bound_functions_and_the_library_selector_from_vllms_sources(tmp_path, monkeypatch):
    root = tmp_path / "site" / "vllm"
    for relative, text in (
            ("__init__.py", "raise RuntimeError('the probe never imports vLLM')\n"),
            ("envs.py", 'environment_variables = {"VLLM_NCCL_SO_PATH": None, "VLLM_USE_NCCL_SYMM_MEM": None}\n'),
            ("utils/nccl.py", "def find_nccl_library():\n    return envs.VLLM_NCCL_SO_PATH\n"),
            ("distributed/device_communicators/pynccl_wrapper.py",
             'class NCCLLibrary:\n    exported_functions = [Function("ncclAllReduce", 0, []), '
             'Function("ncclCommSuspend", 0, [])]\n'),
            ("engine/arg_utils.py", "nnodes node_rank master_addr master_port\n"),
            ("entrypoints/cli/serve.py", "headless\n"),
            ("config/compilation.py", "class PassConfig:\n    fuse_allreduce_rms: bool = False\n    enable_sp: bool\n")):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    # The image-plugin suites collect a stand-in vLLM in sys.modules. find_spec
    # must inspect this test's on-disk package, not that previously cached spec.
    monkeypatch.delitem(sys.modules, "vllm", raising=False)
    found = stock_image_probe.vllm_facts()
    assert found["nccl_so_path"] and found["find_reads_nccl_so_path"] and found["multinode"]
    assert found["pynccl_functions"] == ["ncclAllReduce", "ncclCommSuspend"]
    assert found["switches"] == ["VLLM_USE_NCCL_SYMM_MEM"] and found["fusions"] == ["fuse_allreduce_rms", "enable_sp"]


def test_the_probe_runs_with_the_standard_library_alone_and_prints_one_record(tmp_path):
    library = build_elf(tmp_path / "libsircl.so.0.6.0", extra=b"LIBSIRCL_FAIL_STOP\0")
    done = subprocess.run([sys.executable, "-I", "-", str(library)], input=stock_image.PROBE_SOURCE,
                          capture_output=True, text=True, check=True, cwd=tmp_path)
    record = stock_image.parse(done.stdout)
    assert record["library"]["soname"] == "libnccl.so.2" and record["library"]["fail_stop"] is True
    # A stand-in library does not load; the preflight names the loader's error.
    assert record["library"]["load"] != "ok"


# The preflight.

def test_an_image_libsircl_can_run_passes_the_preflight():
    assert stock_image.preflight(image(), facts(), ["--served-model-name", "m"]) == []
    assert stock_image.binding_problems(binding(), "0.6.0") == []
    # torch.cuda.nccl.version() reflects compile-time NCCL headers; runtime binding is checked via libtorch_cuda.so.
    assert stock_image.binding_problems(binding(torch_nccl_version=[2, 29, 7]), "0.6.0") == []


@pytest.mark.parametrize("changes, arguments, message", [
    ({"machine": "x86_64"}, [], "not arm64/aarch64"),
    ({"glibc": "2.31"}, [], "needs glibc 2.34, and the image has 2.31"),
    ({"library.load": "GLIBC_2.34 not found"}, [], "does not load in the image: GLIBC_2.34 not found"),
    ({"library.fail_stop": False}, [], "the host libsircl build has no fail-stop mode"),
    ({"library.nccl_version": 23203}, [], "NCCL API level 23203"),
    ({"library.identity": {"library": "nccl"}}, [], "does not identify itself as libsircl"),
    ({"library.missing": ["ncclCommShrink"]}, [], "binds ncclCommShrink, which the host libsircl does not export"),
    ({"cuda": {"driver_api": 12090, "compute_capabilities": ["12.1"]}}, [], "CUDA driver API is 12090"),
    ({"cuda": {"error": "libcuda.so.1: cannot open"}}, [], "finds no CUDA driver"),
    ({"cuda.compute_capabilities": ["9.0"]}, [], "compute capability 9.0"),
    ({"vllm.nccl_so_path": False}, [], "does not select PyNccl's library with VLLM_NCCL_SO_PATH"),
    ({"vllm.pynccl_functions": [*FUNCTIONS, "ncclCommGrow"]}, [], "binds ncclCommGrow, which "
                                                                   "libsircl exports only as a refusal"),
    ({"vllm.multinode": False}, [], "lacks --nnodes"),
    ({"torch.nccl": "static"}, [], "torch NCCL is static"),
    ({}, ["--tensor-parallel-size", "4"], "the vLLM arguments set --tensor-parallel-size"),
    ({}, ["--enable-sleep-mode"], "ncclCommSuspend and ncclCommResume"),
    ({}, ["--pipeline-parallel-size=4"], "pipeline parallelism 4"),
    ({}, ["--enable-expert-parallel"], "expert parallelism"),
    ({}, ["--enable-eplb"], "enable-eplb"),
    ({}, ["--compilation-config", '{"pass_config": {"fuse_allreduce_rms": true}}'], "fuse_allreduce_rms"),
])
def test_an_image_or_arguments_libsircl_cannot_serve_are_refused_with_the_reason(changes, arguments, message):
    problems = stock_image.preflight(image(), facts(**copy.deepcopy(changes)), arguments)
    assert any(message in problem for problem in problems), problems


def test_the_architecture_of_the_image_record_counts_too():
    assert "not arm64/aarch64" in stock_image.preflight(dict(image(), Architecture="amd64"), facts(), [])[0]


@pytest.mark.parametrize("changes, message", [
    ({"pynccl_provider": "/usr/lib/aarch64-linux-gnu/libnccl.so.2"}, "PyNccl's load"),
    ({"global_provider": "/usr/lib/aarch64-linux-gnu/libnccl.so.2"}, "global scope"),
    ({"torch_provider": "/usr/lib/aarch64-linux-gnu/libnccl.so.2"}, "libtorch_cuda.so resolves ncclGetVersion"),
    ({"torch_runtime_nccl_version": 22907}, "torch's runtime ncclGetVersion reports 22907"),
    ({"torch_error": "ImportError('libtorch_cuda.so: undefined symbol: ncclGetPeerDeviceLeInfo')"},
     "importing torch with libsircl failed"),
    ({"mapped": [TARGET, "/usr/lib/aarch64-linux-gnu/libnccl.so.2"]}, "not libsircl alone"),
])
def test_a_caller_bound_to_another_nccl_is_refused(changes, message):
    problems = stock_image.binding_problems(binding(**changes), "0.6.0")
    assert len(problems) == 1 and message in problems[0]


# Each rank's container.

def test_libsircl_comes_first_in_ld_preload_and_other_nccl_preloads_are_dropped():
    value = image(preload="/usr/lib/aarch64-linux-gnu/libnccl.so.2:/usr/lib/libjemalloc.so.2")
    assert stock_image.preloads(value, "0.6.0") == f"{TARGET}:/usr/lib/libjemalloc.so.2"
    assert stock_image.preloads(image(preload=None), "0.6.0") == TARGET


@pytest.mark.parametrize("entrypoint, expected", [
    (("/opt/nvidia/nvidia_entrypoint.sh",), ["vllm", "serve", "/model"]),
    ((), ["vllm", "serve", "/model"]),
    (("vllm", "serve"), ["/model"]),
    (("/usr/local/bin/vllm",), ["serve", "/model"]),
])
def test_the_command_runs_vllm_serve_after_the_images_own_entrypoint(entrypoint, expected):
    assert stock_image.serve_command(entrypoint, ["/model"]) == expected


def specs(shape, size, positions, *, value=None, found=None, arguments=()):
    value, found = value or image(), found or facts()
    group, devices, routes, _ = libsircl.group(document(shape, size), positions)
    rows = [{"host": f"spark{position}", "fabric_ip": f"192.0.2.{20 + position}", "interface": "enP7s7"}
            for position in positions]
    return [stock_image.rank_spec(value, found, list(arguments), name="sr-stock-0123456789ab", reference=value["Id"],
                                  rank=rank, row=row, master=rows[0]["fabric_ip"], size=len(rows),
                                  routes=routes[rank], host_library=LIBRARY, version="0.6.0",
                                  model_path="/srv/models/m", directory="/var/lib/sparkring/stock/sr-stock-0123456789ab")
            for rank, row in enumerate(rows)], routes


@pytest.mark.parametrize("shape, size, positions", [("pair", 2, [0, 1]), ("cycle", 8, list(range(8)))])
def test_every_rank_runs_the_image_with_libsircl_as_the_nccl_of_pynccl_and_torch(shape, size, positions):
    ranks, routes = specs(shape, size, positions, arguments=["--served-model-name", "m"])
    assert len(ranks) == size
    for rank, spec in enumerate(ranks):
        environment = spec.environment
        assert environment["VLLM_NCCL_SO_PATH"] == TARGET and environment["LD_PRELOAD"] == TARGET
        assert environment["LIBSIRCL_FAIL_STOP"] == "1" and environment["LIBSIRCL_NCCL_API_VERSION"] == "22705"
        assert environment["LIBSIRCL_TRANSPORT"] == "verbs" and environment["SIRCL_GID_INDEX"] == "3"
        assert {key: environment[key] for key in libsircl.ROUTE_VARIABLES if key in environment} == routes[rank]
        assert environment["SIRCL_BOOTSTRAP_ADDR"] == environment["VLLM_HOST_IP"] == f"192.0.2.{20 + positions[rank]}"
        # The switches the image's vLLM defines are off; the others are not set.
        for key in facts()["vllm"]["switches"]:
            assert environment[key] == "0"
        assert "VLLM_ENABLE_PCIE_ALLREDUCE" not in environment and environment["CUDA_VERSION"] == "13.0.2"
        assert spec.entrypoint == ("/opt/nvidia/nvidia_entrypoint.sh",)
        command = list(spec.command)
        assert command[:3] == ["vllm", "serve", "/model"]
        assert command[command.index("--tensor-parallel-size") + 1] == command[command.index("--nnodes") + 1] == str(size)
        assert command[command.index("--node-rank") + 1] == str(rank)
        assert command[command.index("--master-addr") + 1] == f"192.0.2.{20 + positions[0]}"
        assert ("--headless" in command) == (rank > 0) and "--disable-custom-all-reduce" in command
        config = json.loads(command[command.index("--compilation-config") + 1])
        assert config == {"pass_config": {"fuse_allreduce_rms": False, "fuse_gemm_comms": False, "enable_sp": False}}
        mounts = {mount.target: (mount.source, mount.read_only) for mount in spec.mounts}
        assert mounts[TARGET] == (LIBRARY, True) and mounts["/model"] == ("/srv/models/m", True)
        assert mounts["/run/sparkring/sircl/receipts"][1] is False
        assert spec.cap_add == ("IPC_LOCK",) and spec.security_opt == () and spec.devices == ("/dev/infiniband",)
        assert spec.memlock == -1 and spec.network_mode == "host" and spec.ipc_mode == "host"
    rendered = yaml.safe_load(stock_image.compose_text(ranks[0], REFERENCE))
    service = rendered["services"]["model"]
    assert service["image"] == REFERENCE and service["pull_policy"] == "never"
    assert service["environment"]["LD_PRELOAD"] == TARGET


def test_the_loader_seccomp_policy_is_added_only_when_the_images_loader_needs_io_uring():
    plain, _ = specs("pair", 2, [0, 1])
    assert all(spec.security_opt == () for spec in plain)
    loaded, _ = specs("pair", 2, [0, 1], arguments=["--load-format", "fastsafetensors"])
    assert loaded[0].security_opt == ("seccomp=/var/lib/sparkring/stock/sr-stock-0123456789ab/loader-seccomp.json",)
    b12x, _ = specs("pair", 2, [0, 1], found=facts(**{"vllm.general_plugins": ["b12x_loader"]}))
    assert b12x[1].security_opt == loaded[0].security_opt


def test_the_arguments_compilation_config_is_kept_and_none_is_added():
    ranks, _ = specs("pair", 2, [0, 1], arguments=["--compilation-config", '{"cudagraph_mode": "NONE"}'])
    command = list(ranks[0].command)
    assert command.count("--compilation-config") == 1
    assert command[command.index("--compilation-config") + 1] == '{"cudagraph_mode": "NONE"}'


def test_a_registry_reference_or_image_id_is_a_stock_image_and_a_release_name_is_not():
    assert stock_image.is_reference(REFERENCE) and stock_image.is_reference("eugr/spark-vllm-b12x:nightly-20261001")
    assert stock_image.is_reference("sha256:" + "5" * 64)
    assert not stock_image.is_reference("2026.10.1") and not stock_image.is_reference("statusrows")


def test_the_api_manifest_marks_the_functions_pynccl_calls_implemented():
    manifest = stock_image.api_manifest()
    assert all(manifest[name] for name in stock_image.CORE_FUNCTIONS)
    assert all(manifest[name] for name in stock_image.SGLANG_CORE_FUNCTIONS)
    assert all(manifest[name] is True for name in (
        "ncclCommSuspend", "ncclCommResume", "ncclRedOpCreatePreMulSum", "ncclRedOpDestroy",
        "ncclCommRegister", "ncclCommDeregister", "ncclMemAlloc", "ncclMemFree",
    ))
    assert manifest["ncclCommGrow"] is False
    assert stock_image.architectures() == ["sm_120", "sm_121"]


# SGLang stock images.

SGLANG_REFERENCE = "lmsysorg/sglang:spark-arm64@sha256:" + "6" * 64
SGLANG_FUNCTIONS = ["ncclAllGather", "ncclAllReduce", "ncclBroadcast", "ncclCommDestroy", "ncclCommInitRank",
                    "ncclCommInitRankConfig", "ncclCommWindowDeregister", "ncclCommWindowRegister",
                    "ncclGetErrorString", "ncclGetUniqueId", "ncclGetVersion", "ncclGroupEnd", "ncclGroupStart",
                    "ncclMemAlloc", "ncclMemFree", "ncclRecv", "ncclReduce", "ncclReduceScatter", "ncclSend"]


def sglang_facts(**changes):
    """The probe's facts of a stock SGLang image that libsircl can run on."""
    value = facts()
    value["vllm"] = None
    value["sglang"] = {"version": "0.5.6", "root": "/usr/local/lib/python3.12/dist-packages/sglang",
                       "launch_server": True, "nccl_so_path": True, "find_reads_nccl_so_path": True,
                       "pynccl_functions": list(SGLANG_FUNCTIONS), "multinode": True}
    for path, setting in changes.items():
        target = value
        *parents, last = path.split(".")
        for key in parents:
            target = target[key]
        target[last] = setting
    return value


def sglang_binding(**changes):
    return {"vllm_nccl_so_path": None, "sglang_nccl_so_path": TARGET, "pynccl_provider": TARGET,
            "global_provider": TARGET, "torch_provider": TARGET, "torch_runtime_nccl_version": 22705,
            "torch_nccl_version": [2, 29, 7], "mapped": [TARGET], **changes}


def test_the_probe_reads_sglang_pynccl_and_server_args_without_importing_sglang(tmp_path, monkeypatch):
    root = tmp_path / "site" / "sglang"
    for relative, text in (
            ("__init__.py", "raise RuntimeError('the probe never imports sglang')\n"),
            ("launch_server.py", "# entry module\n"),
            ("srt/distributed/device_communicators/pynccl_wrapper.py",
             'def find_nccl_library():\n    return os.environ.get("SGLANG_NCCL_SO_PATH", None)\n'
             'class NCCLLibrary:\n    exported_functions = [Function("ncclAllReduce", 0, []), '
             'Function("ncclCommInitRankConfig", 0, [])]\n'),
            ("srt/server_args.py", "nnodes node_rank dist_init_addr tp_size disable_custom_all_reduce\n")):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    monkeypatch.delitem(sys.modules, "sglang", raising=False)
    found = stock_image_probe.sglang_facts()
    assert found["launch_server"] and found["nccl_so_path"] and found["find_reads_nccl_so_path"]
    assert found["multinode"]
    assert found["pynccl_functions"] == ["ncclAllReduce", "ncclCommInitRankConfig"]


def test_the_probe_reads_sglang_multinode_args_from_modular_arg_groups(tmp_path, monkeypatch):
    root = tmp_path / "site" / "sglang"
    for relative, text in (
            ("__init__.py", "raise RuntimeError('the probe never imports sglang')\n"),
            ("launch_server.py", "# entry module\n"),
            ("srt/distributed/device_communicators/pynccl_wrapper.py",
             'def find_nccl_library():\n    return os.environ.get("SGLANG_NCCL_SO_PATH", None)\n'
             'class NCCLLibrary:\n    exported_functions = [Function("ncclAllReduce", 0, [])]\n'),
            ("srt/server_args.py", "nnodes dist_init_addr tp_size\n"),
            ("srt/arg_groups/groups/parallel.py", "node_rank: int = 0\n"),
            ("srt/arg_groups/groups/exec_.py", "disable_custom_all_reduce: bool = False\n")):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    monkeypatch.delitem(sys.modules, "sglang", raising=False)
    assert stock_image_probe.sglang_facts()["multinode"]


def test_an_sglang_image_libsircl_can_run_passes_the_preflight_and_binding():
    found = sglang_facts()
    assert stock_image.framework(found) == "sglang"
    assert stock_image.preflight(image(), found, ["--context-length", "32768"]) == []
    assert stock_image.binding_environment(image(), "0.6.0", found) == {
        "SGLANG_NCCL_SO_PATH": TARGET, "LD_PRELOAD": TARGET, "LIBSIRCL_NCCL_API_VERSION": "22705",
    }
    assert stock_image.binding_problems(sglang_binding(), "0.6.0", found) == []


@pytest.mark.parametrize("changes, arguments, message", [
    ({"sglang.nccl_so_path": False}, [], "does not select PyNccl's library with SGLANG_NCCL_SO_PATH"),
    ({"sglang.find_reads_nccl_so_path": False}, [], "does not select PyNccl's library with SGLANG_NCCL_SO_PATH"),
    ({"sglang.pynccl_functions": [*SGLANG_FUNCTIONS, "ncclCommGrow"]}, [],
     "binds ncclCommGrow, which libsircl exports only as a refusal"),
    ({"sglang.multinode": False}, [], "lack nnodes, node_rank, dist_init_addr"),
    ({"sglang.launch_server": False}, [], "no launch_server.py"),
    ({}, ["--tp-size", "4"], "the SGLang arguments set --tp-size"),
    ({}, ["--dist-init-addr=192.0.2.20:20000"], "the SGLang arguments set --dist-init-addr"),
    ({}, ["--pp-size", "2"], "pipeline parallelism 2"),
    ({}, ["--dp-size=2"], "data parallelism 2"),
    ({}, ["--ep-size", "4"], "expert parallelism 4"),
    ({}, ["--enable-dp-attention"], "--enable-dp-attention requires --dp-size > 1"),
    ({}, ["--enable-dp-lm-head"], "--enable-dp-lm-head requires --dp-size > 1"),
    ({}, ["--disaggregation-mode", "prefill"], "--disaggregation-mode"),
    ({}, ["--enable-memory-saver"], "--enable-memory-saver"),
    ({}, ["--enable-symm-mem"], "--enable-symm-mem"),
    ({}, ["--enable-torch-symm-mem"], "--enable-torch-symm-mem"),
    ({}, ["--enable-mscclpp"], "--enable-mscclpp"),
    ({}, ["--enable-flashinfer-allreduce-fusion"], "--enable-flashinfer-allreduce-fusion"),
    ({}, ["--flashinfer-allreduce-fusion-backend", "trtllm"], "--flashinfer-allreduce-fusion-backend"),
    ({}, ["--load-format", "instanttensor"], "instanttensor"),
])
def test_an_sglang_image_or_arguments_libsircl_cannot_serve_are_refused(changes, arguments, message):
    problems = stock_image.preflight(image(), sglang_facts(**copy.deepcopy(changes)), arguments)
    assert any(message in problem for problem in problems), problems


def test_expert_parallel_at_the_group_width_runs_on_the_deployments_ring():
    # At --ep-size == derived --tp-size, SGLang aliases _MOE_EP = _TP (valid on both full-ring and --ring-only).
    found = sglang_facts()
    assert stock_image.preflight(image(), found, ["--enable-ep-moe", "--ep-size", "4"], size=4) == []
    assert stock_image.preflight(image(), found, ["--enable-ep-moe", "--ep-size", "4"], size=4, ring_only=True) == []
    assert stock_image.preflight(image(), found, ["--ep", "4", "--moe-a2a-backend", "none"], size=4) == []
    assert stock_image.expert_parallel_problems(["--pp-size", "2", "--ep-size", "2"], size=4) == []
    mismatch = stock_image.expert_parallel_problems(["--pp-size", "2", "--ep-size", "4"], size=4)
    assert any("tensor width 2" in problem and "--ep-size 2" in problem for problem in mismatch), mismatch


def test_narrower_expert_parallel_allowed_on_full_ring_and_refused_under_ring_only():
    found = sglang_facts()
    # Full-ring (ConnectX relays enabled): valid --ep-size dividing derived --tp-size passes with PyNccl A2A.
    assert stock_image.preflight(image(), found, ["--ep-size", "2"], size=4, ring_only=False) == []
    assert stock_image.preflight(image(), found, ["--ep-size", "2", "--moe-a2a-backend", "none"], size=4) == []
    assert stock_image.preflight(image(), found, ["--ep-size", "4"], size=8, ring_only=False) == []
    assert stock_image.preflight(image(), found, ["--ep-size", "2"], size=8, ring_only=False) == []
    assert stock_image.preflight(image(), found, ["--pp-size", "2", "--ep-size", "2"], size=8, ring_only=False) == []
    # Under --ring-only: strided/open-arc moe_ep subgroups cannot close on direct cables and are refused.
    ring4 = stock_image.preflight(image(), found, ["--ep-size", "2"], size=4, ring_only=True)
    assert any("expert parallelism 2" in p and "--ring-only" in p and "moe_ep" in p for p in ring4), ring4
    ring8 = stock_image.preflight(image(), found, ["--ep-size", "4"], size=8, ring_only=True)
    assert any("expert parallelism 4" in p and "--ring-only" in p and "moe_ep" in p for p in ring8), ring8
    # Even on full-ring, non-none MoE A2A backends remain refused.
    bad_a2a = stock_image.preflight(image(), found, ["--ep-size", "2", "--moe-a2a-backend", "deepep"], size=4)
    assert any("--moe-a2a-backend deepep" in p for p in bad_a2a), bad_a2a


@pytest.mark.parametrize("arguments, size, message", [
    (["--ep-size", "4"], None, "has no group to compare it with"),
    (["--ep-size", "3"], 4, "must divide tensor width 4"),
    (["--ep-size", "8"], 4, "exceeds tensor width 4"),
    (["--pp-size", "2", "--ep-size", "4"], 4, "exceeds tensor width 2"),
])
def test_invalid_expert_parallel_widths_are_refused(arguments, size, message):
    problems = stock_image.preflight(image(), sglang_facts(), arguments, size=size)
    assert any("expert parallelism" in problem and message in problem for problem in problems), problems


def test_sglang_multigroup_pp_dp_and_dp_attention_preflight_and_specs():
    found = sglang_facts()
    # TP2 x PP2 on 4 Sparks: allowed on full-ring; on --ring-only refused on [0,1,2,3], allowed on [0,1,3,2].
    assert stock_image.preflight(image(), found, ["--pp-size", "2"], size=4) == []
    assert stock_image.preflight(image(), found, ["--pipeline-parallel-size=2"], size=4) == []
    pp2_ring_bad = stock_image.preflight(image(), found, ["--pp-size", "2"], size=4, ring_only=True)
    assert len(pp2_ring_bad) == 2 and all("pp" in p for p in pp2_ring_bad)
    assert stock_image.preflight(image(), found, ["--pp-size", "2"], size=4, positions=[0, 1, 3, 2],
                                 ring_only=True) == []
    # TP4 x PP2 on 8 Sparks: allowed on full-ring; refused under --ring-only (open 4-rank TP arcs + PP diagonals).
    assert stock_image.preflight(image(), found, ["--pp-size", "2"], size=8) == []
    pp2_8_ring = stock_image.preflight(image(), found, ["--pp-size", "2"], size=8, ring_only=True)
    assert any("tp" in p and "open arc of 4" in p for p in pp2_8_ring) and any("pp" in p for p in pp2_8_ring)
    # TP1 x PP4 on 4 Sparks & TP2 x PP4 on 8 Sparks: allowed on full-ring and enable LIBSIRCL_P2P_CHANNELS=on.
    assert stock_image.preflight(image(), found, ["--pp-size", "4"], size=4) == []
    assert stock_image.preflight(image(), found, ["--pp-size", "4"], size=4, ring_only=True) == []
    assert stock_image.preflight(image(), found, ["--pp-size", "4"], size=8) == []
    assert stock_image.preflight(image(), found, ["--pp-size", "4"], size=8, ring_only=True)
    # TP2 x DP2 (plain DP) on 4 Sparks and TP4 x DP2 on 8 Sparks.
    assert stock_image.preflight(image(), found, ["--dp-size", "2"], size=4) == []
    assert stock_image.preflight(image(), found, ["--data-parallel-size=2"], size=4, ring_only=True) == []
    assert stock_image.preflight(image(), found, ["--dp-size", "2"], size=8) == []
    dp2_8_ring = stock_image.preflight(image(), found, ["--dp-size", "2"], size=8, ring_only=True)
    assert any("open arc of 4" in p for p in dp2_8_ring)
    # DP2 + --enable-dp-attention (and --enable-dp-lm-head): tp stays world // pp (4 on 4 Sparks).
    assert stock_image.preflight(image(), found, ["--dp-size", "2", "--enable-dp-attention"], size=4) == []
    assert stock_image.preflight(image(), found, ["--dp-size", "2", "--enable-dp-attention"], size=4,
                                 ring_only=True) == []
    assert stock_image.preflight(
        image(), found, ["--dp-size", "2", "--enable-dp-attention", "--enable-dp-lm-head"], size=4,
    ) == []
    assert stock_image.preflight(
        image(), found, ["--pp-size", "2", "--dp-size", "2", "--enable-dp-attention"], size=8,
    ) == []
    # Invalid non-divisible widths & DP-attention/LM-head without --dp-size > 1.
    for bad_args, size, expected in (
        (["--pp-size", "3"], 4, "not divisible by pipeline parallelism 3"),
        (["--dp-size", "3"], 4, "not divisible by pipeline parallelism 1 x data parallelism 3"),
        (["--dp-size", "3", "--enable-dp-attention"], 4, "not divisible by attn_dp 3"),
        (["--pp-size", "2", "--dp-size", "4", "--enable-dp-attention"], 4, "not divisible by attn_dp 4"),
        (["--enable-dp-attention"], 4, "--enable-dp-attention requires --dp-size > 1"),
        (["--dp-size", "1", "--enable-dp-attention"], 4, "--enable-dp-attention requires --dp-size > 1"),
        (["--enable-dp-lm-head"], 4, "--enable-dp-lm-head requires --dp-size > 1"),
        (["--pp-size", "0"], 4, "positive integer"),
        (["--dp-size", "abc"], 4, "is not a number"),
    ):
        problems = stock_image.preflight(image(), found, bad_args, size=size)
        assert any(expected in p for p in problems), (bad_args, problems)
    # Retained hardware-boundary refusals still fire even alongside valid multi-group flags.
    for retained in (
        ["--pp-size", "2", "--disaggregation-mode", "prefill"],
        ["--dp-size", "2", "--enable-dp-attention", "--enable-symm-mem"],
        ["--dp-size", "2", "--enable-dp-attention", "--enable-torch-symm-mem"],
        ["--pp-size", "2", "--enable-mscclpp"],
        ["--pp-size", "2", "--enable-flashinfer-allreduce-fusion"],
        ["--pp-size", "2", "--flashinfer-allreduce-fusion-backend", "trtllm"],
        ["--pp-size", "2", "--enable-memory-saver"],
        ["--pp-size", "2", "--load-format", "instanttensor"],
    ):
        problems = stock_image.preflight(image(), found, retained, size=4)
        assert problems, retained

    # Rank specs: pp==2 uses native 2-rank P2P (no LIBSIRCL_P2P_CHANNELS); pp>2 sets LIBSIRCL_P2P_CHANNELS=on.
    pp2_ranks, _ = specs("cycle", 4, [0, 1, 2, 3], found=found, arguments=["--pp-size", "2"])
    assert pp2_ranks[0].command[pp2_ranks[0].command.index("--tp-size") + 1] == "2"
    assert pp2_ranks[0].command[pp2_ranks[0].command.index("--pp-size") + 1] == "2"
    assert "LIBSIRCL_P2P_CHANNELS" not in pp2_ranks[0].environment

    pp4_ranks, _ = specs("cycle", 4, [0, 1, 2, 3], found=found, arguments=["--pp-size", "4"])
    assert pp4_ranks[0].command[pp4_ranks[0].command.index("--tp-size") + 1] == "1"
    assert pp4_ranks[0].command[pp4_ranks[0].command.index("--pp-size") + 1] == "4"
    assert all(rank.environment["LIBSIRCL_P2P_CHANNELS"] == "on" for rank in pp4_ranks)

    dp2_ranks, _ = specs("cycle", 4, [0, 1, 2, 3], found=found, arguments=["--dp-size", "2"])
    assert dp2_ranks[0].command[dp2_ranks[0].command.index("--tp-size") + 1] == "2"
    assert dp2_ranks[0].command[dp2_ranks[0].command.index("--dp-size") + 1] == "2"

    dpa_ranks, _ = specs("cycle", 4, [0, 1, 2, 3], found=found,
                         arguments=["--dp-size", "2", "--enable-dp-attention"])
    assert dpa_ranks[0].command[dpa_ranks[0].command.index("--tp-size") + 1] == "4"
    assert dpa_ranks[0].command[dpa_ranks[0].command.index("--dp-size") + 1] == "2"
    assert "--enable-dp-attention" in dpa_ranks[0].command


@pytest.mark.parametrize("backend", ["deepep", "deepep_v2", "nixl", "mooncake", "mori", "flashinfer", "megamoe"])
def test_a_moe_dispatch_backend_off_pynccl_is_refused(backend):
    problems = stock_image.preflight(image(), sglang_facts(), ["--moe-a2a-backend", backend], size=4)
    assert any(f"--moe-a2a-backend {backend} dispatches MoE tokens" in problem for problem in problems), problems
    draft = stock_image.preflight(image(), sglang_facts(), ["--speculative-moe-a2a-backend", backend], size=4)
    assert any(f"--speculative-moe-a2a-backend {backend} dispatches MoE tokens" in problem for problem in draft), draft


def test_preflight_refuses_an_image_with_neither_or_both_serving_runtimes():
    neither = facts()
    neither["vllm"] = None
    assert any("no vllm or sglang" in p for p in stock_image.preflight(image(), neither, []))
    both = facts()
    both["sglang"] = sglang_facts()["sglang"]
    assert any("both vllm and sglang" in p for p in stock_image.preflight(image(), both, []))


def test_sglang_binding_failure_names_sglang_nccl_so_path():
    problems = stock_image.binding_problems(
        sglang_binding(pynccl_provider="/usr/lib/aarch64-linux-gnu/libnccl.so.2"), "0.6.0", sglang_facts(),
    )
    assert len(problems) == 1 and "SGLANG_NCCL_SO_PATH" in problems[0]


@pytest.mark.parametrize("entrypoint, expected", [
    (("/opt/nvidia/nvidia_entrypoint.sh",), ["python3", "-m", "sglang.launch_server", "--model-path", "/model"]),
    ((), ["python3", "-m", "sglang.launch_server", "--model-path", "/model"]),
    (("/usr/bin/python3",), ["-m", "sglang.launch_server", "--model-path", "/model"]),
    (("python3", "-m", "sglang.launch_server"), ["--model-path", "/model"]),
])
def test_the_sglang_command_runs_launch_server_after_the_images_own_entrypoint(entrypoint, expected):
    assert stock_image.sglang_command(entrypoint, ["--model-path", "/model"]) == expected


@pytest.mark.parametrize("shape, size, positions", [("pair", 2, [0, 1]), ("cycle", 4, [0, 1, 2, 3])])
def test_every_sglang_rank_runs_launch_server_with_libsircl_as_nccl(shape, size, positions):
    ranks, routes = specs(shape, size, positions, found=sglang_facts(), arguments=["--mem-fraction-static", "0.85"])
    assert len(ranks) == size
    for rank, spec in enumerate(ranks):
        environment = spec.environment
        assert environment["SGLANG_NCCL_SO_PATH"] == TARGET and environment["LD_PRELOAD"] == TARGET
        assert environment["EP_SUPPRESS_NCCL_CHECK"] == "1"
        assert "VLLM_NCCL_SO_PATH" not in environment and "VLLM_HOST_IP" not in environment
        assert environment["LIBSIRCL_FAIL_STOP"] == "1" and environment["LIBSIRCL_NCCL_API_VERSION"] == "22705"
        assert environment["LIBSIRCL_TRANSPORT"] == "verbs" and environment["SIRCL_GID_INDEX"] == "3"
        assert {key: environment[key] for key in libsircl.ROUTE_VARIABLES if key in environment} == routes[rank]
        assert environment["SIRCL_BOOTSTRAP_ADDR"] == f"192.0.2.{20 + positions[rank]}"
        command = list(spec.command)
        assert command[:5] == ["python3", "-m", "sglang.launch_server", "--model-path", "/model"]
        assert command[command.index("--tp-size") + 1] == command[command.index("--nnodes") + 1] == str(size)
        assert command[command.index("--node-rank") + 1] == str(rank)
        assert command[command.index("--dist-init-addr") + 1] == f"192.0.2.{20 + positions[0]}:29511"
        assert "--disable-custom-all-reduce" in command and "--mem-fraction-static" in command
        assert ("--host" in command) == (rank == 0) and ("--port" in command) == (rank == 0)
        assert "--headless" not in command and "--compilation-config" not in command


def test_shadow_mounts_cover_discovered_image_nccl_libraries_in_probe_and_rank_spec():
    wheel = "/opt/sglang/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2"
    system = "/usr/lib/aarch64-linux-gnu/libnccl.so.2.32.3"
    found = sglang_facts(**{"torch.nccl_libraries": [wheel, system, TARGET, wheel]})
    shadows = stock_image.nccl_shadow_paths(found, "0.6.0")
    assert shadows == (wheel, system)
    command = stock_image.probe_command(SGLANG_REFERENCE, LIBRARY, "0.6.0", binding=True, shadow_paths=shadows)
    assert f"type=bind,src={LIBRARY},dst={wheel},readonly" in command
    assert f"type=bind,src={LIBRARY},dst={system},readonly" in command
    ranks, _ = specs("pair", 2, [0, 1], found=found)
    for spec in ranks:
        mounts = {mount.target: (mount.source, mount.read_only) for mount in spec.mounts}
        assert mounts[TARGET] == (LIBRARY, True)
        assert mounts[wheel] == (LIBRARY, True)
        assert mounts[system] == (LIBRARY, True)
    rendered = yaml.safe_load(stock_image.compose_text(ranks[0], SGLANG_REFERENCE))
    targets = {item["target"]: (item["source"], item["read_only"])
               for item in rendered["services"]["model"]["volumes"]}
    assert targets[wheel] == (LIBRARY, True) and targets[system] == (LIBRARY, True)


def test_parallel_groups_is_exercised_end_to_end_through_stock_image():
    # TP-only and TP+EP at group width compute real parallel_groups plans and pass ring closure.
    tp_plan = stock_image.sglang_parallel_plan([], 4)
    assert tp_plan.tp == 4 and tp_plan.pp == 1 and tp_plan.ep == 1
    assert tp_plan.ring_problems == () and tp_plan.ring_assignment is not None
    ep_plan = stock_image.sglang_parallel_plan(["--enable-ep-moe", "--ep-size", "4"], 4)
    assert ep_plan.tp == 4 and ep_plan.ep == 4 and ep_plan.ring_problems == ()
    assert any(g.name == "moe_ep" and g.ranks == (0, 1, 2, 3) for g in ep_plan.groups)
    # TP+PP planning derives tp = size // pp consistently (no hardcoded --tp-size str(size)).
    pp_plan = stock_image.sglang_parallel_plan(["--pp-size", "2", "--ep-size", "2"], 4, positions=[0, 1, 3, 2])
    assert pp_plan.tp == 2 and pp_plan.pp == 2 and pp_plan.ep == 2 and pp_plan.ring_problems == ()
    pp_cmd = stock_image.rank_command(image(), sglang_facts(), ["--pp-size", "2", "--ep-size", "2"],
                                      rank=0, size=4, master="192.0.2.20")
    assert pp_cmd[pp_cmd.index("--tp-size") + 1] == "2"
    assert pp_cmd[pp_cmd.index("--pp-size") + 1] == "2"
    assert pp_cmd[pp_cmd.index("--ep-size") + 1] == "2"
    # Unordered [0, 1, 2, 3] exposes PP ring problems through parallel_groups.arc_problems.
    pp_bad = stock_image.sglang_parallel_plan(["--pp-size", "2"], 4, positions=[0, 1, 2, 3])
    assert len(pp_bad.ring_problems) == 2 and all("pp" in p for p in pp_bad.ring_problems)
    # Single authoritative refusal when --pp-size > 1 is passed to preflight (no contradictory EP error).
    pp_refusals = stock_image.preflight(image(), sglang_facts(), ["--pp-size", "2", "--ep-size", "4"], size=4)
    assert len(pp_refusals) == 1 and "pipeline parallelism 2" in pp_refusals[0]
    # Non-aliased MoE DP / attention CP groups are caught by parallel_groups.arc_problems.
    moe_dp_refusals = stock_image.preflight(image(), sglang_facts(), ["--moe-dp-size", "2"], size=4, ring_only=True)
    assert any("moe_dp" in p for p in moe_dp_refusals), moe_dp_refusals
    attn_cp_refusals = stock_image.preflight(image(), sglang_facts(), ["--attn-cp-size", "2"], size=4, ring_only=True)
    assert any("attn_cp" in p for p in attn_cp_refusals), attn_cp_refusals


def test_sircl_gid_index_is_configurable_with_documented_fallback(monkeypatch):
    monkeypatch.delenv("SIRCL_GID_INDEX", raising=False)
    assert stock_image.resolve_gid_index() == stock_image.DEFAULT_GID_INDEX == 3
    # Site row config overrides default
    assert stock_image.resolve_gid_index(row={"gid": 5}) == 5
    assert stock_image.resolve_gid_index(row={"gid_index": 7, "gid": 5}) == 7
    # Env override applies when neither explicit arg nor row supplies a GID
    monkeypatch.setenv("SIRCL_GID_INDEX", "6")
    assert stock_image.resolve_gid_index() == 6
    assert stock_image.resolve_gid_index(row={"gid": 4}) == 4
    # Explicit gid_index overrides both row and env
    assert stock_image.resolve_gid_index(gid_index=2, row={"gid": 4}) == 2
    assert stock_image.resolve_gid_index(gid=1, row={"gid": 4}) == 1
    with pytest.raises(stock_image.StockImageError, match="conflicting"):
        stock_image.resolve_gid_index(gid_index=2, gid=3)
    for bad in (-1, 256, True, "not-a-number"):
        with pytest.raises(stock_image.StockImageError, match="integer from 0 to 255"):
            stock_image.resolve_gid_index(gid_index=bad)
    # Propagates into rank_spec for both vLLM and SGLang
    _, _, routes, _ = libsircl.group(document("pair", 2), [0, 1])
    row = {"host": "spark0", "fabric_ip": "192.0.2.20", "interface": "enP7s7", "gid_index": 4}
    spec_from_row = stock_image.rank_spec(
        image(), sglang_facts(), [], name="sr-stock-gid", reference=SGLANG_REFERENCE,
        rank=0, row=row, master="192.0.2.20", size=2, routes=routes[0], host_library=LIBRARY,
        version="0.6.0", model_path="/srv/models/m", directory="/var/lib/sparkring/stock/sr-stock-gid",
    )
    assert spec_from_row.environment["SIRCL_GID_INDEX"] == "4"
    spec_explicit = stock_image.rank_spec(
        image(), sglang_facts(), [], name="sr-stock-gid", reference=SGLANG_REFERENCE,
        rank=0, row=row, master="192.0.2.20", size=2, routes=routes[0], host_library=LIBRARY,
        version="0.6.0", model_path="/srv/models/m", directory="/var/lib/sparkring/stock/sr-stock-gid",
        gid_index=1,
    )
    assert spec_explicit.environment["SIRCL_GID_INDEX"] == "1"


def test_generic_engine_preflight_binding_and_rank_spec_allow_arbitrary_nccl_containers():
    wheel = "/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2"
    generic_found = facts(**{"torch.nccl_libraries": [wheel]})
    generic_found["vllm"] = None
    generic_found["sglang"] = None
    user_cmd = ["python3", "-m", "exllamav3.server", "--model", "/model", "--tp", "2"]

    # Without explicit engine="generic", preflight still refuses images without vllm/sglang.
    assert any("no vllm or sglang" in p for p in stock_image.preflight(image(), generic_found, user_cmd))
    # With explicit engine="generic", preflight and binding pass cleanly without PyNccl requirements.
    assert stock_image.preflight(image(), generic_found, user_cmd, size=2, ring_only=True, engine="generic") == []
    env = stock_image.binding_environment(image(), "0.6.0", generic_found, engine="generic")
    assert env == {"LD_PRELOAD": TARGET, "LIBSIRCL_NCCL_API_VERSION": str(libsircl.NCCL_API_VERSION)}
    generic_bind = {"global_provider": TARGET, "torch_provider": TARGET, "torch_runtime_nccl_version": 22705,
                    "mapped": [TARGET]}
    assert stock_image.binding_problems(generic_bind, "0.6.0", generic_found, engine="generic") == []
    bad_mapped = stock_image.binding_problems({**generic_bind, "mapped": [TARGET, wheel]}, "0.6.0",
                                              generic_found, engine="generic")
    assert len(bad_mapped) == 1 and "not libsircl alone" in bad_mapped[0]

    _, _, routes, _ = libsircl.group(document("pair", 2), [0, 1])
    row = {"host": "spark0", "fabric_ip": "192.0.2.20", "interface": "enP7s7"}
    spec = stock_image.rank_spec(
        image(entrypoint=()), generic_found, user_cmd, name="sr-stock-generic", reference=REFERENCE,
        rank=0, row=row, master="192.0.2.20", size=2, routes=routes[0], host_library=LIBRARY,
        version="0.6.0", model_path=None, directory="/var/lib/sparkring/stock/sr-stock-generic",
        engine="generic",
    )
    assert list(spec.command) == user_cmd
    assert spec.labels["io.sparkring.engine"] == "generic"
    assert spec.environment["LD_PRELOAD"] == TARGET
    assert "VLLM_NCCL_SO_PATH" not in spec.environment and "SGLANG_NCCL_SO_PATH" not in spec.environment
    assert any(m.target == wheel and m.read_only for m in spec.mounts)
    assert not any(m.target == "/model" for m in spec.mounts)


def test_explicit_engine_disambiguates_image_with_both_vllm_and_sglang():
    both = facts()
    both["sglang"] = sglang_facts()["sglang"]
    assert any("both vllm and sglang" in p for p in stock_image.preflight(image(), both, []))
    assert stock_image.preflight(image(), both, ["--context-length", "32768"], size=2, engine="sglang") == []
    assert stock_image.preflight(image(), both, ["--served-model-name", "m"], size=2, engine="vllm") == []


def test_sglang_opt_in_sircl_moe_a2a_backend_preflight_and_specs():
    found = sglang_facts()
    # Default (no --moe-a2a-backend sircl) leaves stock SGLang specs untouched.
    stock_ranks, _ = specs("cycle", 4, [0, 1, 2, 3], found=found, arguments=["--ep-size", "4"])
    assert "SIRCL_EP_ALL2ALL" not in stock_ranks[0].environment
    assert "SIRCL_EP_LIB" not in stock_ranks[0].environment
    assert "LIBSIRCL_P2P_CHANNELS" not in stock_ranks[0].environment
    assert not any(m.target == stock_image.SGLANG_EP_ADAPTER_TARGET for m in stock_ranks[0].mounts)
    assert not any(m.target == stock_image.ep_library_target("0.6.0") for m in stock_ranks[0].mounts)

    # Valid opt-in --moe-a2a-backend sircl on 4-Spark and 8-Spark full rings passes preflight.
    assert stock_image.preflight(
        image(), found, ["--enable-ep-moe", "--ep-size", "4", "--moe-a2a-backend", "sircl"], size=4
    ) == []
    assert stock_image.preflight(
        image(), found, ["--ep-size", "4", "--moe-a2a-backend=sircl"], size=8, ring_only=False
    ) == []
    assert stock_image.preflight(
        image(), found, ["--ep-size", "8", "--moe-a2a-backend", "sircl"], size=8, ring_only=False
    ) == []
    assert stock_image.sglang_needs_p2p_channels(["--ep-size", "4", "--moe-a2a-backend", "sircl"]) is True
    assert stock_image.sglang_needs_p2p_channels(["--ep-size", "4", "--moe-a2a-backend", "none"]) is False

    # Refusals: ep < 3 (omitted or 2), ep > 8, and ep > 3 under --ring-only.
    no_ep = stock_image.preflight(image(), found, ["--moe-a2a-backend", "sircl"], size=4)
    assert any("--ep-size between 3 and 8" in p for p in no_ep), no_ep
    ep2 = stock_image.preflight(image(), found, ["--ep-size", "2", "--moe-a2a-backend", "sircl"], size=4)
    assert any("--ep-size between 3 and 8" in p for p in ep2), ep2
    ring_only = stock_image.preflight(
        image(), found, ["--ep-size", "4", "--moe-a2a-backend", "sircl"], size=4, ring_only=True
    )
    assert any("cannot run under --ring-only" in p for p in ring_only), ring_only

    # Spec wiring: sets LIBSIRCL_P2P_CHANNELS=on, SIRCL_EP_ALL2ALL=1, SIRCL_EP_LIB, PYTHONPATH
    # (bootstrap sitecustomize dir + adapter parent), mounts libsircl_ep.so and the Linux .deb
    # adapter path read-only, and rewrites CLI --moe-a2a-backend sircl -> none.
    assert stock_image.SGLANG_EP_ADAPTER_SOURCE == "/usr/lib/sparkring/integrations/sglang/libsircl_ep"
    assert stock_image.ep_adapter_source(env={}) == "/usr/lib/sparkring/integrations/sglang/libsircl_ep"
    assert stock_image.ep_adapter_source(
        env={stock_image.SGLANG_EP_ADAPTER_SOURCE_ENV: "/opt/custom/libsircl_ep"}
    ) == "/opt/custom/libsircl_ep"
    sircl_ranks, _ = specs(
        "cycle", 4, [0, 1, 2, 3], found=found,
        arguments=["--enable-ep-moe", "--ep-size", "4", "--moe-a2a-backend", "sircl"],
    )
    for spec in sircl_ranks:
        env = spec.environment
        assert env["LIBSIRCL_P2P_CHANNELS"] == "on"
        assert env["SIRCL_EP_ALL2ALL"] == "1"
        assert env["SIRCL_EP_LIB"] == stock_image.ep_library_target("0.6.0")
        assert env["PYTHONPATH"].split(":")[:2] == [
            stock_image.SGLANG_EP_BOOTSTRAP_PYTHONPATH,
            stock_image.SGLANG_EP_PYTHONPATH,
        ]
        mounts = {m.target: (m.source, m.read_only) for m in spec.mounts}
        assert mounts[stock_image.ep_library_target("0.6.0")] == (
            stock_image.ep_host_library_path(LIBRARY, "0.6.0"), True
        )
        assert mounts[stock_image.SGLANG_EP_ADAPTER_TARGET] == (
            "/usr/lib/sparkring/integrations/sglang/libsircl_ep", True
        )
        cmd = list(spec.command)
        assert cmd[cmd.index("--moe-a2a-backend") + 1] == "none"
        assert "sircl" not in cmd



