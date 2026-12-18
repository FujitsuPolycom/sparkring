"""SSH execution boundary for the profile installer; imported planning never calls it."""
from __future__ import annotations

import base64
import contextlib
import inspect
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import threading
import time

from runtime.common import distribution, installer
from scripts import deploy_engine


def _probe():
    import ipaddress
    import json
    import os
    import platform
    import re
    import shutil
    import subprocess
    from pathlib import Path

    def run(args):
        value = subprocess.run(args, capture_output=True, text=True, timeout=30)
        if value.returncode:
            raise ValueError("Failed prerequisite: " + " ".join(args) + ": " + value.stderr.strip())
        return value.stdout

    tools = {name: shutil.which(name) is not None for name in ("git", "python3", "docker", "nvidia-smi", "nvidia-ctk", "ip", "ibv_devinfo")}
    addresses = json.loads(run(["ip", "-j", "address"]))
    ipv4 = {row["ifname"]: [item["local"] for item in row.get("addr_info", []) if item["family"] == "inet"] for row in addresses}
    management = os.environ.get("SSH_CONNECTION", "").split()
    management_ip = management[2] if len(management) == 4 else ""
    rdma = []
    for path in sorted(Path("/sys/class/infiniband").glob("*")):
        port = path / "ports/1"
        try:
            # The function's netdev comes from its PCI device: GID index 3 is
            # empty on a port whose address left it.
            [netdev] = [entry.name for entry in (path / "device/net").iterdir()]
            try:
                gid = ipaddress.IPv6Address((port / "gids/3").read_text().strip())
                slot = (port / "gid_attrs/ndevs/3").read_text().strip(), (port / "gid_attrs/types/3").read_text().strip()
            except (OSError, ValueError):
                gid, slot = None, (None, None)
            mapped = gid.ipv4_mapped if gid is not None and slot[0] == netdev else None
            verbs = run(["ibv_devinfo", "-d", path.name, "-i", "1"])
            active_mtu = re.search(r"active_mtu:\s+(\d+)\s+\(\d+\)", verbs)
            if active_mtu is None:
                raise ValueError("RDMA active MTU is unavailable")
            rdma.append({"device": path.name, "netdev": netdev, "gid_ip": str(mapped) if mapped else None,
                         "type": slot[1],
                         "active": "ACTIVE" in (port / "state").read_text(), "ips": ipv4.get(netdev, []),
                         "rdma_mtu": int(active_mtu.group(1)),
                         "mtu": next(row["mtu"] for row in addresses if row["ifname"] == netdev)})
        except (OSError, ValueError, StopIteration):
            rdma.append({"device": path.name, "error": "Missing or invalid GID index 3/interface mapping"})
    primary = next((row for row in rdma if row["device"] == "rocep1s0f0" and "error" not in row), {})
    try:
        import yaml  # noqa: F401
        tools["PyYAML"] = True
    except ImportError:
        tools["PyYAML"] = False
    ids = run(["docker", "--context", "default", "ps", "--quiet"]).split()
    containers = json.loads(run(["docker", "--context", "default", "inspect", *ids])) if ids else []
    gpu_containers = [{"name": c["Name"].lstrip("/"), "pid": c["State"]["Pid"], "image": c["Image"],
                       "labels": c["Config"].get("Labels", {})} for c in containers if c["HostConfig"].get("DeviceRequests")]
    processes = []
    for text in run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]).splitlines():
        pid = int(text.strip())
        chain, current = [pid], pid
        for _ in range(256):
            if current <= 1:
                break
            try:
                current = int((Path("/proc") / str(current) / "stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                break
            chain.append(current)
        processes.append(chain)
    return {"platform": platform.system(), "architecture": platform.machine(), "tools": tools,
            "management_ip": management_ip, "interface": primary.get("netdev"),
            "fabric_ip": primary.get("ips", [None])[0] if len(primary.get("ips", [])) == 1 else None,
            "rdma": rdma, "ipv4": ipv4, "docker": run(["docker", "info", "--format", "{{.ServerVersion}}"]),
            "compose": run(["docker", "compose", "version", "--short"]),
            "gpu_containers": gpu_containers, "gpu_process_ancestors": processes,
            "gpu": run(["nvidia-smi", "-L"])}


PROBE = inspect.getsource(_probe) + "\nimport json\nprint(json.dumps(_probe()))\n"

SOURCE = r'''import hashlib,json,os,pathlib,shutil,subprocess,sys,tarfile
workspace,source,revision,identity,digest,mode=sys.argv[1:]
root=pathlib.Path(workspace)
target=pathlib.Path(source)
if not target.is_relative_to(root) or any(p.is_symlink() for p in (root,*root.parents,target,*target.parents)):
 raise SystemExit('Unsafe source/workspace path')
owner=root/'.installer-owner.json'
expected={'deployment':identity}
def verify_slim(tree,bundle_path,rev,msg):
 try:
  with tarfile.open(bundle_path,'r:gz') as ar:
   mf=ar.extractfile('distribution.json')
   if mf is None: raise ValueError('missing distribution.json')
   meta=mf.read()
  tree_resolved=tree.resolve()
  if (tree/'distribution.json').is_symlink() or (tree/'distribution.json').read_bytes()!=meta:
   raise ValueError('distribution.json differs')
  rec=json.loads(meta.decode('utf-8'))
  if rec.get('schema')!='sparkring-distribution/v1' or not rec.get('files') or rec.get('revision')!=rev:
   raise ValueError('revision mismatch')
  allowed=set(rec['files'])|{'distribution.json'}
  for rel,want in rec['files'].items():
   rp=pathlib.PurePosixPath(rel)
   fp=tree/rel
   if rp.is_absolute() or '..' in rp.parts or '\\' in rel or fp.is_symlink() or not fp.resolve().is_relative_to(tree_resolved):
    raise ValueError('bad file')
   with fp.open('rb') as st:
    if hashlib.file_digest(st,'sha256').hexdigest()!=want:
     raise ValueError('digest mismatch')
  mk=rec.get('relay_marker')
  if isinstance(mk,dict) and mk.get('path') and mk.get('sha256'):
   mp=tree/mk['path']
   mrp=pathlib.PurePosixPath(mk['path'])
   if mrp.is_absolute() or '..' in mrp.parts or '\\' in mk['path'] or mp.is_symlink() or not mp.is_file() or not mp.resolve().is_relative_to(tree_resolved):
    raise ValueError('bad marker')
   with mp.open('rb') as st:
    if hashlib.file_digest(st,'sha256').hexdigest()!=mk['sha256']:
     raise ValueError('marker digest mismatch')
   allowed.add(mk['path'])
  for cur,dirs,files in os.walk(tree_resolved,followlinks=False):
   cp=pathlib.Path(cur)
   for d in dirs:
    if (cp/d).is_symlink(): raise ValueError('symlink')
   if cp.name=='__pycache__':
    for fn in files:
     if (cp/fn).is_symlink() or not fn.endswith('.pyc'): raise ValueError('extra pycache')
    continue
   for fn in files:
    fp=cp/fn
    if fp.is_symlink() or fp.relative_to(tree_resolved).as_posix() not in allowed:
     raise ValueError('extra file')
 except (ValueError,OSError,KeyError,tarfile.TarError):
  raise SystemExit(msg)
bundle=root/'source.bundle'
if mode=='install':
 if not root.exists(): root.mkdir(mode=0o700)
 if owner.exists():
  if json.loads(owner.read_text())!=expected: raise SystemExit('Workspace belongs to another deployment')
 else:
  if any(root.iterdir()): raise SystemExit('Workspace is not empty; choose a dedicated deployment name/path')
  with owner.open('x') as f: json.dump(expected,f)
  owner.chmod(0o600)
 data=sys.stdin.buffer.read()
 if hashlib.sha256(data).hexdigest()!=digest: raise SystemExit('Source bundle checksum differs')
 if bundle.exists():
  if hashlib.sha256(bundle.read_bytes()).hexdigest()!=digest: raise SystemExit('Existing bundle differs')
 else:
  with bundle.open('xb') as f: f.write(data)
  bundle.chmod(0o600)
 if not target.exists():
  if data[:2]==b'\x1f\x8b':
   staging=root/('.extract.'+str(os.getpid()))
   if staging.exists(): shutil.rmtree(staging)
   staging.mkdir(mode=0o700)
   try:
    with tarfile.open(bundle,'r:gz') as ar:
     members=ar.getmembers()
     for m in members:
      rp=pathlib.PurePosixPath(m.name)
      if rp.is_absolute() or '..' in rp.parts or '\\' in m.name or (not m.isfile() and not m.isdir()):
       raise ValueError('unsafe member')
     ar.extractall(staging,members=members,filter='data')
    verify_slim(staging,bundle,revision,'Host source changed; restore the exact checkout before proceeding')
    staging.rename(target)
   except BaseException:
    if staging.exists(): shutil.rmtree(staging)
    raise
  else:
   subprocess.run(['git','clone','--quiet',str(bundle),str(target)],check=True)
if json.loads(owner.read_text())!=expected: raise SystemExit('Workspace owner differs')
if (target/'.git').exists():
 actual=subprocess.check_output(['git','-C',str(target),'rev-parse','HEAD'],text=True).strip()
 dirty=subprocess.check_output(['git','-C',str(target),'status','--porcelain','--untracked-files=all'],text=True).strip()
 if actual!=revision or dirty: raise SystemExit('Host source changed; restore the exact checkout before proceeding')
elif (target/'distribution.json').is_file() and bundle.is_file():
 with bundle.open('rb') as st:
  if hashlib.file_digest(st,'sha256').hexdigest()!=digest: raise SystemExit('Host source changed; restore the exact checkout before proceeding')
 verify_slim(target,bundle,revision,'Host source changed; restore the exact checkout before proceeding')
else:
 raise SystemExit('Host source changed; restore the exact checkout before proceeding')
print('ok')
'''

# The rank-operation program. Its umask is 0022, so the files it copies into a
# checkpoint directory get mode 0644 whatever the umask of the SSH session.
HOST = r'''import base64,hashlib,json,os,pathlib,subprocess,sys,tarfile
os.umask(0o022)
root=pathlib.Path(sys.argv[1])
lock=json.loads(base64.b64decode(sys.argv[2]))
if (root/'.git').exists():
 actual=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
 dirty=subprocess.check_output(['git','-C',str(root),'status','--porcelain','--untracked-files=all'],text=True).strip()
 if actual!=lock['source_revision'] or dirty: raise SystemExit('Host source differs from the deployment lock')
elif (root/'distribution.json').is_file():
 try:
  bundle=root.parent/'source.bundle'
  if not bundle.is_file(): raise ValueError('missing bundle')
  with bundle.open('rb') as st:
   if hashlib.file_digest(st,'sha256').hexdigest()!=lock['bundle_sha256']: raise ValueError('bundle digest')
  with tarfile.open(bundle,'r:gz') as ar:
   mf=ar.extractfile('distribution.json')
   if mf is None: raise ValueError('missing distribution.json')
   meta=mf.read()
  rr=root.resolve()
  if (root/'distribution.json').is_symlink() or (root/'distribution.json').read_bytes()!=meta:
   raise ValueError('distribution.json differs')
  rec=json.loads(meta.decode('utf-8'))
  if rec.get('schema')!='sparkring-distribution/v1' or not rec.get('files') or rec.get('revision')!=lock['source_revision']:
   raise ValueError('revision mismatch')
  allowed=set(rec['files'])|{'distribution.json'}
  for rel,want in rec['files'].items():
   rp=pathlib.PurePosixPath(rel)
   fp=root/rel
   if rp.is_absolute() or '..' in rp.parts or '\\' in rel or fp.is_symlink() or not fp.resolve().is_relative_to(rr):
    raise ValueError('bad file')
   with fp.open('rb') as st:
    if hashlib.file_digest(st,'sha256').hexdigest()!=want: raise ValueError('digest mismatch')
  mk=rec.get('relay_marker')
  if isinstance(mk,dict) and mk.get('path') and mk.get('sha256'):
   mp=root/mk['path']
   mrp=pathlib.PurePosixPath(mk['path'])
   if mrp.is_absolute() or '..' in mrp.parts or '\\' in mk['path'] or mp.is_symlink() or not mp.is_file() or not mp.resolve().is_relative_to(rr):
    raise ValueError('bad marker')
   with mp.open('rb') as st:
    if hashlib.file_digest(st,'sha256').hexdigest()!=mk['sha256']: raise ValueError('marker digest mismatch')
   allowed.add(mk['path'])
  for cur,dirs,files in os.walk(rr,followlinks=False):
   cp=pathlib.Path(cur)
   for d in dirs:
    if (cp/d).is_symlink(): raise ValueError('symlink')
   if cp.name=='__pycache__':
    for fn in files:
     if (cp/fn).is_symlink() or not fn.endswith('.pyc'): raise ValueError('extra pycache')
    continue
   for fn in files:
    fp=cp/fn
    if fp.is_symlink() or fp.relative_to(rr).as_posix() not in allowed: raise ValueError('extra file')
 except (ValueError,OSError,KeyError,tarfile.TarError):
  raise SystemExit('Host source differs from the deployment lock')
else:
 raise SystemExit('Host source differs from the deployment lock')
sys.path.insert(0,str(root))
from scripts.installer_host import perform
print(json.dumps(perform(sys.argv[3],lock,int(sys.argv[4]))))
'''

STATUS = r'''import json,subprocess,sys,time
name,image,key,value,rank=sys.argv[1:]
def run(args): return subprocess.check_output(['docker','--context','default',*args],text=True)
names=run(['container','ls','--all','--format','{{.Names}}']).splitlines()
result={'schema':'sparkring-unverified-container-observation/v1','source':'docker-name-lookup',
        'observed_at':time.time(),'spec_verified':False,'rank':int(rank),'name':name,'present':name in names,'running':False}
if name in names:
 info=json.loads(run(['inspect',name]))[0]
 result.update(running=info['State'].get('Running',False),health=info['State'].get('Health',{}).get('Status'),
               image_matches=info['Image']==image,ownership_label_matches=info['Config'].get('Labels',{}).get(key)==value)
print(json.dumps(result))
'''


# Printed once when rank 0's readiness wait starts.
READINESS_INTRO = ("The model is loading: weights, then kernel compilation and tuning, then CUDA graph capture. "
                   "A first start on new Sparks can take 10-30 minutes.")
# The newest lines of the model container's log that each readiness report reads.
LOG_TAIL = 200
# Log silence after which a readiness report says that the log is quiet.
QUIET_SECONDS = 300
# Reads the model container's log with both output streams. Arguments: line count, container name.
LOG_COMMAND = 'exec docker --context default logs --timestamps --tail "$1" "$2" 2>&1'
# Startup phases, recognized by phrases of vLLM's and its kernel libraries' log:
# (pattern, text, position in vLLM's startup order). The newest line that matches
# any phrase names the phase; within a line the first matching phrase wins. A
# pattern's groups fill its text. The phrases are words of log messages, not
# configuration keys such as compilation_config or cudagraph_capture_sizes, which
# the engine prints once at start. The KV-cache phrases are those vLLM prints
# while it measures memory and allocates the cache; other lines that mention the
# KV cache, such as "Using fp8 data type to store kv cache" or a backend's block
# size, appear before the weights load.
MODEL_PHASES = (
    (re.compile(r"Loading safetensors checkpoint shards:.*?(\d+)/(\d+)"), "loading weights (shard {0}/{1})", 0),
    (re.compile(r"Loading weights took|Model loading took"), "weights loaded", 1),
    (re.compile(r"Loading safetensors|Loading weights|Starting to load model", re.I), "loading weights", 0),
    (re.compile(r"Capturing CUDA graphs?\b.*?\b(\d+)/(\d+)\b"), "capturing CUDA graphs ({0}/{1})", 5),
    (re.compile(r"capturing cuda ?graphs?\b|cudagraph capturing", re.I), "capturing CUDA graphs", 5),
    (re.compile(r"Graph capturing finished|init engine .*took|warming up|warmup model", re.I), "warming up", 6),
    (re.compile(r"autotuning|autotuner|\btuning\b", re.I), "tuning kernels", 4),
    (re.compile(r"torch\.compile\b|\bcompiling\b|compiled graph|Dynamo bytecode|\bJIT\b", re.I),
     "compiling kernels", 2),
    (re.compile(r"GPU KV cache size|Available KV cache memory|# GPU blocks|Memory profiling takes"),
     "setting up the KV cache", 3),
    (re.compile(r"Starting vLLM API server|Application startup|Uvicorn running", re.I), "starting the API server", 7),
)
# From CUDA graph capture on, the phase shown never moves back: kernels that
# compile or tune for one capture size belong to the capture. Earlier phases
# follow the newest line, so one early match of a later phrase cannot hold the
# report there.
HOLD_FROM = 5


def newest_phase(lines):
    """``(position, text)`` of the startup phase that the newest matching log line names, or None.

    ``lines`` are log lines, oldest first. A progress bar's line holds every
    redraw separated by carriage returns; its last redraw counts.
    """
    for line in reversed(lines):
        text = line.rstrip("\r").rsplit("\r", 1)[-1]
        for pattern, label, position in MODEL_PHASES:
            match = pattern.search(text)
            if match:
                return position, label.format(*match.groups())
    return None


def model_phase(lines):
    """The text of ``newest_phase(lines)``, or None."""
    found = newest_phase(lines)
    return found[1] if found else None


class ModelLog:
    """The readiness report: the model's startup phase and how long its log has been quiet.

    ``read()`` returns the newest log lines with Docker's timestamps. The log
    counts as quiet while its newest line stays the same; after
    ``QUIET_SECONDS`` the report says so. Once a phase at ``HOLD_FROM`` or
    later was reported, an earlier one is not. A failed read gives no report.
    """

    def __init__(self, read, *, clock=time.monotonic):
        self.read, self.clock = read, clock
        self.newest, self.since = None, clock()
        self.held = None

    def phase(self, texts):
        found = newest_phase(texts)
        if self.held is not None and (found is None or found[0] < self.held[0]):
            return self.held[1]
        if found is not None and found[0] >= HOLD_FROM:
            self.held = found
        return found[1] if found else None

    def __call__(self, elapsed=None):
        # Only newlines end a log line; carriage returns stay inside it.
        lines = [line for line in self.read().split("\n") if line.strip()]
        now = self.clock()
        if not lines or lines[-1] != self.newest:
            self.newest, self.since = (lines[-1] if lines else None), now
        texts = [line.split(" ", 1)[1] if " " in line else line for line in lines]
        parts = [part for part in [self.phase(texts)] if part]
        quiet = now - self.since
        if quiet >= QUIET_SECONDS:
            parts.append(f"no new model log output for {int(quiet // 60)} min")
        return {"detail": ", ".join(parts) or None, "log_quiet_s": int(quiet)}


# While rank 0 waits for API readiness, Node A checks each worker rank's model
# container this often (seconds). A worker whose container stops leaves rank
# 0's model waiting in its collectives until they time out (about 11 minutes,
# measured on two Sparks); the check ends the start within about one interval.
WORKER_CHECK_INTERVAL = 5
# Seconds one worker check may take; a slower check counts as no answer.
WORKER_CHECK_TIMEOUT = 60
# Lines of a stopped worker's model log that the failure message carries.
WORKER_LOG_LINES = 5
# The host's definite answer that a rank's model container does not run
# (installer_host, operation "running"): Docker reports the container stopped,
# with its exit code, or has no such container. Any other failure of the check,
# such as an SSH error, a timeout or a Docker error, is no answer.
NOT_RUNNING = re.compile(r"Rank is not running \((?:exit code (?P<code>-?\d+)|no container)\)")
# Seconds between checks of a cancellable SSH operation's cancel event.
CANCEL_POLL = 0.5


class Cancelled(RuntimeError):
    """An SSH operation ended because its caller stopped waiting for the result."""


def ssh(target, argv, *, data=None, timeout=7200, cancel=None):
    """Run ``argv`` on ``target`` over SSH and return its stdout; a failure raises RuntimeError.

    ``cancel``, a ``threading.Event``, ends the wait once set: the local SSH
    client is killed and ``Cancelled`` raised. A remote command without a
    terminal receives no signal when its client goes away and runs to its own
    end, so cancel only read-only waits.
    """
    installer.host(target)
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "--", target, shlex.join(argv)]
    if cancel is None:
        result = subprocess.run(command, input=data, capture_output=True, timeout=timeout)
    else:
        result = cancellable(command, data=data, timeout=timeout, cancel=cancel)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-4000:] or "Remote operation failed")
    return result.stdout.decode()


def cancellable(command, *, data=None, timeout, cancel):
    """``subprocess.run(command, input=data, capture_output=True, timeout=timeout)`` that ``cancel`` ends early.

    Once ``cancel`` is set the process is killed and ``Cancelled`` raised; it
    is checked every ``CANCEL_POLL`` seconds. Any exception, Ctrl-C included,
    kills the process as ``subprocess.run`` does.
    """
    deadline = time.monotonic() + timeout
    with subprocess.Popen(command, stdin=subprocess.PIPE if data is not None else None,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        try:
            while not cancel.is_set() and time.monotonic() < deadline:
                try:
                    stdout, stderr = process.communicate(data, timeout=CANCEL_POLL)
                    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
                except subprocess.TimeoutExpired:
                    data = None  # communicate() accepts input only on its first call.
        except BaseException:
            process.kill()
            raise
        process.kill()
    # Leaving the block waited for the killed process.
    if cancel.is_set():
        raise Cancelled("The caller stopped waiting for the remote operation")
    raise subprocess.TimeoutExpired(command, timeout)


def discover(target):
    facts = json.loads(ssh(target, ["python3", "-I", "-B", "-c", PROBE], timeout=120))
    return {"host": target, "management_ip": facts["management_ip"], "fabric_ip": facts["fabric_ip"], "interface": facts["interface"]}


def fabric_matches(facts, row):
    """Whether the rank's first RDMA device has the row's socket interface as its netdev, holding only the row's host IP.

    A pair's rank and the lower rank of a ring half use port 0's primary
    function (``rocep1s0f0``); the higher rank of a ring half uses port 1's
    (``rocep1s0f1``), which faces its partner.
    """
    device = next((entry for entry in facts["rdma"] if entry.get("device") == row["hcas"][0] and "error" not in entry),
                  {})
    return device.get("netdev") == row["interface"] and device.get("ips") == [row["host_ip"]]


def check_facts(facts, row):
    if facts["platform"] != "Linux" or facts["architecture"] not in ("aarch64", "arm64"):
        raise ValueError("Serving hosts must be Linux ARM64 GB10 machines")
    if len(facts["gpu"].strip().splitlines()) != 1 or "GB10" not in facts["gpu"]:
        raise ValueError("Each rank must expose one GB10 GPU")
    missing = [name for name, found in facts["tools"].items() if not found]
    if missing:
        raise ValueError("Missing host tools: " + ", ".join(missing))
    if facts["management_ip"] != row["management_ip"]:
        raise ValueError("Discovered management/fabric mapping differs from the saved site; inspect before reinitializing")
    if "fabric" in row:
        # TP4 bootstraps over the admitted mesh's management address. Its RDMA
        # endpoints are checked independently below and by qwen_mesh admission.
        matching = [name for name, values in facts.get("ipv4", {}).items() if row["host_ip"] in values]
        if matching != [row["interface"]] or row["interface"] in {d.get("netdev") for d in facts["rdma"]}:
            raise ValueError("TP4 bootstrap address must identify its independent management interface")
    elif not fabric_matches(facts, row):
        raise ValueError("Discovered management/fabric mapping differs from the saved site; inspect before reinitializing")
    devices = {entry["device"]: entry for entry in facts["rdma"]}
    for name in row["hcas"]:
        item = devices.get(name, {})
        # RoCE GID index 3 is not required here: an address that left it when
        # the cabled Spark restarted is re-added before the model starts, and
        # the ring or GID check then verifies index 3.
        if (not item.get("active") or item.get("mtu", 0) < 9000 or item.get("rdma_mtu") != 4096
                or len(item.get("ips", [])) != 1 or row["management_ip"] in item.get("ips", [])):
            raise ValueError(name + ": prepare the expected link, MTU and IPv4 address before deployment")


def check_workloads(facts, lock, number, *, managed_prepared=False):
    containers, processes = facts["gpu_containers"], facts["gpu_process_ancestors"]
    if not containers and not processes:
        return
    expected = (lock["site"]["name"] if lock["backend"].startswith("glm-") else "sr-" + lock["site"]["name"]) + f"-r{number}"
    if len(containers) == 1:
        entry = containers[0]
        identity = (entry["labels"].get("io.sparkring.deployment") == lock["id"] if lock["backend"] == "compose"
                    else managed_prepared and entry["labels"].get("io.sparkring.container-spec") == "glm-tp4/v1")
        if (entry["name"] == expected and entry["image"] == lock["selection"]["image_id"] and identity
                and all(entry["pid"] in chain for chain in processes)):
            return
    raise ValueError("Another GPU workload is running. Stop only the intended workload in the approved test window, then rerun up; no assets were downloaded")


def elevation(row, operation):
    """``["sudo", "-n"]`` when ``operation`` on ``row``'s Spark must be raised to root, else ``[]``.

    Rank operations run as root: they write root-only receipts and SparkRing's
    checkpoint directories, and they add hard links to other accounts' files,
    which ``fs.protected_hardlinks`` reserves for root. Every operation uses
    ``sudo -n`` unless the row's SSH target names the root user (``root@...``);
    an SSH alias may log in as any account, so it is raised too.
    ``install_workflow.check_access`` confirms noninteractive sudo on every
    Spark first. Four-Spark launch and mesh operations always use it.
    """
    user, separator, _ = row["host"].partition("@")
    if not separator or user != "root":
        return ["sudo", "-n"]
    if "fabric" in row and (operation in ("preflight", "create", "start", "ring-stop", "ring-stopped", "ring-serve",
                                          "ring-check")
                            or operation.startswith("mesh-")):
        return ["sudo", "-n"]
    return []


class Runner:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.lock = installer.load(self.directory)
        revision = distribution.identity(installer.ROOT)
        if revision != self.lock["source_revision"]:
            raise ValueError("Use the clean controller checkout recorded in deployment.lock.json; the source bundle preserves it")

    def remote(self, number, operation, *, data=None, **options):
        """Run rank ``number``'s host operation and return its JSON result; ``options`` go to ``ssh``."""
        row = self.lock["site"]["ranks"][number]
        payload = base64.b64encode(json.dumps(self.lock).encode()).decode()
        return json.loads(ssh(row["host"], elevation(row, operation) + ["python3", "-I", "-B", "-c", HOST,
                          row["repository"], payload, operation, str(number)], data=data, **options))

    def model_log(self, number, lines=LOG_TAIL):
        """The newest ``lines`` lines of rank ``number``'s model container log, with Docker's timestamps."""
        row = self.lock["site"]["ranks"][number]
        name = installer.specifications(self.lock, only_rank=number)[0].name
        return ssh(row["host"], elevation(row, "logs") + ["sh", "-c", LOG_COMMAND, "sh", str(lines), name],
                   timeout=20)

    def worker_stopped(self, number):
        """The ``NOT_RUNNING`` match when rank ``number``'s model container has stopped, else None.

        Uses the ``running`` operation that verifies a started worker. None
        means the container runs or the check gave no definite answer.
        """
        try:
            self.remote(number, "running", timeout=WORKER_CHECK_TIMEOUT)
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as error:
            return NOT_RUNNING.search(str(error))
        return None

    def stopped_worker_message(self, number, code):
        """The failure text for worker rank ``number`` whose container stopped with exit ``code`` (None: removed).

        The last ``WORKER_LOG_LINES`` lines of the container's log precede the
        sentence when they can be read. Progress prints only the last line, so
        the sentence comes last; the full text goes to the details log and the
        operation receipt.
        """
        host = self.lock["site"]["ranks"][number]["host"]
        event = (f"stopped while rank 0 was loading (exit code {code})" if code is not None
                 else "was removed while rank 0 was loading")
        try:
            log = self.model_log(number, WORKER_LOG_LINES)
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError):
            log = ""
        # Docker's timestamp precedes each line; a progress bar's last redraw counts.
        tail = [line.split(" ", 1)[-1].rstrip("\r").rsplit("\r", 1)[-1][:500]
                for line in log.split("\n") if line.strip()]
        lines = [f"Last lines of rank {number}'s model log:", *("  " + line for line in tail)] if tail else []
        return "\n".join([*lines, f"Rank {number}'s model container on {host} {event}"])

    def await_api(self):
        """Rank 0's readiness wait, which fails as soon as a worker rank's model container stops.

        Rank 0's own wait (installer_host, operation ``ready``) sees only rank
        0's container. Meanwhile each worker's container is checked every
        ``WORKER_CHECK_INTERVAL`` seconds, each worker in its own thread so a
        slow check delays no other. Only ``NOT_RUNNING`` counts as stopped; a
        check without a definite answer is repeated at the next interval. A
        stopped worker cancels rank 0's wait, whose read-only remote loop then
        ends on its own when rank 0's container stops or becomes healthy. Rank
        0's container keeps running until the deployment is stopped or its
        model gives up on the missing worker.
        """
        cancel = threading.Event()
        stopped = []
        guard = threading.Lock()

        def watch(number):
            while not cancel.wait(WORKER_CHECK_INTERVAL):
                found = self.worker_stopped(number)
                if found is not None:
                    with guard:
                        if not cancel.is_set():
                            stopped.append((number, found["code"]))
                            cancel.set()
                    return

        for row in self.lock["site"]["ranks"][1:]:
            threading.Thread(target=watch, args=(row["rank"],), daemon=True).start()
        try:
            return self.remote(0, "ready", cancel=cancel)
        except Cancelled:
            [(number, code)] = stopped
            raise ValueError(self.stopped_worker_message(number, code)) from None
        finally:
            with guard:
                cancel.set()

    def native_mesh(self, operation):
        from scripts.deploy_stage import prepare_secrets
        directory = self.directory / "native-mesh"
        record = directory / "installation.json"
        if operation == "mesh-installed":
            if not record.exists():
                raise ValueError("Native mesh installation is incomplete")
            for number in range(4):
                self.remote(number, "mesh-installed-local")
            return {"ok": True}
        containers = [self.remote(rank, "container-record") for rank in range(4)]
        if record.exists():
            if [c["Id"] for c in containers] == installer.read(record).get("container_ids"):
                return self.native_mesh("mesh-installed")
            # The containers were created again, for example after docker
            # container prune. The installed units start and gate container
            # IDs, so they are installed again for the new containers.
            record.rename(record.with_name(f"installation-{time.time_ns()}.json"))
        epoch = prepare_secrets(directory)
        payload = json.dumps({"epoch": epoch, "key": base64.b64encode((directory / "health.key").read_bytes()).decode(),
                              "containers": containers}).encode()
        # Every rank checks first, so a refused takeover changes no rank.
        for rank in range(4):
            self.remote(rank, "mesh-install-check-local", data=payload)
        for rank in range(4):
            self.remote(rank, "mesh-install-local", data=payload)
        installer.write(record, {"deployment": self.lock["id"], "container_ids": [c["Id"] for c in containers]})
        return {"ok": True}

    def managed(self, operation):
        from scripts import deploy_runtime, deploy_stage, deploy_suite
        lock, directory = self.lock, self.directory / "managed"
        directory.mkdir(mode=0o700, exist_ok=True)
        prepared_path = directory / "runtime/prepared.json"
        if operation in ("managed-prepare", "managed-prepared"):
            if prepared_path.exists():
                deploy_suite.check_network(installer.read(prepared_path))
                self.bind_existing_glm(prepared_path, verify=operation == "managed-prepared")
                return {"ok": True}
            if operation == "managed-prepared":
                raise ValueError("Managed staging is incomplete; inspect its stage receipt")
            receipt = self.remote(0, "receipt")
            from runtime.common import glm_native_candidate
            glm_native_candidate.validate_receipt(receipt)
            image_path = directory / "image.json"
            if not image_path.exists():
                installer.write(image_path, receipt)
            rows = lock["site"]["ranks"]
            inventory = deploy_suite.discover([r["host"] + "=" + r["management_ip"] for r in rows], lock["site"]["controller_address"])
            spec = deploy_suite.create_spec(inventory, lock["site"]["name"], installer.managed_workspace(lock["site"]["name"]),
                                            "198.18.0.0/21", image_path, reuse_existing_image=True,
                                            existing_model_roots=[r["model"] for r in rows],
                                            runtime_profile="tp4-dcp1-sparkcache" if lock["selection"]["sparkcache"] else "tp4-dcp1",
                                            target_model_variant=lock["selection"]["target_variant"], preserve_existing_network=True)
            if lock["backend"] == "glm-existing-mesh":
                spec["site"]["management_addresses"] = [row["host_ip"] for row in rows]
                for rank, row in enumerate(rows):
                    spec["fabric"]["ranks"][rank]["management_netdev"] = row["interface"]
            prep = {"schema": "sparkring-deploy-preparation/v1", "spec": spec,
                    "network_plan": deploy_suite.plan_network(spec, inventory["hosts"]),
                    "model_started": False, "lifecycle_capabilities": deploy_suite.lifecycle_capabilities()}
            verified = deploy_suite.check_network(prep)
            deploy_stage.stage(verified, directory / "runtime")
            self.bind_existing_glm(prepared_path)
            return {"ok": True}
        mapping = {"managed-created": "create", "managed-installed": "install", "managed-up-check": "up",
                   "managed-native-checked": "native-check", "managed-running": "start", "managed-stopped": "stop"}
        action = mapping.get(operation, operation.removeprefix("managed-"))
        preparation = installer.read(prepared_path)
        plan = deploy_runtime.build_runtime_plan(preparation, action, container_backend="compose" if action == "create" else "docker")
        generation = installer.read(self.directory / "state.json")["generation"]
        # Retain one initialization receipt; subsequent sessions recheck rather
        # than recreate containers or install over existing managed services.
        key = "initial" if action in ("create", "install", "up", "native-check") else str(generation)
        path = directory / f"{key}-{action}.json"
        deploy_engine.execute_plan(plan, path, plan["sha256"], resume=path.exists(),
                                   allow_model_actions=True, allow_hardware_tests=True)
        return {"ok": True}

    def bind_existing_glm(self, prepared_path, *, verify=False):
        if self.lock["backend"] != "glm-existing-mesh":
            return
        digest = deploy_engine.plan_digest(installer.read(prepared_path))
        for rank in range(4):
            self.remote(rank, "existing-glm-bound" if verify else "existing-glm-bind",
                        data=json.dumps({"preparation_sha256": digest}).encode())

    def __call__(self, target, argv, timeout):
        from runtime.host import progress
        labels = {"prerequisites": "Check host and GPU availability", "prepare-prerequisites": "Check host before preparing assets", "source": "Copy installer source",
                  "source-check": "Verify installer source", "image": "Prepare pinned image", "image-check": "Verify image",
                  "model": "Prepare checkpoint and verify all shards", "model-check": "Verify checkpoint receipt",
                  "derive": "Derive checkpoint and verify all files", "derive-check": "Verify derived checkpoint receipt",
                  "preflight": "Check model and fabric", "create": "Create stopped model container", "created": "Verify model container",
                  "start": "Start model", "running": "Check model process", "ready": "Wait for API readiness",
                  "smoke": "Test a short model response", "model-settled": "Confirm checkpoint unchanged during loading",
                  "mesh-prepare": "Prepare native fabric helper",
                  "mesh-install": "Install supervised native fabric", "mesh-up": "Start native fabric",
                  "ring-stop": "Stop the ring mesh where it must restart",
                  "ring-stopped": "Check that only a healthy ring mesh runs",
                  "ring-serve": "Start and check the ring mesh", "ring-check": "Check the ring mesh",
                  "gid-serve": "Restore fabric addresses in RoCE GID index 3", "gid-check": "Check RoCE GID index 3",
                  "ring-park": "Stop and disable the four-Spark mesh",
                  "ring-parked": "Check that no four-Spark mesh runs",
                  "mesh-gate": "Verify all four fabric ranks", "stop": "Stop model", "stopped": "Confirm model stopped"}
        operation = argv[1] if len(argv) > 1 else "operation"
        rank = argv[2] if len(argv) > 2 else "?"
        report = None
        if operation == "ready" and rank == "0" and self.lock.get("backend") == "compose":
            progress.say(READINESS_INTRO)
            report = ModelLog(lambda: self.model_log(0))
        with progress.step(f"Node {rank}: {labels.get(operation, operation.replace('-', ' '))}", phase=operation,
                           report=report) as outcome:
            result = self._call(target, argv, timeout)
            if result["returncode"]:
                outcome["failed"] = True
                progress.failure(result["stderr"])
            return result

    def _call(self, target, argv, timeout):
        try:
            if len(argv) != 3 or argv[0] != "installer":
                raise ValueError("Installer runner refuses arbitrary commands")
            operation, number = argv[1], int(argv[2])
            row = self.lock["site"]["ranks"][number]
            if target != row["host"]:
                raise ValueError("Plan host differs from its locked rank")
            if operation in ("prerequisites", "prepare-prerequisites"):
                facts = json.loads(ssh(target, ["python3", "-I", "-B", "-c", PROBE], timeout=120))
                check_facts(facts, row)
                if operation == "prerequisites":
                    check_workloads(facts, self.lock, number,
                                    managed_prepared=(self.directory / "managed/runtime/prepared.json").is_file())
                result = {"ok": True}
            elif operation in ("source", "source-check"):
                # The workspace is created by, and later read by, rank operations
                # that run as root, so the source step runs as root too.
                ssh(target, elevation(row, operation) + ["python3", "-I", "-B", "-c", SOURCE, self.lock["site"]["workspace"],
                             row["repository"], self.lock["source_revision"], self.lock["id"],
                             self.lock["bundle_sha256"], "install" if operation == "source" else "check"],
                    data=(self.directory / "source.bundle").read_bytes() if operation == "source" else None)
                result = {"ok": True}
            elif operation.startswith("managed-"):
                with contextlib.redirect_stdout(sys.stderr):
                    result = self.managed(operation)
            elif operation in ("mesh-install", "mesh-installed"):
                with contextlib.redirect_stdout(sys.stderr):
                    result = self.native_mesh(operation)
            elif operation == "status":
                managed = self.lock["backend"] == "glm-managed"
                # The staged source lies in the root-only workspace.
                staged = ssh(target, elevation(row, operation) + ["python3", "-I", "-c", "from pathlib import Path; import sys; print(Path(sys.argv[1]).is_dir())", row["repository"]]).strip() == "True"
                if not managed and staged:
                    result = self.remote(number, "status")
                    return {"returncode": 0, "stdout": json.dumps(result), "stderr": "", "uncertain": False}
                name = ("" if managed else "sr-") + self.lock["site"]["name"] + f"-r{number}"
                key = "io.sparkring.container-spec" if managed else "io.sparkring.deployment"
                value = "glm-tp4/v1" if managed else self.lock["id"]
                result = json.loads(ssh(target, ["python3", "-I", "-B", "-c", STATUS, name,
                                                self.lock["selection"]["image_id"], key, value, str(number)], timeout=120))
            elif operation == "ready" and number == 0 and self.lock["backend"] == "compose":
                result = self.await_api()
            else:
                result = self.remote(number, operation)
            return {"returncode": 0, "stdout": "ok" if result.get("ok") is True else json.dumps(result),
                    "stderr": "", "uncertain": False}
        except subprocess.TimeoutExpired:
            return {"returncode": 124, "stdout": "", "stderr": "Remote operation timed out; inspect host state before recovery", "uncertain": True}
        except (ValueError, RuntimeError, OSError, KeyError, subprocess.SubprocessError) as error:
            return {"returncode": 1, "stdout": "", "stderr": str(error), "uncertain": False}
