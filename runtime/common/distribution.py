"""Source identity for both a clean checkout and an installed Debian payload."""
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile

GZIP_MAGIC = b"\x1f\x8b"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def is_slim_archive(path):
    with Path(path).open("rb") as stream:
        return stream.read(2) == GZIP_MAGIC


def installed(root, *, verify=True):
    root = Path(root).resolve()
    path = root / "distribution.json"
    if not path.exists():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("schema") != "sparkring-distribution/v1" or not record.get("files"):
        raise ValueError("Invalid installed SparkRing distribution")
    if verify:
        for name, expected in record["files"].items():
            relative = PurePosixPath(name)
            target = root / name
            if (relative.is_absolute() or ".." in relative.parts or "\\" in name
                    or target.is_symlink() or not target.resolve().is_relative_to(root)
                    or digest(target) != expected):
                raise ValueError("Installed SparkRing file differs: " + name)
        expected_bundle = record.get("bundle_sha256")
        if expected_bundle is not None:
            if digest(root / "source.bundle") != expected_bundle:
                raise ValueError("Installed source bundle differs")
        elif (root / "source.bundle").exists():
            raise ValueError("Installed source bundle is unrecorded")
    return record


def verify_slim_tree(root, expected_revision):
    """Verify an extracted slim distribution tree against ``distribution.json``."""
    root = Path(root).resolve()
    record = installed(root, verify=True)
    if record is None or record.get("revision") != expected_revision:
        raise ValueError("Installed SparkRing tree revision mismatch")
    allowed = set(record["files"]) | {"distribution.json"}
    marker = record.get("relay_marker")
    if isinstance(marker, dict) and marker.get("path") and marker.get("sha256"):
        rel = marker["path"]
        relative = PurePosixPath(rel)
        target = root / rel
        if (relative.is_absolute() or ".." in relative.parts or "\\" in rel
                or target.is_symlink() or not target.is_file()
                or not target.resolve().is_relative_to(root)
                or digest(target) != marker["sha256"]):
            raise ValueError("Installed SparkRing relay marker differs: " + rel)
        allowed.add(rel)
    for current, dirnames, filenames in os.walk(root, followlinks=False):
        current_path = Path(current)
        for dirname in list(dirnames):
            entry = current_path / dirname
            if entry.is_symlink():
                raise ValueError("Installed SparkRing tree contains a symlink: " + entry.relative_to(root).as_posix())
        if current_path.name == "__pycache__":
            for filename in filenames:
                entry = current_path / filename
                if entry.is_symlink() or not filename.endswith(".pyc"):
                    raise ValueError("Unexpected file in __pycache__: " + entry.relative_to(root).as_posix())
            continue
        for filename in filenames:
            entry = current_path / filename
            rel = entry.relative_to(root).as_posix()
            if entry.is_symlink() or rel not in allowed:
                raise ValueError("Unexpected file in installed SparkRing tree: " + rel)
    return record


def extract_slim_archive(bundle_path, target, expected_revision):
    """Safely extract and verify a deterministic slim distribution tar.gz into ``target``."""
    bundle_path = Path(bundle_path).resolve()
    target = Path(target)
    if target.exists() or any(p.is_symlink() for p in (target, *target.parents)):
        raise ValueError("Unsafe or existing extraction target")
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    staging = target.parent / f".{target.name}.extract.{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(mode=0o700)
    try:
        with tarfile.open(bundle_path, "r:gz") as archive:
            members = archive.getmembers()
            for member in members:
                rel = PurePosixPath(member.name)
                if (rel.is_absolute() or ".." in rel.parts or "\\" in member.name
                        or (not member.isfile() and not member.isdir())):
                    raise ValueError("Unsafe slim source archive member: " + member.name)
            archive.extractall(staging, members=members, filter="data")
        verify_slim_tree(staging, expected_revision)
        staging.rename(target)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return target


def identity(root):
    root = Path(root).resolve()
    record = installed(root)
    if record:
        return record["revision"]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=root, text=True).strip():
        raise ValueError("Commit the operator source before initializing or executing a deployment")
    return revision


def _write_slim_bundle(root, record, output):
    root = Path(root).resolve()
    marker = record.get("relay_marker")
    marker_rel = marker.get("path") if isinstance(marker, dict) and marker.get("path") and marker.get("sha256") else None
    paths = sorted(set(record["files"]) | {"distribution.json"} | ({marker_rel} if marker_rel else set()))
    with output.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w") as archive:
                for rel in paths:
                    relative = PurePosixPath(rel)
                    if relative.is_absolute() or ".." in relative.parts or "\\" in rel:
                        raise ValueError("Unsafe distribution file path: " + rel)
                    src = root / rel
                    if src.is_symlink() or not src.is_file() or not src.resolve().is_relative_to(root):
                        raise ValueError("Missing or unsafe distribution file: " + rel)
                    data = src.read_bytes()
                    if rel == marker_rel and hashlib.sha256(data).hexdigest() != marker["sha256"]:
                        raise ValueError("Installed SparkRing relay marker differs: " + rel)
                    info = tarfile.TarInfo(name=rel)
                    info.size = len(data)
                    info.mtime = 0
                    info.uid = 0
                    info.gid = 0
                    info.uname = ""
                    info.gname = ""
                    info.mode = 0o755 if (rel == marker_rel or (os.name != "nt" and os.access(src, os.X_OK))) else 0o644
                    archive.addfile(info, __import__("io").BytesIO(data))


def bundle(root, output):
    record = installed(root)
    output = Path(output)
    if output.exists():
        raise ValueError("Source bundle output already exists")
    if record:
        source_bundle = Path(root) / "source.bundle"
        if record.get("bundle_sha256"):
            if not source_bundle.is_file():
                raise ValueError("Installed SparkRing package is missing source.bundle")
            shutil.copyfile(source_bundle, output)
        else:
            _write_slim_bundle(root, record, output)
    else:
        subprocess.run(["git", "bundle", "create", str(output), "HEAD"], cwd=root, check=True, capture_output=True)
    output.chmod(0o600)


def tracked_files(root):
    record = installed(root)
    if record:
        return sorted(record["files"])
    return list(filter(None, subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")))
