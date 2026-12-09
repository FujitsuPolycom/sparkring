"""Derive an installer image by adding or replacing receipt-recorded files in one layer.

An installer image lock (``runtime/releases/<release>/installer-image.json``,
schema ``sparkring-installer-image/v1``, ``/v2`` or ``/v3``) pins the image
and the SHA-256 of two receipts inside it. The external-base
receipt, ``/opt/sparkring/receipts/external-base-installed.json``, maps every
installed file that the image's ``verify`` checks to its SHA-256. The toolchain
receipt, ``/opt/sparkring/toolchain/installed.json``, records the external-base
receipt's SHA-256. A derived layer copies its files over the parent, records
each file's SHA-256 in the external-base receipt, re-records the toolchain
receipt and writes a provenance receipt listing every path with its inherited
and resulting SHA-256 (``null`` for an added file).

A layer is defined in one of two ways:

- A ``sparkring-derived-layer-descriptor/v1`` descriptor (data) adds or
  replaces site-packages Python files from pinned repository sources, and may
  replace the runtime-status package with a pinned pure wheel. Descriptors
  cannot carry native libraries, the startup hooks that select the transport,
  feature and status packages, or the B12X sources that the prepared RoCE
  transport verifies at startup.
- A ``Layer`` (code, in a ``derive_*.py`` module) computes replacement bytes
  from the parent's own files, usually with exact substitutions that must match
  once, and may pin each replaced file's inherited and resulting SHA-256 and
  edit other receipt fields. It may also add site-packages Python files under
  the descriptor rules; each addition is pinned with inherited SHA-256 ``None``.
  A layer that adds vLLM general plugins names each with its version
  (``Layer.plugins``).

The derived lock has the parent lock's schema. From a v1 or v2 parent it is
the parent's contract bound to the built image. From a v3 parent
(``runtime/common/image_lock.py``) it also keeps the parent's image line,
transports, default tuning table digest and its ``sircl`` and ``libsircl``
blocks unchanged, records the layer's added plugins in ``vllm_plugins`` beside
the parent's, and is not archived; ``record`` then checks that the built
image's receipts still cover the SIRCL and libsircl layers and that the built
image registers every added plugin at its version. A v1 or v2 lock cannot list
added plugins, so a profile that loads them runs only on the derived v3 lock.

Replacing the runtime-status package also rewrites the receipt fields the
image's ``verify`` and the installer's admission read: the owned Python root
``/opt/sparkring/python`` in ``files`` and ``python_roots``, the previous
version's files in ``removed_files``, and ``capabilities.runtime_status``.

``prepare`` checks the parent's receipts against the parent lock and writes a
Docker build context; it never builds. A descriptor names its parent lock; its
``--parent-lock`` stacks the same layer on another parent, checked the same way. A descriptor needs only the two
receipts; a code layer also reads the parent files it edits, from the local
image through a network-less container or from an exported root filesystem.
``record`` inspects the built image, runs the installer's admission for every
profile of the lock (``runtime/common/installer_image.py``, including the
image's isolated ``verify``; a v3 lock through its v2 view) and writes the
derived lock. ``build`` tags the
parent, builds the context and then records. No action pushes, publishes or
selects an image for a profile.
"""

import argparse
import base64
import configparser
import copy
import csv
from dataclasses import dataclass, field
import hashlib
import io
import json
from email.parser import BytesParser
from pathlib import Path, PurePosixPath
import re
import shlex
import stat
import subprocess
import sys
import tarfile
import tomllib
from typing import Callable
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from integrations.vllm.rocenante_prepared.sparkring_transport_selector import HOST_SOURCE_FILES  # noqa: E402
from runtime.common import image_lock, installer_image  # noqa: E402

SCHEMA = "sparkring-derived-layer-descriptor/v1"
SITE = "/usr/local/lib/python3.12/dist-packages/"
BASE_RECEIPT = installer_image.PARENT_RECEIPT
TOOLCHAIN_RECEIPT = installer_image.TOOLCHAIN_RECEIPT
RECEIPTS = "/opt/sparkring/receipts/"
HOOKS = {SITE + name for name in (
    "sparkring_features.pth", "sparkring_transport.pth", "sparkring_runtime_status.pth")}
TRANSPORT_SOURCES = {SITE + "b12x/" + name for name in HOST_SOURCE_FILES}
NATIVE = (".so", ".dll", ".pyd", ".a", ".o", ".pyc")
PYTHON_ROOT = "/opt/sparkring/python"
IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}")
STATUS_DISTRIBUTION = "sparkring-runtime-status"
STATUS_PACKAGE = "sparkring_runtime_status"
# The installer admits runtime-status 0.3.x (installer_image.validate).
STATUS_VERSION = r"0\.3\.[0-9]+"
STATUS_ENTRY_POINTS = {
    "vllm.endpoint_plugins": {"sparkring_status": "sparkring_runtime_status.plugin:StatusPlugin"},
    "vllm.general_plugins": {"sparkring_status": "sparkring_runtime_status.plugin:register_worker_method"},
}


def status_entry_points(version):
    """Keep pinned status wheels valid; 0.3.7 adds the CPU stat logger."""
    points = dict(STATUS_ENTRY_POINTS)
    if (match := re.fullmatch(r"0\.3\.([0-9]+)", version)) and int(match[1]) >= 7:
        points["vllm.stat_logger_plugins"] = {
            "sparkring_stats": "sparkring_runtime_status.stat_logger:SparkRingStatLogger"}
    return points


# Files a status source archive may carry besides package modules; the
# component directory integrations/vllm/runtime_status holds the same set.
STATUS_SOURCES = {
    "pyproject.toml", "README.md", "schema-v1.json", "test_runtime_status.py", "test_status_browser.py",
    "test_stat_logger.py", "test_resources.py", "test_metrics.py", "test_transport.py", "test_binding.py",
    "test_resources_linux.py", "test_status_views.py", "sparkring_runtime_status/dashboard.html",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


sha = digest


def pinned_bytes(data, expected):
    canonical = data.replace(b"\r\n", b"\n")
    for value in (data, canonical, canonical.replace(b"\n", b"\r\n")):
        if digest(value) == expected:
            return value
    raise ValueError("Feature source content differs from its pinned bytes")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_json(value, sort_keys=True):
    """Serialize a receipt as the image's installers write it."""
    return (json.dumps(value, indent=2, sort_keys=sort_keys) + "\n").encode()


def swap(text, old, new):
    """Replace exactly one occurrence, so a changed parent source fails instead of drifting."""
    count = text.count(old)
    if count != 1:
        raise ValueError(f"Expected one occurrence, found {count}: {old.strip()[:80]}")
    return text.replace(old, new)


@dataclass
class Layer:
    """A layer whose bytes are computed from the parent's own files.

    ``replace(read, receipt)`` returns the new bytes of each replaced or added
    absolute path. A replaced path must already be recorded by the parent
    receipt. An added path must be pinned in ``pins`` with inherited SHA-256
    ``None``, must be a site-packages Python file that a descriptor could add,
    and must not be recorded by the parent.
    ``update_receipt(receipt, replaced)`` edits receipt fields other than file
    hashes and returns fields to set in the derived lock. ``pins`` maps a
    path to its required (inherited, resulting) SHA-256. Without
    ``provenance`` the layer writes no provenance receipt. ``plugins`` maps
    the entry-point name in ``vllm.general_plugins`` of each vLLM plugin the
    layer adds to its distribution version; a derived v3 lock lists them in
    ``vllm_plugins``.
    """
    name: str
    purpose: str
    replace: Callable[[Callable[[str], bytes], dict], dict]
    provenance: str | None = None
    update_receipt: Callable[[dict, dict], dict] | None = None
    pins: dict = field(default_factory=dict)
    plugins: dict = field(default_factory=dict)


# Readers of parent files.

def docker_reader(image_id, run=subprocess.run):
    """Read parent files from a local image in a container without network access."""
    def read(path):
        return run(["docker", "run", "--rm", "--pull", "never", "--network", "none", "--entrypoint", "cat",
                    image_id, path], capture_output=True, check=True).stdout
    return read


def root_reader(root):
    """Read parent files from an exported image root filesystem."""
    root = Path(root)

    def read(path):
        relative = PurePosixPath(path)
        if not relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Parent paths are absolute and normalized: " + path)
        return root.joinpath(*relative.parts[1:]).read_bytes()
    return read


def receipt_reader(base_receipt, toolchain_receipt, fallback=None):
    """Serve the two receipts from copied files and other paths from ``fallback``."""
    receipts = {BASE_RECEIPT: Path(base_receipt), TOOLCHAIN_RECEIPT: Path(toolchain_receipt)}

    def read(path):
        if path in receipts:
            return receipts[path].read_bytes()
        if fallback is None:
            raise ValueError("This layer reads parent files; supply --parent-root or the local parent image: " + path)
        return fallback(path)
    return read


def dockerfile(removed=(), directories=()):
    """Return the layer's Dockerfile; removals precede the copied files."""
    lines = ["ARG PARENT_IMAGE", "FROM ${PARENT_IMAGE}"]
    if removed:
        command = "rm -f -- " + " ".join(shlex.quote(path) for path in removed)
        if directories:
            command += " && rmdir -- " + " ".join(shlex.quote(path) for path in directories)
        lines.append("RUN " + command)
    lines.append("COPY files/ /")
    return "\n".join(lines) + "\n"


# Descriptors.

def _image_path(name, *, root):
    path = PurePosixPath(name)
    if (not path.is_absolute() or str(path) != name or ".." in path.parts or "\\" in name
            or not name.startswith(root)):
        raise ValueError(f"Derived path must be a normalized absolute path under {root}: {name}")
    return name


def _python_file(target):
    """Refuse a derived file outside site-packages Python sources that image startup does not own."""
    _image_path(target, root=SITE)
    name = PurePosixPath(target).name
    if name.endswith(NATIVE) or ".so." in name:
        raise ValueError("A derived layer carries Python source, not native files: " + target)
    if target in HOOKS:
        raise ValueError("Startup hooks that select image components are not derived-layer files: " + target)
    if target in TRANSPORT_SOURCES:
        raise ValueError("The prepared transport verifies this B12X source; it needs a new transport manifest: "
                         + target)


def _pinned_row(row, label):
    require(isinstance(row, dict) and set(row) == {"path", "sha256"}, label + " requires path and sha256")
    name = PurePosixPath(row["path"])
    require(len(name.parts) == 1 and name.name not in ("", ".", "..") and "\\" not in row["path"],
            label + " path must be a file name")
    require(isinstance(row["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", row["sha256"]),
            label + " requires a SHA-256")


def descriptor(path):
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if record.get("schema") != SCHEMA:
        raise ValueError("Unsupported derived-layer descriptor")
    if not isinstance(record.get("id"), str) or not re.fullmatch(r"[a-z][a-z0-9-]{0,63}", record["id"]):
        raise ValueError("Derived-layer id must be a short lowercase identifier")
    if not isinstance(record.get("purpose"), str) or not record["purpose"].strip():
        raise ValueError("Derived-layer descriptor requires a purpose")
    _image_path(record.get("provenance", ""), root=RECEIPTS)
    files = record.get("files", {})
    status = record.get("runtime_status")
    if not isinstance(files, dict) or not (files or status):
        raise ValueError("Derived-layer descriptor lists no files")
    if status is not None:
        require(isinstance(status, dict) and set(status) == {"wheel", "source_archive"},
                "runtime_status requires a pinned wheel and source archive")
        _pinned_row(status["wheel"], "Status wheel")
        _pinned_row(status["source_archive"], "Status source archive")
    for target, row in files.items():
        _python_file(target)
        if set(row) != {"source", "sha256", "inherited_sha256"}:
            raise ValueError("Each derived file records source, sha256 and inherited_sha256: " + target)
        source = PurePosixPath(row["source"])
        if source.is_absolute() or ".." in source.parts or "\\" in row["source"]:
            raise ValueError("Derived file source must be a contained repository path: " + target)
        for key in ("sha256", "inherited_sha256"):
            value = row[key]
            if not (value is None and key == "inherited_sha256") and not (
                    isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)):
                raise ValueError(f"Derived file {key} must be a SHA-256: {target}")
    return record


def is_v3(lock):
    return image_lock.schema(lock) == image_lock.SCHEMA_V3


def validate_lock(lock):
    """Validate a lock of any schema for every profile it lists: v3 by ``image_lock``, v1 and v2 by
    ``installer_image``."""
    if is_v3(lock):
        for profile in image_lock.profiles_of(lock):
            image_lock.validate(lock, profile)
    else:
        for profile in installer_image.profiles_of(lock):
            installer_image.validate(lock, profile)
    return lock


def load_lock(path):
    """Read an installer image lock and validate it for every profile it lists."""
    lock = validate_lock(json.loads(Path(path).read_text(encoding="utf-8")))
    require(IMAGE_ID.fullmatch(lock["image_id"]), "The parent lock must name a local image ID")
    return lock


def _parent_lock(record, repository):
    path = repository / record["parent_lock"]
    if not path.resolve().is_relative_to(repository):
        raise ValueError("Parent lock escapes the repository")
    return load_lock(path)


def _relative(name, label):
    path = PurePosixPath(name)
    require(name and not path.is_absolute() and ".." not in path.parts and "\\" not in name,
            label + " contains an unsafe path: " + name)
    return path


# Runtime-status package replacement.

def status_package(artifacts, record, versions):
    """Admit a pinned status wheel with the image preparer's rules.

    Returns the wheel's files, keyed by path relative to the owned Python root,
    and the package version. The package modules must equal the pinned source
    archive's, and the metadata must name the official plugin entry points.
    """
    raw = {}
    for key in ("wheel", "source_archive"):
        path = Path(artifacts) / record[key]["path"]
        require(path.is_file() and not path.is_symlink(), "Status artifact is missing: " + record[key]["path"])
        raw[key] = path.read_bytes()
        require(digest(raw[key]) == record[key]["sha256"], "Status artifact differs from its pin: " + record[key]["path"])
    sources = {}
    with tarfile.open(fileobj=io.BytesIO(raw["source_archive"])) as bundle:
        members = bundle.getmembers()
        rooted = any(member.name.rstrip("/") == "runtime_status/pyproject.toml" for member in members)
        for member in members:
            path = _relative(member.name.rstrip("/"), "Status source archive")
            require(not rooted or path.parts[0] == "runtime_status", "Status source archive has an unexpected owner")
            require(member.isfile() or member.isdir(), "Status source archive contains a non-regular entry")
            if member.isdir():
                continue
            name = "/".join(path.parts[1:]) if rooted else str(path)
            require(name and name not in sources, "Duplicate status source entry: " + name)
            require(name in STATUS_SOURCES or name.startswith(STATUS_PACKAGE + "/") and path.suffix == ".py",
                    "Status source is outside its declared owners: " + name)
            sources[name] = bundle.extractfile(member).read()
    require("pyproject.toml" in sources, "Status source lacks its project metadata")
    project = tomllib.loads(sources["pyproject.toml"].decode())["project"]
    version = project.get("version", "")
    require(project.get("name") == STATUS_DISTRIBUTION and re.fullmatch(STATUS_VERSION, version),
            "Status source must be sparkring-runtime-status 0.3.x, which the installer admits")
    require(project.get("entry-points") == status_entry_points(project["version"]),
            "Status source must declare the official API and worker entry points")
    require(project.get("dependencies") == ["fastapi>=0.115"], "Status dependencies require a reviewed update")
    require(not any(re.sub(r"[-_.]+", "-", name).lower() == STATUS_DISTRIBUTION for name in versions),
            "The external base already owns the status distribution")
    fastapi = versions.get("fastapi", "")
    require(re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", fastapi) and tuple(map(int, fastapi.split(".")[:2])) >= (0, 115),
            "The parent image does not satisfy the status FastAPI dependency")
    require(record["wheel"]["path"] == f"{STATUS_PACKAGE}-{version}-py3-none-any.whl",
            "Status wheel must be the matching pure Python wheel")
    distribution = f"{STATUS_PACKAGE}-{version}.dist-info"
    files = {}
    with zipfile.ZipFile(io.BytesIO(raw["wheel"])) as bundle:
        for item in bundle.infolist():
            name = item.filename.rstrip("/")
            path = _relative(name, "Status wheel")
            require(not stat.S_ISLNK(item.external_attr >> 16), "Status wheel contains a symlink")
            require(path.parts[0] in {STATUS_PACKAGE, distribution}, "Status wheel contains files outside its owners: "
                    + name)
            if item.is_dir():
                continue
            require(name not in files, "Status wheel contains a duplicate file: " + name)
            require(path.suffix not in {".pyc", ".pth", ".so", ".dll", ".pyd", ".a", ".o"} and ".so." not in path.name,
                    "Status wheel is not pure Python: " + name)
            files[name] = bundle.read(item)
    package = {name: data for name, data in files.items() if name.startswith(STATUS_PACKAGE + "/")}
    require(package and package == {name: data for name, data in sources.items()
                                    if name.startswith(STATUS_PACKAGE + "/")},
            "Status wheel package differs from its pinned source archive")
    required = {distribution + "/" + name for name in ("METADATA", "WHEEL", "RECORD", "entry_points.txt")}
    require(required <= files.keys(), "Status wheel lacks required metadata")
    metadata = BytesParser().parsebytes(files[distribution + "/METADATA"])
    require(metadata["Name"] == project["name"] and metadata["Version"] == version
            and metadata.get("Requires-Python") == project.get("requires-python")
            and metadata.get_all("Requires-Dist", []) == project["dependencies"],
            "Status wheel metadata differs from its source project")
    wheel = BytesParser().parsebytes(files[distribution + "/WHEEL"])
    require(wheel["Root-Is-Purelib"] == "true" and wheel.get_all("Tag", []) == ["py3-none-any"],
            "Status wheel has a native or platform-specific payload")
    entry_points = configparser.ConfigParser(interpolation=None)
    entry_points.optionxform = str
    entry_points.read_string(files[distribution + "/entry_points.txt"].decode())
    require({section: dict(entry_points[section]) for section in entry_points.sections()} == status_entry_points(project["version"]),
            "Status wheel must expose the official API and worker entry points")
    record_name = distribution + "/RECORD"
    rows = {}
    for row in csv.reader(io.StringIO(files[record_name].decode())):
        require(len(row) == 3 and row[0] not in rows, "Status wheel RECORD has invalid or duplicate entries")
        rows[row[0]] = row[1:]
    require(rows.keys() == files.keys(), "Status wheel RECORD inventory differs")
    for name, data in files.items():
        expected = ["", ""] if name == record_name else [
            "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode(), str(len(data))]
        require(rows[name] == expected, "Status wheel RECORD digest differs: " + name)
    return files, version


def _replace_status(derived, base, record, artifacts):
    """Rewrite the receipt fields that verify and admission read for the status package."""
    require(artifacts is not None, "Replacing the status package requires --status-artifacts")
    capability = base.get("capabilities", {}).get("runtime_status")
    require(isinstance(capability, dict) and capability.get("python_root") == PYTHON_ROOT
            and capability.get("entry_points") == status_entry_points(capability["version"]),
            "The parent image does not carry the runtime-status package in its owned Python root")
    roots = base.get("python_roots", {})
    require(set(roots) == {PYTHON_ROOT}, "The parent receipt must own exactly the status Python root")
    inherited = {PYTHON_ROOT + "/" + name: value for name, value in roots[PYTHON_ROOT].items()}
    recorded = {name: value for name, value in base["files"].items() if Path(name).is_relative_to(PYTHON_ROOT)}
    require(recorded == inherited, "The parent receipt's owned Python files and python_roots differ")
    files, version = status_package(artifacts, record, base.get("versions", {}))
    require(version != capability["version"], "The status package version must differ from the parent's "
            + capability["version"])
    for name in recorded:
        del derived["files"][name]
    resulting = {name: digest(data) for name, data in sorted(files.items())}
    derived["python_roots"] = {PYTHON_ROOT: resulting}
    payloads = {}
    for name, data in files.items():
        derived["files"][PYTHON_ROOT + "/" + name] = resulting[name]
        payloads[PYTHON_ROOT + "/" + name] = data
    removed = sorted(set(recorded) - set(payloads))
    derived["removed_files"] = sorted(set(derived.get("removed_files", [])) | set(removed))
    kept = {str(PurePosixPath(name).parent) for name in payloads}
    directories = sorted({str(PurePosixPath(name).parent) for name in removed} - kept - {PYTHON_ROOT},
                         key=lambda item: (-len(PurePosixPath(item).parts), item))
    derived["capabilities"]["runtime_status"] = {
        **capability, "version": version, "entry_points": status_entry_points(version), "wheel_sha256": record["wheel"]["sha256"],
        "source_archive_sha256": record["source_archive"]["sha256"]}
    provenance = {"inherited_version": capability["version"], "version": version,
                  "wheel": dict(record["wheel"]), "source_archive": dict(record["source_archive"]),
                  "removed": removed, "files": resulting}
    return payloads, removed, directories, version, provenance


# Preparation.

def _descriptor_entries(record, repository, base):
    """Pinned repository sources; the descriptor states each inherited SHA-256."""
    entries = {}
    for target, row in record.get("files", {}).items():
        source = repository / row["source"]
        if source.is_symlink() or not source.resolve().is_relative_to(repository):
            raise ValueError("Derived file source escapes the repository: " + row["source"])
        data = pinned_bytes(source.read_bytes(), row["sha256"])
        if base["files"].get(target) != row["inherited_sha256"]:
            raise ValueError("Parent receipt records a different inherited file: " + target)
        entries[target] = (data, row["inherited_sha256"], {"source": row["source"]})
    return entries


def _layer_entries(layer, read, base):
    """Bytes computed from the parent's files; each replaced file must match its receipt.

    A path pinned with inherited SHA-256 ``None`` is an addition.
    """
    replaced = layer.replace(read, base)
    require(replaced, "The layer replaces no file")
    entries = {}
    for target, data in sorted(replaced.items()):
        inherited = base["files"].get(target)
        if target in layer.pins and layer.pins[target][0] is None:
            _python_file(target)
            require(inherited is None, "Added path is already recorded by the parent: " + target)
        else:
            require(inherited is not None, "Replaced path is not recorded by the parent: " + target)
            require(digest(read(target)) == inherited, "Parent file differs from its receipt: " + target)
        if target in layer.pins and layer.pins[target] != (inherited, digest(data)):
            raise ValueError("Derived file differs from its pinned inherited or resulting SHA-256: " + target)
        entries[target] = (data, inherited, {})
    missing = set(layer.pins) - set(replaced)
    require(not missing, "Pinned paths were not written: " + ", ".join(sorted(missing)))
    return entries


def prepare_layer(layer, lock, read, output, *, status=None, status_artifacts=None, identity=None,
                  descriptor_sha256=None):
    """Write a build context whose receipts record the derived files.

    ``layer`` is a ``Layer`` or a validated descriptor record (then ``identity``
    holds its id and repository, and ``identity["restacked_from"]``, when
    present, the repository path of the descriptor's own parent lock that
    ``lock`` replaces). ``read`` supplies the parent's receipts and, for a
    ``Layer``, the files it edits.
    """
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("Build context must not exist")
    base_raw, toolchain_raw = read(BASE_RECEIPT), read(TOOLCHAIN_RECEIPT)
    if digest(base_raw) != lock["parent_receipt_sha256"]:
        raise ValueError("External-base receipt differs from the parent lock")
    if digest(toolchain_raw) != lock["toolchain_receipt_sha256"]:
        raise ValueError("Toolchain receipt differs from the parent lock")
    base, toolchain = json.loads(base_raw), json.loads(toolchain_raw)
    if toolchain.get("parent_receipt_sha256") != digest(base_raw):
        raise ValueError("Toolchain receipt does not record the external-base receipt")
    if base.get("capabilities", {}).get("runtime_status", {}).get("version") != lock["status_version"]:
        raise ValueError("Parent receipt's status version differs from its lock")
    plugins = {}
    if isinstance(layer, Layer):
        name, purpose, provenance_path = layer.name, layer.purpose, layer.provenance
        if layer.plugins and is_v3(lock):
            # Only a v3 lock lists added plugins; a v1 or v2 derived lock keeps its parent's fields.
            plugins = dict(image_lock.validate_vllm_plugins(dict(layer.plugins)))
            listed = sorted(set(plugins) & set(image_lock.vllm_plugins(lock)))
            require(not listed, "The parent image already carries the vLLM plugins " + ", ".join(listed))
        entries = _layer_entries(layer, read, base)
    else:
        name, purpose, provenance_path = layer["id"], layer["purpose"], layer["provenance"]
        entries = _descriptor_entries(layer, identity["repository"], base)
    if provenance_path and provenance_path in base["files"]:
        raise ValueError("Provenance path already belongs to the parent")
    derived = copy.deepcopy(base)
    payloads, rows = {}, {}
    for target, (data, inherited, extra) in entries.items():
        payloads[target] = data
        derived["files"][target] = digest(data)
        rows[target] = {**extra, "inherited_sha256": inherited, "sha256": digest(data)}
    removed, directories, status_version, status_provenance = [], [], lock["status_version"], None
    if status is not None:
        status_payloads, removed, directories, status_version, status_provenance = _replace_status(
            derived, base, status, status_artifacts)
        payloads.update(status_payloads)
    lock_fields = {}
    if isinstance(layer, Layer) and layer.update_receipt:
        lock_fields = layer.update_receipt(derived, dict(payloads)) or {}
    base_out = canonical_json(derived)
    toolchain["parent_receipt_sha256"] = digest(base_out)
    toolchain_out = canonical_json(toolchain, sort_keys=False)
    receipts = {BASE_RECEIPT: digest(base_out), TOOLCHAIN_RECEIPT: digest(toolchain_out)}
    written = {**payloads, BASE_RECEIPT: base_out, TOOLCHAIN_RECEIPT: toolchain_out}
    if provenance_path:
        provenance = {"schema": "sparkring-derived-layer/v1", "purpose": purpose,
                      "parent_image_id": lock["image_id"], "parent_receipt_sha256": digest(base_raw),
                      "files": rows, "receipts": receipts}
        if identity is not None:
            # Descriptor layers also name themselves and their parent release.
            provenance.update(id=name, parent_release=lock["name"])
            if identity.get("restacked_from"):
                provenance["descriptor_parent_lock"] = identity["restacked_from"]
        if status_provenance is not None:
            provenance["runtime_status"] = status_provenance
        written[provenance_path] = canonical_json(provenance)
    output.mkdir(parents=True)
    for target, raw in written.items():
        path = output / "files" / target.lstrip("/")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    (output / "Dockerfile").write_text(dockerfile(removed, directories))
    plan = {
        "schema": "sparkring-derived-layer-plan/v1", "id": name, "parent_lock": lock,
        "added": sorted(target for target, row in rows.items() if row["inherited_sha256"] is None),
        "replaced": sorted(target for target, row in rows.items() if row["inherited_sha256"] is not None),
        "removed": removed, "status_version": status_version, "lock_fields": lock_fields,
        "receipts": receipts, "payload_bytes": sum(len(raw) for raw in written.values()),
    }
    if descriptor_sha256 is not None:
        plan["descriptor_sha256"] = descriptor_sha256
    if identity is not None and identity.get("restacked_from"):
        plan["descriptor_parent_lock"] = identity["restacked_from"]
    if plugins:
        plan["plugins"] = plugins
    (output / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    return {"context": str(output), "files": len(payloads), "removed": len(removed),
            "status_version": status_version, "receipts": receipts,
            "build": ["docker", "build", "--build-arg", "PARENT_IMAGE=" + parent_tag(lock["image_id"]),
                      "-t", "<tag>", str(output)]}


def descriptor_parent(record, repository, parent_lock=None):
    """``(lock, identity)`` of a descriptor layer's parent.

    The parent is the descriptor's ``parent_lock``, or ``parent_lock`` (a lock
    file path) to stack the same layer on another image, for example one
    derived from the descriptor's parent. A stacked parent passes the same
    lock validation and receipt checks; the plan and the provenance receipt
    name the descriptor's own parent lock beside the parent actually used.
    """
    identity = {"repository": repository}
    if parent_lock is None:
        return _parent_lock(record, repository), identity
    identity["restacked_from"] = record["parent_lock"]
    return load_lock(parent_lock), identity


def prepare(descriptor_path, repository, base_receipt, toolchain_receipt, output, status_artifacts=None,
            parent_lock=None):
    """Prepare a descriptor layer offline from the parent's two copied receipts."""
    record = descriptor(descriptor_path)
    repository = Path(repository).resolve()
    lock, identity = descriptor_parent(record, repository, parent_lock)
    return prepare_layer(record, lock, receipt_reader(base_receipt, toolchain_receipt), output,
                         status=record.get("runtime_status"), status_artifacts=status_artifacts,
                         identity=identity, descriptor_sha256=digest(Path(descriptor_path).read_bytes()))


# Build and record.

def parent_tag(image_id):
    """BuildKit resolves a bare image ID as a registry name; the parent gets this local tag."""
    return "sparkring-dev/parent:" + image_id.removeprefix("sha256:")[:12]


def derived_lock(plan, image, name, profiles=None):
    """Bind the parent lock's contract to the built image.

    ``image_reference`` is the local configuration ID until a registry digest
    exists. ``download_bytes`` adds the layer's uncompressed payload to the
    parent's download, an upper bound until the registry reports the layer.
    A v3 lock keeps the parent's v3 fields, with ``sircl`` and ``libsircl``
    unchanged, adds the layer's plugins to ``vllm_plugins`` and is not
    archived.
    """
    lock = dict(plan["parent_lock"])
    lock.update(plan.get("lock_fields", {}))
    lock.update(name=name, image_id=image["Id"], image_reference=image["Id"], image_bytes=image["Size"],
                download_bytes=lock["download_bytes"] + plan["payload_bytes"],
                parent_receipt_sha256=plan["receipts"][BASE_RECEIPT],
                toolchain_receipt_sha256=plan["receipts"][TOOLCHAIN_RECEIPT],
                status_version=plan.get("status_version", lock["status_version"]))
    if is_v3(lock):
        lock["archived"] = False
        if plan.get("plugins"):
            lock["vllm_plugins"] = dict(sorted({**image_lock.vllm_plugins(lock), **plan["plugins"]}.items()))
    if profiles:
        lock["profiles"] = sorted(profiles)
    return validate_lock(lock)


# Run in the built image: every vllm.general_plugins entry point with its distribution's version.
PLUGIN_PROBE = ("import importlib.metadata, json\n"
                "print(json.dumps(sorted([point.name, point.dist.version if point.dist else None] for point in "
                "importlib.metadata.entry_points(group='vllm.general_plugins'))))\n")


def probe_plugins(image_id, plugins, run=None):
    """Require that image ``image_id`` registers every plugin of ``plugins`` (name -> version), once, at that
    version; returns the registered ``[name, version]`` pairs."""
    run = run or _run
    command = ["docker", "run", "--rm", "--pull", "never", "--network", "none", "--read-only", "--entrypoint",
               "python3", image_id, "-I", "-c", PLUGIN_PROBE]
    try:
        registered = json.loads(run(command).stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        raise ValueError("The built image's vLLM plugin probe printed no list") from None
    for name, version in sorted(plugins.items()):
        found = [item[1] for item in registered if item[0] == name]
        require(found == [version], f"The built image registers the vLLM plugin {name} at {found or 'no version'}, "
                                    f"expected {version}")
    return registered


def check_carried_layers(lock, run):
    """Require that a derived v3 image's receipts still cover the SIRCL and libsircl layers its lock carries."""
    from runtime.common import libsircl, transport
    checked = {}
    if image_lock.sircl(lock):
        checked["sircl"] = transport.check_layer(lock["image_id"], lock["parent_receipt_sha256"], lock["sircl"],
                                                 run=run)
    if image_lock.libsircl(lock):
        checked["libsircl"] = libsircl.check_layer(lock["image_id"], lock["parent_receipt_sha256"],
                                                   lock["libsircl"], run=run)
    return checked


def _run(command, text=True):
    return subprocess.run(command, capture_output=True, check=True, text=text)


def record(context, image_id, name, output, run=_run, profiles=None):
    """Admit the built image for every profile of the lock and write that lock."""
    plan = json.loads((Path(context) / "plan.json").read_text(encoding="utf-8"))
    output = Path(output)
    if output.exists():
        raise ValueError("Output lock must not exist")
    parent = plan["parent_lock"]["image_id"]
    for target in plan["added"]:
        try:
            run(["docker", "run", "--rm", "--pull", "never", "--network", "none", "--entrypoint", "/bin/sh",
                 parent, "-c", 'test ! -e "$1" && test ! -L "$1"', "sh", target])
        except subprocess.CalledProcessError as error:
            raise ValueError("The parent image already has an added path: " + target) from error
    image = json.loads(run(["docker", "image", "inspect", image_id]).stdout)[0]
    lock = derived_lock(plan, image, name, profiles)
    summary = {}
    if is_v3(lock):
        if plan.get("plugins"):
            probe_plugins(lock["image_id"], plan["plugins"], run=run)
            summary["vllm_plugins"] = lock["vllm_plugins"]
        summary["carried_layers"] = sorted(check_carried_layers(lock, run))
    view = image_lock.v2_view(lock)
    for profile in installer_image.profiles_of(view):
        installer_image.admit(view, run=run, profile=profile)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
    return {"lock": str(output), "image_id": lock["image_id"], "profiles": lock["profiles"],
            "status_version": lock["status_version"], **summary, "serving_qualified": False}


def build(context, tag, name, output, run=_run, profiles=None):
    """Tag the parent, build the context, then ``record`` the built image."""
    plan = json.loads((Path(context) / "plan.json").read_text(encoding="utf-8"))
    parent = plan["parent_lock"]["image_id"]
    run(["docker", "tag", parent, parent_tag(parent)])
    run(["docker", "build", "-q", "--build-arg", "PARENT_IMAGE=" + parent_tag(parent), "-t", tag, str(context)])
    image_id = json.loads(run(["docker", "image", "inspect", tag]).stdout)[0]["Id"]
    return record(context, image_id, name, output, run=run, profiles=profiles)


# Command line.

def main(layer=None, argv=None):
    """Descriptor layers run this module; code layers call ``main(LAYER)``."""
    description = layer.purpose if layer else __doc__.split("\n\n")[0]
    parser = argparse.ArgumentParser(description=description)
    actions = parser.add_subparsers(dest="action", required=True)
    prepared = actions.add_parser("prepare", help="write a build context; does not build")
    if layer is None:
        prepared.add_argument("--descriptor", required=True, type=Path)
        prepared.add_argument("--repository", type=Path, default=Path(__file__).resolve().parents[2])
        prepared.add_argument("--status-artifacts", type=Path,
                              help="directory holding the descriptor's pinned status wheel and source archive")
        prepared.add_argument("--parent-lock", type=Path,
                              help="installer lock of another parent image to stack this layer on; "
                                   "default: the descriptor's parent_lock")
    else:
        prepared.add_argument("--parent-lock", required=True, type=Path, help="installer lock of the parent image")
    prepared.add_argument("--base-receipt", type=Path, help="the parent's " + BASE_RECEIPT)
    prepared.add_argument("--toolchain-receipt", type=Path, help="the parent's " + TOOLCHAIN_RECEIPT)
    prepared.add_argument("--parent-root", type=Path,
                          help="exported parent root filesystem; default: read from the local parent image")
    prepared.add_argument("--output", required=True, type=Path)
    recorded = actions.add_parser("record", help="admit a built image and write its installer lock")
    recorded.add_argument("--context", required=True, type=Path)
    recorded.add_argument("--image", required=True, help="built image configuration ID")
    built = actions.add_parser("build", help="build a prepared context, then record it")
    built.add_argument("--context", required=True, type=Path)
    built.add_argument("--tag", required=True, help="local tag for the built image")
    for action in (recorded, built):
        action.add_argument("--name", required=True, help="release name for the derived lock")
        action.add_argument("--output", required=True, type=Path)
        action.add_argument("--profiles", help="comma-separated profiles for the derived lock; default: the parent's")
    args = parser.parse_args(argv)
    try:
        if args.action == "prepare":
            require(bool(args.base_receipt) == bool(args.toolchain_receipt),
                    "Supply both copied receipts or neither")
            if layer is None:
                spec = descriptor(args.descriptor)
                repository = args.repository.resolve()
                lock, identity = descriptor_parent(spec, repository, args.parent_lock)
            else:
                lock = load_lock(args.parent_lock)
            fallback = root_reader(args.parent_root) if args.parent_root else docker_reader(lock["image_id"])
            read = (receipt_reader(args.base_receipt, args.toolchain_receipt, fallback)
                    if args.base_receipt else fallback)
            if layer is None:
                result = prepare_layer(spec, lock, read, args.output, status=spec.get("runtime_status"),
                                       status_artifacts=args.status_artifacts, identity=identity,
                                       descriptor_sha256=digest(args.descriptor.read_bytes()))
            else:
                result = prepare_layer(layer, lock, read, args.output)
        else:
            profiles = args.profiles.split(",") if args.profiles else None
            if args.action == "record":
                result = record(args.context, args.image, args.name, args.output, profiles=profiles)
            else:
                result = build(args.context, args.tag, args.name, args.output, profiles=profiles)
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
