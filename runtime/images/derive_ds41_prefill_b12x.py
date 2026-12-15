"""Give a SparkRing kraken-line installer image the Phase 2A+2B DeepSeek-V4.1 prefill B12X kernels.

The parent, ``dev-20261016-sparkcache-4a17f1f5198e-status038``
(``sha256:f625053225d4...``), installs B12X ``1.5.0`` on ``nvidia-cutlass-dsl
4.7.0``, ``flashinfer-python 0.7.1``, and ``torch 2.13.0+cu130``. This derived
layer overlays pure-Python B12X kernel backports adapted for CUTLASS DSL 4.7.0
and the parent image's flat ``b12x._lib`` layout:

- SM12x BF16 prefill MLA optimizations (``mg_n_hg=2`` 32-head partitions, L2
  ``evict_first`` removal on bulk KV gathers, compile-time SWA vs Indexed NVFP4
  split, hoisted vector scales, streaming ``.cs`` Q/O hints, softmax barrier
  fusion, and 3-buffer hybrid KV / XV loop reuse).
- Vectorized aligned ratio-2 latent compression in
  ``b12x/attention/mla_compress/_cute.py``.
- Fused lagged ``tf32_tma`` mHC normalization, warp-parallel Sinkhorn, guarded
  2-byte-offset single-CTA finalization, and fail-closed TMA alignment checks
  in ``b12x/norm/mhc/{_impl,_kernels,_pre_prefill,_preparation}.py``.
- SM12x TMA memory fencing (``fence_proxy("async.shared", space="cta")``,
  ``sync_warp()``, and ``mbarrier_init_fence()``) in the owned MLA and mHC
  kernels.

All newly required leaf PTX intrinsics and byte-range alias checks live in the
added module ``b12x/_lib/ds41_prefill_intrinsics.py`` (``inherited_sha256`` is
``null``), leaving ``b12x/_lib/intrinsics.py``, the six prepared RoCEnante
transport sources in ``derived_layer.TRANSPORT_SOURCES``, and all MoE, GEMM,
quantization, and comm modules untouched so sibling derived layers remain
disjoint and stackable.

The source manifest
(``runtime/images/compositions/ds41-prefill-b12x/sources.json``) pins every
file's SHA-256 in the parent (``null`` for the addition) and in the payload.
By default ``prepare`` reads the pinned payload files directly from
``runtime/images/compositions/ds41-prefill-b12x/files`` (or from an explicit
``--sources`` directory or ``--payload`` tar archive) and records provenance in
``/opt/sparkring/receipts/derived-ds41-prefill-b12x.json``.

``prepare``, ``record``, and ``build`` follow ``runtime/images/derived_layer.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from runtime.images import derived_layer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
COMPOSITION_DIR = ROOT / "runtime/images/compositions/ds41-prefill-b12x"
MANIFEST = COMPOSITION_DIR / "sources.json"
DEFAULT_SOURCES = COMPOSITION_DIR / "files"
DEFAULT_PARENT_LOCK = (
    ROOT
    / "runtime/releases/dev-20261016-sparkcache-4a17f1f5198e-status038/installer-image.json"
)
SCHEMA = "sparkring-source-payload/v1"
PACKAGES = ("b12x",)
PROVENANCE = "/opt/sparkring/receipts/derived-ds41-prefill-b12x.json"
ADDED_INTRINSICS = "b12x/_lib/ds41_prefill_intrinsics.py"
FORBIDDEN_PATHS = frozenset(
    {
        "b12x/_lib/intrinsics.py",
        "b12x/_lib/quant/mxfp8_rows.py",
    }
)
FORBIDDEN_PREFIXES = (
    "b12x/moe/",
    "b12x/gemm/",
    "b12x/quantization/",
    "b12x/comm/",
    "b12x/_lib/dense_gemm",
)
_SHA256 = re.compile(r"[0-9a-f]{64}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def manifest(path=MANIFEST):
    """Validate and return the pinned B12X source manifest."""
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    require(record.get("schema") == SCHEMA, f"{path} is not a {SCHEMA} manifest")
    require(
        record.get("site_packages") == derived_layer.SITE,
        "The manifest's site-packages directory differs from the derived layer's",
    )
    require(
        set(record.get("sources", {})) == set(PACKAGES),
        "The manifest must describe the b12x source package only",
    )
    rows = record.get("files")
    require(isinstance(rows, list) and rows, "The manifest lists no files")
    paths = [row.get("path") for row in rows]
    require(paths == sorted(set(paths)), "The manifest lists each file once, sorted")
    for row in rows:
        require(
            set(row) == {"path", "package", "inherited_sha256", "sha256", "bytes"},
            "Each file records path, package, inherited_sha256, sha256 and bytes",
        )
        raw_path = row["path"]
        require(
            isinstance(raw_path, str) and "\\" not in raw_path,
            "A source path must be a POSIX relative path: " + str(raw_path),
        )
        relative = PurePosixPath(raw_path)
        require(
            not relative.is_absolute()
            and ".." not in relative.parts
            and str(relative) == raw_path
            and relative.parts[0] == row["package"]
            and row["package"] in PACKAGES
            and relative.suffix == ".py",
            "A source file must be a Python file of the b12x package: " + raw_path,
        )
        target = derived_layer.SITE + raw_path
        require(
            target not in derived_layer.TRANSPORT_SOURCES,
            "The prepared transport verifies this B12X source; the layer must not write it: "
            + raw_path,
        )
        require(
            raw_path not in FORBIDDEN_PATHS
            and not raw_path.startswith(FORBIDDEN_PREFIXES),
            "This path is outside the disjoint MLA/mHC layer scope: " + raw_path,
        )
        inherited = row["inherited_sha256"]
        if inherited is None:
            require(
                raw_path == ADDED_INTRINSICS,
                f"Only {ADDED_INTRINSICS} may be added with null inherited_sha256: "
                + raw_path,
            )
        else:
            require(
                isinstance(inherited, str) and bool(_SHA256.fullmatch(inherited)),
                "inherited_sha256 must be a 64-hex SHA-256 or null: " + raw_path,
            )
        require(
            isinstance(row["sha256"], str)
            and bool(_SHA256.fullmatch(row["sha256"]))
            and row["sha256"] != inherited,
            "sha256 must be the payload file's SHA-256, differing from the parent's: "
            + raw_path,
        )
        require(
            type(row["bytes"]) is int and row["bytes"] > 0,
            "bytes must be the positive payload file size: " + raw_path,
        )
    transport_rows = record.get("transport_sources", [])
    require(
        isinstance(transport_rows, list),
        "transport_sources must be a list of verified transport source entries",
    )
    for row in transport_rows:
        require(
            isinstance(row, dict)
            and set(row) == {"path", "sha256"}
            and derived_layer.SITE + row["path"] in derived_layer.TRANSPORT_SOURCES
            and isinstance(row["sha256"], str)
            and bool(_SHA256.fullmatch(row["sha256"])),
            "transport_sources must list only the B12X sources the prepared transport verifies: "
            + str(row.get("path")),
        )
    return record


def pins(record):
    """``{image path: (inherited SHA-256, resulting SHA-256)}`` for ``derived_layer.Layer``."""
    return {
        derived_layer.SITE + row["path"]: (row["inherited_sha256"], row["sha256"])
        for row in record["files"]
    }


def directory_reader(root=DEFAULT_SOURCES):
    """Read payload files under ``root`` at their site-packages relative paths."""
    root = Path(root)

    def read(relative):
        rel = PurePosixPath(relative)
        require(
            not rel.is_absolute() and ".." not in rel.parts and "\\" not in relative,
            "Unsafe relative source path: " + relative,
        )
        path = root.joinpath(*rel.parts)
        require(
            path.is_file() and not path.is_symlink(),
            f"{relative} is not a regular file under {root}",
        )
        return path.read_bytes()

    return read


def payload_reader(archive, record):
    """Read payload files from a tar archive after verifying its inventory and optional digest."""
    data = Path(archive).read_bytes()
    if "payload" in record:
        expected = record["payload"]["sha256"]
        require(
            hashlib.sha256(data).hexdigest() == expected,
            f"{archive} is not the payload {expected[:12]}",
        )
    files = {}
    with tarfile.open(fileobj=io.BytesIO(data)) as bundle:
        for member in bundle.getmembers():
            require(
                member.isfile(),
                "The payload holds a member that is not a regular file: " + member.name,
            )
            extracted = bundle.extractfile(member)
            require(extracted is not None, "Could not extract member: " + member.name)
            files[member.name] = extracted.read()
    require(
        sorted(files) == [row["path"] for row in record["files"]],
        "The payload's files differ from the manifest's",
    )

    def read(relative):
        return files[relative]

    return read


def layer(read_source=None, record=None):
    """Return the ``derived_layer.Layer`` pinned by ``sources.json``."""
    record = manifest() if record is None else record

    def replace(read, receipt):
        require(
            read_source is not None,
            "Preparing this layer needs --sources or --payload",
        )
        written = {}
        for row in record["files"]:
            data = read_source(row["path"])
            require(
                b"\r" not in data,
                f"{row['path']} contains CR bytes; payload sources must use LF line endings",
            )
            require(
                len(data) == row["bytes"]
                and hashlib.sha256(data).hexdigest() == row["sha256"],
                f"{row['path']} differs from the pinned ds41-prefill-b12x payload",
            )
            written[derived_layer.SITE + row["path"]] = data
        return written

    return derived_layer.Layer(
        name="ds41-prefill-b12x",
        purpose=(
            "Phase 2A+2B DeepSeek-V4.1 prefill B12X Python kernels (SM12x BF16 prefill MLA, "
            "vectorized ratio-2 mla_compress, lagged tf32_tma fused mHC normalization, and "
            "SM12x TMA memory fencing) over dev-20261016-sparkcache-4a17f1f5198e-status038; "
            "source manifest runtime/images/compositions/ds41-prefill-b12x/sources.json"
        ),
        replace=replace,
        provenance=PROVENANCE,
        pins=pins(record),
    )


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] != ["prepare"]:
        # record and build read the prepared context's plan only.
        return derived_layer.main(layer(None), argv)
    parser = argparse.ArgumentParser(
        prog="derive_ds41_prefill_b12x.py prepare",
        description="Write the ds41-prefill-b12x build context; does not build.",
    )
    parser.add_argument(
        "--parent-lock",
        type=Path,
        default=DEFAULT_PARENT_LOCK,
        help="installer lock of the parent image; default: "
        "dev-20261016-sparkcache-4a17f1f5198e-status038",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--sources",
        type=Path,
        help="directory holding the pinned payload files at their site-packages paths; "
        "default: runtime/images/compositions/ds41-prefill-b12x/files",
    )
    source.add_argument(
        "--payload",
        type=Path,
        help="tar archive holding the pinned payload files at their site-packages paths",
    )
    parser.add_argument(
        "--restack",
        action="store_true",
        help="allow stacking onto a disjoint image derived from the pinned parent release; "
        "every inherited_sha256 pin is still verified",
    )
    parser.add_argument(
        "--base-receipt",
        type=Path,
        help="the parent's " + derived_layer.BASE_RECEIPT,
    )
    parser.add_argument(
        "--toolchain-receipt",
        type=Path,
        help="the parent's " + derived_layer.TOOLCHAIN_RECEIPT,
    )
    parser.add_argument(
        "--parent-root",
        type=Path,
        help="exported parent root filesystem; default: read from the local parent image",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv[1:])
    try:
        require(
            bool(args.base_receipt) == bool(args.toolchain_receipt),
            "Supply both copied receipts or neither",
        )
        record = manifest()
        lock = derived_layer.load_lock(args.parent_lock)
        if not args.restack:
            require(
                lock["name"] == record["parent_release"]
                and lock["image_id"] == record["parent_image_id"],
                f"This layer derives from {record['parent_release']}, not {lock['name']}",
            )
        if args.payload is not None:
            read_source = payload_reader(args.payload, record)
        else:
            read_source = directory_reader(
                DEFAULT_SOURCES if args.sources is None else args.sources
            )
        fallback = (
            derived_layer.root_reader(args.parent_root)
            if args.parent_root
            else derived_layer.docker_reader(lock["image_id"])
        )
        read = (
            derived_layer.receipt_reader(
                args.base_receipt, args.toolchain_receipt, fallback
            )
            if args.base_receipt
            else fallback
        )
        result = derived_layer.prepare_layer(
            layer(read_source, record), lock, read, args.output
        )
    except (ValueError, OSError, KeyError, tarfile.TarError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
