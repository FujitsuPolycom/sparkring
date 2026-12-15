"""Give a SparkRing installer image the Phase 2C+2D DeepSeek-V4.1 B12X MoE and dense MXFP8 kernels.

The parent release, ``dev-20261016-sparkcache-4a17f1f5198e-status038``
(``sha256:f625053225d4...``), ships SparkRing's Oct-2026 monolithic ``b12x``
layout over ``nvidia-cutlass-dsl 4.7.0``, ``flashinfer-python 0.7.1``, and
``torch 2.13.0+cu130``. This layer backports four sets of pure-Python CuTe DSL
and Triton kernel improvements onto that parent without changing any compiled
extension, startup hook, or prepared-transport source:

- Pre-quantized MXFP8 input path (``ExecutionCapacity(input_format="mxfp8")``
  and ``prequantized_input=True``) for grouped dynamic W4A8 MX MoE (#140).
- Multi-CTA prequantized Triton route planning and dense MXFP8 multi-row
  ``quantize_c`` / ``k_alignment=64`` / SwiGLU-quant / residual / tail-64
  Q-RoPE epilogues (#146, MoE + dense MXFP8 + quantization only).
- W4A8 ``M128xN64`` Phase 1 and ``M128xN128`` Phase 2 atomic work stealing,
  6-bucket dispatch, and 128-bit vectorized Phase 2 epilogue with 16-byte
  alignment guard and 4-byte fallback (#168).
- SM121 ``tile_m=64`` cap for dynamic gated NVFP4 (#237).

All newly added leaf PTX intrinsics live in a new dedicated module
``b12x/_lib/ds41_moe_intrinsics.py`` (``inherited_sha256: null``) rather than
modifying ``b12x/_lib/intrinsics.py``, keeping this layer strictly disjoint from
parallel MLA/mHC attention layers and from ``derived_layer.TRANSPORT_SOURCES``.
Monolithic parent files (``b12x/_lib/dense_gemm.py``,
``b12x/moe/_shared/kernels/dynamic.py``, ``b12x/moe/_shared/kernels/w4a16/kernel.py``)
remain monolithic ``.py`` files so Python module resolution cannot be shadowed.

The source manifest (``runtime/images/compositions/ds41-moe-mxfp8/sources.json``)
pins every file's inherited SHA-256 (``null`` only for the new intrinsics
module), resulting SHA-256, and byte size. ``--sources`` defaults to the
committed payload tree ``runtime/images/compositions/ds41-moe-mxfp8/files``.
``/opt/sparkring/receipts/derived-ds41-moe-mxfp8.json`` records every file with
its inherited and resulting SHA-256.

``prepare``, ``record``, and ``build`` follow ``runtime/images/derived_layer.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from runtime.images import derived_layer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
COMPOSITION_DIR = ROOT / "runtime/images/compositions/ds41-moe-mxfp8"
MANIFEST = COMPOSITION_DIR / "sources.json"
DEFAULT_SOURCES = COMPOSITION_DIR / "files"
SCHEMA = "sparkring-source-payload/v1"
PACKAGES = ("b12x",)
PROVENANCE = "/opt/sparkring/receipts/derived-ds41-moe-mxfp8.json"
_SHA256 = re.compile(r"[0-9a-f]{64}")

# Paths reserved for parallel/disjoint layers or monolithic modules that must
# never be shadowed by subpackage directories.
DISJOINT_PREFIXES = (
    "b12x/attention/",
    "b12x/norm/",
    "b12x/comm/",
)
FORBIDDEN_PATHS = frozenset({
    "b12x/_lib/intrinsics.py",
})
MONOLITHIC_MODULE_STEMS = (
    "b12x/_lib/dense_gemm",
    "b12x/moe/_shared/kernels/dynamic",
    "b12x/moe/_shared/kernels/w4a16/kernel",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def manifest(path=None):
    """Load and validate the source manifest for the ds41-moe-mxfp8 layer."""
    path = MANIFEST if path is None else path
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    require(record.get("schema") == SCHEMA, f"{path} is not a {SCHEMA} manifest")
    require(
        record.get("site_packages") == derived_layer.SITE,
        "The manifest's site-packages directory differs from the derived layer's",
    )
    require(
        set(record.get("sources", {})) == set(PACKAGES),
        "The manifest must declare b12x reference sources only",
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
        rel_str = row["path"]
        relative = PurePosixPath(rel_str)
        require(
            not relative.is_absolute()
            and ".." not in relative.parts
            and "\\" not in rel_str
            and relative.parts[0] == row["package"]
            and row["package"] in PACKAGES
            and relative.suffix == ".py",
            "A source file is a Python file of the b12x package: " + rel_str,
        )
        target = derived_layer.SITE + rel_str
        require(
            target not in derived_layer.TRANSPORT_SOURCES,
            "The prepared transport verifies this B12X source; the layer must not write it: "
            + rel_str,
        )
        require(
            rel_str not in FORBIDDEN_PATHS,
            "This B12X path is reserved for disjoint composition; place new intrinsics in "
            "b12x/_lib/ds41_moe_intrinsics.py: " + rel_str,
        )
        require(
            not any(rel_str.startswith(prefix) for prefix in DISJOINT_PREFIXES),
            "This B12X subtree is outside the MoE/MXFP8 layer boundary: " + rel_str,
        )
        require(
            not any(rel_str.startswith(stem + "/") for stem in MONOLITHIC_MODULE_STEMS),
            "A subpackage path would shadow a monolithic parent .py module: " + rel_str,
        )
        require(
            row["inherited_sha256"] is None
            or _SHA256.fullmatch(row["inherited_sha256"] or ""),
            "inherited_sha256 is a SHA-256 or null: " + rel_str,
        )
        require(
            isinstance(row["sha256"], str)
            and _SHA256.fullmatch(row["sha256"])
            and row["sha256"] != row["inherited_sha256"],
            "sha256 is the derived file's SHA-256, differing from the parent's: "
            + rel_str,
        )
        require(
            type(row["bytes"]) is int and row["bytes"] > 0,
            "bytes is the derived file's size: " + rel_str,
        )
    transport_rows = record.get("transport_sources", [])
    require(isinstance(transport_rows, list), "transport_sources must be a list")
    for row in transport_rows:
        require(
            derived_layer.SITE + row["path"] in derived_layer.TRANSPORT_SOURCES,
            "transport_sources lists the B12X sources the prepared transport verifies: "
            + row["path"],
        )
    return record


def pins(record):
    """``{image path: (inherited SHA-256, resulting SHA-256)}`` for ``derived_layer.Layer``."""
    return {
        derived_layer.SITE + row["path"]: (row["inherited_sha256"], row["sha256"])
        for row in record["files"]
    }


def directory_reader(root=None):
    """Read pinned payload files under ``root`` at their site-packages paths."""
    root = Path(DEFAULT_SOURCES if root is None else root)

    def read(relative):
        path = root.joinpath(*PurePosixPath(relative).parts)
        require(
            path.is_file() and not path.is_symlink(),
            f"{relative} is not a regular file under {root}",
        )
        data = path.read_bytes()
        require(b"\r" not in data, f"{relative} contains CR line endings")
        return data

    return read


def layer(read_source=None, record=None):
    """Return the ``derived_layer.Layer`` pinned by ``record``."""
    record = manifest() if record is None else record

    def replace(read, receipt):
        del read, receipt
        require(read_source is not None, "Preparing this layer needs --sources")
        written = {}
        for row in record["files"]:
            data = read_source(row["path"])
            require(
                len(data) == row["bytes"]
                and hashlib.sha256(data).hexdigest() == row["sha256"],
                f"{row['path']} differs from the pinned ds41-moe-mxfp8 payload",
            )
            written[derived_layer.SITE + row["path"]] = data
        return written

    return derived_layer.Layer(
        name="ds41-moe-mxfp8",
        purpose=record["purpose"],
        replace=replace,
        provenance=PROVENANCE,
        pins=pins(record),
    )


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] != ["prepare"]:
        return derived_layer.main(layer(None), argv)
    parser = argparse.ArgumentParser(
        prog="derive_ds41_moe_mxfp8.py prepare",
        description="Write the ds41-moe-mxfp8 layer's build context; does not build.",
    )
    parser.add_argument(
        "--parent-lock",
        required=True,
        type=Path,
        help="installer lock of the parent image",
    )
    parser.add_argument(
        "--sources",
        type=Path,
        default=None,
        help="directory holding the pinned b12x files at their site-packages paths "
        "(default: runtime/images/compositions/ds41-moe-mxfp8/files)",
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
        require(
            lock["name"] == record["parent_release"]
            and lock["image_id"] == record["parent_image_id"],
            f"This layer derives from {record['parent_release']}, not {lock['name']}",
        )
        read_source = directory_reader(args.sources)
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
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
