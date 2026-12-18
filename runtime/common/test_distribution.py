import json

import pytest

from runtime.common import distribution


def test_installed_source_and_bundle_are_verified_without_git(tmp_path):
    (tmp_path / "source.py").write_text("# fixture\n")
    (tmp_path / "source.bundle").write_bytes(b"fixture bundle")
    record = {"schema": "sparkring-distribution/v1", "revision": "a" * 40,
              "files": {"source.py": distribution.digest(tmp_path / "source.py")},
              "bundle_sha256": distribution.digest(tmp_path / "source.bundle")}
    (tmp_path / "distribution.json").write_text(json.dumps(record))
    assert distribution.identity(tmp_path) == "a" * 40
    distribution.bundle(tmp_path, tmp_path / "copy.bundle")
    assert (tmp_path / "copy.bundle").read_bytes() == b"fixture bundle"
    (tmp_path / "source.py").write_text("# changed\n")
    with pytest.raises(ValueError, match="file differs"):
        distribution.identity(tmp_path)


def test_installed_slim_manifest_verifies_without_source_bundle(tmp_path):
    (tmp_path / "source.py").write_text("# slim fixture\n")
    marker_dir = tmp_path / "bin"
    marker_dir.mkdir()
    marker = marker_dir / "sparkring-relay-marker"
    marker.write_bytes(b"marker-bytes")
    record = {
        "schema": "sparkring-distribution/v1",
        "revision": "b" * 40,
        "files": {"source.py": distribution.digest(tmp_path / "source.py")},
        "relay_marker": {"path": "bin/sparkring-relay-marker", "sha256": distribution.digest(marker)},
    }
    (tmp_path / "distribution.json").write_text(json.dumps(record))
    assert distribution.identity(tmp_path) == "b" * 40
    # Deterministic gzipped tar archive emitted for slim installs.
    b1 = tmp_path / "out1.bundle"
    b2 = tmp_path / "out2.bundle"
    distribution.bundle(tmp_path, b1)
    distribution.bundle(tmp_path, b2)
    assert distribution.is_slim_archive(b1)
    assert b1.read_bytes() == b2.read_bytes()
    extracted = distribution.extract_slim_archive(b1, tmp_path / "extracted", "b" * 40)
    assert (extracted / "source.py").read_text() == "# slim fixture\n"
    assert (extracted / "bin/sparkring-relay-marker").read_bytes() == b"marker-bytes"
    # __pycache__/*.pyc is permitted, non-.pyc or extra files/tampering/wrong revision are refused.
    pycache = extracted / "__pycache__"
    pycache.mkdir()
    (pycache / "source.cpython-312.pyc").write_bytes(b"pyc")
    distribution.verify_slim_tree(extracted, "b" * 40)
    with pytest.raises(ValueError, match="revision mismatch"):
        distribution.verify_slim_tree(extracted, "c" * 40)
    extra = extracted / "extra.py"
    extra.write_text("# bad\n")
    with pytest.raises(ValueError, match="Unexpected file"):
        distribution.verify_slim_tree(extracted, "b" * 40)
    extra.unlink()
    (extracted / "source.py").write_text("# tampered\n")
    with pytest.raises(ValueError, match="file differs"):
        distribution.verify_slim_tree(extracted, "b" * 40)
    # Dropping an unrecorded source.bundle into a slim install fails verification.
    (tmp_path / "source.bundle").write_bytes(b"unrecorded")
    with pytest.raises(ValueError, match="unrecorded"):
        distribution.identity(tmp_path)
