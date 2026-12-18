"""The prebuilt relay marker that the Debian package ships; no compiler runs and nothing is downloaded here."""
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from scripts import build_deb

ROOT = Path(__file__).resolve().parents[1]
# The first 20 bytes of a 64-bit little-endian AArch64 executable, then a body.
MARKER = b"\x7fELF\x02\x01\x01" + bytes(9) + (2).to_bytes(2, "little") + (183).to_bytes(2, "little") + b"marker"
X86 = MARKER[:18] + (62).to_bytes(2, "little") + MARKER[20:]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def payload_with_source(tmp_path, **record):
    """An extracted source tree with the marker source and its record, the record's fields replaced by ``record``."""
    payload = tmp_path / "payload"
    for relative in (build_deb.MARKER_SOURCE, build_deb.MARKER_RECORD):
        (payload / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, payload / relative)
    path = payload / build_deb.MARKER_RECORD
    # The binary is unpublished unless ``record`` names one, whichever binary the committed record names.
    fields = {"binary_sha256": None, "download_url": None, **record}
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **fields}), encoding="utf-8")
    return payload, payload / build_deb.MARKER_SOURCE


def published(data=MARKER):
    return {"binary_sha256": sha(data), "download_url": "https://example.invalid/sparkring-relay-marker"}


def compiler(data=MARKER):
    calls = []

    def run(argv, check, cwd):
        calls.append((argv, cwd))
        Path(argv[argv.index("-o") + 1]).write_bytes(data)
        return SimpleNamespace(returncode=0)
    return run, calls


def test_the_committed_record_names_the_committed_marker_source():
    record = build_deb.marker_record(ROOT)
    assert record["source_sha256"] == sha((ROOT / build_deb.MARKER_SOURCE).read_bytes())
    assert (record["binary_sha256"] is None) == (record["download_url"] is None)


def test_the_release_build_compiles_on_an_arm64_host_with_gcc_and_the_rdma_headers(tmp_path):
    payload, source = payload_with_source(tmp_path)
    header = tmp_path / "mlx5dv.h"
    header.write_text("")
    run, calls = compiler()
    notes = []
    built = build_deb.relay_marker(payload, mode="require", run=run, which=lambda name: "/usr/bin/cc",
                                   header=header, machine=lambda: "aarch64", say=notes.append)
    # The relative source path keeps the build directory's name out of the binary.
    assert calls == [(["/usr/bin/cc", "-O2", "-Wall", "-Wextra", "-o", str(payload / build_deb.MARKER_PATH),
                       build_deb.MARKER_SOURCE, "-libverbs", "-lmlx5"], str(payload))]
    assert built == {"path": "bin/sparkring-relay-marker", "sha256": sha(MARKER),
                     "source_sha256": sha(source.read_bytes()), "origin": "compiled"}
    # The record names no published binary, so the build says to publish this one.
    assert "Publish it and record both digests" in notes[0]


def test_a_release_build_without_its_toolchain_or_on_another_architecture_is_an_error(tmp_path):
    payload, _ = payload_with_source(tmp_path)
    header = tmp_path / "mlx5dv.h"
    with pytest.raises(ValueError, match="Release build: .*a C compiler \\(gcc\\) and the rdma-core headers"):
        build_deb.relay_marker(payload, mode="require", which=lambda name: None, header=header,
                               machine=lambda: "aarch64")
    header.write_text("")
    with pytest.raises(ValueError, match="compiled for arm64 on an arm64 host, and this host is x86_64"):
        build_deb.relay_marker(payload, mode="require", which=lambda name: "/usr/bin/cc", header=header,
                               machine=lambda: "x86_64")
    with pytest.raises(ValueError, match="produced no binary"):
        build_deb.relay_marker(payload, mode="require", run=lambda argv, check, cwd: None,
                               which=lambda name: "/usr/bin/cc", header=header, machine=lambda: "aarch64")
    with pytest.raises(ValueError, match="not a 64-bit ARM"):
        build_deb.relay_marker(payload, mode="require", run=compiler(X86)[0], which=lambda name: "/usr/bin/cc",
                               header=header, machine=lambda: "aarch64")


def test_a_release_build_keeps_the_published_binary_of_its_source(tmp_path):
    payload, _ = payload_with_source(tmp_path, **published())
    header = tmp_path / "mlx5dv.h"
    header.write_text("")
    notes = []
    built = build_deb.relay_marker(payload, mode="require", run=compiler()[0], which=lambda name: "/usr/bin/cc",
                                   header=header, machine=lambda: "aarch64", say=notes.append)
    assert built["origin"] == "compiled" and built["sha256"] == sha(MARKER) and notes == []
    with pytest.raises(ValueError, match="differs from the binary .* publishes for this source"):
        build_deb.relay_marker(payload, mode="require", run=compiler(MARKER + b"2")[0],
                               which=lambda name: "/usr/bin/cc", header=header, machine=lambda: "aarch64")


def test_the_default_build_downloads_the_published_binary_and_checks_it(tmp_path):
    payload, source = payload_with_source(tmp_path, **published())
    seen = []

    def download(url):
        seen.append(url)
        return MARKER
    built = build_deb.relay_marker(payload, download=download, run=lambda *a, **k: pytest.fail("compiled"))
    assert seen == ["https://example.invalid/sparkring-relay-marker"]
    assert built == {"path": "bin/sparkring-relay-marker", "sha256": sha(MARKER),
                     "source_sha256": sha(source.read_bytes()), "origin": "published"}
    assert (payload / build_deb.MARKER_PATH).read_bytes() == MARKER
    with pytest.raises(ValueError, match="has sha256 .*, not the published"):
        build_deb.relay_marker(payload, download=lambda url: MARKER + b"x")
    with pytest.raises(ValueError, match="Could not download the published relay marker .*--relay-marker-binary"):
        build_deb.relay_marker(payload, download=lambda url: (_ for _ in ()).throw(OSError("offline")))


def test_the_default_build_without_a_published_binary_for_its_source_is_an_error(tmp_path):
    payload, _ = payload_with_source(tmp_path)
    with pytest.raises(ValueError, match="names no published binary.*--relay-marker require.*--relay-marker-binary"):
        build_deb.relay_marker(payload, download=lambda url: pytest.fail("downloaded"))
    payload, _ = payload_with_source(tmp_path / "changed", source_sha256="0" * 64, **published())
    with pytest.raises(ValueError, match="names the binary of another marker source"):
        build_deb.relay_marker(payload, download=lambda url: pytest.fail("downloaded"))


def test_a_named_binary_must_be_the_published_one_when_the_record_names_one(tmp_path):
    binary = tmp_path / "sparkring-relay-marker"
    binary.write_bytes(MARKER)
    payload, _ = payload_with_source(tmp_path / "unpublished")
    notes = []
    built = build_deb.relay_marker(payload, binary=binary, say=notes.append)
    assert built["origin"] == "supplied" and "Publish it" in notes[0]
    payload, _ = payload_with_source(tmp_path / "published", **published())
    assert build_deb.relay_marker(payload, binary=binary)["origin"] == "published"
    payload, _ = payload_with_source(tmp_path / "other", **published(MARKER + b"2"))
    with pytest.raises(ValueError, match="is not the relay marker .* publishes"):
        build_deb.relay_marker(payload, binary=binary)
    binary.write_bytes(X86)
    payload, _ = payload_with_source(tmp_path / "x86")
    with pytest.raises(ValueError, match="not a 64-bit ARM"):
        build_deb.relay_marker(payload, binary=binary)


def test_skip_builds_no_marker_and_other_modes_are_refused(tmp_path):
    payload, _ = payload_with_source(tmp_path)
    assert build_deb.relay_marker(payload, mode="skip") is None
    with pytest.raises(ValueError, match="leave out --relay-marker-binary"):
        build_deb.relay_marker(payload, mode="skip", binary=tmp_path / "marker")
    with pytest.raises(ValueError, match="prebuilt, require or skip"):
        build_deb.relay_marker(payload, mode="auto")
    record = payload / build_deb.MARKER_RECORD
    record.write_text(json.dumps({**json.loads(record.read_text()), "binary_sha256": "ab" * 32}))
    with pytest.raises(ValueError, match="both set or both null"):
        build_deb.relay_marker(payload, download=lambda url: MARKER)


def test_the_package_records_the_marker_and_the_build_writes_it_beside_the_package(tmp_path, monkeypatch):
    import tarfile
    source = tmp_path / "source.tar"
    # The record with an unpublished binary, whichever binary the committed record names.
    unpublished = tmp_path / "relay-marker-artifact.json"
    unpublished.write_text(json.dumps({**json.loads((ROOT / build_deb.MARKER_RECORD).read_text(encoding="utf-8")),
                                       "binary_sha256": None, "download_url": None}), encoding="utf-8")
    with tarfile.open(source, "w") as tar:
        for relative in ("packaging/debian", build_deb.MARKER_SOURCE):
            tar.add(ROOT / relative, arcname=relative)
        tar.add(unpublished, arcname=build_deb.MARKER_RECORD)
    binary = tmp_path / "marker"
    binary.write_bytes(MARKER)
    seen = {}

    def run(argv, **kwargs):
        if argv[:2] == ["git", "archive"]:
            shutil.copyfile(source, argv[argv.index("-o") + 1])
        elif "bundle" in argv:
            Path(argv[argv.index("create") + 1]).write_bytes(b"bundle")
        elif argv[0] == "dpkg-deb":
            payload = Path(argv[-2]) / "usr/lib/sparkring"
            seen["record"] = json.loads((payload / "distribution.json").read_text())
            seen["binary"] = (payload / build_deb.MARKER_PATH).read_bytes()
            Path(argv[-1]).write_bytes(b"deb")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(build_deb.distribution, "identity", lambda root: "a" * 40)
    monkeypatch.setattr(build_deb, "subprocess", SimpleNamespace(run=run, check_output=lambda *a, **k: "1790000000\n"))
    result = build_deb.build(tmp_path, tmp_path / "dist", version="1.0", marker_binary=binary)
    source_sha256 = sha((ROOT / build_deb.MARKER_SOURCE).read_bytes())
    assert seen["binary"] == MARKER
    assert seen["record"]["relay_marker"] == {"path": "bin/sparkring-relay-marker", "sha256": sha(MARKER),
                                              "source_sha256": source_sha256, "origin": "supplied"}
    # The marker is not a source file: distribution.installed verifies the source tree only.
    assert build_deb.MARKER_PATH not in seen["record"]["files"]
    asset = tmp_path / "dist" / f"sparkring-relay-marker-{source_sha256[:12]}-arm64"
    assert result["relay_marker"]["asset"] == str(asset) and asset.read_bytes() == MARKER
    assert asset.with_name(asset.name + ".sha256").read_text() == f"{sha(MARKER)}  {asset.name}\n"


def test_the_marker_keeps_the_destination_command_line_and_adds_the_source_port_mode():
    text = (ROOT / build_deb.MARKER_SOURCE).read_text(encoding="utf-8")
    for option in ('{"device", required_argument', '{"rule", required_argument', '{"source-port", required_argument',
                   '{"run-seconds", required_argument', '{"managed", no_argument'):
        assert option in text
    # A destination rule outranks the source-port rule when both match a packet.
    assert "create_matcher(context, mask, 0)" in text and "create_matcher(context, source_mask, 1)" in text


def test_the_package_file_and_its_checksum_line_keep_their_name_as_a_github_release_asset(tmp_path, monkeypatch):
    """GitHub writes ``~`` in an asset name as ``.``; the file name already has ``.``, the package version ``~``."""
    import tarfile
    source = tmp_path / "source.tar"
    with tarfile.open(source, "w") as tar:
        tar.add(ROOT / "packaging/debian", arcname="packaging/debian")
    seen = {}

    def run(argv, **kwargs):
        if argv[:2] == ["git", "archive"]:
            shutil.copyfile(source, argv[argv.index("-o") + 1])
        elif "bundle" in argv:
            Path(argv[argv.index("create") + 1]).write_bytes(b"bundle")
        elif argv[0] == "dpkg-deb":
            seen["control"] = (Path(argv[-2]) / "DEBIAN/control").read_text(encoding="utf-8")
            Path(argv[-1]).write_bytes(b"deb")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(build_deb.distribution, "identity", lambda root: "a" * 40)
    monkeypatch.setattr(build_deb, "subprocess", SimpleNamespace(run=run, check_output=lambda *a, **k: "1790000000\n"))
    result = build_deb.build(tmp_path, tmp_path / "dist", marker="skip")
    package = Path(result["path"])
    assert result["version"] == "0.1.0~dev.1790000000+gitaaaaaaaaaaaa"
    assert "Version: 0.1.0~dev.1790000000+gitaaaaaaaaaaaa\n" in seen["control"]
    assert package.name == "sparkring_0.1.0.dev.1790000000+gitaaaaaaaaaaaa_arm64.deb"
    checksum = package.with_name(package.name + ".sha256").read_text(encoding="utf-8")
    assert checksum == f"{sha(b'deb')}  {package.name}\n" and "~" not in checksum


def test_checksum_files_survive_github_release_asset_renaming(tmp_path, monkeypatch):
    """The package and relay-marker checksum files name themselves correctly after GitHub renames ~ to . in asset names."""
    import tarfile
    source = tmp_path / "source.tar"
    unpublished = tmp_path / "relay-marker-artifact.json"
    unpublished.write_text(json.dumps({**json.loads((ROOT / build_deb.MARKER_RECORD).read_text(encoding="utf-8")),
                                       "binary_sha256": None, "download_url": None}), encoding="utf-8")
    with tarfile.open(source, "w") as tar:
        for relative in ("packaging/debian", build_deb.MARKER_SOURCE):
            tar.add(ROOT / relative, arcname=relative)
        tar.add(unpublished, arcname=build_deb.MARKER_RECORD)
    binary = tmp_path / "marker"
    binary.write_bytes(MARKER)

    def run(argv, **kwargs):
        if argv[:2] == ["git", "archive"]:
            shutil.copyfile(source, argv[argv.index("-o") + 1])
        elif "bundle" in argv:
            Path(argv[argv.index("create") + 1]).write_bytes(b"bundle")
        elif argv[0] == "dpkg-deb":
            Path(argv[-1]).write_bytes(b"package-content")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(build_deb.distribution, "identity", lambda root: "a" * 40)
    monkeypatch.setattr(build_deb, "subprocess", SimpleNamespace(run=run, check_output=lambda *a, **k: "1790000000\n"))
    result = build_deb.build(tmp_path, tmp_path / "dist", version="2.0~dev+marker", marker_binary=binary)

    # Verify package checksum file can be verified
    package = Path(result["path"])
    checksum_file = package.with_suffix(".deb.sha256")
    content = checksum_file.read_text(encoding="utf-8").strip()
    hash_value, filename = content.split("  ")
    assert filename == package.name
    assert filename.count(".") >= 2  # At least package name and extension separated by dots
    assert "~" not in filename, "Package filename should not contain ~"
    assert "~" not in content.split("\n")[-1], "Checksum line should not reference ~ in filename"

    # Verify relay marker checksum file can be verified
    if result.get("relay_marker") and result["relay_marker"].get("asset"):
        asset_path = Path(result["relay_marker"]["asset"])
        asset_checksum = asset_path.with_suffix(".sha256" if asset_path.suffix != ".sha256" else ".sha256")
        asset_checksum_content = asset_checksum.read_text(encoding="utf-8").strip()
        asset_hash, asset_filename = asset_checksum_content.split("  ")
        assert asset_filename == asset_path.name
        assert "~" not in asset_filename, "Relay marker filename should not contain ~"


def test_default_build_stages_slim_runtime_manifest_and_excludes_performance_and_bundle(tmp_path, monkeypatch):
    import io
    import tarfile

    source = tmp_path / "source.tar"
    with tarfile.open(source, "w") as tar:
        tar.add(ROOT / "packaging/debian", arcname="packaging/debian")
        for name, data in (
            ("recipes.json", b'{"schema": "sparkring-recipe-repo/v1"}\n'),
            ("runtime/common/example.py", b"# runtime code\n"),
            ("runtime/common/test_example.py", b"# unit test\n"),
            ("scripts/example_test.py", b"# suffix test\n"),
            ("spark_transport/conftest.py", b"# pytest conftest\n"),
            ("spark_transport/tests/test_probe.py", b"# tests dir\n"),
            ("spark_transport/sircl/tests/helpers.py", b"# nested tests dir\n"),
            ("spark_transport/libsircl/README.md", b"# libsircl\n"),
            ("profiles/catalog.json", b"{}\n"),
            ("runtime/releases/installer-releases.json", b"{}\n"),
            ("runtime/releases/installer-capabilities.json", b"{}\n"),
            ("runtime/releases/dev-20261016/installer-image.json", b"{}\n"),
            ("runtime/releases/shared-2026.09.3/sources/vllm.patch", b"historical patch\n"),
            ("runtime/releases/glm53-dflash-sircl-overlay/overlay.tar.gz", b"gzblob"),
            ("runtime/sparkring/sbom.spdx.json.gz", b"sbomblob"),
            ("performance/records/big-dump.json", b"benchmark dump\n"),
            ("performance/records/glm53-flash/r33-image020-tp4-dcp4-sparkcache-20260911.md", b"# r33\n"),
            ("runtime/releases/shared-2026.09.3/sources/manifest.json", b"{}\n"),
            ("runtime/releases/glm53-spark-mtp3-managed-mesh-tp4/compatibility-sources.tar.gz", b"compat"),
            ("docs/operations/install.md", b"# install\n"),
            ("docs/operations/deepseek-0731.md", b"# ds0731\n"),
            ("docs/architecture/overview.md", b"# doc\n"),
        ):
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

    def run_build(include_bundle, out_dir):
        seen = {"bundle_called": False}

        def run(argv, **kwargs):
            if argv[:2] == ["git", "archive"]:
                shutil.copyfile(source, argv[argv.index("-o") + 1])
            elif "bundle" in argv:
                seen["bundle_called"] = True
                Path(argv[argv.index("create") + 1]).write_bytes(b"git-bundle-bytes")
            elif argv[0] == "dpkg-deb":
                payload = Path(argv[-2]) / "usr/lib/sparkring"
                seen["record"] = json.loads((payload / "distribution.json").read_text(encoding="utf-8"))
                seen["has_bundle"] = (payload / "source.bundle").exists()
                seen["verified"] = build_deb.distribution.installed(payload)
                Path(argv[-1]).write_bytes(b"deb")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        monkeypatch.setattr(build_deb.distribution, "identity", lambda root: "a" * 40)
        monkeypatch.setattr(build_deb, "subprocess", SimpleNamespace(run=run, check_output=lambda *a, **k: "1790000000\n"))
        build_deb.build(tmp_path, out_dir, version="1.0", marker="skip", include_source_bundle=include_bundle)
        return seen

    # Default slim build: excludes performance/, historical release payloads, .gz archives, and source.bundle.
    slim = run_build(False, tmp_path / "dist-slim")
    assert slim["bundle_called"] is False
    assert slim["has_bundle"] is False
    assert "bundle_sha256" not in slim["record"]
    assert slim["verified"]["revision"] == "a" * 40
    slim_files = set(slim["record"]["files"])
    assert "recipes.json" in slim_files
    assert "runtime/common/example.py" in slim_files
    assert "spark_transport/libsircl/README.md" in slim_files
    assert "profiles/catalog.json" in slim_files
    assert "runtime/releases/installer-releases.json" in slim_files
    assert "runtime/releases/installer-capabilities.json" in slim_files
    assert "runtime/releases/dev-20261016/installer-image.json" in slim_files
    assert "docs/operations/install.md" in slim_files
    assert "docs/operations/deepseek-0731.md" in slim_files
    assert "runtime/releases/shared-2026.09.3/sources/manifest.json" in slim_files
    assert "performance/records/glm53-flash/r33-image020-tp4-dcp4-sparkcache-20260911.md" in slim_files
    assert "runtime/releases/glm53-spark-mtp3-managed-mesh-tp4/compatibility-sources.tar.gz" in slim_files
    assert "runtime/common/test_example.py" not in slim_files
    assert "scripts/example_test.py" not in slim_files
    assert "spark_transport/conftest.py" not in slim_files
    assert "spark_transport/tests/test_probe.py" not in slim_files
    assert "spark_transport/sircl/tests/helpers.py" not in slim_files
    assert "performance/records/big-dump.json" not in slim_files
    assert "runtime/releases/shared-2026.09.3/sources/vllm.patch" not in slim_files
    assert "runtime/releases/glm53-dflash-sircl-overlay/overlay.tar.gz" not in slim_files
    assert "runtime/sparkring/sbom.spdx.json.gz" not in slim_files
    assert "docs/architecture/overview.md" not in slim_files

    # Opt-in --include-source-bundle: retains full archive (including tests and performance/) and source.bundle.
    full = run_build(True, tmp_path / "dist-full")
    assert full["bundle_called"] is True
    assert full["has_bundle"] is True
    assert full["record"]["bundle_sha256"] == sha(b"git-bundle-bytes")
    assert full["verified"]["revision"] == "a" * 40
    full_files = set(full["record"]["files"])
    assert "runtime/common/test_example.py" in full_files
    assert "scripts/example_test.py" in full_files
    assert "spark_transport/conftest.py" in full_files
    assert "spark_transport/tests/test_probe.py" in full_files
    assert "spark_transport/sircl/tests/helpers.py" in full_files
    assert "performance/records/big-dump.json" in full_files
    assert "runtime/releases/shared-2026.09.3/sources/vllm.patch" in full_files


def test_cli_include_source_bundle_flag_forwards_to_build(tmp_path, monkeypatch):
    captured = {}

    def fake_build(root, output, *, version=None, marker="prebuilt", marker_binary=None,
                   include_source_bundle=False):
        captured["include_source_bundle"] = include_source_bundle
        return {"path": str(output / "fake.deb")}

    monkeypatch.setattr(build_deb, "build", fake_build)
    assert build_deb.main(["--output", str(tmp_path), "--relay-marker", "skip"]) == 0
    assert captured["include_source_bundle"] is False
    assert build_deb.main(["--output", str(tmp_path), "--relay-marker", "skip", "--include-source-bundle"]) == 0
    assert captured["include_source_bundle"] is True


@pytest.mark.parametrize(("raw", "expected"), [
    ("v0.1.0", "0.1.0"),
    ("0.1.0", "0.1.0"),
    ("v0.1.0-rc.1", "0.1.0~rc.1"),
    ("0.1.0-rc.1", "0.1.0~rc.1"),
    ("0.1.0-alpha.2", "0.1.0~alpha.2"),
    ("v0.1.0-beta.1+build.42", "0.1.0~beta.1+build.42"),
    ("0.1.0~rc.1", "0.1.0~rc.1"),
    ("2026.10.5", "2026.10.5"),
    ("v2026.10.5", "2026.10.5"),
    ("0.1.0~dev.1790000000+gitaaaaaaaaaaaa", "0.1.0~dev.1790000000+gitaaaaaaaaaaaa"),
    ("1.0", "1.0"),
])
def test_normalize_debian_version_accepts_semver_tags_and_calver(raw, expected):
    assert build_deb.normalize_debian_version(raw) == expected


@pytest.mark.parametrize("bad", [
    "",
    "   ",
    "v",
    "abc",
    "0.1.0-1",
    "1.0-2",
    "1:0.1.0",
    "0.1.0-rc.",
    "0.1.0-rc..1",
    "0.1.0-rc.1-2",
    "0.1.0 -rc.1",
    "0.1.0-rc.1+",
    None,
])
def test_normalize_debian_version_rejects_invalid_strings_and_revision_suffixes(bad):
    with pytest.raises(ValueError, match="Debian upstream version"):
        build_deb.normalize_debian_version(bad)


def test_build_normalizes_semver_prerelease_tag_for_control_and_filename(tmp_path, monkeypatch):
    import tarfile

    source = tmp_path / "source.tar"
    with tarfile.open(source, "w") as tar:
        tar.add(ROOT / "packaging/debian", arcname="packaging/debian")
    seen = {}

    def run(argv, **kwargs):
        if argv[:2] == ["git", "archive"]:
            shutil.copyfile(source, argv[argv.index("-o") + 1])
        elif argv[0] == "dpkg-deb":
            seen["control"] = (Path(argv[-2]) / "DEBIAN/control").read_text(encoding="utf-8")
            seen["dist"] = json.loads((Path(argv[-2]) / "usr/lib/sparkring/distribution.json").read_text(encoding="utf-8"))
            Path(argv[-1]).write_bytes(b"deb")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(build_deb.distribution, "identity", lambda root: "a" * 40)
    monkeypatch.setattr(build_deb, "subprocess", SimpleNamespace(run=run, check_output=lambda *a, **k: "1790000000\n"))
    result = build_deb.build(tmp_path, tmp_path / "dist", version="v0.1.0-rc.1", marker="skip")
    assert result["version"] == "0.1.0~rc.1"
    assert Path(result["path"]).name == "sparkring_0.1.0.rc.1_arm64.deb"
    assert "Version: 0.1.0~rc.1\n" in seen["control"]
    assert seen["dist"]["version"] == "0.1.0~rc.1"


def test_dpkg_version_ordering_for_semver_prerelease_and_calver_transition():
    import subprocess
    import sys

    if not sys.platform.startswith("linux") or shutil.which("dpkg") is None:
        pytest.skip("dpkg is only available on Debian/Ubuntu Linux")
    rc1 = build_deb.normalize_debian_version("v0.1.0-rc.1")
    alpha2 = build_deb.normalize_debian_version("0.1.0-alpha.2")
    final = build_deb.normalize_debian_version("v0.1.0")
    calver = build_deb.normalize_debian_version("2026.10.5")
    dev = "0.1.0~dev.1790000000+gitaaaaaaaaaaaa"
    for older, newer in ((alpha2, rc1), (dev, rc1), (rc1, final), (final, calver)):
        assert subprocess.run(["dpkg", "--compare-versions", older, "lt", newer]).returncode == 0


def test_slim_runtime_manifest_covers_every_catalog_profile():
    from runtime.common import profiles

    if not (ROOT / "profiles" / "catalog.json").is_file():
        pytest.skip("In-repo profiles catalog is absent")
    missing = []
    for pid in sorted(profiles.catalog(ROOT)):
        profile, release = profiles.load(pid, root=ROOT)
        refs = [
            ("guide", profile["guide"]),
            ("configuration", profile["configuration"]["path"]),
            ("release", profile["release"]),
        ]
        if profile["launcher"]["kind"] != "guide":
            refs.append(("launcher", profile["launcher"]["path"]))
            if profile["launcher"].get("receipt"):
                refs.append(("receipt", profile["launcher"]["receipt"]))
        for item in release["inputs"]:
            refs.append(("release_input", item["path"]))
        if isinstance(release["image"], dict) and "configuration_runtime" in release["image"]:
            refs.append(("configuration_runtime", release["image"]["configuration_runtime"]))
        for kind, rel in refs:
            if not build_deb.is_runtime_manifest_path(rel):
                missing.append((pid, kind, rel))
    assert missing == [], f"Slim .deb manifest omits files required by profiles: {missing}"


def test_slim_runtime_manifest_includes_acceptance_harness_without_tests_or_fakes():
    for required in (
        "performance/__init__.py",
        "performance/harnesses/__init__.py",
        "performance/harnesses/acceptance/__init__.py",
        "performance/harnesses/acceptance/accept_profile.py",
        "performance/harnesses/acceptance/checks.py",
        "performance/harnesses/acceptance/install.py",
        "performance/harnesses/acceptance/profile_info.py",
        "performance/harnesses/acceptance/record.py",
        "performance/harnesses/acceptance/runners.py",
        "performance/harnesses/acceptance/throughput.py",
    ):
        assert build_deb.is_runtime_manifest_path(required), required
    for excluded in (
        "performance/harnesses/acceptance/test_checks.py",
        "performance/harnesses/acceptance/fakes.py",
        "performance/harnesses/acceptance/README.md",
        "performance/records/big-dump.json",
    ):
        assert not build_deb.is_runtime_manifest_path(excluded), excluded


def test_slim_runtime_manifest_covers_performance_imports_from_shipped_modules():
    import ast

    missing = []
    for top in ("runtime", "scripts", "performance/harnesses"):
        for path in sorted((ROOT / top).rglob("*.py")):
            rel = path.relative_to(ROOT).as_posix()
            if not build_deb.is_runtime_manifest_path(rel):
                continue
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=rel)
            for node in ast.walk(tree):
                targets = []
                if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                    if node.module == "performance" or node.module.startswith("performance."):
                        base = node.module.replace(".", "/")
                        targets.extend(f"{base}/{alias.name}.py" for alias in node.names if alias.name != "*")
                        targets.append(f"{base}/__init__.py")
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "performance" or alias.name.startswith("performance."):
                            base = alias.name.replace(".", "/")
                            targets.append(f"{base}.py" if (ROOT / f"{base}.py").is_file() else f"{base}/__init__.py")
                for target in targets:
                    if (ROOT / target).is_file() and not build_deb.is_runtime_manifest_path(target):
                        missing.append((rel, node.lineno, target))
    assert missing == [], f"Slim .deb omits performance modules imported at runtime: {missing}"

