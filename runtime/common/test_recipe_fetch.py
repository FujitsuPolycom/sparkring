"""Offline tests for stdlib-only recipe tarball fetching, caching, safety, and airgap bundling."""
from __future__ import annotations

import contextlib
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import shutil
import tarfile
import threading
import urllib.parse
import urllib.request

import pytest

from runtime.common import recipe_fetch, recipe_source
from scripts import validate_recipes

CORE_ROOT = recipe_source.CORE_ROOT
FIXTURE_ROOT = CORE_ROOT / "runtime/common/fixtures/recipe_repo"


def _make_recipe_tarball(source_dir: Path, *, prefix: str = "") -> bytes:
    """Build a deterministic gzip tarball from ``source_dir`` with an optional top-level directory."""
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=6, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
            if prefix:
                dir_info = tarfile.TarInfo(name=prefix)
                dir_info.type = tarfile.DIRTYPE
                dir_info.mode = 0o755
                dir_info.mtime = 0
                tar.addfile(dir_info)
            for path in sorted(source_dir.rglob("*")):
                if not path.is_file():
                    continue
                rel = path.relative_to(source_dir).as_posix()
                arcname = f"{prefix}/{rel}" if prefix else rel
                data = path.read_bytes()
                info = tarfile.TarInfo(name=arcname)
                info.size = len(data)
                info.mode = 0o644
                info.mtime = 0
                tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


@contextlib.contextmanager
def _mock_tarball_server(routes: dict[str, bytes]):
    """Run a local loopback HTTP server and return ``(opener, hits)`` mapping https://github.com/... to it."""
    hits: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            hits.append(self.path)
            payload = routes.get(self.path)
            if payload is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/gzip")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def opener(url: str, *, timeout: float = 10.0):
        parsed = urllib.parse.urlsplit(url)
        local_url = f"http://127.0.0.1:{port}{parsed.path}"
        if parsed.query:
            local_url += f"?{parsed.query}"
        return urllib.request.urlopen(local_url, timeout=timeout)

    try:
        yield opener, hits
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_repo_pin_loads_populated_release():
    pin = recipe_fetch.load_pin(CORE_ROOT)
    assert pin["schema"] == recipe_fetch.PIN_SCHEMA
    assert pin["repository"] == "https://github.com/FujitsuPolycom/sparkring-recipes"
    assert pin["tag"] == "v0.1.0-recipes.1"
    assert recipe_fetch.is_pin_populated(pin) is True
    assert re.fullmatch(r"[0-9a-f]{40}", pin["commit"])
    assert re.fullmatch(r"[0-9a-f]{64}", pin["tarball_sha256"])
    assert pin["tarball_url"].startswith("https://github.com/FujitsuPolycom/sparkring-recipes/")


def test_fetch_pinned_refuses_unpopulated_pin(tmp_path):
    fake_core = tmp_path / "unpinned_core"
    pin_file = fake_core / "runtime/common/recipe-pin.json"
    pin_file.parent.mkdir(parents=True)
    pin_file.write_text(
        json.dumps(
            {
                "schema": recipe_fetch.PIN_SCHEMA,
                "repository": "https://github.com/FujitsuPolycom/sparkring-recipes",
                "tag": "v0.1.0-recipes.1",
                "commit": None,
                "tarball_url": None,
                "tarball_sha256": None,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    pin = recipe_fetch.load_pin(fake_core)
    assert pin["commit"] is None
    assert pin["tarball_sha256"] is None
    assert not recipe_fetch.is_pin_populated(pin)

    with pytest.raises(ValueError, match="Refusing unpinned remote fetch"):
        recipe_fetch.fetch_pinned(core_root=fake_core, cache_dir=tmp_path / "cache")


def test_validate_pin_rejects_invalid_documents():
    base = {
        "schema": recipe_fetch.PIN_SCHEMA,
        "repository": "https://github.com/FujitsuPolycom/sparkring-recipes",
        "tag": "v0.1.0-recipes.1",
        "commit": "a" * 40,
        "tarball_url": "https://github.com/FujitsuPolycom/sparkring-recipes/releases/download/v0.1.0-recipes.1/recipes.tar.gz",
        "tarball_sha256": "b" * 64,
    }
    validated = recipe_fetch.validate_pin(base)
    assert recipe_fetch.is_pin_populated(validated)

    for field, bad_value, match in (
        ("schema", "sparkring-recipe-pin/v99", "expected schema"),
        ("repository", "http://github.com/FujitsuPolycom/sparkring-recipes", "https://"),
        ("tag", "main", "moving branch"),
        ("commit", "not-a-sha", "40-character"),
        ("tarball_sha256", "short", "64-character"),
        ("tarball_url", "file:///etc/passwd", "https://"),
    ):
        with pytest.raises(ValueError, match=match):
            recipe_fetch.validate_pin({**base, field: bad_value})

    with pytest.raises(ValueError, match="unsupported pin fields"):
        recipe_fetch.validate_pin({**base, "extra": 1})


def test_normalize_repo_and_url_ssrf_boundaries():
    assert recipe_fetch.normalize_repo("FujitsuPolycom/sparkring-recipes") == (
        "https://github.com/FujitsuPolycom/sparkring-recipes"
    )
    assert recipe_fetch.normalize_repo("FujitsuPolycom/sparkring-recipes.git") == (
        "https://github.com/FujitsuPolycom/sparkring-recipes"
    )
    assert recipe_fetch.normalize_repo("https://github.com/FujitsuPolycom/sparkring-recipes.git/") == (
        "https://github.com/FujitsuPolycom/sparkring-recipes"
    )
    assert recipe_fetch.normalize_repo("https://git.example.com/org/recipes") == (
        "https://git.example.com/org/recipes"
    )

    bad_repos = (
        "",
        "   ",
        "http://github.com/FujitsuPolycom/sparkring-recipes",
        "file:///tmp/sparkring-recipes",
        "ssh://git@github.com/FujitsuPolycom/sparkring-recipes",
        "https://user:pw@github.com/FujitsuPolycom/sparkring-recipes",
        "https://github.com/owner/repo?token=abc",
        "https://github.com/owner/repo#frag",
        "https://github.com/owner/../evil",
        "https://localhost/owner/repo",
        "https://127.0.0.1/owner/repo",
        "https://169.254.169.254/latest/meta-data",
        "https://[::1]/owner/repo",
        "https://0.0.0.0/owner/repo",
        "owner/repo\nInjected",
        "owner/repo\x00bad",
        "only-one-segment",
        "../escape",
    )
    for bad in bad_repos:
        with pytest.raises(ValueError):
            recipe_fetch.normalize_repo(bad)


def test_validate_ref_pinned_vs_moving_branch():
    assert recipe_fetch.validate_ref("v0.1.0-recipes.1") == ("tag", "v0.1.0-recipes.1")
    assert recipe_fetch.validate_ref("v2026.10.5-recipes.1") == ("tag", "v2026.10.5-recipes.1")
    assert recipe_fetch.validate_ref("2026.10.5") == ("tag", "2026.10.5")
    assert recipe_fetch.validate_ref("A" * 40) == ("commit", "a" * 40)

    for moving in ("main", "master", "develop", "feat/recipes", "HEAD"):
        with pytest.raises(ValueError, match="--allow-unpinned-recipes"):
            recipe_fetch.validate_ref(moving)
        assert recipe_fetch.validate_ref(moving, allow_unpinned=True) == ("branch", moving)

    for illegal in ("", "v1..2", "-flag", "a/b.lock", "tag\n", "tag with space", "a\\b", "ref?x=1"):
        with pytest.raises(ValueError):
            recipe_fetch.validate_ref(illegal, allow_unpinned=True)


def test_safe_redirect_handler_revalidates_targets():
    handler = recipe_fetch._SafeRedirectHandler()
    req = urllib.request.Request("https://github.com/FujitsuPolycom/sparkring-recipes/archive/refs/tags/v0.1.0.tar.gz")
    allowed = handler.redirect_request(
        req, None, 302, "Found", {}, "https://codeload.github.com/FujitsuPolycom/sparkring-recipes/tar.gz/v0.1.0?ok=1"
    )
    assert allowed is not None and allowed.full_url.startswith("https://codeload.github.com/")

    for bad_target in (
        "http://github.com/FujitsuPolycom/sparkring-recipes/tar.gz/v0.1.0",
        "file:///etc/passwd",
        "https://127.0.0.1/evil.tar.gz",
        "https://169.254.169.254/latest/meta-data",
        "https://user:pw@codeload.github.com/x.tar.gz",
    ):
        with pytest.raises(ValueError):
            handler.redirect_request(req, None, 302, "Found", {}, bad_target)


def test_fetch_from_mock_http_server_strips_prefix_and_caches(tmp_path):
    tag = "v0.0.1-test.1"
    tar_bytes = _make_recipe_tarball(FIXTURE_ROOT, prefix=f"sparkring-recipes-{tag}")
    tar_sha = hashlib.sha256(tar_bytes).hexdigest()
    route = f"/FujitsuPolycom/sparkring-recipes/archive/refs/tags/{tag}.tar.gz"
    cache_dir = tmp_path / "cache"

    with _mock_tarball_server({route: tar_bytes}) as (opener, hits):
        first = recipe_fetch.fetch(
            repo="FujitsuPolycom/sparkring-recipes",
            ref=tag,
            expected_sha256=tar_sha,
            core_root=CORE_ROOT,
            cache_dir=cache_dir,
            opener=opener,
        )
        assert not first.cached
        assert first.verified_sha256
        assert first.tarball_sha256 == tar_sha
        assert (first.source.recipes_root / "recipes.json").is_file()
        assert (first.source.recipes_root / "profiles/catalog.json").is_file()
        assert len(hits) == 1

        # Second call reuses the local verified cache with zero HTTP calls.
        second = recipe_fetch.fetch(
            repo="FujitsuPolycom/sparkring-recipes",
            ref=tag,
            expected_sha256=tar_sha,
            core_root=CORE_ROOT,
            cache_dir=cache_dir,
            opener=opener,
        )
        assert second.cached
        assert second.source.recipes_root == first.source.recipes_root
        assert len(hits) == 1

        cached = recipe_fetch.list_cached(cache_dir, core_root=CORE_ROOT)
        assert len(cached) == 1 and cached[0]["valid"] and cached[0]["tarball_sha256"] == tar_sha

    summary = validate_recipes.validate_all(first.source.recipes_root, core_root=CORE_ROOT)
    assert summary["profiles"] == 3


def test_fetch_pinned_with_populated_pin_and_sha256_mismatch(tmp_path):
    tar_bytes = _make_recipe_tarball(FIXTURE_ROOT, prefix="sparkring-recipes-v0.1.0-recipes.1")
    tar_sha = hashlib.sha256(tar_bytes).hexdigest()
    release_route = (
        "/FujitsuPolycom/sparkring-recipes/releases/download/v0.1.0-recipes.1/"
        "sparkring-recipes-v0.1.0-recipes.1.tar.gz"
    )
    fake_core = tmp_path / "core"
    pin_file = fake_core / "runtime/common/recipe-pin.json"
    pin_file.parent.mkdir(parents=True)
    pin_doc = {
        "schema": recipe_fetch.PIN_SCHEMA,
        "repository": "https://github.com/FujitsuPolycom/sparkring-recipes",
        "tag": "v0.1.0-recipes.1",
        "commit": "c" * 40,
        "tarball_url": f"https://github.com{release_route}",
        "tarball_sha256": tar_sha,
    }
    pin_file.write_text(json.dumps(pin_doc, indent=2) + "\n", encoding="utf-8")

    # Wrong bytes must fail SHA-256 verification BEFORE attempting tar extraction.
    cache_bad = tmp_path / "cache_bad"
    with _mock_tarball_server({release_route: b"not-even-gzip-corrupted"}) as (opener, _):
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            recipe_fetch.fetch_pinned(core_root=fake_core, cache_dir=cache_bad, opener=opener)
    assert not any(p.is_dir() for p in cache_bad.iterdir())

    # Valid bytes succeed and verify against the pinned SHA-256.
    cache_ok = tmp_path / "cache_ok"
    with _mock_tarball_server({release_route: tar_bytes}) as (opener, hits):
        res = recipe_fetch.fetch_pinned(core_root=fake_core, cache_dir=cache_ok, opener=opener)
        assert not res.cached and res.verified_sha256 and res.revision == "c" * 40
        assert res.source.mode == "pinned"
        assert recipe_fetch.is_pin_cached(pin_doc, core_root=fake_core, cache_dir=cache_ok)
        assert len(hits) == 1


def test_fetch_enforces_max_download_size_and_moving_branch_policy(tmp_path):
    tar_bytes = _make_recipe_tarball(FIXTURE_ROOT)
    branch_route = "/FujitsuPolycom/sparkring-recipes/archive/refs/heads/main.tar.gz"
    with _mock_tarball_server({branch_route: tar_bytes}) as (opener, hits):
        with pytest.raises(ValueError, match="--allow-unpinned-recipes"):
            recipe_fetch.fetch(
                repo="FujitsuPolycom/sparkring-recipes",
                ref="main",
                core_root=CORE_ROOT,
                cache_dir=tmp_path / "cache",
                opener=opener,
            )
        assert hits == []

        with pytest.raises(ValueError, match="exceeds"):
            recipe_fetch.fetch(
                repo="FujitsuPolycom/sparkring-recipes",
                ref="main",
                allow_unpinned=True,
                core_root=CORE_ROOT,
                cache_dir=tmp_path / "cache",
                max_bytes=128,
                opener=opener,
            )

        res = recipe_fetch.fetch(
            repo="FujitsuPolycom/sparkring-recipes",
            ref="main",
            allow_unpinned=True,
            core_root=CORE_ROOT,
            cache_dir=tmp_path / "cache",
            opener=opener,
        )
        assert res.ref_kind == "branch" and not res.cached


def _tar_with_member(member: tarfile.TarInfo, payload: bytes | None = None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        if payload is not None:
            member.size = len(payload)
            tar.addfile(member, io.BytesIO(payload))
        else:
            tar.addfile(member)
    return buf.getvalue()


def test_extract_tarball_safe_rejects_tarbombs_links_traversal_and_oversize(tmp_path):
    cases: list[tuple[str, bytes]] = []

    # 1. Path traversal
    m_dotdot = tarfile.TarInfo("../escape.txt")
    cases.append(("traversal", _tar_with_member(m_dotdot, b"evil")))

    # 2. Absolute path
    m_abs = tarfile.TarInfo("/etc/passwd")
    cases.append(("absolute", _tar_with_member(m_abs, b"evil")))

    # 3. Backslash path
    m_bs = tarfile.TarInfo("profiles\\evil.json")
    cases.append(("backslash", _tar_with_member(m_bs, b"evil")))

    # 4. Windows drive prefix
    m_drive = tarfile.TarInfo("C:evil.json")
    cases.append(("drive", _tar_with_member(m_drive, b"evil")))

    # 5. Symlink
    m_sym = tarfile.TarInfo("recipes.json")
    m_sym.type = tarfile.SYMTYPE
    m_sym.linkname = "/etc/passwd"
    cases.append(("symlink", _tar_with_member(m_sym)))

    # 6. Hardlink
    m_lnk = tarfile.TarInfo("recipes.json")
    m_lnk.type = tarfile.LNKTYPE
    m_lnk.linkname = "other.json"
    cases.append(("hardlink", _tar_with_member(m_lnk)))

    # 7. FIFO / device node
    for kind_name, tar_type in (("fifo", tarfile.FIFOTYPE), ("chr", tarfile.CHRTYPE), ("blk", tarfile.BLKTYPE)):
        m_dev = tarfile.TarInfo(f"dev_{kind_name}")
        m_dev.type = tar_type
        cases.append((kind_name, _tar_with_member(m_dev)))

    for label, raw in cases:
        target = tmp_path / f"out_{label}"
        with pytest.raises(ValueError):
            recipe_fetch.extract_tarball_safe(raw, target, core_root=CORE_ROOT)
        assert not target.exists(), f"{label} should not publish target directory"

    # 8. Total extracted byte budget exceeded (decompression bomb)
    bomb_buf = io.BytesIO()
    with tarfile.open(fileobj=bomb_buf, mode="w:gz") as tar:
        manifest_bytes = (FIXTURE_ROOT / "recipes.json").read_bytes()
        m_manifest = tarfile.TarInfo("recipes.json")
        m_manifest.size = len(manifest_bytes)
        tar.addfile(m_manifest, io.BytesIO(manifest_bytes))
        big_data = b"A" * 4096
        m_big = tarfile.TarInfo("big.bin")
        m_big.size = len(big_data)
        tar.addfile(m_big, io.BytesIO(big_data))
    bomb_target = tmp_path / "out_bomb"
    with pytest.raises(ValueError, match="budget"):
        recipe_fetch.extract_tarball_safe(
            bomb_buf.getvalue(),
            bomb_target,
            core_root=CORE_ROOT,
            max_total_bytes=2048,
        )
    assert not bomb_target.exists()


def test_cache_root_env_and_root_selection(tmp_path, monkeypatch):
    explicit = tmp_path / "custom_cache"
    assert recipe_fetch.cache_root(env={recipe_fetch.CACHE_ENV_VAR: str(explicit)}) == explicit.resolve()

    xdg = tmp_path / "xdg"
    monkeypatch.setattr(recipe_fetch.os, "geteuid", lambda: 1000, raising=False)
    assert recipe_fetch.cache_root(env={"XDG_CACHE_HOME": str(xdg)}) == (xdg / "sparkring/recipes").resolve()

    monkeypatch.setattr(recipe_fetch.os, "geteuid", lambda: 0, raising=False)
    assert recipe_fetch.cache_root(env={}) == recipe_fetch.ROOT_CACHE_DIR


def test_airgap_bundle_is_deterministic_excludes_junk_and_round_trips(tmp_path):
    src_copy = tmp_path / "src_recipes"
    shutil.copytree(FIXTURE_ROOT, src_copy)
    # Plant excluded trees that must NOT enter the airgap bundle.
    (src_copy / ".git").mkdir()
    (src_copy / ".git/HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (src_copy / "derivations/__pycache__").mkdir(parents=True)
    (src_copy / "derivations/__pycache__/fixture_derive.cpython-312.pyc").write_bytes(b"pyc")
    (src_copy / "performance/records").mkdir(parents=True)
    (src_copy / "performance/records/big.json").write_text("{}\n", encoding="utf-8")

    out1 = tmp_path / "bundle1.tar.gz"
    out2 = tmp_path / "bundle2.tar.gz"
    res1 = recipe_fetch.bundle(src_copy, out1, core_root=CORE_ROOT)
    res2 = recipe_fetch.bundle(src_copy, out2, core_root=CORE_ROOT)

    assert res1["sha256"] == res2["sha256"]
    assert out1.read_bytes() == out2.read_bytes()
    sha_file = Path(res1["sha256_file"])
    assert sha_file.read_text(encoding="utf-8") == f"{res1['sha256']}  {out1.name}\n"

    with tarfile.open(out1, mode="r:gz") as tar:
        names = tar.getnames()
    assert "recipes.json" in names
    assert not any(n.startswith(".git/") or n == ".git" for n in names)
    assert not any("__pycache__" in n or n.endswith(".pyc") for n in names)
    assert not any(n.startswith("performance/") or n == "performance" for n in names)

    # Round-trip through safe extraction + offline recipe validation.
    extracted = tmp_path / "extracted"
    got_sha = recipe_fetch.extract_tarball_safe(
        out1.read_bytes(),
        extracted,
        expected_sha256=res1["sha256"],
        core_root=CORE_ROOT,
    )
    assert got_sha == res1["sha256"]
    summary = validate_recipes.validate_all(extracted, core_root=CORE_ROOT)
    assert summary["profiles"] == 3
