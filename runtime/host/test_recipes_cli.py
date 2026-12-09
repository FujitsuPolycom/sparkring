"""Offline CLI tests for `sparkring recipes` and recipe flag wiring across SparkRing CLIs."""
from __future__ import annotations

import contextlib
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import shutil
import tarfile
import threading
import urllib.parse
import urllib.request

import pytest

from runtime.common import recipe_fetch, recipe_source
from runtime.host import images, install_workflow, models, recipes_cli
from scripts import sparkring, sparkring_compose

CORE_ROOT = recipe_source.CORE_ROOT
FIXTURE_ROOT = CORE_ROOT / "runtime/common/fixtures/recipe_repo"


def _tarball_from_dir(source_dir: Path, *, prefix: str = "sparkring-recipes-v0.1.0-recipes.1") -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=6, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for path in sorted(source_dir.rglob("*")):
                if not path.is_file():
                    continue
                rel = path.relative_to(source_dir).as_posix()
                data = path.read_bytes()
                info = tarfile.TarInfo(name=f"{prefix}/{rel}")
                info.size = len(data)
                info.mode = 0o644
                info.mtime = 0
                tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


@contextlib.contextmanager
def _http_fixture_server(routes: dict[str, bytes]):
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
        return urllib.request.urlopen(f"http://127.0.0.1:{port}{parsed.path}", timeout=timeout)

    try:
        yield opener, hits
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_recipes_status_json_and_text_default_in_repo(tmp_path, capsys):
    code = recipes_cli.main(["status", "--json"], core_root=CORE_ROOT, cache_dir=tmp_path / "cache")
    assert code == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["schema"] == recipes_cli.STATUS_SCHEMA
    assert doc["active"]["mode"] == "in-repo"
    assert Path(doc["active"]["recipes_root"]) == CORE_ROOT.resolve()
    assert doc["pin"]["schema"] == recipe_fetch.PIN_SCHEMA
    assert doc["pin"]["tag"] == "v0.1.0-recipes.1"
    assert doc["pin_populated"] is True
    assert doc["pin_cached"] is False
    assert doc["cached_entries"] == []

    assert recipes_cli.main(["status", "--color=never"], core_root=CORE_ROOT, cache_dir=tmp_path / "cache") == 0
    out = capsys.readouterr().out
    assert "Active recipes:" in out and "[in-repo]" in out
    assert "pinned, not cached" in out


def test_recipes_pull_verify_status_and_unpinned_refusal(tmp_path, capsys):
    tag = "v0.0.1-test.1"
    tar_bytes = _tarball_from_dir(FIXTURE_ROOT, prefix=f"sparkring-recipes-{tag}")
    tar_sha = hashlib.sha256(tar_bytes).hexdigest()
    tag_route = f"/FujitsuPolycom/sparkring-recipes/archive/refs/tags/{tag}.tar.gz"
    branch_route = "/FujitsuPolycom/sparkring-recipes/archive/refs/heads/main.tar.gz"
    cache_dir = tmp_path / "cache"

    # Unpopulated pin refuses default pull cleanly without touching the network.
    unpinned_core = tmp_path / "unpinned_core"
    unpinned_pin = unpinned_core / "runtime/common/recipe-pin.json"
    unpinned_pin.parent.mkdir(parents=True)
    unpinned_pin.write_text(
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
    assert recipes_cli.main(["pull"], core_root=unpinned_core, cache_dir=cache_dir) == 2
    assert "Refusing unpinned remote fetch" in capsys.readouterr().err

    with _http_fixture_server({tag_route: tar_bytes, branch_route: tar_bytes}) as (opener, hits):
        # Moving branch refused without --allow-unpinned-recipes.
        assert recipes_cli.main(
            ["pull", "--recipe-ref", "main"],
            core_root=CORE_ROOT,
            cache_dir=cache_dir,
            opener=opener,
        ) == 2
        assert "--allow-unpinned-recipes" in capsys.readouterr().err
        assert hits == []

        # Tag pull downloads, extracts, and caches.
        assert recipes_cli.main(
            ["pull", "--recipe-ref", tag, "--json"],
            core_root=CORE_ROOT,
            cache_dir=cache_dir,
            opener=opener,
        ) == 0
        pulled = json.loads(capsys.readouterr().out)
        assert pulled["schema"] == recipe_fetch.PULL_SCHEMA
        assert pulled["cached"] is False
        assert pulled["tarball_sha256"] == tar_sha
        assert len(hits) == 1

        # Second pull reuses cache without touching HTTP.
        assert recipes_cli.main(
            ["pull", "--recipe-ref", tag, "--json"],
            core_root=CORE_ROOT,
            cache_dir=cache_dir,
            opener=opener,
        ) == 0
        cached = json.loads(capsys.readouterr().out)
        assert cached["cached"] is True
        assert cached["recipes_root"] == pulled["recipes_root"]
        assert len(hits) == 1

        # Status lists the cached entry.
        assert recipes_cli.main(["status", "--json"], core_root=CORE_ROOT, cache_dir=cache_dir) == 0
        status_doc = json.loads(capsys.readouterr().out)
        assert len(status_doc["cached_entries"]) == 1
        assert status_doc["cached_entries"][0]["valid"] is True

        # Verify against the remote ref succeeds offline via cache.
        assert recipes_cli.main(
            ["verify", "--recipe-ref", tag, "--json"],
            core_root=CORE_ROOT,
            cache_dir=cache_dir,
            opener=opener,
        ) == 0
        verified = json.loads(capsys.readouterr().out)
        assert verified["profiles"] == 3 and verified["mode"] == "remote"
        assert len(hits) == 1

        # Moving branch allowed with explicit --allow-unpinned-recipes.
        assert recipes_cli.main(
            ["pull", "--recipe-ref", "main", "--allow-unpinned-recipes", "--json"],
            core_root=CORE_ROOT,
            cache_dir=cache_dir,
            opener=opener,
        ) == 0
        branch_doc = json.loads(capsys.readouterr().out)
        assert branch_doc["ref_kind"] == "branch"


def test_recipes_verify_and_bundle_round_trip(tmp_path, capsys):
    assert recipes_cli.main(
        ["verify", "--recipes-dir", str(FIXTURE_ROOT), "--json"],
        core_root=CORE_ROOT,
    ) == 0
    verified = json.loads(capsys.readouterr().out)
    assert verified["profiles"] == 3 and verified["mode"] == "explicit"

    # Broken recipe directory exits with status 1.
    broken = tmp_path / "broken"
    shutil.copytree(FIXTURE_ROOT, broken)
    (broken / "recipes.json").write_text('{"schema": "bad"}\n', encoding="utf-8")
    assert recipes_cli.main(["verify", "--recipes-dir", str(broken)], core_root=CORE_ROOT) == 1
    assert "Recipe validation failed" in capsys.readouterr().err

    # Airgap bundle export + safe extraction + verify round-trip.
    bundle_out = tmp_path / "airgap-recipes.tar.gz"
    assert recipes_cli.main(
        ["bundle", "--recipes-dir", str(FIXTURE_ROOT), "--output", str(bundle_out), "--json"],
        core_root=CORE_ROOT,
    ) == 0
    bundled = json.loads(capsys.readouterr().out)
    assert bundled["schema"] == recipe_fetch.BUNDLE_SCHEMA
    assert Path(bundled["output"]).is_file()
    assert Path(bundled["sha256_file"]).is_file()

    unpacked = tmp_path / "unpacked"
    recipe_fetch.extract_tarball_safe(
        bundle_out.read_bytes(),
        unpacked,
        expected_sha256=bundled["sha256"],
        core_root=CORE_ROOT,
    )
    assert recipes_cli.main(["verify", "--recipes-dir", str(unpacked), "--json"], core_root=CORE_ROOT) == 0
    assert json.loads(capsys.readouterr().out)["profiles"] == 3


def test_top_level_sparkring_recipes_and_cli_wiring(tmp_path, monkeypatch, capsys):
    # Top-level `sparkring recipes status --json` dispatches cleanly.
    monkeypatch.setenv(recipe_fetch.CACHE_ENV_VAR, str(tmp_path / "cache"))
    assert sparkring.main(["recipes", "status", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["active"]["mode"] == "in-repo"

    # Remote ref works seamlessly through `sparkring models` and `sparkring images`.
    tag = "v0.0.1-test.1"
    tar_bytes = _tarball_from_dir(FIXTURE_ROOT, prefix=f"sparkring-recipes-{tag}")
    tag_route = f"/FujitsuPolycom/sparkring-recipes/archive/refs/tags/{tag}.tar.gz"
    with _http_fixture_server({tag_route: tar_bytes}) as (opener, _):
        monkeypatch.setattr(recipe_fetch, "_DEFAULT_OPENER", opener)
        assert models.main(["--recipe-ref", tag, "--json"]) == 0
        model_rows = json.loads(capsys.readouterr().out)
        assert sorted(r["profile"] for r in model_rows) == [
            "fixture-pair-tp2",
            "fixture-ring-tp4",
            "fixture-ring-tp8",
        ]

        assert images.main(["--recipe-ref", tag, "--json"]) == 0
        image_rows = json.loads(capsys.readouterr().out)
        assert [r["name"] for r in image_rows] == ["fixture-v3"]

    # Conflicting --recipes-dir + --recipe-ref is rejected cleanly.
    with pytest.raises(SystemExit) as exc:
        models.main(["--recipes-dir", str(FIXTURE_ROOT), "--recipe-ref", "v0.1.0-recipes.1"])
    assert exc.value.code == 2
    assert "Cannot combine" in capsys.readouterr().err

    # `install` and `compose render` advertise the new recipe flags without formatting errors.
    for command, argv in (
        (install_workflow.main, ["--help"]),
        (sparkring_compose.main, ["render", "--help"]),
        (sparkring_compose.main, ["check", "--help"]),
    ):
        with pytest.raises(SystemExit) as exc:
            command(argv)
        assert exc.value.code == 0
        help_text = capsys.readouterr().out
        assert "--recipes-dir" in help_text
        assert "--recipe-repo" in help_text
        assert "--recipe-ref" in help_text
        assert "--allow-unpinned-recipes" in help_text
