"""A head-package upgrade must not make the retained controller unusable."""
import hashlib
import json
import subprocess

import pytest

from runtime.host import retained_source


def test_saved_status_never_constructs_a_live_runner(monkeypatch):
    from scripts import installer_runner
    monkeypatch.setattr(installer_runner, "Runner", lambda _: pytest.fail("Cached status contacted execution boundary"))
    monkeypatch.setattr(retained_source.installer, "status", lambda path: {"state": "saved", "path": path})
    assert retained_source._operation("fixture", "saved-status") == {"state": "saved", "path": "fixture"}


@pytest.fixture
def archived_program(tmp_path):
    source = tmp_path / "program"
    source.mkdir()
    for name in ("runtime", "runtime/common", "runtime/host", "scripts"):
        path = source / name
        path.mkdir(exist_ok=True)
        (path / "__init__.py").write_text("")
    (source / "runtime/common/installer.py").write_text("def apply(directory, operation, **kw): return {'program':'retained','operation':operation,'executed':kw['execute']}\ndef status(directory): return {'state': 'saved'}\n")
    (source / "runtime/host/progress.py").write_text("from contextlib import nullcontext\ndef run(name): print(name); return nullcontext()\n")
    (source / "scripts/installer_runner.py").write_text("class Runner:\n def __init__(self, directory): pass\n")
    def git(*args):
        return subprocess.check_output(["git", "-C", str(source), *args], text=True).strip()
    git("init", "--quiet")
    git("add", ".")
    git("-c", "user.name=Installer fixture", "-c", "user.email=fixture@example.invalid", "commit", "--quiet", "-m", "Fixture")
    revision = git("rev-parse", "HEAD")
    deployment = tmp_path / "deployment"
    deployment.mkdir()
    bundle = deployment / "source.bundle"
    git("bundle", "create", str(bundle), "HEAD")
    (deployment / "deployment.lock.json").write_text(json.dumps({"source_revision": revision,
                 "bundle_sha256": hashlib.sha256(bundle.read_bytes()).hexdigest()}))
    return deployment


def test_new_package_replays_the_archived_controller_without_operator_checkout(archived_program, tmp_path, monkeypatch):
    monkeypatch.setattr(retained_source.distribution, "identity", lambda _: "0" * 40)
    result = retained_source.apply(archived_program, "down", cache=tmp_path / "cache")
    assert result == {"program": "retained", "operation": "down", "executed": True}


def test_changed_retained_bundle_is_refused_before_execution(archived_program, tmp_path):
    with (archived_program / "source.bundle").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="bundle differs"):
        retained_source.checkout(archived_program, tmp_path / "cache")


def test_dirty_cached_controller_is_refused(archived_program, tmp_path):
    root = retained_source.checkout(archived_program, tmp_path / "cache")
    (root / "runtime/common/installer.py").write_text("raise RuntimeError('unapproved source')\n")
    with pytest.raises(ValueError, match="modified"):
        retained_source.checkout(archived_program, tmp_path / "cache")


def test_retained_logs_join_the_callers_operation_without_background_work(tmp_path):
    import io
    from types import SimpleNamespace
    prior, details = io.StringIO(), io.StringIO()
    progress = SimpleNamespace(_log=prior, _details=details)
    path = tmp_path / "operation-fixture.log"
    with retained_source._mirror_operation_log(progress, str(path)):
        progress._log.write("retained rank stopped\n")
        progress._log.flush()
        # Older progress.command passes this file descriptor to subprocess.run.
        subprocess.run([__import__("sys").executable, "-c", "print('retained details')"],
                       stdout=progress._details, check=True)
    assert path.read_text() == prior.getvalue() == "retained rank stopped\n"
    assert path.with_name("operation-fixture-details.log").read_text() == details.getvalue() == "retained details\n"
    assert progress._log is prior and progress._details is details


@pytest.mark.parametrize("operation", ["up", "down"])
def test_review_uses_the_retained_controller_without_execution(archived_program, tmp_path, monkeypatch, operation):
    monkeypatch.setattr(retained_source.distribution, "identity", lambda _: "0" * 40)
    result = retained_source.review(archived_program, operation, cache=tmp_path / "cache")
    assert result == {"program": "retained", "operation": operation, "executed": False}


def test_saved_status_from_retained_source_has_no_per_deployment_header(archived_program, tmp_path, monkeypatch, capfd):
    monkeypatch.setattr(retained_source.distribution, "identity", lambda _: "0" * 40)
    for _ in range(2):
        assert retained_source.apply(archived_program, "saved-status", cache=tmp_path / "cache") == {"state": "saved"}
    assert capfd.readouterr().err == ""


def test_slim_distribution_bundle_checkout_and_tamper_rejection(tmp_path, monkeypatch):
    from runtime.common import distribution
    source = tmp_path / "slim_pkg"
    for name in ("runtime", "runtime/common", "runtime/host", "scripts"):
        d = source / name
        d.mkdir(parents=True)
        (d / "__init__.py").write_text("")
    (source / "runtime/common/installer.py").write_text("def status(directory): return {'state': 'slim'}\n")
    (source / "runtime/host/progress.py").write_text("from contextlib import nullcontext\ndef run(name): print(name); return nullcontext()\n")
    (source / "scripts/installer_runner.py").write_text("class Runner:\n def __init__(self, directory): pass\n")
    files = {p.relative_to(source).as_posix(): distribution.digest(p) for p in sorted(source.rglob("*")) if p.is_file()}
    rev = "d" * 40
    (source / "distribution.json").write_text(json.dumps({
        "schema": "sparkring-distribution/v1", "revision": rev, "files": files,
    }))
    deployment = tmp_path / "deployment"
    deployment.mkdir()
    bundle = deployment / "source.bundle"
    distribution.bundle(source, bundle)
    assert distribution.is_slim_archive(bundle)
    (deployment / "deployment.lock.json").write_text(json.dumps({
        "source_revision": rev, "bundle_sha256": distribution.digest(bundle),
    }))
    monkeypatch.setattr(retained_source.distribution, "identity", lambda _: "0" * 40)
    assert retained_source.apply(deployment, "saved-status", cache=tmp_path / "cache") == {"state": "slim"}
    root = retained_source.checkout(deployment, tmp_path / "cache")
    (root / "extra.py").write_text("# injected\n")
    with pytest.raises(ValueError, match="modified"):
        retained_source.checkout(deployment, tmp_path / "cache")
    (root / "extra.py").unlink()
    (root / "runtime/common/installer.py").write_text("# tampered\n")
    with pytest.raises(ValueError, match="modified"):
        retained_source.checkout(deployment, tmp_path / "cache")


def test_installer_runner_source_and_host_verify_slim_bundles(tmp_path):
    import base64
    import sys
    from runtime.common import distribution
    from scripts import installer_runner
    source = tmp_path / "slim_pkg"
    (source / "scripts").mkdir(parents=True)
    (source / "scripts/__init__.py").write_text("")
    (source / "scripts/installer_host.py").write_text(
        "def perform(op, lock, rank): return {'op': op, 'rank': rank}\n"
    )
    files = {p.relative_to(source).as_posix(): distribution.digest(p) for p in sorted(source.rglob("*")) if p.is_file()}
    rev = "e" * 40
    (source / "distribution.json").write_text(json.dumps({
        "schema": "sparkring-distribution/v1", "revision": rev, "files": files,
    }))
    bundle_path = tmp_path / "tmp.bundle"
    distribution.bundle(source, bundle_path)
    bundle_bytes = bundle_path.read_bytes()
    bundle_sha = hashlib.sha256(bundle_bytes).hexdigest()
    workspace = tmp_path / "ws"
    repo = workspace / f"source-{rev[:12]}"
    res = subprocess.run(
        [sys.executable, "-I", "-B", "-c", installer_runner.SOURCE,
         str(workspace), str(repo), rev, "dep-1", bundle_sha, "install"],
        input=bundle_bytes, capture_output=True, check=True,
    )
    assert res.stdout.decode().strip() == "ok"
    chk = subprocess.run(
        [sys.executable, "-I", "-B", "-c", installer_runner.SOURCE,
         str(workspace), str(repo), rev, "dep-1", bundle_sha, "check"],
        capture_output=True, text=True, check=True,
    )
    assert chk.stdout.strip() == "ok"
    payload = base64.b64encode(json.dumps({"source_revision": rev, "bundle_sha256": bundle_sha}).encode()).decode()
    host = subprocess.run(
        [sys.executable, "-I", "-B", "-c", installer_runner.HOST, str(repo), payload, "owned", "0"],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(host.stdout) == {"op": "owned", "rank": 0}
    (repo / "scripts/installer_host.py").write_text("def perform(*a): return {'tampered': True}\n")
    bad_src = subprocess.run(
        [sys.executable, "-I", "-B", "-c", installer_runner.SOURCE,
         str(workspace), str(repo), rev, "dep-1", bundle_sha, "check"],
        capture_output=True, text=True,
    )
    assert bad_src.returncode != 0
    bad_host = subprocess.run(
        [sys.executable, "-I", "-B", "-c", installer_runner.HOST, str(repo), payload, "owned", "0"],
        capture_output=True, text=True,
    )
    assert bad_host.returncode != 0
