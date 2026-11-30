"""GPU-free checks for CI diagnostics and duplicate-heading links."""
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("payload", [b"\x80\x04binary", b"import hook\x00payload"])
def test_small_binary_pth_is_not_a_startup_hook(tmp_path, monkeypatch, payload):
    from scripts.check_repository_layout import validate_artifacts
    (tmp_path / "sample.pth").write_bytes(payload)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: b"sample.pth\0")
    with pytest.raises(ValueError, match="not a repository source"):
        validate_artifacts(tmp_path)


def test_small_text_pth_startup_hook_is_allowed(tmp_path, monkeypatch):
    from scripts.check_repository_layout import validate_artifacts
    (tmp_path / "sample.pth").write_bytes(b"import sparkring_transport\n")
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: b"sample.pth\0")
    validate_artifacts(tmp_path)


def test_layout_check_protects_locked_markdown_asset(tmp_path):
    import hashlib
    import json
    from scripts.check_repository_layout import validate_locked_profile_assets

    asset = tmp_path / "runtime/example/README.md"
    asset.parent.mkdir(parents=True)
    asset.write_bytes(b"# Published build input\n")
    lock = tmp_path / "runtime/sparkring/source_image/glm53-tp4-lock.json"
    lock.parent.mkdir(parents=True)
    lock.write_text(json.dumps({"profile_assets": {
        "runtime/example/README.md": {"sha256": hashlib.sha256(asset.read_bytes()).hexdigest()}
    }}))
    assert validate_locked_profile_assets(tmp_path) == 1
    asset.write_bytes(b"# Edited documentation\n")
    with pytest.raises(ValueError, match="published profile asset changed"):
        validate_locked_profile_assets(tmp_path)

sys.path.insert(0, str(Path(__file__).parent))
import check_markdown_links as markdown  # noqa: E402
import check_release_safety as safety  # noqa: E402


def test_duplicate_heading_anchors(tmp_path):
    doc = tmp_path / "README.md"
    doc.write_text("# Setup\n# Setup\n# Setup-1\n# Setup\n", encoding="utf-8")
    assert markdown.anchors(doc) == {"setup", "setup-1", "setup-1-1", "setup-2"}


def test_links_cannot_pass_using_files_outside_repository(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "README.md").write_text("[Outside](../outside.md#available)\n")
    (tmp_path / "outside.md").write_text("# Available\n")
    monkeypatch.setattr(markdown.subprocess, "run", lambda *a, **k:
                        subprocess.CompletedProcess(a, 0, b"README.md\0", b""))
    monkeypatch.setattr(sys, "argv", ["check", str(root)])
    assert markdown.main() == 1


def test_link_error_escapes_annotation_control_characters(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(markdown.subprocess, "run", lambda *a, **k:
                        subprocess.CompletedProcess(a, 0, b"bad%0A\nname.md\0", b""))
    monkeypatch.setattr(markdown.Path, "read_text", lambda *a, **k: "[Missing](absent.md)\n")
    monkeypatch.setattr(sys, "argv", ["check", str(tmp_path)])
    assert markdown.main() == 1
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("::error::bad%250A%0Aname.md:")

def test_formatting_warns_for_list_touching_table():
    assert markdown.formatting_warnings("| value |\n* note\n* another\n") == [2]
    assert markdown.formatting_warnings("| value |\n\n* note\n") == []
    assert markdown.formatting_warnings("```\ntext\n* code\n```\n") == []


def test_fenced_headings_do_not_create_anchors(tmp_path):
    doc = tmp_path / "README.md"
    doc.write_text("# Visible\n```\n# Hidden\n```\n", encoding="utf-8")
    assert markdown.anchors(doc) == {"visible"}


@pytest.mark.parametrize("inner", [chr(96) * 3, "~~~"])
def test_shorter_or_other_fences_remain_literal(tmp_path, monkeypatch, inner):
    fence = chr(96) * 4
    doc = tmp_path / "README.md"
    doc.write_text(f"# Visible\n{fence}markdown\n{inner}\n# Hidden\n[Example](missing.md)\n{fence}\n")
    assert markdown.anchors(doc) == {"visible"}
    monkeypatch.setattr(markdown.subprocess, "run", lambda *a, **k:
                        subprocess.CompletedProcess(a, 0, b"README.md\0", b""))
    monkeypatch.setattr(sys, "argv", ["check", str(tmp_path)])
    assert markdown.main() == 0


def test_scanner_reports_location_without_secret(tmp_path, monkeypatch, capsys):
    secret = "synthetic" + "CredentialValue123"
    (tmp_path / "sample.txt").write_text("api_key=" + secret, encoding="utf-8")
    monkeypatch.setattr(safety.subprocess, "run", lambda *a, **k:
                        subprocess.CompletedProcess(a, 0, b"sample.txt\0", b""))
    assert safety.main(tmp_path) == 1
    output = capsys.readouterr().out
    assert secret not in output
    assert '"line": 1' in output
    assert "credential-assignment" in output


@pytest.mark.parametrize("error", [OSError("private detail"), subprocess.CalledProcessError(2, "git")])
def test_scanner_errors_fail_closed(tmp_path, monkeypatch, capsys, error):
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(safety.subprocess, "run", fail)
    assert safety.main(tmp_path) == 2
    assert "private detail" not in capsys.readouterr().out


def test_scanner_missing_tracked_file_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(safety.subprocess, "run", lambda *a, **k:
                        subprocess.CompletedProcess(a, 0, b"missing.txt\0", b""))
    assert safety.main(tmp_path) == 2


def test_scanner_clean_file_passes(tmp_path, monkeypatch):
    (tmp_path / "sample.txt").write_text("No credentials here.", encoding="utf-8")
    monkeypatch.setattr(safety.subprocess, "run", lambda *a, **k:
                        subprocess.CompletedProcess(a, 0, b"sample.txt\0", b""))
    assert safety.main(tmp_path) == 0


@pytest.mark.parametrize("statement", ["from spark_transport import experiments", "from spark_transport import experiments as retained", "from .. import experiments"])
def test_import_boundary_rejects_alias_bypass(tmp_path, statement):
    from scripts.check_repository_layout import validate_imports
    source = tmp_path / "spark_transport/fabric/example.py"
    source.parent.mkdir(parents=True)
    source.write_text(statement + "\n")
    with pytest.raises(ValueError, match="maintained owner"):
        validate_imports(tmp_path)
    source.write_text("from spark_transport import fabric\n")
    assert validate_imports(tmp_path) == 1


def test_unicode_git_paths_and_encoded_accents(tmp_path, monkeypatch):
    name = "café.md"
    (tmp_path / name).write_text("## Café\n\n[Local](#caf%C3%A9)\n[Decomposed](#cafe%CC%81)\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("[Page](caf%C3%A9.md#caf%C3%A9)\n", encoding="utf-8")
    def tracked(*args, **kwargs):
        assert not kwargs.get("text")
        return subprocess.CompletedProcess(args, 0, (name + "\0README.md\0").encode("utf-8"), b"")
    monkeypatch.setattr(markdown.subprocess, "run", tracked)
    monkeypatch.setattr(sys, "argv", ["check", str(tmp_path)])
    assert markdown.main() == 0
    assert safety.main(tmp_path) == 0


def test_ci_workflow_has_no_orphaned_or_duplicated_python_tests():
    """Every tracked test_*.py file is either executed once in CI or explicitly ignored for external artifacts."""
    import re
    import yaml

    root = Path(__file__).resolve().parents[1]
    workflow_path = root / ".github/workflows/ci.yml"
    workflow = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    jobs = workflow["jobs"]

    # Documented external-artifact / upstream-only exclusions that cannot run on stock CPU runners.
    external_exclusions = (
        "integrations/vllm/glm53full_speedups/tests",
        "integrations/vllm/glm_dsa_indexer_split/tests",
        "runtime/deepseek-v41-gb10/tools/test_engram_packed.py",
        "runtime/releases/shared-2026.09.0-rc.1/qualification",
        "integrations/sparkcache/4a17f1f5198e/deploy/deployment_contract/test_release_hardening.py",
        "integrations/sparkcache/4a17f1f5198e/sparkcache/test_deepseek_v41_topology.py",
    )
    for excluded in external_exclusions:
        assert (root / excluded).exists(), f"stale external exclusion: {excluded}"

    def _matches(path: str, prefix: str) -> bool:
        return prefix == "." or path == prefix or path.startswith(prefix + "/")

    # Extract every pytest invocation's targets and --ignore flags from workflow steps.
    invocations: list[tuple[str, list[str], list[str]]] = []
    all_ignores: set[str] = set()
    for job_id, job in jobs.items():
        for idx, step in enumerate(job.get("steps", ())):
            run_text = step.get("run", "")
            if not run_text:
                continue
            # Collapse backslash line continuations so multi-line pytest commands parse cleanly.
            collapsed = re.sub(r"\\\r?\n\s*", " ", run_text)
            step_ignores = re.findall(r"--ignore=([^\s\"')]+)", collapsed)
            all_ignores.update(step_ignores)
            for line in collapsed.splitlines():
                stripped = line.strip()
                if stripped.startswith("#") or "pytest" not in stripped:
                    continue
                match = re.search(r"\bpython\s+-m\s+pytest\s+(.*)$", stripped)
                if not match:
                    continue
                tokens = match.group(1).split()
                targets = []
                line_ignores = list(re.findall(r"--ignore=([^\s\"')]+)", match.group(1)))
                if '"${image_tests[@]}"' in tokens:
                    line_ignores.extend(step_ignores)
                skip_next = False
                for tok in tokens:
                    if skip_next:
                        skip_next = False
                        continue
                    if tok in ("-n", "--dist", "-k", "-m"):
                        skip_next = True
                        continue
                    if tok.startswith("-") or tok.startswith('"${') or tok.startswith("${"):
                        continue
                    targets.append(tok)
                if targets:
                    invocations.append((f"{job_id}[{idx}]", targets, line_ignores))

    # Every --ignore= path in ci.yml must point to an existing file or directory.
    for ignored in sorted(all_ignores):
        assert (root / ignored).exists(), f"ci.yml ignores missing path: {ignored}"

    # Verify spark_transport/conftest.py ignores libsircl (covered by the libsircl CMake/make check job).
    assert "libsircl" in (root / "spark_transport/conftest.py").read_text(encoding="utf-8")
    assert "libsircl" in jobs

    tracked = [
        f
        for f in subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
        .decode("utf-8", "surrogateescape")
        .split("\0")
        if f
    ]
    test_files = sorted(
        f
        for f in tracked
        if f.endswith(".py")
        and (Path(f).name.startswith("test_") or Path(f).name.endswith("_test.py"))
    )
    assert test_files

    orphaned = []
    duplicated = []
    for test_file in test_files:
        if _matches(test_file, "spark_transport/libsircl"):
            # Covered by the libsircl job (make check / ctest).
            continue
        runners = []
        for label, targets, ignores in invocations:
            # spark_transport/conftest.py excludes libsircl from pytest auto-discovery.
            if any(_matches(test_file, ig) for ig in ignores):
                continue
            if any(_matches(test_file, target) for target in targets):
                runners.append(label)
        if not runners:
            if not any(_matches(test_file, ex) for ex in external_exclusions):
                orphaned.append(test_file)
        elif len(runners) > 1:
            duplicated.append((test_file, runners))

    assert orphaned == [], f"Orphaned test files not covered by ci.yml: {orphaned}"
    assert duplicated == [], f"Test files executed more than once across ci.yml jobs: {duplicated}"

    # Confirm SGLang tests are actively covered (not excluded).
    assert any(
        any(_matches("runtime/deepseek-v41-sglang/test_bounded_prefill_patch.py", t) for t in targets)
        and not any(_matches("runtime/deepseek-v41-sglang/test_bounded_prefill_patch.py", ig) for ig in ignores)
        for _, targets, ignores in invocations
    )

    # Confirm pytest-xdist parallelization and shellcheck job are configured.
    tests_script = "\n".join(s.get("run", "") for s in jobs["tests"]["steps"])
    assert "pytest-xdist" in tests_script and "-n auto" in tests_script
    shellcheck_script = "\n".join(s.get("run", "") for s in jobs["shellcheck"]["steps"])
    assert "shellcheck -S warning" in shellcheck_script
    assert "install.sh" in shellcheck_script and "bootstrap.sh" in shellcheck_script
