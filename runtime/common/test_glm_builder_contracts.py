"""Offline build-source integrity contracts."""
import importlib.util
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load(runtime, filename):
    spec = importlib.util.spec_from_file_location(runtime.replace("-", "_") + filename, ROOT / "runtime" / runtime / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checkout(tmp_path):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(tmp_path), *args], text=True).strip()
    git("init", "--quiet")
    git("config", "user.name", "Offline fixture")
    git("config", "user.email", "fixture@example.invalid")
    git("config", "core.autocrlf", "false")
    source = tmp_path / "module.py"
    source.write_text("value = 1\n")
    git("add", "module.py")
    git("commit", "--quiet", "-m", "fixture")
    return git, source, git("rev-parse", "HEAD"), git("rev-parse", "HEAD^{tree}")


@pytest.mark.parametrize("runtime", ("qwen38",))
@pytest.mark.parametrize("change", ["clean", "staged", "unstaged"])
def test_source_checkout_matches_committed_index_and_worktree(runtime, change, tmp_path):
    prepare = load(runtime, "prepare_context.py")
    git, source, commit, tree = checkout(tmp_path)
    if change != "clean":
        source.write_text("value = 2\n")
        if change == "staged":
            git("add", "module.py")
    if change == "clean":
        prepare.verify_git_tree(tmp_path, expected_commit=commit, expected_tree=tree)
    else:
        with pytest.raises(prepare.PrepareError):
            prepare.verify_git_tree(tmp_path, expected_commit=commit, expected_tree=tree)
