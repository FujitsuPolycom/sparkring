"""Regression tests verifying MetaPathFinder shims chain downstream finders instead of clobbering sys.meta_path."""
from __future__ import annotations

import importlib
import importlib.abc
from pathlib import Path
import sys
import threading

import ds41_row_shard


def _make_recording_finder(target_name: str, marker: str, fired: list[str]) -> importlib.abc.MetaPathFinder:
    """A second MetaPathFinder placed downstream of the shim under test."""

    class _DownstreamLoader(importlib.abc.Loader):
        def __init__(self, inner):
            self._inner = inner

        def create_module(self, spec):
            return self._inner.create_module(spec)

        def exec_module(self, module):
            self._inner.exec_module(module)
            fired.append(marker)
            setattr(module, marker, True)

    class _DownstreamFinder(importlib.abc.MetaPathFinder):
        def __init__(self):
            self._resolving = threading.local()

        def find_spec(self, fullname, path=None, target=None):
            if fullname != target_name:
                return None
            active = self._resolving.__dict__.setdefault("names", set())
            if fullname in active:
                return None
            active.add(fullname)
            try:
                meta = list(sys.meta_path)
                start = meta.index(self) + 1 if self in meta else 0
                for finder in meta[start:]:
                    fn = getattr(finder, "find_spec", None)
                    if fn is None:
                        continue
                    spec = fn(fullname, path, target)
                    if spec is not None:
                        spec.loader = _DownstreamLoader(spec.loader)
                        return spec
            finally:
                active.discard(fullname)
            return None

    return _DownstreamFinder()


def _write_temp_module(root: Path, dotted_name: str, body: str) -> Path:
    parts = dotted_name.split(".")
    current = root
    for pkg in parts[:-1]:
        current = current / pkg
        current.mkdir(parents=True, exist_ok=True)
        init = current / "__init__.py"
        if not init.exists():
            init.write_text("", encoding="utf-8")
    mod_file = current / f"{parts[-1]}.py"
    mod_file.write_text(body, encoding="utf-8")
    return mod_file


def test_ds41_row_shard_patch_finder_chains_with_downstream_meta_path_finder(tmp_path, monkeypatch):
    target_name = "_sr_chain_ds41_pkg.target_mod"
    _write_temp_module(tmp_path, target_name, "VALUE = 1\n")
    fired: list[str] = []

    def ds41_patch(module):
        fired.append("ds41")
        module.DS41_PATCHED = True

    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(ds41_row_shard._PATCHES, target_name, ds41_patch)
    downstream = _make_recording_finder(target_name, "downstream", fired)
    upstream = ds41_row_shard._PatchFinder()
    monkeypatch.setattr(sys, "meta_path", [upstream, downstream, *sys.meta_path])
    for name in ("_sr_chain_ds41_pkg", target_name):
        sys.modules.pop(name, None)
    try:
        mod = importlib.import_module(target_name)
        assert mod.VALUE == 1
        assert getattr(mod, "downstream", False) is True
        assert getattr(mod, "DS41_PATCHED", False) is True
        assert fired == ["downstream", "ds41"]
    finally:
        for name in ("_sr_chain_ds41_pkg", target_name):
            sys.modules.pop(name, None)

