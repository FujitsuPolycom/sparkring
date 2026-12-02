"""Auto-activation ``sitecustomize`` hook for SGLang's opt-in ``libsircl_ep`` MoE-A2A adapter.

Mounted at ``/opt/sparkring/integrations/sglang/libsircl_ep/bootstrap`` and prepended to
``PYTHONPATH`` only when ``--moe-a2a-backend sircl`` (or ``SIRCL_EP_ALL2ALL=1``) is enabled.

Behavior:
1. Chain-loads the next downstream ``sitecustomize.py`` on ``sys.path`` (skipping this
   bootstrap directory) so any base-image ``sitecustomize.py`` runs unmodified.
2. When ``SIRCL_EP_ALL2ALL`` is unset or falsy, does nothing else and imports neither
   ``libsircl_ep`` nor ``sglang``.
3. When ``SIRCL_EP_ALL2ALL`` is truthy (``1``/``true``/``on``/``yes``), installs a
   lightweight ``sys.meta_path`` import hook (or patches immediately if already loaded)
   that calls ``libsircl_ep.install_sglang_sircl_ep()`` as soon as
   ``sglang.srt.layers.moe.token_dispatcher`` is imported. Because ``PYTHONPATH`` and
   ``SIRCL_EP_ALL2ALL`` are inherited by child Python processes, both the launcher and
   spawned TP/EP workers activate automatically without eagerly importing SGLang in
   unrelated Python processes.
"""
from __future__ import annotations

import importlib.abc
import os
import runpy
import sys
from typing import Any

ENV_FLAG = "SIRCL_EP_ALL2ALL"
TARGET_MODULE = "sglang.srt.layers.moe.token_dispatcher"
_CHAIN_GUARD_ATTR = "_sparkring_sglang_sircl_ep_chained"
_FINDER_INSTALLED = False


def _is_enabled() -> bool:
    return os.environ.get(ENV_FLAG, "").strip().lower() in ("1", "true", "on", "yes")


def _chain_load_downstream_sitecustomize() -> None:
    """Execute the first downstream ``sitecustomize.py`` later on ``sys.path``."""
    own_file = os.path.realpath(__file__)
    own_dir = os.path.dirname(own_file)
    visited: set[str] = getattr(sys, _CHAIN_GUARD_ATTR, None)
    if visited is None:
        visited = set()
        setattr(sys, _CHAIN_GUARD_ATTR, visited)
    visited.add(own_file)

    # Prefer entries strictly after our bootstrap directory on sys.path; if our directory
    # was imported via another mechanism, scan all entries skipping our own directory.
    resolved_paths = [(entry, os.path.realpath(entry or os.getcwd())) for entry in list(sys.path)]
    start_idx = 0
    for idx, (_raw, resolved) in enumerate(resolved_paths):
        if resolved == own_dir:
            start_idx = idx + 1
            break

    for _raw, resolved in resolved_paths[start_idx:]:
        if resolved == own_dir:
            continue
        candidate = os.path.join(resolved, "sitecustomize.py")
        if not os.path.isfile(candidate):
            continue
        real_candidate = os.path.realpath(candidate)
        if real_candidate in visited:
            continue
        visited.add(real_candidate)
        runpy.run_path(candidate, run_name="_sparkring_downstream_sitecustomize")
        return


def _activate_sircl_ep() -> bool:
    """Import ``libsircl_ep`` and install the SGLang ``StandardDispatcher`` hook."""
    # Ensure the parent directory holding the ``libsircl_ep`` package is importable even if
    # a caller only put the ``bootstrap`` directory on PYTHONPATH.
    pkg_parent = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
    if pkg_parent and pkg_parent not in sys.path:
        sys.path.append(pkg_parent)
    try:
        from libsircl_ep import install_sglang_sircl_ep
    except ImportError:
        from integrations.sglang.libsircl_ep import install_sglang_sircl_ep
    return bool(install_sglang_sircl_ep())


class _PostExecLoader(importlib.abc.Loader):
    """Wraps a real module loader to install the SIRCL-EP hook immediately after exec."""

    def __init__(self, wrapped: Any, finder: _SirclEpImportHook):
        self._wrapped = wrapped
        self._finder = finder

    def create_module(self, spec: Any) -> Any:
        if hasattr(self._wrapped, "create_module"):
            return self._wrapped.create_module(spec)
        return None

    def exec_module(self, module: Any) -> None:
        self._wrapped.exec_module(module)
        self._finder.uninstall()
        _activate_sircl_ep()

    def load_module(self, fullname: str) -> Any:
        module = self._wrapped.load_module(fullname)
        self._finder.uninstall()
        _activate_sircl_ep()
        return module

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


class _SirclEpImportHook(importlib.abc.MetaPathFinder):
    """Lazy ``sys.meta_path`` finder that intercepts ``TARGET_MODULE`` only."""

    def __init__(self) -> None:
        self._in_find = False

    def uninstall(self) -> None:
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if fullname != TARGET_MODULE or self._in_find:
            return None
        self._in_find = True
        try:
            for finder in list(sys.meta_path):
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None:
                    if spec.loader is not None:
                        spec.loader = _PostExecLoader(spec.loader, self)
                    return spec
            return None
        finally:
            self._in_find = False


def _bootstrap() -> None:
    global _FINDER_INSTALLED
    _chain_load_downstream_sitecustomize()
    if not _is_enabled():
        return
    if TARGET_MODULE in sys.modules:
        _activate_sircl_ep()
        return
    if not _FINDER_INSTALLED:
        sys.meta_path.insert(0, _SirclEpImportHook())
        _FINDER_INSTALLED = True


_bootstrap()
