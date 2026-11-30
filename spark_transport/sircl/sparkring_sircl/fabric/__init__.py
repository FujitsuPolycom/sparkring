"""Compatibility shim: canonical fabric relay installer now lives in ``sparkring_fabric.fabric``."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

_SUBMODULES = ("layouts", "plan", "commands", "state", "diff", "ops", "report", "cli")


def _ensure_sparkring_fabric() -> None:
    try:
        importlib.import_module("sparkring_fabric.fabric")
        return
    except ModuleNotFoundError:
        pass
    for parent in Path(__file__).resolve().parents:
        pkg_root = parent / "sparkring_fabric"
        if (pkg_root / "sparkring_fabric" / "__init__.py").is_file():
            pkg_str = str(pkg_root)
            if pkg_str not in sys.path:
                sys.path.insert(0, pkg_str)
            existing = sys.modules.get("sparkring_fabric")
            if existing is not None and getattr(existing, "__file__", None) is None:
                del sys.modules["sparkring_fabric"]
            importlib.invalidate_caches()
            return


_ensure_sparkring_fabric()
_canonical = importlib.import_module("sparkring_fabric.fabric")
for _name in _SUBMODULES:
    _mod = importlib.import_module(f"sparkring_fabric.fabric.{_name}")
    sys.modules[f"{__name__}.{_name}"] = _mod
    setattr(_canonical, _name, _mod)
sys.modules[__name__] = _canonical
