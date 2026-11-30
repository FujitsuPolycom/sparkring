"""Ensure standalone ``sparkring_fabric`` resolves ahead of any repo-root namespace directory."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

PACKAGE_ROOT = str(Path(__file__).resolve().parents[1])
if PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, PACKAGE_ROOT)
_existing = sys.modules.get("sparkring_fabric")
if _existing is not None and getattr(_existing, "__file__", None) is None:
    del sys.modules["sparkring_fabric"]
    importlib.invalidate_caches()
