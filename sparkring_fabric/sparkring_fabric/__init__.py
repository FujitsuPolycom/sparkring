"""Standalone RDMA fabric route planning and ConnectX relay management.

Zero vLLM, PyTorch, CUDA, or CuTe-DSL dependencies — pure Python standard library.
"""

from __future__ import annotations

from . import budget, fabric, routes, site, subset

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "budget",
    "fabric",
    "routes",
    "site",
    "subset",
]
