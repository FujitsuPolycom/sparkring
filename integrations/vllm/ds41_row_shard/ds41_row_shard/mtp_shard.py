"""Phase 2D: Opt-in output-sharded ``mtp.0.main_proj`` for DeepSeek-V4.1 DSpark.

Shards ``DSparkDeepseekV4Model.main_proj`` along ``dim=0``
(``[5120 // world_size, 15360]`` for DeepSeek-V4.1) on ``world_size in {2, 4, 8}``
with a column all-gather along ``dim=-1``. Keeping each rank's full ``K``
reduction intact reproduces the replicated BF16 output bit-for-bit (0 ULP)
while dividing per-rank weight storage and projection bandwidth by
``world_size``. Automatically a no-op on TP1, TP3, TP6, unaligned output
widths, or when ``DS41_ROW_SHARD_MTP_SHARD`` is unset/``0``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from .core import SUPPORTED_WORLDS

MTP_MIN_ALIGNMENT = 64
"""Minimum per-rank output column alignment for ``mtp.0.main_proj`` sharding."""

DSPARK_MAIN_PROJ_EDIT = (
    "        self.main_proj = ReplicatedLinear(\n",
    "        self.main_proj = _ds41_make_mtp_main_proj(\n",
)


def mtp_main_proj_partition(
    hidden_size: int,
    world: int,
    rank: int,
    *,
    block_size: int = 32,
) -> slice | None:
    """Return this rank's ``dim=0`` slice of ``mtp.0.main_proj``, or ``None``.

    Returns ``None`` (no-op) when ``world`` is not in ``{2, 4, 8}``, ``rank``
    is out of range, or ``hidden_size`` is not evenly divisible by
    ``world * max(64, block_size)``.
    """
    hidden_size = int(hidden_size)
    world = int(world)
    rank = int(rank)
    block_size = int(block_size)
    if world not in SUPPORTED_WORLDS or not 0 <= rank < world:
        return None
    if hidden_size <= 0 or block_size <= 0:
        return None
    alignment = max(MTP_MIN_ALIGNMENT, block_size)
    if hidden_size % (world * alignment) != 0:
        return None
    local = hidden_size // world
    return slice(rank * local, (rank + 1) * local)


def shard_main_proj_weight(
    weight: torch.Tensor,
    scale: torch.Tensor | None = None,
    *,
    world: int,
    rank: int,
    block_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Slice ``mtp.0.main_proj`` weight and optional block scale along ``dim=0``.

    Returns ``(weight, scale)`` unchanged when sharding is ineligible.
    """
    if weight.ndim != 2:
        raise ValueError(f"main_proj weight must be 2D, got shape={tuple(weight.shape)}")
    part = mtp_main_proj_partition(
        int(weight.shape[0]), world, rank, block_size=block_size
    )
    if part is None:
        return weight, scale
    weight_shard = weight[part].contiguous()
    if scale is None:
        return weight_shard, None
    if scale.ndim != 2:
        raise ValueError(f"main_proj scale must be 2D, got shape={tuple(scale.shape)}")
    scale_start = part.start // block_size
    scale_stop = part.stop // block_size
    return weight_shard, scale[scale_start:scale_stop].contiguous()


def sharded_main_proj_forward(
    aux: torch.Tensor,
    weight_shard: torch.Tensor,
    group: Any | None,
    *,
    world: int,
    rank: int,
    block_size: int = 32,
    full_hidden_size: int | None = None,
    matmul: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Compute local ``aux @ weight_shard.T`` and column all-gather along ``dim=-1``."""
    project = (lambda x, w: x @ w.t()) if matmul is None else matmul
    local = project(aux, weight_shard)
    total_hidden = (
        int(weight_shard.shape[0]) * world
        if full_hidden_size is None
        else int(full_hidden_size)
    )
    part = mtp_main_proj_partition(total_hidden, world, rank, block_size=block_size)
    if part is None or int(weight_shard.shape[0]) == total_hidden:
        return local
    if group is None:
        raise RuntimeError("output-sharded main_proj requires a TP collective group")
    return group.all_gather(local.contiguous(), dim=-1)


def _quant_block_size(quant_config: Any) -> int:
    block_size = getattr(quant_config, "weight_block_size", None)
    if isinstance(block_size, (list, tuple)) and block_size:
        return int(block_size[0])
    if isinstance(block_size, int) and block_size > 0:
        return block_size
    return 32


def make_mtp_main_proj(
    replicated_cls: type,
    column_parallel_cls: type,
    input_size: int,
    output_size: int,
    *,
    bias: bool = False,
    return_bias: bool = False,
    quant_config: Any = None,
    prefix: str = "",
    world_size: int | None = None,
    rank: int | None = None,
) -> Any:
    """Build output-sharded ``ColumnParallelLinear(gather_output=True)`` when eligible.

    Falls back cleanly to ``ReplicatedLinear`` on TP1/TP3/TP6, unaligned output
    sizes, or biased projections.
    """
    if world_size is None or rank is None:
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        world_size = get_tensor_model_parallel_world_size()
        rank = get_tensor_model_parallel_rank()
    block_size = _quant_block_size(quant_config)
    if (
        not bias
        and mtp_main_proj_partition(
            output_size, world_size, rank, block_size=block_size
        )
        is not None
    ):
        return column_parallel_cls(
            input_size,
            output_size,
            bias=False,
            gather_output=True,
            return_bias=return_bias,
            quant_config=quant_config,
            prefix=prefix,
        )
    return replicated_cls(
        input_size,
        output_size,
        bias=bias,
        return_bias=return_bias,
        quant_config=quant_config,
        prefix=prefix,
    )
