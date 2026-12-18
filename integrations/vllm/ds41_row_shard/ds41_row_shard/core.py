"""Row ownership for DeepSeek-V4.1 prefill: the model math, free of vLLM imports.

A tensor-parallel (TP) rank normally holds every token row of a forward and
repeats the four-stream hyperconnection (mHC) arithmetic on all of them; the
attention and MoE branches each end in an all-reduce of a ``(rows, hidden)``
partial sum. With row ownership, rank ``r`` of ``W`` keeps only rows
``[r * q, (r + 1) * q)`` (``q = rows / W``) of the residual stream and its
mixes, for every layer before the compressed-encoder/decoder (CED) boundary:

* the attention mHC runs on the owned rows, and one all-gather rebuilds the
  full-row attention input, which attention consumes unchanged;
* attention returns its TP partial unreduced, and a reduce-scatter leaves each
  rank the summed rows it owns;
* the FFN mHC runs on the owned rows, one all-gather rebuilds the MoE input,
  the MoE returns its partial unreduced and a reduce-scatter sums it.

The all-reduce of a partial equals its reduce-scatter followed by an
all-gather, so each layer moves the same bytes as before, while the per-row
mHC work falls by a factor of ``W``. Engram layers stay owned: their staged
table rows are all-reduced exactly as the image does, then each rank mixes its
own rows. At the CED boundary layer the attention input is gathered in full
(the global KV write needs every encoder row) and the residual stream is
compacted to the decoder's replay rows by a masked sum, so no full-row residual
is ever rebuilt. Layers after the boundary run the image's code unchanged.

Everything here takes its collectives and kernels from arguments, so the CPU
tests drive it with simulated ranks; ``__init__`` binds the image's objects.
"""

from __future__ import annotations

import math
import sys
import threading
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

MIN_OWNED_ROWS = 512
"""Smallest owned row count admitted: below it the collectives' fixed cost dominates."""

SUPPORTED_WORLDS = (2, 4, 8)


class RowShardRefused(RuntimeError):
    """A static precondition of row ownership does not hold for this model."""


class _EncoderOnlyDone(Exception):
    """Internal short-circuit signal after Layer-20 global KV write."""

    def __init__(self, dtype: Any, device: Any) -> None:
        self.dtype = dtype
        self.device = device


@dataclass(frozen=True)
class Geometry:
    """The rows one rank owns in one forward."""

    rows: int
    world: int
    rank: int

    @property
    def owned(self) -> int:
        return self.rows // self.world

    @property
    def start(self) -> int:
        return self.rank * self.owned


def row_geometry(rows: int, world: int, rank: int, min_owned: int = MIN_OWNED_ROWS):
    """Return this rank's ``Geometry`` or ``None`` when ``rows`` cannot be owned.

    Rows must divide evenly: padding rows would write cache slots they do not
    own, so a non-dividing forward keeps the image's full-row path.
    """
    if world not in SUPPORTED_WORLDS or not 0 <= rank < world:
        return None
    if rows <= 0 or rows % world or rows // world < min_owned:
        return None
    return Geometry(rows, world, rank)


def owned_layers(decoder_start: int | None, num_layers: int, aux_layers) -> range:
    """Layer indices that run on owned rows; the last one is the CED boundary.

    Raises ``RowShardRefused`` when the model has no CED boundary, or when a
    draft model reads an auxiliary hidden state from an owned layer. The image
    reconstructs that state after layer ``idx`` when ``idx + 1`` is listed;
    for ``idx < decoder_start`` the tensors hold owned rows. After the boundary
    layer (``idx + 1 == decoder_start + 1``) they are already the compacted
    decoder rows, identical on every rank, so that entry is allowed.
    """
    if decoder_start is None or not 0 < decoder_start < num_layers:
        raise RowShardRefused("row ownership requires a CED decoder boundary")
    clash = sorted(a for a in aux_layers if 1 <= a <= decoder_start)
    if clash:
        raise RowShardRefused(
            f"auxiliary hidden states {clash} would read owned rows of layers "
            f"0..{decoder_start - 1}"
        )
    return range(decoder_start + 1)


class _State(threading.local):
    def __init__(self) -> None:
        self.ownership: Ownership | None = None
        self.defer_attention = 0
        self.route_owner: Ownership | None = None
        self.compressor_inputs = None
        self.encoder_only_layer: Any = None
        self.prequant_ffn: Any = None


STATE = _State()
"""Per-thread forward state; vLLM runs one model forward per worker thread."""


@dataclass
class Ownership:
    """One forward's row ownership: collectives, accounting and helpers.

    ``group`` provides ``all_reduce(t)``, ``reduce_scatter(t, dim=0)`` and
    ``all_gather(t, dim=0)`` over the TP ranks in rank order (vLLM's
    ``GroupCoordinator``). ``gather_rows(source, indices)`` gathers first-axis
    rows and zeroes rows whose index is negative or out of range (the image's
    ``vllm::dsv41_gather_rows``).
    """

    geometry: Geometry
    group: Any
    gather_rows: Callable[[Any, Any], Any]
    layer_index: dict[int, int]
    boundary: int
    reduce_scatters: int = 0
    all_gathers: int = 0
    compactions: int = 0
    deferred_attention: int = 0
    engram_layers: int = 0
    engram_reduce_scatters: int = 0
    engram_a2a: int = 0
    indexer_gathers: int = 0
    compact_routes: bool = False
    route_gathers: int = 0
    local_queries: bool = False
    local_attention_layers: int = 0
    gather_kv_latents: bool = False
    kv_latent_gathers: int = 0
    gather_compressor_latents: bool = False
    compressor_latent_gathers: int = 0
    band_engram: bool = False
    layers_seen: list[int] = field(default_factory=list)
    compaction_reduces: int = 0
    shard_indexer: bool = True
    local_indexer: bool = False
    local_indexer_layers: int = 0
    gather_boundary_latents: bool = False
    boundary_latent_gathers: int = 0
    encoder_only: bool = False
    ffn_mxfp8: bool = False
    ffn_mxfp8_gathers: int = 0
    shared_expert_mxfp8_layers: int = 0
    shared_expert_swiglu_mxfp8_layers: int = 0

    # -- row views ---------------------------------------------------------
    def local(self, tensor: Any) -> Any:
        """This rank's rows of a full-row tensor (a view)."""
        if tensor.shape[0] != self.geometry.rows:
            raise RuntimeError(
                f"row ownership expected {self.geometry.rows} rows, got "
                f"{tensor.shape[0]}"
            )
        return tensor.narrow(0, self.geometry.start, self.geometry.owned)

    # -- collectives -------------------------------------------------------
    def reduce_scatter(self, partial: Any) -> Any:
        """Sum a full-row TP partial and keep this rank's rows."""
        rows = self.geometry.rows
        if partial.shape[0] != rows:
            raise RuntimeError("row-ownership reduce-scatter needs a full-row partial")
        flat = partial.reshape(rows, -1)
        if not flat.is_contiguous():
            flat = flat.contiguous()
        out = self.group.reduce_scatter(flat, dim=0)
        self.reduce_scatters += 1
        return out.view(self.geometry.owned, *partial.shape[1:])

    def all_gather(self, owned: Any) -> Any:
        """Concatenate every rank's owned rows in rank order."""
        if owned.shape[0] != self.geometry.owned:
            raise RuntimeError("row-ownership all-gather needs owned rows")
        source = owned if owned.is_contiguous() else owned.contiguous()
        out = self.group.all_gather(source, dim=0)
        self.all_gathers += 1
        return out

    def can_all_to_all_single(self) -> bool:
        """Whether the TP group or its device communicator exposes ``all_to_all_single``."""
        dev_comm = getattr(self.group, "device_communicator", None)
        return callable(getattr(dev_comm, "all_to_all_single", None)) or callable(
            getattr(self.group, "all_to_all_single", None)
        )

    def all_to_all_single(self, output: Any, input_: Any) -> Any:
        """Run equal-split ``all_to_all_single(output, input_)`` over the TP group."""
        dev_comm = getattr(self.group, "device_communicator", None)
        fn = getattr(dev_comm, "all_to_all_single", None)
        if not callable(fn):
            fn = getattr(self.group, "all_to_all_single", None)
        if not callable(fn):
            raise RuntimeError("TP group does not expose all_to_all_single")
        return fn(output, input_)

    def compact(self, owned: Any, indices: Any) -> Any:
        """Gather global rows ``indices`` of an owned tensor onto every rank.

        Each rank contributes the indexed rows it owns and zeros elsewhere;
        a sum over the ranks then holds every row exactly once. Adding zeros
        is exact for finite values, so the result equals a gather from the
        full-row tensor; invalid (negative) indices yield zero rows, as the
        image's gather does.
        """
        start, count = self.geometry.start, self.geometry.owned
        local = indices - start
        mine = (indices >= start) & (local < count)
        local = local.masked_fill(~mine, -1)
        rows = self.gather_rows(owned, local)
        if not rows.is_contiguous():
            rows = rows.contiguous()
        self.compactions += 1
        self.compaction_reduces += 1
        return self.group.all_reduce(rows)

    def compact_group(self, tensors: Sequence[Any], indices: Any) -> tuple[Any, ...]:
        """Gather global rows ``indices`` of owned tensors via dtype-grouped all-reduces.

        Tensors sharing a dtype are packed along the last axis so one collective
        reduces the whole dtype group without changing finite arithmetic.
        """
        if not tensors:
            return ()
        import torch

        start, count = self.geometry.start, self.geometry.owned
        local = indices - start
        mine = (indices >= start) & (local < count)
        local = local.masked_fill(~mine, -1)
        out_rows = indices.numel()
        gathered = [self.gather_rows(tensor, local) for tensor in tensors]
        groups: dict[Any, list[int]] = {}
        for idx, rows in enumerate(gathered):
            groups.setdefault(rows.dtype, []).append(idx)
        results: list[Any] = [None] * len(tensors)
        for member_indices in groups.values():
            if len(member_indices) == 1:
                idx = member_indices[0]
                rows = gathered[idx]
                if not rows.is_contiguous():
                    rows = rows.contiguous()
                results[idx] = self.group.all_reduce(rows)
            else:
                widths = [math.prod(tensors[idx].shape[1:]) for idx in member_indices]
                packed = torch.cat(
                    [
                        gathered[idx].reshape(out_rows, width)
                        for idx, width in zip(member_indices, widths, strict=True)
                    ],
                    dim=-1,
                )
                reduced = self.group.all_reduce(packed)
                for idx, part in zip(
                    member_indices, reduced.split(widths, dim=-1), strict=True
                ):
                    results[idx] = part.contiguous().view(
                        out_rows, *tensors[idx].shape[1:]
                    )
        self.compactions += len(tensors)
        self.compaction_reduces += len(groups)
        return tuple(results)

    @contextmanager
    def unreduced_attention(self):
        """Have the image's WO projection return its TP partial unreduced."""
        STATE.defer_attention += 1
        try:
            yield
        finally:
            STATE.compressor_inputs = None
            STATE.defer_attention -= 1

    # -- accounting --------------------------------------------------------
    def finish(self) -> None:
        """Check that every owned layer ran its collectives exactly once."""
        expected_layers = list(range(self.boundary + 1))
        if self.layers_seen != expected_layers:
            raise RuntimeError(
                f"row ownership saw layers {self.layers_seen}, expected "
                f"{expected_layers}"
            )
        full = self.boundary  # layers 0 .. boundary-1 run both branches owned
        if self.boundary_latent_gathers not in (0, 1) or (
            self.boundary_latent_gathers and not self.gather_boundary_latents
        ):
            raise RuntimeError(
                "row-ownership boundary latent accounting mismatch: "
                f"boundary_latent_gathers={self.boundary_latent_gathers} "
                f"gather_boundary_latents={self.gather_boundary_latents}"
            )
        if self.encoder_only:
            compactions_ok = self.compactions == 0 and self.compaction_reduces == 0
        else:
            expected_compactions = 5 if self.boundary_latent_gathers else 4
            compactions_ok = (
                self.compactions == expected_compactions
                and 1 <= self.compaction_reduces <= expected_compactions
            )
        if (
            self.reduce_scatters != 2 * full - self.local_attention_layers + self.engram_reduce_scatters
            or self.all_gathers != 2 * full + 1
            or not compactions_ok
            or self.deferred_attention != full
        ):
            raise RuntimeError(
                "row-ownership collective accounting mismatch: "
                f"RS={self.reduce_scatters} AG={self.all_gathers} "
                f"compact={self.compactions} compact_reduces={self.compaction_reduces} "
                f"deferred={self.deferred_attention} "
                f"Engram RS={self.engram_reduce_scatters} "
                f"boundary_latents={self.boundary_latent_gathers} "
                f"encoder_only={self.encoder_only} "
                f"for {full} owned layers and one boundary"
            )


def attention_reduce(local: Any, all_reduce: Callable[[Any], Any]) -> Any:
    """The WO projection's TP reduction, skipped while ownership defers it."""
    if STATE.defer_attention:
        own = STATE.ownership
        if own is not None:
            own.deferred_attention += 1
        return local
    return all_reduce(local)


def is_local_indexer(attention: Any, own: Ownership | None) -> bool:
    """Whether ``attention`` keeps its indexer query and top-k rows rank-local."""
    return (
        own is not None
        and own.local_indexer
        and own.local_queries
        and own.gather_kv_latents
        and own.gather_compressor_latents
        and getattr(attention, "_ds41_query_replica", None) is not None
        and getattr(attention, "compressor", None) is not None
        and getattr(attention, "indexer", None) is not None
        and not getattr(attention, "is_draft", False)
        and 0 <= attention.layer_id < own.boundary
        and attention.layer_id != attention.candidate_source_layer
    )


def indexer_score_offsets(attention: Any, rows: int, chunk_rows: int) -> range:
    """Keep native scoring tiles intact while assigning them to row owners."""
    own = STATE.ownership
    if (
        own is None
        or rows != own.geometry.rows
        or attention.is_draft
        or not 0 <= attention.layer_id < own.boundary
        or attention.layer_id == attention.candidate_source_layer
    ):
        return range(0, rows, chunk_rows)
    first = own.geometry.start
    if is_local_indexer(attention, own):
        return range(first, first + own.geometry.owned, chunk_rows)
    if not own.shard_indexer or own.geometry.owned % chunk_rows != 0:
        return range(0, rows, chunk_rows)
    return range(first, first + own.geometry.owned, chunk_rows)


def indexer_score_end(attention: Any, offset: int, chunk_rows: int, rows: int) -> int:
    """Upper global row bound for one indexer scoring tile."""
    own = STATE.ownership
    if own is not None and rows == own.geometry.rows and is_local_indexer(attention, own):
        return min(offset + chunk_rows, own.geometry.start + own.geometry.owned)
    return min(offset + chunk_rows, rows)


def index_slice(
    tensor: Any, offset: int, end: int, attention: Any = None
) -> Any:
    """Slice an indexer query tensor in local or global row coordinates."""
    own = STATE.ownership
    if (
        own is not None
        and tensor.shape[0] == own.geometry.owned
        and (
            attention is None
            or (STATE.defer_attention > 0 and is_local_indexer(attention, own))
        )
    ):
        start = own.geometry.start
        if offset < start or end > start + own.geometry.owned:
            raise RuntimeError(
                f"local indexer slice [{offset}, {end}) outside owned range "
                f"[{start}, {start + own.geometry.owned})"
            )
        return tensor[offset - start : end - start]
    return tensor[offset:end]


def publish_index_rows(attention: Any, rows: int, chunk_rows: int) -> None:
    """Assemble the full-row top-k table before tensor-parallel attention reads it."""
    own = STATE.ownership
    if own is not None and rows == own.geometry.rows and is_local_indexer(attention, own):
        own.local_indexer_layers += 1
        return
    offsets = indexer_score_offsets(attention, rows, chunk_rows)
    count = offsets.stop - offsets.start
    if count == rows:
        return
    indices = attention.topk_indices_buffer[:rows]
    selected = indices.narrow(0, offsets.start, count).contiguous()
    indices.copy_(own.group.all_gather(selected, dim=0))
    own.indexer_gathers += 1


def gate_owned_routes(runner: Any, hidden_states: Any) -> Any:
    """Run the original gate on the rows that will select experts."""
    own = STATE.route_owner
    if (
        own is not None
        and hidden_states.shape[0] == own.geometry.rows
        and not runner.is_monolithic
        and not runner.do_naive_dispatch_combine
        and runner.moe_config.pcp_size == 1
    ):
        hidden_states = own.local(hidden_states)
    logits, _ = runner.gate(hidden_states)
    return logits


def select_owned_routes(
    runner: Any, *, hidden_states: Any, router_logits: Any,
    topk_indices_dtype: Any, input_ids: Any,
) -> tuple[Any, Any]:
    """Publish each owner's selected IDs and FP32 weight bits to the TP group."""
    own = STATE.route_owner
    if own is None or router_logits.shape[0] == hidden_states.shape[0]:
        return runner.router.select_experts(
            hidden_states=hidden_states, router_logits=router_logits,
            topk_indices_dtype=topk_indices_dtype, input_ids=input_ids,
        )
    if router_logits.shape[0] != own.geometry.owned:
        raise RuntimeError("owned MoE gate did not return its rank's rows")
    import torch

    weights, ids = runner.router.select_experts(
        hidden_states=own.local(hidden_states), router_logits=router_logits,
        topk_indices_dtype=topk_indices_dtype,
        input_ids=None if input_ids is None else own.local(input_ids),
    )
    if weights.dtype != torch.float32:
        raise RuntimeError("compact MoE routing requires FP32 weights")
    # Expert IDs fit in int32. Preserve the weight bits, including signed zero.
    record = torch.cat((weights.contiguous().view(torch.int32), ids.to(torch.int32)), dim=-1)
    gathered = own.group.all_gather(record, dim=0)
    own.route_gathers += 1
    width = weights.shape[-1]
    weights = gathered[:, :width].contiguous().view(torch.float32)
    ids = gathered[:, width:].to(ids.dtype).contiguous()
    return weights, ids


def moe_unreduced(ffn: Any, hidden_states: Any, input_ids: Any) -> Any:
    """``DeepseekV4MoE.forward`` without its final TP all-reduce or dtype cast.

    Mirrors the image's non-mega path (``_forward_fused_moe``) and asks the
    MoE runner to defer the reduction it would otherwise apply; the caller
    sums the partial and then casts, in the image's order.
    """
    if getattr(ffn, "use_mega_moe", False):
        raise RowShardRefused("row ownership does not support the mega-MoE path")
    gate = ffn.gate
    if getattr(gate, "tid2eid", None) is not None and input_ids is None:
        raise ValueError("DeepSeek V4 hash MoE routing requires input_ids.")
    if getattr(gate, "bias_vl", None) is not None and input_ids is None:
        raise ValueError("DeepSeek V4 vision MoE routing requires input_ids.")
    shape = hidden_states.shape
    partial = ffn.experts(
        hidden_states=hidden_states,
        router_logits=hidden_states,
        input_ids=input_ids,
        defer_tp_reduction=True,
    )
    return partial.view(shape)


def reduce_engram_lookup(own: Ownership, partial: Any, max_band_bytes: int) -> Any:
    """Reduce each feature band to its row owner in original column order."""
    import torch

    row_bytes_per_column = partial.shape[0] * partial.element_size()
    columns = partial.shape[-1]
    step = max(8, max_band_bytes // (8 * row_bytes_per_column) * 8)
    if not own.band_engram or step >= columns:
        own.engram_reduce_scatters += 1
        return own.reduce_scatter(partial)
    bands = []
    for start in range(0, columns, step):
        bands.append(own.reduce_scatter(partial[:, start:start + step]))
    own.engram_reduce_scatters += len(bands)
    return torch.cat(bands, dim=-1)


def _owned_column_parallel_wkv(wkv: Any, rows: Any, own: Ownership) -> Any:
    """Compute ``wkv`` without full-row ``all_gather``, exchanging shards via ``all_to_all_single``.

    With ``ColumnParallelLinear(gather_output=True)``, calling ``wkv(rows)``
    all-gathers ``[rows, world * out_shard]`` across ranks only for
    ``own.local(...)`` to discard ``(world - 1) / world`` of it. Computing the
    rank-local projection ``[rows, out_shard]`` and running an equal-split
    ``all_to_all_single`` moves ``1 / (world - 1)`` as many bytes for 4 ranks
    while producing a bit-exact owned slice.
    """
    world = own.geometry.world
    owned = own.geometry.owned
    quant_method = getattr(wkv, "quant_method", None)
    if (
        not getattr(wkv, "gather_output", False)
        or getattr(wkv, "return_bias", False)
        or not callable(getattr(quant_method, "apply", None))
        or getattr(wkv, "tp_size", world) != world
        or rows.ndim != 2
        or rows.shape[0] != own.geometry.rows
        or not own.can_all_to_all_single()
    ):
        return own.local(wkv(rows))

    import torch

    bias = wkv.bias if not getattr(wkv, "skip_bias_add", False) else None
    local_proj = quant_method.apply(wkv, rows, bias)
    if isinstance(local_proj, tuple):
        local_proj = local_proj[0]
    if not local_proj.is_contiguous():
        local_proj = local_proj.contiguous()
    if (
        local_proj.ndim != 2
        or local_proj.shape[0] != own.geometry.rows
        or (local_proj.numel() * local_proj.element_size()) % (world * 16) != 0
    ):
        return own.local(wkv(rows))

    recv = torch.empty_like(local_proj)
    own.all_to_all_single(recv, local_proj)
    own.engram_a2a += 1
    out_shard = local_proj.shape[1]
    return (
        recv.view(world, owned, out_shard)
        .permute(1, 0, 2)
        .reshape(owned, world * out_shard)
        .contiguous()
    )


def owned_engram(
    engram: Any, residual: Any, hash_ids: Any, token_mask: Any, own: Ownership
) -> Any:
    """``Engram.forward`` for owned residual rows.

    Each staged lookup element has one table owner. With a replicated projection,
    reduce-scatter assembles the embedding rows directly on their token owners.
    A column-parallel projection computes each rank's output shard over all rows
    and exchanges owned row slices via ``all_to_all_single`` (falling back to
    ``own.local(engram.wkv(rows))`` when unavailable).
    """
    module = sys.modules[type(engram).__module__]
    if (
        engram.embed_tokens.table_memory == "disk"
        and (
            not engram._disk_prepared
            or engram._disk_prepared_tokens < hash_ids.shape[0]
        )
    ):
        raise RuntimeError("Disk Engram output is not prepared")
    partial = engram.staged_rows[: hash_ids.shape[0]]
    if type(engram.wkv).__name__ == "ReplicatedLinear":
        rows = reduce_engram_lookup(own, partial, 80 * 1024**2)
        kv = engram.wkv(rows)
    else:
        rows = module.tensor_model_parallel_all_reduce(partial)
        kv = _owned_column_parallel_wkv(engram.wkv, rows, own)
    state = residual.flatten(1)
    out = state.new_empty(state.shape)
    mask = None if token_mask is None else own.local(token_mask)
    module.hyperconnection.run_engram_mix(
        state,
        kv,
        engram.norm_weights,
        eps=engram.eps,
        plan=engram.mix_plans[mask is not None],
        out=out,
        token_mask=mask,
    )
    own.engram_layers += 1
    return out.view_as(residual)


def owned_layer_forward(
    layer: Any,
    own: Ownership,
    index: int,
    x: Any,
    positions: Any,
    input_ids: Any,
    pre_mix: Any = None,
    post_mix: Any = None,
    res_mix: Any = None,
    residual: Any = None,
    engram_hashes: Any = None,
    engram_mask: Any = None,
    ced_indices: Any = None,
):
    """``DeepseekV4DecoderLayer.forward`` for a layer at or before the boundary.

    Inputs and outputs follow the image's layer: before the boundary the
    returned ``x``, ``residual``, mixes and ``ffn_pre`` hold owned rows; the
    boundary layer returns decoder (compacted) rows on every rank, which is
    what the image's next layer expects.
    """
    if index != len(own.layers_seen):
        raise RuntimeError(f"row ownership reached layer {index} out of order")
    own.layers_seen.append(index)
    boundary = index == own.boundary
    if boundary != (ced_indices is not None):
        raise RuntimeError("CED indices must arrive exactly at the boundary layer")

    if residual is None:
        # First layer: the embedding output holds every row on every rank.
        x = own.local(x)
        if pre_mix is not None:
            pre_mix = own.local(pre_mix)
    previous_output = x if residual is not None else None
    apply_engram = layer.engram is not None and engram_hashes is not None
    if residual is None:
        residual = x
    elif apply_engram:
        residual = layer._b12x_mhc.post(x, residual, post_mix, res_mix)
        previous_output = None
    if apply_engram:
        if residual.ndim == 2:
            residual = residual[:, None, :].expand(-1, layer.hc_mult, -1).contiguous()
        residual = owned_engram(
            layer.engram,
            residual,
            engram_hashes[:, layer.engram.layer_hash_index],
            engram_mask,
            own,
        )
    fn = layer.hc_attn_fn_broadcast if residual.ndim == 2 else layer.hc_attn_fn
    residual, post_mix, res_mix, x, attn_pre = layer._b12x_mhc.pre(
        residual,
        fn,
        layer.hc_attn_scale,
        layer.hc_attn_base,
        layer.attn_norm.weight,
        pre_mix,
        previous_output=previous_output,
        previous_post=post_mix if previous_output is not None else None,
        previous_comb=res_mix if previous_output is not None else None,
    )
    local_attention = (
        not boundary and own.local_queries
        and getattr(layer.attn, "_ds41_query_replica", None) is not None
    )
    local_input = (
        local_attention and own.gather_kv_latents
        and (
            (layer.attn.compressor is None and layer.attn.indexer is None)
            or (
                own.gather_compressor_latents and layer.attn.compressor is not None
                and layer.attn.indexer is not None
            )
        )
    )
    compressor = getattr(layer.attn, "compressor", None)
    use_boundary_latents = (
        boundary
        and own.gather_boundary_latents
        and compressor is not None
        and getattr(compressor, "compress_ratio", None) == 1
        and getattr(compressor, "_values", None) is not None
    )
    if not local_input and not use_boundary_latents:
        x = own.all_gather(x)

    if boundary:
        # The global KV write reads every encoder row; the decoder keeps only
        # the replay rows, so the residual stream is compacted, not gathered.
        if use_boundary_latents:
            compressor._project(x)
            values = own.all_gather(compressor._values[: own.geometry.owned])
            compressor._values[: own.geometry.rows].copy_(values)
            own.boundary_latent_gathers += 1
            STATE.compressor_inputs = (compressor, None, own.geometry.rows, None)
            try:
                global_kv_ready = layer.attn.prepare_global_kv(positions, x)
            finally:
                STATE.compressor_inputs = None
        else:
            global_kv_ready = layer.attn.prepare_global_kv(positions, x)
        if own.encoder_only:
            raise _EncoderOnlyDone(x.dtype, x.device)
        if use_boundary_latents:
            x, residual, post_mix, res_mix, attn_pre = own.compact_group(
                (x, residual, post_mix, res_mix, attn_pre), ced_indices
            )
        else:
            x = own.gather_rows(x, ced_indices)
            residual, post_mix, res_mix, attn_pre = own.compact_group(
                (residual, post_mix, res_mix, attn_pre), ced_indices
            )
        positions = own.gather_rows(positions, ced_indices)
        if input_ids is not None:
            input_ids = own.gather_rows(input_ids, ced_indices)
        x = layer.attn(positions, x, None, global_kv_ready=global_kv_ready)
        residual, post_mix, res_mix, x, ffn_pre = layer._b12x_mhc.post_pre(
            x,
            residual,
            post_mix,
            res_mix,
            layer.hc_ffn_fn,
            layer.hc_ffn_scale,
            layer.hc_ffn_base,
            layer.ffn_norm.weight,
            attn_pre,
        )
        x = layer.ffn(x, input_ids)
        return x, residual, post_mix, res_mix, ffn_pre

    with own.unreduced_attention():
        partial = layer.attn(positions, x, None, global_kv_ready=None)
    if local_attention:
        x = partial
        own.local_attention_layers += 1
    else:
        x = own.reduce_scatter(partial)
    residual, post_mix, res_mix, x, ffn_pre = layer._b12x_mhc.post_pre(
        x,
        residual,
        post_mix,
        res_mix,
        layer.hc_ffn_fn,
        layer.hc_ffn_scale,
        layer.hc_ffn_base,
        layer.ffn_norm.weight,
        attn_pre,
    )
    if own.ffn_mxfp8:
        from .ffn_mxfp8 import can_run_prequant_ffn, run_prequant_ffn_unreduced

        if can_run_prequant_ffn(layer.ffn, x, own):
            partial = run_prequant_ffn_unreduced(layer.ffn, x, input_ids, own)
            x = own.reduce_scatter(partial).to(x.dtype)
            return x, residual, post_mix, res_mix, ffn_pre
    x = own.all_gather(x)
    # The image casts the reduced MoE output to the input dtype; sum first.
    STATE.route_owner = own if own.compact_routes else None
    try:
        partial = moe_unreduced(layer.ffn, x, input_ids)
    finally:
        STATE.route_owner = None
    x = own.reduce_scatter(partial).to(x.dtype)
    return x, residual, post_mix, res_mix, ffn_pre


def encoder_only_boundary_forward(
    layer: Any,
    x: Any,
    positions: Any,
    pre_mix: Any = None,
    post_mix: Any = None,
    res_mix: Any = None,
    residual: Any = None,
    engram_hashes: Any = None,
    engram_mask: Any = None,
) -> None:
    """Run only the pre-boundary global KV write of ``DeepseekV4DecoderLayer.forward``."""
    previous_output = x if residual is not None else None
    apply_engram = layer.engram is not None and engram_hashes is not None
    if residual is None:
        residual = x
    elif apply_engram:
        residual = layer._b12x_mhc.post(x, residual, post_mix, res_mix)
        previous_output = None
    if apply_engram:
        if residual.ndim == 2:
            residual = (
                residual[:, None, :].expand(-1, layer.hc_mult, -1).contiguous()
            )
        residual = layer.engram(
            residual, engram_hashes[:, layer.engram.layer_hash_index], engram_mask
        )
    fn = layer.hc_attn_fn_broadcast if residual.ndim == 2 else layer.hc_attn_fn
    residual, post_mix, res_mix, x, attn_pre = layer._b12x_mhc.pre(
        residual,
        fn,
        layer.hc_attn_scale,
        layer.hc_attn_base,
        layer.attn_norm.weight,
        pre_mix,
        previous_output=previous_output,
        previous_post=post_mix if previous_output is not None else None,
        previous_comb=res_mix if previous_output is not None else None,
    )
    layer.attn.prepare_global_kv(positions, x)
    raise _EncoderOnlyDone(x.dtype, x.device)


def is_encoder_only_batch(
    model_state: Any,
    input_batch: Any,
    *,
    force_full: bool = False,
    ced_window: int = 128,
) -> tuple[bool, list[tuple[str, int]]]:
    """Return ``(eligible, [(req_id, end_i), ...])`` for encoder-only prefill.

    A batch is eligible when every request is still prefilling with strictly
    more than ``ced_window`` prompt tokens remaining after this chunk, none
    needs prompt logprobs, KV transfer is disabled, and full decoder capture
    is not requested.
    """
    if force_full or getattr(model_state, "ced_state", None) is None:
        return False, []
    vllm_config = getattr(model_state, "vllm_config", None)
    if getattr(vllm_config, "kv_transfer_config", None) is not None:
        return False, []
    parallel_config = getattr(vllm_config, "parallel_config", None)
    if (
        getattr(parallel_config, "pipeline_parallel_size", 1) != 1
        or bool(getattr(parallel_config, "use_ubatching", False))
    ):
        return False, []
    draft_tokens = getattr(input_batch, "num_draft_tokens", 0)
    if isinstance(draft_tokens, int):
        has_draft = draft_tokens > 0
    elif draft_tokens is None:
        has_draft = False
    elif hasattr(draft_tokens, "any"):
        has_draft = bool(draft_tokens.any())
    elif isinstance(draft_tokens, dict):
        has_draft = any(bool(v) for v in draft_tokens.values())
    else:
        has_draft = bool(draft_tokens)
    if has_draft:
        return False, []
    nr = getattr(input_batch, "num_reqs", 0)
    if nr <= 0:
        return False, []
    req_ids = getattr(input_batch, "req_ids", None)
    is_prefilling = getattr(input_batch, "is_prefilling_np", None)
    prefill_len = getattr(input_batch, "prefill_len_np", None)
    computed = getattr(input_batch, "num_computed_prefill_tokens_np", None)
    scheduled = getattr(input_batch, "num_scheduled_tokens", None)
    if (
        req_ids is None
        or len(req_ids) < nr
        or is_prefilling is None
        or prefill_len is None
        or computed is None
        or scheduled is None
    ):
        return False, []
    prompt_logprobs = getattr(model_state, "_ced_prompt_logprobs", ())
    ends: list[tuple[str, int]] = []
    for i in range(nr):
        req_id = req_ids[i]
        if req_id in prompt_logprobs or not bool(is_prefilling[i]):
            return False, []
        end_i = int(computed[i]) + int(scheduled[i])
        if int(prefill_len[i]) - end_i <= ced_window:
            return False, []
        ends.append((req_id, end_i))
    return True, ends
