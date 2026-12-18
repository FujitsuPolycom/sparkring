"""vLLM general plugin for row-owned DeepSeek-V4.1-Flash prefill.

Status: research-only. The CPU suite in ``tests/`` checks the owned-row
forward against the image's own layer code on simulated ranks. It also checks
the source pins and attention edit against an extracted serving image.

The source pins target SparkRing installer image
``dev-20261013-dcp2prefill-status038-sircl-tp6`` with B12X attention and experts.

Flag: ``DS41_ROW_SHARD_PREFILL=1`` selects row ownership; unset or ``0``
leaves the image untouched (the plugin then installs nothing). Optional
``DS41_ROW_SHARD_MIN_OWNED_ROWS`` (default 512) is the smallest per-rank row
count admitted. Every rank must set the same values; startup votes on them.

What changes when a forward is admitted (``core`` explains the math):

* ``DeepseekV4Model.forward`` decides admission and holds the forward's
  ``Ownership``; ``DeepseekV4DecoderLayer.forward`` runs layers ``0`` through
  the CED boundary (layer ``ced_decoder_start``) on owned rows.
* ``DeepseekV4Attention._o_proj`` gets one line edited: its TP all-reduce
  goes through ``_ds41_row_shard_attention_reduce``, which skips the reduction
  only while an owned layer asks for the unreduced partial.
* The MoE runner is called with ``defer_tp_reduction=True``. The runner
  validates that request with GLM's ``validate_moe_deferral``, which admits
  TP2 and TP4 only; for the duration of a deferred call this plugin
  substitutes the same checks with TP8 admitted as well.

Admission (all ranks vote; one ineligible rank keeps every rank on the image
path): eager forward (no CUDA-graph replay, capture or compilation), no
micro-batches, first pipeline stage of a single-stage pipeline, CED indices
present, rows divisible by the TP size with at least the minimum per rank,
attention metadata for every row with no padding (``num_actual_tokens``
equal to the row count) and not a pure decode step. Mixed batches of prefill
and decode rows are admitted: owned rows only change which rank computes
row-local work, and attention still reads every row.

Mechanism: before any edit or wrapper is installed the SHA-256 of each file
in ``PINS`` must equal the recorded value; otherwise startup fails with
``PatchRefused``. No file is written. Modules not imported yet are patched
right after their first import (a ``sys.meta_path`` finder).
"""

from __future__ import annotations

import functools
import importlib.abc
import importlib.machinery
import importlib.util
from inspect import unwrap
import logging
import os
import sys
import threading
from typing import Any

from .core import (
    MIN_OWNED_ROWS,
    STATE,
    SUPPORTED_WORLDS,
    Ownership,
    RowShardRefused,
    _EncoderOnlyDone,
    attention_reduce,
    encoder_only_boundary_forward,
    gate_owned_routes,
    index_slice,
    indexer_score_end,
    indexer_score_offsets,
    is_encoder_only_batch,
    owned_layer_forward,
    owned_layers,
    publish_index_rows,
    row_geometry,
    select_owned_routes,
)
from .ffn_mxfp8 import attach_swiglu_mxfp8_provider, probe_b12x_ffn_capabilities
from .ffn_mxfp8 import patch_b12x_moe as _patch_b12x_moe
from .mtp_shard import DSPARK_MAIN_PROJ_EDIT, make_mtp_main_proj
from .source_edit import PatchRefused, edit_function, file_sha256

PLUGIN_NAME = "ds41_row_shard"
PLUGIN_VERSION = "0.1.0"
FLAG = "DS41_ROW_SHARD_PREFILL"
MIN_ROWS_FLAG = "DS41_ROW_SHARD_MIN_OWNED_ROWS"
INDEXER_FLAG = "DS41_ROW_SHARD_INDEXER"
ROUTES_FLAG = "DS41_ROW_SHARD_COMPACT_ROUTES"
LOCAL_QUERIES_FLAG = "DS41_ROW_SHARD_LOCAL_QUERIES"
KV_LATENTS_FLAG = "DS41_ROW_SHARD_KV_LATENTS"
COMPRESSOR_LATENTS_FLAG = "DS41_ROW_SHARD_COMPRESSOR_LATENTS"
ENGRAM_BANDS_FLAG = "DS41_ROW_SHARD_ENGRAM_BANDS"
LOCAL_INDEXER_FLAG = "DS41_ROW_SHARD_LOCAL_INDEXER"
BOUNDARY_LATENTS_FLAG = "DS41_ROW_SHARD_BOUNDARY_LATENTS"
ENCODER_ONLY_FLAG = "DS41_ROW_SHARD_ENCODER_ONLY"
FFN_MXFP8_FLAG = "DS41_ROW_SHARD_FFN_MXFP8"
MTP_SHARD_FLAG = "DS41_ROW_SHARD_MTP_SHARD"
MARKER = "__ds41_row_shard__"
IMAGE = "dev-20261013-dcp2prefill-status038-sircl-tp6"

B12X_MOE_MODULE = "vllm.model_executor.layers.fused_moe.b12x"
MOE_RUNNER_MODULE = "vllm.model_executor.layers.fused_moe.runner.moe_runner"
ATTENTION_MODULE = "vllm.models.deepseek_v4_1.attention"
COMPRESSOR_MODULE = "vllm.models.deepseek_v4_1.compressor"
MODEL_MODULE = "vllm.models.deepseek_v4_1.nvidia.model"
MODEL_STATE_MODULE = "vllm.models.deepseek_v4_1.nvidia.model_state"
DFLASH_SPECULATOR_MODULE = "vllm.v1.worker.gpu.spec_decode.dflash.speculator"
DSPARK_MODULE = "vllm.models.deepseek_v4_1.nvidia.dspark"
GLM_SHARDING_MODULE = "vllm.models.glm5next.nvidia.mhc_prefill_sharding"

PINS: dict[str, tuple[str, str]] = {
    COMPRESSOR_MODULE: (
        "45a881e593f3704e3cc6254a28d15bfc88ddb2d3d7c2494e4b145a4a45605c51",
        "compressor projection buffers and full-batch cache state contracts",
    ),
    # module: (SHA-256 in the image, why the plugin depends on it)
    MODEL_MODULE: (
        "dafb69b36e68c36ba8878c6033e1bc94439526c3d1d9c83edd7c153ad2ba88c8",
        "decoder layer and model loop that core.owned_layer_forward mirrors",
    ),
    ATTENTION_MODULE: (
        "ad71ccd505a368a88cfe366e26ae0d66e1ba83a94d860f7a2e0a29b7e984dc2d",
        "edited _o_proj; prepare_global_kv and forward call contracts",
    ),
    "vllm.models.deepseek_v4_1.common.engram": (
        "efda07bdd54d947852cdf75095905033038cf2a4425d7b234d092a9253c7c811",
        "Engram.forward, which core.owned_engram mirrors on owned rows",
    ),
    "vllm.models.deepseek_v4_1.ced": (
        "fe956af8afeb3c708b0d677d437d985974b556f4edf7f90b54a2dfa344568781",
        "gather_rows zeroes negative indices, which compaction relies on",
    ),
    "vllm.models.deepseek_v4_1.b12x_layers": (
        "d6e3352070bc69329ef0c09a20639c7f1165b02fd1f75e8a07133ef2fdd04503",
        "B12xMHC plans fall back to the capacity plan for fewer rows",
    ),
    MOE_RUNNER_MODULE: (
        "86aa7228e44c8dc6e5d3602bcfede3f4d009c935d97237d6a5ac42b2bcb3d3bc",
        "defer_tp_reduction skips only the final all-reduce",
    ),
    "vllm.models.deepseek_v4.nvidia.model": (
        "109236e3b5868f74922f9d270a2d82776f498855b284666279613002b65016ea",
        "DeepseekV4MoE forward, which core.moe_unreduced mirrors",
    ),
    GLM_SHARDING_MODULE: (
        "61d02201f0288bd58ef76687b8698900e45b45446f37a045c1703f8726c288e3",
        "validate_moe_deferral, substituted for TP8 during deferred calls",
    ),
    MODEL_STATE_MODULE: (
        "7004e7fc0834627a2975a138f7b997806e5a86bab11c80b18997292c59b5aa02",
        "CED staging hook for encoder-only non-terminal prefill",
    ),
    DFLASH_SPECULATOR_MODULE: (
        "af7966ec8ebfef907255b3d990e48ced6f42873ccf916d23c88b0b62ea379671",
        "DFlash propose short-circuit for encoder-only non-terminal prefill",
    ),
    B12X_MOE_MODULE: (
        "ba0c4d1c4891c95d65e0fb736e31eac4c355b7ed495923e8aff5f3821f377bb0",
        "B12xExperts preparation and apply hooks for pre-quantized MXFP8 MoE",
    ),
    DSPARK_MODULE: (
        "b11eee974ebe44d7e63acd09ce902da5520d2574e2c82c1bca719a293a97a1d0",
        "DSparkDeepseekV4Model.main_proj output-sharding edit",
    ),
}

_O_PROJ_EDIT = (
    "            local = get_tp_group().all_reduce(local)\n",
    "            local = _ds41_row_shard_attention_reduce(local)\n",
)
_INDEXER_SCORE_EDITS = (
    (
        "            for offset in range(0, rows, chunk_rows):\n",
        "            for offset in _ds41_indexer_score_offsets(self, rows, chunk_rows):\n",
    ),
    (
        "                end = min(offset + chunk_rows, rows)\n",
        "                end = _ds41_indexer_score_end(self, offset, chunk_rows, rows)\n",
    ),
    (
        "                    q_mxfp4=iq_data[offset:end],\n"
        "                    q_scales=iq_scale[offset:end],\n"
        "                    query_weights=iw[offset:end],\n",
        "                    q_mxfp4=_ds41_index_slice(iq_data, offset, end, self),\n"
        "                    q_scales=_ds41_index_slice(iq_scale, offset, end, self),\n"
        "                    query_weights=_ds41_index_slice(iw, offset, end, self),\n",
    ),
    (
        "                dsa_indexer.select(binding)\n\n",
        "                dsa_indexer.select(binding)\n"
        "            _ds41_publish_index_rows(self, rows, chunk_rows)\n",
    ),
)

_LOG = logging.getLogger("vllm." + PLUGIN_NAME)
_LOCK = threading.Lock()
_REPORTS = 0
_ENCODER_ONLY_REPORTED = False


def _enabled_flag(flag: str) -> bool:
    value = os.environ.get(flag, "0").strip()
    if value not in ("0", "1", ""):
        raise PatchRefused(f"{flag} must be 0 or 1, not {value!r}")
    return value == "1"


def enabled() -> bool:
    return _enabled_flag(FLAG)


def min_owned_rows() -> int:
    value = os.environ.get(MIN_ROWS_FLAG, str(MIN_OWNED_ROWS))
    try:
        rows = int(value)
    except ValueError as exc:
        raise PatchRefused(f"{MIN_ROWS_FLAG} must be an integer") from exc
    if rows < 1:
        raise PatchRefused(f"{MIN_ROWS_FLAG} must be positive")
    return rows


# -- pins --------------------------------------------------------------------
def check_pins() -> None:
    """Refuse unless every pinned file has the recorded SHA-256."""
    for module, (sha256, reason) in PINS.items():
        spec = importlib.util.find_spec(module)
        if spec is None or spec.origin is None:
            raise PatchRefused(f"{module} not found ({reason})")
        actual = file_sha256(spec.origin)
        if actual != sha256:
            raise PatchRefused(
                f"{module} ({spec.origin}) has SHA-256 {actual}, expected "
                f"{sha256} ({reason}); this plugin targets image {IMAGE}"
            )


# -- attention edit ------------------------------------------------------------
def _ds41_row_shard_attention_reduce(local):
    from vllm.distributed import get_tp_group

    return attention_reduce(local, get_tp_group().all_reduce)


def patch_attention(module) -> None:
    if not enabled() and (
        _enabled_flag(ENCODER_ONLY_FLAG) or _enabled_flag(MTP_SHARD_FLAG)
    ):
        return
    edit_function(
        module,
        "DeepseekV4Attention._o_proj",
        PINS[ATTENTION_MODULE][0],
        (_O_PROJ_EDIT,),
        {"_ds41_row_shard_attention_reduce": _ds41_row_shard_attention_reduce},
        MARKER,
    )
    edits = ()
    helpers = {}
    if _enabled_flag(INDEXER_FLAG) or _enabled_flag(LOCAL_INDEXER_FLAG):
        edits = _INDEXER_SCORE_EDITS
        helpers = {
            "_ds41_indexer_score_offsets": indexer_score_offsets,
            "_ds41_indexer_score_end": indexer_score_end,
            "_ds41_index_slice": index_slice,
            "_ds41_publish_index_rows": publish_index_rows,
        }
    if _enabled_flag(LOCAL_QUERIES_FLAG):
        from . import local_query

        local_query.install(module, PINS[ATTENTION_MODULE][0], MARKER)
        edits += local_query.MQA_EDITS
        helpers.update(local_query.MQA_HELPERS)
    if _enabled_flag(COMPRESSOR_LATENTS_FLAG) or _enabled_flag(BOUNDARY_LATENTS_FLAG):
        from . import local_query

        compressor_module = sys.modules.get(COMPRESSOR_MODULE)
        if compressor_module is None:
            compressor_module = importlib.import_module(COMPRESSOR_MODULE)
        local_query.install_compressor(
            module,
            compressor_module,
            PINS[ATTENTION_MODULE][0],
            PINS[COMPRESSOR_MODULE][0],
            MARKER,
        )
    if edits:
        edit_function(
            module,
            "DeepseekV4Attention.forward_mqa",
            PINS[ATTENTION_MODULE][0],
            edits,
            helpers,
            MARKER,
            decorator="eager_break_during_capture",
        )


def _ep_moe_deferral_allowed() -> bool:
    return os.environ.get("SIRCL_B12X_EP_MOE", "").strip().lower() in (
        "1",
        "true",
        "on",
        "yes",
    )


# -- MoE deferral at TP8 -----------------------------------------------------
def _validate_moe_deferral(runner: Any) -> None:
    """GLM's ``validate_moe_deferral`` with TP8 and TP+EP (no all2all) admitted."""
    config = runner.moe_config
    parallel = config.moe_parallel_config
    tp_only_ok = config.tp_size in SUPPORTED_WORLDS and config.ep_size == 1
    tp_ep_ok = (
        _ep_moe_deferral_allowed()
        and config.ep_size in SUPPORTED_WORLDS
        and config.tp_size * config.ep_size in SUPPORTED_WORLDS
        and not parallel.use_all2all_kernels
    )
    if (
        not (tp_only_ok or tp_ep_ok)
        or config.dp_size != 1
        or config.pcp_size != 1
        or config.is_sequence_parallel
        or config.skip_final_all_reduce
        or parallel.use_all2all_kernels
        or runner._fused_output_is_reduced
        or runner.routed_output_transform is not None
        or runner.routed_input_transform is not None
        or type(runner.router).__name__ == "ZeroExpertRouter"
    ):
        raise RuntimeError(
            "row-owned prefill requires one unreduced conventional TP MoE output"
        )


class _DeferralValidator:
    """Swap the runner's deferral validator while an owned forward runs."""

    def __enter__(self):
        module = importlib.import_module(GLM_SHARDING_MODULE)
        self._module = module
        self._saved = module.validate_moe_deferral
        module.validate_moe_deferral = _validate_moe_deferral
        return self

    def __exit__(self, *exc):
        self._module.validate_moe_deferral = self._saved
        return False


# -- admission -----------------------------------------------------------------
def _static_error(model, world: int) -> str | None:
    """Why this model cannot run the enabled row-shard/encoder-only hooks, or None."""
    from vllm.distributed import get_pp_group

    try:
        if not enabled():
            if get_pp_group().world_size != 1 or model.use_sequence_parallel:
                raise RowShardRefused(
                    "encoder-only prefill requires PP1 and no sequence parallelism"
                )
            layers = owned_layers(
                model.ced_decoder_start,
                len(model.layers),
                getattr(model, "aux_hidden_state_layers", ()),
            )
            if model.start_layer != 0 or model.end_layer <= layers[-1]:
                raise RowShardRefused("encoder layers must be local to this stage")
            return None
        decoder_layer = sys.modules[MODEL_MODULE].DeepseekV4DecoderLayer
        parallel = model.parallel_config
        if world not in SUPPORTED_WORLDS:
            raise RowShardRefused(f"TP size {world} is not one of {SUPPORTED_WORLDS}")
        if (
            get_pp_group().world_size != 1
            or parallel.data_parallel_size != 1
            or (parallel.enable_expert_parallel and not _ep_moe_deferral_allowed())
            or getattr(parallel, "enable_eplb", False)
            or model.use_sequence_parallel
            or model.use_mega_moe
        ):
            raise RowShardRefused(
                "row ownership requires PP1, DP1, no expert parallelism "
                "(unless SIRCL_B12X_EP_MOE=1 without all2all), "
                "no sequence parallelism and no mega-MoE"
            )
        layers = owned_layers(
            model.ced_decoder_start,
            len(model.layers),
            getattr(model, "aux_hidden_state_layers", ()),
        )
        if model.start_layer != 0 or model.end_layer <= layers[-1]:
            raise RowShardRefused("owned layers must be local to this stage")
        attention = sys.modules[ATTENTION_MODULE].DeepseekV4Attention
        if not getattr(attention._o_proj, MARKER, False):
            raise RowShardRefused("the WO projection edit is not installed")
        if _enabled_flag(COMPRESSOR_LATENTS_FLAG) or _enabled_flag(BOUNDARY_LATENTS_FLAG):
            compressor = sys.modules[COMPRESSOR_MODULE].DeepseekCompressor
            if not getattr(unwrap(attention._prepare_global_kv), MARKER, False) or not getattr(
                compressor.forward, MARKER, False
            ):
                raise RowShardRefused("the compressor latent edits are not installed")
        if _enabled_flag(LOCAL_INDEXER_FLAG):
            if not getattr(unwrap(attention.forward_mqa), MARKER, False):
                raise RowShardRefused("the local indexer edit is not installed")
        if _enabled_flag(ROUTES_FLAG):
            runner = sys.modules[MOE_RUNNER_MODULE].MoERunner
            if not all(getattr(method, MARKER, False) for method in (
                runner._forward_impl, runner._apply_quant_method,
            )):
                raise RowShardRefused("the compact MoE routing edits are not installed")
        for index in layers:
            layer = model.layers[index]
            if not isinstance(layer, decoder_layer):
                raise RowShardRefused(f"layer {index} is not a V4.1 decoder layer")
            ffn = layer.ffn
            if ffn.use_mega_moe:
                raise RowShardRefused(f"layer {index} uses mega-MoE")
            _validate_moe_deferral(ffn.experts)
            moe_cfg = ffn.experts.moe_config
            if moe_cfg.tp_size * moe_cfg.ep_size != world:
                raise RowShardRefused(f"layer {index} MoE TP*EP size differs")
            engram = getattr(layer, "engram", None)
            if engram is not None:
                kind = type(engram.wkv).__name__
                # Replicated: projected on owned rows. Column-parallel with a
                # gathered output (projection_tp): projected on all rows, then
                # narrowed. Anything else is unknown here.
                if kind == "ColumnParallelLinear":
                    if not getattr(engram.wkv, "gather_output", False):
                        raise RowShardRefused(f"layer {index} Engram wkv does not gather")
                elif kind != "ReplicatedLinear":
                    raise RowShardRefused(f"layer {index} Engram wkv is {kind}")
    except Exception as exc:  # any refusal becomes a vote, never a one-rank raise
        return f"{type(exc).__name__}: {exc}"
    return None


def _vote(group, item):
    import torch

    votes: list[Any] = [None] * group.world_size
    torch.distributed.all_gather_object(votes, item, group=group.cpu_group)
    return votes


def configure(model) -> None:
    """Agree on feature flags, the threshold and the static checks on all ranks."""
    from vllm.distributed import get_tp_group

    group = get_tp_group()
    error = _static_error(model, group.world_size)
    prefill = enabled()
    ffn_mxfp8_requested = _enabled_flag(FFN_MXFP8_FLAG)
    mtp_shard = _enabled_flag(MTP_SHARD_FLAG)
    ffn_mxfp8_available = bool(
        prefill and ffn_mxfp8_requested and probe_b12x_ffn_capabilities().available
    )
    settings = (
        prefill,
        min_owned_rows() if prefill else MIN_OWNED_ROWS,
        _enabled_flag(INDEXER_FLAG),
        _enabled_flag(ROUTES_FLAG),
        _enabled_flag(LOCAL_QUERIES_FLAG),
        _enabled_flag(KV_LATENTS_FLAG),
        _enabled_flag(COMPRESSOR_LATENTS_FLAG),
        _enabled_flag(ENGRAM_BANDS_FLAG),
        _enabled_flag(LOCAL_INDEXER_FLAG),
        _enabled_flag(BOUNDARY_LATENTS_FLAG),
        _enabled_flag(ENCODER_ONLY_FLAG),
        ffn_mxfp8_requested,
        mtp_shard,
    )
    item = (settings, error, ffn_mxfp8_available)
    votes = _vote(group, item)
    if any(vote[0] != settings for vote in votes):
        raise PatchRefused(f"TP ranks disagree on row-owned prefill settings: {votes}")
    errors = [vote[1] for vote in votes if vote[1] is not None]
    if errors:
        raise PatchRefused("row-owned prefill admission failed: " + repr(errors))
    ffn_mxfp8_active = bool(
        prefill and ffn_mxfp8_requested and all(vote[2] for vote in votes)
    )
    if prefill and ffn_mxfp8_requested and not ffn_mxfp8_active:
        _LOG.info(
            "ds41_row_shard: DS41_ROW_SHARD_FFN_MXFP8=1 requested but installed "
            "b12x lacks pre-quantized MXFP8 MoE support on at least one TP rank; "
            "falling back to Phase 1 BF16 FFN all-gather"
        )
    model._ds41_row_shard_enabled = settings[0]
    model._ds41_row_shard_layers = {
        id(layer): index for index, layer in enumerate(model.layers)
    }
    model._ds41_row_shard_min_rows = settings[1]
    model._ds41_row_shard_indexer = settings[2]
    model._ds41_row_shard_compact_routes = settings[3]
    model._ds41_row_shard_local_queries = settings[4]
    model._ds41_row_shard_kv_latents = settings[5]
    model._ds41_row_shard_compressor_latents = settings[6]
    model._ds41_row_shard_engram_bands = settings[7]
    model._ds41_row_shard_local_indexer = settings[8]
    model._ds41_row_shard_boundary_latents = settings[9]
    model._ds41_row_shard_encoder_only = settings[10]
    model._ds41_row_shard_ffn_mxfp8 = ffn_mxfp8_active
    model._ds41_row_shard_mtp_shard = mtp_shard
    _LOG.info(
        "ds41_row_shard %s enabled: TP%d, prefill=%s, owned layers 0..%d, "
        "min %d rows per rank, local_indexer=%s, boundary_latents=%s, "
        "encoder_only=%s, ffn_mxfp8=%s, mtp_shard=%s",
        PLUGIN_VERSION,
        group.world_size,
        settings[0],
        model.ced_decoder_start,
        settings[1],
        settings[8],
        settings[9],
        settings[10],
        ffn_mxfp8_active,
        mtp_shard,
    )


def _local_eligible(model, positions, intermediate_tensors, ced_indices):
    """Return (geometry, eligible, encoder_only) without any collective."""
    import torch
    from vllm.distributed import get_tp_group
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
        return None, False, False
    if not is_forward_context_available():
        return None, False, False
    context = get_forward_context()
    if context.cudagraph_runtime_mode.name != "NONE" or context.ubatch_slices:
        return None, False, False
    group = get_tp_group()
    rows = positions.shape[0]
    geometry = (
        row_geometry(
            rows, group.world_size, group.rank_in_group, model._ds41_row_shard_min_rows
        )
        if model._ds41_row_shard_enabled
        else None
    )
    metadata = context.attn_metadata
    has_swa_prefill = False
    swa = None
    if intermediate_tensors is None and isinstance(metadata, dict):
        first = model.layers[0].attn.swa_cache_layer.prefix
        swa = metadata.get(first)
        has_swa_prefill = swa is not None and not swa.is_decode
    encoder_only = bool(
        model._ds41_row_shard_encoder_only
        and ced_indices is not None
        and ced_indices.numel() == 0
        and rows > 0
        and has_swa_prefill
    )
    eligible = bool(
        geometry is not None
        and ced_indices is not None
        and has_swa_prefill
        and type(swa.num_actual_tokens) is int
        and swa.num_actual_tokens == rows
    )
    return geometry, eligible, encoder_only


def _finish_encoder_only(
    model, full_num_tokens: int, done: _EncoderOnlyDone, ownership=None
):
    import torch

    model_mod = sys.modules.get(MODEL_MODULE)
    l2_prefetch = getattr(model_mod, "l2_prefetch", None)
    if l2_prefetch is not None:
        l2_prefetch.join()
    if ownership is not None:
        ownership.finish()
    mtp_buf = getattr(model, "_mtp_hidden_buffer", None)
    if mtp_buf is not None:
        mtp_buf[:full_num_tokens].zero_()
    hidden_size = int(model.config.hidden_size)
    zero_buf = getattr(model, "_ds41_encoder_only_zeros", None)
    if (
        zero_buf is None
        or zero_buf.dtype != done.dtype
        or zero_buf.device != done.device
        or zero_buf.ndim != 2
        or zero_buf.shape[1] != hidden_size
        or zero_buf.shape[0] < full_num_tokens
    ):
        zero_buf = torch.zeros(
            (full_num_tokens, hidden_size),
            dtype=done.dtype,
            device=done.device,
        )
        model._ds41_encoder_only_zeros = zero_buf
    hidden = zero_buf[:full_num_tokens]
    aux_layers = getattr(model, "aux_hidden_state_layers", ())
    start_layer = getattr(model, "start_layer", 0)
    end_layer = getattr(model, "end_layer", len(model.layers))
    num_aux = sum(1 for layer_id in aux_layers if start_layer < layer_id <= end_layer)
    if num_aux > 0:
        return hidden, [hidden] * num_aux
    return hidden


def _model_forward(original):
    @functools.wraps(original)
    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        lookback_token_ids=None,
        ced_indices=None,
    ):
        global _REPORTS, _ENCODER_ONLY_REPORTED
        call = functools.partial(
            original,
            self,
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids=lookback_token_ids,
            ced_indices=ced_indices,
        )
        if STATE.ownership is not None or STATE.encoder_only_layer is not None:
            raise RuntimeError("nested row-owned forward")
        import torch

        if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
            return call()
        if not hasattr(self, "_ds41_row_shard_layers"):
            with _LOCK:
                if not hasattr(self, "_ds41_row_shard_layers"):
                    configure(self)
        try:
            geometry, eligible, encoder_only = _local_eligible(
                self, positions, intermediate_tensors, ced_indices
            )
        except Exception:  # never leave the other ranks waiting in the vote
            _LOG.exception("ds41_row_shard: eligibility check failed; voting no")
            from vllm.distributed import get_tp_group

            tp = get_tp_group()
            # Geometry and zero-row CED shape follow host values every rank shares,
            # so every rank still reaches (or skips) the vote together.
            geometry = (
                row_geometry(
                    positions.shape[0],
                    tp.world_size,
                    tp.rank_in_group,
                    self._ds41_row_shard_min_rows,
                )
                if self._ds41_row_shard_enabled
                else None
            )
            eligible = False
            encoder_only = False
        empty_ced = ced_indices is not None and ced_indices.numel() == 0
        want_encoder_only_vote = bool(
            self._ds41_row_shard_encoder_only and empty_ced
        )
        if geometry is None and not want_encoder_only_vote:
            if empty_ced:
                return original(
                    self,
                    input_ids,
                    positions,
                    intermediate_tensors,
                    inputs_embeds,
                    lookback_token_ids=lookback_token_ids,
                    ced_indices=None,
                )
            return call()
        from vllm.distributed import get_tp_group

        group = get_tp_group()
        # Geometry follows from host values every rank shares; the vote keeps
        # one rank's metadata difference from splitting the reduction paths.
        votes = _vote(group, (eligible, encoder_only))
        use_owned = geometry is not None and all(vote[0] for vote in votes)
        use_encoder_only = all(vote[1] for vote in votes)
        if empty_ced and not use_encoder_only:
            # _stage_ced left state.plan = None (full uncompacted metadata);
            # never pass a 0-row ced_indices into owned or unpatched decoder layers.
            return original(
                self,
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                lookback_token_ids=lookback_token_ids,
                ced_indices=None,
            )
        if not use_owned and not use_encoder_only:
            return call()
        if not use_owned:
            STATE.encoder_only_layer = self.layers[self.ced_decoder_start]
            try:
                try:
                    return call()
                except _EncoderOnlyDone as done:
                    return _finish_encoder_only(self, positions.shape[0], done)
            finally:
                STATE.encoder_only_layer = None
        ownership = Ownership(
            geometry=geometry,
            group=group,
            gather_rows=sys.modules["vllm.models.deepseek_v4_1.ced"].gather_rows,
            layer_index=self._ds41_row_shard_layers,
            boundary=self.ced_decoder_start,
            compact_routes=self._ds41_row_shard_compact_routes,
            local_queries=self._ds41_row_shard_local_queries,
            gather_kv_latents=self._ds41_row_shard_kv_latents,
            gather_compressor_latents=self._ds41_row_shard_compressor_latents,
            band_engram=self._ds41_row_shard_engram_bands,
            shard_indexer=self._ds41_row_shard_indexer,
            local_indexer=self._ds41_row_shard_local_indexer,
            gather_boundary_latents=self._ds41_row_shard_boundary_latents,
            encoder_only=use_encoder_only,
            ffn_mxfp8=getattr(self, "_ds41_row_shard_ffn_mxfp8", False),
        )
        STATE.ownership = ownership
        try:
            with _DeferralValidator():
                try:
                    result = call()
                except _EncoderOnlyDone as done:
                    result = _finish_encoder_only(
                        self, positions.shape[0], done, ownership=ownership
                    )
                else:
                    ownership.finish()
        finally:
            STATE.ownership = None
            STATE.compressor_inputs = None
            STATE.route_owner = None
            STATE.prequant_ffn = None
        should_report = False
        with _LOCK:
            if _REPORTS < 8 or (ownership.encoder_only and not _ENCODER_ONLY_REPORTED):
                if _REPORTS < 8:
                    _REPORTS += 1
                if ownership.encoder_only:
                    _ENCODER_ONLY_REPORTED = True
                should_report = True
        if should_report:
            _LOG.info(
                "DS41_ROW_SHARD rank=%d rows=%d owned=%d rs=%d ag=%d compact=%d "
                "compact_reduces=%d engram=%d engram_rs=%d engram_a2a=%d indexer_gathers=%d "
                "local_indexer=%d route_gathers=%d local_attention=%d "
                "kv_latent_gathers=%d compressor_latent_gathers=%d "
                "boundary_latent_gathers=%d encoder_only=%d "
                "ffn_mxfp8_gathers=%d shared_mxfp8=%d shared_swiglu_mxfp8=%d",
                geometry.rank,
                geometry.rows,
                geometry.owned,
                ownership.reduce_scatters,
                ownership.all_gathers,
                ownership.compactions,
                ownership.compaction_reduces,
                ownership.engram_layers,
                ownership.engram_reduce_scatters,
                ownership.engram_a2a,
                ownership.indexer_gathers,
                ownership.local_indexer_layers,
                ownership.route_gathers,
                ownership.local_attention_layers,
                ownership.kv_latent_gathers,
                ownership.compressor_latent_gathers,
                ownership.boundary_latent_gathers,
                int(ownership.encoder_only),
                ownership.ffn_mxfp8_gathers,
                ownership.shared_expert_mxfp8_layers,
                ownership.shared_expert_swiglu_mxfp8_layers,
            )
        return result

    setattr(forward, MARKER, True)
    return forward


def _layer_forward(original):
    @functools.wraps(original)
    def forward(
        self,
        x,
        positions,
        input_ids,
        pre_mix=None,
        post_mix=None,
        res_mix=None,
        residual=None,
        engram_hashes=None,
        engram_mask=None,
        ced_indices=None,
    ):
        ownership = STATE.ownership
        index = None if ownership is None else ownership.layer_index.get(id(self))
        if index is None or index > ownership.boundary:
            if ownership is None and STATE.encoder_only_layer is self:
                encoder_only_boundary_forward(
                    self,
                    x,
                    positions,
                    pre_mix,
                    post_mix,
                    res_mix,
                    residual,
                    engram_hashes,
                    engram_mask,
                )
            return original(
                self,
                x,
                positions,
                input_ids,
                pre_mix,
                post_mix,
                res_mix,
                residual,
                engram_hashes,
                engram_mask,
                ced_indices=ced_indices,
            )
        return owned_layer_forward(
            self,
            ownership,
            index,
            x,
            positions,
            input_ids,
            pre_mix,
            post_mix,
            res_mix,
            residual,
            engram_hashes,
            engram_mask,
            ced_indices,
        )

    setattr(forward, MARKER, True)
    return forward


def _layer_init(original):
    @functools.wraps(original)
    def __init__(self, *args, **kwargs):
        original(self, *args, **kwargs)
        attach_swiglu_mxfp8_provider(
            getattr(getattr(self, "ffn", None), "shared_experts", None)
        )

    setattr(__init__, MARKER, True)
    return __init__


def patch_model(module) -> None:
    if (
        not enabled()
        and not _enabled_flag(ENCODER_ONLY_FLAG)
        and _enabled_flag(MTP_SHARD_FLAG)
    ):
        return
    for cls, wrap in (
        (module.DeepseekV4Model, _model_forward),
        (module.DeepseekV4DecoderLayer, _layer_forward),
    ):
        current = cls.__dict__["forward"]
        if not getattr(current, MARKER, False):
            cls.forward = wrap(current)
    if (
        enabled()
        and _enabled_flag(FFN_MXFP8_FLAG)
        and probe_b12x_ffn_capabilities().swiglu_quantize_rows
    ):
        layer_cls = module.DeepseekV4DecoderLayer
        orig_init = layer_cls.__dict__.get("__init__")
        if orig_init is not None and not getattr(orig_init, MARKER, False):
            layer_cls.__init__ = _layer_init(orig_init)


def _model_state_stage_ced(original):
    @functools.wraps(original)
    def _stage_ced(self, input_batch, *, force_full=False):
        import torch

        effective_force_full = bool(
            force_full or getattr(self, "_ced_force_full_cg", False)
        )
        ced_window = getattr(sys.modules.get(MODEL_STATE_MODULE), "CED_WINDOW", 128)
        eligible, ends = is_encoder_only_batch(
            self,
            input_batch,
            force_full=effective_force_full,
            ced_window=ced_window,
        )
        if eligible:
            state = self.ced_state
            state.plan = None
            device = state.indices.device
            cached = getattr(self, "_ced_encoder_only_indices", None)
            if (
                cached is None
                or cached.device != device
                or cached.dtype != torch.int64
                or cached.shape != (0,)
            ):
                cached = torch.empty((0,), dtype=torch.int64, device=device)
                self._ced_encoder_only_indices = cached
            for req_id, end_i in ends:
                self._ced_prefix_start[req_id] = max(
                    self._ced_prefix_start.get(req_id, 0), end_i
                )
            self._ced_encoder_only = True
            self._ced_batch = input_batch
            return
        self._ced_encoder_only = False
        return original(self, input_batch, force_full=force_full)

    setattr(_stage_ced, MARKER, True)
    return _stage_ced


def _model_state_get_ced_indices(original):
    @functools.wraps(original)
    def get_ced_indices(self):
        if self.ced_state is not None and getattr(self, "_ced_encoder_only", False):
            return self._ced_encoder_only_indices
        return original(self)

    setattr(get_ced_indices, MARKER, True)
    return get_ced_indices


def _model_state_prepare_dummy_inputs(original):
    @functools.wraps(original)
    def prepare_dummy_inputs(self, num_reqs, num_tokens):
        self._ced_encoder_only = False
        return original(self, num_reqs, num_tokens)

    setattr(prepare_dummy_inputs, MARKER, True)
    return prepare_dummy_inputs


def _model_state_prepare_attn(original):
    @functools.wraps(original)
    def prepare_attn(
        self, input_batch, cudagraph_mode, *args, for_capture=False, **kwargs
    ):
        prev = getattr(self, "_ced_force_full_cg", False)
        self._ced_force_full_cg = bool(
            for_capture
            or (
                cudagraph_mode is not None
                and getattr(cudagraph_mode, "name", "NONE") != "NONE"
            )
        )
        try:
            return original(
                self,
                input_batch,
                cudagraph_mode,
                *args,
                for_capture=for_capture,
                **kwargs,
            )
        finally:
            self._ced_force_full_cg = prev

    setattr(prepare_attn, MARKER, True)
    return prepare_attn


def patch_model_state(module) -> None:
    if not _enabled_flag(ENCODER_ONLY_FLAG):
        return
    cls = module.DeepseekV41ModelState
    for name, wrap in (
        ("_stage_ced", _model_state_stage_ced),
        ("get_ced_indices", _model_state_get_ced_indices),
        ("prepare_dummy_inputs", _model_state_prepare_dummy_inputs),
        ("prepare_attn", _model_state_prepare_attn),
    ):
        current = cls.__dict__[name]
        if not getattr(current, MARKER, False):
            setattr(cls, name, wrap(current))


def _dflash_propose(original):
    @functools.wraps(original)
    def propose(self, input_batch, *args, **kwargs):
        dummy_run = kwargs.get("dummy_run", args[12] if len(args) > 12 else False)
        is_profile = kwargs.get("is_profile", args[15] if len(args) > 15 else False)
        if not dummy_run and not is_profile:
            get_ced_indices = getattr(
                getattr(self, "model_state", None), "get_ced_indices", None
            )
            ced_indices = get_ced_indices() if callable(get_ced_indices) else None
            if ced_indices is not None and ced_indices.numel() == 0:
                return self.draft_tokens[: input_batch.num_reqs]
        return original(self, input_batch, *args, **kwargs)

    setattr(propose, MARKER, True)
    return propose


def patch_dflash_speculator(module) -> None:
    if not _enabled_flag(ENCODER_ONLY_FLAG):
        return
    cls = module.DFlashSpeculator
    current = cls.__dict__["propose"]
    if not getattr(current, MARKER, False):
        cls.propose = _dflash_propose(current)


# -- installation ----------------------------------------------------------------
def patch_moe_runner(module) -> None:
    if not _enabled_flag(ROUTES_FLAG) or (
        not enabled()
        and (_enabled_flag(ENCODER_ONLY_FLAG) or _enabled_flag(MTP_SHARD_FLAG))
    ):
        return
    pin = PINS[MOE_RUNNER_MODULE][0]
    edit_function(
        module, "MoERunner._forward_impl", pin,
        (("                router_logits, _ = self.gate(hidden_states)\n",
          "                router_logits = _ds41_gate_owned_routes(self, hidden_states)\n"),),
        {"_ds41_gate_owned_routes": gate_owned_routes}, MARKER,
    )
    edit_function(
        module, "MoERunner._apply_quant_method", pin,
        (("            topk_weights, topk_ids = self.router.select_experts(\n",
          "            topk_weights, topk_ids = _ds41_select_owned_routes(self,\n"),),
        {"_ds41_select_owned_routes": select_owned_routes}, MARKER,
    )


def patch_b12x_moe(module) -> bool:
    if not enabled() or not _enabled_flag(FFN_MXFP8_FLAG):
        return False
    return _patch_b12x_moe(module, MARKER)


def _ds41_make_mtp_main_proj(
    input_size: int,
    output_size: int,
    *,
    bias: bool = False,
    return_bias: bool = False,
    quant_config: Any = None,
    prefix: str = "",
):
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        ReplicatedLinear,
    )

    return make_mtp_main_proj(
        ReplicatedLinear,
        ColumnParallelLinear,
        input_size,
        output_size,
        bias=bias,
        return_bias=return_bias,
        quant_config=quant_config,
        prefix=prefix,
    )


def patch_dspark(module) -> None:
    if not _enabled_flag(MTP_SHARD_FLAG):
        return
    edit_function(
        module,
        "DSparkDeepseekV4Model.__init__",
        PINS[DSPARK_MODULE][0],
        (DSPARK_MAIN_PROJ_EDIT,),
        {"_ds41_make_mtp_main_proj": _ds41_make_mtp_main_proj},
        MARKER,
    )


_PATCHES = {
    B12X_MOE_MODULE: patch_b12x_moe,
    MOE_RUNNER_MODULE: patch_moe_runner,
    ATTENTION_MODULE: patch_attention,
    MODEL_MODULE: patch_model,
    MODEL_STATE_MODULE: patch_model_state,
    DFLASH_SPECULATOR_MODULE: patch_dflash_speculator,
    DSPARK_MODULE: patch_dspark,
}


class _PatchLoader(importlib.abc.Loader):
    def __init__(self, loader, patch):
        self._loader = loader
        self._patch = patch

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        self._patch(module)


class _PatchFinder(importlib.abc.MetaPathFinder):
    def __init__(self):
        self._resolving = threading.local()

    def _find_downstream_spec(self, name, path, target):
        meta_path = list(sys.meta_path)
        if self in meta_path:
            candidates = meta_path[meta_path.index(self) + 1:]
        else:
            candidates = [f for f in meta_path if f is not self and not isinstance(f, type(self))]
        for finder in candidates:
            find_spec = getattr(finder, "find_spec", None)
            if find_spec is None:
                continue
            spec = find_spec(name, path, target)
            if spec is not None:
                return spec
        return None

    def find_spec(self, name, path, target=None):
        patch = _PATCHES.get(name)
        if patch is None:
            return None
        active = self._resolving.__dict__.setdefault("names", set())
        if name in active:
            return None
        active.add(name)
        try:
            spec = self._find_downstream_spec(name, path, target)
        finally:
            active.discard(name)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _PatchLoader(spec.loader, patch)
        return spec


def install() -> None:
    check_pins()
    with _LOCK:
        if not any(isinstance(f, _PatchFinder) for f in sys.meta_path):
            sys.meta_path.insert(0, _PatchFinder())
    # The attention module must be edited before the model module runs.
    for name in _PATCHES:
        module = sys.modules.get(name)
        if module is not None:
            _PATCHES[name](module)


def register() -> None:
    """vLLM general-plugin entry point; installs nothing unless a feature flag is 1."""
    prefill = enabled()
    encoder_only = _enabled_flag(ENCODER_ONLY_FLAG)
    mtp_shard = _enabled_flag(MTP_SHARD_FLAG)
    _enabled_flag(FFN_MXFP8_FLAG)
    if not prefill and not encoder_only and not mtp_shard:
        return
    if prefill:
        min_owned_rows()
        if _enabled_flag(COMPRESSOR_LATENTS_FLAG) and not (
            _enabled_flag(LOCAL_QUERIES_FLAG) and _enabled_flag(KV_LATENTS_FLAG)
        ):
            raise PatchRefused(
                f"{COMPRESSOR_LATENTS_FLAG} requires local queries and narrow KV gathers"
            )
        if _enabled_flag(LOCAL_INDEXER_FLAG) and not (
            _enabled_flag(LOCAL_QUERIES_FLAG) and _enabled_flag(COMPRESSOR_LATENTS_FLAG)
        ):
            raise PatchRefused(
                f"{LOCAL_INDEXER_FLAG} requires local queries and compressor latents"
            )
    install()
