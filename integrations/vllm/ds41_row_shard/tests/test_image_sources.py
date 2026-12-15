"""Pins, fixture copies and the ``_o_proj`` edit against an extracted image tree.

Run with ``SPARKRING_DS41_IMAGE_SOURCES`` pointing at an extracted image (a
directory containing ``vllm/models/deepseek_v4_1``). Only files are read; vLLM
is not imported.
"""

from __future__ import annotations

import ast
import functools
import os
import re
import textwrap
from pathlib import Path
from types import CodeType, FunctionType, ModuleType

import pytest

import ds41_row_shard
from ds41_row_shard import source_edit

IMAGE_ROOT = os.environ.get("SPARKRING_DS41_IMAGE_SOURCES")
TREE = Path(IMAGE_ROOT) if IMAGE_ROOT else None

pytestmark = pytest.mark.skipif(
    TREE is None or not (TREE / "vllm" / "models" / "deepseek_v4_1").is_dir(),
    reason="SPARKRING_DS41_IMAGE_SOURCES is not an extracted vLLM tree",
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _image(relative: str) -> Path:
    return TREE / relative


def _class_method(path: Path, class_name: str, method_name: str):
    """Return the method's source at its file indentation and its AST node."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    tree = ast.parse(text)
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    node = next(
        item
        for item in cls.body
        if isinstance(item, ast.FunctionDef) and item.name == method_name
    )
    return "".join(lines[node.lineno - 1 : node.end_lineno]), node


def _fixture_forward(path: Path):
    """Return the fixture header and its forward, dedented, to end of file."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    start = next(
        index for index, line in enumerate(lines) if line.startswith("def forward")
    )
    return "".join(lines[:start]), textwrap.dedent("".join(lines[start:]))


@pytest.mark.parametrize(
    "module,sha256",
    [(name, pin[0]) for name, pin in ds41_row_shard.PINS.items()],
    ids=list(ds41_row_shard.PINS),
)
def test_pin_matches_image_file(module, sha256):
    path = _image(module.replace(".", "/") + ".py")
    assert path.is_file(), f"{module}: {path} not found"
    assert source_edit.file_sha256(str(path)) == sha256


@pytest.mark.parametrize(
    "fixture,relative,class_name",
    [
        (
            "decoder_layer_forward.py",
            "vllm/models/deepseek_v4_1/nvidia/model.py",
            "DeepseekV4DecoderLayer",
        ),
        (
            "engram_forward.py",
            "vllm/models/deepseek_v4_1/common/engram.py",
            "Engram",
        ),
    ],
)
def test_fixture_matches_image_forward(fixture, relative, class_name):
    image_source, node = _class_method(_image(relative), class_name, "forward")
    header, fixture_source = _fixture_forward(FIXTURES / fixture)
    assert fixture_source == textwrap.dedent(image_source)
    match = re.search(r"lines (\d+)-(\d+)", header)
    assert match is not None, header
    assert (int(match.group(1)), int(match.group(2))) == (
        node.lineno,
        node.end_lineno,
    )


def test_o_proj_edit_applies_and_compiles():
    path = _image("vllm/models/deepseek_v4_1/attention.py")
    compiled = compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
    cls_code = next(
        code for code in compiled.co_consts
        if isinstance(code, CodeType) and code.co_name == "DeepseekV4Attention"
    )
    original = next(
        code for code in cls_code.co_consts
        if isinstance(code, CodeType) and code.co_name == "_o_proj"
    )
    module = ModuleType("test_pinned_attention")
    module.__file__ = str(path)
    method = FunctionType(original, module.__dict__)
    module.DeepseekV4Attention = type("DeepseekV4Attention", (), {"_o_proj": method})

    ds41_row_shard.patch_attention(module)

    assert getattr(method, ds41_row_shard.MARKER)
    assert method.__code__.co_firstlineno == original.co_firstlineno
    assert "_ds41_row_shard_attention_reduce" in method.__code__.co_names


def test_indexer_edit_keeps_capture_wrapper(monkeypatch):
    monkeypatch.setenv(ds41_row_shard.INDEXER_FLAG, "1")
    path = _image("vllm/models/deepseek_v4_1/attention.py")
    class_name = "DeepseekV4Attention"
    module = ModuleType("test_pinned_indexer")
    module.__file__ = str(path)
    source = path.read_text(encoding="utf-8")
    o_proj_code = source_edit._compile_function(source, f"{class_name}._o_proj", str(path))
    mqa_code = source_edit._compile_function(source, f"{class_name}.forward_mqa", str(path))
    o_proj = FunctionType(o_proj_code, module.__dict__)
    mqa = FunctionType(mqa_code, module.__dict__)

    @functools.wraps(mqa)
    def capture_wrapper(*args, **kwargs):
        return mqa(*args, **kwargs)

    module.DeepseekV4Attention = type(
        class_name, (), {"_o_proj": o_proj, "forward_mqa": capture_wrapper}
    )
    ds41_row_shard.patch_attention(module)
    assert module.DeepseekV4Attention.forward_mqa is capture_wrapper
    assert mqa.__code__.co_firstlineno == mqa_code.co_firstlineno
    assert "_ds41_indexer_score_offsets" in mqa.__code__.co_names
    assert "_ds41_indexer_score_end" in mqa.__code__.co_names
    assert "_ds41_index_slice" in mqa.__code__.co_names
    assert "_ds41_publish_index_rows" in mqa.__code__.co_names


def test_compact_route_edits_apply_to_pinned_runner(monkeypatch):
    monkeypatch.setenv(ds41_row_shard.ROUTES_FLAG, "1")
    path = _image(ds41_row_shard.MOE_RUNNER_MODULE.replace(".", "/") + ".py")
    source = path.read_text(encoding="utf-8")
    module = ModuleType("test_pinned_moe_runner")
    module.__file__ = str(path)
    methods = {
        name: FunctionType(
            source_edit._compile_function(source, f"MoERunner.{name}", str(path)),
            module.__dict__,
        )
        for name in ("_forward_impl", "_apply_quant_method")
    }
    module.MoERunner = type("MoERunner", (), methods)
    ds41_row_shard.patch_moe_runner(module)
    assert "_ds41_gate_owned_routes" in methods["_forward_impl"].__code__.co_names
    assert "_ds41_select_owned_routes" in methods["_apply_quant_method"].__code__.co_names


def test_local_queries_compose_with_sharded_indexer_on_pinned_source(monkeypatch):
    monkeypatch.setenv(ds41_row_shard.LOCAL_QUERIES_FLAG, "1")
    monkeypatch.setenv(ds41_row_shard.INDEXER_FLAG, "1")
    path = _image("vllm/models/deepseek_v4_1/attention.py")
    source = path.read_text(encoding="utf-8")
    module = ModuleType("test_pinned_local_queries")
    module.__file__ = str(path)
    methods = {
        name: FunctionType(
            source_edit._compile_function(source, f"DeepseekV4Attention.{name}", str(path)),
            module.__dict__,
        )
        for name in ("_o_proj", "_forward", "forward_mqa", "_write_decode_metadata", "setup_wo_projection",
                     "get_b12x_preparation_units")
    }
    module.DeepseekV4Attention = type("DeepseekV4Attention", (), methods)
    ds41_row_shard.patch_attention(module)
    assert "_ds41_project_query" in methods["_forward"].__code__.co_names
    assert "_ds41_attend_owned" in methods["forward_mqa"].__code__.co_names
    assert "_ds41_indexer_score_offsets" in methods["forward_mqa"].__code__.co_names
    assert methods["_write_decode_metadata"].__defaults__[-1] == 0


def test_compressor_hooks_match_pinned_cache_write_methods():
    from ds41_row_shard import local_query

    modules = []
    for name, cls, method in (
        (ds41_row_shard.ATTENTION_MODULE, "DeepseekV4Attention", "_prepare_global_kv"),
        (ds41_row_shard.COMPRESSOR_MODULE, "DeepseekCompressor", "forward"),
    ):
        path = _image(name.replace(".", "/") + ".py")
        module = ModuleType(name)
        module.__file__ = str(path)
        raw = source_edit._compile_function(path.read_text(encoding="utf-8"), f"{cls}.{method}", str(path))
        fn = FunctionType(raw, module.__dict__)
        setattr(module, cls, type(cls, (), {method: fn}))
        modules.append(module)

    attention, compressor = modules
    local_query.install_compressor(
        attention, compressor, ds41_row_shard.PINS[attention.__name__][0],
        ds41_row_shard.PINS[compressor.__name__][0], ds41_row_shard.MARKER,
    )
    assert "_ds41_global_rows" in attention.DeepseekV4Attention._prepare_global_kv.__code__.co_names
    assert "_ds41_compress_rows" in compressor.DeepseekCompressor.forward.__code__.co_names


def test_local_indexer_edits_compile_on_pinned_attention_without_indexer_flag(monkeypatch):
    monkeypatch.setenv(ds41_row_shard.LOCAL_QUERIES_FLAG, "1")
    monkeypatch.setenv(ds41_row_shard.LOCAL_INDEXER_FLAG, "1")
    monkeypatch.setenv(ds41_row_shard.INDEXER_FLAG, "0")
    path = _image("vllm/models/deepseek_v4_1/attention.py")
    source = path.read_text(encoding="utf-8")
    module = ModuleType("test_pinned_local_indexer")
    module.__file__ = str(path)
    methods = {
        name: FunctionType(
            source_edit._compile_function(source, f"DeepseekV4Attention.{name}", str(path)),
            module.__dict__,
        )
        for name in (
            "_o_proj", "_forward", "forward_mqa", "_write_decode_metadata",
            "setup_wo_projection", "get_b12x_preparation_units",
        )
    }
    mqa = methods["forward_mqa"]

    @functools.wraps(mqa)
    def capture_wrapper(*args, **kwargs):
        return mqa(*args, **kwargs)

    methods["forward_mqa"] = capture_wrapper
    module.DeepseekV4Attention = type("DeepseekV4Attention", (), methods)
    ds41_row_shard.patch_attention(module)

    assert module.DeepseekV4Attention.forward_mqa is capture_wrapper
    assert "_ds41_index_positions" in methods["_forward"].__code__.co_names
    assert "_ds41_indexer_score_offsets" in mqa.__code__.co_names
    assert "_ds41_indexer_score_end" in mqa.__code__.co_names
    assert "_ds41_index_slice" in mqa.__code__.co_names
    assert "_ds41_publish_index_rows" in mqa.__code__.co_names
    assert "_ds41_attend_owned" in mqa.__code__.co_names


def test_boundary_latents_installs_compressor_hooks_without_local_queries(monkeypatch):
    import sys

    monkeypatch.setenv(ds41_row_shard.BOUNDARY_LATENTS_FLAG, "1")
    monkeypatch.setenv(ds41_row_shard.LOCAL_QUERIES_FLAG, "0")
    monkeypatch.setenv(ds41_row_shard.COMPRESSOR_LATENTS_FLAG, "0")

    attn_path = _image("vllm/models/deepseek_v4_1/attention.py")
    attn_src = attn_path.read_text(encoding="utf-8")
    attn_mod = ModuleType(ds41_row_shard.ATTENTION_MODULE)
    attn_mod.__file__ = str(attn_path)
    o_proj = FunctionType(
        source_edit._compile_function(attn_src, "DeepseekV4Attention._o_proj", str(attn_path)),
        attn_mod.__dict__,
    )
    prep = FunctionType(
        source_edit._compile_function(
            attn_src, "DeepseekV4Attention._prepare_global_kv", str(attn_path)
        ),
        attn_mod.__dict__,
    )

    @functools.wraps(prep)
    def prep_wrapper(*args, **kwargs):
        return prep(*args, **kwargs)

    attn_mod.DeepseekV4Attention = type(
        "DeepseekV4Attention", (), {"_o_proj": o_proj, "_prepare_global_kv": prep_wrapper}
    )

    comp_path = _image("vllm/models/deepseek_v4_1/compressor.py")
    comp_src = comp_path.read_text(encoding="utf-8")
    comp_mod = ModuleType(ds41_row_shard.COMPRESSOR_MODULE)
    comp_mod.__file__ = str(comp_path)
    comp_fwd = FunctionType(
        source_edit._compile_function(comp_src, "DeepseekCompressor.forward", str(comp_path)),
        comp_mod.__dict__,
    )
    comp_mod.DeepseekCompressor = type("DeepseekCompressor", (), {"forward": comp_fwd})
    monkeypatch.setitem(sys.modules, ds41_row_shard.COMPRESSOR_MODULE, comp_mod)

    ds41_row_shard.patch_attention(attn_mod)
    assert attn_mod.DeepseekV4Attention._prepare_global_kv is prep_wrapper
    assert "_ds41_global_rows" in prep.__code__.co_names
    assert "_ds41_compress_rows" in comp_fwd.__code__.co_names


def test_encoder_only_wraps_pinned_model_state_and_dflash_speculator(monkeypatch):
    from types import CellType

    def _make_method(src, qualname, path, ns):
        code = source_edit._compile_function(src, qualname, str(path))
        closure = tuple(CellType(None) for _ in code.co_freevars) if code.co_freevars else None
        return FunctionType(code, ns, None, None, closure)

    ms_path = _image("vllm/models/deepseek_v4_1/nvidia/model_state.py")
    ms_src = ms_path.read_text(encoding="utf-8")
    ms_mod = ModuleType(ds41_row_shard.MODEL_STATE_MODULE)
    ms_mod.__file__ = str(ms_path)
    ms_methods = {
        name: _make_method(ms_src, f"DeepseekV41ModelState.{name}", ms_path, ms_mod.__dict__)
        for name in ("_stage_ced", "get_ced_indices", "prepare_dummy_inputs", "prepare_attn")
    }
    ms_mod.DeepseekV41ModelState = type("DeepseekV41ModelState", (), ms_methods)

    df_path = _image("vllm/v1/worker/gpu/spec_decode/dflash/speculator.py")
    df_src = df_path.read_text(encoding="utf-8")
    df_mod = ModuleType(ds41_row_shard.DFLASH_SPECULATOR_MODULE)
    df_mod.__file__ = str(df_path)
    propose_fn = _make_method(df_src, "DFlashSpeculator.propose", df_path, df_mod.__dict__)
    df_mod.DFlashSpeculator = type("DFlashSpeculator", (), {"propose": propose_fn})

    # Gated off when ENCODER_ONLY_FLAG is unset/0.
    monkeypatch.setenv(ds41_row_shard.ENCODER_ONLY_FLAG, "0")
    ds41_row_shard.patch_model_state(ms_mod)
    ds41_row_shard.patch_dflash_speculator(df_mod)
    assert not getattr(ms_mod.DeepseekV41ModelState._stage_ced, ds41_row_shard.MARKER, False)
    assert not getattr(df_mod.DFlashSpeculator.propose, ds41_row_shard.MARKER, False)

    # Installed and idempotent when ENCODER_ONLY_FLAG=1.
    monkeypatch.setenv(ds41_row_shard.ENCODER_ONLY_FLAG, "1")
    ds41_row_shard.patch_model_state(ms_mod)
    ds41_row_shard.patch_dflash_speculator(df_mod)
    first_stage = ms_mod.DeepseekV41ModelState._stage_ced
    first_propose = df_mod.DFlashSpeculator.propose
    for name in ("_stage_ced", "get_ced_indices", "prepare_dummy_inputs", "prepare_attn"):
        assert getattr(getattr(ms_mod.DeepseekV41ModelState, name), ds41_row_shard.MARKER, False)
    assert getattr(df_mod.DFlashSpeculator.propose, ds41_row_shard.MARKER, False)

    ds41_row_shard.patch_model_state(ms_mod)
    ds41_row_shard.patch_dflash_speculator(df_mod)
    assert ms_mod.DeepseekV41ModelState._stage_ced is first_stage
    assert df_mod.DFlashSpeculator.propose is first_propose


def test_b12x_moe_patch_gates_and_wraps_pinned_b12x_experts(monkeypatch):
    from types import CellType

    from ds41_row_shard import ffn_mxfp8

    def _make_method(src, qualname, path, ns):
        code = source_edit._compile_function(src, qualname, str(path))
        closure = tuple(CellType(None) for _ in code.co_freevars) if code.co_freevars else None
        return FunctionType(code, ns, None, None, closure)

    moe_path = _image("vllm/model_executor/layers/fused_moe/b12x.py")
    moe_src = moe_path.read_text(encoding="utf-8")
    moe_mod = ModuleType(ds41_row_shard.B12X_MOE_MODULE)
    moe_mod.__file__ = str(moe_path)
    methods = {
        name: _make_method(moe_src, f"B12xExperts.{name}", moe_path, moe_mod.__dict__)
        for name in ("get_b12x_preparation_units", "workspace_shapes", "apply")
    }
    moe_mod.B12xExperts = type("B12xExperts", (), methods)

    # Gated off when FFN_MXFP8_FLAG is 0.
    monkeypatch.setenv(ds41_row_shard.FLAG, "1")
    monkeypatch.setenv(ds41_row_shard.FFN_MXFP8_FLAG, "0")
    assert ds41_row_shard.patch_b12x_moe(moe_mod) is False
    assert not getattr(moe_mod.B12xExperts.apply, ds41_row_shard.MARKER, False)

    # Graceful fallback when W37 b12x capabilities are absent.
    monkeypatch.setenv(ds41_row_shard.FFN_MXFP8_FLAG, "1")
    monkeypatch.setattr(
        ffn_mxfp8,
        "probe_b12x_ffn_capabilities",
        lambda: ffn_mxfp8.B12xFFNCapabilities(prequant_moe=False),
    )
    assert ds41_row_shard.patch_b12x_moe(moe_mod) is False
    assert not getattr(moe_mod.B12xExperts.apply, ds41_row_shard.MARKER, False)

    # Installed and idempotent when W37 b12x prequant_moe is present.
    monkeypatch.setattr(
        ffn_mxfp8,
        "probe_b12x_ffn_capabilities",
        lambda: ffn_mxfp8.B12xFFNCapabilities(prequant_moe=True),
    )
    assert ds41_row_shard.patch_b12x_moe(moe_mod) is True
    first_units = moe_mod.B12xExperts.get_b12x_preparation_units
    first_apply = moe_mod.B12xExperts.apply
    for name in ("get_b12x_preparation_units", "workspace_shapes", "apply"):
        assert getattr(getattr(moe_mod.B12xExperts, name), ds41_row_shard.MARKER, False)
    assert ds41_row_shard.patch_b12x_moe(moe_mod) is True
    assert moe_mod.B12xExperts.get_b12x_preparation_units is first_units
    assert moe_mod.B12xExperts.apply is first_apply


def test_dspark_main_proj_edit_applies_and_compiles_on_pinned_source(monkeypatch):
    from types import CellType

    path = _image("vllm/models/deepseek_v4_1/nvidia/dspark.py")
    source = path.read_text(encoding="utf-8")
    module = ModuleType(ds41_row_shard.DSPARK_MODULE)
    module.__file__ = str(path)
    init_code = source_edit._compile_function(
        source, "DSparkDeepseekV4Model.__init__", str(path)
    )
    closure = tuple(CellType(None) for _ in init_code.co_freevars) if init_code.co_freevars else None
    init_fn = FunctionType(init_code, module.__dict__, None, None, closure)
    module.DSparkDeepseekV4Model = type(
        "DSparkDeepseekV4Model", (), {"__init__": init_fn}
    )

    # Gated off when MTP_SHARD_FLAG is 0.
    monkeypatch.setenv(ds41_row_shard.MTP_SHARD_FLAG, "0")
    ds41_row_shard.patch_dspark(module)
    assert not getattr(init_fn, ds41_row_shard.MARKER, False)

    # Applied cleanly and idempotently when MTP_SHARD_FLAG=1.
    monkeypatch.setenv(ds41_row_shard.MTP_SHARD_FLAG, "1")
    ds41_row_shard.patch_dspark(module)
    assert getattr(init_fn, ds41_row_shard.MARKER, False)
    assert init_fn.__code__.co_firstlineno == init_code.co_firstlineno
    assert "_ds41_make_mtp_main_proj" in init_fn.__code__.co_names
    patched_code = init_fn.__code__
    ds41_row_shard.patch_dspark(module)
    assert init_fn.__code__ is patched_code
