"""Source, receipt and profile admission contracts of the CRC32 SparkCache layer."""

import copy
import json
from pathlib import Path
import shutil

import pytest

from runtime.common import installer_image
from runtime.images import derived_layer as layer, prepare_sparkcache as cache, sparkcache_metrics


def sources():
    return json.loads(cache.SOURCES.read_text(encoding="utf-8"))


@pytest.fixture(params=[cache.SOURCES])
def prepared_inputs(tmp_path, request):
    """Synthetic receipts exercise preparation without claiming real image bytes."""
    repository = tmp_path / "repository"
    repository.mkdir()
    record = json.loads(request.param.read_text())
    for row in record["files"].values():
        dest = repository / row["source"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cache.ROOT / row["source"], dest)
    target = cache.PACKAGE + "spark_context_cache_config.py"
    base = {"files": {target: "a" * 64, **record["native_libraries"]},
            "capabilities": {"runtime_status": {"version": "0.3.8"}}}
    if record.get("operator_logging"):
        raw = ("def report(self, log_fn):\n    if True:\n        if True:\n" + sparkcache_metrics.ORIGINAL).encode()
        (repository / "metrics.py").write_bytes(raw)
        base["files"][sparkcache_metrics.TARGET] = layer.digest(raw)
    parent = json.loads((cache.ROOT / record["parent_lock"]).read_text())
    fixture_sources = repository / "sources.json"
    base_path, toolchain_path = tmp_path / "base.json", tmp_path / "toolchain.json"

    def write_receipts():
        base_raw = layer.canonical_json(base)
        toolchain_raw = layer.canonical_json({"parent_receipt_sha256": layer.digest(base_raw)})
        base_path.write_bytes(base_raw)
        toolchain_path.write_bytes(toolchain_raw)
        parent["parent_receipt_sha256"] = layer.digest(base_raw)
        parent["toolchain_receipt_sha256"] = layer.digest(toolchain_raw)
        parent_path = repository / record["parent_lock"]
        parent_path.parent.mkdir(parents=True, exist_ok=True)
        parent_path.write_bytes(layer.canonical_json(parent))
        record["parent_lock_sha256"] = layer.digest(parent_path.read_bytes())
        fixture_sources.write_bytes(layer.canonical_json(record))

    write_receipts()
    return repository, record, base, base_path, toolchain_path, fixture_sources, write_receipts


def prepare_fixture(fixture, output):
    repository, _, _, base, toolchain, source, _ = fixture
    return cache.prepare(base, toolchain, output, repository=repository, sources=source,
                         metrics_source=repository / "metrics.py")


def test_preparation_records_actual_inherited_hashes_and_source_commit(prepared_inputs, tmp_path):
    result = prepare_fixture(prepared_inputs, tmp_path / "context")
    output = Path(result["context"])
    record = prepared_inputs[1]
    provenance = json.loads((output / "files" / record["provenance"].lstrip("/")).read_text())
    target = cache.PACKAGE + "spark_context_cache_config.py"
    assert provenance["files"][target]["inherited_sha256"] == "a" * 64
    assert provenance["files"][target]["sha256"] == record["files"][target]["sha256"]
    descriptor = layer.descriptor(output / "descriptor.json")
    assert layer.digest((output / "descriptor.json").read_bytes()) == json.loads((output / "plan.json").read_text())["descriptor_sha256"]
    source = cache.PACKAGE + "runtime_patches/sparkring-source-" + record["source"]["commit"][:12] + ".json"
    assert descriptor["files"][source]["inherited_sha256"] is None
    installed = json.loads((output / "files" / source.lstrip("/")).read_text())
    assert installed["source"]["commit"] == record["source"]["commit"]
    rewritten = json.loads((output / "files" / layer.BASE_RECEIPT.lstrip("/")).read_text())
    for target, sha in record["native_libraries"].items():
        assert rewritten["files"][target] == sha
    assert (output / "Dockerfile").read_text() == layer.dockerfile()
    if record.get("operator_logging"):
        logger_path = output / "files" / sparkcache_metrics.TARGET.lstrip("/")
        assert sparkcache_metrics.REPLACEMENT in logger_path.read_text()
        assert rewritten["files"][sparkcache_metrics.TARGET] == layer.digest(logger_path.read_bytes())
        assert descriptor["files"][sparkcache_metrics.TARGET]["inherited_sha256"] == prepared_inputs[2]["files"][sparkcache_metrics.TARGET]



@pytest.mark.parametrize("change,match", [
    ("native", "native library differs"), ("unknown_module", "unreviewed SparkCache module"),
    ("base", "receipt differs"), ("toolchain", "receipt differs"),
    ("source", "pinned"), ("lock", "pinned"),
])
def test_preparation_refuses_drift_before_writing_context(prepared_inputs, tmp_path, change, match):
    repository, record, base, base_path, toolchain_path, _, rewrite = prepared_inputs
    if change == "native":
        base["files"][next(iter(record["native_libraries"]))] = "0" * 64
        rewrite()
    elif change == "unknown_module":
        base["files"][cache.PACKAGE + "unreviewed.py"] = "0" * 64
        rewrite()
    elif change == "base":
        base_path.write_bytes(b"{}")
    elif change == "toolchain":
        toolchain_path.write_bytes(b"{}")
    elif change == "lock":
        (repository / record["parent_lock"]).write_bytes(b"{}")
    else:
        (repository / next(iter(record["files"].values()))["source"]).write_bytes(b"changed")
    output = tmp_path / "refused"
    with pytest.raises(ValueError, match=match):
        prepare_fixture(prepared_inputs, output)
    assert not output.exists()


def test_native_pin_cannot_be_omitted():
    record = sources()
    base = {"files": copy.deepcopy(record["native_libraries"])}
    del base["files"][next(iter(record["native_libraries"]))]
    with pytest.raises(ValueError, match="native library differs"):
        cache.resolve_descriptor(record, base, cache.ROOT)


def test_deepseek_layer_pins_runtime_deployment_tools_and_admission():
    directory = cache.SOURCES.parent
    record = json.loads((directory / "sources.json").read_text())
    assert layer.digest((directory / "sources.json").read_bytes()) == "3feeab40a3aa2bbba50c7534f7731a2ed6ec1c4fa217654345503fb5d5c00e94"
    assert record["source"]["commit"] == "4a17f1f5198eb2402bcd6669425c62857937d39f"
    assert record["source"]["tree"] == "aed4c52b9e3368bd59b0ff50ea0e0831ba596759"
    assert record["native_libraries"] == sources()["native_libraries"]
    build = json.loads((directory / "build-inputs.json").read_text())
    parent_raw = (cache.ROOT / record["parent_lock"]).read_bytes()
    assert layer.digest(parent_raw) == record["parent_lock_sha256"]
    parent = json.loads(parent_raw)
    assert set(build["profiles"]) == (set(parent["profiles"]) | set(installer_image.SPARKCACHE_CRC32_VARIANTS)
                                      | set(installer_image.QWEN_SPARKCACHE_VARIANTS)
                                      | set(installer_image.DEEPSEEK_SPARKCACHE_VARIANTS))
    assert len(build["profiles"]) == 20
    assert (cache.ROOT / build["output"]).parent == directory
    for row in record["files"].values():
        assert layer.digest((cache.ROOT / row["source"]).read_bytes()) == row["sha256"]
    output = cache.ROOT / build["output"]
    # An unbuilt composition has no record; a recorded build names its image.
    if output.exists():
        assert json.loads(output.read_text())["image_id"].startswith("sha256:")
    vendor = cache.ROOT / "integrations/sparkcache/4a17f1f5198e"
    deployment = json.loads((vendor / "deployment-files.json").read_text())
    assert layer.digest((vendor / "deployment-files.json").read_bytes()) == "eb8806934c21ea36f7d2602c84739a1bda7a7d2456547385dd24c1bb40284a57"
    assert deployment["source_commit"] == record["source"]["commit"]
    for path, sha in deployment["files"].items():
        assert layer.digest((vendor / path).read_bytes()) == sha
    recipe = (directory / "build.sh").read_text()
    for value in (build["parent_image_id"], build["tag"], build["name"], build["output"], ",".join(build["profiles"])):
        assert value in recipe
    assert recipe.index("/verify.py --vllm-root") < recipe.index("derived_layer.py build")


def test_combined_metrics_source_is_required_and_authenticated(prepared_inputs, tmp_path):
    repository, record, _, base, toolchain, source, _ = prepared_inputs
    if not record.get("operator_logging"):
        return
    with pytest.raises(ValueError, match="requires --metrics-source"):
        cache.prepare(base, toolchain, tmp_path / "missing", repository=repository, sources=source)
    (repository / "metrics.py").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Metrics logger differs"):
        prepare_fixture(prepared_inputs, tmp_path / "tampered")
    assert not (tmp_path / "tampered").exists()
