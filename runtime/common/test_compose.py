"""Offline profile/Compose equivalence and deployment drift checks."""

import copy
import json
import os
import shutil
import subprocess
import sys

import pytest
import yaml

from runtime.common import compose, profiles
from runtime.common.container_spec import Bind, ContainerSpec, docker_create
from scripts import generate_compose_examples


@pytest.mark.parametrize("bind", [{}, {"create_host_path": False}])
def test_resolved_bind_options_preserve_omitted_false(bind):
    from types import SimpleNamespace

    spec = ContainerSpec(name="bind-options", image_id="sha256:" + "a" * 64,
                         entrypoint=("/python",), command=("serve",), environment={},
                         mounts=(Bind("/model", "/model", True), Bind("/cache", "/cache")))
    image = "example.invalid/model@sha256:" + "a" * 64
    actual = compose.escape({"name": spec.name, "services": {"model": compose.service(spec, image)}})
    for mount in actual["services"]["model"]["volumes"]:
        mount["bind"] = dict(bind)

    def run(argv, **kwargs):
        submitted = yaml.safe_load(kwargs["input"])["services"]["model"]["volumes"]
        assert all(mount["bind"]["create_host_path"] is False for mount in submitted)
        return SimpleNamespace(stdout=json.dumps(actual))

    result = compose.check_equivalence(spec, image, compose.compose_text(spec, image), run=run)
    assert all(mount["bind"]["create_host_path"] is False
               for mount in result["services"]["model"]["volumes"])


@pytest.mark.parametrize("bind", [{}, {"create_host_path": True}, {"create_host_path": "false"}])
def test_bind_creation_requires_explicit_false_in_input(bind):
    from types import SimpleNamespace

    spec = ContainerSpec(name="bind-input", image_id="sha256:" + "a" * 64,
                         entrypoint=("/python",), command=("serve",), environment={},
                         mounts=(Bind("/model", "/model", True),))
    image = "example.invalid/model@sha256:" + "a" * 64
    submitted = yaml.safe_load(compose.compose_text(spec, image))
    submitted["services"]["model"]["volumes"][0]["bind"] = bind
    # Omitted output flags cannot prove the policy requested by the input.
    resolved = compose.escape({"name": spec.name, "services": {"model": compose.service(spec, image)}})
    resolved["services"]["model"]["volumes"][0]["bind"] = {}
    with pytest.raises(ValueError, match="explicitly disable"):
        compose.check_equivalence(spec, image, yaml.safe_dump(submitted),
                                  run=lambda *a, **k: SimpleNamespace(stdout=json.dumps(resolved)))


@pytest.mark.parametrize("profile_id", sorted(compose.TP4_PROFILES))
def test_tp4_fabric_imports_from_only_its_packaged_inventory(tmp_path, profile_id):
    snapshot = tmp_path / "source"
    for relative in compose.source_inventory(profile_id):
        destination = snapshot / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(compose.ROOT / relative, destination)
    script = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from runtime.common import qwen_mesh, glm_targets
assert Path(qwen_mesh.__file__).is_relative_to(Path(sys.argv[1]))
assert qwen_mesh._network().NetworkManager
assert glm_targets.target('nvidia-nvfp4')['repository'] == 'nvidia/GLM-5.3-Flash-NVFP4'
"""
    result = subprocess.run([sys.executable, "-I", "-B", "-c", script, str(snapshot)],
                            cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


@pytest.fixture
def site():
    return compose.read_site(
        compose.ROOT / "profiles/qwen38-flash-next-tp2/compose/site.example.yaml"
    )


@pytest.fixture(scope="module")
def compose_cli():
    available = (
        shutil.which("docker")
        and subprocess.run(
            ["docker", "compose", "version"], capture_output=True, timeout=20
        ).returncode
        == 0
    )
    if not available:
        if os.environ.get("SPARKRING_REQUIRE_COMPOSE") == "1":
            pytest.fail("Docker Compose CLI is required by this CI job")
        pytest.skip("Docker Compose CLI unavailable; no daemon is required")


def exported_specifications(profile, site):
    """Rank containers that a rendered deployment of this site selects."""
    manifest, _ = compose.build(profile, site)
    return compose.specifications(profile, site, **compose.selection_options(manifest))


@pytest.mark.parametrize("profile", ("qwen38-flash-next-tp2", "qwen38-flash-next-tp2-sparkcache"))
def test_tp2_backends_preserve_canonical_profile(site, profile, compose_cli):
    specs, image = exported_specifications(profile, site)
    for number, spec in enumerate(specs):
        result = compose.check_equivalence(
            spec, image, compose.compose_text(spec, image)
        )
        service = result["services"]["model"]
        argv = docker_create(spec)
        assert (
            argv[argv.index(spec.image_id) + 1 :]
            == service["entrypoint"][1:] + service["command"]
        )
        assert argv[argv.index("--entrypoint") + 1] == service["entrypoint"][0]
        from runtime.common import installer_image, native_candidate
        # The installer profile runs the installer's toolchain entrypoint; its
        # SparkCache variant runs on the shared-2026.09.3 native image.
        if profile.endswith("-sparkcache"):
            assert spec.command[0] == native_candidate.ENTRYPOINT
        else:
            assert spec.entrypoint == installer_image.ENTRYPOINT and spec.command[0] == "serve"
        for option, expected in (
            ("--max-model-len", "262144"),
            ("--max-num-seqs", "16"),
            ("--max-num-batched-tokens", "8192"),
            ("--kv-cache-memory-bytes", "25769803776"),
        ):
            assert spec.command[spec.command.index(option) + 1] == expected
        assert ("--headless" in spec.command) == bool(number)
        assert bool(spec.health_command) == (number == 0)
        assert spec.environment["SIRCL_ENABLED"] == "0"
        assert spec.environment["VLLM_GLM53_MHC_PREFILL_SHARD"] == "0"
        assert spec.environment["B12X_ROCE_PEER_HCA_MAP"] == f"{1-number}=0/1"
        assert "@sha256:" in image and image != spec.image_id
        assert spec.mounts[0].read_only and not spec.mounts[1].read_only
        assert ("--kv-transfer-config" in spec.command) == profile.endswith(
            "-sparkcache"
        )
        assert ("--health-cmd" in argv) == (number == 0)


def test_site_hca_selection_is_shared_with_docker(site):
    site["ranks"][0].update(hcas=["mlx5_2", "mlx5_3"], gid=4)
    spec = compose.specifications(compose.SUPPORTED[0], site)[0][0]
    assert spec.environment["NCCL_IB_HCA"] == "=mlx5_2,mlx5_3"
    assert spec.environment["NCCL_IB_GID_INDEX"] == "4"
    assert "B12X_ROCE_HCA=mlx5_2,mlx5_3" in docker_create(spec)


def test_literal_dollars_spaces_json_and_ambient_variables(compose_cli, monkeypatch):
    monkeypatch.setenv("VALUE", "must-not-appear")
    spec = ContainerSpec(
        name="escape-check",
        image_id="sha256:" + "a" * 64,
        entrypoint=("/python",),
        command=(
            "serve",
            "$VALUE",
            "${VALUE}",
            "$$two",
            '{"value":"$VALUE with spaces"}',
        ),
        environment={"LITERAL": "$VALUE", "BRACED": "${VALUE}", "DOUBLE": "$$two"},
        mounts=(
            Bind("/models/$VALUE with spaces", "/model", True),
            Bind("/cache/${VALUE}", "/cache"),
        ),
    )
    result = compose.check_equivalence(
        spec,
        "example.invalid/model@sha256:" + "b" * 64,
        compose.compose_text(spec, "example.invalid/model@sha256:" + "b" * 64),
    )
    assert "must-not-appear" not in json.dumps(result)
    assert result["services"]["model"]["command"][1:4] == [
        "$$VALUE",
        "$${VALUE}",
        "$$$$two",
    ]
    # Docker receives literal values directly; Compose config re-escapes its output.
    assert "LITERAL=$VALUE" in docker_create(spec)
    assert "$VALUE" in docker_create(spec)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda s: s.update(image="example.invalid/model:mutable"),
        lambda s: s.update(entrypoint=["/bin/sh"]),
        lambda s: s.update(restart="always"),
        lambda s: s["environment"].update(SIRCL_ENABLED="1"),
        lambda s: s["command"].append("--headless"),
        lambda s: s["volumes"][0].update(read_only=False),
        lambda s: s["volumes"][0]["bind"].update(create_host_path=True),
        lambda s: s["deploy"]["resources"]["reservations"]["devices"][0].update(
            count=0
        ),
        lambda s: s.update(healthcheck={"disable": True}),
        lambda s: s.pop("security_opt"),
        lambda s: s["environment"].update(VLLM_NCCL_SO_PATH="/opt/local-inference/nccl/lib/libnccl.so.2"),
        lambda s: s["volumes"].append({"type": "bind", "source": "/run/binding.json",
                                       "target": "/run/sparkring/runtime-binding.json", "read_only": True,
                                       "bind": {"create_host_path": False}}),
    ],
)
def test_resolved_semantic_drift_is_rejected(site, compose_cli, mutation):
    specs, image = exported_specifications(compose.SUPPORTED[0], site)
    value = yaml.safe_load(compose.compose_text(specs[0], image))
    mutation(value["services"]["model"])
    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        compose.check_equivalence(specs[0], image, yaml.safe_dump(value))


@pytest.mark.parametrize(
    "mutation",
    [
        lambda s: s.update(secret="test"),
        lambda s: s.update(master="192.0.2.11"),
        lambda s: s["ranks"][1].update(rank=0),
        lambda s: s["ranks"][1].update(host="spark0"),
        lambda s: s["ranks"][1].update(host_ip="192.0.2.10"),
        lambda s: s["ranks"][0].update(host="controller"),
        lambda s: s["ranks"][0].update(model="/models/../other"),
        lambda s: s["ranks"][0].update(cache="/srv/models"),
        lambda s: s["ranks"][0].update(
            repository=s["ranks"][0]["cache"] + "/repo"
        ),
        lambda s: s["ranks"][0].update(deployment_root="/"),
        lambda s: s["ranks"][0].update(hcas=["mlx5_0", "mlx5_0"]),
        lambda s: s["ranks"][0].update(gid=True),
        lambda s: s["ranks"][0].update(interface="eth0;evil"),
    ],
)
def test_invalid_site_never_creates_export(site, tmp_path, mutation):
    mutation(site)
    target = tmp_path / "deployment"
    with pytest.raises(ValueError):
        compose.render(compose.SUPPORTED[0], site, target)
    assert not target.exists()


def test_duplicate_yaml_key_is_rejected(tmp_path):
    path = tmp_path / "site.yaml"
    path.write_text("name: first\nname: second\n")
    with pytest.raises(ValueError, match="Duplicate"):
        compose.read_site(path)


def test_profile_unsupported_before_output_creation(site, tmp_path):
    with pytest.raises(ValueError, match="unsupported"):
        compose.render(
            "glm53-flash-spark-tp4-dcp1-sparkcache", site, tmp_path / "deployment"
        )
    assert not (tmp_path / "deployment").exists()


def test_edited_export_cannot_relabel_itself_canonical(site, tmp_path):
    directory = tmp_path / "deployment"
    compose.render(compose.SUPPORTED[0], site, directory)
    path = directory / "rank0/compose.yaml"
    path.write_text(path.read_text() + "# manual edit\n", newline="\n")
    with pytest.raises(ValueError, match="custom configuration"):
        compose.load_deployment(directory)
    manifest_path = directory / "deployment.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"]["rank0/compose.yaml"] = compose.digest(path.read_bytes())
    manifest_path.write_text(compose.encoded(manifest))
    with pytest.raises(ValueError, match="inputs changed"):
        compose.load_deployment(directory)


def test_source_drift_and_existing_output_are_rejected(site, tmp_path, monkeypatch):
    directory = tmp_path / "deployment"
    compose.render(compose.SUPPORTED[0], site, directory)
    with pytest.raises(FileExistsError):
        compose.render(compose.SUPPORTED[0], site, directory)
    inventory = copy.deepcopy(compose.source_inventory(compose.SUPPORTED[0]))
    inventory["runtime/common/toolchain_profiles.py"] = "0" * 64
    monkeypatch.setattr(compose, "source_inventory", lambda _: inventory)
    with pytest.raises(ValueError, match="inputs changed"):
        compose.load_deployment(directory)


def example_site(profile):
    owner = profile.removesuffix("-sparkcache")
    return compose.read_site(compose.ROOT / "profiles" / owner / "compose/site.example.yaml")


def edit_sources(monkeypatch, edits):
    """Serve repository files to the inventory with ``edits`` ({path: edit(document)}) applied."""
    read = compose.source_bytes

    def edited(name):
        data = read(name)
        if name in edits:
            document = json.loads(data)
            edits[name](document)
            data = compose.encoded(document).encode()
        return data

    monkeypatch.setattr(compose, "source_bytes", edited)


@pytest.mark.parametrize("profile", compose.SUPPORTED)
def test_descriptive_profile_text_keeps_deployment_identity(monkeypatch, profile):
    site = example_site(profile)
    manifest, files = compose.build(profile, site)
    definition = f"profiles/{profile}/profile.json"
    configuration = profiles.load(profile)[0]["configuration"]["path"]

    def describe(document):
        for field in profiles.DESCRIPTIVE_FIELDS[document["schema"]]:
            document[field] = "Edited description"

    edit_sources(monkeypatch, {definition: describe, configuration: describe})
    edited, edited_files = compose.build(profile, site)
    assert edited["inputs"][definition] != manifest["inputs"][definition]
    assert edited["inputs"][configuration] != manifest["inputs"][configuration]
    assert edited["id"] == manifest["id"] and edited_files == files


SERVING_CHANGES = {
    "vllm-argument": ("config.json", lambda d: d["vllm_args"].__setitem__(d["vllm_args"].index("--max-num-seqs") + 1, "8")),
    "environment-value": ("config.json", lambda d: d["environment"].update(NCCL_DEBUG="INFO")),
    "checkpoint-revision": ("config.json", lambda d: d["model"].update(revision="0" * 40)),
    "served-model-name": ("config.json", lambda d: d.update(served_model_name="Another-TP2")),
    "profile-release": ("profile.json", lambda d: d.update(release="runtime/releases/another/release.json")),
    "profile-launcher": ("profile.json", lambda d: d["launcher"].update(actions=["plan", "check"])),
}


@pytest.mark.parametrize("change", sorted(SERVING_CHANGES))
def test_serving_settings_change_deployment_identity(monkeypatch, change):
    profile = "mimo-v26-flash-mopd-tp2"
    site = example_site(profile)
    manifest, _ = compose.build(profile, site)
    name, edit = SERVING_CHANGES[change]
    edit_sources(monkeypatch, {f"profiles/{profile}/{name}": edit})
    assert compose.build(profile, site)[0]["id"] != manifest["id"]


def test_image_changes_deployment_identity():
    from runtime.common import installer_image
    profile = "mimo-v26-flash-mopd-tp2"
    site = example_site(profile)
    lock = installer_image.default_lock()
    manifest, _ = compose.build(profile, site, image_runtime=lock)
    other = {**lock, "image_id": "sha256:" + "e" * 64, "image_reference": "sha256:" + "e" * 64}
    assert compose.build(profile, site, image_runtime=other)[0]["id"] != manifest["id"]
    changed = copy.deepcopy(site)
    changed["ranks"][1]["host_ip"] = "198.51.100.77"
    assert compose.build(profile, changed)[0]["id"] != manifest["id"]


def test_checkpoint_and_serving_settings_are_deployment_selections(tmp_path):
    profile = "qwen38-flash-next-tp2"
    site = example_site(profile)
    default, default_files = compose.build(profile, site)
    # The image's preferred checkpoint is CSF; the profile's own checkpoint stays selectable by name or alias.
    assert default["checkpoint"] == "csf"
    assert compose.build(profile, site, checkpoint="csf", serving={}) == (default, default_files)
    own = compose.build(profile, site, checkpoint="qad-step5500-ple1000")
    assert own == compose.build(profile, site, checkpoint="qad-step-5500", serving={})
    assert own[0]["id"] != default["id"]
    selection = {"checkpoint": "qad-step-4000", "serving": {"save_cpu": True, "max_concurrency": 8}}
    manifest, files = compose.build(profile, site, **selection)
    assert manifest["checkpoint"] == "qad-step-4000"
    assert manifest["serving"] == {"max_concurrency": 8, "save_cpu": True}
    assert manifest["id"] != default["id"]
    text = files["rank0/compose.yaml"]
    assert "- --max-num-seqs\n    - '8'\n" in text
    assert "SPARKRING_SHM_BUSY_LOOP_S: '0.002'" in text
    assert "VLLM_MXFP8_LM_HEAD: '1'" in text
    target = tmp_path / "deployment"
    assert compose.render(profile, site, target, **selection) == manifest
    assert compose.load_deployment(target) == (manifest, files)


@pytest.mark.parametrize("options, message", [
    ({"checkpoint": "unlisted"}, "Select a checkpoint the profile lists"),
    ({"serving": {"kv_cache_gib": 99}}, "a tenth above"),
    ({"serving": {"max_concurrency": 0}}, "at least 1"),
    ({"serving": {"unknown": 1}}, "Unknown serving setting"),
])
def test_unlisted_checkpoints_and_invalid_settings_are_refused(options, message):
    profile = "qwen38-flash-next-tp2"
    with pytest.raises(ValueError, match=message):
        compose.build(profile, example_site(profile), **options)


def test_an_export_of_a_checkpoint_its_image_cannot_read_is_refused(tmp_path):
    profile = "glm53-flash-nvfp4-spark-tp2"
    site = example_site(profile)
    # Release 2026.10.1 lacks the pinned vLLM build that reads CSF.
    with pytest.raises(ValueError, match="needs an image whose vLLM is the pinned build "
                                         "sparkring-kraken-beta-20261007-bc9ea774"):
        compose.render(profile, site, tmp_path / "csf", checkpoint="csf", image_runtime=compose.named_image("2026.10.1"))
    assert not (tmp_path / "csf").exists()
    assert compose.unreadable_checkpoint(profile, None) is None
    assert compose.unreadable_checkpoint("mimo-v26-flash-mopd-tp2", None) is None
    # The default export selects CSF, as the installer does on its default image.
    manifest, files = compose.build(profile, site)
    assert manifest["checkpoint"] == "csf" and "GLM-5.3-Flash-CSF-TP2" in files["rank0/compose.yaml"]
    assert compose.build(profile, site, checkpoint="csf")[0]["checkpoint"] == "csf"


def test_a_v3_lock_renders_on_its_v2_fields_and_render_checks_its_pinned_builds(tmp_path):
    """A Compose export runs the prepared transport: a v3 lock is checked for the profile and recorded as its v2
    fields, so the export equals one made from that view, while render checks a checkpoint against the whole
    lock's pinned vLLM builds, which the view does not carry."""
    from runtime.common import image_lock
    from runtime.common.test_image_lock import sircl_block, sircl_lock
    profile = "glm53-flash-nvfp4-spark-tp2"
    site = example_site(profile)
    pinned = sircl_lock(sircl=dict(sircl_block(), vllm_pins=["lil-image-aba309e4610c",
                                                             "sparkring-kraken-beta-20261007-bc9ea774"]))
    view = image_lock.v2_view(pinned)
    manifest, files = compose.build(profile, site, image_runtime=pinned)
    assert manifest["image_runtime"] == view and manifest["image"] == pinned["image_reference"]
    assert (manifest, files) == compose.build(profile, site, image_runtime=view, checkpoint="csf")
    assert compose.runtime_lock(profile, view) is view and compose.runtime_lock(profile, None) is None
    rendered = compose.render(profile, site, tmp_path / "csf", image_runtime=pinned, checkpoint="csf")
    assert rendered["checkpoint"] == "csf" and rendered["image_runtime"] == view
    with pytest.raises(ValueError, match="needs an image whose vLLM is the pinned build"):
        compose.render(profile, site, tmp_path / "view", image_runtime=view, checkpoint="csf")
    # A v3 lock that does not list the profile is refused, as `sparkring install` refuses it.
    with pytest.raises(ValueError, match="not admitted"):
        compose.build(profile, site, image_runtime=sircl_lock(profiles=["qwen38-flash-next-tp2"]))


def test_save_cpu_is_refused_on_an_image_without_the_reader_window():
    profile = "qwen38-flash-next-tp2"
    older = compose.named_image("plainstatus")
    with pytest.raises(ValueError, match=f"--save-cpu needs an image whose vLLM reads SPARKRING_SHM_BUSY_LOOP_S, and {older['name']}"):
        compose.build(profile, example_site(profile), serving={"save_cpu": True}, image_runtime=older)
    # Other settings still apply on that image, and the switch on an image derived from the spin-wait layer.
    assert compose.build(profile, example_site(profile), serving={"max_images": 1}, image_runtime=older)[0]["serving"]
    manifest, _ = compose.build(profile, example_site(profile), serving={"save_cpu": True},
                                image_runtime=compose.named_image("statusrows"))
    assert manifest["serving"] == {"save_cpu": True}


def test_the_installer_only_switches_are_refused_and_name_themselves():
    # The row-owned prefill and expert parallelism run only on the deployment
    # `sparkring install` makes on a SIRCL ring session.
    profile = "deepseek-v41-flash-tp4"
    site = example_site(profile)
    for settings, flag in (({"row_owned_prefill": True}, "--row-owned-prefill"),
                           ({"expert_parallel": True}, "--expert-parallel"),
                           ({"expert_parallel": True, "row_owned_prefill": True}, "--row-owned-prefill")):
        with pytest.raises(ValueError, match=f"{flag} requires sparkring install"):
            compose.build(profile, site, serving=settings)
    # Either switch beside a setting Compose does render still names the switch first.
    with pytest.raises(ValueError, match="--expert-parallel requires sparkring install"):
        compose.build(profile, site, serving={"expert_parallel": True, "max_images": 2})


def test_profiles_without_checkpoint_choice_refuse_one():
    profile = "mimo-v26-flash-mopd-tp2"
    with pytest.raises(ValueError, match="no checkpoint choice"):
        compose.build(profile, example_site(profile), checkpoint="another")


def test_serving_warnings_name_settings_above_the_profile():
    profile = "qwen38-flash-next-tp2"
    site = example_site(profile)
    assert compose.serving_warnings(compose.build(profile, site, serving={"kv_cache_gib": 24})[0]) == []
    warnings = compose.serving_warnings(compose.build(profile, site, serving={"kv_cache_gib": 26})[0])
    assert len(warnings) == 1 and warnings[0].startswith("--kv-cache-gib 26 is above the profile's 24")


def test_deterministic_private_export_passes_compose(site, tmp_path, compose_cli):
    target = tmp_path / "deployment"
    manifest = compose.render(compose.SUPPORTED[0], site, target)
    assert compose.check(target) == manifest
    assert compose.load_deployment(target)[0] == manifest
    assert not any(p.suffix == ".env" for p in target.rglob("*"))


def test_public_examples_match_generator():
    for path, expected in generate_compose_examples.examples():
        assert (
            path.read_bytes() == expected.encode()
        ), "Run scripts/generate_compose_examples.py"


def test_cli_help_has_compose_command():
    result = subprocess.run(
        [
            sys.executable,
            str(compose.ROOT / "scripts/sparkring.py"),
            "compose",
            "--help",
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    assert (
        "render" in result.stdout
        and "check" in result.stdout
        and "start" in result.stdout
    )


# Research-only profiles and the deployment label.

def rendered_examples():
    return {path: text for path, text in generate_compose_examples.examples()}


def test_research_profiles_are_outside_every_compose_label():
    research = {profiles.RESEARCH_CATALOG, "profiles/research-thinking.json"}
    for profile_id in profiles.research_catalog():
        research.add(f"profiles/{profile_id}/profile.json")
    for profile_id in compose.SUPPORTED:
        assert not research & set(compose.source_inventory(profile_id)), profile_id


def test_adding_a_research_profile_changes_no_export(tmp_path, monkeypatch):
    from runtime.common import thinking
    before = rendered_examples()
    assert all(path.read_text(encoding="utf-8") == text for path, text in before.items())
    # A further research profile: a catalog row and its thinking record, in copies of both research files.
    research = profiles.read_json(profiles.ROOT / profiles.RESEARCH_CATALOG)
    research["profiles"].append({"id": "example-research-tp8", "path": "profiles/glm53-nvfp4-tp8/profile.json"})
    catalog_copy = tmp_path / "research-catalog.json"
    catalog_copy.write_text(json.dumps(research), encoding="utf-8")
    records = profiles.read_json(profiles.ROOT / thinking.RESEARCH)
    records["behaviours"]["example-template"] = dict(records["behaviours"]["glm53-template"])
    records["checkpoints"]["example-owner/Example-Model@" + "0" * 40] = "example-template"
    thinking_copy = tmp_path / "research-thinking.json"
    thinking_copy.write_text(json.dumps(records), encoding="utf-8")
    monkeypatch.setattr(profiles, "RESEARCH_CATALOG", str(catalog_copy))
    monkeypatch.setattr(thinking, "RESEARCH", str(thinking_copy))
    # Discovery and the SIRCL-only rule see it; no export changes.
    assert "example-research-tp8" in profiles.catalog() and "example-research-tp8" in profiles.relayed_research()
    assert thinking.catalog()["checkpoints"]["example-owner/Example-Model@" + "0" * 40] == "example-template"
    assert rendered_examples() == before
    # Editing profiles/catalog.json no longer churns unrelated Compose exports.
    original = compose.source_bytes
    monkeypatch.setattr(compose, "source_bytes", lambda name: original(name) + (
        b" " if name == profiles.CATALOG else b""))
    assert rendered_examples() == before


def test_source_inventory_is_scoped_so_single_profile_edits_never_churn_unrelated_profiles(monkeypatch):
    before = rendered_examples()
    target_profile = "mimo-v26-flash-mopd-tp2"
    target_config = f"profiles/{target_profile}/config.json"
    # Verify non-Qwen toolchain profiles do not hash unrelated Qwen configs, catalog, or every installer-image.json.
    mimo_inputs = compose.source_inventory(target_profile)
    assert target_config in mimo_inputs
    assert "profiles/catalog.json" not in mimo_inputs
    assert "profiles/qwen38-flash-next-tp2/config.json" not in mimo_inputs
    assert "profiles/qwen38-flash-next-tp2/sparkcache.json" not in mimo_inputs
    assert "profiles/qwen38-flash-next-qad-tp4/config.json" not in mimo_inputs
    assert "runtime/common/sparkcache-debug-logging.json" not in mimo_inputs
    lock_entries = [name for name in mimo_inputs if name.endswith("/installer-image.json")]
    assert len(lock_entries) <= 2, f"expected only active/fallback locks, got {lock_entries}"

    # Mutating one profile's config changes ONLY that profile's Compose outputs and leaves every other profile intact.
    edit_sources(monkeypatch, {
        target_config: lambda doc: doc["vllm_args"].__setitem__(doc["vllm_args"].index("--max-num-seqs") + 1, "8"),
    })
    after_config_edit = rendered_examples()
    changed_paths = {path.relative_to(compose.ROOT).as_posix() for path in before if after_config_edit[path] != before[path]}
    assert changed_paths == {
        f"profiles/{target_profile}/compose/compose.rank0.yaml",
        f"profiles/{target_profile}/compose/compose.rank1.yaml",
        f"profiles/{target_profile}/compose/selection.json",
    }

    # Mutating one model's entry in profiles/thinking.json changes ONLY that model's profile and leaves others intact.
    monkeypatch.undo()
    edit_sources(monkeypatch, {
        "profiles/thinking.json": lambda doc: doc["behaviours"]["deepseek-v41-encoder"].update(default="off"),
    })
    after_thinking_edit = rendered_examples()
    changed_thinking = {
        path.relative_to(compose.ROOT).as_posix() for path in before if after_thinking_edit[path] != before[path]
    }
    assert changed_thinking and all(path.startswith("profiles/deepseek-v41-flash-") for path in changed_thinking)


def test_compose_render_uses_atomic_write_without_write_then_chmod_toctou(site, tmp_path, monkeypatch):
    from runtime.common import atomic_io
    events = []
    real_open = os.open
    real_replace = os.replace
    real_fchmod = getattr(os, "fchmod", None)

    def tracked_open(path, flags, mode=0o777):
        if str(path).endswith(".tmp"):
            assert flags & os.O_CREAT and flags & os.O_EXCL and flags & os.O_WRONLY
            assert mode == 0o600
            events.append(("open", mode))
        return real_open(path, flags, mode)

    def tracked_replace(src, dst):
        events.append(("replace", str(src), str(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(atomic_io.os, "open", tracked_open)
    monkeypatch.setattr(atomic_io.os, "replace", tracked_replace)
    if real_fchmod is not None:
        def tracked_fchmod(fd, mode):
            events.append(("fchmod", mode))
            return real_fchmod(fd, mode)
        monkeypatch.setattr(atomic_io.os, "fchmod", tracked_fchmod)

    target = tmp_path / "atomic-export"
    compose.render(compose.SUPPORTED[0], site, target)
    assert any(event[0] == "open" for event in events)
    assert any(event[0] == "replace" and event[2].endswith("deployment.json") for event in events)
    if real_fchmod is not None:
        first_open = next(i for i, e in enumerate(events) if e[0] == "open")
        first_fchmod = next(i for i, e in enumerate(events) if e[0] == "fchmod")
        first_replace = next(i for i, e in enumerate(events) if e[0] == "replace")
        assert first_open < first_fchmod < first_replace
    # No stray temp files remain on disk.
    assert not list(target.rglob("*.tmp"))

