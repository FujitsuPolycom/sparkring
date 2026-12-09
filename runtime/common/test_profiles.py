"""Behavior contracts for configuration, compatibility and command planning."""
import json

import pytest

from runtime.common import profiles
from runtime.common.environment import read_assignments
from runtime.common.launch import plan
from scripts.check_repository_layout import validate_imports


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')


def test_sglang_aliases_follow_selected_profile(repository):
    path = repository / "profiles/example/recipe.json"
    recipe = profiles.read_json(path)
    recipe["runtime"] = {"engine": "sglang"}
    recipe["serving"] = {"context_length": 1024, "max_running_requests": 8,
                         "chunked_prefill_size": 32}
    recipe["profiles"] = {"larger": {"context_length": 2048, "chunked_prefill_size": 64}}
    recipe["preferred_profile"] = "larger"
    write(path, recipe)
    serving = profiles.resolve("example", root=repository)["serving"]
    assert serving["max_model_len"] == serving["context_length"] == 2048
    assert serving["max_num_batched_tokens"] == serving["chunked_prefill_size"] == 64


@pytest.mark.parametrize("topology", ["unknown-fabric", "direct-cycle-4"])
def test_profile_topology_must_match_supported_node_count(repository, topology):
    path = repository / "profiles/example/recipe.json"
    recipe = profiles.read_json(path)
    recipe["hardware"]["topology"] = topology
    write(path, recipe)
    with pytest.raises(ValueError, match="topology"):
        profiles.resolve("example", root=repository)


@pytest.mark.parametrize("template", ["missing.json", "../../../outside.json"])
def test_release_template_must_resolve_inside_repository(repository, template):
    profile = {"configuration": {"format": "release-profile", "path": "profiles/contract.json", "key": "pair"}}
    write(repository / "profiles/contract.json", {
        "schema": "sparkring-r33-profile-contract/v1", "model": {"max_model_len": 1024},
        "profiles": {"pair": {
            "tensor_parallel_size": 2, "decode_context_parallel_size": 1,
            "node_count": 2, "kv_cache_memory_bytes": 1024, "sparkcache": False,
            "transport": "direct-pair-2", "template": template,
        }},
    })
    profile["evidence_scope"] = "test"
    with pytest.raises(ValueError, match="repository file"):
        profiles.configuration(profile, repository)


def test_native_release_profile_uses_structured_configuration(repository):
    profile = {"configuration": {"format": "release-profile", "path": "profiles/contract.json", "key": "pair"},
               "evidence_scope": "Bounded fixture"}
    write(repository / "profiles/contract.json", {
        "schema": "sparkring-native-glm-profile-contract/v1", "release": "shared-fixture",
        "model": {"max_model_len": 1024, "loader": {"load_format": "b12x"}},
        "profiles": {"pair": {"tensor_parallel_size": 2, "decode_context_parallel_size": 1,
            "node_count": 2, "kv_cache_memory_bytes": 1024, "sparkcache": True,
            "transport": "tp2-rocenante-adaptive", "serving": {"max_num_seqs": 8}}},
    })
    model, serving, topology, evidence, runtime = profiles.configuration(profile, repository)
    assert model["loader"]["load_format"] == "b12x"
    assert serving["sparkcache"] and serving["max_num_seqs"] == 8
    assert topology == "tp2-rocenante-adaptive" and evidence == "Bounded fixture"
    assert runtime == {"release_profile": "pair", "image_release": "shared-fixture"}


def test_legacy_export_rewrites_only_base_reference(repository):
    base = "profiles/example/recipe.json"
    source = "profiles/child.json"
    destination = "recipes/sparkcache/child.json"
    write(repository / source, {"base_recipe": base, "evidence_reference": base})
    write(repository / "profiles/compatibility.json", {"mirrors": [
        {"source": base, "destination": "recipes/base.json", "kind": "recipe"},
    ]})
    result = json.loads(profiles.legacy_recipe_bytes(source, destination, repository))
    assert result == {"base_recipe": "../base.json", "evidence_reference": base}


def test_legacy_export_rejects_duplicate_json_keys(repository):
    source = repository / "profiles/duplicate.json"
    source.write_text('{"value": 1, "value": 2}')
    with pytest.raises(ValueError, match="duplicate key"):
        profiles.legacy_recipe_bytes("profiles/duplicate.json", "recipes/duplicate.json", repository)


@pytest.mark.parametrize("arguments, expected", [
    (["--max-model-len", "1024", "--max-model-len", "2048"], 2048),
    (["--max-model-len=2048"], 2048),
])
def test_serving_argv_uses_last_option_and_equals_form(repository, arguments, expected):
    profile, _ = profiles.load("example", repository)
    profile["configuration"]["format"] = "serving-profile"
    write(repository / profile["configuration"]["path"], {
        "schema": "sparkring-serving-profile/v1", "model": {}, "environment": {},
        "vllm_args": ["--tensor-parallel-size", "2", *arguments],
    })
    assert profiles.configuration(profile, repository)[1]["max_model_len"] == expected


def test_serving_argv_missing_value_has_field_error(repository):
    profile, _ = profiles.load("example", repository)
    profile["configuration"]["format"] = "serving-profile"
    write(repository / profile["configuration"]["path"], {
        "schema": "sparkring-serving-profile/v1", "model": {}, "environment": {},
        "vllm_args": ["--tensor-parallel-size", "2", "--max-model-len"],
    })
    with pytest.raises(ValueError, match="--max-model-len.*integer"):
        profiles.configuration(profile, repository)


@pytest.fixture
def repository(tmp_path):
    recipe = {'schema': 'sparkring-recipe/v1', 'recipe_id': 'example',
              'model': {'repository': 'example/NVFP4-Spark', 'revision': 'a'*40},
              'hardware': {'ranks': 2, 'topology': 'direct-pair-2'},
              'serving': {'max_model_len': 1024, 'max_num_seqs': 8}, 'runtime': {}}
    write(tmp_path/'profiles/example/recipe.json', recipe)
    p = {'schema': 'sparkring-deployment/v1', 'id': 'example', 'title': 'Example',
         'status': 'implemented', 'recommendation': 'alternative',
         'configuration': {'format': 'recipe', 'path': 'profiles/example/recipe.json'},
         'release': 'runtime/releases/example/release.json', 'guide': 'guide.md',
         'evidence_scope': 'CPU contract only', 'overrides': ['max_num_seqs'],
         'launcher': {'kind': 'python', 'path': 'launcher.py', 'actions': ['plan'], 'fixed_args': []}}
    write(tmp_path/'profiles/example/profile.json', p)
    write(tmp_path/'profiles/catalog.json', {'schema': 'sparkring-catalog/v1', 'profiles': [{'id': 'example', 'path': 'profiles/example/profile.json'}]})
    write(tmp_path/'runtime/releases/example/release.json', {'schema': 'sparkring-release-selection/v1', 'id': 'example', 'selection': 'source-build', 'inputs': [], 'image': {}})
    (tmp_path/'guide.md').write_text('# Guide\n')
    (tmp_path/'launcher.py').write_text('raise RuntimeError("must not execute during planning")\n')
    return tmp_path


@pytest.mark.parametrize('profile_id', list(profiles.catalog()))
def test_every_catalog_profile_resolves(profile_id):
    resolved = profiles.resolve(profile_id)
    assert resolved['model']['repository']
    assert resolved['serving']['tensor_parallel_size'] % resolved['serving']['decode_context_parallel_size'] == 0


def test_explicit_default_legacy_and_omission_are_equivalent(repository):
    ordinary = profiles.resolve('example', root=repository)
    explicit = profiles.resolve('example', {'max_num_seqs': 8}, root=repository)
    id = profiles.legacy_profile(repository/'profiles/example/recipe.json', repository)
    legacy = profiles.resolve(id, root=repository)
    assert ordinary['serving'] == explicit['serving'] == legacy['serving']
    assert ordinary['status'] == explicit['status']
    assert explicit['origins']['max_num_seqs'] == 'explicit'
    assert not explicit['modified_defaults']
    assert ordinary['origins']['decode_context_parallel_size'] == 'common'


def test_changed_serving_defaults_do_not_inherit_qualification(repository):
    result = profiles.resolve('example', {'max_num_seqs': 4}, root=repository)
    assert result['status'] == 'research-only'
    assert result['modified_defaults']


@pytest.mark.parametrize('override', [{'model': 'other'}, {'tensor_parallel_size': 4}, {'max_num_seqs': True}, {'max_num_seqs': 0}, {'max_num_seqs': '4'}])
def test_reject_invalid_or_identity_overrides(repository, override):
    with pytest.raises(ValueError):
        profiles.resolve('example', override, root=repository)


def test_environment_does_not_change_resolution(repository, monkeypatch):
    expected = profiles.resolve('example', root=repository)
    monkeypatch.setenv('MAX_MODEL_LEN', '999999')
    monkeypatch.setenv('VLLM_PLUGINS', 'unexpected')
    assert profiles.resolve('example', root=repository) == expected


@pytest.mark.parametrize('field,value', [('schema', 'sparkring-deployment/v99'), ('surprise', True), ('status', 'probably-works')])
def test_reject_unknown_schema_fields_and_status(repository, field, value):
    path = repository/'profiles/example/profile.json'
    data = profiles.read_json(path)
    data[field] = value
    write(path, data)
    with pytest.raises(ValueError):
        profiles.resolve('example', root=repository)


def test_duplicate_keys_rejected(tmp_path):
    path = tmp_path/'duplicate.json'
    path.write_text('{"value": 1, "value": 2}')
    with pytest.raises(ValueError, match='duplicate key'):
        profiles.read_json(path)


@pytest.mark.parametrize('path', ['../outside.json', '/outside.json', 'missing.json', 'a\\b'])
def test_bad_references_rejected(repository, path):
    with pytest.raises(ValueError):
        profiles.local_path(path, repository)


@pytest.mark.parametrize('name,remedy', [
    ('launcher.py', 'release input changed; select a distinct release'),
    # Only an installer image lock names the in-place admission case.
    ('runtime/releases/example/installer-image.json',
     'release input changed; if only its profiles list changed, record its new SHA-256 in '
     'runtime/releases/example/release.json; otherwise select a distinct release'),
], ids=['release-input', 'installer-image-lock'])
def test_release_hash_change_rejected(repository, name, remedy):
    if not (repository/name).exists():
        write(repository/name, {'schema': 'sparkring-installer-image/v2'})
    path = repository/'runtime/releases/example/release.json'
    data = profiles.read_json(path)
    data['inputs'] = [{'path': name, 'sha256': 'a'*64}]
    write(path, data)
    with pytest.raises(ValueError, match=remedy):
        profiles.resolve('example', root=repository)


def valid_site():
    return {'schema': 'sparkring-site/v1', 'nodes': [{'rank': 0, 'address': 'rank0.example'}, {'rank': 1, 'address': 'rank1.example'}], 'model_dir': '/models/example', 'cache_dir': '/cache/example'}


def test_site_roundtrip_without_accessing_model_files(repository):
    site = valid_site()
    assert profiles.resolve('example', site=site, root=repository)['site'] == site


@pytest.mark.parametrize('mutation', ['rank', 'placeholder', 'same-path', 'credentials', 'count'])
def test_invalid_private_site_rejected(repository, mutation):
    site = valid_site()
    if mutation == 'rank':
        site['nodes'][1]['rank'] = 0
    elif mutation == 'placeholder':
        site['nodes'][0]['address'] = '<replace>'
    elif mutation == 'same-path':
        site['cache_dir'] = site['model_dir']
    elif mutation == 'count':
        site['nodes'].pop()
    else:
        site['password'] = 'placeholder'
    with pytest.raises(ValueError):
        profiles.resolve('example', site=site, root=repository)


@pytest.mark.parametrize("value", [[], "", 0, False])
def test_nonobject_site_input_is_rejected(repository, value):
    with pytest.raises(ValueError, match="site.*object"):
        profiles.resolve("example", site=value, root=repository)


def test_plan_does_not_execute_launcher(repository):
    result = plan('example', ['plan', '--name', 'value with spaces'], repository)
    assert result['command'][-1] == 'value with spaces'
    assert result['effect'] == 'adapter-check-or-plan'
    with pytest.raises(ValueError, match='explicit action'):
        plan('example', ['start'], repository)


def test_catalog_native_cache_selection_requires_operator_image_receipt():
    result = plan('glm53-flash-spark-tp2-dcp1-sparkcache', ['plan'])
    assert '--sparkcache' in result['command']
    assert '--runtime-receipt' not in result['command']
    explicit = plan('glm53-flash-spark-tp2-dcp1-sparkcache', ['plan', '--runtime-receipt=verified.json'])
    assert '--runtime-receipt=verified.json' in explicit['command']


@pytest.mark.parametrize('profile_id', ['glm53-flash-spark-tp2-dcp1', 'glm53-flash-spark-tp2-dcp1-sparkcache'])
@pytest.mark.parametrize('flag', ['--r33-sparkcache', '--r33-spark', '--sparkcache', '--spark'])
def test_catalog_owns_cache_composition(profile_id, flag):
    with pytest.raises(ValueError, match='catalog owns SparkCache'):
        plan(profile_id, ['plan', flag])


@pytest.mark.parametrize('flag', ['--r33-cache-kv-memory-bytes', '--r33-cache'])
@pytest.mark.parametrize('equals', [False, True])
def test_kv_override_reports_effective_configuration(flag, equals):
    args = [flag+'=7247757312'] if equals else [flag, '7247757312']
    result = plan('glm53-flash-spark-tp2-dcp1-sparkcache', ['plan', *args])
    assert result['configuration_status'] == 'research-only'
    assert result['modified_defaults']
    assert result['serving']['kv_cache_memory_bytes'] == 7247757312
    assert result['serving']['sparkcache']


def test_explicit_catalog_kv_default_preserves_status():
    result = plan('glm53-flash-spark-tp2-dcp1-sparkcache', ['plan', '--r33-cache-kv-memory-bytes=8053063680'])
    assert result['configuration_status'] == 'qualified'
    assert not result['modified_defaults']


@pytest.mark.parametrize('args', [
    ['--r33-cache-kv-memory-bytes'],
    ['--r33-cache-kv-memory-bytes=1'],
    ['--r33-cache-kv-memory-bytes=8053063680', '--r33-cache=7247757312'],
])
def test_invalid_or_duplicate_kv_override_rejected(args):
    with pytest.raises(ValueError, match='Specify one'):
        plan('glm53-flash-spark-tp2-dcp1-sparkcache', ['plan', *args])


def test_cache_disabled_profile_rejects_cache_kv_override():
    with pytest.raises(ValueError, match='SparkCache profile'):
        plan('glm53-flash-spark-tp2-dcp1', ['plan', '--r33-cache=7247757312'])


def test_site_assignments_are_not_shell_sourced(tmp_path):
    path = tmp_path/'site.env'
    path.write_text('A=example\nA=other\n')
    with pytest.raises(ValueError):
        read_assignments(path, {'A'})
    path.write_text('A=<replace>\n')
    with pytest.raises(ValueError):
        read_assignments(path, {'A'})


def test_maintained_import_boundary(tmp_path):
    path = tmp_path/'runtime/common/example.py'
    path.parent.mkdir(parents=True)
    path.write_text('from spark_transport.experiments.prototype import run\n')
    with pytest.raises(ValueError, match='maintained owner'):
        validate_imports(tmp_path)


def test_r33_pair_and_source_profile_are_not_silently_interchanged():
    result = profiles.resolve('glm53-flash-spark-tp2-dcp1-sparkcache')
    source = profiles.read_json(profiles.ROOT/'runtime/profiles/glm53-flash-spark-tp2/profile.json')
    args = source['vllm_args']
    assert int(args[args.index('--max-model-len')+1]) == 262144
    assert result['serving']['max_model_len'] == 1048576
    assert result['serving']['sparkcache']
    assert not source['sparkcache']['enabled']


def test_environment_examples_preserve_baseline_defaults():
    from runtime.common.environment import assignment_digest, render_environment
    rows = profiles.read_json(profiles.ROOT/'profiles/environment-exports.json')['exports']
    for row in rows:
        rendered = render_environment(row['profile'], template_only=True).encode('utf-8')
        for change in row.get('assignment_changes', []):
            current = (change['to'] + '\n').encode()
            original = (change['from'] + '\n').encode()
            assert change['reason'] and current != original
            assert rendered.count(current) == 1
            assert original not in rendered
            rendered = rendered.replace(current, original)
        for key, change in row.get('default_changes', {}).items():
            current = f"{key.upper()}={change['to']}".encode()
            original = f"{key.upper()}={change['from']}".encode()
            assert rendered.count(current) == 1
            rendered = rendered.replace(current, original)
        assert assignment_digest(rendered.decode('utf-8')) == row['migration_assignment_sha256']


def test_environment_assignment_digest_preserves_executable_content():
    from runtime.common.environment import assignment_digest
    baseline = assignment_digest('A=1\nB="two words"\n')
    assert assignment_digest('# purpose\r\nA=1\r\n\r\nB="two words"\r\n') == baseline
    assert assignment_digest('A=2\nB="two words"\n') != baseline
    assert assignment_digest('B="two words"\nA=1\n') != baseline
    assert assignment_digest('A=1\nB=two words\n') != baseline
    for invalid in ('A=1\nA=2\n', 'echo changed\n', 'export A=1\n'):
        with pytest.raises(ValueError, match='unique literal assignments'):
            assignment_digest(invalid)


def rank_values(profile_id):
    import re
    from runtime.common.environment import render_environment
    text = render_environment(profile_id, template_only=True)
    values = {}
    for line in text.splitlines():
        if re.match(r'^[A-Z][A-Z0-9_]*=.*<', line):
            key = line.split('=', 1)[0]
            values[key] = '0' if key in ('NODE_RANK', 'RANK') else '/example/'+key.lower() if 'PATH' in key or key == 'PATCH_DIR' else 'example'
            if key == 'IMAGE_ID':
                values[key] = 'sha256:'+'a'*64
    return values


def test_rendered_environment_applies_shared_override():
    from runtime.common.environment import render_environment
    id = 'deepseek-v41-flash-cycle'
    values = rank_values(id)
    text = render_environment(id, values, {'max_num_seqs': 4})
    assert '\nMAX_NUM_SEQS=4\n' in text
    assert '\nMAX_MODEL_LEN=1048576\n' in text
    assert '\nNODE_RANK=0\n' in text


@pytest.mark.parametrize('max_num_seqs', [4, 8])
def test_env_launch_does_not_claim_unresolved_effective_settings(tmp_path, max_num_seqs):
    from runtime.common.environment import render_environment
    profile_id = 'deepseek-v41-flash-cycle'
    env = tmp_path / 'rank.env'
    env.write_text(render_environment(profile_id, rank_values(profile_id),
                                     {'max_num_seqs': max_num_seqs}), encoding='utf-8')
    result = plan(profile_id, ['--check', str(env)])
    assert f'\nMAX_NUM_SEQS={max_num_seqs}\n' in env.read_text(encoding='utf-8')
    assert result['configuration_status'] == 'unresolved'
    assert result['serving'] is None
    assert result['modified_defaults'] is None
    assert result['catalog_defaults']['serving']['max_num_seqs'] == 8
    assert result['command'][-2:] == ['--check', str(env)]
    assert result['execution_status'] == 'not-run'


def test_environment_cannot_smuggle_serving_override_or_shell(repository):
    from runtime.common.environment import render_environment
    id = 'deepseek-v41-flash-cycle'
    values = rank_values(id)
    values['MAX_NUM_SEQS'] = '99'
    with pytest.raises(ValueError, match='only template placeholders'):
        render_environment(id, values)
    values.pop('MAX_NUM_SEQS')
    values['MASTER_ADDR'] = '$(unexpected)'
    with pytest.raises(ValueError, match='literal site value'):
        render_environment(id, values)


def test_maintained_switched_launcher_preserves_frozen_plan(tmp_path):
    import importlib.util
    from runtime.common import switched
    source = profiles.ROOT/'runtime/profiles/glm53-flash-spark-tp4-switched/launch.py'
    spec = importlib.util.spec_from_file_location('frozen_switched_contract', source)
    frozen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen)
    model, cache = tmp_path/'model', tmp_path/'cache'
    model.mkdir()
    cache.mkdir()
    (model/'config.json').write_text('{}')
    site = tmp_path/'rank.env'
    site.write_text('VLLM_HOST_IP=rank.example\nNCCL_SOCKET_IFNAME=control0\nGLOO_SOCKET_IFNAME=control0\nNCCL_IB_HCA==mlx5_7:1\nNCCL_IB_GID_INDEX=3\n')
    args = (1, 'master.example', model, cache, site, 'ghcr.io/fujitsupolycom/sparkring@sha256:'+'a'*64)
    assert switched.render(*args) == frozen.render(*args)


def test_managed_source_snapshot_imports_without_checkout(tmp_path):
    import ast
    import subprocess
    import sys
    installer = profiles.ROOT/'runtime/glm53-spark-mtp3-mesh/managed_install.py'
    tree = ast.parse(installer.read_text(encoding='utf-8-sig'))
    files = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'SOURCE_FILES' for target in node.targets))
    for relative in files:
        target = tmp_path/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((profiles.ROOT/relative).read_bytes())
    script = tmp_path/'check_snapshot.py'
    script.write_text('import runpy\nfrom pathlib import Path\nrunpy.run_path(str(Path(__file__).parent / "runtime/glm53-spark-mtp3-mesh/profile.py"), run_name="snapshot_import_check")\n')
    result = subprocess.run([sys.executable, '-I', str(script)], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_retained_dflash_recipe_uses_its_declared_preference():
    for id in ('glm53-flash-nvfp4-dflash2-bf16-tp4', 'sparkcache-glm53-flash-nvfp4-dflash2-bf16-sparkcache-tp4'):
        assert profiles.resolve(id)['serving']['decode_context_parallel_size'] == 4


def test_composition_references_and_legacy_exports_roundtrip():
    rows = profiles.read_json(profiles.ROOT/'profiles/compatibility.json')['mirrors']
    for row in rows:
        if row['kind'] != 'recipe':
            continue
        source = profiles.read_json(profiles.local_path(row['source']))
        if source.get('base_recipe'):
            assert profiles.local_path(source['base_recipe']).is_file()
            legacy = profiles.read_json(profiles.local_path(row['destination']))
            assert legacy['base_recipe'].startswith('../')
            id = profiles.legacy_profile(profiles.local_path(row['destination']))
            assert profiles.resolve(id)['model'] == source['model']


def test_composition_does_not_invent_a_missing_model_revision():
    result = profiles.resolve('sparkcache-deepseek-v4-flash-0731-sparkcache-tp2-dcp1')
    assert 'checkpoint_sha256' in result['model']
    assert 'revision' not in result['model']



def test_python_env_adapter_keeps_effective_settings_unresolved(tmp_path):
    from scripts.test_deepseek_v41_sglang_launcher import environment, launch
    env = environment(tmp_path, CONTEXT_LENGTH="430080", MAX_RUNNING_REQUESTS="4")
    actual = launch.read_config(env)
    assert actual["CONTEXT_LENGTH"] == "430080" and actual["MAX_RUNNING_REQUESTS"] == "4"
    result = plan("deepseek-v41-flash-sglang-cycle", ["--check", str(env)])
    assert result["configuration_status"] == "unresolved"
    assert result["serving"] is None and result["modified_defaults"] is None
    assert result["catalog_defaults"]["serving"]["max_model_len"] == 262144
    assert result["catalog_defaults"]["serving"]["max_num_seqs"] == 8
    assert result["command"][-2:] == ["--check", str(env)]


@pytest.mark.parametrize("value", [None, True, [], {}, "hardware-tested"])
def test_quickstart_status_requires_a_known_status(repository, value):
    path = repository / "profiles/example/profile.json"
    profile = profiles.read_json(path)
    profile["quickstart_status"] = value
    write(path, profile)
    with pytest.raises(ValueError, match="quickstart_status"):
        profiles.load("example", root=repository)


@pytest.mark.parametrize("value", [None, True, [], {}, "shell"])
def test_adapter_configuration_input_requires_a_known_contract(repository, value):
    path = repository / "profiles/example/profile.json"
    profile = profiles.read_json(path)
    profile["launcher"]["configuration_input"] = value
    write(path, profile)
    with pytest.raises(ValueError, match="configuration_input"):
        profiles.load("example", root=repository)


def test_identity_view_drops_only_descriptive_fields():
    definition = profiles.read_json(profiles.ROOT / "profiles/mimo-v26-flash-mopd-tp2/profile.json")
    view = profiles.identity_view(definition)
    assert set(view) == set(definition) - profiles.DESCRIPTIVE_FIELDS["sparkring-deployment/v1"]
    assert {"schema", "id", "configuration", "release", "overrides", "launcher"} <= set(view)
    assert "evidence_scope" in definition and "evidence_scope" not in view
    configuration = profiles.read_json(profiles.ROOT / "profiles/mimo-v26-flash-mopd-tp2/config.json")
    view = profiles.identity_view(configuration)
    assert set(view) == set(configuration) - {"status", "qualification"}
    assert view["vllm_args"] == configuration["vllm_args"] and view["model"] == configuration["model"]
    catalog = profiles.read_json(profiles.ROOT / "profiles/catalog.json")
    assert profiles.identity_view(catalog) is catalog
    assert profiles.identity_view({"schema": ["sparkring-deployment/v1"], "title": "x"})["title"] == "x"


def test_research_profiles_are_discovered_from_their_own_catalog_and_are_research_only(tmp_path, monkeypatch):
    main = profiles.read_json(profiles.ROOT / profiles.CATALOG)
    research = profiles.research_catalog()
    assert research and not {row["id"] for row in main["profiles"]} & set(research)
    assert set(profiles.catalog()) == {row["id"] for row in main["profiles"]} | set(research)
    assert all(profiles.load(profile_id)[0]["status"] == "research-only" for profile_id in research)
    # A research catalog row whose profile is not research-only belongs in the main catalog.
    copy_ = tmp_path / "research-catalog.json"
    rows = [*profiles.read_json(profiles.ROOT / profiles.RESEARCH_CATALOG)["profiles"],
            {"id": "qwen38-flash-next-tp2-copy", "path": "profiles/qwen38-flash-next-tp2/profile.json"}]
    copy_.write_text(json.dumps({"schema": profiles.CATALOG_SCHEMA, "profiles": rows}), encoding="utf-8")
    monkeypatch.setattr(profiles, "RESEARCH_CATALOG", str(copy_))
    with pytest.raises(ValueError, match="qwen38-flash-next-tp2-copy is not research-only"):
        profiles.research_catalog()
    rows[-1] = {"id": "qwen38-flash-next-tp2", "path": "profiles/glm53-nvfp4-tp8/profile.json"}
    copy_.write_text(json.dumps({"schema": profiles.CATALOG_SCHEMA, "profiles": rows}), encoding="utf-8")
    with pytest.raises(ValueError, match="qwen38-flash-next-tp2 appear in both"):
        profiles.catalog()


def test_profile_caches_hit_invalidate_clear_and_bypass_monkeypatch(repository, monkeypatch):
    import hashlib
    from runtime.common import recipe_source

    # Add a research profile and a hashed release input to exercise all three caches.
    research_profile = profiles.read_json(repository / "profiles/example/profile.json")
    research_profile["id"] = "example-research"
    research_profile["status"] = "research-only"
    write(repository / "profiles/example-research/profile.json", research_profile)
    write(repository / "profiles/research-catalog.json", {
        "schema": profiles.CATALOG_SCHEMA,
        "profiles": [{"id": "example-research", "path": "profiles/example-research/profile.json"}],
    })
    launcher_bytes = (repository / "launcher.py").read_bytes()
    launcher_sha = hashlib.sha256(launcher_bytes).hexdigest()
    release_path = repository / "runtime/releases/example/release.json"
    release_doc = profiles.read_json(release_path)
    release_doc["inputs"] = [{"path": "launcher.py", "sha256": launcher_sha}]
    write(release_path, release_doc)

    recipe_source.clear_caches()
    assert profiles._cached_catalog_file.cache_info().currsize == 0
    assert profiles._cached_profile_status.cache_info().currsize == 0
    assert profiles._cached_file_sha256.cache_info().currsize == 0

    # Two calls populate and hit all three mtime+size caches.
    entries1 = profiles.catalog(repository)
    entries2 = profiles.catalog(repository)
    assert entries1 == entries2 and entries1 is not entries2
    profiles.load("example", repository)
    profiles.load("example", repository)
    assert profiles._cached_catalog_file.cache_info().hits >= 2
    assert profiles._cached_profile_status.cache_info().hits >= 1
    assert profiles._cached_file_sha256.cache_info().hits >= 1

    # Editing a research profile's status invalidates _cached_profile_status immediately.
    research_path = repository / "profiles/example-research/profile.json"
    bad_research = {**research_profile, "status": "implemented"}
    write(research_path, bad_research)
    with pytest.raises(ValueError, match="example-research is not research-only"):
        profiles.research_catalog(repository)
    write(research_path, research_profile)
    assert "example-research" in profiles.research_catalog(repository)

    # Editing a hashed release input invalidates _cached_file_sha256 immediately.
    (repository / "launcher.py").write_bytes(launcher_bytes + b"# changed\n")
    with pytest.raises(ValueError, match="release input changed"):
        profiles.load("example", repository)
    (repository / "launcher.py").write_bytes(launcher_bytes)
    assert profiles.load("example", repository)[0]["id"] == "example"

    # Deleting a cataloged profile file without modifying catalog.json still fails closed.
    research_path.unlink()
    with pytest.raises(ValueError, match="Missing or escaping repository file"):
        profiles.catalog(repository)
    write(research_path, research_profile)

    # recipe_source.clear_caches() clears every registered profiles cache.
    recipe_source.clear_caches()
    assert profiles._cached_catalog_file.cache_info().currsize == 0
    assert profiles._cached_profile_status.cache_info().currsize == 0
    assert profiles._cached_file_sha256.cache_info().currsize == 0

    # Monkeypatching profiles.read_json bypasses catalog and status caches transparently.
    profiles.catalog(repository)
    seen = []
    real_read_json = profiles._DEFAULT_READ_JSON

    def spy_read_json(path):
        seen.append(path)
        return real_read_json(path)

    monkeypatch.setattr(profiles, "read_json", spy_read_json)
    profiles.catalog(repository)
    assert seen and any(str(p).endswith("catalog.json") for p in seen)
    assert any(str(p).endswith("example-research/profile.json") or str(p).endswith("example-research\\profile.json") for p in seen)
