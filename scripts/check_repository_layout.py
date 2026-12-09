"""Check concrete repository contracts without running hosts, builds or model code."""
from __future__ import annotations
import argparse
import ast
import hashlib
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.common import recipe_fetch  # noqa: E402
from runtime.common.profiles import ROOT, local_path, read_json  # noqa: E402
from scripts import validate_recipes  # noqa: E402


def validate_recipe_pin(root=ROOT):
    """Validate ``runtime/common/recipe-pin.json`` when present."""
    if not recipe_fetch.pin_path(root).is_file():
        return None
    pin = recipe_fetch.load_pin(root)
    populated = [bool(pin.get(field)) for field in ("commit", "tarball_url", "tarball_sha256")]
    if any(populated) and not all(populated):
        raise ValueError(
            "runtime/common/recipe-pin.json: commit, tarball_url, and tarball_sha256 must either all be populated "
            "or all be null"
        )
    return pin


def validate_locked_profile_assets(root=ROOT):
    lock = read_json(root/'runtime/sparkring/source_image/glm53-tp4-lock.json')
    for source, record in lock['profile_assets'].items():
        if hashlib.sha256(local_path(source, root).read_bytes()).hexdigest() != record['sha256']:
            raise ValueError(f'{source}: published profile asset changed; preserve the locked bytes')
    return len(lock['profile_assets'])


def validate_imports(root=ROOT):
    paths = []
    for directory in ('runtime', 'integrations', 'scripts', 'spark_transport/fabric', 'sparkring_fabric'):
        paths.extend((root/directory).rglob('*.py'))
    for path in paths:
        tree = ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
        for node in ast.walk(tree):
            modules = []
            if isinstance(node, ast.ImportFrom):
                module = node.module or ''
                if node.level:
                    package = path.relative_to(root).parent.parts
                    parent = package[:len(package) - node.level + 1]
                    module = '.'.join((*parent, *filter(None, module.split('.'))))
                modules = [module, *('.'.join(filter(None, (module, alias.name))) for alias in node.names)]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            if any(m == 'experiments' or m.startswith(('experiments.', 'spark_transport.experiments')) for m in modules):
                raise ValueError(f'{path.relative_to(root)}:{node.lineno}: maintained code must import its maintained owner, not experiments')
    return len(paths)


def validate_release_builders(builders, root=ROOT):
    """Require a repository builder for the final layer of every installer image release."""
    named = {}
    for row in builders['builders']:
        for release in row.get('releases', []):
            if release in named or not (root/'runtime/releases'/release/'release.json').is_file():
                raise ValueError(f'{release}: a builder names an existing release selection, and only one builder names it')
            named[release] = row['id']
    unbuilt = {path.parent.name for path in (root/'runtime/releases').glob('*/installer-image.json')} - set(named)
    if unbuilt:
        raise ValueError('Installer image releases without a builder in runtime/images/builders.json: ' + ', '.join(sorted(unbuilt)))
    return named


def validate_build_contracts(root=ROOT):
    builders = read_json(root/'runtime/images/builders.json')
    names = set()
    for row in builders['builders']:
        if row['id'] in names or row['kind'] not in ('python', 'bash') or not row['reason']:
            raise ValueError('Image builders require unique IDs, a supported interpreter and a composition reason')
        names.add(row['id'])
        local_path(row['path'], root)
    validate_release_builders(builders, root)
    # Inspect the literal allowlist without importing lifecycle code.
    install = root/'runtime/glm53-spark-mtp3-mesh/managed_install.py'
    tree = ast.parse(install.read_text(encoding='utf-8-sig'))
    allowlist = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'SOURCE_FILES' for t in node.targets):
            allowlist = ast.literal_eval(node.value)
    if not allowlist or len(allowlist) != len(set(allowlist)):
        raise ValueError('Managed installer must have a unique literal source allowlist')
    for relative in allowlist:
        local_path(relative, root)
    required = {'spark_transport/fabric/cx7_hairpin_diagonal/fabric.py', 'integrations/vllm/rocenante/build_bundle.py'}
    if not required <= set(allowlist):
        raise ValueError('Managed service snapshot omits maintained fabric/bundle dependencies')
    return len(names)


def validate_artifacts(root=ROOT):
    paths = subprocess.check_output(['git', 'ls-files', '-z'], cwd=root).decode('utf-8', 'surrogateescape').split('\0')
    for relative in filter(None, paths):
        path = root/relative
        if path.suffix.lower() in {'.safetensors', '.gguf', '.ggml', '.ckpt', '.pt', '.pth', '.p12', '.pfx'}:
            # Permit small UTF-8 .pth startup files, never binary payloads.
            if path.suffix == '.pth' and path.stat().st_size < 4096:
                data = path.read_bytes()
                try:
                    data.decode('utf-8')
                except UnicodeDecodeError:
                    pass
                else:
                    if b'\0' not in data:
                        continue
            raise ValueError(f'{relative}: model/checkpoint or credential bundle is not a repository source')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=ROOT, help="repository root to validate")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        validate_recipe_pin(root)
        summary = {"profiles": 0, "generated": 0, "enhancements": 0, "locked_assets": 0}
        if (root / "recipes.json").is_file() or (root / "profiles/catalog.json").is_file():
            summary = validate_recipes.validate_all(root, core_root=root, check_generated=True)
        fixture_dir = root / "runtime/common/fixtures/recipe_repo"
        fixture_profiles = 0
        if fixture_dir.is_dir():
            fixture_summary = validate_recipes.validate_all(fixture_dir, core_root=root, check_generated=False)
            fixture_profiles = fixture_summary["profiles"]
        imports = validate_imports(root)
        builders = (
            validate_build_contracts(root)
            if (root / "runtime/images/builders.json").is_file()
            and (root / "runtime/glm53-spark-mtp3-mesh/managed_install.py").is_file()
            else 0
        )
        validate_artifacts(root)
        print(
            f"Validated {summary['profiles']} profiles (+{fixture_profiles} fixture), "
            f"{summary['generated']} exports, {summary['enhancements']} catalogued enhancements, "
            f"{summary['locked_assets']} locked profile assets, {imports} Python sources and {builders} builders"
        )
    except (ValueError, OSError, KeyError, SyntaxError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
