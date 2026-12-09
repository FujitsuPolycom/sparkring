"""Expose canonical deployment identities without ambiguous family shortcuts."""
import argparse
import json
import sys

from runtime.common import installer, profiles, recipe_source, serving, toolchain_profiles, thinking
from runtime.common.profile_aliases import ALIASES, canonical  # noqa: F401 (ALIASES is part of this module's interface)
from runtime.host import colour

THINKING_FIELDS = ("default", "level", "levels", "range", "effort", "off")


def checkpoints(definition):
    """The checkpoint names of a profile definition's serving configuration, or None without a checkpoints table.

    The result is ``{"default", "preferred", "others"}``: ``preferred`` is the
    checkpoint that ``sparkring install`` selects instead of ``default`` on an
    image whose vLLM reads it (image_lock.preferred_checkpoint), or None, and
    ``others`` are the further names that ``--checkpoint`` takes.
    """
    source = definition["configuration"]
    if source["format"] != "serving-profile":
        return None
    configuration = profiles.read_json(profiles.local_path(source["path"]))
    default, names = toolchain_profiles.checkpoint_names(configuration)
    if default is None:
        return None
    preferred = toolchain_profiles.preferred_checkpoint(configuration)
    return {"default": default, "preferred": preferred,
            "others": [name for name in names if name not in (default, preferred)]}


def catalog():
    rows = []
    aliases = {}
    for alias, ident in ALIASES.items():
        aliases.setdefault(ident, []).append(alias)
    installable = installer.INSTALLABLE
    for ident in profiles.catalog():
        definition, _ = profiles.load(ident)
        resolved = profiles.resolve(ident)
        record = thinking.of(ident)
        automated = ident in installable
        rows.append({"profile": ident, "title": definition["title"],
                     "nodes": resolved.get("serving", {}).get("node_count"),
                     "model": resolved.get("model", {}), "guide": definition["guide"],
                     "automated": automated, "aliases": sorted(aliases.get(ident, ())),
                     # The checkpoints an installation selects among (checkpoints()), or None.
                     "checkpoints": checkpoints(definition) if automated else None,
                     # The default checkpoint's thinking record (runtime/common/thinking.py), or None.
                     "thinking": None if record is None else {
                         **{key: record[key] for key in THINKING_FIELDS if key in record},
                         "deployment_default": thinking.deployment_default(record, serving.defaults(ident))}})
    return rows


_DEFAULT_CATALOG = catalog


def profile_nodes(value):
    """Node count of ``value``, or None when absent; avoids a full catalog scan when ``catalog`` is unpatched."""
    if not value:
        return None
    if catalog is not _DEFAULT_CATALOG:
        rows = {row["profile"]: row for row in catalog()}
        return (rows.get(value) or {}).get("nodes")
    if value not in profiles.catalog():
        return None
    return profiles.resolve(value).get("serving", {}).get("node_count")


def thinking_text(record):
    """A profile's thinking default and levels in one line: ``on · xhigh (levels: low, medium or xhigh)``."""
    return thinking.deployment_text(record.get("deployment_default") or thinking.deployment_default(record, {}))


def checkpoint_text(record):
    """A checkpoints() record in one line, such as
    ``csf where the image's vLLM reads it, else nvfp4-spark; --checkpoint also takes nvfp4-qad``."""
    text = (f"{record['preferred']} where the image's vLLM reads it, else {record['default']}"
            if record["preferred"] else record["default"])
    if record["others"]:
        text += "; --checkpoint also takes " + (" or ".join(record["others"]) if len(record["others"]) < 3
                                               else ", ".join(record["others"][:-1]) + " or " + record["others"][-1])
    return text


def select(value, nodes):
    if value in ("qwen", "glm", "deepseek"):
        raise ValueError(f"'{value}' names a model family. Run 'sparkring models' and select the exact profile.")
    value = canonical(value)
    if catalog is not _DEFAULT_CATALOG:
        matches = [row for row in catalog() if row["profile"] == value]
        if not matches:
            replaced = profiles.replacement_message(value)
            if replaced:
                raise ValueError(replaced + ". Run 'sparkring models' for exact model/version/topology choices.")
            raise ValueError("Unknown profile. Run 'sparkring models' for exact model/version/topology choices.")
        row = matches[0]
        if not row["automated"]:
            raise ValueError("This profile uses its own guide: " + row["guide"])
        if row["nodes"] != nodes:
            raise ValueError(f"{value} requires {row['nodes']} Sparks; this cluster has {nodes}")
        return value
    if value not in profiles.catalog():
        replaced = profiles.replacement_message(value)
        if replaced:
            raise ValueError(replaced + ". Run 'sparkring models' for exact model/version/topology choices.")
        raise ValueError("Unknown profile. Run 'sparkring models' for exact model/version/topology choices.")
    definition, _ = profiles.load(value)
    if value not in installer.INSTALLABLE:
        raise ValueError("This profile uses its own guide: " + definition["guide"])
    profile_nodes = profiles.resolve(value).get("serving", {}).get("node_count")
    if profile_nodes != nodes:
        raise ValueError(f"{value} requires {profile_nodes} Sparks; this cluster has {nodes}")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(prog="sparkring models", parents=[colour.parser()])
    parser.add_argument("action", nargs="?", choices=("list",), default="list")
    parser.add_argument("--json", action="store_true")
    recipe_source.add_recipe_arguments(parser)
    args = parser.parse_args(argv)
    colour.set_mode(args.color)
    try:
        resolved = recipe_source.resolve_from_args(args) if recipe_source.has_recipe_overrides(args) else None
    except (ValueError, OSError) as error:
        parser.error(str(error))
    with recipe_source.use(resolved):
        rows = catalog()
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        for row in rows:
            mode = "installer" if row["automated"] else "guide"
            print(f"{row['profile']}  [{mode}]\n  {row['title']}")
            if row["thinking"] is not None:
                print("  Thinking: " + thinking_text(row["thinking"]))
            if row["checkpoints"] is not None:
                print("  Checkpoint: " + checkpoint_text(row["checkpoints"]))
            if row["aliases"]:
                print("  Also selected as: " + ", ".join(row["aliases"]))
        print(colour.render("Install a profile with: " + colour.cmd("sudo sparkring install --profile PROFILE"),
                            sys.stdout))
    return 0
