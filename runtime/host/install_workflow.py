"""One Linux entrypoint for cluster setup, asset preparation and model replacement.

Before approval, ``sparkring install`` surveys every Spark for copies of the
profile's pinned checkpoint and prints a checkpoint plan
(``runtime.host.checkpoint_plan``): what each Spark links, copies, receives or
downloads, from which folders, and the free space it needs. The plan is saved
as ``<deployment>/checkpoint-plan.json``. A plan saved by ``--plan``, or
approved at a terminal prompt, is marked reviewed and bounds every later
``--yes`` run until the next ``--plan`` run or terminal approval replaces it; a
``--yes`` run whose fresh plan leaves it is refused, and that plan is saved
beside it as ``checkpoint-plan.refused.json``. The approved plan bounds what
the checkpoint preparation may download and write. A new deployment whose plan
has problems is not recorded, so repeating the command plans it again.

On a cluster with a recorded fabric document the plan also holds the spread
plan (``runtime/host/spread.py``, ``sparkring-spread-plan/v1``): the order in
which Node A reaches the Sparks, and the pipelines that carry the serving image
and the checkpoint along the cables to the deployment's Sparks, each Spark
forwarding while it writes; on an arc the Sparks outside it write nothing. It
is printed above the checkpoint plan, saved with it as ``spread`` and bounded
with it by a reviewed plan.

On an installed four-Spark ring the installation also applies the ConnectX
hairpin setting (``runtime/host/hairpin_ring.py``) where a Spark lacks it or its
boot record, after the one approval and before the model transaction.

For a derived checkpoint (``runtime/common/derived_checkpoint.py``) the plan is
its base's, with the derivation's section (``runtime.host.derivation``): every
Spark's derived directory and Node A's donor directory are read first, and the
approved section bounds the donor downloads and the derived writes.

A profile of fewer Sparks than the fabric installs on an arc of it, such as
one half of a four-Spark ring (``--on 0,1``) or positions 4 to 7 of an
eight-Spark ring (``--on 4-7``; ``runtime.host.placement``). Each arc and the
whole fabric are separate slots with their own active deployment and switch
record. An installation replaces the model of its own slot and stops the
models of the slots that share a Spark with it; models on other Sparks keep
serving. On a four-Spark ring, starting a model on part of it first stops and
disables the ring's mesh services on every Spark (``park_ring``); a four-rank
model's own ring step starts them again.

The model's API listens on the deployment's API rank (``runtime.host.api_endpoint``).
``--api-port`` and ``--api-bind`` are serving settings, checked against the
API Spark's addresses and listening ports before any Spark is surveyed;
``--api-address`` names the address shown for the model and is recorded in
the deployment once the installation is approved. In a terminal, a run
without ``--yes`` and without these options asks for the listen address and
the port before it surveys the Sparks (``ask_endpoint``).
"""
import argparse
import concurrent.futures
import contextlib
import copy
import hashlib
import inspect
import json
import os
import shlex
import subprocess
import re
import sys
import time
import urllib.parse
from pathlib import Path, PurePosixPath

from runtime.common import (
    distribution,
    engine_adapter,
    fabric_layout,
    image_lock,
    installer,
    installer_image,
    profiles,
)
from runtime.common import thinking
from runtime.common import serving as serving_settings
from runtime.common import sparkcache
from runtime.common import transport as transports
from runtime.host import (
    api_endpoint,
    cancel,
    checkpoint_plan,
    checkpoint_search,
    colour,
    controller,
    derivation,
    discovery,
    fabric_ssh,
    hairpin_ring,
    install_assets,
    install_space,
    memory_settle,
    models,
    native_mesh,
    node,
    progress,
    recovery,
    retained_source,
    retention,
    rollout,
    settings,
    spread,
    topology,
)
from runtime.host import placement as placements
from runtime.host.install_errors import NeedsInput
from scripts import deploy_network

# The survey runs as root at the lowest CPU and I/O priority and reads its source
# on stdin. Its own time and entry budgets bound its work; the SSH timeout bounds
# a survey that does not return.
SURVEY_COMMAND = ["sudo", "-n", "nice", "-n", "19", "ionice", "-c", "3", "python3", "-I", "-B", "-"]
SURVEY_TIMEOUT = 150
PLAN_FILE = "checkpoint-plan.json"
# A plan that a --yes run could not use because it leaves the reviewed plan, kept for inspection.
REFUSED_FILE = "checkpoint-plan.refused.json"


def require_head(cluster=None, *, command="install"):
    if sys.platform != "linux" or not distribution.installed(installer.ROOT):
        raise NeedsInput(f"sparkring {command} runs only from the installed ARM64 Debian package. Download the "
                         "sparkring_*_arm64.deb asset of a prerelease at https://github.com/FujitsuPolycom/sparkring/releases "
                         "or build it from a full clone (see \"Get the package\" in docs/operations/install-reference.md), "
                         f"install it on Node A with sudo apt install, then run sudo sparkring {command}.", field="node_a")
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        raise NeedsInput(f"Run sudo sparkring {command} on Node A.", field="node_a")
    identity = node.read("/", "/etc/sparkring/node.json")["node_id"]
    if cluster is not None and cluster["plan"]["spec"]["hosts"][0]["node_id"] != identity:
        raise ValueError("This is not the enrolled Node A; image/model traffic must originate on that Spark")
    return identity


def sudoers_filename(user: str) -> str:
    """Return a valid ``/etc/sudoers.d/`` filename for ``user``.

    ``sudo`` silently ignores files in ``/etc/sudoers.d/`` containing ``.`` or
    ending in ``~``, so both characters (and any other unsafe characters) are
    replaced with ``_``.
    """
    sanitized = re.sub(r"[^A-Za-z0-9_-]", "_", user.replace(".", "_").replace("~", "_")).strip("_")
    return f"sparkring-{sanitized or 'user'}"


def check_access(cluster, *, invoke=None):
    """Confirm noninteractive SSH and sudo on every enrolled Spark before any change.

    Passwords never pass through SparkRing. A missing grant stops with the exact
    one-time command a person runs on that Spark (it prompts for their password).
    """
    invoke = invoke or discovery.ssh
    missing = []
    for rank, row in enumerate(cluster["plan"]["spec"]["hosts"]):
        try:
            invoke(row["host"], ["sudo", "-n", "true"])
        except (RuntimeError, OSError, subprocess.SubprocessError) as error:
            user = row["host"].split("@", 1)[0] if "@" in row["host"] else "USER"
            filename = sudoers_filename(user)
            missing.append({"rank": rank, "host": row["host"], "error": str(error).splitlines()[-1][:200],
                            "fix": f"ssh -t {row['host']} \"echo '{user} ALL=(ALL) NOPASSWD:ALL' | sudo tee /etc/sudoers.d/{filename} "
                                   f"&& sudo chmod 440 /etc/sudoers.d/{filename} && sudo visudo -cf /etc/sudoers.d/{filename}\""})
    if missing:
        raise NeedsInput("Some Sparks need noninteractive SSH and sudo for the installer. Run each listed fix once "
                         "(it asks for that Spark's password), then repeat the install. Nothing has been changed.",
                         field="access", details={"hosts": missing})


def rebuild(cluster, found):
    """The plan of the recorded cluster from fresh inspect documents; Node A stays rank 0."""
    return topology.build_spec(found, cluster["plan"]["spec"]["hosts"][0]["node_id"], name=cluster["name"],
                               fabric_cidr=cluster["plan"].get("fabric_cidr", "198.18.0.0/21"),
                               preserve_control=cluster["plan"]["spec"].get("preserve_control_ipv6", False))


def refresh_cluster(cluster):
    """Re-observe cables without reconfiguring the adopted fabric.

    The ConnectX hairpin setting is not verified here: workers that run an
    older SparkRing, or a ring rebooted before its Sparks were armed, are
    handled by the hairpin step (``hairpin_ring.requirement`` and ``ensure``).
    A port whose RoCE GID index 3 lacks its address passes this check: the
    model installation re-adds the address.
    """
    hosts = cluster["plan"]["spec"]["hosts"]
    found = controller.collect([h["host"] for h in hosts])
    require_head(cluster)
    plan = rebuild(cluster, found)
    if [h["node_id"] for h in plan["spec"]["hosts"]] != [h["node_id"] for h in hosts]:
        raise NeedsInput("Cable order changed. Run sparkring setup to review the new fabric first.", field="fabric")
    deploy_network.verify_network(plan["spec"], plan["inventory"]["hosts"], hairpin=False, stale_gids=True)
    return {**cluster, "plan": plan}


def planned_head(cluster):
    """The refreshed cluster with Node A at this controller's revision, for ``--plan``.

    Node A's inspection reports the package installed there. ``install.sh
    --plan`` runs this controller from the package it built, extracted and not
    installed, when Node A has another version; the installation that such a
    plan describes runs after that package is installed on Node A. The ConnectX
    hairpin step compares every Spark with Node A's revision, so the plan uses
    this controller's. When Node A runs this controller's package, the cluster
    is returned unchanged.
    """
    revision = distribution.identity(installer.ROOT)
    nodes = cluster["plan"]["nodes"]
    if nodes[0].get("revision") == revision:
        return cluster
    return {**cluster, "plan": {**cluster["plan"], "nodes": [{**nodes[0], "revision": revision}, *nodes[1:]]}}


def choose_profile(value, count, interactive):
    if not value:
        choices = [r for r in models.catalog() if r["automated"] and r["nodes"] == count]
        if not interactive:
            raise NeedsInput("Select an exact profile with --profile.", field="profile", details={"choices": [r["profile"] for r in choices]})
        for number, choice in enumerate(choices, 1):
            print(f"{number}. {choice['profile']}")
        selected = input("Model profile number: ").strip()
        if not selected.isdigit() or not 1 <= int(selected) <= len(choices):
            raise NeedsInput("Choose one of the listed profiles.", field="profile")
        value = choices[int(selected) - 1]["profile"]
    return models.select(value, count)


def resolve_placement(args, cluster, state_root):
    """The arc of the fabric this request installs on (``runtime.host.placement``), or None for every Spark.

    ``--on`` names an arc; it is refused on a pair, and its size must be the
    profile's node count. A profile of fewer Sparks than the fabric named
    without ``--on`` goes on the one free arc of those that tile the fabric
    from Node A (``placement.choose``): on a four-Spark ring a two-Spark
    profile takes the half that serves no model. When several or none are
    free the request needs ``--on``. A profile of more Sparks than the fabric
    is refused with the installer profiles that fit. A request without a
    profile keeps ``--on``, which then limits the profile choices to profiles
    of the arc's size. Which transport runs the group is checked when the
    transport is chosen (``transport_choice``).
    """
    layout = placements.layout_of(cluster)
    size = layout["size"]
    try:
        requested = placements.parse(args.on, layout) if args.on else None
    except ValueError as error:
        raise NeedsInput(f"{error}. Nothing has been changed.", field="placement") from None
    rows = {row["profile"]: row for row in models.catalog()}
    nodes = (rows.get(args.profile) or {}).get("nodes") if args.profile else None
    if nodes is None and args.on:
        nodes = len(requested) if requested is not None else size
    try:
        if args.on:
            return placements.check(requested, layout=layout, profile_nodes=nodes,
                                    profile=args.profile or "this profile")
        if nodes is not None and nodes > size:
            fit = placements.fitting_profiles(layout)
            raise ValueError(f"{args.profile} serves {placements.WORDS.get(nodes, nodes)} Sparks and this "
                             f"{fabric_layout.name(layout)} has {placements.WORDS[size]}. Installer profiles that fit "
                             f"it: {', '.join(fit) or 'none'}")
        if nodes is not None and nodes < size:
            chosen = placements.choose(state_root, args.profile, layout, nodes)
            print(f"{args.profile} uses {placements.WORDS[nodes]} Sparks: it goes on {placements.text(chosen)} "
                  f"({placements.flag(chosen)}), the {placements.part_name(layout, nodes)} that serves no model.")
            return chosen
        if nodes == size:
            return placements.check(None, layout=layout, profile_nodes=nodes, profile=args.profile)
    except ValueError as error:
        message = str(error) if str(error).endswith("Nothing has been changed.") else f"{error}. Nothing has been changed."
        raise NeedsInput(message, field="placement", details=getattr(error, "details", None)) from None
    return None


def hairpin_problem(cluster, layout, placement):
    """Why the Sparks that relay an arc's lanes cannot carry them, or None.

    The inner Sparks of a path, and every Spark of a whole cycle, forward the
    group's tagged RDMA traffic in ConnectX hardware, which needs the
    ConnectX hairpin setting (``hairpin_ring``). An installation on an arc
    never applies it: its driver restarts would interrupt the models on the
    Sparks beside the arc. ``sparkring setup`` applies it on every Spark that
    relays.
    """
    positions = set(placements.forwarding_positions(layout, placement))
    if not positions:
        return None
    rows = [row for row in hairpin_ring.requirement(cluster["plan"]) if row["rank"] in positions]
    lacking = [row for row in rows if row["state"] != hairpin_ring.KEPT]
    if not lacking:
        return None
    names = ", ".join(f"Spark {row['rank']} ({row['hostname']}: {row['state']})" for row in lacking)
    return (f"{names} relay the lanes of {placements.text(placement, layout['size'])} and lack the ConnectX hairpin "
            "setting in effect. An installation on part of the fabric restarts no driver, because that would "
            "interrupt the models beside it: run sudo sparkring setup, which applies the setting, while no model "
            "serves on those Sparks, then repeat this installation. Nothing has been changed.")


def park_ring(cluster, *, invoke=None):
    """Stop and disable the mesh services on every Spark of a four-Spark ring, all at once.

    Runs ``sparkring node mesh-park`` (``native_mesh.park_local``) on each
    Spark before a half's model starts: no ring mesh may forward on either
    half while two-Spark models serve. A Spark without a running or enabled
    mesh changes nothing. A pair has no ring mesh and is left alone.
    """
    hosts = cluster["plan"]["spec"]["hosts"]
    if len(hosts) != 4:
        return []
    invoke = invoke or discovery.ssh
    with progress.step("Stop and disable the four-Spark mesh on every Spark"):
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(hosts)) as pool:
            return list(pool.map(lambda row: json.loads(invoke(row["host"], ["sudo", "-n", "/usr/bin/sparkring", "node",
                                                                           "mesh-park"])), hosts))


def stop_lines(stops, size):
    """One line per model a switch stops: ``It stops PROFILE on Sparks 2 and 3.``"""
    return [f"It stops {placements.profile_of(path)} on {placements.text(placements.of_directory(path), size)}."
            for path in stops]


def _error_text(error):
    """The last non-empty line of an error, which names its cause, at most 300 characters."""
    lines = [line.strip() for line in str(error).splitlines() if line.strip()]
    return (lines[-1] if lines else type(error).__name__)[:300]


def survey_cluster(rows, pins, *, named, ignore_local, operator, owned=None, invoke=None):
    """Survey every Spark for copies of the pinned checkpoint, all ranks at once.

    ``rows`` are the deployment rows in rank order (``host``, ``model``,
    ``cache`` and ``reuse_verified_model``). Each rank's survey reports the
    state of the SparkRing checkpoint directory that rank uses (the row's
    ``model``, or ``owned`` for a row that serves a named copy in place) and
    the device of the row's compile cache, and classifies the named paths that
    apply to that rank: the ``--model-path`` values given for every Spark or
    for that rank, and the copy a row serves in place. The survey source
    carries Node A's pins, so a worker whose installed package differs looks
    for the same files.

    Returns one entry per rank: the ``sparkring-checkpoint-survey/v1`` document,
    or ``{"error": text}`` when SSH failed, timed out or returned anything else
    than a survey of this checkpoint. A failure on one rank never stops the
    others; the plan treats that rank as holding no copy.
    """
    invoke = invoke or discovery.ssh
    entries = checkpoint_plan.named_paths(named, len(rows))

    def one(rank):
        row = rows[rank]
        paths = [entry["path"] for entry in entries if entry["rank"] in (None, rank)]
        if row.get("reuse_verified_model") and row["model"] not in paths:
            paths.append(row["model"])
        target = owned if row.get("reuse_verified_model") and owned else row["model"]
        source = checkpoint_search.probe_source(pins, checkpoint_search.options(
            owned=target, operator=operator, named=paths, ignore_local=ignore_local, cache=row.get("cache")))
        try:
            document = json.loads(invoke(row["host"], list(SURVEY_COMMAND), data=source, timeout=SURVEY_TIMEOUT))
        except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
            return {"error": _error_text(error)}
        if (not isinstance(document, dict) or document.get("schema") != checkpoint_plan.SURVEY_SCHEMA
                or (document.get("repository"), document.get("revision")) != (pins["repository"], pins["revision"])):
            return {"error": "invalid survey output"}
        return document

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(rows)) as pool:
        return list(pool.map(one, range(len(rows))))


def inspect_sparks(rows, image_ids, caches, *, invoke=None):
    """Each Spark's nearest present serving image and its compile cache directories, all ranks at once.

    ``image_ids`` lists the lock's image and the images it derives from,
    nearest first (``install_space.lineage``); ``caches`` holds, per rank,
    the paths of the deployment's compile cache directories on that Spark.
    Returns one ``install_space.inspect_spark`` result per rank, or ``{"error":
    text}`` when SSH failed or returned anything else; the plan then reserves
    the whole image and the cache allowance on that Spark
    (``install_space.image_need`` and ``cache_need``).
    """
    invoke = invoke or discovery.ssh

    def one(rank):
        source = install_space.probe_source(image_ids, caches[rank])
        try:
            document = json.loads(invoke(rows[rank]["host"], list(install_space.PROBE_COMMAND), data=source,
                                         timeout=install_space.PROBE_TIMEOUT))
        except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
            return {"error": _error_text(error)}
        if not isinstance(document, dict) or not isinstance(document.get("caches", {}), dict):
            return {"error": "invalid inspection output"}
        return document

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(rows)) as pool:
        return list(pool.map(one, range(len(rows))))


def install_needs(lineage, found, policy):
    """``(images, caches)``: each rank's image and compile cache needs for ``checkpoint_plan.plan``.

    ``lineage`` is ``install_space.lineage`` of the image lock, ``found`` the
    ``inspect_sparks`` results and ``policy`` ``checkpoint_plan.storage_policy()``.
    """
    images = [install_space.image_need(lineage, item, policy["image_bytes"]) for item in found]
    caches = [install_space.cache_need({} if item.get("error") else item.get("caches") or {}, policy["cache_bytes"])
              for item in found]
    return images, caches


def cache_paths(rows, card, image_id):
    """The deployment's compile cache directories on each rank; empty where they cannot be named."""
    try:
        names = install_space.cache_names(card, image_id)
    except (OSError, ValueError, KeyError, TypeError):
        names = []
    return [[str(PurePosixPath(row["cache"]) / name) for name in names] if row.get("cache") else [] for row in rows]


def _device(path):
    """``st_dev`` of the filesystem that holds ``path`` or its nearest existing ancestor, or None."""
    path = Path(path)
    while not path.exists() and path != path.parent:
        path = path.parent
    try:
        return os.stat(path).st_dev
    except OSError:
        return None


def retained_deployments(state_root, candidate, rows):
    """The other deployments recorded on Node A, as the checkpoint plan and adoption use them.

    Returns ``(models, receipts)``. ``models`` maps each other deployment's
    directory name to the model path it uses on each Spark of ``rows``, or None
    where it has no rank on that Spark; the plan names the deployments whose
    receipts linking will refresh. ``receipts`` maps each rank of ``rows`` to
    ``{"path", "deployment"}``: the model receipt
    ``<workspace>/installer/model.json``, and the derived checkpoint's receipt
    ``<workspace>/installer/derived/model.json``, which records inodes it
    shares with its base, with the ID of every other deployment with a rank on
    that Spark. Adoption on that Spark refreshes the entries of
    those receipts that record an inode it links; it accepts only regular files
    inside a workspace whose owner record names that deployment. A lock without
    an ID is skipped, because its receipt cannot be bound to it.
    """
    models, receipts = {}, {rank: [] for rank in range(len(rows))}
    base = Path(state_root) / "deployments"
    candidate = Path(candidate).resolve()
    for directory in sorted(base.iterdir()) if base.is_dir() else ():
        if not directory.is_dir() or directory.resolve() == candidate:
            continue
        try:
            lock = installer.read(directory / "deployment.lock.json")
            by_host = {row["host"]: row["model"] for row in lock["site"]["ranks"]}
            installer_directory = PurePosixPath(lock["site"]["workspace"]) / "installer"
            receipt = {"path": str(installer_directory / "model.json"), "deployment": lock["id"]}
            derived = {"path": str(installer_directory / "derived" / "model.json"), "deployment": lock["id"]}
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if not isinstance(receipt["deployment"], str):
            continue
        paths = [by_host.get(row["host"]) for row in rows]
        if any(path is not None for path in paths):
            models[directory.name] = paths
            for rank, path in enumerate(paths):
                if path is not None:
                    receipts[rank] += [receipt, derived]
    return models, receipts


def _select_mesh(site, cluster, profile, hint, **options):
    """``native_mesh.select``; ``hint`` is appended to its refusals (why mesh services may not run)."""
    try:
        return native_mesh.select(site, cluster, profile, invoke=discovery.ssh, **options)
    except NeedsInput:
        raise
    except ValueError as error:
        if hint:
            raise ValueError(str(error) + hint) from error
        raise


def profile_arguments(card):
    """The serving arguments of the card's profile with the card's checkpoint settings."""
    from runtime.common import toolchain_profiles
    configuration = profiles.read_json(installer.ROOT / card["configuration"])
    if "checkpoints" in configuration:
        configuration = toolchain_profiles.checkpoint_settings(configuration, card["target_variant"])
    adapter = engine_adapter.detect_engine(configuration)
    return configuration.get(adapter.profile_args_key, configuration.get("vllm_args", []))


ENDPOINT_SETTINGS = ("api_port", "api_bind")


def endpoint_requested(args):
    """Whether the command line names the API endpoint: ``--api-port``, ``--api-bind`` or ``--api-address``."""
    return any(getattr(args, "serving_" + name, None) is not None for name in ENDPOINT_SETTINGS) \
        or getattr(args, "api_address", None) is not None


def ask_endpoint(args, cluster, placement, arguments):
    """Ask in a terminal where the model's API listens (``api_endpoint.ask``); the answers become serving settings.

    The chosen listen address and port are set on ``args`` as ``--api-bind``
    and ``--api-port`` would set them. Returns the API Spark's report, or None
    when it could not be read: the question is then not asked and the
    endpoint stays automatic.
    """
    port = serving_settings.profile_value(arguments, "api_port")
    if port is None:
        return None
    try:
        document = api_endpoint.inspect(cluster, placement)
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError):
        return None
    chosen = api_endpoint.ask(cluster, placement, document, port)
    for name, value in chosen.items():
        setattr(args, "serving_" + name, value)
    return document


def check_endpoint(args, cluster, placement, state_root, directory, requested, port, document=None):
    """Refuse an API listen address or port that the API Spark cannot serve (``api_endpoint.check``).

    The deployment itself, the slot's active deployment and the deployments of
    the conflicting slots, which the installation replaces or stops, may hold
    the port. ``document`` is the API Spark's report when the terminal
    question already read it.
    """
    if document is None:
        try:
            document = api_endpoint.inspect(cluster, placement)
        except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
            name = api_endpoint.spark_name(cluster, api_endpoint.api_rank(placement))
            raise NeedsInput(f"Could not read the addresses and listening ports of {name}, which serves the model's "
                             f"API: {_error_text(error)}. Nothing has been changed.", field="api_endpoint") from None
    allowed = [directory, rollout.active(state_root, placement), *placements.displaced(state_root, placement)]
    api_endpoint.check(cluster, placement, requested, document, port=port, allowed=[path for path in allowed if path],
                       created=not directory.exists(), allow_loopback=getattr(args, "allow_loopback_bind", False))


def derivation_section(card, rows, surveys, *, invoke=None):
    """The plan's derivation section when the card's checkpoint is derived, else None.

    Reads every Spark's derived directory and Node A's donor directory, for a
    checkpoint with a donor (``derivation.survey``); ``surveys`` give the
    Sparks' host names.
    """
    manifest = installer.derived_checkpoint.load(card)
    if manifest is None:
        return None
    donor_card = installer.derived_checkpoint.donor_card(card, manifest)
    donor = installer.checkpoint_pins(donor_card) if donor_card is not None else None
    probes = derivation.survey(manifest, rows, invoke=invoke or discovery.ssh)
    hostnames = {rank: survey["host"] for rank, survey in enumerate(surveys)
                 if isinstance(survey, dict) and survey.get("host")}
    return derivation.section(card["target_variant"], manifest, donor, rows, probes, hostnames)


def recorded_fabric(state_root, cluster):
    """The cluster's fabric document (``runtime/host/fabric.py``), or None when setup recorded none for it."""
    from runtime.host import fabric
    if not (Path(state_root) / "fabric.json").exists():
        return None
    document = fabric.read_document(state_root)
    if [row["node_id"] for row in document["positions"]] != [host["node_id"] for host in cluster["plan"]["spec"]["hosts"]]:
        return None
    return document


def transport_choice(args, cluster, state_root, image, placement, profile=None):
    """``{"section", "backend", "reason", "notes"}``: the transport this request runs on (``transport.choose``).

    ``section`` is the deployment lock's ``transport`` section of a SIRCL or
    nccl deployment, else None; it is made for the decode-context parallelism
    of ``profile`` (default ``args.profile``), whose sessions take their own
    measured tables. An explicit ``--transport sircl`` that cannot run here,
    and ``--nccl`` with the prepared or nccl transport, need input. So does a
    placement that only SIRCL runs (``placement.prepared_serves``) when the
    deployment would use the prepared transport, and a group or
    decode-context-parallel group that NCCL's cabling rule does not hold for
    when the deployment would use the nccl transport.
    """
    try:
        document = recorded_fabric(state_root, cluster)
    except (OSError, ValueError) as error:
        document, unreadable = None, str(error)
    else:
        unreadable = None
    requested_backend, requested_nccl = getattr(args, "transport", None), getattr(args, "nccl", None)
    ring_only = bool(getattr(args, "ring_only", False))
    try:
        backend, nccl, reason = transports.choose(image, document, backend=requested_backend, nccl=requested_nccl,
                                                  ring_only=ring_only)
        if unreadable and backend == "prepared" and not requested_backend:
            reason = f"the recorded fabric document cannot be read ({unreadable})"
        if backend == "prepared":
            layout = placements.layout_of(cluster)
            if not placements.prepared_serves(layout, placement):
                refusal = placements.prepared_refusal(layout, placement, getattr(args, "on", None),
                                                      None if requested_backend else reason)
                raise NeedsInput(f"{refusal}. Nothing has been changed.", field="placement")
            return {"section": None, "backend": backend, "reason": reason, "notes": [],
                    "explicit": requested_backend is not None}
        hosts = cluster["plan"]["spec"]["hosts"]
        positions = list(placement) if placement is not None else list(range(len(hosts)))
        if backend == transports.LIBSIRCL:
            from runtime.common import libsircl
            section = libsircl.section(image, document, positions, dcp=transports.profile_dcp(profile or args.profile),
                                       ring_only=ring_only)
            return {"section": section, "backend": backend, "reason": None, "notes": [], "explicit": True}
        if backend == "nccl":
            section = transports.nccl_section(image, document, positions,
                                              dcp=transports.profile_dcp(profile or args.profile))
            return {"section": section, "backend": backend, "reason": None, "notes": [],
                    "explicit": requested_backend is not None}
        from runtime.host import fabric_tune
        # A measured table binds Node A's GPU driver and kernel among the Sparks' (sparkring fabric tune).
        tuning, notes = transports.tuning_in_effect(state_root, document, image, host_root=fabric_tune.HOST_ROOT,
                                                    drivers={0: fabric_tune.local_facts()})
        section = transports.section(image, document, positions, nccl=nccl, tuning=tuning,
                                     dcp=transports.profile_dcp(profile or args.profile),
                                     host_root=fabric_tune.HOST_ROOT)
    except transports.TransportError as error:
        raise NeedsInput(f"{error}. Nothing has been changed.", field="transport") from None
    return {"section": section, "backend": backend, "reason": None, "notes": notes,
            "explicit": requested_backend is not None}


def transport_lines(lock, choice):
    """What the installation prints about the transport before it asks."""
    choice = choice or {}
    section = (lock or {}).get("transport") or (choice.get("section") if lock is None else None)
    if section:
        return transports.plan_lines(section, choice.get("notes") or ())
    return [transports.prepared_line(choice.get("reason"), choice.get("explicit"))]


def catalog_warnings(lock):
    """The enhancement catalog's check warnings for rank 0's rendered container (performance/enhancements.json
    ``checks``, read by scripts/check_enhancements.py), such as MXFP8 or NVFP4 dense linears without
    --linear-backend, which run on a slow default kernel. The plan prints them before anything starts; a lock
    that the Compose backend does not render has none."""
    if lock is None or lock.get("backend") != "compose":
        return []
    from scripts import check_enhancements
    rank0 = installer.specifications(lock, only_rank=0)[0]
    return check_enhancements.setting_warnings(rank0.environment, list(rank0.command))


def select_deployment(args, cluster, state_root, *, mesh_hint="", placement=None):
    """Choose the deployment for this request, survey every Spark and plan its checkpoint.

    Returns ``(directory, lock, plan)``, where ``plan`` is the
    ``sparkring-checkpoint-plan/v1`` document, which the caller prints; this
    function prints only the profile choices in a terminal and the line
    announcing the survey. The survey runs on every call, also for a
    deployment that already exists, which keeps each rank's mode as its lock
    records it. A new deployment uses the cluster's SparkRing checkpoint
    directory on every rank, except where a named path holds exactly the pinned
    files on another filesystem than that directory: such a copy is served in
    place and never written. Named paths are part of the deployment request;
    ``--ignore-local-copies`` is not. A new deployment whose plan has problems
    is not recorded and ``lock`` is None, so that repeating the command, for
    example after the operator completed a named copy, plans it again.

    ``mesh_hint`` is appended to a native-mesh refusal, for example when Sparks
    lack the ConnectX hairpin setting, so their mesh services cannot start.

    ``placement`` names the arc of the request (``resolve_placement``). Its
    Sparks are the deployment's ranks in arc order, and the placement, those
    Sparks and the API address of its first Spark enter the request. A group
    whose ranks reach each other through relays bootstraps over the Sparks'
    management addresses and refers to the fabric document
    (``relays.group_reference``), whose relay table the installation checks
    on every rank before the model starts.

    The transport (``transport_choice``) is part of the request when it is
    SIRCL: its NCCL mode, the fabric document's identity and the tuning
    table's digest. A request on the prepared transport keeps the identity it
    had before SIRCL existed. Returns ``(directory, lock, plan, transport
    choice)``.
    """
    count = len(placement) if placement is not None else len(cluster["plan"]["nodes"])
    interactive = not args.json and sys.stdin.isatty()
    profile = choose_profile(args.profile, count, interactive)
    try:
        image = image_lock.for_profile(profile, installer.read(args.image_lock) if args.image_lock else None)
    except ValueError as error:
        raise NeedsInput(f"{error}. Nothing has been changed.", field="image") from None
    view = image_lock.v2_view(image)
    # A switch the image cannot apply, such as --save-cpu without the shared-memory
    # reader window, is refused before anything is asked or surveyed.
    serving_settings.check_image(serving_settings.from_arguments(args), view["name"], installer_image.capabilities(view["name"]))
    choice = transport_choice(args, cluster, state_root, image, placement, profile)
    try:
        named = checkpoint_plan.named_paths(args.model_path, count)
    except ValueError as error:
        raise NeedsInput(str(error) + ". Nothing has been changed.", field="model_path") from None
    # Without --checkpoint, a profile's preferred checkpoint is installed on an
    # image whose vLLM reads it, and its default checkpoint on any other image.
    requested_checkpoint = (args.checkpoint if args.checkpoint is not None
                            else image_lock.preferred_checkpoint(image, profile))
    try:
        card = installer.setup.selection(profile, requested_checkpoint)
    except ValueError as error:
        raise NeedsInput(str(error) + ". Nothing has been changed.", field="checkpoint_name") from None
    # A checkpoint that only some vLLM builds read needs an image whose vLLM is one of them.
    unreadable = image_lock.checkpoint_problem(image, card)
    if unreadable:
        raise NeedsInput(f"{unreadable}. Nothing has been changed.", field="checkpoint_name")
    try:
        serving_settings.check_row_owned_prefill(serving_settings.from_arguments(args), (profile, card["target_variant"]),
                                                view, choice["section"])
        serving_settings.check_expert_parallel(serving_settings.from_arguments(args), (profile, card["target_variant"]),
                                              view, choice["section"])
    except ValueError as error:
        raise NeedsInput(str(error), field="serving") from None
    notice = image_lock.checkpoint_notice(image, profile, card,
                                          preferred=args.checkpoint is None and requested_checkpoint is not None)
    if notice:
        print("Note: " + notice)
    # A checkpoint is requested by its listed name: an alias requests the same
    # deployment as that name, and the profile's default the same as no flag on
    # an image that does not read its preferred checkpoint. On an image that
    # reads it, no flag selects the preferred checkpoint, so a request for the
    # default there keeps its name, and the commands that repeat the request
    # install the default again.
    checkpoint = (card["target_variant"] if requested_checkpoint is not None
                  and (card["target_variant"] != installer.setup.selection(profile)["target_variant"]
                       or image_lock.preferred_checkpoint(image, profile) is not None) else None)
    hosts = cluster["plan"]["spec"]["hosts"]
    api_address = cluster.get("api_address")
    if placement is not None and placement[0] != 0:
        api_address, _ = placements.api_address(cluster, placement)
    request = {"profile": profile, "image_runtime": image, "source": distribution.identity(installer.ROOT),
               "model_path": named or None, "cache_path": args.cache_path,
               "nodes": hosts if placement is None else [hosts[rank] for rank in placement], "api_address": api_address}
    if placement is not None:
        request["placement"] = list(placement)
    if checkpoint is not None:
        request["checkpoint"] = checkpoint
    if choice["section"] is not None and choice["section"].get("backend") == transports.LIBSIRCL:
        from runtime.common import libsircl
        request["transport"] = libsircl.request_identity(choice["section"])
    elif choice["section"] is not None:
        section = choice["section"]
        if section["backend"] == "nccl":
            request["transport"] = {"backend": "nccl", "fabric": section["fabric"]["id"],
                                    "settings": section["nccl"]["settings"]}
        else:
            request["transport"] = {"backend": "sircl", "nccl": section["nccl"], "fabric": section["fabric"]["id"],
                                    "tuning": section["tuning"]["sha256"]}
    # In a terminal without --yes, where the model's API listens is asked
    # unless the command line names the endpoint; the answers are serving
    # settings like --api-bind and --api-port.
    document = None
    if (interactive and not getattr(args, "yes", False) and not endpoint_requested(args)
            and installer.backend({"profile": profile}) == "compose"):
        document = ask_endpoint(args, cluster, placement, profile_arguments(card))
    # Serving settings are part of the request, so other settings install
    # another deployment; without any, the request is unchanged.
    explicit = serving_settings.from_arguments(args)
    requested = serving_settings.effective(profile, explicit, card["target_variant"])
    if requested:
        # A setting whose vLLM flag the profile does not set, or a value above
        # the selected checkpoint's limit, is refused before any Spark is surveyed.
        arguments = profile_arguments(card)
        serving_settings.apply(arguments, requested, model=(profile, card["target_variant"]))
        request["serving"] = requested
    instance = "i" + hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:12]
    directory = state_root / "deployments" / (profile + "-" + instance)
    if set(ENDPOINT_SETTINGS) & set(requested):
        # So is an API listen address or port that the API Spark cannot serve.
        check_endpoint(args, cluster, placement, state_root, directory, requested,
                       requested.get("api_port") or serving_settings.profile_value(arguments, "api_port"), document)
    pins = installer.checkpoint_pins(card)
    owned = installer.checkpoint_directory(cluster, card)
    locked = directory.exists()
    if locked:
        lock = installer.load(directory)
        rows = lock["site"]["ranks"]
        selection = lock["selection"]
        image_id = selection["image_id"]
        held_lock = lock.get("image_runtime") or {"name": selection["release"], "image_id": image_id}
    else:
        reference = None
        if choice["section"] is not None and placements.relayed(placements.layout_of(cluster), placement):
            from runtime.host import relays
            try:
                reference = relays.group_reference(state_root, cluster)
            except ValueError as error:
                raise NeedsInput(f"{error}. Nothing has been changed.", field="fabric") from None
        site = controller.model_site(cluster, profile, instance, placement, fabric=reference)
        for row in site["hosts"]:
            row["model"] = owned
            # One compile/tuning cache per cluster. Containers use a subdirectory
            # keyed by model family, image and checkpoint revision, so repeated or
            # alternating installs reuse earlier kernel tuning.
            row["cache"] = args.cache_path or "/srv/sparkring/" + cluster["name"] + "/cache"
        rows = [{"rank": rank, "host": row["host"], "model": owned, "cache": row["cache"],
                 "reuse_verified_model": False} for rank, row in enumerate(site["hosts"])]
        selection, held_lock, image_id = card, view, image["image_id"]
    operator = os.environ.get("SUDO_USER") or "root"
    print(checkpoint_plan.announce(pins, len(rows)))
    lineage = install_space.lineage(held_lock)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        found = pool.submit(inspect_sparks, rows, [entry["image_id"] for entry in lineage],
                            cache_paths(rows, selection, image_id))
        surveys = survey_cluster(rows, pins, named=named, ignore_local=args.ignore_local_copies,
                                 operator=operator, owned=owned)
        found = found.result()
    images, caches = install_needs(lineage, found, checkpoint_plan.storage_policy())
    retained, _ = retained_deployments(state_root, directory, rows)
    plan = checkpoint_plan.plan(pins, surveys, rows, named=named, ignore_local=args.ignore_local_copies,
                                operator=operator, images=images, caches=caches, relay_device=_device(directory),
                                retained=retained, locked=locked,
                                request={"profile": profile, "checkpoint": checkpoint, "cache_path": args.cache_path,
                                         "api_address": getattr(args, "api_address", None),
                                         "image_lock": str(args.image_lock) if args.image_lock else None,
                                         **({"placement": list(placement)} if placement is not None else {}),
                                         # Repeat operator choices without pinning inherited profile defaults.
                                         **({"serving": explicit} if explicit else {}),
                                         "serving_text": getattr(args, "serving_text", {}),
                                         "transport": getattr(args, "transport", None),
                                         "nccl": getattr(args, "nccl", None)},
                                derivation=derivation_section(selection, rows, surveys),
                                layout=spread.deployment_layout(placements.layout_of(cluster),
                                                                placement if placement is not None else rows),
                                line=placements.group(placements.layout_of(cluster), placement)["shape"] == "path")
    if not locked:
        if plan["problems"]:
            return directory, None, plan, choice
        for row, entry in zip(site["hosts"], plan["nodes"], strict=True):
            if entry["mode"] == "in-place":
                row.update(model=entry["path"], reuse_verified_model=True)
        # A relayed SIRCL group refers to the fabric document instead of a mesh.
        if reference is None and profile in installer.compose.TP4_PROFILES:
            site = _select_mesh(site, cluster, profile, mesh_hint)
        elif reference is None and installer.backend({"profile": profile}) == "glm-managed":
            site = _select_mesh(site, cluster, profile, mesh_hint, existing_only=True)
        try:
            lock = installer.init(directory, profile, site, variant=checkpoint, image_runtime=view, settings=requested,
                                  transport=choice["section"])
        except transports.TransportError as error:
            raise NeedsInput(f"{error}. Nothing has been changed.", field="transport") from None
    return directory, lock, plan, choice


def reach_problem(document, transport):
    """``needs_input`` naming the first Spark in bootstrap order that does not answer over ``transport``, or None."""
    def alive(position):
        try:
            return subprocess.run(transport.command(position, ["true"]), capture_output=True,
                                  timeout=30).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False
    return spread.first_unreached(document, alive)


def saved_plan(directory):
    """The checkpoint plan saved with the deployment, or None."""
    try:
        value = installer.read(Path(directory) / PLAN_FILE)
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) and value.get("schema") == checkpoint_plan.SCHEMA else None


def save_plan(directory, plan):
    node.save(directory, PLAN_FILE, plan, mode=0o600)


def save_refused(directory, plan):
    """Keep a plan that the reviewed plan's bound refused, beside the reviewed plan, which stays the bound."""
    node.save(directory, REFUSED_FILE, plan, mode=0o600)


def forget_refused(directory):
    try:
        (Path(directory) / REFUSED_FILE).unlink()
    except FileNotFoundError:
        pass


def bounded(fresh, reviewed):
    """The fresh plan, bounded by the downloads and per-Spark writes of the reviewed plan.

    Adoption follows the fresh plan, whose sources and file identities are the
    ones just surveyed. The guard that stops unplanned downloads and writes
    compares with the reviewed plan's ``hub_files`` and each Spark's
    ``write_bytes``; ``envelope`` has confirmed that the fresh plan stays within
    them.
    """
    result = copy.deepcopy(fresh)
    result.update(hub_files=list(reviewed["hub_files"]), hub_bytes=reviewed["hub_bytes"])
    for mine, theirs in zip(result["nodes"], reviewed["nodes"], strict=True):
        mine["write_bytes"] = theirs["write_bytes"]
    if fresh.get("derivation") and reviewed.get("derivation"):
        result["derivation"] = derivation.bounded(fresh["derivation"], reviewed["derivation"])
    return result


def approve(fresh, reviewed, *, command_line, setup_only, interactive, request, question="Apply this installation?",
            default=True, refusal=None):
    """Approve the checkpoint plan printed in this run; returns ``(approved plan, approval)``.

    ``approval`` is ``command-line`` for a ``--yes`` typed in this run,
    ``reviewed-plan`` when such a run stays within the reviewed plan
    (``reviewed``: saved by ``--plan`` or approved at a terminal), ``setup``
    when setup's approval of a first installation covers it, and ``prompt`` for
    a confirmation in a terminal.
    Setup's approval does not cover a plan with attention items (a download
    larger than 1 GiB, or a Spark whose search failed or stopped at its limit);
    that plan gets its own prompt, which Enter cancels. ``NeedsInput`` is
    raised when nothing approves the plan. Messages suggest the plan's
    ``command``, which repeats the deployment request.
    ``question`` and ``default`` are the terminal prompt of an installation
    that setup did not approve, and ``refusal`` replaces the message raised
    without a terminal, for example when the installation also applies the
    ConnectX hairpin setting.
    """
    command = fresh.get("command") or checkpoint_plan.COMMAND
    if command_line and reviewed is not None:
        items = checkpoint_plan.envelope(reviewed, fresh)
        if items:
            raise NeedsInput(checkpoint_plan.envelope_message(items, command), field="checkpoint",
                             details={"differences": items})
        return bounded(fresh, reviewed), "reviewed-plan"
    if command_line:
        return fresh, "command-line"
    if setup_only:
        items = checkpoint_plan.attention(fresh)
        if not items:
            return fresh, "setup"
        if not interactive:
            raise NeedsInput(checkpoint_plan.attention_message(items, command), field="checkpoint",
                             details={"attention": items})
        try:
            controller.confirm("Proceed with this checkpoint plan?")
        except ValueError:
            raise ValueError(f"Cancelled before any checkpoint or model change; setup is complete. Repeat {command} to "
                             "review the checkpoint plan again.") from None
        return fresh, "prompt"
    if not interactive:
        raise NeedsInput(refusal or f"Approve this installation with {command} --yes, or review its plan first with "
                         f"{command} --plan. Nothing has been changed.", field="approval", details=request)
    controller.confirm(question, default=default)
    return fresh, "prompt"


def check_workloads(directory, previous, *, stop=None, others=()):
    """Reject unrelated GPU work before any planned service interruption.

    ``stop(host, names)`` approves stopping unrelated GPU containers; they are
    stopped, never removed. GPU processes outside containers always need input.
    The candidate's, the previous deployment's and the ``others`` deployments'
    containers are expected: ``others`` are the conflicting slots' models the
    switch stops. Each is checked against its own rank on that Spark.
    """
    from scripts.installer_runner import PROBE, check_facts, check_workloads, ssh
    lock = installer.load(directory)
    allowed = installer.read(previous / "deployment.lock.json") if previous else lock
    permitted = [allowed, lock, *(installer.read(Path(path) / "deployment.lock.json") for path in others)]
    managed = bool(previous and (previous / "managed/runtime/prepared.json").exists())
    for row in lock["site"]["ranks"]:
        for attempt in (0, 1):
            facts = json.loads(ssh(row["host"], ["python3", "-I", "-B", "-c", PROBE], timeout=120))
            check_facts(facts, row)
            if any(_permits(check_workloads, facts, item, rank, managed) for item, rank in _ranks_on(permitted, row)):
                break
            names = [entry["name"] for entry in facts["gpu_containers"]
                     if entry["labels"].get("io.sparkring.deployment") not in {item["id"] for item in permitted}]
            if attempt or stop is None or not names:
                raise NeedsInput("An unrelated GPU workload is running. Stop it, or repeat with --stop-workloads to stop "
                                 "(not remove) the listed containers.", field="workload",
                                 details={"rank": row["rank"], "host": row["host"], "containers": names})
            stop(row["host"], names)
            for name in names:
                ssh(row["host"], ["docker", "stop", "--time", "60", name], timeout=180)


def _ranks_on(locks, row):
    """``(lock, rank)`` of each deployment lock with a rank on ``row``'s Spark."""
    for lock in locks:
        for other in lock["site"]["ranks"]:
            if other["host"] == row["host"]:
                yield lock, other["rank"]


def _permits(check, facts, permitted, rank, managed):
    try:
        check(facts, permitted, rank, managed_prepared=managed)
        return True
    except ValueError:
        return False


# Prints "true" while the named container runs, and nothing when it is stopped or absent.
CONTAINER_RUNNING = "docker --context default inspect --format '{{{{.State.Running}}}}' {name} 2>/dev/null || true"


def settle_memory(directory, *, run=None, say=print):
    """Drop the page cache on every Spark of the deployment in ``directory`` and wait for settled memory before
    its engine starts (``runtime.host.memory_settle``), dispatched through ``EngineAdapter.memory_settle_contract``.

    vLLM enforces ``--gpu-memory-utilization`` plus SparkCache pinned bytes; SGLang enforces
    ``--mem-fraction-static``; generic containers settle or skip cleanly without requiring vLLM flags.
    A Spark where this deployment's own rank container already runs is left out: its model holds that memory,
    and the start keeps the running container (an installation repeated while it serves). When the model runs
    on every Spark of the deployment, nothing is settled and nothing is refused."""
    lock = installer.load(directory)
    contract, utilization, pinned = None, None, 0
    if lock.get("backend") == "compose":
        spec = installer.specifications(lock, only_rank=0)[0]
        adapter = engine_adapter.detect_engine(lock if ("engine" in lock or "stock" in lock) else list(spec.command))
        contract = adapter.memory_settle_contract(spec.command, environment=getattr(spec, "environment", None))
        utilization = contract.requested_utilization
        pinned = contract.pinned_bytes
    if run is None:
        from scripts.installer_runner import ssh

        def run(host, argv):
            return ssh(host, argv, timeout=300)
    hosts = [row["host"] for row in lock["site"]["ranks"]
             if run(row["host"], ["sh", "-c", CONTAINER_RUNNING.format(
                 name=shlex.quote(installer.container_name(lock, row["rank"])))]).strip() != "true"]
    if not hosts:
        say("Memory settle skipped: this deployment's model already runs on every Spark.")
        return []
    return memory_settle.settle(hosts, utilization, run=run, pinned_bytes=pinned, say=say, contract=contract)


def check_managed_namespace(lock):
    if lock["backend"] != "glm-managed":
        return
    from runtime.host.managed_slot import inspect_slot
    for row in lock["site"]["ranks"]:
        code = inspect.getsource(inspect_slot) + "\nimport json\nprint(json.dumps(inspect_slot(" + repr(lock["site"]["name"]) + "," + repr(lock["selection"]["image_id"]) + "," + str(row["rank"]) + ")))\n"
        observed = json.loads(discovery.ssh(row["host"], ["sudo", "-n", "python3", "-I", "-c", code]))
        if not observed["available"]:
            raise NeedsInput("GLM's managed-service paths belong to another deployment. A reviewed mesh migration or existing-mesh adapter is required; the current model and fabric have not been changed.",
                             field="fabric", details={"rank": row["rank"], "occupied": observed["occupied"]})


def serving(directory, *, runner=None):
    """Whether the deployment in ``directory`` runs on every rank and passes each rank's fabric check.

    Four Sparks and a SIRCL group whose ranks reach each other through relays
    pass the ring check (the mesh, or the fabric's relay table at each rank's
    position); a pair checks RoCE GID index 3 instead. Read-only; a check that
    cannot run counts as not serving. An installation of the active deployment
    stops it on every Spark first when it does not serve: after one Spark
    restarted, the others keep a model that waits for it and that holds the
    RoCE GID entries which the installation then re-adds. Managed GLM
    deployments keep their own lifecycle and count as serving.
    """
    if runner is None:
        from scripts.installer_runner import Runner
        runner = Runner(directory)
    lock = runner.lock
    if lock["backend"] == "glm-managed":
        return True
    ranks = lock["site"]["ranks"]
    checks = {2: "gid-check", 4: "ring-check"} if lock["backend"] == "compose" else {}
    if lock["backend"] == "compose" and transports.session_backend(lock) and all("fabric" in row for row in ranks):
        checks[len(ranks)] = "ring-check"
    operations = ["running"] + ([checks[len(ranks)]] if len(ranks) in checks else [])
    for row in ranks:
        for operation in operations:
            try:
                runner.remote(row["rank"], operation)
            except (RuntimeError, ValueError, OSError, subprocess.SubprocessError):
                return False
    return True


def hairpin_step(cluster, assets, state_root, record, *, restart_approved=True):
    """Apply the ConnectX hairpin setting on the approved ring, then verify the whole network.

    Returns the cluster with the resulting plan; ``record`` receives the
    receipt. Runs before the model transaction, so a refusal or failure
    creates no transaction record. ``restart_approved`` is False when the
    approval text named no driver restart. Mesh units that the start check
    refused are not started here: the model installation that follows owns
    the mesh.
    """
    directory = state_root / "hairpin" / str(time.time_ns())
    try:
        plan = hairpin_ring.ensure(cluster["plan"], approved=True, restart_approved=restart_approved,
                                   inspect=controller.collect, rebuild=lambda found: rebuild(cluster, found),
                                   update_workers=assets.sync_packages, directory=directory, record=record)
    except NeedsInput as error:
        if record.get("path"):
            error.details = {**error.details, "receipt": record["path"]}
        raise
    deploy_network.verify_network(plan["spec"], plan["inventory"]["hosts"], stale_gids=True)
    return {**cluster, "plan": plan}


def download_limit(args):
    """Bytes per second for checkpoint downloads: ``--download-limit``, else the ``--env`` file's value; None for none.

    The ``--env`` file's ``SPARKRING_DOWNLOAD_LIMIT`` is read on every run
    that names the file, unlike its setup keys.
    """
    text = getattr(args, "download_limit", None)
    try:
        if text is None and getattr(args, "env", None):
            text = settings.load(args.env)["SPARKRING_DOWNLOAD_LIMIT"]
        return settings.download_limit(text or "none")
    except (OSError, ValueError) as error:
        raise NeedsInput(f"{error}. Nothing has been changed.", field="download_limit") from None


def retain_preference(args):
    """The ``--env`` file's ``SPARKRING_RETAIN_DEPLOYMENTS``, or None when the run names no file or the file does not set it.

    Automatic release (``runtime/host/retention.py``) saves the value after a
    successful installation, so later installations and ``sparkring up`` keep it.
    """
    if not getattr(args, "env", None):
        return None
    try:
        text = settings.load(args.env)["SPARKRING_RETAIN_DEPLOYMENTS"]
        if text:
            settings.retain_deployments(text)
    except (OSError, ValueError) as error:
        raise NeedsInput(f"{error}. Nothing has been changed.", field="retain_deployments") from None
    return text or None


DASHBOARD = "/v1/sparkring/status/view"
# The summary card's Recovery line for each value of the result's "recovery";
# the card is terminal text, so its commands carry the highlight marks.
RECOVERY_TEXT = {"on": "restarts the model if a Spark stops serving; turn off: "
                       + colour.cmd("sudo sparkring recover off"),
                 "off": "off → " + colour.cmd("sudo sparkring recover on"),
                 "unsupported": "not available for this model's backend; restart it by hand",
                 "unrecorded": "not set up (see the warning above); " + colour.cmd("sudo sparkring recover on")
                               + " retries"}
STOP_COMMAND = "sudo sparkring down --execute"
# The longest label, "Ring dashboard:", and two spaces.
CARD_LABEL_WIDTH = 17
REMOVE_COMMAND = "sudo apt remove sparkring"


def switch_back_command(previous):
    """The command that reinstalls the deployment in ``previous``, or None when it cannot be read.

    A profile that the catalog replaced (``profiles.REPLACED``) is named by its
    replacement, because the installer refuses the replaced ID.
    """
    if not previous:
        return None
    plan = saved_plan(previous)
    if plan and plan.get("command"):
        command = plan["command"]
    else:
        try:
            lock = installer.read(Path(previous) / "deployment.lock.json")
            profile = lock["selection"]["profile"]
        except (OSError, ValueError, KeyError, TypeError):
            return None
        # The lock's serving settings are part of the deployment, so the
        # command repeats them; without them it would install the profile's values.
        command = checkpoint_plan.install_command({"profile": profile, "serving": lock.get("serving") or {}})
    for old, new in profiles.REPLACED.items():
        command = command.replace(f"--profile {old}", f"--profile {new}")
    return command


def summary(lock, connection, previous, *, displaced=()):
    """The additive result fields that tell the operator how to use and leave the model.

    ``connection`` holds ``api_url`` and ``model`` (``installer.connection``);
    ``previous`` is the deployment directory the installation replaced, or None;
    ``displaced`` lists the models of other ring slots it stopped.

    ``dashboard_url`` is the model's runtime-status page, served by vLLM on
    the model's API port; it is null for a model whose image has no status
    page. The SparkRing dashboard on Node A (``sparkring_dashboard_url``)
    is added by ``execute``, because it depends on the host's service.
    ``commands.start_again`` repeats the installation's saved checkpoint
    command, including its settings. ``commands.switch_back`` is null when
    no other model ran before; after a
    switch that stopped several models it names each command, joined by
    `` ; ``. A model on a ring half stops with ``--on`` naming its half.
    """
    base = connection["api_url"].removesuffix("/v1")
    body = json.dumps({"model": connection["model"], "messages": [{"role": "user", "content": "Hello"}]})
    backs = [command for command in [switch_back_command(previous), *map(switch_back_command, displaced)] if command]
    placement = placements.from_lock(lock)
    stop = STOP_COMMAND if placement is None else STOP_COMMAND.replace(" --execute", f" {placements.flag(placement)} --execute")
    selected = lock.get("selection") or {}
    state = thinking.deployment_default(
        thinking.of(selected.get("profile"), selected.get("target_variant")), lock.get("serving"))
    return {"thinking": state, "dashboard_url": base + DASHBOARD if "image_runtime" in lock else None,
            "example_request": (f"curl {connection['api_url']}/chat/completions "
                                f"-H 'Content-Type: application/json' -d '{body}'"),
            "commands": {"switch_back": " ; ".join(backs) or None,
                         "start_again": (connection.get("checkpoint") or {}).get("command"), "stop": stop,
                         "remove": REMOVE_COMMAND}}


RESULT_FILE = "install-result.json"


def transport_summary(lock, choice):
    """The result's ``transport`` field before the model starts: backend, NCCL mode and what is expected."""
    value = (lock or {}).get("transport")
    if not value:
        choice = choice or {}
        return {"backend": "prepared", "reason": choice.get("reason")}
    if value.get("backend") == transports.LIBSIRCL:
        from runtime.common import libsircl
        return libsircl.summary(value)
    if value["backend"] == "nccl":
        return {"backend": "nccl", "group": value["group"]["name"], "positions": value["group"]["positions"],
                "fabric": value["fabric"]["id"], "settings": value["nccl"]["settings"],
                "expected": transports.NCCL_EXPECTED}
    from runtime.host import transport_receipts
    return {"backend": "sircl", "nccl": value["nccl"], "group": value["group"]["name"],
            "positions": value["group"]["positions"], "fabric": value["fabric"]["id"],
            "tuning": {"source": value["tuning"]["source"], "row": value["tuning"]["row"],
                       "row_source": value["tuning"]["row_source"], "sha256": value["tuning"]["sha256"]},
            "expected": transport_receipts.expectation(value)}


def check_transport(directory, *, cache):
    """The recorded receipt verdict of a SIRCL deployment (``sparkring-transport-verdict/v1``), from its own source.

    A check that cannot run gives ``verdict: unknown`` with the reason; it
    never fails the installation.
    """
    try:
        verdict = retained_source.apply(directory, "transport", cache=cache)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        return {"verdict": "unknown", "problems": [_error_text(error)]}
    if not isinstance(verdict, dict) or "verdict" not in verdict:
        return {"verdict": "unknown", "problems": ["the receipt check returned no verdict"]}
    return {key: verdict[key] for key in ("verdict", "nccl_observed", "expected", "problems", "receipts", "groups",
                                          "checked_at") if key in verdict}


def start_check_result(directory):
    """The start checks (``runtime.host.start_checks``) that rank 0's smoke action recorded, or None.

    Only a profile that lists ``start_checks`` records them; the receipt of
    the deployment's last operation holds the smoke action's output.
    """
    try:
        state = installer.read(Path(directory) / "state.json")
        receipt = installer.read(Path(directory) / state["receipt"])
        for key, action in receipt["actions"].items():
            if key.startswith("smoke:"):
                value = json.loads(action["result"]["stdout"]).get("start_checks")
                return value if isinstance(value, dict) else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return None


def save_result(directory, result):
    """Keep the installation's result in its deployment directory, for ``sparkring check --report``."""
    try:
        node.save(directory, RESULT_FILE, result, mode=0o600)
    except (OSError, ValueError, TypeError):
        pass


def transport_card_line(result):
    """The summary card's Transport line from the result's ``transport`` field."""
    value = result.get("transport") or {}
    if value.get("backend") == transports.LIBSIRCL:
        from runtime.common import libsircl
        return libsircl.card_text(value)
    if value.get("backend") in ("sircl", "nccl") and value.get("verdict") not in ("unknown", "differs"):
        return value["backend"].upper()
    if value.get("backend") != "sircl":
        from runtime.common import transport_names
        return transport_names.PREPARED_NAME if value else None
    from runtime.host import transport_receipts
    line = transport_receipts.text({"verdict": value["verdict"], "nccl": value.get("nccl"),
                                    "nccl_observed": value.get("nccl_observed"), "problems": value.get("problems") or
                                    ["no detail"], "receipts": value.get("receipts")})
    return line.removeprefix("Transport: ").replace("Transport check failed", "check failed", 1)


def model_ready_line(result):
    """The ``Model ready:`` line with model name, sparks and elapsed time.

    Returns a line like: "DeepSeek-V4.1-Flash-TP4 on Sparks 0-3 (spark-edfd, spark-ebb8, ...) · 6 min"
    or None when required fields are missing.
    """
    model = result.get("model")
    group = result.get("group") or {}
    elapsed = result.get("elapsed_seconds")

    if not model:
        return None

    parts = [model]

    positions = group.get("positions")
    if positions:
        consecutive = positions == list(range(positions[0], positions[-1] + 1))
        spark_range = (f"{positions[0]}-{positions[-1]}" if consecutive and len(positions) > 1
                       else ", ".join(map(str, positions)))
        names = group.get("hostnames") or []
        hosts = f" ({', '.join(names)})" if len(names) == len(positions) and all(names) else ""
        parts.append(f"on Sparks {spark_range}{hosts}")

    # Add elapsed time if available
    if elapsed and elapsed > 0:
        minutes = int(elapsed // 60)
        if minutes > 0:
            parts.append(f"· {minutes} min")
        else:
            seconds = int(elapsed)
            if seconds > 0:
                parts.append(f"· {seconds} s")

    return " ".join(parts)


def summary_lines(result):
    """The card printed after ``Model ready:``; empty when the result lacks the summary fields.

    The commands in it are highlighted on a terminal; the result document that carries
    the same commands and the installation log stay plain.
    """
    if "example_request" not in result:
        return []
    commands = result.get("commands") or {}
    profile = result.get("profile")
    transport = transport_card_line(result)
    profile_text = " · ".join(str(part) for part in
                              (profile, f"TP{result['nodes']}" if result.get("nodes") else None, transport) if part)
    api = result.get("api_url")
    if api and result.get("model"):
        api += f'   (model "{result["model"]}")'
    ring_dashboard = result.get("sparkring_dashboard_url")
    if ring_dashboard and result.get("ring_name"):
        ring_dashboard = result["ring_name"] + " · " + ring_dashboard
    rows = [("Profile", profile_text),
            ("Capacity", _capacity_text(result)),
            ("API", api),
            ("Model status", result.get("dashboard_url")),
            ("Ring dashboard", ring_dashboard),
            ("Thinking", thinking.deployment_text(result["thinking"]) if result.get("thinking") else None)]
    lines = [f"  {name + ':':<{CARD_LABEL_WIDTH}}{value}" for name, value in rows if value]

    # Test it section with curl on its own line
    lines.append("")
    lines.append("  Test it:")
    lines.append("    " + colour.cmd(result["example_request"]))

    # Single-line commands
    recovery_text = RECOVERY_TEXT.get(result.get("recovery"))
    stop = commands.get("stop", "")
    if recovery_text and "--on " in stop:
        arc = stop.split("--on ", 1)[1].split()[0]
        for action in ("on", "off"):
            recovery_text = recovery_text.replace("sparkring recover " + action,
                                                  "sparkring recover " + action + " --on " + arc)
    inline_commands = [("Watch logs", colour.cmd("sudo sparkring logs --follow")),
                       ("Stop", colour.cmd(commands["stop"]) if commands.get("stop") else None),
                       ("Start again", colour.cmd(commands["start_again"]) if commands.get("start_again") else None),
                       ("Recovery", recovery_text)]
    for name, value in inline_commands:
        if value:
            lines.append(f"  {name + ':':<{CARD_LABEL_WIDTH}}{value}")

    # Uninstall section
    if commands.get("remove"):
        stop_cmd = commands.get("stop", "sudo sparkring down --execute")
        uninstall_text = f"{colour.cmd(stop_cmd)}, then {colour.cmd(commands['remove'])} on each Spark"
        lines.append(f"  {'Uninstall:':<{CARD_LABEL_WIDTH}}{uninstall_text}")

    if isinstance(result.get("start_checks"), dict) and result["start_checks"].get("checks"):
        from runtime.host import start_checks
        lines.append("")
        lines += ["  Start checks:"] + ["    " + line for line in start_checks.text(result["start_checks"])]
    return lines


@contextlib.contextmanager
def operation_scope(args, state_root):
    from runtime.host import activity, slices
    selected = (resolve_placement(args, installer.read(state_root / "cluster.json"), state_root)
                if (state_root / "cluster.json").exists() else None)
    args.activity = activity.assess(state_root, slices.affected(state_root, selected))
    activity.confirm(args.activity, yes=args.yes, plan=args.plan, interactive=not args.json and sys.stdin.isatty(),
                     override_hold=getattr(args, "override_hold", False))
    with slices.hold(state_root, selected, "install " + (args.profile or "profile"), expand=True) as owner:
        activity.require_review(state_root, selected, getattr(args, "review", None))
        args.locked_placement = selected
        progress.bind_slice(selected)
        yield owner


def _capacity_text(result):
    """The Capacity line from model capacity fields, or None when unknown."""
    capacity = result.get("capacity") or {}
    context = capacity.get("context_length")
    kv_tokens = capacity.get("kv_tokens")
    max_requests = capacity.get("max_requests")
    parts = []
    if context is not None:
        parts.append(f"{context:,} context")
    if kv_tokens is not None:
        if kv_tokens >= 1_000_000:
            digits = 1 if kv_tokens < 10_000_000 else 0
            parts.append(f"{kv_tokens / 1_000_000:.{digits}f}M KV tokens")
        else:
            parts.append(f"{kv_tokens:,} KV tokens")
    if max_requests is not None:
        parts.append(f"up to {max_requests} requests")
    return " · ".join(parts) if parts else None


def execute(args):
    started = time.monotonic()
    state_root = controller.STATE
    require_head()
    limit = download_limit(args)
    retain = retain_preference(args)
    interactive = not args.json and sys.stdin.isatty()
    if args.allow_driver_reload:
        print("--allow-driver-reload: " + controller.ALLOW_DRIVER_RELOAD)
    # Checked before setup changes anything; the node numbers are checked
    # against the cluster once it is known.
    try:
        checkpoint_plan.named_paths(args.model_path)
    except ValueError as error:
        raise NeedsInput(str(error) + ". Nothing has been changed.", field="model_path") from None
    if getattr(args, "api_address", None) is not None:
        try:
            args.api_address = api_endpoint.shown_address(args.api_address)
        except ValueError as error:
            raise NeedsInput(f"{error}. Nothing has been changed.", field="api_address") from None
    command_line = args.yes
    with operation_scope(args, state_root) as operation:
        ring_scope = operation["positions"] is None
        if not (state_root / "cluster.json").exists():
            if args.plan:
                raise NeedsInput("Run sparkring setup --plan to discover this unconfigured cluster.", field="setup")
            from runtime.host import single_uplink
            options = ((["--env", str(args.env)] if args.env else []) + (["--yes"] if args.yes else [])
                       + (["--stop-workloads"] if args.stop_workloads else [])
                       + (["--display-name", args.display_name] if getattr(args, "display_name", None) is not None else []))
            follow = "then install " + (args.profile or "the model profile you choose") + " and start it"
            if not args.yes and not interactive:
                raise NeedsInput("First installation requires setup approval. Review sparkring setup --plan, then use --yes.",
                                 field="approval", details={"scope": single_uplink.scope(options, follow=follow)})
            if single_uplink.main(options, follow=follow):
                raise ValueError("Cluster setup did not complete")
            # The setup approval listed this installation as its final step.
            # It did not show the checkpoint plan, which approve() checks.
            args.yes = True
        setup_only = args.yes and not command_line
        cluster = installer.read(state_root / "cluster.json")
        display_name = getattr(args, "display_name", None)
        shown_name = display_name or controller.ring_name.effective(state_root, cluster)
        print("Ring name: " + shown_name)
        check_access(cluster)
        cluster = refresh_cluster(cluster)
        if args.plan:
            cluster = planned_head(cluster)
        placement = resolve_placement(args, cluster, state_root)
        if not ring_scope and placement != args.locked_placement:
            raise NeedsInput("The selected Sparks changed during admission; repeat with an explicit --on.", field="placement")
        progress.bind_slice(placement)
        layout = placements.layout_of(cluster)
        size = layout["size"]
        # A model on an arc applies no ConnectX hairpin setting: a driver
        # restart would interrupt the models on the arcs beside it. A group of
        # two forwards no traffic; a larger arc needs the setting in effect on
        # the Sparks that relay its lanes (hairpin_problem).
        hairpin = hairpin_ring.requirement(cluster["plan"]) if placement is None else []
        if placement is not None:
            problem = hairpin_problem(cluster, layout, placement)
            if problem:
                raise NeedsInput(problem, field="hairpin")
        needs_hairpin = hairpin_ring.required(hairpin)
        # Printed before the deployment is selected, so that a native-mesh
        # refusal caused by Sparks without the setting follows its listing.
        for line in hairpin_ring.consent_lines(cluster["plan"], hairpin):
            print(line)
        mesh_hint = hairpin_ring.mesh_hint(hairpin)
        pending = placements.unfinished_switches(state_root, placement)
        if pending:
            # Its candidate may run on Sparks this switch uses; that switch finishes first.
            slot, unfinished = pending[0]
            raise NeedsInput(f"A model switch on {placements.text(slot, size)} to {Path(unfinished['candidate']).name} "
                             f"stopped while {unfinished['state']}. Install that model again to finish it, then repeat "
                             "this installation. Nothing has been changed.", field="transaction")
        directory, lock, checkpoint, choice = select_deployment(args, cluster, state_root, mesh_hint=mesh_hint,
                                                                placement=placement)
        if lock is not None:
            check_managed_namespace(lock)
        previous = rollout.active(state_root, placement)
        replaces = str(previous) if previous and previous != directory else None
        displaced = [path for path in placements.displaced(state_root, placement) if path != directory]
        stops = ([previous] if replaces and not placements.stopped(previous) else []) + displaced
        group = placements.group(layout, placement)
        if placement is None:
            print(f"Install {checkpoint['profile']} on {len(checkpoint['nodes'])} Sparks.")
        else:
            names = [cluster["plan"]["nodes"][rank].get("hostname") for rank in placement]
            nodes = (" and ".join(f"Node {rank}" for rank in range(len(placement))) if len(placement) == 2 else
                     f"Node 0 to Node {len(placement) - 1}")
            print(f"Install {checkpoint['profile']} on {placements.text(placement)}"
                  + (f" ({', '.join(names)})." if all(names) else ".")
                  + f" The checkpoint plan and the model steps call them {nodes}.")
            if len(placement) > 2:
                print(f"Placement: {group['name']} at positions {', '.join(map(str, placement))}; "
                      f"its API is on Spark {placement[0]}.")
            _, note = placements.api_address(cluster, placement)
            if note:
                print("Note: " + note)
        for line in stop_lines(stops, size):
            print(line)
        for line in transport_lines(lock, choice):
            print(line)
        for line in catalog_warnings(lock):
            print("Warning: " + line)
        print("Update workers and prepare assets; then " + ("replace the current model." if replaces or displaced
                                                            else "start the selected model."))
        if lock is not None:
            cache_size = sparkcache.deployment_budget(lock)
            if cache_size is not None:
                print(sparkcache.status_line(cache_size))
            for line in sparkcache.option_lines(sparkcache.deployment_options(lock)):
                print(line)
            print("Thinking: " + thinking.deployment_text(thinking.deployment_default(
                thinking.of(lock["selection"]["profile"], lock["selection"]["target_variant"]), lock.get("serving"))))
        if lock is not None and lock.get("serving"):
            base = installer.specifications(dict(lock, serving={}), only_rank=0)[0].command
            descriptions = serving_settings.describe(
                lock["serving"], base, model=(lock["selection"]["profile"], lock["selection"]["target_variant"]))
            if descriptions:
                print("Serving settings: " + "; ".join(descriptions))
            for line in serving_settings.warnings(lock["serving"], base):
                print("Warning: " + line)
        if lock is not None and endpoint_requested(args):
            endpoint = api_endpoint.present(installer.connection(lock), getattr(args, "api_address", None))
            print("Model API: " + endpoint["api_url"]
                  + (f" (SparkRing's own checks use {endpoint['check_url']})" if endpoint.get("check_url") else ""))
        if lock is not None and "native_mesh" in lock["site_input"]:
            if previous or displaced:
                raise NeedsInput("The replacement needs native fabric configuration. Review sparkring setup before "
                                 "replacing a running deployment." + mesh_hint, field="fabric")
            print("Configure and start the profile's supervised native fabric.")
        if limit and checkpoint["hub_files"]:
            print(f"Downloads from huggingface.co are limited to {progress.rate_text(limit)}.")
        document = spread.recorded(state_root, cluster)
        if document is not None and lock is not None:
            positions = list(placement) if placement is not None else list(range(len(cluster["plan"]["spec"]["hosts"])))
            checkpoint["spread"] = spread.plan(document, spread.assets(document, checkpoint, positions=positions,
                                                                       card=lock["selection"]))
            for line in spread.describe(checkpoint["spread"], document):
                print(line)
        # The plan's last line says what is downloaded, so it stays directly
        # above any prompt.
        for line in checkpoint_plan.describe(checkpoint):
            print(line)
        # A reviewed plan (saved by --plan or approved at a terminal) bounds
        # every --yes run until the next --plan run or terminal approval.
        previous_plan = saved_plan(directory) if lock is not None else None
        reviewed = previous_plan if previous_plan and previous_plan.get("reviewed") else None
        problems = checkpoint["problems"]
        if problems:
            if lock is not None:
                if args.plan:
                    save_plan(directory, {**checkpoint, "reviewed": True})
                    forget_refused(directory)
                elif reviewed is None:
                    save_plan(directory, checkpoint)
                else:
                    save_refused(directory, checkpoint)
            raise NeedsInput("\n".join(problem["message"] for problem in problems), field=problems[0]["field"],
                             details={"problems": problems})
        steps = ["verify-fabric", "update-workers", "prepare-images-and-checkpoints", "switch-model", "verify-serving"]
        if needs_hairpin:
            steps.insert(steps.index("update-workers") + 1, "apply-hairpin-setting")
        plan = {"schema": "sparkring-install-result/v1", "state": "planned", "deployment": str(directory),
                "activity": args.activity, "ring_name": shown_name,
                "profile": lock["selection"]["profile"], "image_id": lock["selection"]["image_id"],
                "nodes": len(lock["site"]["ranks"]), "replaces": replaces, "steps": steps,
                "serving": lock.get("serving") or {},
                **api_endpoint.present(installer.connection(lock), getattr(args, "api_address", None))}
        if placement is not None:
            plan["placement"] = list(placement)
        # The group the model serves on: its shape, its positions in rank order and the Spark of its API.
        plan["group"] = {"shape": group["name"], "positions": group["positions"],
                         "api_position": group["positions"][0]}
        plan["thinking"] = thinking.deployment_default(
            thinking.of(lock["selection"]["profile"], lock["selection"]["target_variant"]), lock.get("serving"))
        plan["transport"] = transport_summary(lock, choice)
        if size > 2:
            plan["stops"] = [{"deployment": str(path), "profile": placements.profile_of(path),
                              "placement": list(placements.of_directory(path) or ()) or None} for path in stops]
        if hairpin:
            plan["hairpin"] = {"required": needs_hairpin, "ranks": hairpin_ring.rank_rows(hairpin, cluster["plan"])}
        if limit:
            plan["download_limit_bps"] = limit * 8
        plan["checkpoint"] = checkpoint_plan.summary(checkpoint)
        if checkpoint.get("spread"):
            plan["spread"] = checkpoint["spread"]
        if args.plan:
            save_plan(directory, {**checkpoint, "reviewed": True})
            forget_refused(directory)
            plan["checkpoint"]["reviewed"] = True
            from runtime.host import activity
            plan["review"] = activity.fingerprint(state_root, placement)
            return plan
        consent = {}
        if displaced:
            # Stopping a model outside the requested slot is asked about; --yes approves it.
            others = " and ".join(f"{placements.profile_of(path)} on "
                                  f"{placements.text(placements.of_directory(path), size)}" for path in displaced)
            consent["question"] = f"Stop {others} and apply this installation?"
        if needs_hairpin:
            # Sparks whose reload statistics are unavailable stop the step
            # before the question, not after the answer.
            hairpin_ring.refuse_unknown(hairpin)
            consent = {"question": ("Apply the ConnectX hairpin setting and this installation?" if not displaced else
                                    consent["question"].replace(" and apply this installation?",
                                                                ", apply the ConnectX hairpin setting and this "
                                                                "installation?")),
                       "default": hairpin_ring.consent_default(cluster["plan"], hairpin),
                       "refusal": hairpin_ring.m7(hairpin)}
        try:
            approved, approval = approve(checkpoint, reviewed, command_line=command_line, setup_only=setup_only,
                                         interactive=interactive, request=plan, **consent)
        except NeedsInput as refusal:
            # The reviewed plan stays the bound: a plan that leaves it is kept
            # beside it, so a repeated --yes is refused again until --plan.
            if reviewed is None:
                save_plan(directory, checkpoint)
            elif refusal.field == "checkpoint":
                save_refused(directory, checkpoint)
            raise
        checkpoint["approval"] = approved["approval"] = approval
        plan["checkpoint"]["approval"] = approval
        forget_refused(directory)
        if approval == "prompt":
            # The operator saw this plan in full and approved it at the terminal.
            save_plan(directory, {**checkpoint, "reviewed": True})
            plan["checkpoint"]["reviewed"] = True
        elif approval != "reviewed-plan":
            save_plan(directory, checkpoint)
        if display_name is not None:
            controller.ring_name.save(state_root, display_name)
            from runtime.host import dashboard_admin
            dashboard_admin.refresh_site(reload=False)
        # The address shown for the model is the one this installation names,
        # or none; status and the summary read it from the deployment.
        api_endpoint.record(directory, getattr(args, "api_address", None))
        progress.bind_deployment(directory, placement)
        _, receipts = retained_deployments(state_root, directory, lock["site"]["ranks"])

        def approve_stop(host, names):
            print(f"{host}: stopping unrelated GPU containers (not removing them): " + ", ".join(names))
            if not args.stop_workloads:
                controller.confirm("Stop these containers before installing?")
        check_workloads(directory, previous, stop=approve_stop if args.stop_workloads or interactive else None,
                        others=displaced)
        transport = fabric_ssh.Transport(cluster, directory / "bulk-ssh")
        # With the recorded fabric document, images and checkpoints spread along its cables.
        transport.document = document
        try:
            plan["transfer"] = transport.verify()
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            # With a fabric document, the first Spark in bootstrap order that does not answer is named.
            problem = reach_problem(document, transport) if document is not None else None
            if problem is None:
                raise
            raise problem from error
        # Ring-wide admission permits package upgrades; slice admission only
        # checks their versions and refuses any upgrade. The serving image goes to
        # the deployment's Sparks: every Spark, or on an arc only the arc's, so
        # a model serving beside the arc gets no image write. The checkpoint
        # moves between the deployment's own Sparks.
        assets = install_assets.Assets(transport, directory / "assets", download_limit=limit)
        assets.allow_package_updates = operation["positions"] is None
        checkpoints = (assets if placement is None else
                       install_assets.Assets(transport.view(placement), directory / "assets", download_limit=limit))
        from runtime.host import slices
        assets.reserve_route = checkpoints.reserve_route = lambda route: slices.transfer(
            state_root, operation["positions"], route, operation=operation["operation"])
        if needs_hairpin:
            record = {}
            cluster = hairpin_step(cluster, assets, state_root, record,
                                   restart_approved=hairpin_ring.restart_expected(hairpin))
            plan["hairpin"].update(ranks=hairpin_ring.result_ranks(hairpin, cluster["plan"], record),
                                   receipt=record.get("path"))
        cache = state_root / "retained-sources"

        def apply(path, operation):
            if operation == "up" and placements.of_directory(path) is not None and ring_scope:
                park_ring(cluster)
            if operation == "up":
                settle_memory(path)
            return retained_source.apply(path, operation, cache=cache)

        def prepare(path):
            for other in ([previous] if previous and previous != path else []) + displaced:
                # Verify the rollback controller bundle before any downtime.
                retained_source.checkout(other, cache)
            assets.sync_packages()
            # Image distribution starts at once and overlaps the prerequisite
            # and source phases. The checkpoint phase waits for it: a download
            # runs inside the serving image, and every checkpoint write is
            # checked against free space once the image is in place.
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                images = pool.submit(assets.images, lock["selection"],
                                     ranks=None if placement is None else list(placement))
                runner = checkpoints.runner(path, previous, images, plan=approved, receipts=receipts)
                request = failure = None
                try:
                    installer.apply(path, "prepare", runner=runner, execute=True)
                except RuntimeError as error:
                    # The checkpoint phase reports a request for input as a
                    # failed action; the runner keeps the request itself.
                    request = getattr(runner, "needs_input", None)
                    failure = error
                if request is not None:
                    # An image failure never replaces the request; it is added to it.
                    try:
                        images.result()
                    except Exception as error:  # noqa: BLE001 - reported with the request
                        request.details["image_error"] = str(error)
                    raise request
                # An image failure is the cause when the checkpoint phase waited for it.
                images.result()
                if failure is not None:
                    # The phase failure names only the phase; the checkpoint
                    # preparation's own error names the Spark and the cause.
                    cause = getattr(runner, "models_error", None)
                    if cause:
                        raise RuntimeError(cause) from failure
                    raise failure
            check_workloads(path, previous, others=displaced)

        # check_workloads has confirmed that only the active or candidate
        # deployment uses the GPUs, so an abandoned failed switch can be replaced.
        # A state that recovery's own unfinished attempt left is not recovery's
        # once this installation changes it.
        for path in {previous, directory, *displaced} - {None}:
            recovery.forget_attempt(path)
        # A candidate whose own start did not complete, for example a first
        # installation that failed its readiness check, stops before it is
        # prepared again.
        operation_id = operation.get("id")
        try:
            result = rollout.execute(directory, previous, state_root=state_root, prepare=prepare, apply=apply,
                                     verify=lambda path: apply(path, "verify"), supersede=True, serving=serving,
                                     unfinished=installer.unfinished, placement=placement, displaced=displaced,
                                     cancelled=lambda boundary: cancel.check(state_root, operation_id, boundary))
        finally:
            # Every step a cancel can name belongs to this run, so the request
            # must not stand for a later installation.
            cancel.clear(state_root, operation_id)
        # Records the deployment's choice (on unless --no-auto-recover, also
        # after sparkring recover off), resets failures and restarts, records
        # the generation's boots and enables the timer.
        record = recovery.started(directory, enabled=not args.no_auto_recover)
        plan["recovery"] = ("unrecorded" if record is None else "unsupported" if not record.get("supported", True)
                            else "on" if record["enabled"] else "off")
        plan["auto_recover"] = plan["recovery"] == "on"
        # Releases what older deployments hold on the Sparks; never fails the installation.
        plan["retention"] = (retention.after_operation(state_root, discovery.ssh, preference=retain)
                             if operation["positions"] is None else
                             {"state": "deferred", "reason": "Global retention requires a ring-wide storage operation"})
        try:
            plan["checkpoint"]["result"] = installer.read(directory / "assets/checkpoint-result.json")
        except (OSError, ValueError):
            pass
        try:
            plan["checkpoint"]["derivation_result"] = installer.read(directory / "assets/derivation-result.json")
        except (OSError, ValueError):
            pass
        if transports.session_backend(lock):
            # Judged after the smoke request; a differing verdict is reported and never stops the model.
            with progress.step("Check which transport carried each collective"):
                plan["transport"].update(check_transport(directory, cache=cache))
        checks = start_check_result(directory)
        if checks is not None:
            plan["start_checks"] = checks
            if checks.get("capacity"):
                plan["capacity"] = checks["capacity"]
        from runtime.host import dashboard_admin
        completed = {**plan, "state": "complete", "transaction": result, "log": str(progress.operation_log()),
                     "group": {**plan["group"], "hostnames": [cluster["plan"]["nodes"][position].get("hostname")
                                                             for position in group["positions"]]},
                     "elapsed_seconds": round(time.monotonic() - started, 1),
                     **summary(lock, plan, replaces, displaced=displaced),
                     "sparkring_dashboard_url": dashboard_admin.page_url(),
                     "ring_name": controller.ring_name.effective(state_root, cluster)}
        save_result(directory, completed)
        return completed


_STOCK_LIBRARY_RE = re.compile(r"/[^\0]*/libsircl\.so\.([0-9]+\.[0-9]+\.[0-9]+)")
STOCK_SPARK_DIRECTORY = "/var/lib/sparkring/stock"


def _stock_needs(message, field, details=None):
    raise NeedsInput(f"{message}. Nothing has been changed.", field=field, details=details)


def _validate_health_url(value):
    if value is None:
        return None
    parsed = urllib.parse.urlsplit(str(value))
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        _stock_needs(f"--health-url must be an http:// or https:// URL with a host, got {value!r}", "health_url")
    return str(value)


def execute_stock_engine(args, arguments, *, state, invoke):
    """Plan or execute a stock-image deployment through ``EngineAdapter`` (``--engine vllm|sglang|generic``).

    Keeps fail-closed validation via ``stock_image.preflight``, ``parallel_groups``, and
    ``stock_image.binding_problems``. With ``--plan`` it writes each rank's Compose file,
    ``deployment.lock.json`` (carrying explicit ``"engine": adapter.name``), and ``plan.json``
    without mutating any Spark. With ``--yes`` (and without ``--plan``) it settles unified memory
    through ``adapter.memory_settle_contract``, distributes the Compose files, and starts workers
    before rank 0.
    """
    from runtime.common import libsircl, loader_policy, stock_image
    from runtime.host import relays

    adapter = engine_adapter.get_engine_adapter(args.engine or "generic")
    if args.transport != libsircl.BACKEND:
        _stock_needs(f"--image {args.image} names a stock image, which runs only with --transport libsircl", "transport")
    if args.nccl is not None:
        _stock_needs("--nccl applies to deployments on SIRCL; a stock image runs every collective on libsircl", "transport")
    if args.profile:
        _stock_needs("--image REF runs the selected engine adapter with the arguments after --; it takes no --profile",
                     "profile")
    if not args.plan and not args.yes:
        _stock_needs("Specify --plan to review or --yes to execute this stock-image deployment", "plan")
    library = getattr(args, "libsircl_library", None)
    found = _STOCK_LIBRARY_RE.fullmatch(library or "")
    if not found:
        _stock_needs("--libsircl-library names the host build of libsircl every Spark holds, an absolute path ending in "
                     "libsircl.so.<version> (runtime/images/libsircl_layer.py host-library)", "libsircl_library")
    version = found.group(1)
    paths = args.model_path or []
    if adapter.name == "generic":
        if len(paths) > 1 or (paths and ("=" in paths[0] or not PurePosixPath(paths[0]).is_absolute())):
            _stock_needs("--model-path, when given for generic containers, names one absolute directory", "model_path")
        model_path = paths[0] if paths else None
    else:
        if len(paths) != 1 or "=" in paths[0] or not PurePosixPath(paths[0]).is_absolute():
            _stock_needs("--model-path names one absolute directory that holds the model on every Spark", "model_path")
        model_path = paths[0]
    health_url = _validate_health_url(getattr(args, "health_url", None))

    require_head()
    try:
        cluster = installer.read(Path(state) / "cluster.json")
    except OSError:
        _stock_needs("Run sudo sparkring setup first: a stock image runs on the recorded fabric", "setup")
    document = recorded_fabric(state, cluster)
    ring_only = bool(getattr(args, "ring_only", False))
    reason = libsircl.fabric_unavailable(document, ring_only=ring_only)
    if reason:
        _stock_needs(f"--transport libsircl cannot run here: {reason}", "transport")
    layout = placements.layout_of(cluster)
    try:
        placement = placements.parse(args.on, layout) if args.on else None
    except ValueError as error:
        _stock_needs(str(error), "placement")
    positions = list(placement) if placement is not None else list(range(len(cluster["plan"]["spec"]["hosts"])))
    reserve_p2p = (
        not ring_only
        and adapter.name == "sglang"
        and stock_image.sglang_needs_p2p_channels(list(arguments))
    )
    try:
        group, devices, routes, planner = libsircl.group(
            document, positions, ring_only=ring_only, reserve_p2p=reserve_p2p,
        )
    except transports.TransportError as error:
        _stock_needs(f"--transport libsircl cannot run on positions {positions}: {error}", "placement")

    reference_document = (relays.group_reference(state, cluster)
                          if (not ring_only and placements.relayed(layout, placement)) else None)
    site = controller.model_site(cluster, f"stock-{adapter.name}", "main", placement, fabric=reference_document)
    rows = site["hosts"]
    ring_positions = list(positions) if sorted(positions) == list(range(len(rows))) else list(range(len(rows)))

    def _ssh(host, command, data=None):
        try:
            return invoke(host, command, data=data) if data is not None else invoke(host, command)
        except (RuntimeError, OSError) as error:
            raise NeedsInput(f"Spark {host} could not run {' '.join(command[:4])}: {error}. Nothing has been changed.",
                             field="image") from None

    reports, problems = [], {}
    for rank, row in enumerate(rows):
        host = row["host"]
        image_record = json.loads(_ssh(host, ["sudo", "-n", "docker", "image", "inspect", args.image]))[0]
        digest = _ssh(host, ["sha256sum", library]).split()[0]
        facts = stock_image.parse(_ssh(host, stock_image.probe_command(args.image, library, version),
                                       data=stock_image.PROBE_SOURCE))
        found_problems = stock_image.preflight(
            image_record, facts, list(arguments), size=len(rows), positions=ring_positions, ring_only=ring_only,
            engine=adapter.name,
        )
        parallel_check = adapter.validate_parallelism(
            list(arguments), size=len(rows), positions=ring_positions, ring_only=ring_only,
        )
        for issue in parallel_check.problems:
            if issue not in found_problems:
                found_problems.append(issue)
        bound = None
        if not found_problems:
            bound = stock_image.parse(_ssh(
                host,
                stock_image.probe_command(
                    args.image, library, version,
                    environment=stock_image.binding_environment(image_record, version, facts, engine=adapter.name),
                    binding=True,
                    shadow_paths=stock_image.nccl_shadow_paths(facts, version),
                ),
                data=stock_image.PROBE_SOURCE,
            ))
            found_problems = stock_image.binding_problems(bound, version, facts, engine=adapter.name)
        if found_problems:
            problems[f"rank {rank} ({host})"] = found_problems
        reports.append({"host": host, "image": image_record, "library_sha256": digest, "facts": facts, "binding": bound})
    if len({report["image"]["Id"] for report in reports}) > 1:
        problems["image"] = ["the Sparks hold different images under " + args.image]
    if len({report["library_sha256"] for report in reports}) > 1:
        problems["library"] = [f"the Sparks hold different bytes at {library}"]
    if problems:
        lines = [f"{where}: {problem}" for where, found_list in problems.items() for problem in found_list]
        _stock_needs("The stock image cannot run with libsircl here: " + "; ".join(lines), "image",
                     details={"problems": problems})

    image_record = reports[0]["image"]
    digest = reports[0]["library_sha256"]
    identity = {
        "engine": adapter.name,
        "image": image_record["Id"],
        "library": digest,
        "positions": positions,
        "model": model_path,
        "arguments": list(arguments),
        "fabric": document["id"],
    }
    if ring_only:
        identity["ring_only"] = True
    if health_url:
        identity["health_url"] = health_url
    name = "sr-stock-" + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    spark_directory = f"{STOCK_SPARK_DIRECTORY}/{name}"
    output = Path(state) / "stock" / name
    output.mkdir(parents=True, exist_ok=True)

    lock = installer.make_stock_lock(
        name,
        image_record,
        reports[0]["facts"],
        list(arguments),
        engine=adapter.name,
        reference=image_record["Id"],
        rows=rows,
        routes=routes,
        host_library=library,
        version=version,
        directory=spark_directory,
        model_path=model_path,
        positions=positions,
        ring_only=ring_only,
        health_url=health_url,
    )
    specs = installer.specifications(lock)
    files, commands = {}, {"prepare": [], "start": [], "stop": []}
    seccomp_text = None
    for rank, (row, spec) in enumerate(zip(rows, specs, strict=True)):
        compose_name = f"compose.rank{rank}.yaml"
        files[compose_name] = stock_image.compose_text(spec, image_record["Id"])
        rank_dir = output / f"rank{rank}"
        rank_dir.mkdir(parents=True, exist_ok=True)
        (rank_dir / "container.json").write_text(installer.compose.encoded(spec.document()), encoding="utf-8",
                                                 newline="\n")
        host_quoted = shlex.quote(row["host"])
        remote = f"{spark_directory}/{compose_name}"
        commands["prepare"].append(
            f"ssh {host_quoted} 'sudo install -d -m 0755 {spark_directory}/{stock_image.RECEIPTS}' && "
            f"ssh {host_quoted} 'sudo tee {remote} >/dev/null' < {output / compose_name}"
        )
        if spec.security_opt:
            seccomp_text = loader_policy.PROFILE.read_text(encoding="utf-8")
            files["loader-seccomp.json"] = seccomp_text
            commands["prepare"].append(
                f"ssh {host_quoted} 'sudo tee {spark_directory}/loader-seccomp.json >/dev/null' "
                f"< {output / 'loader-seccomp.json'}"
            )
        commands["start"].append(f"ssh {host_quoted} 'sudo docker compose -f {remote} up -d'")
        commands["stop"].append(f"ssh {host_quoted} 'sudo docker compose -f {remote} down'")
    for file_name, text in files.items():
        (output / file_name).write_text(text, encoding="utf-8", newline="\n")
    (output / "deployment.lock.json").write_text(installer.compose.encoded(lock), encoding="utf-8", newline="\n")

    conn = installer.connection(lock)
    probe_spec = adapter.health_probe_spec(
        api_url=conn["api_url"], health_url=health_url, environment=specs[0].environment,
    )
    dash_summary = adapter.dashboard_summary(
        {"engine": adapter.name, "positions": positions, "command": list(specs[0].command),
         "api_host": rows[0]["fabric_ip"] if conn["port"] else None, "api_port": conn["port"],
         "health_url": health_url},
    )
    result = {
        "schema": stock_image.SCHEMA,
        "state": "planned" if args.plan else "complete",
        "status": libsircl.STATUS,
        "name": name,
        "engine": adapter.name,
        "framework": adapter.name,
        "image": {"reference": args.image, "id": image_record["Id"]},
        "library": {"path": library, "sha256": digest},
        "group": group,
        "positions": positions,
        "routes": routes,
        "planner": planner,
        "directory": {"node_a": str(output), "sparks": spark_directory},
        "files": sorted(files),
        "commands": commands,
        "api_url": conn["api_url"],
        "health_probe": {"mode": probe_spec.mode, "endpoints": [ep.url for ep in probe_spec.endpoints]},
        "dashboard_summary": dash_summary,
        "preflight": [{
            "host": report["host"],
            "engine": adapter.name,
            "framework": stock_image.framework(report["facts"]) or adapter.name,
            "glibc": report["facts"].get("glibc"),
            "cuda_driver_api": (report["facts"].get("cuda") or {}).get("driver_api"),
            "vllm": (report["facts"].get("vllm") or {}).get("version"),
            "sglang": (report["facts"].get("sglang") or {}).get("version"),
            "torch": (report["facts"].get("torch") or {}).get("version"),
            "torch_nccl": (report["binding"] or {}).get("torch_nccl_version"),
            "torch_runtime_nccl": (report["binding"] or {}).get("torch_runtime_nccl_version"),
        } for report in reports],
    }
    if health_url:
        result["health_url"] = health_url
    (output / "plan.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8",
                                      newline="\n")
    if args.plan:
        return result

    # Execution path (--engine ... --yes): settle memory via EngineAdapter, distribute files, start workers then rank 0.
    settle_memory(output, run=lambda host, argv: _ssh(host, argv))
    for rank, (row, spec) in enumerate(zip(rows, specs, strict=True)):
        host = row["host"]
        compose_name = f"compose.rank{rank}.yaml"
        remote = f"{spark_directory}/{compose_name}"
        _ssh(host, ["sudo", "-n", "install", "-d", "-m", "0755", f"{spark_directory}/{stock_image.RECEIPTS}"])
        _ssh(host, ["sudo", "-n", "tee", remote], data=files[compose_name])
        if spec.security_opt and seccomp_text is not None:
            _ssh(host, ["sudo", "-n", "tee", f"{spark_directory}/loader-seccomp.json"], data=seccomp_text)
    for rank in [*range(1, len(rows)), 0]:
        remote = f"{spark_directory}/compose.rank{rank}.yaml"
        _ssh(rows[rank]["host"], ["sudo", "-n", "docker", "compose", "-f", remote, "up", "-d"])
    (output / "state.json").write_text(
        json.dumps({"generation": 1, "operation": "up", "complete": True}, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )
    return result


def stock_engine_lines(result):
    """Human-readable summary for a stock-image ``EngineAdapter`` plan or execution."""
    from runtime.common import libsircl
    group = result["group"]
    engine = result.get("engine") or result.get("framework") or "vllm"
    adapter = engine_adapter.get_engine_adapter(engine)
    label = f"{adapter.display_name} ({adapter.name})"
    header = (
        f"Stock image {result['image']['reference']} ({result['image']['id'][7:19]}) on libsircl "
        f"[{label}] ({result['state']}): {result['library']['path']}"
    )
    printed = [
        header,
        f"  libsircl group: {group['name']} at positions {', '.join(map(str, group['positions']))}; "
        f"{group['lanes']} lanes per peer, {libsircl.relays_text(group)}",
        f"  Files: {result['directory']['node_a']}",
    ]
    if result.get("api_url"):
        printed.append(f"  Endpoint: {result['api_url']}")
    if result["state"] == "planned":
        printed += ["  Copy them to every Spark:"] + ["    " + cmd for cmd in result["commands"]["prepare"]]
        printed += ["  Start every rank:"] + ["    " + cmd for cmd in result["commands"]["start"]]
        printed += ["  Stop:"] + ["    " + cmd for cmd in result["commands"]["stop"]]
    return printed


def main(argv=None):
    parser = argparse.ArgumentParser(prog="sparkring install", parents=[colour.parser()],
                                     description="Set up this Spark ring and deploy one exact model profile.")
    parser.add_argument("--profile", help="exact profile from sparkring models; prompted in a terminal")
    from runtime.common import recipe_source
    recipe_source.add_recipe_arguments(parser)
    parser.add_argument("--on", metavar="ARC",
                        help="the Sparks a profile of fewer Sparks than the fabric runs on: consecutive positions in "
                             "cable order, such as 0,1, 0-3, 4-7 or 6-1 (across the cable to Node A); without it, the "
                             "one group of Sparks that tiles the fabric from Node A and serves no model")
    images = parser.add_mutually_exclusive_group()
    images.add_argument("--image", metavar="NAME",
                        help="run the profile on another installer image: a name or release tag that sparkring images "
                             "lists; default: the installer's own image. A registry reference or local image ID "
                             "(REF, with / or :) instead plans a stock vLLM or SGLang image with --transport libsircl "
                             "--plan and the runtime arguments after -- (research-only)")
    images.add_argument("--image-lock", type=Path, help="development image lock replacing the shared installer image")
    parser.add_argument("--display-name", type=controller.ring_name.validate,
                        help="set the ring display name (1 to 40 printable characters)")
    parser.add_argument("--model-path", action="append", metavar="[N=]PATH",
                        help="a local copy of the checkpoint; PATH for every Spark or N=PATH for Node N (repeatable); "
                             "SparkRing links or copies its files into its own directory, or serves an exact copy on "
                             "another filesystem read-only, and never writes to it")
    parser.add_argument("--checkpoint", metavar="NAME",
                        help="another checkpoint the profile lists, with the settings it needs; default: the "
                             "profile's preferred checkpoint where the image's vLLM reads it, else its own")
    parser.add_argument("--ignore-local-copies", action="store_true",
                        help="use only SparkRing's own checkpoint directories and named copies")
    parser.add_argument("--cache-path", help="optional local writable cache path on each Spark")
    parser.add_argument("--env", type=Path, help="optional literal preferences: setup keys on first installation, the "
                                                 "download limit and retained deployments on every run")
    parser.add_argument("--plan", action="store_true",
                        help="print and save the setup, checkpoint and model plan without changing any Spark; a later "
                             "--yes stays within a saved plan")
    parser.add_argument("--cancel", action="store_true",
                        help="stop the running installation at its next step boundary and bring back the model it "
                             "replaces, or settle a model switch an interrupted installation left behind; takes no "
                             "other option")
    parser.add_argument("--yes", action="store_true",
                        help="approve the displayed setup, checkpoint plan, the listed ConnectX driver restarts on an "
                             "idle ring, and model replacement; SSH trust is still required")
    from runtime.host import hold
    hold.add_override_argument(parser)
    parser.add_argument("--json", action="store_true", help="emit one JSON result on stdout; progress stays on stderr")
    parser.add_argument("--review", help=argparse.SUPPRESS)
    parser.add_argument("--stop-workloads", action="store_true",
                        help="stop (never remove) running GPU containers that are not SparkRing's current deployment")
    parser.add_argument("--allow-driver-reload", action="store_true", help=controller.ALLOW_DRIVER_RELOAD)
    parser.add_argument("--download-limit", metavar="RATE",
                        help="cap checkpoint downloads from huggingface.co, in bits per second: 850Mbit, 2Gbit or none; "
                             "default: SPARKRING_DOWNLOAD_LIMIT of the --env file, else none")
    parser.add_argument("--events", type=Path, metavar="FILE",
                        help="write one JSON progress event per line to FILE, replacing it; stdout is unchanged")
    parser.add_argument("--no-auto-recover", action="store_true",
                        help="do not restart this model automatically when a Spark stops serving; "
                             "sudo sparkring recover on turns it on later")
    parser.add_argument("--api-address", metavar="ADDRESS",
                        help="the address that status, the dashboard link and Model ready show for the model, such "
                             "as a DNS name or another network's address; SparkRing's own checks keep using the "
                             "address the API listens on; default: that address")
    parser.add_argument("--allow-loopback-bind", action="store_true",
                        help="accept a loopback --api-bind such as 127.0.0.1: only programs on Node A can then use "
                             "the model")
    parser.add_argument("--transport", choices=transports.BACKENDS,
                        help="the collective transport: sircl (SIRCL ring sessions; the default on an image that "
                             "carries them and a fabric recorded by sparkring setup), prepared (the prepared "
                             "transport with NCCL), nccl (vLLM's PyNccl alone; SIRCL and the RoCEnante slot off; "
                             "needs the fabric document and a group NCCL's cabling rule holds for) or libsircl "
                             "(vLLM's PyNccl on libsircl, research-only, on an image that carries it)")
    parser.add_argument("--nccl", choices=(*transports.NCCL_MODES, *transports.NCCL_ALIASES),
                        help="NCCL on a SIRCL deployment: never (default) keeps NCCL off every collective; auto lets "
                             "NCCL carry what the cabling allows (every collective on a pair, the ring algorithm on "
                             "a whole cycle, which the installer arms with NCCL_ALGO=Ring and "
                             "NCCL_SKIP_TREE_CONNECT=1, nothing across relays); topology is another name for auto")
    parser.add_argument("--libsircl-library", metavar="PATH",
                        help="with --image REF --transport libsircl: the host build of libsircl every Spark holds "
                             "(runtime/images/libsircl_layer.py host-library)")
    parser.add_argument("--ring-only", action="store_true",
                        help="with --transport libsircl: connect only ring neighbors with LIBSIRCL_RING_ONLY=1 "
                             "(direct-cable pairs and whole cycles, no ConnectX relay table required)")
    parser.add_argument("--engine", choices=tuple(sorted(engine_adapter.ADAPTERS)),
                        help="with --image REF --transport libsircl: explicit engine adapter (vllm, sglang, generic) "
                             "supporting both --plan and --yes execution through EngineAdapter")
    parser.add_argument("--health-url", metavar="URL",
                        help="with --engine generic: optional HTTP health probe URL (sets SPARKRING_HEALTH_URL); "
                             "when omitted, recovery uses container running-state liveness")
    serving_settings.add_arguments(parser, install=True)
    # A stock image's runtime arguments follow --.
    argv = list(sys.argv[1:] if argv is None else argv)
    vllm_arguments = argv[argv.index("--") + 1:] if "--" in argv else []
    options = argv[:argv.index("--")] if "--" in argv else argv
    args = parser.parse_args(options)
    # The validated settings are bytes; repeat commands keep the entered units.
    size_parser = argparse.ArgumentParser(add_help=False)
    for name in serving_settings.SIZES:
        size_parser.add_argument(serving_settings.option(name))
    sizes, _ = size_parser.parse_known_args(options)
    args.serving_text = {name: value for name, value in vars(sizes).items() if value is not None}
    colour.set_mode(args.color)
    if args.cancel:
        # The request takes no installation lock and no hold override, and the
        # command accepts no other option.
        used = sorted(name for name, value in vars(args).items()
                      if name not in ("cancel", "json", "color") and value not in (None, False, {}, []))
        if used:
            parser.error("--cancel takes no other option; it stops the running installation")
        try:
            document = cancel.run(controller.STATE, say=(lambda line: None) if args.json else print)
        except (OSError, ValueError, RuntimeError) as error:
            document = {"schema": cancel.RESULT_SCHEMA, "state": "failed", "message": str(error),
                        "operations": [], "switches": [], "busy": []}
        if args.json:
            print(json.dumps(document, indent=2), file=sys.stdout)
        return 0 if document["state"] in ("idle", "cancelled", "requested") else 2
    with contextlib.ExitStack() as recipe_stack:
        if recipe_source.has_recipe_overrides(args):
            try:
                resolved = recipe_source.resolve_from_args(args)
                recipe_stack.enter_context(recipe_source.use(resolved))
            except (ValueError, OSError) as error:
                parser.error(str(error))
        return _run_main(parser, args, vllm_arguments)


def _run_main(parser, args, vllm_arguments):
    if args.profile:
        # Every later step, and every record, uses the profile's ID (models.ALIASES).
        args.profile = models.canonical(args.profile)
    from runtime.common import stock_image
    stock = args.image is not None and stock_image.is_reference(args.image)
    if stock and args.serving_row_owned_prefill:
        parser.error("--row-owned-prefill requires a SparkRing installer image name")
    if stock and args.serving_chain_all_gather:
        parser.error("--chain-all-gather requires --row-owned-prefill on a SparkRing installer image")
    if stock and args.serving_expert_parallel:
        parser.error("--expert-parallel requires a SparkRing installer image name")
    if vllm_arguments and not stock:
        parser.error("arguments after -- are a stock image's vLLM arguments: use them with --image REF")
    if (args.engine is not None or args.health_url is not None) and not stock:
        parser.error("--engine and --health-url apply only with --image REF")
    if args.ring_only and args.transport != transports.LIBSIRCL:
        parser.error("--ring-only applies only with --transport libsircl")
    if args.nccl is not None:
        args.nccl = transports.nccl_mode(args.nccl)
    if args.events is not None and not args.events.parent.is_dir():
        parser.error(f"--events: the directory {args.events.parent} does not exist")
    if args.image is not None and not stock:
        # A named image is its lock in this package; naming the default image
        # requests the same deployment as no selection.
        try:
            args.image_lock = image_lock.lock_path(args.image)
        except ValueError as error:
            parser.error(f"--image: {error}")
    output = sys.stdout
    code = 0
    with contextlib.redirect_stdout(sys.stderr), progress.run("install", events=args.events):
        # Every slot's switch record: the failure reports the one this run changed or created.
        def journals():
            return [placements.slot_directory(controller.STATE, slot) / "transaction.json"
                    for slot in placements.slots(controller.STATE)]
        before = {}
        for journal in journals():
            try:
                before[journal] = journal.read_bytes()
            except OSError:
                before[journal] = None
        try:
            if stock and (args.engine is not None or args.health_url is not None):
                result = execute_stock_engine(args, vllm_arguments, state=controller.STATE, invoke=discovery.ssh)
            elif stock:
                from runtime.host import stock_install
                result = stock_install.plan(args, vllm_arguments, state=controller.STATE, invoke=discovery.ssh)
            else:
                result = execute(args)
        except NeedsInput as error:
            result, code = {"schema": "sparkring-install-result/v1", **error.document()}, 3
        except cancel.Cancelled as stop:
            # The run stopped where the operator asked it to, so its record is
            # the outcome: the model the switch replaced serves again.
            result, code = {"schema": "sparkring-install-result/v1", "state": "cancelled",
                            "message": str(stop)}, 2
            for journal in journals():
                if journal.exists() and journal.read_bytes() != before.get(journal):
                    result["transaction"] = installer.read(journal)
                    break
        except (ValueError, RuntimeError, OSError, KeyError, TypeError, subprocess.SubprocessError) as error:
            result, code = {"schema": "sparkring-install-result/v1", "state": "failed", "message": str(error)}, 2
            if getattr(error, "activity", None):
                result["activity"] = error.activity
            for journal in journals():
                if journal.exists() and journal.read_bytes() != before.get(journal):
                    result["transaction"] = installer.read(journal)
                    break
            progress.failure(str(error))
        if not args.plan:
            # The run may have changed deployment records, whether it finished or not; a failed
            # refresh prints one line and never changes the result.
            from runtime.host import dashboard_admin
            dashboard_admin.refresh_site()
        if result["state"] == "complete" and stock:
            for line in stock_engine_lines(result):
                print(line)
        elif result["state"] == "complete":
            if (result.get("hairpin") or {}).get("required"):
                print(hairpin_ring.complete_text(len(result["hairpin"].get("ranks") or []) or 4))
            ready_line = model_ready_line(result)
            if ready_line:
                print("Model ready: " + ready_line)
            else:
                print("Model ready: " + str(result.get("api_url") or result.get("name") or "ready"))
            for line in summary_lines(result):
                print(line)
        elif result["state"] == "cancelled":
            print(result["message"])
        elif result["state"] == "needs_input":
            print(result["message"])
            # A checkpoint message already names every file, path and size its
            # details hold; --json keeps the details for scripts.
            if result.get("field") != "checkpoint":
                for line in controller.detail_lines(result.get("details")):
                    print("  " + line)
        elif result["state"] == "planned" and stock and (args.engine is not None or args.health_url is not None):
            for line in stock_engine_lines(result):
                print(line)
        elif result["state"] == "planned" and stock:
            from runtime.host import stock_install
            for line in stock_install.lines(result):
                print(line)
        elif result["state"] == "planned":
            command = (result.get("checkpoint") or {}).get("command") or checkpoint_plan.COMMAND
            print(colour.render(f"Plan saved. Install it with {colour.cmd(command)} --yes.", sys.stdout))
        progress.emit(result["state"], "SparkRing install", phase="install", message=result.get("message"),
                      field=result.get("field"), api_url=result.get("api_url") if result["state"] == "complete" else None)
    if args.json:
        print(json.dumps(result, indent=2), file=output)
    return code
