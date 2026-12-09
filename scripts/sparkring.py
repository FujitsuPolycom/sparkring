#!/usr/bin/env python3
"""Operator command for bootstrapping and diagnosing SparkRing clusters."""

from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path
from typing import Sequence

try:
    from . import ring_doctor
    from . import spark_doctor
    from .sparkring_bootstrap import (
        DEFAULT_FABRIC_SUPERNET,
        BootstrapError,
        apply_fabric_network,
        initialise_cluster,
        render_rank_netplan,
    )
    from .sparkring_cluster import ClusterConfigError, load_cluster
    from .sparkring_site import SUPPORTED_RING_SIZES
except ImportError:  # Direct execution
    import ring_doctor
    import spark_doctor
    from sparkring_bootstrap import (
        DEFAULT_FABRIC_SUPERNET,
        BootstrapError,
        apply_fabric_network,
        initialise_cluster,
        render_rank_netplan,
    )
    from sparkring_cluster import ClusterConfigError, load_cluster
    from sparkring_site import SUPPORTED_RING_SIZES

DEFAULT_CLUSTER_PATH = Path.home() / ".config" / "sparkring" / "cluster.yaml"


def _confirm(prompt: str, assume_yes: bool) -> None:
    if assume_yes:
        return
    if input(prompt + " [y/N]: ").strip().lower() not in ("y", "yes"):
        raise BootstrapError("operation cancelled")


def _target(prompt: str, default_user: str | None = None) -> str:
    suffix = f" [{default_user}@IP]" if default_user else " [username@IP]"
    value = input(prompt + suffix + ": ").strip()
    if "@" not in value and default_user:
        value = f"{default_user}@{value}"
    return value


def _cluster_init(args: argparse.Namespace) -> int:
    default_user = getpass.getuser()
    head = args.head or _target("Head/rank-0 management address", default_user)
    workers = list(args.node or [])
    while len(workers) < args.size - 1:
        rank = len(workers) + 1
        workers.append(_target(f"Rank {rank} management address", default_user))
    if len(workers) != args.size - 1:
        raise BootstrapError(
            f"size {args.size} needs {args.size - 1} --node values"
        )
    output = Path(args.output).expanduser()
    print("\nSparkRing cluster initialization plan")
    print(f"  size             : {args.size}")
    print(f"  head             : {head}")
    for rank, target in enumerate(workers, start=1):
        print(f"  rank {rank:<10}: {target}")
    print(f"  fabric supernet  : {args.fabric_supernet}")
    print(f"  output           : {output}")
    print(
        "  SSH enrollment   : "
        + ("skipped" if args.skip_enroll else "password once per untrusted worker")
    )
    _confirm("Continue?", args.yes)
    cluster = initialise_cluster(
        size=args.size,
        head_target=head,
        worker_targets=workers,
        name=args.name,
        fabric_supernet=args.fabric_supernet,
        output=output,
        enroll=not args.skip_enroll,
    )
    print("\n".join(cluster.summary_lines()))
    print(f"\nWrote {output}")
    print("Next:")
    print(f"  sparkring doctor --cluster {output}")
    print(
        "The first Doctor run is read-only. On blank fabric interfaces it will "
        "report the addresses/routes that still need configuration."
    )
    return 0


def _cluster_show(args: argparse.Namespace) -> int:
    cluster = load_cluster(Path(args.cluster).expanduser())
    print("\n".join(cluster.summary_lines()))
    return 0


def _cluster_configure(args: argparse.Namespace) -> int:
    path = Path(args.cluster).expanduser()
    cluster = load_cluster(path)
    print("SparkRing fabric network plan")
    print("Management interfaces are absent from every generated netplan.")
    for rank in cluster.ranks:
        print(f"\n--- rank {rank.id} ({rank.ssh_target}) ---")
        print(render_rank_netplan(cluster, rank.id).rstrip())
    if not args.apply:
        print("\nPlan only; no node was changed. Add --apply after review.")
        return 0
    _confirm(
        "Install these fabric-only netplans with per-rank management rollback?",
        args.yes,
    )
    apply_fabric_network(cluster)
    print("\nFabric addresses installed. Next run the read-only diagnosis:")
    print(f"  sparkring doctor --cluster {path} --verify")
    return 0


def _doctor(args: argparse.Namespace, remainder: Sequence[str]) -> int:
    cluster = str(Path(args.cluster).expanduser())
    doctor_args = ["--cluster", cluster, *remainder]
    return ring_doctor.main(doctor_args)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sparkring")
    subcommands = parser.add_subparsers(dest="command", required=True)

    cluster = subcommands.add_parser("cluster", help="cluster bootstrap and inventory")
    cluster_commands = cluster.add_subparsers(dest="cluster_command", required=True)
    init = cluster_commands.add_parser("init", help="bootstrap a blank 4/6-Spark ring")
    init.add_argument("--size", type=int, choices=SUPPORTED_RING_SIZES, required=True)
    init.add_argument("--head", metavar="USER@IP")
    init.add_argument("--node", action="append", metavar="USER@IP")
    init.add_argument("--name", default="sparkring")
    init.add_argument("--fabric-supernet", default=DEFAULT_FABRIC_SUPERNET)
    init.add_argument("--output", default=str(DEFAULT_CLUSTER_PATH))
    init.add_argument(
        "--skip-enroll",
        action="store_true",
        help="require SSH keys to be configured already",
    )
    init.add_argument("--yes", action="store_true", help="accept the printed plan")

    show = cluster_commands.add_parser("show", help="validate and show an inventory")
    show.add_argument("--cluster", default=str(DEFAULT_CLUSTER_PATH))

    configure = cluster_commands.add_parser(
        "configure", help="plan or apply fabric-only netplan"
    )
    configure.add_argument("--cluster", default=str(DEFAULT_CLUSTER_PATH))
    configure.add_argument("--apply", action="store_true")
    configure.add_argument("--yes", action="store_true", help="accept the printed plan")

    doctor = subcommands.add_parser("doctor", help="run Ring Doctor")
    doctor.add_argument("--cluster", default=str(DEFAULT_CLUSTER_PATH))

    host = subcommands.add_parser("host", help="diagnose one blank DGX Spark")
    # Advertise the delegated CLI in root help; main passes all its arguments
    # directly to deploy_suite so that module owns subcommand help and parsing.
    subcommands.add_parser("deploy", help="standalone deployment discovery and preparation")
    subcommands.add_parser("compose", help="generate and coordinate profile-owned Compose deployments")
    subcommands.add_parser("name", help="read, set or clear the ring display name")
    subcommands.add_parser("setup", help="guided Linux setup of a pair, line or ring of up to eight Sparks; "
                                         "show/storage retain profile planning")
    subcommands.add_parser("node", help="Linux node services and observations")
    subcommands.add_parser("models", help="list exact model/version/topology profiles")
    subcommands.add_parser("images", help="list the installer images this package can run, for install --image")
    subcommands.add_parser("recipes", help="inspect, pull, verify or export airgap bundles of model recipes")
    subcommands.add_parser("logs", help="follow concise installation progress")
    subcommands.add_parser("install", help="install across the ring and deploy a model in one workflow")
    subcommands.add_parser("checkpoints", help="list SparkRing's checkpoint directories on every Spark, or release one")
    subcommands.add_parser("storage", help="report SparkRing's disk use on every Spark, or release an unreferenced "
                                           "cache directory or deployment workspace")
    subcommands.add_parser("hairpin", help="apply the ConnectX hairpin setting that relayed forwarding needs (Node A)")
    subcommands.add_parser("recover", help="restart the active model automatically when a Spark stops serving (Node A)")
    subcommands.add_parser("hold", help="show, take or release a hold on the cluster: other operators' changes "
                                        "refuse while it stands (Node A)")
    subcommands.add_parser("cabling", help="show how the Sparks are cabled, the port-to-Spark map and what to change "
                                           "for a pair, line or ring, or with --bandwidth measure each cable's speed; "
                                           "changes nothing")
    subcommands.add_parser("fabric", help="show, verify or tune the recorded fabric: positions, ports, cables, relay "
                                          "table, boot units and SIRCL's measured tuning table (Node A)")
    subcommands.add_parser("check", help="check the running models: functional requests and, on SIRCL, which transport "
                                         "carried each collective; --report writes the tester bundle (Node A)")
    subcommands.add_parser("host-load", help="show or change where and how often the host agent and recovery timer "
                                             "run, on this Spark or with --all on every Spark (Node A)")
    subcommands.add_parser("dashboard", help="serve a read-only web page of the fabric's Sparks and models (GET requests "
                                             "for metrics and status only, no inference request, no SSH); tui shows "
                                             "it in this terminal")
    subcommands.add_parser("validate-compose", help="offline Compose validation and mock rank registration")
    for operation in ("init", "up", "status", "down", "restart", "export"):
        subcommands.add_parser(operation, help="profile installer: " + operation)
    host_commands = host.add_subparsers(dest="host_command", required=True)
    host_check = host_commands.add_parser("check", help="run read-only host checks")
    host_check.add_argument("--json", action="store_true")
    host_check.add_argument("--require-telemetry-disabled", action="store_true")
    return parser


def _main(argv: Sequence[str] | None = None) -> int:
    raw = list(argv if argv is not None else sys.argv[1:])
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    if raw and raw[0] == "node":
        from scripts.sparkring_node import main as node_main
        return node_main(raw[1:])
    if raw and raw[0] == "models":
        from runtime.host.models import main as models_main
        return models_main(raw[1:])
    if raw and raw[0] == "images":
        from runtime.host.images import main as images_main
        return images_main(raw[1:])
    if raw and raw[0] == "recipes":
        from runtime.host.recipes_cli import main as recipes_main
        return recipes_main(raw[1:])
    if raw and raw[0] == "logs":
        from runtime.host.progress import main as logs_main
        return logs_main(raw[1:])
    if raw and raw[0] == "install":
        from runtime.host.install_workflow import main as install_main
        return install_main(raw[1:])
    if raw and raw[0] == "checkpoints":
        from runtime.host.checkpoints import main as checkpoints_main
        return checkpoints_main(raw[1:])
    if raw and raw[0] == "storage":
        from runtime.host.storage import main as storage_main
        return storage_main(raw[1:])
    if raw and raw[0] == "hairpin":
        from runtime.host.hairpin_ring import main as hairpin_main
        return hairpin_main(raw[1:])
    if raw and raw[0] == "recover":
        from runtime.host.recovery import main as recover_main
        return recover_main(raw[1:])
    if raw and raw[0] == "hold":
        from runtime.host.hold import main as hold_main
        return hold_main(raw[1:])
    if raw and raw[0] == "cabling":
        from runtime.host.cabling import main as cabling_main
        return cabling_main(raw[1:])
    if raw and raw[0] == "fabric":
        from runtime.host.fabric import main as fabric_main
        return fabric_main(raw[1:])
    if raw and raw[0] == "check":
        from runtime.host.check import main as check_main
        return check_main(raw[1:])
    if raw and raw[0] == "host-load":
        from runtime.host.host_load import main as host_load_main
        return host_load_main(raw[1:])
    if raw and raw[0] == "name":
        from runtime.host.ring_name import main as name_main
        return name_main(raw[1:])
    if raw and raw[0] == "dashboard":
        from runtime.host.dashboard import main as dashboard_main
        return dashboard_main(raw[1:])
    if raw and (raw[0] == "setup" and (len(raw) == 1 or raw[1] not in ("show", "storage"))
                or raw[0] in ("up", "down", "restart", "status") and "--deployment" not in raw
                and (Path(root, "distribution.json").exists() or "--on" in raw or raw[0] == "restart"
                     or len(raw) > 1 and not raw[1].startswith("-"))):
        from runtime.host.controller import main as appliance_main
        return appliance_main(raw)
    if raw and raw[0] == "validate-compose":
        root = str(Path(__file__).resolve().parents[1])
        if root not in sys.path:
            sys.path.insert(0, root)
        from runtime.common.compose_validation import main as validate_compose
        return validate_compose(raw[1:])
    if raw and raw[0] in ("init", "up", "status", "down", "restart", "export"):
        try:
            from .sparkring_installer import main as installer_main
        except ImportError:
            from sparkring_installer import main as installer_main
        return installer_main(raw)
    if raw and raw[0] == "setup":
        root = str(Path(__file__).resolve().parents[1])
        if root not in sys.path:
            sys.path.insert(0, root)
        from runtime.common.setup import main as setup_main
        return setup_main(raw[1:])
    if raw and raw[0] == "compose":
        try:
            from .sparkring_compose import main as compose_main
        except ImportError:
            from sparkring_compose import main as compose_main
        return compose_main(raw[1:])
    if raw and raw[0] == "deploy":
        try:
            from .deploy_suite import main as deploy_main
        except ImportError:
            from deploy_suite import main as deploy_main
        return deploy_main(raw[1:])
    parser = _parser()
    if raw and raw[0] == "doctor":
        known, remainder = parser.parse_known_args(raw)
    else:
        known = parser.parse_args(raw)
        remainder = []
    try:
        if known.command == "cluster" and known.cluster_command == "init":
            return _cluster_init(known)
        if known.command == "cluster" and known.cluster_command == "show":
            return _cluster_show(known)
        if known.command == "cluster" and known.cluster_command == "configure":
            return _cluster_configure(known)
        if known.command == "doctor":
            return _doctor(known, remainder)
        if known.command == "host" and known.host_command == "check":
            host_args = []
            if known.json:
                host_args.append("--json")
            if known.require_telemetry_disabled:
                host_args.append("--require-telemetry-disabled")
            return spark_doctor.main(host_args)
    except (BootstrapError, ClusterConfigError) as exc:
        print(f"SPARKRING ERROR: {exc}", file=sys.stderr)
        return 2
    parser.error("unsupported command")
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    import os
    raw = list(argv if argv is not None else sys.argv[1:])
    # The opted-in privileged helper (runtime.host.helper): a mutating command
    # from a non-root process goes through the root helper's socket instead of
    # sudo. The helper validates the argv against its fixed allowlist and
    # audits every request in the journal.
    socket_path = os.environ.get("SPARKRING_HELPER_SOCKET")
    if (socket_path and raw and raw[0] in ("up", "down", "recover")
            and not any(flag in raw for flag in ("-h", "--help"))):
        from runtime.host import helper, privilege
        if not privilege.running_as_root():
            try:
                return helper.request(raw, socket_path=socket_path)
            except OSError as error:
                print(f"SparkRing helper: {error}", file=sys.stderr)
                return 2
    root = Path(__file__).resolve().parents[1]
    installation = raw and raw[0] in ("setup", "init", "up", "down", "restart") and not any(a in raw for a in ("-h", "--help"))
    if raw[:2] in (["setup", "show"], ["setup", "storage"]):
        installation = False
    if installation and ((root / "distribution.json").exists() or os.environ.get("SPARKRING_LOG_DIR")):
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from runtime.host import progress
        with progress.run(raw[0], json_output="--json" in raw):
            try:
                result = _main(raw)
            except Exception:
                import traceback
                progress.failure(traceback.format_exc())
                return 2
            print("Command finished." if result == 0 else "Command stopped. See the error above; completed work is recorded.",
                  flush=True, file=sys.stderr if "--json" in raw else sys.stdout)
            return result
    return _main(raw)


if __name__ == "__main__":
    raise SystemExit(main())
