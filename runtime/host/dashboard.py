"""``sparkring dashboard``: a read-only web page of one or more SparkRing fabrics and the models they serve.

Public facade and CLI entry point. The implementation is split across focused
sibling modules so each concern stays small and testable while external callers
and tests continue to import from ``runtime.host.dashboard``:

- ``dashboard_client``: single GET-only HTTP egress client (``ReadOnlyClient``)
- ``dashboard_parsers``: pure Prometheus / Flare / runtime-status parsers
- ``dashboard_sources``: read-only host file, external endpoint, and unmanaged-container discovery
- ``dashboard_collector``: periodic snapshot collector and bounded ``HistoryStore``
- ``dashboard_quiet``: quiet-mode holds and low-priority efficiency-core placement
- ``dashboard_server``: HTTP server, Basic Auth, loopback/LAN bind guard, and SHA-256 CSP page assembly
"""
from __future__ import annotations

import argparse
import hmac
from http.server import ThreadingHTTPServer
import os
from pathlib import Path
import sys
import time

from runtime.common import thinking
from runtime.host import dashboard_server as _server
from runtime.host.dashboard_client import (
    HTTP_TIMEOUT, MAX_RESPONSE_BYTES, READ_ACCEPT, READ_PATHS,
    Fetched, NoRedirect, ReadOnlyClient, RequestRefused, _failure_kind, request_url,
)
from runtime.host.dashboard_collector import (
    CLOCK_STEP_SECONDS, FAILED_SECONDS, FILES_SECONDS, HISTORY_DELTA_SAMPLES, HISTORY_DEPLOYMENTS,
    HISTORY_SAMPLES, HISTORY_SECONDS, HISTORY_SPACING, HISTORY_VALUES, MAX_EVENTS,
    METRICS_VIEWED_SECONDS, MODELS_SECONDS, NODE_REPORTS_PATH, NODE_STATUS_PATH, RECOVERY_PATH,
    RUNTIME_REFRESH_SECONDS, SCHEMA, VIEWER_SECONDS, Collector, External, HistoryStore, Model,
)
from runtime.host.dashboard_parsers import (
    COUNTERS, FLARE_COUNTERS, FLARE_GAUGES, FLARE_JSON_KEYS, FLARE_METRICS_PROBLEM, FLARE_SERIES,
    LABEL_ESCAPE_RE, LABEL_RE, LABELS, MODEL_TAIL_WORDS, SETTING_KEYS,
    capacity_from_cache_info, known, layout_label, parse_flare_as_metrics, parse_flare_metrics,
    parse_labels, parse_metrics, read_runtime_status, read_transport, run_name, short_model,
)
from runtime.host.dashboard_quiet import (
    QUIET_HOLDERS, QUIET_LABEL_RE, QUIET_PATH, QUIET_SCHEMA, QUIET_TTL_SECONDS,
    _process_alive, efficiency_cpus, lower_priority, quiet, quiet_hold, quiet_holders_directory,
    quiet_release, quiet_state,
)
from runtime.host.dashboard_server import (
    DEFAULT_PORT, PAGE, default_bind, host_allowed, is_loopback_bind,
    listen_addresses, make_handler, open_servers, page_bytes, reload_on_hangup, url_of,
)
from runtime.host.dashboard_sources import (
    CONTAINER_RE, EXTERNAL_ID_RE, EXTERNAL_KINDS, EXTERNAL_PATH, EXTERNAL_SCHEMA, FABRIC_PATH,
    HOSTNAME_RE, LOG_LINES, MAX_FILE_BYTES, SITE_PATH, SITE_SCHEMA, Source, _ip,
    chat_defaults, deployments_from_site, external_rows, fabric_from_document, log_commands,
    parallelism, read_external, read_json, recovery_findings, rendezvous_head,
    spark_cached_details, start_command, thinking_line, thinking_record, thinking_state,
    unmanaged_groups,
)

__all__ = [
    "CLOCK_STEP_SECONDS", "CONTAINER_RE", "COUNTERS", "Collector", "DEFAULT_PORT",
    "EXTERNAL_ID_RE", "EXTERNAL_KINDS", "EXTERNAL_PATH", "EXTERNAL_SCHEMA", "External",
    "FABRIC_PATH", "FAILED_SECONDS", "FILES_SECONDS", "FLARE_COUNTERS", "FLARE_GAUGES",
    "FLARE_JSON_KEYS", "FLARE_METRICS_PROBLEM", "FLARE_SERIES", "Fetched",
    "HISTORY_DELTA_SAMPLES", "HISTORY_DEPLOYMENTS", "HISTORY_SAMPLES", "HISTORY_SECONDS",
    "HISTORY_SPACING", "HISTORY_VALUES", "HOSTNAME_RE", "HTTP_TIMEOUT", "HistoryStore",
    "LABELS", "LABEL_ESCAPE_RE", "LABEL_RE", "LOG_LINES", "MAX_EVENTS", "MAX_FILE_BYTES",
    "MAX_RESPONSE_BYTES", "METRICS_VIEWED_SECONDS", "MODELS_SECONDS", "MODEL_TAIL_WORDS",
    "Model", "NODE_REPORTS_PATH", "NODE_STATUS_PATH", "NoRedirect", "PAGE",
    "QUIET_HOLDERS", "QUIET_LABEL_RE", "QUIET_PATH", "QUIET_SCHEMA", "QUIET_TTL_SECONDS",
    "READ_ACCEPT", "READ_PATHS", "RECOVERY_PATH", "RUNTIME_REFRESH_SECONDS",
    "ReadOnlyClient", "RequestRefused", "SCHEMA", "SETTING_KEYS", "SITE_PATH",
    "SITE_SCHEMA", "Source", "ThreadingHTTPServer", "VIEWER_SECONDS", "_failure_kind",
    "_ip", "_process_alive", "argparse", "capacity_from_cache_info", "chat_defaults",
    "default_bind", "deployments_from_site", "efficiency_cpus", "external_rows",
    "fabric_from_document", "hmac", "host_allowed", "is_loopback_bind", "known",
    "layout_label", "listen_addresses", "log_commands", "lower_priority", "main",
    "make_handler", "open_servers", "os", "page_bytes", "parallelism",
    "parse_flare_as_metrics", "parse_flare_metrics", "parse_labels", "parse_metrics",
    "quiet", "quiet_hold", "quiet_holders_directory", "quiet_release", "quiet_state",
    "read_external", "read_json", "read_runtime_status", "read_transport",
    "recovery_findings", "reload_on_hangup", "rendezvous_head", "request_url",
    "run_name", "serve", "service_url", "short_model", "spark_cached_details",
    "start_command", "thinking", "thinking_line", "thinking_record", "thinking_state",
    "time", "unmanaged_groups", "url_of",
]


def service_url(fabric_path: Path | None = None, *, authenticated: bool = False,
                allow_unauthenticated_lan: bool = False) -> str:
    """The address of the dashboard service on this Spark, by ``default_bind``."""
    return _server.service_url(
        FABRIC_PATH if fabric_path is None else fabric_path,
        authenticated=authenticated,
        allow_unauthenticated_lan=allow_unauthenticated_lan,
        site_path=SITE_PATH,
    )


def serve(args) -> int:
    """Run the dashboard collector and HTTP server."""
    manager = _server.build_manager(args)
    pairs = list(zip(args.fabric, args.site)) if args.fabric else [(FABRIC_PATH, SITE_PATH)]
    sources = [Source(Path(f), Path(s)) for f, s in pairs]
    collector = Collector(sources, ReadOnlyClient(), quiet_path=Path(args.quiet_file),
                          node_status_path=None if args.no_node_status else NODE_STATUS_PATH,
                          recovery_path=RECOVERY_PATH)
    reload_on_hangup(collector)
    placement = lower_priority(args.cpus)
    collector.cycle()
    auth = _server.resolve_password(args.password_file)
    bind = _server.resolve_bind(args, sources[0], auth)
    page, csp = page_bytes()
    names = frozenset(name.lower() for name in args.name or ())
    servers = open_servers(listen_addresses(bind), args.port,
                           make_handler(collector, page, csp, names, auth, manager))
    return _server.run_servers(collector, servers, placement, len(sources))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="sparkring dashboard", description=(
        "A read-only web page of the fabric's Sparks and the models they serve. It reads host files and "
        "sends GET requests for /metrics, /v1/models and /v1/sparkring/status only: no inference request, "
        "no SSH."))
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("serve", help="collect and serve the page")
    run.add_argument("--bind", "--host", dest="bind",
                     help="listen address (default: 127.0.0.1; with --password-file or --allow-unauthenticated-lan, "
                          "Node A's LAN address); 127.0.0.1 is added unless the address is loopback or a wildcard")
    run.add_argument("--port", type=int, default=DEFAULT_PORT)
    run.add_argument("--fabric", action="append", type=Path, help="fabric document (repeat with --site per fabric)")
    run.add_argument("--site", action="append", type=Path, help="site file written by export")
    run.add_argument("--name", action="append", help="a host name browsers may use for this page")
    run.add_argument("--password-file", help="require HTTP Basic authentication (user sparkring) with this password")
    run.add_argument("--allow-unauthenticated-lan", action="store_true",
                     help="opt in to binding the dashboard on a non-loopback address without --password-file")
    run.add_argument("--manage", action="store_true", help="opt in to authenticated actions through the privileged helper")
    run.add_argument("--manage-token-file", help="file containing the management bearer token (at least 32 characters)")
    run.add_argument("--cpus", help="CPU list to run on, such as 0-4,10-14 (default: the efficiency cores)")
    run.add_argument("--quiet-file", default=str(QUIET_PATH))
    run.add_argument("--no-node-status", action="store_true", help="do not read this host's sparkring-agent status")
    out = commands.add_parser("export", help="write the site file from the deployment records (Node A, sudo)")
    out.add_argument("--output", default=str(SITE_PATH))
    hush = commands.add_parser("quiet", help="pause or resume all requests, for example around a measurement: "
                                             "on/off for an operator; hold/release for a measurement; status")
    hush.add_argument("state", choices=("on", "off", "status", "hold", "release"))
    hush.add_argument("holder", nargs="?", help="release: the holder id that hold printed")
    hush.add_argument("--label", help="hold: the measurement's name, such as serving_ab")
    hush.add_argument("--pid", type=int, help="hold: the measurement's process; the hold lapses when it exits")
    hush.add_argument("--ttl", type=int, default=QUIET_TTL_SECONDS, help="hold: seconds after which the hold lapses")
    hush.add_argument("--quiet-file", default=str(QUIET_PATH))
    commands.add_parser("disable", help="stop the service and keep it off across reboots, setups and upgrades (sudo)")
    commands.add_parser("enable", help="turn the service back on (sudo)")
    external = commands.add_parser("external", help="list, add or remove endpoints served outside the installer, "
                                                    "shown as read-only cards (Node A, sudo for add and remove)")
    external_commands = external.add_subparsers(dest="action", required=True)
    external_commands.add_parser("list", help="print the listed endpoints")
    added = external_commands.add_parser("add", help="add or replace an endpoint by id")
    added.add_argument("id", help="a short lowercase name, such as flare-spark-6")
    added.add_argument("--host", required=True, help="the endpoint's IP address")
    added.add_argument("--port", type=int, required=True)
    added.add_argument("--label", required=True, help="what the card is called, at most 80 characters")
    added.add_argument("--kind", choices=EXTERNAL_KINDS, default="flare",
                       help="flare reads Flare's /metrics series; openai reads /v1/models only (default: flare)")
    added.add_argument("--position", type=int, default=None,
                       help="the ring position of the Spark serving it: the endpoint then appears on the ring "
                            "figure with the ring's own models instead of under Other endpoints")
    removed = external_commands.add_parser("remove", help="remove an endpoint by id")
    removed.add_argument("id")
    external.add_argument("--file", default=str(EXTERNAL_PATH), help=argparse.SUPPRESS)
    from runtime.host import dashboard_tui     # a reader of this service's /api/status; collects nothing
    dashboard_tui.add_parser(commands)
    args = parser.parse_args(argv)
    try:
        if args.command == "tui":
            return dashboard_tui.main(args)
        if args.command == "serve":
            if bool(args.fabric) != bool(args.site) or len(args.fabric or ()) != len(args.site or ()):
                raise ValueError("give --fabric and --site together, once per fabric")
            return serve(args)
        if args.command == "quiet" and args.state == "hold" and not args.label:
            raise ValueError("quiet hold needs --label")
        if args.command == "quiet" and args.state == "release" and not args.holder:
            raise ValueError("quiet release needs the holder id that quiet hold printed")
        if args.command in ("export", "enable", "disable", "external"):
            # Root actions; their module may start systemctl, which the collector never does.
            from runtime.host import dashboard_admin
            if args.command == "external":
                return dashboard_admin.external(args)
            return (dashboard_admin.export(args.output) if args.command == "export"
                    else dashboard_admin.switch(args.command))
        return quiet(args)
    except (ValueError, OSError, RuntimeError) as error:
        print("SparkRing: " + str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
