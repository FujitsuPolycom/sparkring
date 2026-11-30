"""HTTP server, page assembly with SHA-256 CSP, auth, and bind guards for ``sparkring dashboard``.

Preserves all read-only and security invariants: DNS-rebinding ``Host`` header
checks (421), loopback-by-default bind with fail-closed refusal of unauthenticated
non-loopback binds, constant-time Basic authentication (``hmac.compare_digest``),
SHA-256 Content-Security-Policy hashes, strict security headers, 8 KiB bounded
manage-mode POST dispatch, and ``SIGHUP`` reload handling.
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import os
from pathlib import Path
import re
import signal
import socket
import sys
import threading
import urllib.parse

from runtime.host.dashboard_collector import Collector
from runtime.host.dashboard_sources import FABRIC_PATH, SITE_PATH, Source, _ip

PAGE = Path(__file__).with_name("dashboard.html")
ASSETS_DIR = Path(__file__).with_name("dashboard_assets")
ASSET_PLACEHOLDERS = (
    ("/* DASHBOARD_CSS */", ASSETS_DIR / "dashboard.css"),
    ("// VIEWER_RATES", Path(__file__).with_name("dashboard_rates.js")),
    ("// DASHBOARD_RING_JS", ASSETS_DIR / "ring.js"),
    ("// DASHBOARD_CHARTS_JS", ASSETS_DIR / "charts.js"),
    ("// DASHBOARD_CARDS_JS", ASSETS_DIR / "cards.js"),
    ("// DASHBOARD_APP_JS", ASSETS_DIR / "app.js"),
)
DEFAULT_PORT = 8090


def page_bytes(path: Path = PAGE) -> tuple[bytes, str]:
    """The page and its Content-Security-Policy: its inline script and style admitted by hash only."""
    text = Path(path).read_text(encoding="utf-8")
    for marker, asset in ASSET_PLACEHOLDERS:
        if marker in text:
            text = text.replace(marker, asset.read_text(encoding="utf-8"), 1)
    policies = []
    for tag, directive in (("script", "script-src"), ("style", "style-src")):
        match = re.search(rf"<{tag}>(.*?)</{tag}>", text, flags=re.S)
        digest = base64.b64encode(hashlib.sha256(match.group(1).encode()).digest()).decode()
        policies.append(f"{directive} 'sha256-{digest}'")
    csp = "; ".join(["default-src 'none'", *policies, "style-src-attr 'unsafe-inline'", "connect-src 'self'",
                     "img-src 'self' data:", "base-uri 'none'", "frame-ancestors 'none'", "form-action 'none'"])
    return text.encode("utf-8"), csp


def host_allowed(header: str | None, names) -> bool:
    """Whether a request's Host header names this server: an IP literal, `localhost` or one of `names`.

    A browser on the LAN that a hostile web page points at the dashboard through DNS
    rebinding sends that page's host name, which is refused. `localhost` is no page's name:
    browsers resolve it to loopback themselves."""
    if not header:
        return False
    host = header.strip()
    if host.startswith("["):
        host = host[1:host.find("]")] if "]" in host else host
    else:
        host = host.rsplit(":", 1)[0] if host.count(":") == 1 else host
    return _ip(host) or host.lower() == "localhost" or host.lower() in names


def make_handler(collector: Collector, page: bytes, csp: str, names=frozenset(), password: str | None = None,
                 manager=None):
    headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
               "X-Frame-Options": "DENY"}
    expected = (None if password is None
                else ("Basic " + base64.b64encode(f"sparkring:{password}".encode("utf-8")).decode("ascii")).encode("utf-8"))

    class Handler(BaseHTTPRequestHandler):
        server_version = "sparkring-dashboard"

        def do_GET(self):
            if not host_allowed(self.headers.get("Host"), names):
                return self._send(421, b"This dashboard answers to its IP address or a name given with --name.\n",
                                  "text/plain; charset=utf-8")
            auth_header = self.headers.get("Authorization")
            auth_ok = (auth_header is not None
                       and hmac.compare_digest(auth_header.encode("utf-8", "replace"), expected)) if expected is not None else True
            if (expected is not None and not auth_ok
                    and not (manager and manager.authenticated(self.headers))):
                self.send_response(401)
                self.send_header("WWW-Authenticate", 'Basic realm="SparkRing dashboard", charset="UTF-8"')
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None
            path, _, query = self.path.partition("?")
            params = {k: v[-1] for k, v in urllib.parse.parse_qs(query).items()}
            if path == "/":
                return self._send(200, page, "text/html; charset=utf-8", {"Content-Security-Policy": csp})
            if path == "/api/status":
                if params.get("viewer") != "passive":   # sparkring dashboard tui --passive
                    collector.mark_viewed()
                try:
                    since = int(params["since"]) if "since" in params else None
                except ValueError:
                    return self._json(400, {"error": "Invalid history cursor"})
                snapshot = collector.snapshot(since=since)
                return self._json(200, {**snapshot, "manage": True} if manager else snapshot)
            if path == "/api/history":
                body = json.dumps(collector.history_snapshot(), separators=(",", ":")).encode()
                extra = {"Vary": "Accept-Encoding"}
                if "gzip" in self.headers.get("Accept-Encoding", ""):
                    body = gzip.compress(body, compresslevel=1, mtime=0)
                    extra["Content-Encoding"] = "gzip"
                return self._send(200, body, "application/json", extra)
            if path == "/api/manage" and manager:
                try:
                    return self._json(200, manager.session(self.headers))
                except PermissionError as error:
                    return self._json(401, {"error": str(error)})
            if path == "/api/refresh":
                accepted = collector.request_runtime(params.get("model", ""))
                return self._json(202 if accepted else 429, {"accepted": accepted})
            if path == "/healthz":
                return self._send(200, b"ok\n", "text/plain")
            return self._send(404, b"not found\n", "text/plain")

        def _refuse(self):
            self._send(405, b"read-only\n", "text/plain", {"Allow": "GET"})

        do_PUT = do_DELETE = do_PATCH = _refuse

        def do_POST(self):
            if manager is None:
                return self._refuse()
            if not host_allowed(self.headers.get("Host"), names):
                return self._json(421, {"error": "Host refused"})
            if not manager.authenticated(self.headers):
                return self._json(401, {"error": "Authentication required"})
            if self.headers.get("Content-Type") != "application/json" or self.headers.get("Transfer-Encoding"):
                return self._json(415, {"error": "Use a bounded JSON request"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 8192:
                    return self._json(413, {"error": "Action request is too large or empty"})
                self.connection.settimeout(15)
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise ValueError("Incomplete request")
                result = manager.dispatch(self.path, self.headers, json.loads(raw))
                return self._json(200, result)
            except PermissionError as error:
                return self._json(403, {"error": str(error)})
            except (ValueError, KeyError, TypeError) as error:
                return self._json(400, {"error": str(error)})
            except OSError as error:
                return self._json(503, {"error": "Helper unavailable: " + str(error)})

        def _json(self, code, value):
            self._send(code, json.dumps(value, separators=(",", ":")).encode(), "application/json")

        def _send(self, code, body, kind, extra=None):
            self.send_response(code)
            for name, value in {**headers, **(extra or {}), "Content-Type": kind,
                                "Content-Length": str(len(body))}.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return Handler


def is_loopback_bind(bind: str) -> bool:
    """Whether ``bind`` names a loopback interface (``127.0.0.0/8``, ``::1``, or ``localhost``)."""
    text = bind.strip()
    if text.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(text).is_loopback
    except ValueError:
        return False


def default_bind(source: Source, *, authenticated: bool = False,
                 allow_unauthenticated_lan: bool = False) -> str:
    """Default listen address: ``127.0.0.1`` unless authentication (``--password-file``) or
    ``--allow-unauthenticated-lan`` is enabled, in which case Node A uses its LAN address
    from the fabric document (else its management address)."""
    if not authenticated and not allow_unauthenticated_lan:
        return "127.0.0.1"
    rows = (source.fabric or {}).get("positions") or []
    if rows and socket.gethostname() == rows[0]["hostname"]:
        return rows[0].get("lan_address") or rows[0].get("address") or "127.0.0.1"
    return "127.0.0.1"


def service_url(fabric_path: Path = FABRIC_PATH, *, authenticated: bool = False,
                allow_unauthenticated_lan: bool = False, site_path: Path = SITE_PATH) -> str:
    """The address of the dashboard service on this Spark, by the service's default bind rule
    (``default_bind``): loopback by default, or Node A's LAN address when authenticated or
    explicitly opted in."""
    source = Source(fabric_path, site_path)
    source.refresh()
    bind = default_bind(source, authenticated=authenticated,
                        allow_unauthenticated_lan=allow_unauthenticated_lan)
    literal = f"[{bind}]" if ":" in bind else bind
    return f"http://{literal}:{DEFAULT_PORT}"


def listen_addresses(bind: str) -> list:
    """The addresses to listen on: `bind`, then 127.0.0.1 unless `bind` is a loopback address or a
    wildcard (0.0.0.0, ::), which already admits loopback connections."""
    try:
        literal = ipaddress.ip_address(bind)
    except ValueError:
        return [bind, "127.0.0.1"]           # a host name: its address is not known here
    if literal.is_loopback or literal.is_unspecified:
        return [bind]
    return [bind, "127.0.0.1"]


def open_servers(addresses, port: int, handler, *, log=None) -> list:
    """One HTTP server per address. The first address is the configured one and its failure raises;
    a later one that cannot be bound (port taken, no such address) costs one line on stderr."""
    servers = []
    for index, address in enumerate(addresses):
        family = socket.AF_INET6 if ":" in address else socket.AF_INET
        server_class = type("DashboardServer", (ThreadingHTTPServer,), {"address_family": family})
        try:
            server = server_class((address, port), handler)
        except OSError as error:
            if index == 0:
                raise
            (log or (lambda line: print(line, file=sys.stderr, flush=True)))(
                f"sparkring dashboard: not listening on {address}:{port} ({error}); "
                f"{addresses[0]}:{port} serves the page")
            continue
        server.daemon_threads = True
        servers.append(server)
    return servers


def url_of(address: str, port: int) -> str:
    return f"http://[{address}]:{port}/" if ":" in address else f"http://{address}:{port}/"


def reload_on_hangup(collector: Collector, signals=signal) -> bool:
    """Make SIGHUP (systemctl reload) re-read the host files at the collector's next cycle; False on
    a platform without SIGHUP. Python's default for SIGHUP ends the process, and systemd counts an
    end by SIGHUP as clean, so a reload before this ran would leave the service stopped: serve
    installs it before anything else."""
    if not hasattr(signals, "SIGHUP"):
        return False
    signals.signal(signals.SIGHUP, lambda number, frame: collector.request_reload())
    return True


def build_manager(args):
    """Validate --manage prerequisites and construct the privileged-helper Manager, or None."""
    if not getattr(args, "manage", False):
        return None
    if not hasattr(os, "geteuid") or os.geteuid() == 0:
        raise ValueError("Dashboard manage mode must run as an unprivileged user")
    if not args.manage_token_file or args.fabric or args.site:
        raise ValueError("Manage mode requires --manage-token-file and this controller's default fabric/site")
    from runtime.host.dashboard_actions import Manager
    return Manager(Path(args.manage_token_file).read_text(encoding="utf-8").strip())


def resolve_password(password_file) -> str | None:
    if not password_file:
        return None
    password = Path(password_file).read_text(encoding="utf-8").strip()
    if not password:
        raise ValueError(f"{password_file} is empty")
    return password


def resolve_bind(args, primary_source: Source, password: str | None) -> str:
    """Resolve and validate the listen address, failing closed for unauthenticated non-loopback binds."""
    allow_unauthenticated_lan = bool(getattr(args, "allow_unauthenticated_lan", False))
    requested_bind = getattr(args, "bind", None) or getattr(args, "host", None)
    if requested_bind:
        if not is_loopback_bind(requested_bind) and password is None and not allow_unauthenticated_lan:
            raise ValueError(
                f"Refusing to bind unauthenticated dashboard to non-loopback address {requested_bind!r}; "
                "configure --password-file PATH or opt in explicitly with --allow-unauthenticated-lan"
            )
        return requested_bind
    return default_bind(primary_source, authenticated=password is not None,
                        allow_unauthenticated_lan=allow_unauthenticated_lan)


def run_servers(collector: Collector, servers: list, placement: list, source_count: int) -> int:
    """Start the collector and secondary listener threads and block serving on the primary listener."""
    stop = threading.Event()
    threading.Thread(target=collector.run, args=(stop,), daemon=True, name="collector").start()
    for server in servers[1:]:
        threading.Thread(target=server.serve_forever, daemon=True, name="listener").start()
    where = " and ".join(url_of(server.server_address[0], server.server_address[1]) for server in servers)
    print(f"SparkRing dashboard on {where} ({', '.join(placement) or 'default priority'}); "
          f"{len(collector.models)} model API(s) from {source_count} fabric(s)", flush=True)
    try:
        servers[0].serve_forever()
    finally:
        stop.set()
    return 0
