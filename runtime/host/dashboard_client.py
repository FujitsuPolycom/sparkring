"""Read-only HTTP egress client for ``sparkring dashboard``.

``ReadOnlyClient.get`` is the dashboard's single network egress choke-point:
GET requests without a body, restricted to ``READ_PATHS``, directed only to
addresses named in host files, with redirects disabled (``NoRedirect``),
environment proxies ignored, and a hard response byte cap and deadline.
"""
from __future__ import annotations

import collections
import socket
import threading
import time
import urllib.error
import urllib.request

# The only paths the collector requests: the model list, serving-engine Prometheus metrics,
# and the runtime-status plugin's JSON report. Each is a GET that runs no model.
READ_PATHS = frozenset({"/metrics", "/v1/models", "/v1/sparkring/status"})
READ_ACCEPT = {
    "/metrics": "text/plain",
    "/v1/models": "application/json",
    "/v1/sparkring/status": "application/json",
}
HTTP_TIMEOUT = 2.0
MAX_RESPONSE_BYTES = 8 * 1024 * 1024


class RequestRefused(ValueError):
    """A request the dashboard must never send: not a GET, not a read path, or not a known address."""


def request_url(host, port, path, allowed_hosts) -> str:
    """The URL of one permitted read; RequestRefused for anything else.

    `path` must be exactly one of READ_PATHS (no query, no other path), `host` one of
    `allowed_hosts` (the addresses the host files name) and `port` a TCP port."""
    if path not in READ_PATHS:
        raise RequestRefused(f"the dashboard reads only {', '.join(sorted(READ_PATHS))}, not {path!r}")
    if host not in allowed_hosts:
        raise RequestRefused(f"{host!r} is not an address the fabric document or site file names")
    if type(port) is not int or not 0 < port < 65536:
        raise RequestRefused(f"{port!r} is not a TCP port")
    literal = f"[{host}]" if ":" in host else host
    return f"http://{literal}:{port}{path}"


class Fetched:
    """The outcome of one read: `body` on success, else `failure` (refused, timeout, unreachable,
    http) with `code` for an HTTP error status."""

    def __init__(self, body=None, failure=None, code=None):
        self.body, self.failure, self.code = body, failure, code

    @property
    def ok(self) -> bool:
        return self.failure is None


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """A read endpoint cannot widen the permitted address, port or path by redirecting."""

    def redirect_request(self, request, fp, code, message, headers, newurl):
        return None


class ReadOnlyClient:
    """Sends the collector's GET requests and counts them; the module's only network egress.

    `opener` is a urllib opener; the default ignores proxy settings from the environment, so
    requests to Spark addresses never leave through a proxy."""

    def __init__(self, opener=None, timeout=HTTP_TIMEOUT):
        self.opener = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        self.timeout = timeout
        self.allowed: frozenset = frozenset()
        self.lock = threading.Lock()
        self.requests = collections.Counter()   # path -> requests sent
        self.received = 0                        # response bytes

    def allow(self, hosts) -> None:
        self.allowed = frozenset(hosts)

    def get(self, host, port, path) -> Fetched:
        url = request_url(host, port, path, self.allowed)
        request = urllib.request.Request(url, method="GET", headers={
            "User-Agent": "sparkring-dashboard", "Accept": READ_ACCEPT[path]})
        if request.get_method() != "GET" or request.data is not None:
            raise RequestRefused("the dashboard sends GET requests without a body only")
        with self.lock:
            self.requests[path] += 1
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                deadline = time.monotonic() + self.timeout
                chunks, size = [], 0
                # read1 performs at most one underlying socket read. A peer that
                # drips bytes cannot keep an unbounded read() alive indefinitely.
                while size <= MAX_RESPONSE_BYTES:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("metrics response deadline exceeded")
                    chunk = response.read1(min(65536, MAX_RESPONSE_BYTES + 1 - size))
                    if not chunk:
                        break
                    chunks.append(chunk)
                    size += len(chunk)
                body = b"".join(chunks)
        except urllib.error.HTTPError as error:
            return Fetched(failure="http", code=error.code)
        except urllib.error.URLError as error:
            return Fetched(failure=_failure_kind(error.reason))
        except (TimeoutError, socket.timeout):
            return Fetched(failure="timeout")
        except OSError as error:
            return Fetched(failure=_failure_kind(error))
        with self.lock:
            self.received += len(body)
        if len(body) > MAX_RESPONSE_BYTES:
            return Fetched(failure="too_large")
        return Fetched(body=body)

    def counters(self) -> dict:
        with self.lock:
            return {"requests": dict(self.requests), "received_bytes": self.received}


def _failure_kind(reason) -> str:
    if isinstance(reason, ConnectionRefusedError):
        return "refused"
    if isinstance(reason, (TimeoutError, socket.timeout)):
        return "timeout"
    return "unreachable"
