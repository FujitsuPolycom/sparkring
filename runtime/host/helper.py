"""The privileged helper: one narrow, audited root path for the mutating commands.

Mutating commands (``up``, ``down``, ``recover``, ``install``) change the
host or start serving, so they run as root today, through the operator's
sudo. The helper replaces that blanket sudo with a root systemd service
(``sparkring-helper.service``, socket-activated on
``/run/sparkring/helper.sock``, group ``sparkring``, mode 0660):

- A member of the ``sparkring`` group connects and sends one JSON request
  line: ``{"argv": [...]}``.
- The service reads the peer's credentials from the kernel (root or a member
  of the ``sparkring`` group), validates the argv against a fixed allowlist
  (``COMMANDS``) — no shell, no free-form command — runs
  ``/usr/bin/sparkring <argv>`` as its child and streams the child's output
  back as JSON lines.
- Every request writes one audit line to the service's standard output,
  which the journal keeps: time, peer uid, argv, exit status.

Nothing is enabled by the package: an operator opts in with
``systemctl enable --now sparkring-helper.socket``. Without the socket the
commands keep their present behavior (sudo). The validation grammar and the
protocol run on any host, so they are CPU-tested here; the unit wiring needs
a Spark to confirm.
"""
from __future__ import annotations

import json
import re
import socket
import struct
import subprocess
import sys
import threading
import time

SOCKET_PATH = "/run/sparkring/helper.sock"
SPARKRING = "/usr/bin/sparkring"
PROTOCOL = "sparkring-helper/v1"
# One request line; a larger request is refused before anything runs.
LINE_LIMIT = 1 << 20
REQUEST_TIMEOUT = 15.0
EXEC_TIMEOUT = 3600
# Cap retained output per stream (stdout/stderr) so a runaway child cannot OOM the host.
MAX_STREAM_BYTES = 1 << 20
TRUNCATION_MARKER = "\n[sparkring-helper: output truncated after byte limit]\n"

# A profile or instance name, and an arc such as 0,1 or 2-3, as values.
PROFILE = ("re", re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}"))
# The allowed argv shapes, in the order the commands document them. A request
# matches one shape exactly: every token matches, nothing is left over, and
# argparse's flag reordering is not granted. Widening this table is a
# reviewed change, because each shape grants root execution of itself.
COMMANDS = (
    ("recover", "--auto"),
    ("up", PROFILE, "--execute"),
    ("up", "--execute"),
    ("down", PROFILE, "--execute"),
    ("down", "--execute"),
)


def validate(argv) -> None:
    """Refuse any argv the allowlist does not name exactly, with the reason."""
    if (not isinstance(argv, list) or not argv
            or not all(isinstance(item, str) and item for item in argv)):
        raise ValueError("the request's argv must be a non-empty list of strings")
    for shape in COMMANDS:
        if _matches(argv, shape):
            return
    from runtime.host import action_commands
    if action_commands.allowed(argv):
        return
    raise ValueError("the helper runs only: " + "; ".join(_shape_text(shape) for shape in COMMANDS))


def _matches(argv, shape) -> bool:
    if len(argv) != len(shape):
        return False
    for token, pattern in zip(argv, shape):
        # A plain string matches literally; ("re", REGEX) matches one value.
        if isinstance(pattern, str):
            if token != pattern:
                return False
        elif not pattern[1].fullmatch(token):
            return False
    return True


def _shape_text(shape) -> str:
    return " ".join(token[1].pattern if isinstance(token, tuple) else token for token in shape)


def audit_line(peer_uid, argv, exit_code) -> str:
    """The one journal line every request produces."""
    return json.dumps({"schema": PROTOCOL, "time": time.time(), "peer_uid": peer_uid,
                       "argv": argv, "exit": exit_code})


def _bound_text(text: str | None, max_bytes: int = MAX_STREAM_BYTES) -> str:
    if not text:
        return ""
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= max_bytes:
        return text
    return raw[:max_bytes].decode("utf-8", errors="ignore") + TRUNCATION_MARKER


def _run_bounded(argv, *, argv0=SPARKRING, timeout=EXEC_TIMEOUT, max_bytes=MAX_STREAM_BYTES):
    """Run ``[argv0, *argv]`` draining stdout and stderr concurrently with a strict byte cap per stream."""
    command = [argv0, *argv]
    proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    captured = {"out": bytearray(), "err": bytearray()}
    truncated = {"out": False, "err": False}

    def drain(pipe, key):
        try:
            while True:
                chunk = pipe.read(4096)
                if not chunk:
                    break
                remaining = max_bytes - len(captured[key])
                if remaining > 0:
                    captured[key].extend(chunk[:remaining])
                    if len(chunk) > remaining:
                        truncated[key] = True
                else:
                    truncated[key] = True
        finally:
            pipe.close()

    threads = [
        threading.Thread(target=drain, args=(proc.stdout, "out"), daemon=True),
        threading.Thread(target=drain, args=(proc.stderr, "err"), daemon=True),
    ]
    for thread in threads:
        thread.start()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        for thread in threads:
            thread.join(timeout=5)
        raise
    for thread in threads:
        thread.join()
    stdout = captured["out"].decode("utf-8", errors="replace") + (TRUNCATION_MARKER if truncated["out"] else "")
    stderr = captured["err"].decode("utf-8", errors="replace") + (TRUNCATION_MARKER if truncated["err"] else "")
    return subprocess.CompletedProcess(command, proc.returncode, stdout, stderr)


def serve(connection: socket.socket, *, spawn=None, argv0=SPARKRING, out=None, max_bytes=MAX_STREAM_BYTES):
    """Handle one connection: validate, run, stream, audit; never raises to the socket.

    Each response is one JSON line: ``{"type": "output", "stream":
    "out"|"err", "text": ...}`` for the child's output, then ``{"type":
    "exit", "code": N}`` (with ``"error"`` when the request itself was
    refused or the child could not start).
    """
    stream = out or sys.stdout
    run = spawn or (lambda argv: _run_bounded(argv, argv0=argv0, timeout=EXEC_TIMEOUT, max_bytes=max_bytes))
    peer_uid = None
    argv = None
    try:
        connection.settimeout(REQUEST_TIMEOUT)
        peer_uid = _peer_uid(connection)
        request = json.loads(_readline(connection))
        argv = request["argv"]
        validate(argv)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        try:
            _send(connection, {"type": "exit", "code": 2, "error": str(error)})
        except OSError:
            pass
        finally:
            print(audit_line(peer_uid, argv, 2), file=stream, flush=True)
        return
    try:
        result = run(argv)
        code, error = result.returncode, None
        for name, raw_text in (("out", result.stdout), ("err", result.stderr)):
            text = _bound_text(raw_text, max_bytes=max_bytes) if spawn is not None else (raw_text or "")
            for start in range(0, len(text), 4096):
                _send(connection, {"type": "output", "stream": name, "text": text[start:start + 4096]})
    except (OSError, subprocess.SubprocessError) as exc:
        code, error = 2, str(exc)
    try:
        _send(connection, {"type": "exit", "code": code, **({"error": error} if error else {})})
    except OSError:
        pass
    finally:
        print(audit_line(peer_uid, argv, code), file=stream, flush=True)


def _peer_uid(connection: socket.socket):
    """The connecting process's uid, from the kernel's peer credentials (Linux)."""
    if not hasattr(socket, "SO_PEERCRED"):
        return None
    try:
        _, uid, _ = struct.unpack("3i", connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    except OSError:
        return None
    return uid


def _readline(connection: socket.socket) -> bytes:
    data = bytearray()
    while b"\n" not in data:
        chunk = connection.recv(65536)
        if not chunk:
            break
        data += chunk
        if len(data) > LINE_LIMIT:
            raise ValueError("the request line is too long")
    return bytes(data.split(b"\n", 1)[0])


def _send(connection: socket.socket, document: dict) -> None:
    connection.sendall(json.dumps(document).encode() + b"\n")


def request(argv, *, socket_path: str = SOCKET_PATH, timeout: float = 7200.0, capture=False):
    """Run ``argv`` through the helper; return the child's exit status.

    The caller stays unprivileged. Output arrives as the helper sends it, so
    a long installation shows its progress; the client's timeout outlives a
    model load, which can take thirty minutes.
    """
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    connection.settimeout(timeout)
    connection.connect(socket_path)
    connection.sendall(json.dumps({"argv": list(argv)}).encode() + b"\n")
    # One buffered reader for the whole reply: a single receive can carry
    # several lines (the last output and the exit), and none may be dropped.
    reader = connection.makefile("rb")
    code = 1
    output = {"stdout": "", "stderr": ""}
    while True:
        line = reader.readline(LINE_LIMIT + 1)
        if not line:
            break
        if len(line) > LINE_LIMIT:
            raise ValueError("a helper reply line is too long")
        document = json.loads(line)
        if document.get("type") == "output":
            if capture:
                key = "stdout" if document.get("stream") == "out" else "stderr"
                output[key] = (output[key] + document["text"])[-262144:]
            else:
                print(document["text"], end="", file=sys.stdout if document.get("stream") == "out" else sys.stderr)
        elif document.get("type") == "exit":
            code = int(document.get("code", 1))
            if document.get("error"):
                if capture:
                    output["stderr"] += document["error"]
                else:
                    print("sparkring helper: " + document["error"], file=sys.stderr)
            break
    reader.close()
    connection.close()
    return {"code": code, **output} if capture else code
