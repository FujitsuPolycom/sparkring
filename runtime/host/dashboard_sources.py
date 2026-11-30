"""Read-only host file parsers and discovery sources for ``sparkring dashboard``.

Reads the fabric document, exported site file, external endpoint list, host-agent
observations, and recovery findings with bounded file sizes (``MAX_FILE_BYTES``)
and strict identifier/IP validation. Starts no subprocesses and opens no sockets.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import ipaddress
import json
from pathlib import Path
import re
import shlex

from runtime.common import serving, thinking
from runtime.host.dashboard_parsers import run_name
from runtime.host.dashboard_rates import number

SITE_SCHEMA = "sparkring-dashboard-site/v1"
SITE_PATH = Path("/var/lib/sparkring/dashboard/site.json")
# Endpoints served outside the installer (sparkring dashboard external): read-only cards.
EXTERNAL_PATH = Path("/var/lib/sparkring/dashboard/external.json")
EXTERNAL_SCHEMA = "sparkring-dashboard-external/v1"
EXTERNAL_KINDS = ("flare", "openai")
EXTERNAL_ID_RE = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
FABRIC_PATH = Path("/etc/sparkring/fabric/topology.json")
MAX_FILE_BYTES = 1024 * 1024
LOG_LINES = 40
CONTAINER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
HOSTNAME_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9-]{1,63})*")


def read_json(path: Path):
    """A small JSON host file, or raises OSError/ValueError."""
    with open(path, "rb") as stream:
        data = stream.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise ValueError(f"{path} is larger than {MAX_FILE_BYTES} bytes")
    return json.loads(data.decode("utf-8"))


def _ip(value) -> bool:
    try:
        ipaddress.ip_address(str(value))
    except ValueError:
        return False
    return True


def read_external(path) -> list:
    """The endpoints the file at ``path`` lists, validated; [] when the file is absent.

    The document is ``sparkring-dashboard-external/v1``: ``endpoints``, each with an ``id``
    (lowercase letters, digits and hyphens, at most 40 characters, distinct), a ``label`` (at most 80
    characters), a ``kind`` (``flare`` or ``openai``), a ``host`` (an IP address), a ``port`` and an
    optional ``position``: the ring position of the Spark that serves it, which places the endpoint on
    the ring figure among the ring's own models. Raises ValueError for a document that is not of that
    form."""
    try:
        document = read_json(Path(path))
    except FileNotFoundError:
        return []
    return external_rows(document, path)


def external_rows(document, path="external list") -> list:
    """The validated endpoints of an external-list ``document`` (read_external's rules); ``path`` names it in errors."""
    if not isinstance(document, dict) or document.get("schema") != EXTERNAL_SCHEMA:
        raise ValueError(f"{path}: expected {EXTERNAL_SCHEMA}")
    rows = document.get("endpoints")
    if not isinstance(rows, list):
        raise ValueError(f"{path}: endpoints must be a list")
    out, seen = [], set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{path}: each endpoint is an object")
        identifier = row.get("id")
        if not isinstance(identifier, str) or not EXTERNAL_ID_RE.fullmatch(identifier) or identifier in seen:
            raise ValueError(f"{path}: endpoint id {identifier!r} is not a distinct short lowercase name")
        label = row.get("label")
        if not isinstance(label, str) or not label.strip() or len(label) > 80:
            raise ValueError(f"{path}: endpoint {identifier} needs a label of at most 80 characters")
        kind = row.get("kind", "openai")
        if kind not in EXTERNAL_KINDS:
            raise ValueError(f"{path}: endpoint {identifier} kind must be one of {', '.join(EXTERNAL_KINDS)}")
        host, port = row.get("host"), row.get("port")
        if not isinstance(host, str) or not _ip(host):
            raise ValueError(f"{path}: endpoint {identifier} host must be an IP address")
        if not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535:
            raise ValueError(f"{path}: endpoint {identifier} port must be 1 to 65535")
        entry = {"id": identifier, "label": label.strip(), "kind": kind, "host": host, "port": port}
        position = row.get("position")
        if position is not None:
            if not isinstance(position, int) or isinstance(position, bool) or position < 0:
                raise ValueError(f"{path}: endpoint {identifier} position must be a ring position, 0 or more")
            entry["position"] = position
        seen.add(identifier)
        out.append(entry)
    return out


def fabric_from_document(document: dict) -> dict:
    """The parts of a sparkring-fabric/v1 document the dashboard uses; ValueError when unusable.

    The full validator (runtime.common.fabric_document.validate) also checks every port and
    cable. The dashboard retains cable address ownership to resolve repeated rendezvous
    addresses without assuming that neighbouring containers belong to one model."""
    if not isinstance(document, dict) or document.get("schema") != "sparkring-fabric/v1":
        raise ValueError("not a sparkring-fabric/v1 document")
    size, positions, shape = document.get("size"), document.get("positions"), document.get("shape")
    if shape not in ("cycle", "path", "pair") or not isinstance(size, int) or size < 2 \
            or not isinstance(positions, list) or len(positions) != size:
        raise ValueError("the fabric document's shape, size and positions do not agree")
    rows = []
    for index, row in enumerate(positions):
        if not isinstance(row, dict) or row.get("position") != index:
            raise ValueError(f"position {index} is missing or out of order")
        hostname = row.get("hostname")
        if not isinstance(hostname, str) or not HOSTNAME_RE.fullmatch(hostname):
            raise ValueError(f"position {index} has no usable hostname")
        address = (row.get("management") or {}).get("address")
        addresses = [address, row.get("lan_address")]
        for port in (row.get("ports") or {}).values():
            for function in (port.get("functions") or {}).values():
                addresses.append(str(function.get("address") or "").split("/")[0])
        neighbors = []
        for port in (row.get("ports") or {}).values():
            peer = port.get("peer") or {}
            remote_position = peer.get("position")
            if type(remote_position) is not int or not 0 <= remote_position < size:
                continue
            remote_port = (positions[remote_position].get("ports") or {}).get(str(peer.get("port")), {})
            for function in (remote_port.get("functions") or {}).values():
                remote_address = str(function.get("address") or "").split("/")[0]
                if _ip(remote_address):
                    neighbors.append({"position": remote_position, "address": remote_address})
        rows.append({"position": index, "hostname": hostname, "node_id": row.get("node_id"),
                     "neighbors": neighbors, "ports": row.get("ports") or {},
                     "addresses": [a for a in addresses if _ip(a)],
                     "address": address if _ip(address) else None,
                     "lan_address": row.get("lan_address") if _ip(row.get("lan_address")) else None})
    verified = document.get("verified")
    return {"id": document.get("id") if isinstance(document.get("id"), str) else None,
            "cluster": document.get("cluster") if isinstance(document.get("cluster"), str) else None,
            "shape": shape, "closed": shape == "cycle", "size": size, "positions": rows,
            "verified": verified.get("result") if isinstance(verified, dict) else None}


def spark_cached_details(document):
    """Allow-listed optional node facts; never collect hardware data for the viewer."""
    gpu = document.get("gpu") or {}
    gpu = {k: gpu[k] for k in ("memory_used_bytes", "memory_total_bytes", "temperature_c")
           if isinstance(gpu, dict) and number(gpu.get(k)) and gpu[k] >= 0}
    control = document.get("control")
    links = document.get("links", control.get("peers", []) if isinstance(control, dict) else [])
    links = links if isinstance(links, list) else []
    links = [{k: row[k][:128] if isinstance(row[k], str) else row[k] for k in ("netdev", "carrier", "operstate")
              if isinstance(row.get(k), (str, bool))} for row in links[:16] if isinstance(row, dict)]
    containers = document.get("containers") or []
    containers = containers if isinstance(containers, list) else []
    containers = [{k: row[k][:128] for k in ("name", "state", "health") if isinstance(row.get(k), str)}
                  for row in containers[:32] if isinstance(row, dict)]
    return {"gpu": gpu, "links": links, "containers": containers}


def deployments_from_site(site: dict, size: int) -> list:
    """The deployments of a sparkring-dashboard-site/v1 file, checked against the fabric's size.

    A row that names positions outside the fabric, an unusable API address or port, or a
    container name with characters a shell would interpret is left out. Generic container
    deployments (``engine: "generic"``) may omit ``api_host`` and ``api_port`` when they
    run without an HTTP server."""
    if not isinstance(site, dict) or site.get("schema") != SITE_SCHEMA:
        raise ValueError(f"not a {SITE_SCHEMA} file")
    rows = []
    for row in site.get("deployments") or []:
        if not isinstance(row, dict):
            continue
        positions = row.get("positions")
        port = row.get("api_port")
        raw_engine = row.get("engine")
        engine = (
            raw_engine.strip().lower()
            if isinstance(raw_engine, str) and raw_engine.strip().lower() in ("vllm", "sglang", "generic", "flare")
            else None
        )
        if not (isinstance(positions, list) and positions and all(type(p) is int and 0 <= p < size for p in positions)
                and len(set(positions)) == len(positions)):
            continue
        api_host = row.get("api_host")
        process_only_generic = engine == "generic" and api_host is None and port is None
        if not process_only_generic:
            if not _ip(api_host) or type(port) is not int or not 0 < port < 65536:
                continue
        containers = [c for c in row.get("containers") or [] if isinstance(c, dict)
                      and type(c.get("position")) is int and isinstance(c.get("name"), str)
                      and CONTAINER_RE.fullmatch(c["name"])]
        entry = {"id": str(row.get("id") or run_name(positions)), "deployment_id": row.get("deployment_id"), "profile": row.get("profile"),
                 "checkpoint": row.get("checkpoint"), "serving": row.get("serving"),
                 "settings": row.get("settings"),
                 "model": row.get("model"), "positions": positions, "api_host": api_host,
                 "api_port": port, "display_url": row.get("display_url"),
                 "stopped": bool(row.get("stopped")), "containers": containers,
                 **{key: row[key] for key in ("stopped_at", "serving_at")
                    if number(row.get(key)) and row[key] > 0}}
        if engine is not None:
            entry["engine"] = engine
        if isinstance(row.get("health_url"), str) and row["health_url"].startswith(("http://", "https://")):
            entry["health_url"] = row["health_url"][:512]
        if isinstance(row.get("parallelism"), dict):
            entry["parallelism"] = {
                k: v for k, v in row["parallelism"].items()
                if k in ("tp", "pp", "dp", "ep", "dcp") and type(v) is int and 1 <= v <= 65535
            }
        rows.append(entry)
    return rows


@lru_cache(maxsize=128)
def thinking_record(profile, checkpoint):
    """Resolve shipped thinking records once per profile/checkpoint, without host access."""
    try:
        return thinking.of(profile, checkpoint)
    except (OSError, ValueError, KeyError):
        return None


def chat_defaults(row, settings):
    """Observed runtime kwargs take precedence over launch facts and saved settings, even when empty."""
    for source in (settings or {}, row.get("launch") or {}, row.get("settings") or {}):
        value = source.get("default_chat_template_kwargs")
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                continue
        if isinstance(value, dict):
            return value
    return None


def thinking_state(row, settings):
    """Effective thinking and provenance from observations, then saved/profile defaults."""
    unmanaged = row.get("unmanaged")
    profile, checkpoint = row.get("profile"), row.get("checkpoint")
    record = None if unmanaged or not isinstance(profile, str) or (
        checkpoint is not None and not isinstance(checkpoint, str)) else thinking_record(profile, checkpoint)
    if not unmanaged and record is None:
        return None
    kwargs = chat_defaults(row, settings)
    chosen = {}
    enabled = False
    if kwargs is None:
        chosen = serving.effective(profile, row.get("serving"), checkpoint) if not unmanaged else {}
    else:
        off = record and record["off"]
        enabled = bool(off) and all(kwargs.get(k) is True for k in off)
        if (off and all(kwargs.get(k) == v for k, v in off.items())
                or (unmanaged or record["name"] == "deepseek-v41-encoder") and (
                    kwargs.get("enable_thinking") is False or kwargs.get("thinking") is False
                    or kwargs.get("reasoning_effort") == "none")):
            chosen = {"thinking": "off"}
        elif kwargs.get("reasoning_effort") is not None and (
                unmanaged or thinking.accepts(record, kwargs["reasoning_effort"])):
            chosen = {"reasoning_effort": kwargs["reasoning_effort"]}
        elif unmanaged and (kwargs.get("enable_thinking") is True or kwargs.get("thinking") is True):
            chosen = {"thinking": "on"}
    if unmanaged:
        return {"thinking": chosen.get("thinking", "on" if "reasoning_effort" in chosen else "unknown"),
                "level": chosen.get("reasoning_effort"), "chosen": bool(chosen), "levels": [],
                "model": {"thinking": "unknown", "level": None}}
    state = thinking.deployment_default(record, chosen)
    if enabled and state["thinking"] != "off":
        state.update(thinking="on", chosen=True)
    return state


def thinking_line(row, settings):
    """Shared display text; unknown installed checkpoints have no line."""
    state = thinking_state(row, settings)
    return thinking.deployment_text(state) if state else None


def rendezvous_head(fabric, container, observed):
    """Resolve a master to a Spark, preferring ownership on the worker's cable.

    Unique fabric/host addresses also identify masters reached through relays.
    Legacy reports without address ownership may use a single observed rank zero;
    multiple possible owners are never combined into an invented distributed run.
    """
    master = container.get("master_addr")
    positions = {p["position"]: p for p in fabric["positions"]}
    local = positions[container["position"]]
    owners = {p["position"] for p in positions.values()
              if master in p.get("addresses", [p.get("address")])
              or master == p.get("hostname")}
    if container.get("node_rank") == 0:
        return container["position"] if not owners or container["position"] in owners else None
    neighbors = {n["position"] for n in local.get("neighbors", []) if n["address"] == master}
    if len(neighbors) == 1:
        return next(iter(neighbors))
    if len(owners) == 1:
        return next(iter(owners))
    if owners or neighbors:
        return None
    heads = {c["position"] for c in observed if c.get("node_rank") == 0
             and (c.get("engine"), c.get("master_addr"), c.get("master_port")) ==
                 (container.get("engine"), master, container.get("master_port"))}
    return next(iter(heads)) if len(heads) == 1 else None


def parallelism(facts):
    """Display only parallel sizes present in the public launch facts."""
    return " / ".join(f"{k.upper()}{facts[k]}" for k in ("tp", "ep", "dcp", "pp", "dp") if k in facts)


def unmanaged_groups(fabric, documents, deployments, now):
    """Join fresh launch facts by head Spark, or GPU jobs by image and rendezvous."""
    from runtime.host.node_containers import MAX_CONTAINERS, thinking_kwargs
    groups, observed = {}, []
    known = {(c["position"], c["name"]) for row in deployments if not row["stopped"] for c in row["containers"]}
    for position in fabric["positions"]:
        candidates = [d for d in documents if isinstance(d, dict) and d.get("node_id") == position.get("node_id")
                      and position.get("node_id")]
        candidates = [d for d in candidates if number(d.get("observed_at"))]
        if not candidates:
            continue
        doc = max(candidates, key=lambda d: d["observed_at"])
        interval = doc.get("interval_seconds")
        interval = min(3600, max(30, interval)) if number(interval) else 30
        if not -5 <= now - doc["observed_at"] <= max(90, interval * 2 + 30):
            continue
        rows = doc.get("model_containers")
        for container in rows[:MAX_CONTAINERS] if isinstance(rows, list) else []:
            if not isinstance(container, dict) or container.get("managed") is not False:
                continue
            name = container.get("name")
            if not isinstance(name, str) or not CONTAINER_RE.fullmatch(name) or (position["position"], name) in known:
                continue
            # Revalidate the small public fact schema, including numeric types.
            c = {k: container[k][:512] for k in ("image", "image_id", "engine", "served_model", "master_addr", "api_bind")
                 if isinstance(container.get(k), str)}
            c.update({k: container[k] for k in ("tp", "ep", "pp", "dp", "dcp", "nnodes", "node_rank", "master_port", "api_port")
                      if type(container.get(k)) is int and (0 if k == "node_rank" else 1) <= container[k] <= 65535})
            c.update(name=name, position=position["position"], headless=container.get("headless") is True)
            kwargs = thinking_kwargs(container.get("default_chat_template_kwargs"))
            if kwargs is not None:
                c["default_chat_template_kwargs"] = kwargs
            master = c.get("master_addr")
            if master:
                try:
                    parsed = ipaddress.ip_address(master)
                    master = None if parsed.is_loopback or parsed.is_unspecified else str(parsed)
                except ValueError:
                    master = master.lower().rstrip(".")
                    if master == "localhost":
                        master = None
            c["master_addr"] = master
            observed.append(c)
    for c in observed:
        head = rendezvous_head(fabric, c, observed) if c.get("master_addr") and c.get("master_port") else None
        key = (("gpu-job", c.get("image_id") or c.get("image"), c["master_addr"], c["master_port"])
               if c.get("engine") == "unknown" and c.get("master_addr") and c.get("master_port") else
               (c.get("engine"), "head", head, c["master_port"]) if head is not None else
               ("single", c["position"], c["name"]))
        groups.setdefault(key, []).append(c)
    result = []
    for key, containers in groups.items():
        containers.sort(key=lambda c: (c.get("node_rank", 65536), c["position"], c["name"]))
        positions = sorted({c["position"] for c in containers})
        ranks = {c["node_rank"] for c in containers if "node_rank" in c}
        expected = max([c.get("nnodes", 1) for c in containers] + [max(ranks, default=0) + 1])
        heads = [c for c in containers if c.get("engine") in ("vllm", "sglang", "flare")
                 and c.get("node_rank", 0 if expected == 1 else -1) == 0 and not c["headless"]]
        head = heads[0] if len(heads) == 1 else None
        info = head or containers[0]
        head_position = head["position"] if head else None
        head_spark = next((p for p in fabric["positions"] if p["position"] == head_position), {})
        bind = (head or {}).get("api_bind")
        loopback = bind in ("127.0.0.1", "::1", "localhost")
        host = (head_spark.get("address") if not bind or bind in ("0.0.0.0", "::") else
                bind if bind in head_spark.get("addresses", [head_spark.get("address")]) else None)
        complete = len(ranks) == expected and len(positions) >= expected
        if expected == 1:
            complete = True
        summary = (None if complete else
                   "head Spark not reporting" if info.get("engine") == "flare" and 0 not in ranks
                   else f"incomplete: {len(positions)} of {expected} Sparks reporting")
        digest = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20]
        result.append({"id": "unmanaged-" + digest, "unmanaged": True, "model": head.get("served_model") if head else None,
                       "positions": positions, "head_position": head_position, "api_host": host,
                       "api_port": head.get("api_port") if head and host else None,
                       "head_port": head.get("api_port") if head else None, "api_local": loopback,
                       "stopped": False, "containers": containers, "launch": info,
                       "expected_sparks": expected, "group_note": summary,
                       "stopped_records": [r for r in deployments if r["stopped"] and set(r["positions"]) & set(positions)]})
    return result


class Source:
    """One fabric's host files: its fabric document and its site file, re-read when they change."""

    def __init__(self, fabric_path: Path, site_path: Path):
        self.fabric_path, self.site_path = Path(fabric_path), Path(site_path)
        self.stamps = None
        self.fabric = None
        self.deployments: list = []
        self.problem = None
        self.display_name = None

    def _stamp(self, path):
        """(device, inode, modification time, size): a file replaced by rename gets another inode
        even when its time and size repeat."""
        try:
            stat = path.stat()
            return (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)
        except OSError:
            return None

    def refresh(self, force: bool = False) -> bool:
        """Re-read both files when either one's stamp changed, or when `force`; True when they were
        re-read."""
        stamps = (self._stamp(self.fabric_path), self._stamp(self.site_path))
        if stamps == self.stamps and not force:
            return False
        self.stamps = stamps
        self.display_name = None
        try:
            self.fabric = fabric_from_document(read_json(self.fabric_path))
        except (OSError, ValueError) as error:
            self.fabric, self.deployments = None, []
            self.problem = f"fabric document {self.fabric_path}: {error}"
            return True
        try:
            site = read_json(self.site_path)
            self.deployments = deployments_from_site(site, self.fabric["size"])
            from runtime.host import ring_name
            if site.get("display_name") is not None:
                self.display_name = ring_name.validate(site["display_name"])
            self.problem = None
        except FileNotFoundError:
            self.deployments = []
            self.problem = (f"no site file at {self.site_path}; on Node A, sudo sparkring dashboard export "
                            "writes it from the deployment records")
        except (OSError, ValueError) as error:
            self.deployments = []
            self.problem = f"site file {self.site_path}: {error}"
        return True

    def ring_id(self) -> str:
        cluster = (self.fabric or {}).get("cluster") or "fabric"
        return "ring-" + re.sub(r"[^A-Za-z0-9_.-]", "-", cluster)[:40]


def recovery_findings(path: Path) -> dict:
    """{deployment directory name: {state, summary, next_action, checked_at, enabled}} from the
    recovery timer's sparkring-recovery/v1 record; empty when it is absent or unreadable."""
    try:
        document = read_json(path)
    except (OSError, ValueError):
        return {}
    if not isinstance(document, dict) or document.get("schema") != "sparkring-recovery/v1":
        return {}
    found = {}
    for directory, record in (document.get("deployments") or {}).items():
        if not isinstance(record, dict):
            continue
        finding = record.get("finding") if isinstance(record.get("finding"), dict) else {}
        found[Path(str(directory)).name] = {
            "state": finding.get("state"), "summary": finding.get("summary"),
            "next_action": finding.get("next_action"), "checked_at": record.get("checked_at"),
            "enabled": record.get("enabled", True), "stopped": bool(record.get("stopped")),
            "telemetry": finding.get("telemetry")}
    return found


def start_command(row):
    """Name the saved deployment, including inactive records that share a slice."""
    if row.get("unmanaged"):
        return None
    profile, identity = row.get("profile"), row.get("id", "")
    if isinstance(profile, str) and profile and (identity == profile or identity.startswith(profile + "-")):
        command = ["sudo", "sparkring", "up", profile]
        instance = identity[len(profile):].removeprefix("-")
        if instance:
            command += ["--instance", instance]
    else:
        command = ["sudo", "sparkring", "up", "--on", ",".join(map(str, row["positions"]))]
    return shlex.join(command)


def log_commands(hostname, container) -> dict:
    """How the operator prints a model's log on demand: the commands, not their output.

    The dashboard holds no SSH key and no Docker access; the operator runs these on the
    head Spark with their own login, so nothing reads a log unless someone asks."""
    if not container:
        return {"enabled": False, "host": hostname, "commands": []}
    return {"enabled": True, "host": hostname, "commands": [f"sudo docker logs -f --tail {LOG_LINES} {container}"]}
