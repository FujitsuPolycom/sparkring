"""One-time local worker preparation when no usable SSH service exists."""
import json
from pathlib import Path
import re
import subprocess
import time

from runtime.host import control, control_node, node


def gpu_containers(run=subprocess.run):
    """Running containers that requested GPUs, as (id, name) pairs."""
    ids = node.call(["docker", "ps", "-q"], run=run).stdout.split()
    if not ids:
        return []
    rows = json.loads(node.call(["docker", "inspect", *ids], run=run).stdout)
    return [(row["Id"], row["Name"].lstrip("/")) for row in rows if row["HostConfig"].get("DeviceRequests")]


def dhcp_without_lease(connection, interface, *, run=subprocess.run):
    """Whether ``connection`` on ``interface`` asks for DHCP and holds no IPv4 address.

    Factory Spark images give each fabric port a DHCP connection. A direct
    cable has no DHCP server, so NetworkManager fails such a connection when
    its DHCP timeout expires, removes the port's addresses and retries later:
    the port's link-local address exists only while an attempt lasts.
    """
    method = node.call(["nmcli", "-g", "ipv4.method", "connection", "show", connection], run=run).stdout.strip()
    if method != "auto":
        return False
    rows = json.loads(node.call(["ip", "-j", "-4", "addr", "show", "dev", interface], run=run).stdout)
    return not any(row.get("addr_info") for row in rows)


def _wait_link_local(interface, run):
    for _ in range(20):
        addresses = json.loads(node.call(["ip", "-j", "-6", "addr", "show", "dev", interface], run=run).stdout)
        if any(a["scope"] == "link" and not a.get("tentative") for row in addresses for a in row.get("addr_info", [])):
            return
        time.sleep(0.5)
    raise ValueError(f"{interface}: IPv6 link-local address did not become ready")


def prepare(public_key, *, run=subprocess.run, interfaces=None, stop=None, link_local=None, dhcp=None):
    """Prepare fabric ports for discovery.

    Bringing up an unconfigured RDMA port requires that no GPU job or RDMA user is
    running; containers without GPUs (tools, registries) do not matter. When GPU
    containers are running, ``stop(names)`` is asked for approval; approved
    containers are stopped, never removed.

    Discovery uses IPv6 link-local addresses. An existing fabric connection
    without one (for example manual IPv4 with IPv6 disabled) gets IPv6
    link-local added to that same connection after ``link_local(name)``
    approves; its IPv4 addresses and MTU are kept. A connection that asks for
    DHCP and has no lease (see dhcp_without_lease) switches to IPv6
    link-local only after ``dhcp(name)`` approves, so the port keeps its
    address.
    """
    if not re.fullmatch(r"ssh-ed25519 [A-Za-z0-9+/=]+(?: [^\r\n]*)?", public_key.strip()):
        raise ValueError("Use Node A's Ed25519 public key")
    def idle():
        busy = gpu_containers(run)
        if busy and stop is not None:
            stop([name for _, name in busy])
            for ident, _ in busy:
                node.call(["docker", "stop", "--time", "60", ident], run=run)
            busy = gpu_containers(run)
        if busy:
            names = ", ".join(name for _, name in busy)
            raise ValueError(f"GPU containers are running ({names}). Stop them (docker stop NAME) or rerun with "
                             "--stop-workloads, then repeat setup")
        gpu = node.call(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], run=run).stdout.strip()
        if gpu:
            raise ValueError("A GPU job outside containers is running; stop it before preparing fabric ports")
        # Each port always has kernel-owned management queue pairs (GSI/SMI,
        # no pid); only queue pairs owned by a process are RDMA users.
        users = sorted({row.get("comm", "?") for row in json.loads(node.call(["rdma", "-j", "resource", "show", "qp"], run=run).stdout)
                        if row.get("pid") is not None})
        if users:
            raise ValueError("Stop RDMA users before preparing fabric ports: " + ", ".join(users))

    if interfaces is None:
        interfaces = sorted({p.name for d in Path("/sys/class/infiniband").iterdir() for p in (d / "device/net").iterdir()})
    if len(interfaces) != 4:
        raise ValueError("Worker preparation expects four ConnectX RDMA functions")
    for interface in interfaces:
        control.netdev(interface)
        current = node.call(["nmcli", "-g", "GENERAL.CON-UUID", "device", "show", interface], run=run).stdout.strip()
        addresses = json.loads(node.call(["ip", "-j", "-6", "addr", "show", "dev", interface], run=run).stdout)
        if (current and current != "--" and any(a["scope"] == "link" for row in addresses for a in row.get("addr_info", []))
                and not dhcp_without_lease(current, interface, run=run)):
            # Discovering an already configured link does not require detaching
            # the existing native mesh's RDMA marker processes.
            continue
        idle()
        node.call(["ip", "link", "set", "dev", interface, "up"], run=run)
        if (Path("/sys/class/net") / interface / "carrier").read_text().strip() != "1":
            continue
        current = node.call(["nmcli", "-g", "GENERAL.CON-UUID", "device", "show", interface], run=run).stdout.strip()
        if current and current != "--":
            # Keep existing IPv4 and IPv6 configuration if a link-local address
            # already works. Replacing a nonempty profile belongs to setup review.
            addresses = json.loads(node.call(["ip", "-j", "-6", "addr", "show", "dev", interface], run=run).stdout)
            name = node.call(["nmcli", "-g", "connection.id", "connection", "show", current], run=run).stdout.strip()
            if dhcp_without_lease(current, interface, run=run):
                if dhcp is None:
                    raise ValueError(f"Fabric connection '{name}' on {interface} asks for DHCP, which a direct cable "
                                     "does not answer; repeat setup and approve turning DHCP off on it")
                dhcp(f"{name} ({interface})")
                # EUI-64: see the link-local branch below.
                node.call(["nmcli", "connection", "modify", current, "ipv4.method", "disabled", "ipv6.method", "link-local",
                           "ipv6.addr-gen-mode", "eui64"], run=run)
                node.call(["nmcli", "connection", "up", current, "ifname", interface], run=run)
                _wait_link_local(interface, run)
            elif not any(a["scope"] == "link" for row in addresses for a in row.get("addr_info", [])):
                if link_local is None:
                    raise ValueError(f"Fabric connection '{name}' on {interface} has no IPv6 link-local address; "
                                     "repeat setup and approve adding it (IPv4 settings are kept)")
                link_local(f"{name} ({interface})")
                # EUI-64 makes the link-local address equal the port's default RoCE
                # GID, keeping one IPv6 GID pair so the IPv4 RoCE v2 GID stays at index 3.
                node.call(["nmcli", "connection", "modify", current, "ipv6.method", "link-local",
                           "ipv6.addr-gen-mode", "eui64"], run=run)
                node.call(["nmcli", "device", "reapply", interface], run=run)
                _wait_link_local(interface, run)
        else:
            observed = json.loads(node.call(["ip", "-j", "-4", "addr", "show", "dev", interface], run=run).stdout)
            if any(row.get("addr_info") for row in observed):
                raise ValueError("Unmanaged existing IPv4 configuration on " + interface + "; inspect before preparing")
            # The priority keeps a factory DHCP connection that retries on this
            # port from taking it back at the next boot.
            node.call(["nmcli", "connection", "add", "type", "ethernet", "ifname", interface, "con-name", "sparkring-bootstrap-" + interface,
                       "ipv4.method", "disabled", "ipv6.method", "link-local", "ipv6.addr-gen-mode", "eui64",
                       "connection.autoconnect", "yes", "connection.autoconnect-priority", "10"], run=run)
            node.call(["nmcli", "connection", "up", "sparkring-bootstrap-" + interface], run=run)
    # Preparation and the permanent administration SSH both use TCP 2222. Only
    # SparkRing's own active preparation service may already hold it.
    listeners = node.call(["ss", "-H", "-ltnp", "sport", "=", ":2222"], run=run).stdout
    if listeners.strip():
        holders = sorted(set(re.findall(r'\(\("([^"]+)"', listeners)))
        ours = holders == ["sshd"] and run(["systemctl", "is-active", "--quiet", "sparkring-seed.service"],
                                           capture_output=True, text=True).returncode == 0
        if not ours:
            raise ValueError("TCP port 2222 is in use by " + (", ".join(holders) or "another service")
                             + ". SparkRing's preparation and administration SSH need it; stop that service "
                             "(for example: sudo systemctl disable --now dropbear) and repeat")
    node.call(["systemctl", "enable", "--now", "ssh.service"], run=run)
    control_node.write("/etc/sparkring/seed_keys", public_key.strip() + "\n")
    # Bind only to the prepared fabric interfaces' link-local IPv6 addresses when present,
    # avoiding wildcard exposure on LAN/global addresses.
    listen_addresses = []
    for interface in interfaces:
        try:
            observed6 = json.loads(node.call(["ip", "-j", "-6", "addr", "show", "dev", interface], run=run).stdout)
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError):
            continue
        for row in observed6:
            for addr in row.get("addr_info", []):
                if addr.get("scope") == "link" and addr.get("local") and not addr.get("tentative"):
                    scoped = f"{addr['local']}%{interface}"
                    if scoped not in listen_addresses:
                        listen_addresses.append(scoped)
    if not listen_addresses:
        raise ValueError("No ready IPv6 link-local address found on the prepared fabric interfaces; "
                         "refusing to bind sparkring-seed.service to a wildcard address")
    listen_lines = "\n".join(f"ListenAddress {address}" for address in listen_addresses)
    # This separate SSH service accepts only Node A's public key. Existing SSH
    # authentication policy and authorized_keys files are preserved.
    control_node.write("/etc/sparkring/seed_sshd_config", f"""Port 2222
AddressFamily inet6
{listen_lines}
HostKey /etc/ssh/ssh_host_ed25519_key
PidFile /run/sparkring-seed.pid
AuthorizedKeysFile /etc/sparkring/seed_keys
PermitRootLogin prohibit-password
PasswordAuthentication no
KbdInteractiveAuthentication no
AuthenticationMethods publickey
AllowUsers root
UsePAM yes
AllowAgentForwarding no
AllowTcpForwarding no
AllowStreamLocalForwarding no
GatewayPorts no
PermitTunnel no
X11Forwarding no
PermitUserRC no
""")
    node.call(["/usr/sbin/sshd", "-t", "-f", "/etc/sparkring/seed_sshd_config"], run=run)
    node.call(["systemctl", "enable", "--now", "sparkring-seed.service"], run=run)
    return {"prepared": True, "next_action": "On Node A: sudo sparkring setup --ssh-port 2222"}
