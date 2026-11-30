"""Relay plan installer for RDMA sessions on a switchless ring or open chain of DGX Sparks.

RDMA sessions read host networking but never configure it: members of a group
that share no cable reach each other through ConnectX-7 relays, and the relay
plan is installed by site tooling before a session starts. This subpackage is
that tooling. It derives a layout's plan from :mod:`sparkring_fabric.routes`,
so the lanes derived by route planners and the relays installed on the Sparks
cannot disagree, and it installs, compares and removes the plan over SSH.

Per Spark the plan holds:

- origin routes: a /32 route, scope link, over the lane's local network
  device, with a permanent neighbour entry holding the adjacent Spark's MAC;
- relay count tags: one marker process per RDMA device (``mesh_marker.c``)
  installs mlx5 RDMA-TX rules that rewrite the EtherType of RoCE packets to
  each routed destination into ``TAG(k) = 0x88b4 + k``, ``k`` relays left;
- relay filters: on the ingress of the device that receives a relayed lane, a
  hardware flower filter per tag that sets the next Spark's MAC, rewrites the
  tag to ``TAG(k - 1)`` (``TAG(0)`` is IPv4) and redirects out of the other
  port.

Layouts (:mod:`.layouts`): ``ring8`` (the universal relay table), ``2xTP4``,
``4xTP2`` and custom groups of consecutive Sparks, wrap-around included. With
several groups on one ring, routes and tags exist only for same-group
destinations on that group's members, and relay filters only where a member
lies inside a carried path of its own group.

Modules: :mod:`.layouts` (groups), :mod:`.plan` (derivation, isolation and
trace checks), :mod:`.commands` (shell commands and ownership marks),
:mod:`.state` (parsing what a Spark holds), :mod:`.diff` (comparison and
apply scripts), :mod:`.ops` (read, compare, apply), :mod:`.report` (text) and
:mod:`.cli` (``sparkring-fabric`` / ``python -m sparkring_fabric.fabric``).
"""
