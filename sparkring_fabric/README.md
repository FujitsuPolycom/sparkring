# sparkring-fabric

Standalone, zero-dependency Python package for RDMA fabric route planning and ConnectX hardware relay management on switchless rings, open chains, and adjacent pairs of DGX Sparks.

`sparkring-fabric` depends only on the Python standard library — no vLLM, no PyTorch, no CUDA, and no CuTe-DSL — so any RDMA workload (vLLM, SGLang, Flare, PyTorch/NCCL, or `libsircl`) can derive route maps, forward windows, relay queue budgets, and hardware relay plans without pulling in inference or kernel stacks.

## Install

```bash
pip install ./sparkring_fabric
```

## Route Planning (Rings, Open Chains, and `--ring-only`)

```python
from sparkring_fabric import routes

# Full 8-node closed ring with 2 RDMA lanes per peer
ring8 = routes.Layout.parse("ring:8")
group = routes.derive_routes(ring8, lanes=2)
print(group.route_text(0))

# Neighbor-only ring routes (zero relays, zero diagonal queue pairs)
ring_only = routes.derive_routes(ring8, lanes=2, ring_only=True)
print(ring_only.route_text(0))

# Open chain (path) of 4 nodes without a closing cable
path4 = routes.Layout.parse("path:0-3")
chain_group = routes.derive_routes(path4, lanes=2)
maps = [chain_group.route_map(r) for r in range(path4.world)]
print("chain order:", routes.chain_order(path4, maps))
print("rank 0 forward windows:", routes.forward_windows(path4, maps, rank=0))
```

Multi-group isolation checks confirm that independent groups on one ring share neither cables nor intermediate relays:

```python
g0 = routes.derive_routes(routes.Layout.parse("path:0-3"), lanes=2)
g1 = routes.derive_routes(routes.Layout.parse("path:4-7"), lanes=2)
assert routes.isolation_problems([g0, g1]) == []
```

## Relay Hairpin Queue Budgeting

`sparkring_fabric.budget` sizes point-to-point channel windows within each ConnectX-7 hairpin queue's 75% share (of 512 KiB) after reserving collective session windows:

```python
from sparkring_fabric import budget, routes

layout = routes.Layout.parse("path:0-3")
lane_set = budget.LaneSet.of("layout", layout, lanes=2)
reserved = budget.session_reservation(lane_set, budget.SessionSettings())
allocation = budget.allocate(
    [[lane_set]],
    reserved=reserved,
    max_window=budget.DEFAULT_P2P_WINDOW_BYTES,
    chunk=budget.DEFAULT_P2P_CHUNK_BYTES,
)
print(allocation.table(lane_set, lane_count=2))
```

## Hardware Relay Management CLI (`sparkring-fabric`)

The `sparkring-fabric` CLI (also `python -m sparkring_fabric.fabric`) derives, inspects, diffs, installs, and removes per-Spark origin routes, permanent neighbours, hardware `tc flower` relay filters, and the root-owned RDMA-TX EtherType tag marker (`mesh_marker.c`):

```bash
# Offline plan with symbolic placeholders or a facts file
sparkring-fabric plan --layout ring8 --brief
sparkring-fabric plan --layout 2xTP4
sparkring-fabric plan --groups "0-3;4-7"

# Read-only remote inspection and dry-run diff
sparkring-fabric facts --site site.json --output facts.json
sparkring-fabric show --site site.json
sparkring-fabric diff --site site.json --layout ring8

# Build/install the root-owned marker executable and apply a relay plan
sparkring-fabric marker --site site.json --apply
sparkring-fabric up --site site.json --layout ring8 --apply
sparkring-fabric down --site site.json --layout ring8 --apply
```

For open-chain fabrics without a closing cable, `sparkring_fabric.fabric.plan.build_chain_plan` derives the relay plan directly from the path's cables.
