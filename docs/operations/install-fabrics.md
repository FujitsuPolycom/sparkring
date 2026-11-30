# Install SparkRing: fabrics, rings and multi-model slices

Cabling, addressing, ConnectX-7 relay tables and hairpin settings for pairs, four-Spark rings, eight-Spark fabrics, partial-fabric slices, and running two models on one ring.

Part of the [Install SparkRing reference](install-reference.md) · [Quick install](install.md) · [Commands](commands.md)

## Fabrics of up to eight Sparks

Setup forms a pair, a ring of three to eight Sparks or a line of three to
eight ([cabling](install-package.md#cabling)), installs what lets every Spark reach every
other, makes it survive a reboot, verifies it and records it.

### Addresses on any layout

Cable e runs from position e's port 0 to position e+1's port 1; a ring's
last cable returns to position 0. It carries two `/24` subnets, the (2e)th
and (2e+1)th of the fabric network, one per ConnectX function; the port-0
end is `.1` and the other end `.2`. Setup keeps compatible addresses a Spark
already has.

- With up to four cables setup uses `198.18.0.0/21`, with more
  `198.18.0.0/20`. Both start at the same subnet, so cables 0 to 3 keep their
  addresses. `--fabric-cidr` names another network; setup refuses one that
  is too small, such as a `/21` for more than four cables.
- Each Spark routes to every cable it is not on through its neighbor: on a
  ring the shorter way, on a line the only way. Each Spark between two cables
  forwards between them ([fabric addresses and
  routes](#fabric-addresses-and-routes)).
- The admin network takes a `/29` for up to six Sparks. With seven or eight,
  setup uses the `/28` that contains the default `/29`; a subnet named with
  `--control-cidr` is used as it is.

### The relay table

Sparks two or more cables apart reach each other through the Sparks between
them, whose ConnectX cards pass RDMA traffic on in hardware. Setup installs
one relay table for the whole fabric. It serves every pair of Sparks at once,
for every transport:

- each Spark has a `/32` route and a permanent neighbor entry (protocol 82)
  toward each Spark it shares no cable with;
- each Spark between two cables has ConnectX ingress rules (`tc` flower,
  `skip_sw`, preferences 11 to 17) that pass a packet on to the next Spark;
- each Spark runs one relay marker process per fabric RDMA device
  (`sparkring-relay-marker`). It tags RDMA packets to relayed Sparks with how
  many relays remain (EtherType `0x88b4` plus that number).
- On a four-Spark ring the markers also tag the four-Spark transport's
  two-hop traffic (UDP source port 65535). Four-Spark models then need no
  per-deployment [mesh service](#the-rings-mesh).

The table comes from SIRCL's relay plan for the whole fabric, so it carries
every lane SIRCL derives. Routes with more than three relays, on lines of
six or more Sparks, are research-only. Every Spark between two cables needs
the [ConnectX hairpin setting](#the-hairpin-setting).

The relay marker ships prebuilt in the SparkRing package, so no Spark
compiles it and Sparks need neither `gcc` nor `libibverbs-dev`. The release
build compiles it once for arm64; every other package build takes the
published binary ([Build from a full clone](install-package.md#build-from-a-full-clone)). The
package records the binary's SHA-256 in `distribution.json` (`relay_marker`).
Package installation fails when the installed binary is missing or differs
from it, and each Spark checks the digest again before it starts a marker.
A package built for package tests without the marker (`--relay-marker skip`)
installs no relay table: four-Spark models then use their mesh service, and
setup's plan says so.

### Boot and reboot

At boot, in order:

1. `sparkring-hairpin.service` applies the ConnectX hairpin setting.
2. `sparkring-fabric.service` adds the routes, settings, forwarding rules and
   the relay table.
3. `sparkring-relay-marker.service` starts the markers, and starts them again
   when one stops, as after a ConnectX driver restart.
4. The admin network starts, and `sparkring-recover.timer` restarts the
   active model ([automatic recovery](install-models.md#automatic-recovery)).

`sparkring-agent` adds back, every 30 seconds, routes and relay objects that
a link change removed. After a reboot, `sudo sparkring fabric verify`
confirms the fabric.

### The fabric document

Setup ends by recording the fabric document (`sparkring-fabric/v1`) in
`/var/lib/sparkring/controller/fabric.json` on Node A and the same bytes in
`/etc/sparkring/fabric/topology.json` on every Spark. It lists:

- each Spark's position, node identity and management address;
- both ports of each Spark, with the cable and the far end, and each
  function's network interface, RDMA device, MAC, role and address;
- the cables with their subnets and last measured health;
- the hairpin requirement, the relay plan's digest and whether boot units
  restore it;
- the transports the fabric can carry: `sircl`, and `prepared` on a pair or a
  four-Spark ring;
- the verification setup ran before it recorded the document.

Its `id` is a digest of the Sparks, ports and cables; addresses, names and
health can change without changing it. The relay plan (`relay-plan.json`)
lies beside it on Node A. `sparkring fabric show` prints both
([command](commands.md#fabric)). SIRCL reads device names from the document
that `SIRCL_FABRIC_DOCUMENT` names.

### Verify the fabric

`sudo sparkring fabric verify` checks every Spark:

- links, addresses, MTU and [RoCE GID index 3](install-models.md#roce-gid-index-3);
- the approved routes and forwarding settings;
- the hairpin setting where the Spark relays;
- every relay route, neighbor entry, ingress rule and marker;
- that the boot units are enabled and the Spark's copy of the document is
  the recorded one;
- that every other Spark's fabric addresses answer ICMP. Relayed addresses
  answer through the kernel's forwarding, so this checks routes, not the
  hardware relays.

`--traffic light` adds one bidirectional RDMA write test per relayed lane,
about 10 seconds each, which crosses the hardware relays. It is refused while
a model serves unless `--while-serving` is given. Each run writes
`fabric-verify-TIME.json` in `/var/lib/sparkring/controller/fabric-reports/`.
Setup runs the same checks before it records the document.

### Measure the tuning table

`sudo sparkring fabric tune` prints what it would measure;
`sudo sparkring fabric tune --execute` measures
([flags](commands.md#fabric-tune)). Without it, deployments use the default
table, measured on the owner's fabric. The measurement:

- times, with SIRCL's ring harness, every SIRCL candidate of the all-reduce,
  all-gather, reduce-scatter and all-to-all from 4 KiB to 128 MiB per rank,
  eagerly and in CUDA graph replay: one-shot and two-shot at each launch grid
  (latency), and from 256 KiB the two-shot pieces, the chain and the ring at
  each piece (crossover). NCCL is not measured;
- measures one group of each shape a deployment can use: on a cycle the pair,
  the paths of 3 to 5 Sparks shorter than the cycle, and the whole cycle; on a
  path the pairs and paths shorter than it. A deployment on any positions of
  that shape uses the group's measurement;
- cannot measure a pair cabled port 0 to port 0, or every Spark of a path:
  the ring harness describes the Sparks as a cycle. Those groups keep the
  default table's row;
- runs one container per rank on GPU 0 of the measured Sparks and fills the
  fabric. It holds the installation lock, so nothing installs or starts while
  it runs, and refuses while a model serves unless `--stop-serving` stops it
  first. A stopped model stays stopped;
- takes at most `--layout-timeout` (30 minutes) per group, plus staging and
  checks; the plan prints the worst case. `--max-hours` leaves the groups that
  do not fit for the next run, and a repeated command keeps the groups already
  measured.

It writes `/var/lib/sparkring/controller/sircl-tuning.json` on Node A and the
measured SIRCL tables to `/etc/sparkring/fabric/sircl-tuning/` on every Spark,
each named by its SHA-256. The table records:

| Field | What it binds |
|---|---|
| `fabric` | The fabric document's identity: another cabling, Spark or port invalidates it |
| `image_id`, `binding.image`, `binding.tuning_key` | The installer image and its SIRCL build: another image, SIRCL version or SIRCL source invalidates it |
| `binding.drivers` | Each Spark's GPU driver and kernel: a change on Node A invalidates it; the measurement refuses Sparks whose drivers differ |
| `layouts` | `measured` rows: the default table's settings for that group shape, except the link slots and link slot that the row's measured SIRCL table records, which replace them; `default:<source>` rows carried from the default table |
| `tables` | The measured SIRCL tables, each with the session settings its choices ran under (link slots, link slot, chain slot, large-message piece) |

A measured `cycle-8` row therefore keeps the default row's 1 MiB capacity and
dispatch ceiling and 28 KiB one-shot limit, and its sessions take the link
slots and link slot measured on this fabric. The installation plan states the
rule on a `Measured row` line.

A deployment records the table's digest in its lock, mounts the SIRCL tables
of its tensor-parallel group and its decode-context-parallel groups read-only
in every rank's container and checks each Spark's copy before a container
starts. Its receipts must show that every session decided
from that table and uses the table's settings. A deployment made before the
measurement keeps its own table; `sudo sparkring install` makes another one on
the measured table. `sudo sparkring status` prints which table installations
use, and `sudo sparkring fabric tune --distribute` copies the tables to a
Spark that lost them.

The harness measures this package's SIRCL sources built inside the image. It
refuses when they differ from the image's SIRCL layer, because the image's
sessions would not take the table; install the package the image was built
with, or name its image with `--image`.

### Change the layout

A cluster whose Sparks are now cabled as another layout, such as a ring that
lost a cable, stops setup with both layouts named. Restore the cables, or
run `sudo sparkring setup --re-form` to set the Sparks up again as they are
cabled; it moves each Spark's setup aside first, as a
[re-form](install-package.md#re-form-sparks-into-another-pair-or-ring) does. Adding or removing
a Spark re-forms the cluster without the flag.

## Four-Spark rings

Rings of four or more Sparks need the ConnectX hairpin setting on every Spark,
and lines of three or more on every Spark between two cables; pairs and
three-Spark rings do not use it. SparkRing applies it itself; a first
installation needs no flag or separate step.

### The hairpin setting

Every four-Spark installer profile (`qwen38-flash-next-qad-tp4`,
`glm53-flash-nvfp4-spark-tp4`, `mimo-v26-flash-mopd-tp4`,
`deepseek-v41-flash-tp4` and `swift15-qwen38-flash-next-tp4`) relays traffic
between nonadjacent Sparks through ConnectX hardware forwarding, as does the
[relay table](#the-relay-table) on any layout. That needs,
on each of a Spark's four ConnectX functions, a hairpin queue of 8192 packets
(`hairpin_queue_size`), four hairpin queues (`hairpin_num_queues`) and
hardware TC offload.

The driver starts each boot at 1024 packets and uses the larger queue only
after that function's driver restarts
(`devlink dev reload … action driver_reinit`), which takes the function's link
down for about 8 seconds. SparkRing restarts the functions:

- **At the first installation**, whose approval question lists the restarts:
  each function once, after fabric addressing is configured, Node A first,
  then one worker at a time, about 30 seconds per Spark.
- **At every boot**: `sparkring-hairpin.service` restarts each function before
  NetworkManager starts, adding about 30 seconds per boot. SparkRing enables
  it on a Spark after a run there in which every restart succeeded; from then
  on, a reboot needs no manual step for the setting.

SparkRing never restarts a driver while a model, a mesh service, mesh
forwarding rules or another RDMA program is present on the ring; it lists
what to stop and restarts nothing.

### Apply or repair the setting

On Node A, with this package installed, run this for any installed ring whose
Sparks lack the setting or its boot service:

```bash
sudo sparkring hairpin
```

That includes a ring set up by a SparkRing package without
`sparkring-hairpin.service`: it has no boot record for the setting, and a
reboot leaves its mesh services stopped by their start check.

- It lists what it will change, including a SparkRing package update on
  workers running another revision, and asks once. `--plan` only prints the
  list; `--yes` approves without asking.
- If the setting is already in effect, it only records the approval and
  enables the boot service, without a restart.
- If an updated worker then needs a restart the list did not show, it stops
  and asks for that restart first.
- Once every Spark has the setting, it starts each enabled mesh service the
  start check refused.
- `--json` prints one `sparkring-hairpin-result/v1` document; exit codes are
  those of `sparkring install`. Each run leaves a receipt below
  `/var/lib/sparkring/controller/hairpin/`.
- `sudo sparkring hairpin --revoke` stops applying the setting at boot on
  every Spark. The setting stays in effect until each Spark reboots; after
  that, the start check keeps each mesh service stopped until the setting is
  applied again.

`sudo sparkring install` includes the same step in its question when a Spark
needs it. `sparkring setup` and `sparkring install` accept
`--allow-driver-reload`, which is not needed.

### Missing setting or failed restart

Without the setting in effect, a Spark's mesh service does not start and its
log names the function, `sparkring status` reports the Spark as
[`needs-attention`](install-models.md#status-observations), and `sparkring up --execute` starts
nothing. Run `sudo sparkring hairpin` on Node A; `sudo sparkring install`
starts the mesh its installation uses ([The ring's mesh](#the-rings-mesh)).

- If a restart fails during a boot, or a boot ends during a restart, later
  boots of that Spark restart nothing, and `sparkring status` warns, until
  `sudo sparkring hairpin` succeeds.
- A Spark unreachable after a failed restart becomes reachable after a power
  cycle, without the setting.
- A failed restart of a function carrying the administration network to
  other Sparks cuts them off from Node A unless a
  [fallback path](install-models.md#admin-tunnel) carries them, while the Spark itself stays
  reachable over its other links; `sparkring status` then names the Spark to
  reboot. Its next boot restarts no function, and `sudo sparkring hairpin`
  then retries it.
- To boot once without the restarts, add `sparkring.hairpin=off` to the
  kernel command line.

On a Spark:

| Command | Shows |
|---|---|
| `journalctl -b -u sparkring-hairpin.service` | The boot run |
| `sudo sparkring node hairpin status` | Each function's setting |
| `sudo sparkring node hairpin apply --dry-run --boot` | The restarts that the next boot performs, in order, or none while the service is not enabled |

### Fabric addresses and routes

Each cable carries two `/24` subnets, one per ConnectX function of its
ports ([addresses on any layout](#addresses-on-any-layout)). On a four-Spark
ring with the default fabric network, the cable from port 0 of rank e to
port 1 of rank e+1 (rank 0 after rank 3) uses `198.18.(2e).0/24` and
`198.18.(2e+1).0/24`; compatible addresses that setup kept may differ. Each
Spark reaches the cables it is not on through a neighbor: one static route per
subnet, over the shorter side of a ring, for example
`198.18.4.0/24 via 198.18.6.1 dev enp1s0f1np1` on rank 0. Setup records these
approved routes, and the Spark's part of the [relay table](#the-relay-table),
in `/etc/sparkring/fabric.json`; a pair has no routes.

- **At boot**, `sparkring-fabric.service` adds the routes, sets each fabric
  function's per-interface settings (`net.ipv4.conf.IFACE.forwarding=1` and
  `net.ipv4.conf.IFACE.rp_filter=0`) and adds the forwarding rules.
- **When a link returns.** A link goes down when the Spark at its other end
  reboots or restarts a ConnectX function, or when the cable is out.
  NetworkManager then removes the function's fabric address, and the kernel
  deletes the routes through it. NetworkManager adds the address again when
  the link returns, and `sparkring-agent`, which checks every 30 seconds,
  adds each missing approved route once its function has its link and
  address.
- **After a driver restart** of a ConnectX function, its netdev returns with
  the kernel's default settings, such as `rp_filter` 2. The agent sets the
  approved settings that differ again on every fabric function that exists,
  and logs each change.
- The agent changes only approved routes and settings, never another
  interface or a global setting, and never removes or replaces a route:
  another route to the same subnet stays, and `sparkring status` names it.
  It acts while `sparkring-fabric.service` is active, as it is after a
  successful boot restoration; stopping that service stops it until the
  next boot. The forwarding rules come from `sparkring-fabric.service`
  alone: they match interfaces by name, so a link going down or a restarted
  function leaves them in place.
- **Status.** While a link is down, `sparkring status` names the link and
  the rank at its other end; the routes need no step
  ([Status observations](install-models.md#status-observations)).
- The routes stay while [two models serve on the ring](#two-models-on-one-ring);
  the halves do not use them.
- Installing the package restarts `sparkring-agent`, so an updated Spark
  restores routes and settings this way without setup or a reboot.

### The ring's mesh

On a ring whose fabric document records a relay table that boot units
restore, four-Spark installer profiles use that table: each rank's deployment
refers to the fabric document, no mesh service is installed, and the ring
check before the model starts checks the table and its markers on every
Spark. A deployment that still has a mesh service does not start beside the
table's markers; install it again. The rest of this section describes the
mesh service that carries the two-hop paths on rings set up without the
relay table.

Every four-Spark installer profile runs on a native mesh; the installer
renders each rank's container from the profile's shared container
specification.

- It reuses the mesh service every Spark has enabled or running, or stopped
  while [two models served on the ring](#two-models-on-one-ring).
- If no Spark has one, it downloads and verifies the pinned host marker on
  every rank, creates stopped model containers, installs supervised mesh
  services, waits for every rank and starts the model.
- A mesh that only some Sparks have, or that differs between them, stops the
  plan for inspection.

SparkRing enables the mesh service, so it starts at each boot after the
hairpin setting. Before an installation starts the model, every Spark first
stops its mesh service where it must start again: where the mesh's routes or
forwarding rules are missing, and where a port's IPv4 address must be re-added
because its RoCE v2 GID is not at the pinned
[GID index 3](install-models.md#roce-gid-index-3). Then each Spark starts its mesh service if
it is stopped, and the installation waits up to four minutes for the ring
check on every Spark.

**When mesh code changes take effect.** Each Spark runs its mesh from the
supervisor code and systemd units installed for that mesh:
`/opt/sparkring/managed-mesh` and the `sparkring-mesh*` units for the default
mesh, `/opt/sparkring/deployments/NAME` and the `sparkring-NAME-*` units for a
named one. Installing a package, `sparkring install` and `sparkring up` never
change the code of a running mesh service, and a boot starts the installed
code. When `sparkring install` or `sparkring up` starts a mesh service, each
Spark first compares the installed files with the deployment's own SparkRing
source. Where they differ, it installs the deployment's files, updates the
mesh's installation receipt (`source-hashes.json` or `installation.json` in
`/etc/sparkring/managed-mesh` or `/etc/sparkring/deployments/NAME`), reloads
systemd if a unit file changed, and then starts the mesh. It does so only when
all of these hold:

- the mesh, model and liveness services on that Spark have stopped;
- the deployment's code accepts the mesh's installed configuration;
- every mesh supervisor running on another Spark runs the deployment's code.
  The four supervisors form a mesh only when they run the same code, so the
  four Sparks change code together.

A fix to the mesh supervisor therefore reaches a ring at the first
`sparkring install` or `sparkring up` of a deployment that includes it, once
the mesh service has stopped on all four Sparks: for example after the mesh
failed on every Spark, or after `sudo sparkring down --execute` and
`sudo systemctl stop sparkring-mesh.service` on each Spark (a named mesh's
unit is `sparkring-NAME-mesh.service`). The `up` of a deployment created from
other SparkRing source installs that source's mesh code in the same way.
Files that the receipt lists but the deployment's code does not include are
removed; other files in the code directory stay.

Until the files match, `sparkring status` reports on each such Spark, for
example, `mesh code of sparkring-mesh.service installed 2026-09-21 differs
from this deployment's; it refreshes when sparkring up next starts the mesh on
all four Sparks`. The deployment it compares with is the last one whose
`install` or `up` started or checked that mesh.

`sparkring install` does not replace an existing mesh:
`sparkring up PROFILE --fresh-mesh --plan` prints an explicit replacement
plan, and `sparkring up PROFILE --instance fresh --fresh-mesh` rehearses the
replacement beside an existing deployment. A replaced deployment's container,
source and weight directories are retained.

A mesh takes its name from the cluster, profile and instance. Changing a
deployment's package or settings means creating another deployment:
`sparkring install` names each deployment by its request, and
`sparkring up PROFILE --instance NAME` takes an unused name. Each instance has
its own workspace, containers and mesh, and `sparkring status --json` lists
its containers and their labels. A deployment created under an earlier
deployment's instance needs that deployment's workspace released and its model
containers removed; it installs its mesh where the earlier mesh is. While a
mesh that the earlier deployment created is installed on the Sparks, its host
marker keeps that workspace in use and `sudo sparkring storage` does not
release it ([Finding and freeing space](install-storage.md#finding-and-freeing-space)); create
the deployment under an unused instance name instead. With
`--fresh-mesh`, the installation takes over that earlier mesh on each Spark
when the reviewed plan listed its service, its site file is
unchanged since that review, and its model container on that Spark is stopped
(by `sparkring down`) or removed. It stops the earlier mesh, model and
liveness services and moves their configuration, code and unit files to
`/var/lib/sparkring/replaced-meshes/`; nothing is deleted. Every Spark is
checked before any changes, so a refusal on one Spark leaves all four as they
were. A mesh service that is installed but neither enabled nor running is not
listed by the plan and is not taken over.

The mesh services start and check the exact model containers that the
deployment created. When those containers are created again, for example
after `docker container prune` removed them while the model was stopped, the
deployment's next `up` installs its mesh services again for the new
containers, in the same way.

## Models on part of the fabric

Install, swap, down and restart operations on disjoint slices can run at
the same time. An overlapping operation is refused with the holder and its
Sparks; retry after it finishes. `--yes` never overrides this conflict.
Setup, fabric changes, package upgrades and global storage release exclude
all slices. A slice whose worker packages need an upgrade asks you to run
setup first. Automatic retention is deferred for slice operations.

Before an action, SparkRing reports recorded activity on other slices and
shared download or image-copy resources. An advisory warning asks for
confirmation; `--yes` approves it and `--json` includes it as data. Metrics
are sampled once per neighbouring deployment, with a 200 ms socket timeout;
four running requests or any waiting request count as heavy traffic. Quiet
mode suppresses these samples. Missing metrics mean unknown traffic.

Use `sparkring logs --on 4-5 --follow` for the latest operation on a slice,
or `sparkring logs --operation ID` for one operation's retained log. Use
`sparkring restart --on 4-5 --plan` before `--execute`, and `sparkring recover
off --on 4-5` to disable recovery on just those Sparks. The
[dashboard's manage mode](dashboard.md#managing-slices) provides the same
reviewed actions through the privileged helper. See the
[design and compatibility contract](../architecture/independent-slices.md).

A fabric serves one model on all its Sparks, or several models side by side
on runs of consecutive Sparks that share no Spark. `--on` names the Sparks of
one model:

```bash
sudo sparkring install --profile FOUR_SPARK_PROFILE --on 0-3   # positions 0 to 3
sudo sparkring install --profile FOUR_SPARK_PROFILE --on 4-7   # positions 4 to 7, beside it
sudo sparkring install --profile TWO_SPARK_PROFILE --on 6,7    # stops the model on 4-7, then serves on 6 and 7
sudo sparkring install --profile EIGHT_SPARK_PROFILE           # every Spark, which stops the others
```

- **Which Sparks.** `--on` takes consecutive positions in cable order, as a
  list (`0,1`, `6,7,0,1`) or as the first and last position (`0-3`, `4-7`). On
  a ring a group may cross the cable to Node A: `--on 6-1` is positions 6, 7,
  0 and 1. The group has the profile's number of Sparks; `--on` naming every
  Spark from Node A on is the same as no `--on`. On a pair, `--on` is refused.
- **Ranks and API.** Rank `r` runs on the `r`-th Spark of the group, so its
  first Spark serves the API at the profile's port: Node A's address when the
  group starts at Node A, otherwise that Spark's own LAN address, or its
  administration address, which only Node A reaches, when it has no LAN
  connection. The card below `Model ready:` and `sudo sparkring status`
  print each group's URL.
- **Which transport.** The prepared transport runs a
  pair, a four-Spark ring and that ring's [halves](#two-models-on-one-ring),
  `--on 0,1` and `--on 2,3`. Every other group needs [SIRCL ring
  sessions](install-models.md#transport-and-receipts): two Sparks that share a cable, a line of
  three to five Sparks, or every Spark of a ring of three to eight. A line of
  six or more Sparks is not supported: its end Sparks are four or more relays
  apart, and SIRCL's lanes cross at most three. The installation names the
  reason before it changes anything.
- **What stops.** A group's installation replaces the model of the same group
  and stops every model on a Spark it uses; models on other Sparks keep
  serving. The plan lists each model it stops (`It stops PROFILE on Sparks
  0-3.`), and the run asks before it stops one outside the named group;
  `--yes` approves that.
- **Without `--on`.** A profile of fewer Sparks than the fabric goes on the
  one group, of those that divide the fabric from Node A (the halves of a
  four-Spark ring for two Sparks, positions 0-3 and 4-7 of an eight-Spark ring
  for four), on whose Sparks no model runs; the run says which. When several
  or none are free, it asks for `--on`. A profile of more Sparks than the
  fabric is refused with the installer profiles that fit.
- **Its own Sparks.** A group's checkpoint plan and model steps call its
  Sparks Node 0 onwards and name their host names; its checkpoint moves
  between its own Sparks over their shared cables, and the serving image goes
  only to its own Sparks, so a model serving beside the group gets no image
  write ([Image](install-storage.md#spreading-along-the-cables)). A group of more than two
  Sparks bootstraps over their management addresses, because the relays carry
  only tagged RDMA traffic, and checks the fabric's [relay
  table](#the-relay-table) on every Spark before it starts.
- **Hairpin.** An installation on part of the fabric applies no ConnectX
  hairpin change: a driver restart would interrupt the models beside it. A
  Spark that relays the group's traffic (an inner Spark of a line) must have
  the [setting](#the-hairpin-setting) in effect, which setup applies; the
  installation stops and names `sudo sparkring setup` otherwise.

`sudo sparkring status` prints one block per group: `Sparks 4-7:`, its shape,
positions and API Spark (`Group: path-4 at positions 4, 5, 6, 7; API on
Spark 4`), the saved operation, the transport and the API URL. `sudo sparkring
down --on 4-7 --execute`, `up --on 4-7` and `check --on 4-7` act on one group;
with several recorded, `up` and `down` without a profile ask for `--on`.
[Automatic recovery](install-models.md#automatic-recovery) restarts only the group that stopped
serving.

## Two models on one ring

A four-Spark ring serves one four-Spark model, or two two-Spark models: one
on Sparks 0 and 1, one on Sparks 2 and 3. Switch between them with
`sudo sparkring install`, as you switch models.

```bash
sudo sparkring install --profile TWO_SPARK_PROFILE --on 0,1   # Sparks 0 and 1
sudo sparkring install --profile TWO_SPARK_PROFILE --on 2,3   # Sparks 2 and 3
sudo sparkring install --profile FOUR_SPARK_PROFILE           # all four again
```

- **Which half.** `--on` takes `0,1` or `2,3`: each pair shares a cable.
  Without `--on`, a two-Spark profile goes on the half that serves no model,
  and the run says which. When both halves serve, or neither does, it asks
  for `--on`. `--on` is refused on a pair and for four-Spark profiles.
- **What stops.** A model on a half replaces that half's model and leaves the
  other half running. It stops a running four-Spark model. A four-Spark
  model stops the models on both halves. The plan lists every model the
  switch stops (`It stops PROFILE on Sparks 2 and 3.`), and the run asks
  before it stops one outside the half you named; `--yes` approves that.
- **Where it serves.** A half serves on its first Spark, at the profile's
  port: Sparks 0 and 1 on Node A's address, Sparks 2 and 3 on Spark 2's own
  LAN address. The card below `Model ready:` and `sudo sparkring status`
  print each URL. A
  Spark 2 without its own LAN connection serves on its administration
  address, which only Node A reaches; the plan says so. For Sparks 2 and 3,
  the [API options](install-models.md#api-endpoint) and the question name Spark 2's
  addresses.
- **Its own steps.** A half's checkpoint plan and model steps call its two
  Sparks Node 0 and Node 1 and name their host names. Package updates go to
  every Spark and the serving image only to the half's two Sparks; neither
  restarts a model.

### The ring's mesh while halves serve

Before a half's model starts, every Spark stops and disables its mesh
service, and the half's own start checks that no mesh runs on its two Sparks.
A two-Spark model uses its cable directly, as a pair does, so its two Sparks
restore their fabric addresses in [GID index 3](install-models.md#roce-gid-index-3) first.
Fabric addresses, [routes](#fabric-addresses-and-routes) and the
[hairpin setting](#the-hairpin-setting) stay as setup left them, and a
half's installation applies no hairpin change.

Each Spark records the mesh services it stopped in
`/etc/sparkring/mesh-parked.json`, and such a service counts as enabled for
the next four-Spark installation, which reuses it. That installation's
[mesh step](#the-rings-mesh) enables and starts it again on every Spark and
removes the record. `sudo sparkring node mesh-park` stops and disables the
mesh services of one Spark by hand.

### Status, stop and recovery

- `sudo sparkring status` lists each half's model, its checkpoint, its API
  URL and its automatic recovery.
- `sudo sparkring down --on 2,3 --execute` stops one half's model, and
  `sudo sparkring up --on 2,3 --execute` starts it again. With models on
  both halves, `up` and `down` without a profile ask for `--on`.
- `sudo sparkring up` refuses a four-Spark model while a half's model runs,
  and a half's model while the four-Spark model runs, and names the `down`
  command that frees the Sparks.
- [Automatic recovery](install-models.md#automatic-recovery) checks each half's model and
  restarts only the half that stopped serving. `recover on` and `recover off`
  apply to both halves.
- [Automatic release](install-storage.md#automatic-release) keeps each half's active model and
  the model its last switch replaced.

One installation lock covers the whole ring. While one half installs, the
other half's model keeps serving, and its recovery check reports `busy` and
runs again a minute later.

Node A keeps each half's records in
`/var/lib/sparkring/controller/slots/0-1/` and `slots/2-3/`
(`active.json`, `transaction.json`); the whole ring's stay in
`/var/lib/sparkring/controller/`.
