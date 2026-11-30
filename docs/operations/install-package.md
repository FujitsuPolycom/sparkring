# Install SparkRing: package, setup, access and security

Package download and pinning, initial host setup, SSH/WireGuard access, re-forming fabrics, security boundaries, local builds, and Compose sharing.

Part of the [Install SparkRing reference](install-reference.md) · [Quick install](install.md) · [Commands](commands.md)

## Get the package

SparkRing runs from one Debian package, installed on Node A only; setup copies
it to the workers. `sparkring install` runs only from an installed package,
not from a Git checkout.

### One command

On Node A, as a user with sudo:

```bash
curl -fsSL https://raw.githubusercontent.com/FujitsuPolycom/sparkring/main/install.sh | bash -s -- --profile PROFILE
```

[`install.sh`](../../install.sh) clones `main` in full, builds the package,
installs it with `apt` and runs `sudo sparkring install` with your options.
Installing the package initializes the Spark's SparkRing node, enables and
starts `avahi-daemon` and `lldpd` for discovery and restarts
`sparkring-agent`, so the script first shows the installed and built versions
and asks `Install the package? [Y/n]`. Its flags, including `--yes`, `--plan`,
`--keep-package`, `--package-only` and `--json`, are in [SparkRing commands](commands.md#installsh).

To change a model while keeping an installed development build, pass
`--keep-package`. The script then runs the installed package without fetching
or building another one. Without that flag, replacing a source revision that
is not an ancestor of the requested ref requires explicit terminal approval,
even with `--yes`. A missing or unverifiable installed revision also requires
that approval.

### Pin a commit

The command above installs whatever `main` holds when it runs. To repeat an
installation exactly, fetch the script and source at the commit it printed as
`Source revision:` (the full 40-character ID):

```bash
curl -fsSL https://raw.githubusercontent.com/FujitsuPolycom/sparkring/COMMIT/install.sh | bash -s -- --ref COMMIT --profile PROFILE
```

`--ref BRANCH_TAG_OR_COMMIT` selects another source and `--repository URL`
another repository or a local Git bundle; fetch the script from the same ref.
Changes reach the `one-command-installer` branch before `main`; to test them,
fetch the script from that branch and pass `--ref one-command-installer`.

### Download a published build

Each GitHub release of
[FujitsuPolycom/sparkring](https://github.com/FujitsuPolycom/sparkring/releases),
the latest release and prereleases alike, carries `sparkring_*_arm64.deb` and
its `.sha256` file for the commit it names. Download both into one directory
on Node A; this prints `OK` when the package matches the published checksum:

```bash
sha256sum --check sparkring_*_arm64.deb.sha256
```

### Build from a full clone

Any Linux host with `git`, `dpkg-deb` and Python 3.12 or later can build; DGX
OS has all three. The package embeds the commit's history as a Git bundle, so
use a full clone (not `--depth`) with no uncommitted or untracked files.
`BRANCH` is a branch or tag:

```bash
git clone --branch BRANCH https://github.com/FujitsuPolycom/sparkring.git
cd sparkring
python3 scripts/build_deb.py
```

- To pin a commit, run `git checkout --detach COMMIT` before building.
- The package ships the relay marker prebuilt
  ([relay table](install-fabrics.md#the-relay-table)): the build downloads the binary that
  [`relay-marker-artifact.json`](../../spark_transport/fabric/relay-marker-artifact.json)
  publishes for the commit's marker source and checks its SHA-256. It
  compiles nothing. Without Internet access, `--relay-marker-binary PATH`
  ships a copy of that binary instead. When the record names no published
  binary for the source, the build stops and says so.
- The builder writes the package and a `.sha256` file to `.sparkring/dist/`
  (`--output DIR` for another directory), refuses to overwrite a package
  there, and prints the package path, its SHA-256, the source `revision` and
  the package `version`.
- The file name writes the version's `~` as `.`
  (`sparkring_0.1.0.dev.<time>+git<commit>_arm64.deb` for version
  `0.1.0~dev.<time>+git<commit>`), because GitHub release asset names
  cannot hold `~`; the `.sha256` line names the same file. The version inside
  the package keeps `~`, so dpkg orders a development build before a release.
- Clones of one commit can produce packages with different SHA-256 values,
  because the embedded bundle depends on how the clone is packed; compare
  source revisions instead.

### Check the source revision

The package version ends in `+git` and the first 12 hexadecimal digits of the
source commit. For a local build, pass `.sparkring/dist/sparkring_*_arm64.deb`:

```bash
dpkg-deb --field sparkring_*_arm64.deb Version
```

Once installed, `/usr/lib/sparkring/distribution.json` records the full
commit as `revision`.

### Install the package on Node A

```bash
sudo apt install ./sparkring_*_arm64.deb
python3 -c 'import json; print(json.load(open("/usr/lib/sparkring/distribution.json"))["revision"])'
sparkring models
```

- For a local build, install `./.sparkring/dist/sparkring_*_arm64.deb`.
- `apt` may report that the download is performed unsandboxed as root;
  for a local file that is harmless.
- Where [bootstrap.sh](bootstrap.md) installed a Git checkout,
  `~/.local/bin/sparkring` runs that checkout for commands without `sudo`;
  `/usr/bin/sparkring` runs the package.

## Setup and access

The Spark you run setup on becomes Node A. Setup finds neighbors over IPv6
link-local addresses, copies SparkRing and its Debian dependencies through
the fabric and shows the proposed network changes.

**Accounts.** Setup signs in to each worker as the account that ran `sudo`;
`sparkring setup --ssh-user USER`, or `SPARKRING_SSH_USER` in the settings
file passed to `sparkring install --env`, selects another. With a settings
file, its `SPARKRING_SSH_USER` applies and defaults to `root`. Installer
operations on a Spark run as root, through `sudo -n` when its SSH account is
not `root`.

**Finding the other Sparks.** Setup pings each fabric link and signs in only
to neighbors that answer there; it skips cached neighbor addresses that do
not answer. It names each Spark by its ConnectX hardware, not by
`/etc/machine-id`, which Sparks flashed from one factory image share. When
two Sparks share it, setup prints a note, because other software on them,
such as DHCP, may still confuse them. To give a Spark its own ID:
`sudo rm -f /etc/machine-id && sudo systemd-machine-id-setup && sudo reboot`.
A failed sign-in names its cause: a password or account the other Spark did
not accept, no SSH answer over the cable, SSH refused on its port, or a
changed host key.

**Access check.** Before changing anything, `sparkring install` confirms
noninteractive SSH and `sudo` on every enrolled Spark. A missing grant
returns `needs_input` with field `access` and, per Spark, a one-time command a
person runs there, which prompts for that Spark's password
([what it grants](#security-and-host-exposure)). SparkRing never accepts
passwords as options or settings.

**Fabric addresses.** Compatible existing addresses are kept. For
incompatible ones, interactive setup prints the problem and replaces the
fabric IPv4 settings under the single `Proceed?` approval, whose list names
this step, with no further question. A run without a terminal stops there
unless `SPARKRING_LINK_POLICY=reset` in the settings file or
`sparkring setup --reset-links` requested the replacement. Setup saves
connection backups and receipts, and keeps the active NetworkManager
connection identity and IPv6 address generation while changing fabric
IPv4/MTU settings, so its administration path survives renumbering.

### Cabling

- **Pair:** a cable between port 0 (p0) of both Sparks. Pair profiles use
  port 0 on both Sparks. A second cable between the two ports 1 only carries
  the [admin tunnel's](install-models.md#admin-tunnel) fallback path.
- **Ring (cycle) of three to eight Sparks:** one loop in which every cable
  runs from port 0 of one Spark to port 1 (p1) of the next. Node A is
  position (rank) 0; the Spark on its port 0 is position 1, and so on.
- **Line (path) of three to eight Sparks:** the same rule without the
  closing cable, starting at Node A. Node A's port 1 and the last Spark's
  port 0 stay free.

Addresses, port roles and the serving images' four-Spark transport rely on
these ports, so setup never remaps them. When the cables differ, setup stops
and names the change: a cable end to move, a Spark whose two cables to swap,
or, for a line that does not start at Node A, the cable that closes it into a
ring and the end Sparks on which setup can run instead.
`sudo sparkring cabling` prints the same advice and the port-to-Spark map
without setting anything up ([command](commands.md#cabling)). For a loop it
names the fewest swaps; when two choices tie, it leaves Node A's cables alone.

On an image without SIRCL ring sessions, such as release 2026.10.1's, whose
transport is the prepared one, the installer's profiles run on a pair, a
four-Spark ring and its halves. On an image that carries SIRCL ring sessions,
such as the default image, they run on every layout setup forms
([fabrics of up to eight Sparks](install-fabrics.md#fabrics-of-up-to-eight-sparks)), on all its
Sparks or on some ([models on part of the fabric](install-fabrics.md#models-on-part-of-the-fabric)).

### Cable speed

A cable can stay up and count no errors while it carries far less than it
should. Models still decode at their usual speed, but prompt processing
(prefill) over the cable is slower. Status: **implemented**. The measurement
comes from the [cable speed record](../../performance/records/transport/fabric-cable-bandwidth-20261002.md);
no hardware run of the command itself is on record.

**What is measured.** Each port appears as two network functions that share
its cable; the check's output calls each one a link. A function reaches
about 109 Gb/s each way, the limit of the PCIe Gen5 x4 connection behind it,
and each such connection carries one function of each port.
`sudo sparkring cabling --bandwidth`, and setup as its last step, send RDMA
writes in both directions at once over each link: `ib_write_bw -b` with
1 MiB messages for 5 seconds, from the Debian package `perftest`, which the
SparkRing package depends on. A healthy link measures
about 213 Gb/s; 190 Gb/s or more counts as healthy. A one-way test does not
show the fault, and neither do RoCE retransmit or FEC counters: corrected-bit
counts differ by cable model.

**Which cables.** A pair's cable between the ports 0, and each ring cable
from port 0 of rank r to port 1 of rank r+1. The addresses come from the
setup record. A pair's second cable between the ports 1 has no fabric
addresses and is not measured. Links run one at a time, because two links
share each PCIe connection and parallel tests would disturb each other.

**Before each test.** RoCE GID index 3 of both ends must hold the link's
fabric address ([RoCE GID index 3](install-models.md#roce-gid-index-3)); otherwise the link
reports that instead of a speed. A link that cannot be tested names the
reason, such as `ib_write_bw` missing on a Spark or a test that did not
finish. Each test server runs under a time limit and stops when Node A is
done with it; it listens on a free TCP port from 18620 to 18639.

**Serving models.** The test fills a cable for several seconds per link and
slows a model that uses it. Cables that touch a serving model's Sparks are
skipped, also those of a [ring half](install-fabrics.md#two-models-on-one-ring);
`--while-serving` measures them anyway and notes that model traffic can lower
the result. Setup measures nothing while a model serves. The on-demand check
holds the installation lock, so no model starts meanwhile.

**Repair.** Reboot both Sparks on a degraded cable, then measure again.
Restarting the link (`ip link set down/up`) or the driver
(`devlink dev reload`) does not clear it. If the cable is still degraded
after the reboot, reseat it at both ends. Plugging cables in while the
Sparks run is a likely cause; it is not confirmed.

**Result.** The latest result is saved as
`/var/lib/sparkring/controller/fabric-bandwidth.json` (schema
`sparkring-fabric-bandwidth/v1`, the document `--json` prints). A check that
measured nothing, because a model served on every cable, keeps the saved
result. `sparkring status` shows its verdict and age and lists every cable
that is not healthy, with the repair steps for a degraded one; a result saved
for another setup of the Sparks counts as never measured.

## Re-form Sparks into another pair or ring

Sparks that belonged to other SparkRing clusters can form another pair, line
or ring:

1. Cable them as a [pair, line or ring](#cabling); `sudo sparkring cabling`
   names any cable to move.
2. Stop their models: on each Spark that was a Node A,
   `sudo sparkring down --execute`.
3. On the Spark that becomes Node A, review, then set up:

   ```bash
   sudo sparkring setup --name NAME --plan
   sudo sparkring setup --name NAME
   ```

Setup re-forms the Sparks when the Sparks cabled to Node A differ from its
cluster record, or when a cabled Spark keeps another cluster's setup. It
reaches each Spark over the LAN or the cables, as in
[Setup and access](#setup-and-access), and its plan lists by Spark what it
moves aside:

- the records of a Spark that was a Node A, in
  `/var/lib/sparkring/controller`; Node A keeps its SSH key;
- the admin network (`sr-control`) configuration and its services;
- the fabric record, its boot service and its routes;
- automatic recovery, mesh services and the ConnectX hairpin approval;
- fabric IPv4 addresses that SparkRing did not set. Setup replaces them after
  backing up their NetworkManager connections;
- the IPv6 link-local addresses of fabric connections made by hand: setup
  copies each connection's file aside and sets the hardware-derived form, so
  [RoCE GID index 3](install-models.md#roce-gid-index-3) holds the port's IPv4 address.

After the one `Proceed?` approval, or `--yes`, setup moves that state to
`/var/lib/sparkring/retired/STAMP/` on each Spark and keeps it there, with a
`receipt.json` that lists how to restore it. Node A's `reform.json` there
collects every Spark's receipt. Setup installs Node A's SparkRing on each
worker, which asks for that worker's `sudo` password once. Then it sets the
Sparks up as on a first setup, with renumbered fabric addresses.

- Setup stops while a SparkRing model runs on one of the Sparks and prints
  the command that stops it. It never stops a model itself.
- Checkpoints, images and caches in `/srv/sparkring` stay; `sparkring install`
  finds checkpoint copies there.
- Each Spark keeps its own identity, `/etc/sparkring/node.json`.
- Run setup again after an interruption; it skips finished steps.

## Security and host exposure

Review this list before approving `Proceed? [Y/n]`; it is how the installer
changes each Spark's network exposure.

**Open model API.** The OpenAI-compatible API listens with no API key on all
interfaces of the Spark that serves it: Node A, or Spark 2 for a model on
Sparks 2 and 3 ([where each half serves](install-fabrics.md#two-models-on-one-ring)). Anyone who
can reach its port can use the model, so keep that Spark on a trusted network
or firewall the port. `--api-bind` lets it listen on one address only, and
`--api-port` moves it ([API endpoint](install-models.md#api-endpoint)). Containers use
host networking, and the runtime-status dashboard
(`/v1/sparkring/status/view`) answers on the same port:

| Port | Profiles |
|---|---|
| 8000 | `qwen38-flash-next-tp2`, `glm53-flash-nvfp4-spark-tp2`, `swift15-qwen38-flash-next-tp2` |
| 8015 | `qwen38-flash-next-qad-tp4`, `glm53-flash-nvfp4-spark-tp4`, `deepseek-v41-flash-tp4`, `swift15-qwen38-flash-next-tp4` |
| 8020 | `mimo-v26-flash-mopd-tp2`, `mimo-v26-flash-mopd-tp4` |

**Passwordless sudo.** When noninteractive `sudo` is missing, the command
`needs_input` prints for a Spark writes `USER ALL=(ALL) NOPASSWD:ALL` to
`/etc/sudoers.d/USER` for the SSH account, giving it passwordless root on that
Spark. Review it before running it.

**Administration network.** Setup creates a WireGuard network over the fabric
links' IPv6 link-local addresses: interface `sr-control`, UDP port 51871,
addresses in `10.253.255.0/29` by default. The firewall accepts that UDP port
from link-local addresses on each primary cable's interface, and on each
[fallback path](install-models.md#admin-tunnel)'s interface only from that peer's address: its
link-local address on another cable, or its LAN IPv4 address on the LAN
interface. A Spark's fallback paths therefore expose UDP port 51871 on its
LAN interface to its tunnel peers' LAN addresses; WireGuard accepts
sessions only from the configured peer keys. A separate SSH service
(`sparkring-access.service`) listens on TCP port 2222 of each Spark's
administration address and admits only root with Node A's controller key,
`/var/lib/sparkring/controller/controller_ed25519`.

**Setup SSH service.** During first-use setup, `sparkring-seed.service` runs
an SSH server on TCP port 2222 on all IPv6 addresses of Node A and of any
worker prepared with `sparkring setup --worker-bundle`, admitting only root
with Node A's controller key. Setup disables it once the administration
network works on every Spark. If setup stops earlier, it stays enabled;
`sudo systemctl disable --now sparkring-seed.service` removes it.

**Internet sharing.** On by default (`SPARKRING_SHARE_INTERNET=yes`). Node A
forwards and masquerades traffic from the administration network and answers
workers' DNS with `dnsmasq`; each worker accepts every IPv4 destination
through Node A in its WireGuard configuration (`AllowedIPs 0.0.0.0/0`) and
sends DNS for all domains to Node A. If workers have their own network
connection, put `SPARKRING_SHARE_INTERNET=no` in a settings file and pass it
with `--env` on the first installation. Four-Spark rings whose workers have
no connection of their own need sharing
([outbound hosts](install-storage.md#downloads-storage-and-outbound-hosts)).

**Host announcement.** The package enables `avahi-daemon` (mDNS) and `lldpd`
(LLDP) with their default configuration, which announces on every interface,
and publishes a SparkRing mDNS service, `/etc/avahi/services/sparkring.service`.

Package removal leaves some of these in place
([What is installed](#what-is-installed)).

## If a worker has no SSH

A machine without remote access needs one local preparation step:

1. On Node A, run `sudo sparkring setup --worker-bundle`.
2. Copy the printed archive to a USB drive and extract it on each worker.
3. On each worker, run `sudo python3 install.py --apply --prepare`. It
   installs the bundled packages and enables access with Node A's public key.
4. On Node A, run `sudo sparkring setup --ssh-port 2222`.

Private keys and passwords are not copied to workers. The preparation listener
is the [setup SSH service](#security-and-host-exposure), disabled once
administration access works on every node.

## Optional preferences

Interactive setup needs no settings file. Repeated installations can use one:

```dotenv
SPARKRING_NAME=home
SPARKRING_SSH_USER=operator
SPARKRING_SHARE_INTERNET=yes
SPARKRING_LINK_POLICY=keep
```

`sudo sparkring install --env /path/to/settings.env` reads the setup keys
only for first-use setup, before the cluster is configured, and
`SPARKRING_DOWNLOAD_LIMIT` and `SPARKRING_RETAIN_DEPLOYMENTS` on every run;
`sudo sparkring setup --env /path/to/settings.env` reads it on every run.
An installation that completes saves `SPARKRING_RETAIN_DEPLOYMENTS` on
Node A, where later installations and `sparkring up` read it.
Values are parsed as literal settings, never sourced as shell code, and SSH
handles credential prompts.

| Key | Default | Accepted values | `sparkring setup` option |
|---|---|---|---|
| `SPARKRING_NAME` | `sparkring` | Lowercase letters, digits and `-`, starting with a letter, at most 35 characters | `--name` |
| `SPARKRING_SSH_USER` | `root`; without a settings file, the account that ran `sudo` ([Setup and access](#setup-and-access)) | A Linux account name | `--ssh-user` |
| `SPARKRING_SSH_PORT` | `22` | `22` or `2222` | `--ssh-port` |
| `SPARKRING_SHARE_INTERNET` | `yes` | `yes` or `no` | `--no-share-internet` |
| `SPARKRING_CONTROL_CIDR` | `10.253.255.0/29` | An IPv4 `/29` network | `--control-cidr` |
| `SPARKRING_FABRIC_CIDR` | `198.18.0.0/21` | An IPv4 `/16` through `/21` network that does not overlap the control network | `--fabric-cidr` |
| `SPARKRING_LINK_POLICY` | `keep` | `keep`, or `reset` to request reviewed replacement of fabric IPv4 settings | `--reset-links` |
| `SPARKRING_DOWNLOAD_LIMIT` | `none` | `none`, or a rate such as `850Mbit` or `2Gbit` ([details](install-storage.md#limit-the-download-rate)) | `sparkring install --download-limit`, which takes precedence |
| `SPARKRING_RETAIN_DEPLOYMENTS` | the value saved on Node A, else `2` | `off`, or the number of recent deployments of each profile to keep, `0` to `99` ([details](install-storage.md#automatic-release)) | `sparkring storage --retain-deployments` |

`sparkring install` passes only `--env`, `--yes` and `--stop-workloads` to
setup. `sparkring setup --plan` discovers and reviews through existing access
without configuring hosts; `sparkring install --plan` saves an installation
plan without updating workers or models.

## What is installed

The Debian package contains the CLI, host services, profile and deployment
code, an immutable source bundle and a file manifest, but **no model weights,
CUDA stack or inference image**: [images](images.md) supply the serving
software, and profile adapters own image admission and model startup. The
[standalone Compose files](compose.md) are usable on their own.

- Configuration is in `/etc/sparkring/`; private controller state and
  receipts are in `/var/lib/sparkring/controller/`.
- Workers use a private WireGuard administration tree over their existing
  IPv6 link-local fabric addresses
  ([Security and host exposure](#security-and-host-exposure)). Optional
  Internet sharing routes downloads and DNS through Node A; it does not move
  inference collectives into WireGuard.

**At boot**, after the [hairpin setting](install-fabrics.md#four-spark-rings) on four-Spark
rings, SparkRing's enabled host services start the administration network and
its SSH service, also over the remaining links and the
[fallback paths](install-models.md#admin-tunnel) if one administration link fails, and
`sparkring-fabric.service` restores the approved fabric routes,
per-interface IPv4 forwarding and forwarding rules; NetworkManager keeps the
fabric addresses. Afterwards `sparkring-agent` adds an approved route again
when the link it uses returns, and sets approved per-interface settings that
a driver restart reset
([Fabric addresses and routes](install-fabrics.md#fabric-addresses-and-routes)). Models start
only when requested, or when [automatic recovery](install-models.md#automatic-recovery)
restarts the active model after its last `up` completed; `sparkring down`
stops the selected deployment.

**Mesh start check.** The package's systemd generator,
`/usr/lib/systemd/system-generators/sparkring-hairpin-mesh-check`, adds a
start check to each mesh unit in `/etc/systemd/system`
(`sparkring-mesh.service` and `sparkring-*-mesh.service`) without changing
the unit file: on a four-Spark ring the unit starts only when the hairpin
setting is in effect; elsewhere the check passes. Each Spark of a four-Spark
ring records its approval of the setting in `/etc/sparkring/hairpin.json`.

**Removal.** `sudo apt remove sparkring` records which SparkRing host
services are enabled, then disables and stops them, including both SSH
services on port 2222 and the worker DNS service, and deletes the SparkRing
mDNS service file. It keeps:

- configuration, weights, caches, receipts and network state;
- any running model deployment, which keeps serving its open API;
- the passwordless sudo file, and `avahi-daemon` and `lldpd` enabled;
- until the Spark reboots, the WireGuard interface, forwarding settings and
  iptables rules already applied.

Reinstalling the package re-enables the recorded services and starts the
administration services; the fabric and hairpin services are enabled for the
next boot, not started. Installing or updating the package never restarts a
ConnectX driver. No command reverts setup's network, SSH, sudo or service
changes.

## Local build and tests

[Get the package](#get-the-package) builds the Debian package. The package has
no compiled host payload, so it can also be assembled on x86 Linux.

The tests need pytest and the other packages in
[requirements-dev.txt](../../requirements-dev.txt), which DGX OS does not
ship; install them in a virtual environment. On Ubuntu 24.04, including DGX
OS, `python3 -m venv` needs `python3-venv`
(`sudo apt-get install python3-venv`). From a clean committed checkout on
Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest runtime/host runtime/common/test_distribution.py -q
```

An optional Linux namespace rehearsal exercises real WireGuard between two and
four simulated hosts, with no physical interfaces:

```bash
sudo env SPARKRING_LINUX_LAB=1 .venv/bin/python -m pytest scripts/test_appliance_linux.py -q
```

## Lower-level commands and Compose sharing

`sparkring install` is the supported entry point. The underlying steps are
available for inspection and rehearsals:

```bash
python3 scripts/sparkring.py init --model MODEL --host spark0 --host spark1
python3 scripts/sparkring.py up            # review the stages
python3 scripts/sparkring.py up --execute
python3 scripts/sparkring.py status --refresh
python3 scripts/sparkring.py down --execute
```

- `init` discovers addresses read-only and saves `.sparkring/deployment` with
  the shared installer image. `--model` accepts `glm53`, `mimo26` or `qwen38`;
  the host count selects the profile.
- For an offline site, fill in
  [the site example](../../profiles/install-site.example.json) and pass
  `--site YOUR_FILE` instead of `--host`.
- No live command runs without `--execute` except discovery and status
  refresh.

A site's checkpoint path (`<workspace>/models/<revision>` unless a row names
another) becomes a SparkRing checkpoint directory. Docker's download mount and
rsync's destination name its staging directory by path, so SparkRing claims
the path only when:

- every existing directory above it is writable by its owner alone or carries
  the sticky bit, as `/tmp` does; and
- an existing directory at the path is empty, owned by root and writable by
  root alone.

Keep it below directories that only root or the operator can change: an
account that owns a directory above it could still rename what is inside.

`sparkring export --share --output profile-template.zip` writes a portable
template: the pinned profile, the image lock, an example site and per-rank
Compose files with the deployment's [serving settings](install-models.md#serving-settings). It
excludes private addresses, paths, receipts and source bundles.
`sparkring export --output private-deployment.zip` keeps the actual
configuration. Compose is the container format, not a multi-host scheduler:
each host runs its own rank, and Compose alone does not configure RDMA.

Validate a Compose file locally, without a Docker daemon, images or GPUs:

```bash
python3 scripts/sparkring.py validate-compose compose.yaml
python3 scripts/sparkring.py validate-compose --all --output .sparkring/compose-validation.json
```

It checks profile identity and settings, resolves every rank with example
inputs, tests missing-variable guards and simulates rank registration. It runs
no GPU, RDMA or inference code. [Compose](compose.md) covers the standalone
recipes.
