# Install SparkRing: models, profiles and runtime status

Installing models, serving settings, thinking defaults, image and profile selection, status observations, and recovery when a model stops serving.

Part of the [Install SparkRing reference](install-reference.md) · [Quick install](install.md) · [Commands](commands.md)

## Install a model

`sudo sparkring install --profile PROFILE` on Node A installs one installer
profile ([commands](install.md#install)) and ends with `Model ready:` and the
served model, Spark positions and recorded host names, and elapsed time.
The card lists the profile, TP size and transport, observed capacity when
available, the API, `Model status` and `Ring dashboard` addresses, the
`Thinking` mode, effective level and available levels, and a `Test it` request. `Start again` repeats
this installation's saved command. Suggested install commands repeat explicit
serving choices; inherited profile defaults remain defaults on the next install.
`Stop`, `Recovery` and `Uninstall` name the corresponding commands. See the
[API endpoint](#api-endpoint) and [dashboards](dashboard.md).
Without `--profile`, it lists the installer profiles for the
cabled node count and asks for one.

### Questions and approvals

First use lists everything setup will do and asks `Proceed? [Y/n]` (Enter
approves). That covers:

- discovery, and trusting each cabled Spark's SSH host key on first contact
  (setup prints the recorded fingerprints);
- package installation and the administration network;
- fabric addressing, including replacing incompatible fabric IPv4 settings
  ([Setup and access](install-package.md#setup-and-access));
- on four Sparks, the ConnectX driver restarts for the
  [hairpin setting](install-fabrics.md#four-spark-rings);
- the first model installation, unless the checkpoint plan downloads more than
  1 GiB or a Spark's search stopped early or failed. Then it prints the plan
  and asks `Proceed with this checkpoint plan? [y/N]`; answer `y`. Enter
  cancels; setup stays complete and the same command asks again.

Asked separately: each worker's SSH password when no key login exists, a
non-root worker account's sudo password (twice), and stopping any running GPU
container, which always needs its own answer or `--stop-workloads`. In a
terminal, a run without `--yes` and without the API options also asks, before
it searches the Sparks, which address the model's API listens on and which
port it uses ([API endpoint](#api-endpoint)); Enter keeps both. Setup
signs in to each Spark once; that Spark's inventory identifies its other
fabric functions and return paths.

Before it asks, the plan prints a `Warning:` line for each check of the
[enhancement catalog](../../performance/enhancements.md) (`checks` in
`performance/enhancements.json`) that rank 0's rendered container meets, such
as MXFP8 or NVFP4 dense linears without `--linear-backend`, which run on a
slow default kernel. No catalog profile meets one; a warning names a changed
setting to review before approving.

### What a run does

It updates workers from Node A's package through a bundle of the package and
its dependencies. Each worker's copy in `/var/tmp` is removed once that
worker runs Node A's revision, and Node A's copy when the update ends. It
reuses cached images and weights, copies missing assets over verified fabric
paths, and prepares assets before stopping the running managed model;
preparation never creates, starts or stops a model container. If the switch fails, it attempts recovery from the
retained deployment and records the outcome. Before each model container
starts:

- **GPU access.** Docker must give the container its GPU through the NVIDIA
  CDI specification, `/var/run/cdi/nvidia.yaml`. Otherwise Docker falls back
  to the NVIDIA runtime hook, and the next systemd reload on the host (snapd
  performs them on its own) removes the container's GPU access; a starting
  model then stops with NVML `Unknown Error`. Each Spark therefore enables
  NVIDIA's `nvidia-cdi-refresh.service`, which DGX OS ships disabled, so the
  specification is written at every boot, and starts it when the
  specification is missing.

  If startup reports `Unit file nvidia-cdi-refresh.service does not exist`,
  use the `Stopped: Node N: Start model` line to identify the failing rank
  and match it to its Spark in the deployment. On that host, run
  `nvidia-ctk --version` and
  `systemctl show -p LoadState nvidia-cdi-refresh.service`.
  `LoadState=not-found` means the unit is missing. Install or update the host
  NVIDIA Container Toolkit to a release with automatic CDI refresh, which
  NVIDIA introduced in Toolkit 1.18.0. Follow the
  [NVIDIA CDI guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html).
  Before retrying, confirm that the unit reports `LoadState=loaded`,
  `/var/run/cdi/nvidia.yaml` exists, and `nvidia-ctk cdi list` includes
  `nvidia.com/gpu=all`.

- **Memory.** A GB10's GPU allocates from the same memory as the CPU, so the
  page cache that checkpoint reads and the previous model leave behind counts
  against the free memory vLLM checks at startup (`--gpu-memory-utilization`
  of the total). Before any container of the deployment starts, Node A has
  every Spark of the deployment write back dirty pages and drop its page,
  dentry and inode caches, then reads `MemAvailable` every 5 s until two
  readings differ by less than 256 MiB on every Spark (at most 180 s) and
  prints each Spark's available memory. When a Spark has less available
  memory than vLLM asks for, the start is refused with each such Spark's
  available memory, total and vLLM's share, and a switch recovers the
  previous model. Then, immediately before its container starts, each Spark
  drops its caches again and compacts free memory, so the model starts from
  cleared memory and reads its weights from disk. Every installer profile
  sets `--gpu-memory-utilization`; all but the DeepSeek-V4.1-Flash profiles
  also fix the KV cache size with `--kv-cache-memory-bytes`, so the page
  cache cannot shrink their KV pool, only stop their start. Before it waits,
  the start is also refused when vLLM's share plus the pinned host memory of
  a SparkCache connector (its capture slots and CUDA restore arenas, from the
  connector settings) exceeds a Spark's total less 6 GiB for the system, as
  `Not starting: the model's memory does not fit on HOST (vLLM's share 0.87 of
  121.69 GiB is 105.87 GiB, SparkCache pins 16.25 GiB, together 122.12 GiB,
  above 115.69 GiB: ...)`. With caches dropped and no model running, a GB10
  Spark holds 5.0-5.3 GiB of its 121.69 GiB for the system.

Once the model serves, the run releases what older deployments hold on the
Sparks ([automatic release](install-storage.md#automatic-release)).

The installer does not manage the page cache while a model serves. Another
team's GB10 notes (not reproduced here) report that the page cache took
CUDA-visible memory one for one (a 37 GiB cache cost 47.4 GiB of CUDA memory)
and that they flush the cache periodically and set `vm.swappiness=10`. Both
are host settings that SparkRing neither applies nor has measured
(**unsupported**); a site that adopts them owns them, for example
`sudo sysctl -w vm.swappiness=10` (DGX OS default 60) and a timer that runs
`sync; echo 3 | sudo tee /proc/sys/vm/drop_caches`.

### Running the command again

- **Same package, model serving:** it keeps running. Serving means its
  container runs on every Spark and every ring check passes (four Sparks) or
  every fabric address is in RoCE GID index 3 (pair).
- **Model not serving**, for example after one Spark restarted: it stops the
  model on every Spark and starts it again, because the Sparks that stayed up
  keep a model waiting for the restarted one.
- **Package from another source revision**, even one differing only in
  documentation or profile text: a separate deployment, because the
  deployment lock and ID cover the source revision and the source bundle's
  SHA-256, and its directory, workspace and container names derive from the
  source revision. It is prepared, then replaces the running model, which
  restarts the model.
- **Preparation failed or was interrupted** before the switch, for example by
  a storage check, a download error or Ctrl-C: the same choices restart
  preparation, re-verify what the earlier attempt left and continue an
  unfinished checkpoint download.
- **Switch interrupted** while it stopped the running model or started the
  selected one, for example because a Spark restarted: the same command
  resumes the switch. Another profile or checkpoint replaces it instead: after
  the GPU check, the installer stops the unfinished model through its own
  deployment and switches from the last model that served.
  `sudo sparkring install --cancel` settles it without installing anything
  ([cancel an installation](commands.md#cancel-an-installation)).
- **Selected model's last start did not complete**, for example when a first
  installation failed its readiness check or a restart of the installed model
  failed: the same command first stops that model on every Spark, then
  prepares and starts it again. The stop checks ownership labels and stops
  only that model's containers, so another model that serves keeps serving
  until the switch. A stop of the selected model that did not complete
  finishes first; a stop action whose outcome is uncertain, for example one
  that timed out, stops the command before any preparation until its receipt
  and the Spark are inspected.
- **A file missing from, or changed in, SparkRing's own checkpoint
  directory:** the run copies it from another Spark or downloads it again.
  A copy you named with `--model-path` and that SparkRing serves in place is
  never repaired; restore its files, or install without naming it.

For any other operation, inspect an execution receipt that says `running` or
`uncertain`, and the host state, before recovery; do not delete receipts to
force a blind retry.

### A start that does not become ready

Once every Spark's model container runs, Node A waits for the API on Node 0
(`Node 0: Wait for API readiness`). Node N is rank N. The start fails, and
the console prints the error after `Error:`, when:

| Error | Cause |
|---|---|
| `API rank exited during startup` | Node 0's model container exited. |
| `API health check failed; inspect this rank's logs` | Node 0's container health check reported `unhealthy`. |
| `Readiness exceeded 30 minutes; inspect logs before restarting` | The API was not ready after 30 minutes. |
| `Rank N's model container on HOST stopped while rank 0 was loading (exit code CODE)` | Docker on Node N reports its model container stopped. |
| `Rank N's model container on HOST was removed while rank 0 was loading` | Docker on Node N has no model container. |

During the wait, Node A asks every other Spark every 5 seconds whether its
model container runs, with the check that confirmed the container started.
Only Docker's answer counts: a check that cannot reach the Spark, takes
longer than 60 seconds or fails in any other way is repeated 5 seconds later,
and a Spark still loading the model answers that its container runs. A
stopped container on another Spark therefore fails the start within about 10
seconds; Node 0's model itself notices a missing rank only when its
collective operations time out, about 11 minutes on two Sparks.

- `install-details.log` (`sudo sparkring logs --details`) holds the last 5
  lines of the stopped container's log, above the error.
- Node 0's model container keeps running until the model is stopped or it
  gives up on the missing rank.
- The start is recorded as incomplete, as for every error in the table.

### RoCE GID index 3

Installer containers run NCCL on RoCE GID index 3 for every fabric function:
profiles set `NCCL_IB_GID_INDEX=3`. The installer image's RoCEnante transport
instead reads each HCA's index at startup and uses index 3 only for a device
whose GID table does not identify its fabric address
([GID index per port](../../integrations/vllm/rocenante_prepared/README.md#gid-index-per-port)).

The index is not a fixed property of an address. When a link drops while a
model holds the address's GID entry, as on the Sparks cabled to one that
restarts, the address's RoCE v2 GID returns at another index, and a Spark's
ports facing the restarted Spark can differ from its other ports. Before a
pair's model starts, each Spark therefore re-adds a fabric address whose RoCE
GID has left index 3, as the [ring step](install-fabrics.md#the-rings-mesh) does on four
Sparks, because NCCL needs index 3 to hold the address's GID on every HCA.

The pair's GID check and the ring step locate each address's RoCE v2 GID with
the resolver in
[`spark_roce_gid.py`](../../integrations/vllm/spark_roce_gid.py), which reads
the host's GID table. A failed pair check names the index the GID moved to, or
the RoCE v2 entries present when the address has none. To see the index on a
Spark:

```bash
python3 /usr/lib/sparkring/integrations/vllm/spark_roce_gid.py DEVICE ADDRESS
```

Index 3 also needs exactly one IPv6 link-local address per fabric function,
derived from its hardware address. SparkRing's fabric connections use
NetworkManager's `ipv6.addr-gen-mode eui64`. A connection made by hand often
uses `default` or `stable-privacy`, which adds another link-local address and
moves the IPv4 GID to a higher index. Setup then stops, names the connection
and the fix:

```bash
nmcli connection modify CONNECTION ipv6.addr-gen-mode eui64
nmcli connection up CONNECTION
```

### Scripts and JSON

For an LLM or a repeatable installation:

```bash
sudo sparkring install --profile PROFILE --plan --json
sudo sparkring install --profile PROFILE --yes --json
sudo sparkring status --refresh --json
```

- `--json` writes one result to stdout; progress stays on stderr and in the
  log. Exit codes: 0 success or plan, 3 missing input, 2 failure.
- `needs_input` names the required choice, such as profile, approval, storage
  or checkpoint. `driver` means a four-Spark ConnectX driver restart cannot
  run; its details list what to stop or what did not complete.
- `--yes` approves, without a terminal, model replacement, first-use setup
  and, on an idle four-Spark ring, the ConnectX driver restarts. It does not
  trust unknown SSH host keys or authorize stopping unrelated workloads.
- `--plan` lists a needed four-Spark ConnectX step as `apply-hairpin-setting`.
- A configured ring is inspected without changing links; review cable or
  network changes separately with `sparkring setup`.
- With a [download limit](install-storage.md#limit-the-download-rate), the result holds it in
  `download_limit_bps`, in bits per second.
- A `complete` result also holds the card's fields: `dashboard_url`, the
  model's status page that the card prints as `Model status:` (null when the
  image has no status page), `sparkring_dashboard_url`, the
  [SparkRing dashboard](dashboard.md#every-model-on-one-page) on Node A that
  the card prints as `Ring dashboard:` (null while its service is off),
  `example_request` (a `curl` command for
  `/v1/chat/completions` with the served model name) and `commands` with
  `start_again` (this installation's saved checkpoint command), `switch_back`
  (the previous deployment's command, retained for JSON readers), `stop` and
  `remove`. `group.hostnames` follows `group.positions` in deployment order;
  `elapsed_seconds` uses a monotonic clock from the start of installation.
  `capacity`, when present, contains observed `context_length`, `kv_tokens`
  and `max_requests` from the smoke receipt's start checks. Profiles without
  these observations omit the values; profile defaults are not substituted.
  KV token counts use one decimal below 10M and whole millions from 10M.
- With `--api-address`, `api_url`, `dashboard_url` and `example_request` use
  that address, and `check_url` holds the URL that SparkRing's own checks use
  ([API endpoint](#api-endpoint)). `serving` lists `api_port` and `api_bind`
  with the other serving settings.
- `retention` reports [automatic release](install-storage.md#automatic-release): `state` is
  `released`, `nothing`, `off` or `failed` (with `message`); a release lists
  the `released` deployments, `freed_bytes` and each Spark's results, with
  refusals in `errors`.
- `--events FILE` adds a line-by-line progress stream
  ([Event stream](#event-stream)); the result on stdout stays the same.

### Event stream

`sudo sparkring install ... --events FILE` writes one JSON object per line to
`FILE` as the installation runs, replacing what `FILE` held. Stdout keeps its
single result and stderr its human progress, so the stream goes to its own
file. A reader follows it with `tail -f FILE`, or reads a named pipe made with
`mkfifo FILE`; the installation then waits until the reader opens the pipe.
The first event starts the run (`phase` `install`); the last carries its
result.

| Field | Present | Meaning |
|---|---|---|
| `schema` | always | `sparkring-install-event/v1` |
| `time` | always | ISO 8601 time with UTC offset |
| `state` | always | `start`, `working` (every 30 s while a step runs), `done`, `failed` or `error` (a failure's message); in the last event, the result's `complete`, `planned`, `needs_input` or `failed` |
| `label` | always | The progress text, such as `Node 0: Wait for API readiness` |
| `node` | always | The Spark's node number, or null for work that is not one Spark's |
| `phase` | always | A step key, such as `install`, `ready`, `start` or `model-fetch`, or null |
| `elapsed_s` | steps | Seconds since the step started |
| `detail` | `working` | The text appended to the "Still working" line |
| `bytes_done`, `bytes_total`, `percent` | download | Bytes of the Hugging Face download in place so far and in total |
| `rate_bps`, `eta_s` | download | Recent rate in bits per second and seconds left, once bytes move |
| `log_quiet_s` | readiness | Seconds since the model's log last changed |
| `message` | `error`, result | The failure or question text |
| `field` | `needs_input` result | The input the installation needs |
| `api_url` | `complete` result | The model's API address |

Fields may be added; readers ignore keys they do not know.

### Logs

Follow the installation from another terminal:

```bash
sudo sparkring logs --follow
```

- Concise timestamped progress is appended to
  `/var/log/sparkring/install.log`; long steps report that they are still
  working every 30 seconds.
- A Hugging Face download adds its progress to that line, for example
  `121 of 166 GiB, 850 Mb/s, about 7 min left`, measured from the bytes in its
  staging directory on Node A.
- While Node 0 waits for the API, the line names the model's startup step from
  the last 200 lines of its container log: `loading weights (shard 42/131)`,
  `weights loaded`, `compiling kernels`, `tuning kernels`,
  `setting up the KV cache`, `capturing CUDA graphs`, `warming up` or
  `starting the API server`. Without a recognized line it names none. After 5
  minutes without a new log line it adds, for example,
  `no new model log output for 6 min`. The wait ends after 30 minutes, or
  sooner when a rank stops ([errors](#a-start-that-does-not-become-ready)).
- Verbose command output goes to `install-details.log`;
  `sparkring logs --details --follow` shows it when investigating an error.
- Credentials entered through SSH are not recorded.
- Interactive terminals show colored results and a spinner; saved logs and
  piped output stay plain. The follower's spinner means it awaits log lines,
  not that the model is ready. The commands a message suggests, such as
  `sudo sparkring fabric verify` in a `status` line, print in bold cyan on a
  terminal; `install`, `setup`, `up`, `down`, `status`, `recover`, `check`,
  `models`, `fabric` and `logs` accept `--color=auto|always|never`, which
  overrides the `SPARKRING_COLOR` variable. `always` keeps the colour on a
  non-terminal, for `watch -c sudo sparkring status --color=always`.
- `sparkring logs --plain` drops terminal decoration from the follower. For
  `sparkring install` itself, set `NO_COLOR` through `sudo`, which does not
  pass the caller's environment: `sudo env NO_COLOR=1 sparkring install ...`.
- `install.log` contains plain text without colour markers. `logs` and
  `logs --follow` restore the card's command highlights on replay, including
  `curl` and package removal only inside a `Model ready` card. `--plain`,
  `--details`, automatic colour with `NO_COLOR`, and `--color=never` keep
  replay plain. A pipe stays plain unless `--color=always` is selected.
- From Windows PowerShell: `ssh -t NODE_A "sudo sparkring logs --follow"`
  (`NODE_A` is Node A's SSH address).

## Serving image and profiles

Without `--image`, every installer profile runs on one shared ARM64 serving
image, the image of release 2026.10.5, pinned by its
[installer image lock](../../runtime/releases/dev-20261016-sparkcache-4a17f1f5198e-status038/installer-image.json)
(`sparkring-installer-image/v3`):

| Item | Identifier |
|---|---|
| Image | `ghcr.io/fujitsupolycom/sparkring@sha256:ac313f040fe3e04238ad8ff152cf7fb427a050f40e0848c2e326c5b6b8717dfd` |
| Tag | `dev-20261016-sparkcache-4a17f1f5198e-status038` |
| Configuration | `sha256:f625053225d4b57bfd7d0bb2e8348fea38e69472b10cef87c4701928abc7c4a8` |
| Parent image | Release 2026.10.4's `dev-20261013-dcp2prefill-status038-sircl-tp6`, configuration `sha256:3cc9a81fd344fe52fe9cc261b46dc051e3c3f494e51b8142846a5f854835c502`; its parent is release 2026.10.2's `dev-20261010-kraken-csf-sircl032-libsircl060cd-plugins-status036` |
| Transports | `sircl` (SIRCL 0.3.2, ABI 9), `prepared` and `libsircl` (libsircl 0.6.0) |
| vLLM build | `sparkring-kraken-bc9ea774-tp2-dcp2-prefill`, which reads the CSF checkpoints and admits GLM-5.3-Flash at TP2/DCP2 |
| vLLM plugins | `glm53full_speedups` 1.1.0, `glm_dcp_decode_comm` 2.0.1, `glm_dsa_indexer_split` 1.1.0 |
| Runtime-status dashboard | 0.3.8 |
| Size recorded in the lock | 15,283,745,437 bytes to download, 31,898,421,029 bytes unpacked |

The image adds one layer to its parent: SparkCache for GLM-5.3-Flash,
Qwen3.8-Flash-Next and DeepSeek-V4.1-Flash, with the connector logging the
dashboard reads. Its parent added the TP2/DCP2 prefill admission,
runtime-status 0.3.7 and 0.3.8, and a SIRCL layer whose ring sessions admit
GLM-5.3 on six Sparks to release 2026.10.2's image. The
[release record](../../runtime/releases/dev-20261016-sparkcache-4a17f1f5198e-status038/README.md) states its layers, evidence and limitations.
`sparkring install` picks the newest published, unarchived v3 image that
carries SIRCL (`default_row` in
[image_lock.py](../../runtime/common/image_lock.py)); without one it falls
back to `installer_image.DEFAULT_LOCK`, release 2026.10.1's lock, which is
also the image of Compose exports.

Release 2026.10.2's image, `dev-20261010-kraken-csf-sircl032-libsircl060cd-plugins-status036` (`--image 2026.10.2`), is the rollback
image. It carries the same transports and plugins, the vLLM build
`sparkring-kraken-beta-20261007-bc9ea774` and runtime-status 0.3.6, and
admits every profile of the default image except
`glm53-flash-nvfp4-spark-tp2-dcp2` and `glm53-nvfp4-csf-tp6`
([release record](../../runtime/releases/dev-20261010-kraken-csf-sircl032-libsircl060cd-plugins-status036/README.md)).

Release 2026.10.1's image, `dev-20261004-kraken-cuda1342-nccl2323-status034`
(`--image 2026.10.1`), carries the prepared transport only. It adds two layers
to `eugr/spark-vllm-b12x` nightly-20261001: SparkRing's merges of Local
Inference Lab's Karmic Kraken beta vLLM and B12X branches (branches
`sparkring/kraken-beta-20261004`) with its transports, features and
runtime-status 0.3.4, then the CUDA 13.4.2 and NCCL 2.32.3 toolchain. The
[composition record](../../runtime/images/compositions/external-kraken-20261004/README.md)
lists the source commits and pinned inputs; the image's
[publication record](../../runtime/releases/dev-20261004-kraken-cuda1342-nccl2323-status034/publication.json)
describes both layers. The image of release 2026.10.0,
`dev-20261001-kraken-cuda1342-nccl2323-status034`, has the same base,
integration assets and toolchain, and the vLLM and B12X sources of branches
`sparkring/kraken-beta-20261001`; `--image 2026.10.0` selects it
([Another image](#another-image)).

Installer image names read `dev-DATE-CHANGE-statusNNN`:

| Part | Meaning |
|---|---|
| `dev` | SparkRing's development image series; a GitHub release tag such as `2026.10.1` publishes one |
| DATE | The day the image was composed |
| CHANGE | Where present, what the image adds over its parent, or its image line: `kraken` is the line built on Local Inference Lab's `karmic-kraken-beta` vLLM and B12X branches |
| `status034` | Runtime-status dashboard 0.3.4 |

Images named before this form also carry their CUDA and NCCL releases after
CHANGE: `cuda1342` (or `cu1342`) is CUDA 13.4.2 and `nccl2323` is NCCL 2.32.3.
Newer names leave them out; the image lock's toolchain receipt records them.

Older guides name Local Inference Lab's vLLM releases R33, R35 and R37 of its
Jovian Judgement line. `jovian-r33` is SparkRing's ARM64 rebuild of R33. LIL
abbreviates Local Inference Lab, as in the compositions `lil-r37-*` built on
R37 ([image names](../development/releases.md)).

`sparkring models` lists exact model/version/quantization/topology profiles,
including guide-only ones with their guides, and marks only these as
installer-supported; family names such as `qwen` are ambiguous and rejected:

| Profiles | Checkpoint | Speculative decoding |
|---|---|---|
| `qwen38-flash-next-tp2` | Qwen3.8-Flash-Next NVFP4-MXFP8 CSF QAD, revision `dc5b8ab2fa14`, on an image whose vLLM reads it, the default image among them; Qwen3.8 Flash Next NVFP4 QAD step 5500, revision `60215d26cf5e` (branch `qad-step5500-ple1000`), on every other image, 2026.10.1's among them | MTP, three tokens, probabilistic drafting |
| `qwen38-flash-next-qad-tp4` | Qwen3.8 Flash Next NVFP4 QAD step 5500, revision `60215d26cf5e` (branch `qad-step5500-ple1000`) | MTP, three tokens, probabilistic drafting |
| `glm53-flash-nvfp4-spark-tp2`, `glm53-flash-nvfp4-spark-tp4` | GLM-5.3-Flash NVFP4-MXFP8 CSF QAD, revision `dec48abd33ef`, on an image whose vLLM reads it, the default image among them; GLM-5.3-Flash NVFP4-Spark, revision `a608241037e4`, on every other image, 2026.10.1's among them | MTP, three tokens (MTP3) |
| `deepseek-v41-flash-sparkcache-tp4` | DeepSeek V4.1 TP4/DCP1 with SparkCache; Experimental (research-only), admitted by the default image, release 2026.10.5's; the [hardware gates](../../profiles/deepseek-v41-flash-sparkcache-tp4/HARDWARE.md) state what remains open; same checkpoints (`original`, `1017`) and API port 8015 as the cache-off profile | DSpark5 |
| `qwen38-flash-next-csf-sparkcache-tp2`, `qwen38-flash-next-step5500-sparkcache-tp4` | Qwen CSF TP2 and QAD step-5500 TP4 with SparkCache; Experimental (research-only), admitted by the default image, release 2026.10.5's; the [hardware plan](../research/qwen38-sparkcache.md) states the gates | MTP3 |
| `glm53-flash-nvfp4-sparkcache-crc32-tp2`, `glm53-flash-nvfp4-sparkcache-crc32-tp4` | GLM-5.3-Flash CSF TP2 and TP4 with SparkCache; Experimental (research-only), admitted by the default image, release 2026.10.5's | MTP3 |
| `glm53-flash-nvfp4-sparkcache-tp2`, `glm53-flash-nvfp4-sparkcache-tp4` | GLM-5.3-Flash NVFP4-MXFP8 CSF QAD, revision `dec48abd33ef`, with SparkCache persistent context; research-only, installs only on an image whose lock lists it (the derived layer of `runtime/images/compositions/installer-sparkcache-gab86b70`) | MTP, three tokens (MTP3) |
| `glm53-flash-nvfp4-spark-tp2-dcp2` | GLM-5.3-Flash NVFP4-MXFP8 CSF QAD, revision `dec48abd33ef`, with decode-context parallelism 2; research-only, installs only on an image whose lock lists it | MTP, three tokens (MTP3) |
| `mimo-v26-flash-mopd-tp2`, `mimo-v26-flash-mopd-tp4` | MiMo-V2.6-Flash-MOPD, revision `2479e2d0029e` | DFlash5 |
| `deepseek-v41-flash-tp4` | DeepSeek-V4.1-Flash, revision `dba1be0a40aa` | DSpark, five tokens, probabilistic drafting, adaptive verification |
| `swift15-qwen38-flash-next-tp2`, `swift15-qwen38-flash-next-tp4` | Swift 1.5 Qwen3.8-Flash-Next NVFP4, revision `3ff0520224f2` | MTP, three tokens, probabilistic drafting |
| `glm53-flash-csf-tp8` | GLM-5.3-Flash NVFP4-MXFP8 CSF QAD, revision `dec48abd33ef` | MTP, three tokens (MTP3) |
| `glm53-nvfp4-tp8` | GLM-5.3 NVFP4, revision `b472e4ee53f6` | MTP, two tokens, probabilistic drafting |
| `glm53-nvfp4-csf-tp8` | GLM-5.3 NVFP4-CSF, revision `a4d406932f2d`, served from its serving directory ([derived checkpoints](install-checkpoints.md#derived-checkpoints)) | MTP, two tokens, probabilistic drafting |
| `deepseek-v41-flash-tp8` | DeepSeek-V4.1-Flash, revision `dba1be0a40aa` | DSpark, five tokens, probabilistic drafting, adaptive verification |
| `qwen38-flash-next-qad-tp8` | Qwen3.8 Flash Next NVFP4 QAD step 5500, revision `60215d26cf5e` | MTP, three tokens, probabilistic drafting |

- The table names each profile's default checkpoint. The Qwen profiles of
  two and four Sparks and the GLM-5.3-Flash profiles of two and four Sparks
  also install other checkpoints
  ([Another checkpoint of a profile](install-checkpoints.md#another-checkpoint-of-a-profile)).
- The CSF checkpoints of GLM-5.3-Flash and Qwen3.8-Flash-Next need an image
  whose vLLM is SIRCL's pinned build `sparkring-kraken-beta-20261007-bc9ea774`,
  listed in the lock's `sircl.vllm_pins`, such as the default image of
  release 2026.10.2 and the image that the
  [`dev-20261007-kraken-csf-sircl-cuda1342-nccl2323-status034` recipe](../../runtime/releases/dev-20261007-kraken-csf-sircl-cuda1342-nccl2323-status034/README.md)
  builds. On such an image the GLM-5.3-Flash profiles of two and four Sparks
  and `qwen38-flash-next-tp2` install their CSF checkpoint without
  `--checkpoint`; on every other image, 2026.10.1's among them, they install
  NVFP4-Spark and Qwen step 5500. `glm53-flash-csf-tp8` serves only
  the CSF checkpoint, and the installer refuses it on any other image.
- `glm53-flash-tp2` and `glm53-flash-tp4` are other names of
  `glm53-flash-nvfp4-spark-tp2` and `glm53-flash-nvfp4-spark-tp4`, whose IDs
  name the checkpoint they install where CSF cannot be read.
  `qwen38-flash-next-tp4` and `qwen38-flash-next-tp8` are other names of
  `qwen38-flash-next-qad-tp4` and `qwen38-flash-next-qad-tp8`, following the
  two-Spark profile's ID `qwen38-flash-next-tp2`. `install --profile`, `up`,
  `status`, `down` and `images --profile` accept these names; the
  deployment, its records and its status keep the profile ID.
- `glm53-flash-nvfp4-sparkcache-tp2` and `glm53-flash-nvfp4-sparkcache-tp4`
  are research-only SparkCache variants of the GLM-5.3-Flash profiles of two
  and four Sparks. They serve only the CSF checkpoint and enable the
  SparkContextCacheConnector against the lease contract of the derived layer
  `runtime/images/compositions/installer-sparkcache-gab86b70`; no published
  image lock lists them, so `sparkring install` refuses them on every image of
  this package except an image whose lock that layer's record step wrote. They
  keep no Compose export, and `sudo sparkring check` reports the connector's
  state for a deployment that runs one.
- `glm53-flash-nvfp4-spark-tp2-dcp2` is a research-only variant of
  `glm53-flash-nvfp4-spark-tp2` that serves the CSF checkpoint with
  decode-context parallelism 2: the pair splits the KV cache, which holds
  about twice the tokens of the same memory at decode-context parallelism 1
  ([guide](../../profiles/glm53-flash-nvfp4-spark-tp2-dcp2/README.md)). It
  installs on an image whose lock lists it, such as the default image of
  release 2026.10.5; `sparkring images --profile glm53-flash-nvfp4-spark-tp2-dcp2`
  shows which, and `--image NAME` selects another.
  That image's vLLM is the pinned TP2/DCP2 prefill build
  `sparkring-kraken-bc9ea774-tp2-dcp2-prefill`, which reads CSF; the
  installer refuses the profile on any other image. It keeps no Compose
  export. `glm53-flash-tp2-dcp2` is its other name.
- `glm53-nvfp4-tp8` loads the vLLM plugins `glm_dsa_indexer_split`,
  `glm53full_speedups` and `glm_dcp_decode_comm` (the last with its items
  off), which the GLM-5.3 plugin layer
  ([derive_glm53_plugins.py](../../runtime/images/derive_glm53_plugins.py))
  adds; it needs an image whose lock lists all three in `vllm_plugins`, and
  the installer refuses it on any other image.
- `glm53-nvfp4-csf-tp8` keeps every setting of `glm53-nvfp4-tp8` and serves
  the same weights from Local Inference Lab's NVFP4-CSF container
  (`--quantization nvfp4_csf --load-format nvfp4_csf`, no `--hf-overrides`).
  It needs both that image's plugins and the vLLM build that reads CSF, and
  the plan states that its checkpoint is research-only. No image lock this
  package carries lists it: it installs with `--image-lock FILE`, a lock
  that lists it.
- Installer profiles run with vLLM's native prefix cache on. SparkCache is
  enabled only by the explicitly named SparkCache variants. It keeps the
  prefix KV cache on disk across restarts.
- The eight-Spark profiles (`-tp8`, research-only) run on every Spark of an
  eight-Spark ring and only on SIRCL ring sessions. They install on an image
  lock (`sparkring-installer-image/v3`) whose image carries the SIRCL layer
  and lists them: the default image's, release 2026.10.5's, lists every one
  except `qwen38-flash-next-qad-tp8` and `glm53-nvfp4-csf-tp8`; a
  development lock is selected with `--image-lock FILE`. They are listed in the research catalog,
  [research-catalog.json](../../profiles/research-catalog.json), outside every
  Compose deployment's identity. They have no Compose files
  ([Models on part of the fabric](install-fabrics.md#models-on-part-of-the-fabric)).
- Profiles that select other images, such as the `shared-2026.09.3` release,
  keep their own guides; `sparkring install` does not install them.
- `--image NAME` runs a profile on another installer image this package
  records ([Another image](#another-image)). `--image-lock FILE` replaces the
  shared lock for a development rehearsal and must list the selected profile.

### Another image

`sparkring images` lists the installer images this package records, the
default first, with the GitHub release that published each and the profiles
each runs. `--image NAME` installs a profile on one of them:

```bash
sudo sparkring install --profile qwen38-flash-next-tp2 --image statusrows
```

`NAME` is an image's full name
(`dev-20261001-statusrows-cuda1342-nccl2323-status034`), the release tag that
published it (`2026.10.0`), or a part of the name that only one image has
(`statusrows`, `portgid`). `sparkring images --profile PROFILE` lists only the
images that run that profile.

- The image is part of the deployment: another image installs a separate
  deployment, and the one it replaces becomes the rollback target, as with
  another checkpoint. Running the command without `--image` returns to the
  default image; naming the default image is the same as leaving `--image`
  out.
- Each profile's measurements name the image they ran on. On an image other
  than the default, each Spark checks before the model starts that the image
  has what the profile needs, and the installation stops if it does not.
- A Spark downloads an image it does not hold; an image built on one the
  Spark holds downloads only its added layers. Compile caches are kept per
  image, so a profile's first start on an image compiles its kernels again.
- `sudo sparkring up PROFILE --image NAME` selects an image for a deployment
  the same way.

### Transport and receipts

A deployment's collectives run on one of these transports:

| Transport | Where it runs | NCCL |
|---|---|---|
| `sircl`, SIRCL ring sessions | An image whose lock lists `sircl` (image lock v3) on a fabric recorded by `sudo sparkring setup` whose relay table is installed | Off unless `--nccl auto` |
| `prepared`, shown as RoCEnante (b12x): b12x's RoCE all-reduce with SparkRing's adaptive peer paths | Every installer image | The profile's settings |
| `nccl`, vLLM's PyNccl alone | Any installer image, on a recorded fabric, on a group NCCL's cabling rule holds for: a cabled pair or a whole cycle; only with `--transport nccl` | Every collective; on a whole cycle with NCCL's ring settings |
| `libsircl`, vLLM's PyNccl on libsircl (research-only) | An image whose lock lists `libsircl`, on the same fabric as `sircl`; only with `--transport libsircl` | torch's own collectives only ([libsircl](../architecture/libsircl.md#installer-transport)) |

Status: on `sircl`, SIRCL's one-shot all-reduce and all-gather are
**qualified** on the eight-Spark ring, and serving through vLLM is
**research-only**: every SIRCL serving record in the repository states that
it is not serving-qualified
([status table](../../spark_transport/sircl/STATUS.md#component-status)).
`libsircl` is research-only in every part.

`sudo sparkring install` chooses `sircl` wherever it can run and says so
before it asks: `Transport: sircl on every collective, NCCL off (...)`, or
`Transport: RoCEnante (b12x), because ...` with the reason; RoCEnante (b12x)
is the `prepared` transport. `sparkring images` lists the transports each
image carries by identifier.

- `--transport sircl` or `--transport prepared` chooses one. `sircl` stops
  with the reason where it cannot run; nothing changes.
- `--transport nccl` runs every collective on vLLM's PyNccl with SIRCL and
  the RoCEnante slot off. Each rank's `NCCL_IB_HCA` names the RDMA devices
  of its own lanes from the fabric document; a group whose ranks reach each
  other through relays, such as four Sparks of a ring of eight, is refused.
  It writes no SIRCL receipts, so the transport verdict names the backend
  only.
- `--transport libsircl` runs vLLM's PyNccl on libsircl, SIRCL's
  NCCL-compatible C library, with SIRCL's adapter and RoCEnante off. It is
  research-only and never the default; it runs on pairs, paths and whole
  cycles of up to eight Sparks, without decode-context parallelism, on an
  image whose libsircl has the fail-stop mode, and stops with the reason
  elsewhere. The installer does not judge libsircl's
  receipts, so the transport verdict is `unknown`
  ([design](../architecture/libsircl.md)).
- `--image REF --transport libsircl --plan`, with a registry reference or
  image ID as `REF`, plans a stock vLLM image with libsircl as its NCCL
  instead of an installer profile. It checks every Spark read-only and
  writes each rank's Compose file; SparkRing does not start or manage that
  deployment ([stock-image option](../architecture/libsircl.md#stock-image-option)).
- `--nccl auto` lets NCCL carry the collectives the cabling allows: every
  collective on a pair, NCCL's ring algorithm on a whole cycle, none across
  relays. `--nccl never` is the default; `topology` is another name for
  `auto`. `--nccl` applies to SIRCL deployments only. The plan states the
  rule: `NCCL: opt-in only (auto); tables choose among SIRCL options`.
- The transport, the NCCL setting, the fabric and the tuning table are part
  of the deployment, so another choice installs a separate deployment. A
  deployment made on another fabric does not start; `sudo sparkring install`
  makes one on the recorded fabric.

SIRCL's settings come from a tuning table that chooses only among SIRCL's own
algorithms, schedules, pieces and launch grids. The package carries a default
table, [sircl-tuning-defaults.json](../../runtime/common/sircl-tuning-defaults.json)
(`sparkring-sircl-tuning/v1`), with one row per group shape: `pair`,
`path-4`, `cycle-4`, `cycle-8`, and `path` and `cycle` for other sizes. A row is
`measured`; `design`, settings from the SIRCL install design that no
measurement has confirmed; or `rules`, where SIRCL's sessions derive their own
settings. A row may also state its evidence. The shipped rows are the accepted
defaults until `sudo sparkring fabric tune` measures a fabric; a group size
without a row of its own, such as a cycle of six, runs on SIRCL's own rules
through the `path` or `cycle` row. The `cycle-4` row names a measured SIRCL
table (`runtime/common/sircl-tuning/cycle-4.json`): per collective, per-rank
size and mode, the algorithm, schedule, piece and launch grid that SIRCL's ring
harness measured fastest on two separate cycles of four Sparks, each candidate
judged by the slower cycle, with 8 link slots of 1 MiB; the row adds no setting
of its own ([record](../../performance/records/transport/sircl-cycle4-tune-two-rings-20261009.md)).
Sessions of SIRCL 0.3.2 take the table; sessions of the compatible 0.3.1 take
the row, whose rules then choose. The `pair` and `path-4` rows hold the ring schedules with which
the two- and four-Spark profiles were measured on pairs and paths of four Sparks
of a ring of eight: ring all-reduces, all-gathers and reduce-scatters above a
64 KiB one-shot limit, with 1 MiB link pieces and slot
([record](../../performance/records/images/dev-20261008-kraken-csf-sircl-libsircl-tp2-tp4-matrix-20261009.md)).
The `cycle-8` row holds the settings with which GLM-5.3 served at TP8 with NCCL
off on an eight-Spark ring: a 1 MiB all-reduce capacity and dispatch ceiling, a
28 KiB one-shot limit and 16 link slots of 512 KiB. A table that names
a measured SIRCL tuning table (`sircl-tuning-table/v1`) for a group mounts it
for that group's sessions, and each session's setup agreement carries its
hash, so every rank decides from the same table. With decode-context
parallelism, the sessions of the decode-context-parallel groups take the
table measured for groups of their size, such as `path-4` for the groups of
four in an eight-Spark ring. A SIRCL table records the
session settings its choices ran under (link slots, link slot, chain slot and
large-message piece); the session applies those the row leaves unset, and a
row that sets fewer link slots or a smaller link slot than the table's is
refused. The row's settings reach the tensor-parallel session only. A table's marks of where NCCL measured faster never route a call to
NCCL. Without a table or a row setting, a session takes twice its ranks in link
slots, at least 8.

A table's rows apply only to sessions of the SIRCL builds it names (`sircl`:
version and ABI). The default table names SIRCL 0.3.2, the version of
`spark_transport/sircl`, and lists SIRCL 0.3.1 under `compatible`, with the
recorded reason: 0.3.2 changes no kernel, schedule, op or launch grid that a
row's settings choose. Sessions of either build, including those of image
`27e9f75c0d09` (SIRCL 0.3.1), take the default rows. On an image whose SIRCL
layer is another version, such as 0.3.0, no default row applies, the sessions
derive their own settings, and the plan says `the default table is for
another SIRCL build`. A measured table names only the build it was measured
with.

A profile's environment pins at most SIRCL's fused-norm and column-gather
switches (`SIRCL_FUSED_NORM`, `SIRCL_COLUMN_GATHER`); the installer refuses
any other `SIRCL_*` variable in a profile, so session sizes and schedules come
only from the tuning table. The `nccl` and `libsircl` transports drop the
profile's switches, and the prepared transport reads none of them.

`sudo sparkring fabric tune` measures this fabric and writes
`/var/lib/sparkring/controller/sircl-tuning.json`
([measure the tuning table](install-fabrics.md#measure-the-tuning-table)). While its fabric,
image and drivers hold, it replaces the default table and the installation
says so: `Transport: sircl on every collective, NCCL off (measured on this
fabric DATE, cycle-4)`. When they no longer hold, the installation names the
change in a `Note:` line and uses the default table.

After the model answers, the installation reads every rank's SIRCL receipts
and the NCCL lines of its model log and judges them:

- each rank's tensor-parallel group is ready and ran all-reduces on SIRCL;
- with NCCL off, no group built PyNccl or sent a collective to NCCL, and no
  log shows an NCCL communicator (the containers log NCCL's initialization for
  this check);
- with decode-context parallelism, every rank also has a
  decode-context-parallel group with a SIRCL session;
- the sessions decided from the tuning table the deployment recorded, and
  report the link slots, link slot, chain slot and large-message piece that
  the row or, where it sets none, the table sets;
- each receipt names the deployment's NCCL mode.

The summary card's `Transport:` line shows the verdict, for example
`sircl, NCCL: absent`. A differing verdict is reported; the model keeps
serving. The receipts and the verdict are kept in the deployment's directory
on Node A under `receipts/<time>/`; `sudo sparkring status` prints the last
verdict and `sudo sparkring check` repeats the check.

### Serving settings

For a SparkCache profile, `--sparkcache-size 64G` sets the disk budget per
Spark. `--sparkcache-integrity fast|sha256|none` selects the payload check;
the default is `fast`. `--sparkcache-debug` enables detailed SparkCache logs
and reuse tracing while vLLM stays at INFO. These settings persist through
`up`, `restart` and automatic recovery, and appear in the plan and status.
Other profiles refuse them.

Integrity mode selects the stored-entry identity: `fast` uses
`page-tail-cow-v3-fast`, `none` uses `page-tail-cow-v3-none`, and `sha256`
uses `page-tail-cow-v2`. Entries written in another mode miss cleanly.
Disk budget and debug logging do not change cache identity. `none` checks
lengths and geometry but does not detect payload corruption.

`sudo sparkring install`, `sudo sparkring up PROFILE`, `sparkring init` and
`sparkring compose render` accept optional settings, each of which replaces
one value of the profile's vLLM configuration for that deployment. Without a
flag, the profile's value applies.

| Flag | vLLM value it replaces | Unit |
|---|---|---|
| `--max-images N` | the image count in `--limit-mm-per-prompt` | images per request; 0 accepts none |
| `--max-videos N` | the video count in `--limit-mm-per-prompt` | videos per request; 0 accepts none |
| `--context-length N` | `--max-model-len` | tokens, at least 1,024 |
| `--max-concurrency N` | `--max-num-seqs` | requests served at the same time |
| `--kv-cache-gib N` | `--kv-cache-memory-bytes` | GiB of KV cache on each Spark, at most a tenth above the profile's value |
| `--save-cpu` | vLLM's shared-memory reader window (container variable `SPARKRING_SHM_BUSY_LOOP_S`) | a switch: readers poll 2 ms after a read instead of one second |
| `--row-owned-prefill` | Eager prefill with replicated Engram projection and decode-only CUDA graphs | experimental [DeepSeek V4.1-Flash-1017 on a four-Spark SIRCL path](../../integrations/vllm/ds41_row_shard/README.md#install-on-a-four-spark-sircl-path), via `sparkring install` |
| `--chain-all-gather` | Direct-link all-gather on a SIRCL chain | with `--row-owned-prefill` and no matching TP tuning table |
| `--expert-parallel` | Expert parallelism at the tensor width: `--enable-expert-parallel` with `--all2all-backend allgather_reducescatter`, vLLM's own weight loader, and the container variable `SIRCL_B12X_EP_MOE=1`. With `--row-owned-prefill` it also sets the libsircl link geometry measured on that deployment (1 MiB slot and pieces, 64 KiB one-shot ceiling) | experimental DeepSeek V4.1-Flash-1017 on `--transport libsircl`, via `sparkring install`, alone or with `--row-owned-prefill` ([record](../../performance/records/deepseek-v41-flash/row-owned-tp4-ep4-libsircl-20261121.md)) |
| `--reasoning-effort LEVEL` | the model's default effort level, in `--default-chat-template-kwargs` on Node A | one of the model's [levels](#thinking) |
| `--thinking off` | the model's default thinking, in `--default-chat-template-kwargs` on Node A | thinking stays off unless a request turns it on |
| `--api-port N` | `--port` | the TCP port of the model's API, 1024 to 65535 ([API endpoint](#api-endpoint)) |
| `--api-bind ADDRESS` | `--host` of the Spark that serves the API | one IPv4 address of that Spark, which the API alone listens on |

- A setting for a value the profile does not set is refused.
  `deepseek-v41-flash-tp4` accepts no videos and sizes its KV cache as a
  fraction of GPU memory, so `--max-videos` and `--kv-cache-gib` do not apply
  to it. The two [thinking](#thinking) settings are the exception: the
  profiles leave thinking to the model, and these settings set its default.
- A deployment records its settings, so other settings make another
  deployment. `sparkring install` with other values installs that deployment
  and replaces the running model, restarting it once; the same values select
  the same deployment again. `sparkring up PROFILE` refuses settings that
  differ from an existing deployment's; `--instance NAME` names a separate
  one.
- `sparkring install --plan` lists each setting beside the profile's value,
  and `sparkring status` shows the settings of a deployment.
- `sparkring export` and `sparkring export --share` write a deployment's
  settings into every rank's Compose file. The shared template's README names
  them in its `sparkring init` command.
- A profile's evidence (its records and memory measurements) covers the
  profile's own values. Other values are not measured: more images or videos
  use more memory on each Spark while a request runs, and a longer context or
  more concurrent requests share the same KV cache. vLLM refuses to start with
  a context length that its KV cache cannot hold.
- `--save-cpu` lets vLLM's waiting processes sleep between decode steps
  instead of polling for one second after each step. On two Sparks it freed
  about 1.7 CPU cores on Node A while a model decoded and cost about 1% of
  decode speed with one request and 2% with eight
  ([record](../../performance/records/qwen38-flash-next/shm-spin-window-20260930.md)).
  Without requests, the processes sleep either way. It needs an image whose
  vLLM reads `SPARKRING_SHM_BUSY_LOOP_S`: the default image, and
  `dev-20260930-spinwait-cuda1342-nccl2323-status033` and the images derived
  from it. On another image, such as `--image plainstatus`, `sparkring
  install`, `sparkring up`, `sparkring init` and `sparkring compose render`
  refuse `--save-cpu` and name the image.
  [installer-capabilities.json](../../runtime/releases/installer-capabilities.json)
  records the images whose own layer adds it; an image derived from one of
  them has it too.
- `--kv-cache-gib` accepts up to a tenth above the profile's value, and at
  least 1 GiB above it (11 for a profile of 10, 26 for 24, 44 for 40), and
  prints a warning for a value above the profile's: each Spark keeps that much
  less memory for images and long requests, and the value has not been
  validated as stable. A larger value is refused. vLLM
  allocates the KV cache when the model starts, and a Spark's GPU and CPU
  share one memory: a cache far above the profile's can exhaust it, the kernel
  then stops processes, and the Spark stops answering until it recovers, too
  late for the installation to restore the previous model.
  `sudo sparkring install --profile PROFILE` restores a deployment after such
  a failure.

### Thinking

A reasoning model can think before it answers. When a request doesn't say
whether it should, or how hard, the profile's `serving_defaults` apply.
Without a profile or install choice, the chat template decides; for
DeepSeek-V4.1-Flash, vLLM's prompt encoder decides:

| Profiles | Without a choice | Effort levels (`reasoning_effort`) | Turns thinking off |
|---|---|---|---|
| `qwen38-flash-next-*`, `swift15-qwen38-flash-next-*` | on, `xhigh` | `low`, `medium`, `xhigh` | `"enable_thinking": false` |
| GLM-5.3-Flash and GLM-5.3 shared-image serving profiles | always · high | `low`, `high`, `max` | nothing: the model always thinks |
| `mimo-v26-flash-mopd-*` | on | none | `"enable_thinking": false` |
| `deepseek-v41-flash-tp4` | on, `high` | `low` (50), `high` (75), `max` (100), or a whole number from 1 to 100; `xhigh` is 75 like `high` | `"thinking": false`, or `"reasoning_effort": "none"` |

Every checkpoint that these profiles' `--checkpoint` choices install behaves
like its profile's default checkpoint. `sparkring models` shows each installer
profile's default and levels.

A request chooses with `chat_template_kwargs`:

```bash
curl http://NODE_A:PORT/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "MODEL", "messages": [{"role": "user", "content": "Hello"}],
  "chat_template_kwargs": {"reasoning_effort": "low"}}'
```

- `--reasoning-effort LEVEL` and `--thinking off` (serving settings above)
  replace the profile default for one deployment. The installer writes the model's own
  argument into vLLM's `--default-chat-template-kwargs` on Node A's model
  container, which serves the API: `--reasoning-effort low` writes
  `{"reasoning_effort":"low"}`; `--thinking off` writes
  `{"enable_thinking":false}` for Qwen, Swift and MiMo and
  `{"thinking":false}` for DeepSeek. The other Sparks' containers serve no
  API and are unchanged.
- A level the model doesn't accept is refused with the ones it does.
  `--reasoning-effort` is refused for MiMo, which has no levels, and
  `--thinking off` for GLM, which always thinks; the two settings can't be
  combined.
- A request's own `chat_template_kwargs` and its `reasoning_effort` field
  take precedence over the deployment's default. vLLM also turns thinking on
  for a request that names a `reasoning_effort` other than `none`, unless the
  request sets `enable_thinking`. Qwen's template refuses a level outside its
  own.
- `sudo sparkring install --plan` lists the setting beside the model's
  default, `sparkring status` names the deployment's default, and the
  [dashboard](dashboard.md) shows the deployment's arguments in its
  `Default chat template arguments` row.
- Earlier turns' reasoning: GLM keeps it in the prompt unless a request sets
  `"clear_thinking": true`; DeepSeek drops it unless a request sets
  `"drop_thinking": false` or the conversation has tools.
- Evidence: [`profiles/thinking.json`](../../profiles/thinking.json) records
  each behaviour with the SHA-256 of every chat template read for it, which
  the checkpoints' pin manifests list, and for DeepSeek the installer image
  and the digests of vLLM's encoder modules. The records cover the default
  installer image. GLM serving profiles select `high` and explicitly pass
  `--generation-config auto`; the pinned generation configurations set
  temperature 1.0 and top_p 0.95. The records retain the template default
  `max`. Measurements made at `max` do not qualify the `high` default.

### API endpoint

vLLM serves the model's API on the deployment's first Spark: Node A for a
pair, a four-Spark model and a model on Sparks 0 and 1, and Spark 2 for a
model on Sparks 2 and 3. Without options it listens on every address of that
Spark at the profile's port ([ports](install-package.md#security-and-host-exposure)), and
SparkRing shows it at the LAN address setup recorded for Node A, or at Spark
2's own ([where it serves](install-fabrics.md#two-models-on-one-ring)).

| Option | Sets | Part of the deployment |
|---|---|---|
| `--api-port N` | The API's TCP port, 1024 to 65535 | Yes, a serving setting |
| `--api-bind ADDRESS` | The one IPv4 address of that Spark the API listens on | Yes, a serving setting |
| `--api-address ADDRESS` | The address shown for the model: a DNS name, a Tailscale address or another network's address | No, shown only |

- `--api-port` and `--api-bind` are [serving settings](#serving-settings):
  the same values select the same deployment, and other values another one.
  `--api-port` replaces `--port` on every Spark; `--api-bind` replaces
  `--host 0.0.0.0` on the API's Spark only. The container's health check,
  which the installation waits for, the short test request and the dashboard
  check ask the API at that address and port.
- `--api-port` refuses the ports SparkRing uses: 2222 (administration SSH),
  5255 (image relay), 29500 (vLLM's default master port) and the profile's
  `--master-port`.
- Before it plans a deployment with either setting, and before
  `sparkring up PROFILE` creates one, Node A reads the addresses and the
  listening TCP ports of the API's Spark (`ip` and `ss` over SSH). Before any
  Spark is searched, it refuses a listen address that is not one of that
  Spark's, and names the Spark's addresses; a loopback address such as
  127.0.0.1, unless `--allow-loopback-bind` accepts it for a new deployment;
  a loopback address on Spark 2 in any case, because Node A's checks reach the
  API over the network; and a port that another program holds on that
  address or on every address. The port may be held by the deployment itself
  and by the running models that the installation replaces or stops. The
  API's Spark checks the address and the port again before the model starts.
- `--api-address` changes only what SparkRing shows: the plan's `Model API:`
  line, the card's API, Model status and `curl` lines, `api_url` in
  the JSON results and `sparkring status`. The readiness wait, the short
  test request, `sparkring status --refresh` and
  [automatic recovery](#automatic-recovery) keep using the listen address,
  or the automatic address, which Node A reaches. Status prints that URL in
  parentheses, and the JSON results hold it as `check_url`. The address is
  not part of the deployment: the same request with another address
  installs the same deployment. An approved installation records it in the
  deployment's `api-address.json`; one without `--api-address` shows the
  automatic address again, and `--plan` records nothing. The commands that
  plans suggest repeat it.
- In a terminal, a run without `--yes`, `--json` and these options asks
  before it searches the Sparks:

  ```text
  Model API (Enter keeps the first choice):
    1. Every address of Node A, shown as http://198.51.100.10:8000/v1
    2. Only 198.51.100.10 (enP7s7)
    3. Only 198.51.100.11 (wlP9s9)
  API address number [1]:
  API port [8000]:
  ```

  The list leaves out the fabric (the cluster's fabric CIDR), the
  administration network, loopback and link-local addresses and links that
  are down. A listed address becomes `--api-bind` and a port `--api-port`.
  When the Spark's addresses cannot be read, the question is skipped and the
  endpoint stays automatic.
- `sparkring setup` takes no `--api-address`. It records Node A's automatic
  address, which every deployment's site includes, and a model on Sparks 2
  and 3 serves on Spark 2, which that address does not name.

### Tool-result contract

Installer containers set `SPARKRING_TOOL_CHOICE_CONTRACT=1`, and the installer
image carries the
[layer](../../integrations/vllm/tool_choice_contract/README.md#installer-images)
that reads it: a Chat Completions request whose `tool_choice` is `required` or
names a function fails with an error, instead of returning an empty result,
when generation ends without a complete call. A profile opts out with `0`; the
[tool-result contract](../../integrations/vllm/tool_choice_contract/README.md)
gives each check and the error it returns.

### Qwen profiles

Each Qwen profile's Settings table lists its prefill, decode, collective and
drafting settings
([two Sparks](../../profiles/qwen38-flash-next-tp2/README.md#settings),
[four Sparks](../../profiles/qwen38-flash-next-qad-tp4/README.md#settings)).
The
[installer tuning record](../../performance/records/qwen38-flash-next/installer-tuning-20260925.md)
measures them; the
[step 5500 record](../../performance/records/images/dev-20260925-qwendecode-qwen-step5500-20260926.md)
and the
[decode A/B](../../performance/records/qwen38-flash-next/decode-ab-20260925.md)
cover the checkpoint, LM-head and draft-backend choices.

Token-row ownership (`VLLM_QWEN3_8_HC_PREFILL_MODE=shard`) excludes HC
projection sharding. Before creating any serving container, admission reads
the image's external software receipt and refuses a profile whose HC mode is
not listed for its node count or whose features the image does not provide.

### GLM-5.3-Flash profiles

| Setting | Two Sparks | Four Sparks |
|---|---|---|
| Context window per request | 1,048,576 tokens | 1,048,576 tokens |
| KV cache per Spark | 10 GiB | 40 GiB |
| KV capacity reported at startup | 1,530,566 tokens | 6,128,169 tokens |
| KV cache page | 2,048 tokens | 1,024 tokens |
| Requests running at once | 8 | 16 |
| Images per request | 8 | 32 |
| Videos per request | 1 | 1 |

- Each image is resized to at most 4,096 tokens. Each video is sampled at 16
  frames and resized to at most 8,192 tokens. The model's vision processor
  accepts one video per request; a request with more fails with
  `At most 1 video(s) may be provided in one prompt.`
- The prefix cache reuses whole pages. With pages of B tokens, a repeated
  prompt of P tokens reuses (⌊(P − 1) / B⌋ − 1) × B tokens: nothing of a
  2,458-token prompt with 2,048-token pages, and about 90% of a 38,703-token
  prompt. On two Sparks, 2,048-token pages hold 60% more tokens per GiB than
  1,024-token pages; on four Sparks both sizes hold the same, so the ring
  uses the smaller page.
- Node A decodes and preprocesses every image and keeps its pixel data until
  the request finishes, including while the request waits for a free slot.
  Node A's free memory therefore falls with the number of images in flight
  across all requests. Exhausting it stops the Spark until it is
  power-cycled. The
  [GLM memory record](../../performance/records/glm53-flash/installer-memory-20260929.md)
  gives the measured lows for each profile.

### Checkpoint loader and runtime binding

The external image's B12X checkpoint loader requires `io_uring`, so its
container uses the [pinned loader policy](../../third_party/moby_seccomp/README.md):
the Moby 29.2.1 default profile plus only the three `io_uring` calls. A
CPU-only probe checks them during asset preparation, before the running model
stops. Docker daemon defaults and host kernel policy are unchanged.

After creating each stopped container, the installer supplies a read-only
`sparkring-runtime-binding/v1` file with deployment, node, container, image
and rank identities, checks it before starting the model and never rewrites
it beneath a running container. Dashboards read it to label ranks. It is not
an attestation; boot identity and observation times are observed separately.

## Status observations

`sparkring status` works from any directory and distinguishes cached or stale
observations, network configuration and saved model progress; `--refresh`
contacts the enrolled nodes and observes the model containers.
`sparkring status --json --refresh` reports:

- the saved deployment and image IDs, the deployment's checkpoint
  (`checkpoint`, `model_repository`, `model_revision`) and image release
  (`image_release`);
- `containers`: each rank's host and model container name
  (`sr-<site>-r<rank>`) and its labels: `io.sparkring.deployment` holds the
  deployment ID and `io.sparkring.rank` the rank. A deployment keeps its names;
  a new deployment of the same profile, such as one `sparkring install` makes
  for another package, gets another site name, so a controller that follows
  deployments across installations selects containers by the deployment ID
  label, for example `docker ps --filter label=io.sparkring.deployment=ID`;
- host observations: persistent node ID, boot ID and their own `observed_at`;
  cached ones keep their original time and go stale after 90 seconds;
- container observations: the inspected container ID, start time and actual
  image ID, and for a stopped container its `exit_code` and `finished_at`;
- `api_url`, the model's API as SparkRing shows it, and `check_url`, the URL
  its checks use, when an [address is shown](#api-endpoint) in its place;
- `model`, when the last operation is a completed `up`: `state` (`serving`,
  `stopped`, `partial`, `api-failing`, `rebooted`, `mesh-failed`,
  `mesh-cleanup`, `unreachable` or `unknown`), `summary`, `next_action` and
  `details`, as the first lines of the text output show them;
- `recovery`: the active deployment's
  [automatic recovery](#automatic-recovery) record and whether its timer is
  enabled;
- `fabric_bandwidth`: the saved [cable speed](install-package.md#cable-speed) result with
  `state` `measured` and `age_seconds`, or only `state` `never-measured` or
  `unreadable`;
- per Spark, `control`: each administration tunnel peer's primary link,
  carrier, endpoint, the [path](#admin-tunnel) that endpoint names (`path`:
  `via` `cable` or `lan`, `netdev`, `address`, `primary`), its number of
  fallback paths (`fallbacks`) and seconds since its latest handshake, with a
  warning when that is over 200 seconds or the peer runs over a fallback
  path; on a four-Spark ring, `mesh`: active and failed mesh
  services, each failure's systemd result and last log line, and running mesh
  marker processes.

Missing identities are `null` with a reason, never guessed from hostname or
rank. Network observations do not show whether the model is ready.

On a four-Spark ring, host observations also cover the
[ConnectX hairpin setting](install-fabrics.md#four-spark-rings). A function without it makes
the Spark `needs-attention`, with an error naming the function and its value
and the next action `on Node A: sudo sparkring hairpin`. `warnings` report a
setting in effect but not applied at boot, boot restarts suspended after a
failed restart (naming the function and time), a boot started with
`sparkring.hairpin=off`, a mesh unit without the hairpin start check, and
mesh code that differs from the deployment's
([when mesh code changes take effect](install-fabrics.md#the-rings-mesh)).

A fabric link without carrier makes the Spark `needs-attention`, with an
error naming the link, the rank at its other end and any fabric routes
through it, which return with the link. On a four-Spark ring, an
[approved route](install-fabrics.md#fabric-addresses-and-routes) missing while its link is up
is named with its reason: another route in its place, a failed addition, or
`sparkring-fabric.service` not active; otherwise `sparkring-agent` adds it
within 30 seconds. An approved per-interface setting that differs is named
with its value, such as `net.ipv4.conf.enp1s0f1np1.rp_filter is 2, approved 0`,
and the same reasons.

## When a model stops serving

A multi-Spark model stops serving when any rank stops, and its containers do
not restart themselves (`restart: 'no'`). `sudo sparkring status --refresh`
then starts with what is wrong and the command that fixes it; the lines
below it name each Spark's container, exit code and time:

| First line | Cause | Next step |
|---|---|---|
| `The model is not running on any Spark` | Every rank's container stopped, for example after the Sparks restarted | `sudo sparkring up --execute` |
| `The model runs on rank 0 (…) but stopped on rank 1 (…)` | The Sparks that stayed up keep a model that waits for the others | `sudo sparkring down --execute`, then `sudo sparkring up --execute` |
| `The model's containers run, but its API fails` | Rank 0's `/health` answers 503 (the engine stopped), or neither `/health` nor `/v1/models` answers | the same |
| `rank N (…) restarted after the model started` | The Spark's boot ID changed since the model started | the same |
| `The mesh service failed on …` | A four-Spark mesh service failed; its last log line follows | `sudo sparkring up --execute` |
| `SparkRing cannot reach rank N (…)` | The Spark does not answer | Power it on, or reconnect the [admin tunnel](#admin-tunnel) cable that the line names |

`up` repeats every step when the container runs on no Spark, including
restoring the RoCE GID index, a ring's mesh step and the NVIDIA CDI
specification. While the container still runs on some Sparks, it holds the
RoCE GID entries that step repairs, so `up` refuses until `down` has stopped
it everywhere. `sudo sparkring install --profile PROFILE` does both.

Before restarting by hand, save each Spark's model container log:
`sudo docker ps -a` names the container; keep `sudo docker logs CONTAINER`.
Log lines beginning `RoCEnante rank` tell which rank was late and why.

### Automatic recovery

Node A restarts the model by itself. Once a minute
(`sparkring-recover.timer`), it checks the active model, or each group's
model on a [fabric that serves several](install-fabrics.md#models-on-part-of-the-fabric), and,
for the first four
rows of the table, runs the same `up`, or `down` and then `up`, that the
table names. It acts only when all of these hold:

- The last model operation was a completed `sudo sparkring up` or
  `sudo sparkring install`. After `sudo sparkring down --execute` it does
  nothing until the next `up` or `install`.
- No `install`, `setup`, `up`, `down` or `hairpin` is running.
- Every Spark answers. While one does not, it only waits, and `status` names
  the Spark it waits for.
- Two checks in a row found the model not serving. An API that gives no
  answer at all, rather than a 503, must stay silent for 5 minutes.
- For a four-Spark model on a four-Spark ring: every Spark reports its mesh
  services and no mesh forwarding process runs without its service
  ([below](#mesh-forwarding-without-its-service)). For every four-Spark model,
  including a group of four on a larger ring, which runs no ring mesh: the
  [hairpin setting](install-fabrics.md#four-spark-rings) is in effect on the Sparks that relay
  its traffic.

Before it acts it takes the install lock and checks everything again, so a
`recover off`, another command or a model that came back in the meantime
stops it.

After a failed attempt it waits 2 minutes, then 5, then 15. After 4 failed
attempts in a row, about 25 minutes of trying, it stops. It also stops,
instead of restarting a fourth time, when it has already restarted the model
3 times within 6 hours: a model that keeps stopping has a cause a restart
does not fix. Either way `status` says why, and it resumes after
`sudo sparkring up --execute`, `sudo sparkring install` or
`sudo sparkring recover on`. Attempts are logged to
`/var/log/sparkring/install.log` (`sudo sparkring logs`), and `status` shows
the last attempt and the next.

- Turn it off for the active model: `sudo sparkring recover off`; on again:
  `sudo sparkring recover on`. `sparkring up` keeps that choice.
- Install a model without it:
  `sudo sparkring install --profile PROFILE --no-auto-recover`. Each
  `install` sets the choice again: on unless you pass the flag.
- Stop the model and keep it stopped: `sudo sparkring down --execute`.

After a package upgrade, a model started by an earlier package is checked
once its timer runs: the next `sudo sparkring up --execute`,
`sudo sparkring install` or `sudo sparkring recover on` enables it. Until
then `status` says `sparkring-recover.timer is not enabled`. Installing the
package never enables the timer, so it never restarts a model by itself.

It covers deployments that `sparkring install` and `sparkring up` start with
Compose. For managed GLM deployments `status` says recovery is not
available. Its record is `/var/lib/sparkring/recovery.json`; an unreadable
record is moved aside to `recovery.json.unreadable-*` and recovery starts
again from empty records.

### Mesh forwarding without its service

On four Sparks, a mesh service whose own process was killed (systemd result
`watchdog` or `signal`) leaves its forwarding processes running, and a new
mesh service refuses to start while they run. `status` then says
`The mesh on rank N (…) stopped without stopping its forwarding processes`,
and automatic recovery leaves it to you. On that Spark, with its model
container stopped, run the mesh's own cleanup, which stops only the processes
the service recorded and refuses when others remain:

```bash
sudo python3 /opt/sparkring/deployments/NAME/runtime/glm53-spark-mtp3-mesh/managed_service.py \
  cleanup --config /etc/sparkring/deployments/NAME/service.json
```

`NAME` is the middle of the unit name `sparkring-NAME-mesh.service`; for
`sparkring-mesh.service` the directories are `/opt/sparkring/managed-mesh` and
`/etc/sparkring/managed-mesh`. Then, on Node A,
`sudo sparkring down --execute` and `sudo sparkring up --execute`.

### Admin tunnel

Node A reaches each worker through the WireGuard administration tunnel
`sr-control`. Each link of the tunnel has a primary path, the fabric cable
and ConnectX function that setup recorded for it, and fallback paths in this
order: each other fabric cable between the same two Sparks, once per ConnectX
function of its port; the primary cable's other function; the two Sparks'
LAN addresses. On a pair the other cable is the model's port, which then
also carries the tunnel. A fallback changes only where the tunnel's packets
go; the tunnel's addresses, keys and routes stay the same. Every 20 seconds
each Spark checks its paths (`sparkring-control-refresh.timer`):

- When the primary cable has no link, the tunnel moves to the first fallback
  whose link is up, within about 20 seconds. A fallback that does not answer
  within one check gives way to the fallback after it in the order.
- A path without a WireGuard handshake for 200 seconds is left the same way.
  A reachable Spark renews its session within 180 seconds, because every
  peer sends a keepalive every 15 seconds.
- The other Spark follows without a check of its own: WireGuard sends to
  wherever the peer's last authenticated packet came from.
- The Spark that moved the tunnel returns it to the primary cable once that
  cable's link has been up for two checks. If the other Spark does not answer
  there, the tunnel stays on the fallback for 10 minutes, then 20, 40 and at
  most 60 minutes between tries; unplugging and reconnecting the cable
  retries at once.

While a fallback carries the tunnel, `status` shows under that worker, for
example, `admin tunnel: over LAN 198.51.100.137 (primary cable enp1s0f1np1: no link)`,
and `install`, `up` and `down` keep working. Checkpoint and package copies
between Sparks still need every primary cable and stop naming the failed
link. When no path answers, `status` shows
`admin tunnel: no recent handshake (last 46 min ago); Node A's enp1s0f1np1: no link`,
naming the fallback it tries before the semicolon (`... ago) over LAN
198.51.100.137; ...`), and `install`, `up` and `down` fail on that worker.
Each Spark's journal names every move:
`journalctl -u sparkring-control-refresh.service`.

A cluster whose tunnel lists no fallback paths (`fallbacks: 0` in
`sudo sparkring status --json`) gains them on Node A with
`sudo sparkring setup --admin-fallback`; add `--plan` to list each Spark's
fallback paths without changing anything. It asks for one approval, updates
workers that run another SparkRing revision to Node A's, and changes nothing
else: each Spark accepts a configuration that differs from its own only in
its fallback paths. Run it again after a Spark's LAN address changes.

On a four-Spark ring the tunnel is a tree through the cables, so Node A
reaches one worker through another. Each tree link gets the other ConnectX
function of its cable and the two Sparks' LAN addresses as fallbacks: the
cable's other function carries the tunnel past a failed function, and the
LAN past a failed cable when both Sparks have a LAN address. The ring's
fourth cable is not in the tree, and moving the Sparks behind a powered-off
worker onto it, under another worker, is unsupported: they stay unreachable
until that worker runs again.

### Why a rank stops the others

Ranks exchange every all-reduce and all-gather over RoCE with the prepared
RoCEnante transport. Its
[supervised peer wait](../../integrations/vllm/rocenante_prepared/README.md#peer-wait)
waits up to `B12X_ROCE_PEER_TIMEOUT_S` seconds (300 by default) for a late
peer whose queue pairs still answer, logging each wait over 5 s. It stops only
when a peer is unreachable, sends a stop notice or reports an inconsistent
sequence, or at that limit; it then tells the other ranks, whose logs name the
cause, and the stopping rank poisons its runtime. Rank 0's container exits;
the other Sparks' containers keep running without serving. A Spark that
restarts, or whose model container exits, stops the model the same way.

Containers do not restart themselves because the installer starts every rank
together, right after clearing each Spark's page cache, and a single
restarted rank cannot rejoin the others.
