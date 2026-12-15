# Install SparkRing: image distribution, downloads and storage

Container image distribution, containerd image store, compilation caches, download rate limits, storage planning, and outbound host access.

Part of the [Install SparkRing reference](install-reference.md) · [Quick install](install.md) · [Commands](commands.md)

## Image distribution and caches

Node A downloads the serving image once and passes it to every Spark of the
deployment lacking it: every Spark for a model on the whole fabric, only the
group's Sparks for a model on part of it
([Models on part of the fabric](install-fabrics.md#models-on-part-of-the-fabric)). Docker's
containerd image store is not supported.

### Check for the containerd image store

The installer identifies an image by comparing Docker's image ID with the
pinned configuration digest, and the containerd image store can report a
different digest as the image ID. Check each Spark before installing:

```bash
docker info --format '{{json .DriverStatus}}'
```

Output containing `io.containerd.snapshotter` means the containerd image
store; report that output in an issue before installing on that Spark.

### Registry relay

A registry-backed image reaches Sparks that lack it through a registry relay
on Node A:

- The relay serves only the pinned repository, on Node A's loopback address;
  workers reach it through an SSH remote forward on their own loopback
  address. It reads the registry anonymously, as public GHCR and Docker Hub
  repositories allow.
- It downloads each layer once, in parallel byte ranges, verifies it against
  its digest and serves the verified copy to every node. Nodes pull
  concurrently, so the Internet link carries the image once and every node
  unpacks it in parallel.
- Pulled images keep the reference `127.0.0.1:5255/<repository>@<digest>`.
- Node A needs room for the relay's layer cache, removed after distribution,
  besides its own pull.

Docker's pull skips a held layer only if Docker recorded its registry digest;
layers from `docker load` or a local build lack that record and would
download again. So the relay first reads the pinned manifest and image
configuration, and each node reports how many of the image's leading layers
its Docker image store holds. A node holding some receives an archive of the
configuration and only its missing compressed layers; `docker load` reuses
the held layers, checks each loaded layer against the configuration and tags
the image `127.0.0.1:5255/<repository>:<image-lock name>`. A node holding
none pulls.

On a cluster with a recorded [fabric document](install-fabrics.md#the-fabric-document), a worker
that holds none of the image's layers receives them along the cables instead
([Spreading along the cables](#spreading-along-the-cables)); the relay then
serves only nodes that hold leading layers and Node A itself.

Image distribution starts first, overlapping the prerequisite and source
checks. Checkpoint preparation waits until every node holds the image,
because downloads run the image's own Hugging Face client and every
checkpoint write is checked against free space after the image is in place;
image admission follows.

### Spreading along the cables

Status: implemented and tested offline with simulated Sparks
(`runtime/host/test_spread.py`); not yet qualified on Spark hardware.

On a cluster whose Node A holds the fabric document, `sparkring install`
spreads the serving image and the checkpoint from one source Spark to the
others as pipelines along the cables (`runtime/host/spread.py`):

- **Order.** Node A reaches the Sparks by the fewest cables, both ways round a
  cycle and the only way along a path, each through the Spark before it; no
  route is longer than the number of Sparks minus one. Workers that run
  another SparkRing revision receive Node A's package in this order.
- **Directions.** An asset leaves its source through both of its ports. On a
  cycle each Spark is reached the shorter way; on a cycle of eight from Node A,
  `0 → 1 → 2 → 3 → 4` and `0 → 7 → 6 → 5`. On a path it runs to the end.
- **Pipelining.** Each Spark of a chain receives every file in chunks over
  both functions of the cable from the Spark before it, writes and hashes each
  chunk, and sends it to the next Spark before the next chunk arrives. The
  farthest Spark therefore finishes about one chunk later per cable than the
  first, not one whole copy later. A Spark that already holds a file, or holds
  the image in Docker, forwards without writing. A disk that stops taking
  chunks for 60 seconds loses that file, which is sent again, while the chain
  runs on; each Spark buffers at most 16 chunks of 8 MiB per stream.
- **Image.** Node A downloads each registry layer once and is the source; each
  worker without layers writes the layers to
  `/var/lib/sparkring/spread/images/<image digest>/`, hashes every one again
  once all are present and only then imports them with `docker load`. The
  directory is removed after the import. A worker that holds leading layers
  loads the rest through the registry relay. For a model on part of the
  fabric only the group's Sparks receive the image. A Spark outside the group
  writes nothing, and it forwards the image only when no way to a group Spark
  avoids it: `--on 4-7` on a ring of eight runs `0 → 7 → 6 → 5 → 4`, and
  Sparks 1-3 take no part.
- **Checkpoint.** The checkpoint plan's donor is the source; every file is
  placed in SparkRing's checkpoint directory only after its SHA-256 matches the
  pin.
- **Repairs.** A file that arrives with another SHA-256 is sent again from the
  Spark before, which verified its copy. Sparks after a Spark that stopped
  answering are reached from the other direction of a cycle.
- **Resuming.** A file a Spark wrote only partly, because a Spark or cable
  stopped mid-file, is sent again from its first byte; the partial copy is
  never extended. A file already placed with its pinned SHA-256 is reused and
  not sent again, so repeating the command sends only what is missing.

The install plan prints the spread before the checkpoint plan: the order, each
pipeline and the bytes each Spark writes. For a model on part of the fabric it
ends with the Sparks outside the group, which write nothing (`Positions 4-7
are outside this deployment and write nothing.`). It is saved in
`checkpoint-plan.json` as `spread` (`sparkring-spread-plan/v1`) and is bounded
with it by a reviewed plan ([Plan approval](install-checkpoints.md#plan-approval)).

| Event | Result |
|---|---|
| A Spark stops answering mid-spread | The install stops with `needs_input` (field `spark`), for example `spark-e (position 4) stopped answering during the checkpoint spread; positions 0-3 and 5-7 hold the complete checkpoint, position 4 holds 23 of 53 files. Power it on and repeat the same command; the spread resumes.` On a path the Sparks after it wait. Placed files stay; repeating the command sends only what is missing |
| A cable is down | On a cycle the spread goes round it. On a path the Sparks beyond it receive over the administration network (slower): `cable 3 (spark-d port 0 ↔ spark-e port 1) is down; positions 4-7 receive over the admin network instead of the fabric (slower). Reseat the cable and run sudo sparkring fabric verify.` A cable recorded as `failed` in the fabric document is planned that way from the start |
| Node A cannot reach a Spark | `needs_input` (field `spark`): `positions 0-5 are set up; spark-g (position 6) was not reached over cable 5; check the cable and repeat the same command.` |

A cluster set up before the fabric document existed keeps the relay for the
image and copies checkpoint files cable by cable, level by level.

`sudo sparkring fabric spread-check` is a user command: it runs the same
spread with test files on any recorded layout and prints each Spark's finish
time ([fabric](commands.md#fabric)).

### Without a reachable registry

If the relay cannot reach the registry, or the registry requires credentials,
a Spark holding the image streams it to the others with `docker save` and
`docker load`. For a private image without a reachable registry, set
`image_reference` to its exact `image_id` and load it on one enrolled Spark;
the installer uses that stream without creating another export archive.
Streaming is slower than the relay: with Docker's overlay2 image store,
`docker save` writes the whole image to a temporary directory before sending
its first byte, and `docker load` unpacks only after receiving all of it.

### Compile and tuning caches

Source, image and profile choices select a separate deployment automatically;
there is no instance name or manual stop command to supply. Compile and B12X
tuning results share one cache per cluster, `/srv/sparkring/<cluster>/cache`,
in subdirectories keyed by model family, image and checkpoint revision, so
reinstalling or returning to a profile reuses its tuning.

Compiled B12X kernels are the exception: B12X keys each by its package source,
Python, torch, CUTLASS DSL and CUDA binding versions, compile environment and
GPU device UUID, so installer profiles keep them in a subdirectory named by
model family, CUDA toolkit version and checkpoint revision, and an image
update that leaves B12X unchanged reuses them.

A profile's first start on a Spark still includes that Spark's tuning: with
empty caches, the Qwen profiles reached API readiness in 546.8 s on TP2 and
476.9 s on TP4, on image `dev-20260925-cuda1342-nccl2323-status031`
with checkpoint revision `60215d26cf5e` and without the profiles' MXFP8
hyper-connection quantization or probabilistic drafting
([record](../../performance/records/images/dev-20260925-installer-profiles-20260925.md)).

## Downloads, storage and outbound hosts

Node A needs outbound HTTPS to these hosts. Image and checkpoints are read
anonymously, with no registry or Hugging Face account.

| Host | Used for |
|---|---|
| `raw.githubusercontent.com` and `github.com` | The one-line command: `install.sh`, then a full clone of the branch, on Node A |
| `ghcr.io`, which redirects to `pkg-containers.githubusercontent.com` | The serving image, downloaded once by Node A's relay |
| `huggingface.co`, which redirects to its download CDN | Checkpoint files that no Spark holds, downloaded once by Node A |
| Your Ubuntu package mirror | The package's dependencies during `apt install` on Node A |
| `github.com` and its release-asset download host | Four-Spark rings only: every rank downloads the native mesh host marker from `https://github.com/FujitsuPolycom/sparkring/releases/download/r33-host-tools-c8646b0/mlx5-rdma-tx-marker` when the installer creates a mesh |

Workers receive the package, image and checkpoint from Node A; in
`sparkring install`, only Node A contacts huggingface.co. Each rank of a
four-Spark ring downloads the mesh marker itself; workers reach the Internet
through Node A's sharing unless they have their own connection.

The installer checks free space before each download or copy and before the
model switch. It deletes nothing to make room, and a failed check leaves the
running model in place; the message names `sudo sparkring storage`
([Finding and freeing space](#finding-and-freeing-space)).

The printed plan states, for each Spark, the free space it needs on the
checkpoint directory's filesystem, and each part of that figure with the
reason it is reserved:

```text
needs 55.9 GiB free on /: 51.9 GiB for the whole image (no image it derives from is present), 4 GiB for the compile cache; 62 GiB free
```

The parts are:

- **Checkpoint files:** the bytes a Spark copies, receives or downloads, plus
  the largest of those files again as headroom, at most 16 GiB. Hard-linked
  files need no space. Each file is written once: staging shares the
  filesystem and SparkRing hard-links the verified file into place, so the
  headroom need not grow with the file. It is for writes the plan does not
  itemize while a transfer that can take hours runs, among them up to 1 GiB
  of unplanned writes per Spark, which an approved plan tolerates. Only
  DeepSeek's two 94.6 GiB files exceed the cap; the plan then reads
  `16.0 GiB of headroom (the largest file, 94.6 GiB, capped)`.
- **Image**, when Docker's data root shares the filesystem. Each installer
  release's `publication.json` names the release it derives from, and a
  derived image keeps its parent's layers
  ([installer images](../../runtime/images/installer-images.md)). On a Spark
  that holds:
  - the image: nothing;
  - an image it derives from, in Docker's graph-driver image store: the
    missing layers. SparkRing loads them with `docker load`, whose own check
    needs four times their download size plus 4 GiB; the plan bounds that
    download by the larger of the two releases' unpacked-size and
    download-size differences. The default image, `dev-20261016-sparkcache-4a17f1f5198e-status038`,
    derives from 2026.10.4's: a Spark that holds 2026.10.4's image loads at
    most 2.9 MiB of layers and needs 4.0 GiB;
  - no image it derives from: the unpacked size plus the download size plus
    8 GiB for Docker's metadata and allocation, 51.9 GiB for the default image. The
    same applies on Docker's containerd image store, into which SparkRing
    loads no single layers, and on a Spark whose images could not be listed.

  An image lock that records no sizes needs the 68 GiB image allowance of
  [storage planning](../../profiles/storage-planning.json).
- **Relay copy**, on Node A: the registry relay keeps one compressed copy of
  every layer that some Spark lacks until the image is distributed, up to the
  image's 14.2 GiB download.
- **Compile cache**, when it shares the filesystem: 4 GiB, and nothing when
  every cache directory of this image and checkpoint already holds files.

Before downloading the image, the relay's check repeats the image and relay
figures in each Spark's Docker data root, from the registry's layer list and
the leading layers each Spark holds. Before writing checkpoint files, each
Spark repeats the checkpoint and compile cache figures.

**Compile cache allowance.** Installer containers write Triton,
TorchInductor, vLLM torch.compile, FlashInfer, CuTe DSL, TileLang and TVM FFI
output into one directory per model family, image and checkpoint revision,
and B12X kernels into one per family, CUDA version and checkpoint revision
([Finding and freeing space](#finding-and-freeing-space)). Measurement: the
disk use of these directories on three clusters. Result:

| Cluster | Directories | Total |
|---|---:|---:|
| Spark pair | 5 | 720 MB |
| Another Spark pair | 30 | 4.2 GB |
| Four-Spark ring | 33 | 4.7 GB |

A directory held 0.15 to 0.5 GB, and none exceeded about 0.5 GB. Caches of
GLM containers started by hand, outside the installer, reached 2.6 GiB. The
measurements do not separate profiles, so one allowance applies to every
profile. Conclusion: 4 GiB covers the largest cache seen with 1.4 GiB to
spare, and the largest installer directory eight times over. The margin
remains because a cache grows with the CUDA graph sizes, tuned kernel shapes
and serving settings of each image and profile, and is written during the
first start after the model switch, where running out of space fails that
start.

`sparkring up`, whose image step pulls the whole image itself, reserves the
image's whole pull, the compile cache allowance and, unless the Spark holds a
verified checkpoint, the checkpoint's files and headroom from its pin manifest
(the third column below). `sparkring setup storage` reserves the same
checkpoint figure, the 68 GiB image allowance, because a profile selection
records no image sizes, and the compile cache allowance. The per-repository
checkpoint allowances of storage planning apply only to a revision without a
pin manifest.

The default serving image `dev-20261016-sparkcache-4a17f1f5198e-status038` is a
14.2 GiB download, 29.7 GiB unpacked. The last column below adds the whole
image, 51.9 GiB, and the 4 GiB compile cache allowance to the checkpoint
figure: the need of a Spark holding neither the image nor a checkpoint file,
with the checkpoint, Docker and the cache on one filesystem. Node A needs
14.2 GiB more for the relay copy.

| Checkpoint | Size | Files and headroom | Plan total, empty Spark |
|---|---:|---:|---:|
| Qwen, `local-inference-lab/Qwen3.8-Flash-Next-NVFP4` @ `60215d26cf5e` | 102.6 GiB | 106.6 GiB | 162.5 GiB |
| MiMo, `XiaomiMiMo/MiMo-V2.6-Flash-MOPD` @ `2479e2d0029e` | 165.6 GiB | 176.9 GiB | 232.8 GiB |
| GLM, `local-inference-lab/GLM-5.3-Flash-NVFP4-Spark` @ `a608241037e4` | 174.8 GiB | 179.5 GiB | 235.4 GiB |
| GLM `--checkpoint nvfp4-qad`, `local-inference-lab/GLM-5.3-Flash-NVFP4` @ `175ae8ce3b5a` | 185.7 GiB | 190.7 GiB | 246.6 GiB |
| GLM `--checkpoint nvidia-nvfp4`, `nvidia/GLM-5.3-Flash-NVFP4` @ `da920bb0b9f4` | 190.4 GiB | 198.8 GiB | 254.7 GiB |
| Qwen `--checkpoint jmni-qad5500-hybrid`, `JMNI-Labs/Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid` @ `87c8f2fb738b` | 99.1 GiB | 103.0 GiB | 158.9 GiB |
| Qwen `csf` (two Sparks), `local-inference-lab/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD` @ `dc5b8ab2fa14` | 95.2 GiB | 99.9 GiB | 155.8 GiB |
| DeepSeek, `deepseek-ai/DeepSeek-V4.1-Flash` @ `dba1be0a40aa` | 475.3 GiB | 491.3 GiB | 547.2 GiB |
| DeepSeek `--checkpoint 1017`, `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `1bae0e108899` | 475.3 GiB | 491.3 GiB | 547.1 GiB |
| DeepSeek `--checkpoint 1214`, `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `8108c1f477ea` | 475.3 GiB | 491.3 GiB | 547.2 GiB |
| GLM-5.3, `local-inference-lab/GLM-5.3-NVFP4` @ `b472e4ee53f6` (eight Sparks) | 433.0 GiB | 449.0 GiB | 504.8 GiB |
| GLM-5.3 NVFP4-CSF, `local-inference-lab/GLM-5.3-NVFP4-CSF` @ `a4d406932f2d` (eight Sparks) | 412.5 GiB | 428.5 GiB | 484.4 GiB |
| GLM `csf` and the eight-Spark GLM-5.3-Flash profile, `local-inference-lab/GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD` @ `dec48abd33ef` | 165.5 GiB | 170.2 GiB | 226.1 GiB |
| Swift, `ukisai/Swift-1.5-Qwen3.8-Flash-Next-NVFP4` @ `3ff0520224f2` | 173.7 GiB | 181.7 GiB | 237.6 GiB |

The serving directory of `glm53-nvfp4-csf-tp8` adds about 12 KB per Spark
to the GLM-5.3 NVFP4-CSF row; its other files are hard links.
The derived Qwen checkpoint, `--checkpoint qad-step5500-mxfp8-attention`,
adds to the Qwen row the 5.6 GiB of files its recipe writes on every Spark
and, on Node A, the 2.6 GiB of step-4000 files the recipe reads
([derived checkpoints](install-checkpoints.md#derived-checkpoints)): 170.5 GiB on an empty Node A
and 167.9 GiB on the other Sparks. `sparkring up` and `sparkring setup
storage` reserve the Node A figure.

### Limit the download rate

```bash
sudo sparkring install --profile PROFILE --download-limit 850Mbit
```

`RATE` is megabits or gigabits per second, as network links are rated:
`850Mbit`, `1.5Gbit` or `2Gbit` (any letter case, at least `1Mbit`), or
`none`. Without the flag, the [preference](install-package.md#optional-preferences)
`SPARKRING_DOWNLOAD_LIMIT` of an `--env` file applies; the default is `none`.
The plan prints the limit when it downloads checkpoint files.

- It caps only checkpoint files that Node A downloads from huggingface.co.
  Image pulls, copies between Sparks and `sparkring up` are not limited.
- The download container, which runs the serving image's Hugging Face client,
  paces every TLS read to the limit, so TCP flow control slows the sender. No
  host network setting changes.
- With a limit, the client's parallel downloaders (Xet and `hf_transfer`) are
  turned off and each file arrives over one HTTPS stream. A limit above what
  one stream reaches has no further effect.

### Finding and freeing space

`sudo sparkring storage` reports each Spark's filesystem use and everything
SparkRing keeps there, counting hard-linked files once:

- checkpoint directories;
- compile caches, one directory per model family, image and checkpoint
  revision (`/srv/sparkring/<cluster>/cache/<family>-<image>-<revision>`, and
  `<family>-cuda<version>-<revision>` for kernels that the installer images
  share). A cache of an image or checkpoint that no installer profile selects
  stays until it is released;
- deployment workspaces, one per installation request
  (`/srv/sparkring/<cluster>/<profile>-i<identity>`). The installed
  deployment's is in use. On a four-Spark ring, so is the workspace of the
  deployment that created the ring's mesh: it holds the mesh's host marker,
  and later deployments reuse that mesh;
- Docker images, and every other entry of `/srv/sparkring`, such as
  directories you created there.

Each item is `installed`, `profile`, `unreferenced` or `unmanaged`
([classes](commands.md#storage)), and the report ends with the release
commands for the unreferenced ones.

- `sudo sparkring storage --release PATH` removes one unreferenced cache
  directory or workspace from every Spark that holds it, after asking
  (`--yes` in scripts). Each Spark first checks again that no installed
  deployment, no mesh installed on it and no running container uses it.
- A mesh counts while its configuration is in `/etc/sparkring/managed-mesh`
  or `/etc/sparkring/deployments/<name>`, running or not: SparkRing starts a
  stopped or disabled mesh again for a deployment that uses it. A mesh whose
  site file cannot be read keeps every cache directory and workspace on its
  Spark.
- `sudo sparkring checkpoints --release PATH` releases checkpoint directories
  ([Checkpoints](install-checkpoints.md#checkpoints)). A derived checkpoint's directory is
  `installed` while its deployment is, and otherwise `profile` while an
  installer profile lists it; releasing it frees only the files its recipe
  wrote ([derived checkpoints](install-checkpoints.md#derived-checkpoints)).
- Docker images and directories that SparkRing's installer did not create are
  never removed.
- [Automatic release](#automatic-release) removes what older deployments hold
  after each installation and `up`.

### Automatic release

Each installation request with another package revision, image, checkpoint or
serving setting is a separate deployment, with its own directory in
`/var/lib/sparkring/controller/deployments`. Once it has run, it holds on
every Spark its workspace (the source checkout, its Compose and runtime-binding
files and its checkpoint receipt, about 100 MB), its stopped model container,
whose writable layer Docker counts as reclaimable, and compile caches for its
image and checkpoint revision. After every `sudo sparkring install` and
`sudo sparkring up` that completes, Node A keeps a deployment when:

- it is the active deployment, the rollback target or the candidate of an
  unfinished model switch, on the whole ring or pair or on either half of a
  ring that serves [two models](install-fabrics.md#two-models-on-one-ring);
- its model container runs on a Spark;
- a mesh installed on a Spark uses its workspace. On a four-Spark ring, the
  deployment that created the mesh holds the mesh's host marker, and the mesh
  starts that deployment's container;
- its last operation did not complete, or its state cannot be read, since it
  may need recovery from its own receipts;
- its last operation is a completed `up`: it was started and not stopped
  since; or a completed preparation, which a repeated preparation verifies
  through its workspace;
- it has a managed GLM backend, whose services own its containers;
- it is one of the 2 most recent deployments of its profile, by the time of
  its last operation. For each model these are the deployment that runs or ran
  last and the one before it, usually the previous package revision or another
  checkpoint or serving setting, which then start without preparing a
  workspace, container or compile cache.

For every other deployment whose last operation is a completed `down`, each
Spark removes:

- its stopped model containers (`sr-<site>-r<rank>`, labelled with the
  deployment's ID);
- its workspace;
- each compile cache that no kept deployment uses and no installer profile of
  the installed package references (class `unreferenced`);
- remainders of interrupted `sudo sparkring storage --release` runs.

Node A removes its checkout of a SparkRing source revision
(`/var/lib/sparkring/controller/retained-sources/<revision>`, about 80 MB
with the current source tree) once every deployment of that revision is
released. An operation on such a deployment clones it again from the
deployment's source bundle.

Nothing is removed while a Spark cannot be listed, its Docker cannot be read,
or it runs another package revision than Node A. Each Spark checks again before
it removes anything. A container must be stopped, carry the deployment's label
and not be the one that an installed mesh starts. Each workspace and cache
passes the same checks as `sudo sparkring storage --release`, with the paths
that the kept deployments name: no installed mesh, model files, mount point or
running container. A refusal is listed under the summary line, and the rest
continues. Checkpoint
directories, Docker images, the deployment directories on Node A (lock, source
bundle and receipts) and anything SparkRing's installer did not create are
never removed. The release prints one line, for example:

```text
Released 7 older deployments' containers, workspaces and caches: 9.8 GiB
```

A released deployment starts again with
`sudo sparkring up PROFILE --instance i<hash>` once the running model is
stopped, or with an installation of the same choices. Its `source` step copies
the deployment's source bundle from Node A into a new workspace. Its `model`
step writes the checkpoint receipt again from the checkpoint directory's
journal and SparkRing's path records, hashing only files whose size or times
changed. Its `create` step creates the container. A first start without its
compile cache compiles and tunes kernels again. `sudo sparkring down` of a
released deployment reports that it is stopped and changes nothing, because
its stop would read the removed workspace.

`sudo sparkring storage` lists the kept deployments with their reasons and
what the next release frees. `sudo sparkring storage --retain-deployments N`
keeps the N most recent deployments of each profile; `0` keeps only the
deployments that the other rules keep, and `off` turns automatic release off.
The preference `SPARKRING_RETAIN_DEPLOYMENTS` of
`sudo sparkring install --env FILE` sets the same value
([Optional preferences](install-package.md#optional-preferences)). Both are saved on Node A
and apply to every later installation and `up`.

The first release on a cluster with many earlier deployments removes all of
them at once. Afterwards a release contacts the Sparks only when a deployment
leaves the kept set, or while a released deployment still keeps a workspace or
container that a check refused, for example a workspace holding model files;
`sudo sparkring storage` names such deployments.
