# Install SparkRing: checkpoints and derived checkpoints

Selecting alternate checkpoints of a profile, checkpoint resolution, and building or verifying derived checkpoints.

Part of the [Install SparkRing reference](install-reference.md) · [Quick install](install.md) · [Commands](commands.md)

## Checkpoints

SparkRing keeps one checkpoint directory per cluster and checkpoint revision,
`/srv/sparkring/<cluster>/checkpoints/<owner>--<name>/<revision>`, shared by
every deployment of that revision. It holds exactly the files the pin
manifest in [`profiles/checkpoints/`](../../profiles/checkpoints) requires (53
for Qwen); the profile's `SHA256SUMS` lists the same files.

### Another checkpoint of a profile

Some profiles list more than one checkpoint. `--checkpoint NAME` installs a
listed one with the settings it needs, as its own deployment with its own
pinned revision and checkpoint directory; an unlisted name changes nothing.
Installing again without `--checkpoint` switches back to the default.

The GLM-5.3-Flash profiles of two and four Sparks and `qwen38-flash-next-tp2`
prefer `csf`: without `--checkpoint`, an image whose vLLM reads the CSF
checkpoint installs `csf`, and every other image, 2026.10.1's among them,
installs the profile's default, `nvfp4-spark` or `qad-step5500-ple1000`.
`--checkpoint nvfp4-spark` and `--checkpoint qad-step5500-ple1000` install
that default on either image, and `--checkpoint csf` on an image that cannot
read it is refused before any Spark changes. A checkpoint that
`image_lock.CHECKPOINT_STATUS` lists, one with no installation that passed the
installer's checks, gets a `Note:` in every plan that installs it with that
status and, when the image chose it, the profile's default checkpoint. The
GLM-5.3-Flash and Qwen `csf` entries are not listed.
`sparkring images` does not list the image of the
[`dev-20261007-kraken-csf-sircl-cuda1342-nccl2323-status034` recipe](../../runtime/releases/dev-20261007-kraken-csf-sircl-cuda1342-nccl2323-status034/README.md),
which reads it; its lock is selected with `--image-lock`:

```bash
sudo sparkring install --profile glm53-flash-nvfp4-spark-tp2 --image-lock LOCK
sudo sparkring install --profile glm53-flash-nvfp4-spark-tp2 --image-lock LOCK --checkpoint nvfp4-spark
```

```bash
sudo sparkring install --profile qwen38-flash-next-tp2 --checkpoint qad-step-4000
sudo sparkring install --profile qwen38-flash-next-tp2 --checkpoint qad-step5500-mxfp8-attention
sudo sparkring install --profile qwen38-flash-next-tp2 --checkpoint jmni-qad5500-hybrid
sudo sparkring install --profile qwen38-flash-next-tp2 --checkpoint qad-step5500-ple1000
sudo sparkring install --profile glm53-flash-nvfp4-spark-tp4 --checkpoint nvidia-nvfp4
sudo sparkring install --profile glm53-flash-nvfp4-spark-tp2 --checkpoint nvfp4-qad
sudo sparkring install --profile deepseek-v41-flash-tp4 --checkpoint 1017
sudo sparkring install --profile deepseek-v41-flash-tp4 --checkpoint 1214
```

| Profiles | `--checkpoint` | Checkpoint | Settings that differ from the default |
|---|---|---|---|
| `qwen38-flash-next-tp2`, `qwen38-flash-next-qad-tp4` | `qad-step5500-ple1000`, also `qad-step-5500` (default; for `qwen38-flash-next-tp2`, on an image that cannot read `csf`) | Branch `qad-step5500-ple1000` of Local Inference Lab's Qwen3.8-Flash-Next NVFP4, revision `60215d26cf5e` | — |
| `qwen38-flash-next-tp2`, `qwen38-flash-next-qad-tp4` | `qad-step-4000` | Branch `qad-step-4000` of the same repository, revision `629bc3218833` | The draft's NVFP4 experts on B12X |
| `qwen38-flash-next-tp2`, `qwen38-flash-next-qad-tp4` | `qad-step5500-mxfp8-attention` | Step 5500 with its 240 text attention projections in MXFP8, which the installer derives on the Sparks from step 5500 and step 4000's MXFP8 tensors ([derived checkpoints](#derived-checkpoints)) | Served as `Qwen3.8-Flash-Next-NVFP4-QAD-MXFP8-Attention-TP2` or `-TP4`; other settings as step 5500 |
| `qwen38-flash-next-tp2`, `qwen38-flash-next-qad-tp4` | `jmni-qad5500-hybrid` | [Qwen3.8-Flash-Next NVFP4 QAD-5500 Hybrid](https://huggingface.co/JMNI-Labs/Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid/tree/87c8f2fb738b597de99bf9a885130f4a18a94f3d) by JMNI Labs, revision `87c8f2fb738b` | The draft's NVFP4 experts on B12X; served as `Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid-TP2` or `-TP4` |
| `qwen38-flash-next-tp2` | `csf` (default on an image that reads it) | [Qwen3.8-Flash-Next NVFP4-MXFP8 CSF QAD](https://huggingface.co/local-inference-lab/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD/tree/dc5b8ab2fa14bc4fecd6886273b7ebc6095662e2) by Local Inference Lab, revision `dc5b8ab2fa14`, licensed under the Local Inference Lab License, Version 1.0 | `--quantization nvfp4_csf --load-format nvfp4_csf`; the draft's NVFP4 experts on B12X; served as `Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD-TP2` |
| `glm53-flash-nvfp4-spark-tp4` | `nvfp4-spark` (default on an image that cannot read `csf`) | [GLM-5.3-Flash NVFP4-Spark](https://huggingface.co/local-inference-lab/GLM-5.3-Flash-NVFP4-Spark) by Local Inference Lab, revision `a608241037e4` | — |
| `glm53-flash-nvfp4-spark-tp4` | `csf` (default on an image that reads it) | [GLM-5.3-Flash NVFP4-MXFP8 CSF QAD](https://huggingface.co/local-inference-lab/GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD/tree/dec48abd33efa73c3bb7c95b74eee10cad34f9be) by Local Inference Lab, revision `dec48abd33ef` | `--quantization nvfp4_csf --load-format nvfp4_csf`; W4A16 decode (`VLLM_B12X_MOE_FP4_FORCE_A16=1`) with two CTAs per SM for small-M experts (`B12X_W4A16_SMALL_M_OCCUPANCY=2`); the draft's experts on the Marlin MoE backend; 37 GiB of KV cache per Spark; served as `GLM-5.3-Flash-CSF-TP4` |
| `glm53-flash-nvfp4-spark-tp4` | `nvfp4-qad` | [GLM-5.3-Flash NVFP4 QAD](https://huggingface.co/local-inference-lab/GLM-5.3-Flash-NVFP4/tree/175ae8ce3b5af842b0d0140dbeb43e9cfc557c49) by Local Inference Lab, revision `175ae8ce3b5a` | The draft's MXFP8 experts on the Humming MoE backend; 37 GiB of KV cache per Spark; served as `GLM-5.3-Flash-NVFP4-QAD-TP4` |
| `glm53-flash-nvfp4-spark-tp2` | `nvfp4-spark` (default on an image that cannot read `csf`) | GLM-5.3-Flash NVFP4-Spark, as above | — |
| `glm53-flash-nvfp4-spark-tp2` | `csf` (default on an image that reads it) | GLM-5.3-Flash NVFP4-MXFP8 CSF QAD, as above | `--quantization nvfp4_csf --load-format nvfp4_csf`; W4A16 decode with two CTAs per SM for small-M experts; KDA prefill coalescing (`VLLM_B12X_KDA_PREFILL_COALESCING=1`); the draft's experts on the Marlin MoE backend instead of Humming, with the four-Spark profile's draft tensor parallelism, probabilistic draft sampling and standard rejection; the pair's 10 GiB of KV cache per Spark and 1,048,576-token context window; served as `GLM-5.3-Flash-CSF-TP2` |
| `glm53-flash-nvfp4-spark-tp2` | `nvfp4-qad` | GLM-5.3-Flash NVFP4 QAD, as above | 5 GiB of KV cache per Spark; a 524,288-token context window; served as `GLM-5.3-Flash-NVFP4-QAD-TP2`. The pair's draft already runs its experts on the Humming MoE backend |
| `glm53-flash-nvfp4-spark-tp4` | `nvidia-nvfp4` | [GLM-5.3-Flash NVFP4](https://huggingface.co/nvidia/GLM-5.3-Flash-NVFP4/tree/da920bb0b9f4a06727223a349e55468e38352348) by NVIDIA (ModelOpt), revision `da920bb0b9f4` | `--quantization modelopt_fp4` and `--load-format safetensors`; the draft's BF16 experts on vLLM's unquantized MoE kernel; 36 GiB of KV cache per Spark; served as `GLM-5.3-Flash-NVFP4-NVIDIA-TP4` |
| `deepseek-v41-flash-tp4` | `original` (default) | [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/dba1be0a40aa45a94ad051997016db3960a90277) by DeepSeek, revision `dba1be0a40aa` | — |
| `deepseek-v41-flash-sparkcache-tp4` | `original` (default) | DeepSeek-V4.1-Flash, as above | — |
| `deepseek-v41-flash-sparkcache-tp4` | `1017` | DeepSeek-V4.1-Flash-1017, as below | Served as `DeepSeek-V4.1-Flash-1017-TP4`; the connector's checkpoint identity `642667f8…` and the cache root `/cache/deepseek-v41-flash-sparkcache-ab53c097d7ca-1bae0e108899`, so each revision's cache is its own. Research-only: the 1017 weights served under this profile on 2026-10-17 as a research configuration ([record](../../performance/records/images/dev-20261016-sparkcache-4a17f1f5198e-status038-installer-fixes-ring8-20261017.md)); no run with the entry itself yet. |
| `deepseek-v41-flash-tp4` | `1017` | [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170) by DeepSeek, revision `1bae0e108899`: new weights with the original's architecture, `config.json`, weight index and tokenizer files | Served as `DeepSeek-V4.1-Flash-1017-TP4`. The release's reference prompt encoder (`encoding/encoding.py`) changed how tool results are rendered; the image's vLLM encoder predates that change |
| `deepseek-v41-flash-tp4` | `1214` | [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe) by DeepSeek, revision `8108c1f477ea`: new weights with the original's architecture, `config.json` and tokenizer files. Its weight index lists the same tensors in the same 48 shards, with 256 vision tensors in other shards, so the entry pins its own index | Served as `DeepSeek-V4.1-Flash-1214-TP4`. The release adds a reference `chat_template.jinja`, which vLLM does not read for this model, and changes the reference prompt encoder again; the image's vLLM encoder predates both releases' encoder changes |

- The DeepSeek `1017` entry is **implemented** on installer image
  `dev-20261013-dcp2prefill-status038-sircl-tp6` on four Sparks: `sudo sparkring
  install --checkpoint 1017` installed it on one ring, where it passed all 7
  functional checks and a 256-request correctness screen with no degenerate,
  failed or wrong response
  ([record](../../performance/records/images/dev-20261013-dcp2prefill-status038-sircl-tp6-deepseek-v41-flash-tp4-1017-20261017.md)).
  With tool definitions in a request, the image's vLLM encoder renders the
  same prompt as the 1017 release's reference encoder; without them and with
  thinking on, the reference keeps the reasoning of earlier tool steps and
  the image's encoder drops it.
- The DeepSeek `1214` entry is **implemented** on installer image
  `dev-20261016-sparkcache-4a17f1f5198e-status038` on four Sparks: `sudo
  sparkring install --checkpoint 1214` installed it on one ring, where it
  passed all 7 functional checks and a 256-request correctness screen with no
  degenerate, failed or wrong response, and returned three parallel tool
  calls in one turn
  ([record](../../performance/records/images/dev-20261016-sparkcache-4a17f1f5198e-status038-deepseek-v41-flash-tp4-1214-20261214.md)).
  Its weights, files and settings differ from `1017` only as the table above
  says.
- The Qwen `qad-step5500-mxfp8-attention` entry is **implemented** on the
  installer image on two and four Sparks. On one pair and one four-Spark
  ring, `sudo sparkring install` derived it on the Sparks (on the pair,
  including the 2.6 GiB donor download in 31 s; the recipe took 32 s and
  39.5 s), every file matching the manifest. Served from it, each passed all
  7 functional checks and a 256-request correctness screen with no
  degenerate or failed response. Against stock step 5500 on the same
  cluster and image, two runs each, it ran more decode steps per second at
  1, 8 and 16 streams: 17%, 8% and 7% more on the pair (27.3 / 92.2 / 130.8
  against 23.3 / 85.5 / 122.1) and 8%, 4% and 1% more on the ring (36.8 /
  124.5 / 178.9 against 34.0 / 119.5 / 176.9), and prefilled 4.2 to 5.3% and
  1.9 to 2.3% faster ([pair](../../performance/records/images/dev-20261001-kraken-qwen38-flash-next-tp2-qad-step5500-mxfp8-attention-20261002.md), [ring](../../performance/records/images/dev-20261001-kraken-qwen38-flash-next-qad-tp4-qad-step5500-mxfp8-attention-20261002.md)). It
  costs a little quality: the [research record](../../performance/records/qwen38-flash-next/mxfp8-attention-20261001.md)
  measured, over a 9,708-token log-likelihood check, a mean negative
  log-likelihood 0.0045 and 0.0063 nats per token above step 5500's, about
  0.5% in perplexity, against 0.0003 and 0.0015 between two runs of one
  checkpoint, and 1.19 GiB less weight memory on each Spark of a pair. It is
  never a profile's default.
- The Qwen `jmni-qad5500-hybrid` entry is **research-only** and third-party:
  JMNI Labs built it from Local Inference Lab's published tensors, and Local
  Inference Lab has not reviewed or qualified it. Its model card reports, on
  two Sparks with another vLLM build, 26.5 decode steps per second at one
  stream against 23.0 for step 5500 (with its draft on the Marlin MoE
  kernel), and 66.9% on 1,000 MMLU-Pro questions with direct answers against
  67.0% for step 5500. It needs a runtime whose `modelopt_mixed` method
  serves MXFP8 attention, W4A16 NVFP4 MTP experts and NVFP4 PLE; the installer
  image serves each of them in step 4000 or step 5500. A tensor-by-tensor
  comparison with the research checkpoint of the derived entry found its 480
  attention weight and scale tensors byte-identical (same dtype, shape and
  bytes); the shard that holds them, `hybrid-main-00002.safetensors`, has the
  SHA-256 of step 4000's `model-00035-of-00036.safetensors`. It differs from
  the derived checkpoint in its weights' publisher and in the MTP draft's
  routed experts, which it stores as W4A16 NVFP4 from Local Inference Lab's
  `main` revision `7c4f1bc1a2d6`, as step 4000 does, so its draft runs them on
  B12X; the derived checkpoint keeps step 5500's MXFP8 draft experts on
  Humming. Draft experts change how fast drafting runs, not the output
  distribution, so the card's MMLU-Pro result also describes the derived
  checkpoint's target weights. No installation has run on Sparks.
- The Qwen `csf` entry is **implemented**, and `qwen38-flash-next-tp2`
  installs it without `--checkpoint` on an image whose vLLM reads it. On a
  pair of the ring of eight with release 2026.10.2's image, one installation
  of it loaded, served and answered the fingerprint prompts in a single
  measured start
  ([record](../../performance/records/images/dev-20261010-kraken-csf-sircl032-libsircl060cd-plugins-status036-qwen38-flash-next-tp2-csf-pair-20261011.md)),
  and later installations on 2026-10-11 passed the installer's checks. None
  has had a correctness screen or a soak. Its `config.json` gives the 435 text
  and MTP layers the recipes of `jmni-qad5500-hybrid`: step 5500's QAD
  experts, MXFP8 attention and W4A16 NVFP4 MTP experts. It adds CSF encoding
  of the routed experts' block scales and recipes for 110 vision linears
  (MXFP8 attention, W4A16 NVFP4 MLP). Its model card states that CSF
  reconstructs the original scale bytes exactly and that GPU inference and
  multimodal quality were not evaluated. By its pin manifest it takes
  95.2 GiB against 102.6 GiB for step 5500. Only the `nvfp4_csf` quantization and
  loader of the vLLM build `sparkring-kraken-beta-20261007-bc9ea774` read it
  (`image_lock.CHECKPOINT_BUILDS`), so it installs only with an image lock
  that lists that build in `sircl.vllm_pins`, such as release 2026.10.2's.
  That loader splits the 640-channel expert width only into steps of 64
  channels per rank: it accepts 320 channels on each of two Sparks and
  refuses 160 on each of four, so `qwen38-flash-next-qad-tp4` does not list
  it. The profile does not set `VLLM_B12X_MOE_FP4_FORCE_A16`, which a
  checkpoint entry cannot add, so the entry does not force W4A16 decode, unlike
  GLM's `csf` entries. Every other setting is step 5500's, including the
  24 GiB KV cache per Spark. Its vision tower and its quality are
  unmeasured.
- The four-Spark `nvfp4-qad` entry is **implemented** on the installer
  image: on one four-Spark ring it passed all 7 functional checks and a
  256-request correctness screen with no degenerate or wrong response, and
  decoded 57.7 / 184 / 258 tok/s at 1 / 8 / 16 streams in one run
  ([record](../../performance/records/images/dev-20260928-plainstatus-glm53-flash-nvfp4-spark-tp4-nvfp4-qad-20261001.md)).
  Its host memory headroom was not measured.
- The GLM `nvidia-nvfp4` checkpoint is **implemented** on the installer
  image: on one four-Spark ring it passed all 7 functional checks and a
  256-request correctness screen with no degenerate or wrong response, and
  decoded 53.2 / 171 / 244 tok/s at 1 / 8 / 16 streams in one run
  ([record](../../performance/records/images/dev-20260928-plainstatus-glm53-flash-nvfp4-spark-tp4-nvidia-nvfp4-20261001.md)).
  Its host memory headroom and multi-turn tool calls were not checked.
- The four-Spark GLM profile's evidence and the
  [GLM memory record](../../performance/records/glm53-flash/installer-memory-20260929.md)
  cover NVFP4-Spark only.
- By their pin manifests, the QAD and NVIDIA weights take 2.4 and 3.9 GiB more
  than NVFP4-Spark's on each Spark of a ring. Their KV caches are smaller than
  the profile's 40 GiB by that much, rounded up to whole GiB, so each Spark
  keeps the free memory that the memory record measured for images, videos and
  long requests. The ring's KV cache held 5,668,802 tokens at 37 GiB with
  NVFP4-Spark.
- The two-Spark GLM profile offers the QAD checkpoint with 5 GiB of KV cache
  per Spark and a 524,288-token context window, and does not list NVIDIA's.
  On a pair, the QAD and NVIDIA weights take 4.9 and 7.8 GiB more on each
  Spark than NVFP4-Spark's. The QAD entry's KV cache is the pair's 10 GiB less
  that 4.9 GiB, rounded down to whole GiB, so each Spark keeps the free memory
  the memory record measured. The pair's KV cache held about 137,000 tokens per
  GiB with a 262,144-token context window and 153,000 with a 1,048,576-token
  window, so 5 GiB holds 0.68 to 0.77 million tokens: one request of 524,288
  tokens needs 3.4 to 3.8 GiB. A 1,048,576-token request needs about 6.8 GiB,
  more than 5 GiB, and NVIDIA's weights would leave about 2 GiB. The entry
  keeps the pair's other settings, which do not size the KV cache: at most 8
  requests at a time, which share the smaller cache, 8,192 tokens per batch
  and 8 images per request.
- The pair's `nvfp4-qad` entry is **implemented**: on one pair it passed all 7
  functional checks and a 256-request correctness screen with no degenerate or
  wrong response, decoded 30.7 / 94 tok/s at 1 / 8 streams in one run, and one
  request with 8 images left Node A 2.19 GiB of memory, as NVFP4-Spark's pair
  profile does
  ([record](../../performance/records/images/dev-20260930-spinwait-glm53-flash-nvfp4-spark-tp2-nvfp4-qad-20261001.md)).
- The `csf` entries of both GLM profiles are **implemented** on the SIRCL
  0.3.2 image `1a8c10354eb0`: installations on four and on two Sparks, of a
  ring of eight and of rings of four, passed the installer's 7 functional
  checks and its transport check
  ([ring of eight](../../performance/records/images/dev-20261009-kraken-csf-sircl032-libsircl-plugins-installer-ring8-20261009.md),
  [rings of four](../../performance/records/images/dev-20261009-kraken-csf-sircl032-libsircl-plugins-installer-ring4-20261010.md)); on four
  Sparks the installation decoded 67.5 / 225.9 tok/s at 1 / 8 streams
  without context and 65.6 / 214.5 at 16K tokens in one measured series
  (rings-of-four record); and on four and on two Sparks a 256-request
  correctness screen returned no degenerate, wrong or failed response
  ([screens](../../performance/records/images/dev-20261009-kraken-csf-sircl032-libsircl-plugins-csf-screens-20261010.md)).
  Qualification still needs a soak.
  Their quantization, loader, W4A16
  decode and draft MoE backend are those of `glm53-flash-csf-tp8`
  ([guide](../../profiles/glm53-flash-csf-tp8/README.md)). On one pair,
  SIRCL's serve launcher served this checkpoint with the pair profile's
  10 GiB of KV cache and 1,048,576-token context window, the same
  quantization, loader and draft backend and the CSF source overlay instead
  of the image's sources, and its check passed
  ([measured results](../../spark_transport/sircl/sparkring_sircl/vllm/RUNBOOK.md#measured-results));
  that row records no change to the profile's environment, which does not
  force W4A16 (`VLLM_B12X_MOE_FP4_FORCE_A16=0`). By their pin manifests the
  CSF weights take 2.3 GiB less than NVFP4-Spark's on each Spark of a ring
  and 4.6 GiB less on each Spark of a pair. The ring's entry takes the 37 GiB
  of KV cache of the QAD entry and of the eight-Spark profile, 3 GiB less
  than NVFP4-Spark's; the pair's entry keeps the pair's 10 GiB. Neither has a
  measured KV capacity or host memory headroom.
- The serving A/B runner measured the `csf` entries' settings, with SIRCL's
  ring schedules, on a pair and on a path of four Sparks of a ring of eight
  ([record](../../performance/records/images/dev-20261008-kraken-csf-sircl-libsircl-tp2-tp4-matrix-20261009.md)).
  Measured serving of the CSF checkpoint at TP4 on SIRCL, outside this
  repository, also set `B12X_W4A16_FP32_TOPK_WEIGHTS=1` and
  `B12X_W4A16_A4_PREFILL_MIN_TOKENS=1536`. Both profiles set
  `B12X_W4A16_A4_PREFILL_MIN_TOKENS=1536` for every checkpoint; it acts only
  on the W4A16 experts that `csf` forces. Neither sets
  `B12X_W4A16_FP32_TOPK_WEIGHTS`, and `glm53-flash-csf-tp8` sets neither
  variable.
- NVIDIA's revision `da920bb0b9f4` holds the same weights and weight index as
  revision `423acf37583782c51c142d145aef733d72943d93`, which the
  [manual NVIDIA target](../../profiles/glm53-nvidia-nvfp4.md) pins. Its
  `config.json` and `hf_quant_config.json` also exclude the BF16 MTP layer
  from quantization, the entries that the manual target adds with
  `--hf-overrides`.

### Derived checkpoints

A derived checkpoint is one that no repository publishes: the installer writes
it on the Sparks from pinned published files and a recipe in this repository,
then serves it from its own checkpoint directory. `--checkpoint
qad-step5500-mxfp8-attention` is one: step 5500 with its 240 text attention
projections stored as MXFP8 block 32 instead of BF16. Its recipe,
[`mxfp8_attention.py`](../../runtime/common/mxfp8_attention.py), takes those
tensors from step 4000, which stores the same frozen weights in MXFP8, only
after vLLM's MXFP8 quantization of each step-5500 BF16 weight reproduces step
4000's weight and scale bytes exactly. Its
[manifest](../../profiles/checkpoints/sparkring-derived--Qwen3.8-Flash-Next-NVFP4-QAD5500-MXFP8-Attention/648b194a96e5f130ab62702113242d8e1ddd6e76.json)
pins the size and SHA-256 of all 54 files: 48 that are step 5500's, unchanged,
and 6 that the recipe writes (both shards that hold projections,
`config.json`, `hf_quant_config.json`, the weight index and
`derivation.json`). Its revision is the identity of the base revision, the
donor revision and files, and the recipe's SHA-256, so a changed input or
recipe is another checkpoint.

An installation:

1. acquires step 5500 into its own checkpoint directory on every Spark, as
   for `--checkpoint qad-step5500-ple1000`: from copies found on the Sparks,
   from another Spark or, failing those, from Hugging Face;
2. hard-links on every Spark the 48 unchanged files from step 5500's directory
   into the derived directory, so they take no space;
3. downloads on Node A the two step-4000 files the recipe reads, the weight
   index and `model-00035-of-00036.safetensors` (2.8 GB), unless step 4000's
   own checkpoint directory already holds them, and checks each against step
   4000's pin manifest;
4. runs the recipe on Node A in the deployment's installer image, CPU only
   and without network, with both checkpoints mounted read-only;
5. copies the 6 written files (5.6 GiB) to the other Sparks over the fabric.

Every written, downloaded or copied file is placed only after its SHA-256
equals the manifest's, and both directories are verified again before the
model starts. The plan lists each step with its sizes, and the download
counts toward the approval that a download of more than 1 GiB needs. A
repeated installation finds the derived directory complete and only verifies
it.

The derived directory is
`/srv/sparkring/<cluster>/checkpoints/sparkring-derived--Qwen3.8-Flash-Next-NVFP4-QAD5500-MXFP8-Attention/<revision>`,
beside step 5500's; step 4000's files go to its own checkpoint directory. The
installation stops, naming what failed, when:

- step 5500 would be served in place from a named copy, or the derived
  directory lies on another filesystem than step 5500's directory, because
  the unchanged files are hard links;
- quantizing a step-5500 projection does not reproduce step 4000's bytes; the
  message names the projection;
- a written file differs from the manifest, or the recipe in the installed
  package differs from the one the manifest pins; the message names the file
  or the recipe.

Every Spark needs 5.6 GiB free beside step 5500 for the written files, and
Node A 2.6 GiB more for step 4000's files ([space](install-storage.md#downloads-storage-and-outbound-hosts)).
`sudo sparkring checkpoints` and `sudo sparkring storage` list the derived
directory with the base it is derived from; releasing it frees only the 5.6
GiB the recipe wrote, because its other files are hard links to step 5500's.
Step 5500's directory keeps its data whatever happens to the derived one, and
neither is released while a protected deployment uses it.

The derived files do not depend on where or when they are written: the recipe
writes each shard with its own safetensors writer, in the layout of the
safetensors library, so the manifest can pin every file. From step 5500's
`config.json`, `hf_quant_config.json`, weight index and shard headers, the
recipe reproduces the research checkpoint's `config.json`,
`hf_quant_config.json` and weight index byte for byte, and the index's total
size fixes the two rewritten shards' sizes; the shards' SHA-256 come from the
[research record](../../performance/records/qwen38-flash-next/mxfp8-attention-20261001.md), and an installation on one pair wrote all
6 files with the manifest's SHA-256 ([record](../../performance/records/images/dev-20261001-kraken-qwen38-flash-next-tp2-qad-step5500-mxfp8-attention-20261002.md)).

#### A serving directory

The default checkpoint of `glm53-nvfp4-csf-tp8`, `csf-serving`, is derived
from the profile's own checkpoint, GLM-5.3-NVFP4-CSF, without a donor. vLLM
reads that NVFP4-CSF container only from a directory whose `config.json`
names `nvfp4_csf` and the container's root, and the container's own root
holds neither that file nor a weight index. Its
[manifest](../../profiles/checkpoints/sparkring-derived--GLM-5.3-NVFP4-CSF-Serving/bbd8f71def6bde14a201887796692cb1cc4828a8.json)
pins 189 files: 187 hard links to the container's required files, its 7
`metadata/` files among them linked at the root instead of in `metadata/`,
and `config.json` and `derivation.json`, which the recipe
[`csf_serving.py`](../../runtime/common/csf_serving.py) writes. An
installation:

1. acquires the container into its own checkpoint directory on every Spark,
   like any checkpoint;
2. hard-links the 187 kept files into the serving directory on every Spark;
3. runs the recipe on Node A in the installer image, CPU only and without
   network: it checks the container's `metadata/config.json` against the
   manifest and the container's `manifest.json`, and writes `config.json`
   with the `nvfp4_csf` configuration and `checkpoint_root` `/models/target`;
4. copies the 2 written files to the other Sparks over the fabric.

The rank container mounts the serving directory at `/models/target`, so it is
also the container root that `checkpoint_root` names: `manifest.json`,
`build-contract.json` and `tensors/` are its own hard links. That path is the
same on every Spark, so `config.json` has one SHA-256, which the profile pins.
A source configuration that differs from the manifest stops the recipe
before it writes anything.

### Where the installer looks

Before printing the plan, `sudo sparkring install` searches every Spark at
once:

- SparkRing's own checkpoint directories and records, and the staging folder
  `/srv/sparkring/downloads/<owner>--<name>/<revision>`, such as
  `/srv/sparkring/downloads/local-inference-lab--GLM-5.3-NVFP4-CSF/a4d406932f2db96db8e852867c7939f448e0cd6f`
  for a copy downloaded with `hf download --local-dir` before the install;
- Hugging Face caches in every account's home, and those that `HF_HOME`,
  `HF_HUB_CACHE` and similar variables name in system files, systemd units and
  root's and your own shell files;
- Docker containers' model mounts, volumes and Hugging Face caches;
- folders with any name, such as `hf download --local-dir` folders and git-lfs
  clones, under `/var/tmp/models`, `/models`, home directories, `/data`,
  `/srv`, `/mnt`, `/opt` and other local disks. A folder is found by its
  weight index or a weight file at its root, or one directory down for a
  checkpoint that keeps them there, as the NVFP4-CSF container keeps
  `metadata/model.safetensors.index.json` and `tensors/`. The search does not
  enter `/srv/sparkring` beyond the paths above.

Each Spark searches for up to 20 s, and once more for up to 40 s if that runs
out; Docker queries take up to 15 s, so a Spark's search ends within 75 s. It
runs as root and reads directory listings, file sizes, download metadata and
SparkRing's records, home directories included; it hashes only files up to
64 MiB, does not read other accounts' shell files and never enters network
storage or automounts. The plan names what was not searched.

If the search missed your copy, check the plan's `Not searched` line and
whether a Spark's search hit its time limit, then repeat the plan; a repeated
search is faster. Otherwise name the copy with `--model-path N=PATH`.

### What it does with a copy

Files are identified by SHA-256 against the pin manifest, not by name: a copy
of the repository's `main` branch supplies every file of Qwen checkpoint step
4000 (`--checkpoint qad-step-4000`) except `config.json`, and a copy of NVIDIA
GLM revision `423acf37` every file of `--checkpoint nvidia-nvfp4` except
`config.json` and `hf_quant_config.json`. SparkRing hashes each file before
using it.

- Weight files on the same filesystem as SparkRing's directory are hard-linked
  into it and take no extra space. That changes only the link count and change
  time of your weight files; a backup tool comparing change times reads them
  once more.
- Other files (configuration, tokenizer, chat template) are copied, so later
  edits to your copy do not reach the served model.
- A copy in another account's home is listed but used only when named with
  `--model-path`.
- Files no Spark holds are downloaded once by Node A.

**SparkRing never writes, moves or deletes files it did not create.**

Copies between Sparks travel over the fabric cables outward from a Spark that
holds the checkpoint; with a fabric document they run as pipelines
([Spreading along the cables](install-storage.md#spreading-along-the-cables)). Each receiver
binds only its fabric addresses and accepts only the sending Spark's address
and a one-time token sent over administration SSH. Where the fabric cannot
carry a copy, rsync over administration SSH fills in: it sends only files the receiver lacks, into an empty staging
directory beside SparkRing's directory, reading them without changing their
access times (`--open-noatime`, which needs rsync 3.2.3 or later on both ends;
Ubuntu 24.04 ships 3.2.7). Each received file is placed only after its
SHA-256 matches.

Later starts compare each file's recorded device, inode, size and times, and
re-hash a changed file. The model switch's last step,
`Confirm checkpoint unchanged during loading`, compares them again on every
Spark once the model has loaded; a change fails the switch and restores the
previous deployment.

### Plan approval

The plan shows, per Spark, its sources and their owners, how many files it
hard-links, and the bytes it copies, receives or downloads.

A plan reviewed with `--plan`, or approved at a terminal prompt, bounds every
later `--yes` run. Such a run searches again and proceeds only while its plan
stays within the reviewed one: no new downloads, at most 1 GiB more written
per Spark, and the same mode and no new source folders on each Spark.
Otherwise it stops, prints the difference and keeps the reviewed plan as the
bound, so repeating `--yes` stops again: review the changed plan with
`--plan`, then repeat `--yes`. The refused plan is saved as
`checkpoint-plan.refused.json` beside the reviewed one.

- A download or write the approved plan does not include stops the
  installation with `needs_input` (field `checkpoint`) before it starts; the
  running model is unchanged.
- Setup's approval of a first installation does not cover a download over
  1 GiB or a search that stopped early or failed: a terminal asks
  `Proceed with this checkpoint plan? [y/N]`
  ([Questions and approvals](install-models.md#questions-and-approvals)), and a run without
  one stops.
- A plan whose problems stop the installation, such as a named path that
  exists on no Spark or too little free space, records no deployment.
- Commands suggested in messages repeat your `--profile`, `--model-path`,
  `--cache-path` and `--image-lock` options, which identify the deployment.
- With `--json`, the result carries a plan summary as `checkpoint`; the full
  plan, with each file's action, is `checkpoint-plan.json` in the result's
  `deployment` directory. The result also carries the spread plan as `spread`.
- The spread plan stays within the reviewed one while the fabric is the same,
  no Spark writes more than 1 GiB beyond it and no Spark receives over the
  administration network what the reviewed plan sent over the cables.

### Options

- `--model-path PATH` names a copy for every Spark, `--model-path N=PATH` one
  for Node N; repeat as needed. Named copies are used first; the search still
  runs.
  - A named copy on another filesystem than SparkRing's directory that holds
    exactly the pinned files is served in place, read-only; the model does not
    start while that folder is changed or missing. Serving in place is decided
    when the deployment is first planned; if the copy later changes, the
    installation stops and says how to continue.
  - SparkRing never creates or writes a named path.
  - Named paths are part of the deployment: other named paths plan another
    deployment, so repeat every command with the same `--model-path` options.
- `--ignore-local-copies` uses only SparkRing's own checkpoint directories and
  named copies.
- A `.sparkring-ignore` file keeps SparkRing out of its folder and everything
  below, even a named path. For a Hugging Face cache, put it in `$HF_HOME`
  (the parent of `hub`) or in a `models--*` folder; in `hub` itself it makes
  `hf cache scan` report an error.
- `--cache-path /absolute/cache` chooses another writable compilation cache.

`sparkring up PROFILE` does not search: each Spark uses SparkRing's checkpoint
directory and downloads the files it lacks itself, with the serving image's
Hugging Face client. That download runs before `up` pulls the image, so a
Spark that lacks checkpoint files must already hold the image
(`sudo sparkring install` distributes it). `sparkring up --model-path PATH`
serves a complete copy in place.

### Disk space held by links

While SparkRing's directory links a copy's weight files, deleting that copy or
pruning the Hugging Face cache frees nothing; release SparkRing's directory
instead.

- `sudo sparkring checkpoints` lists SparkRing's checkpoint directories on
  every Spark, the deployments using each, the copies it shares files with and
  the space a release frees.
- `sudo sparkring checkpoints --release PATH` removes one from every Spark
  after asking (`--yes` in scripts). It refuses a directory that the active
  deployment or the rollback target uses, also one served in place, and one a
  running container mounts. It names other deployments using it; they need
  `sudo sparkring install` again. It removes only the names and directories
  SparkRing placed and never writes, moves or deletes the copies they were
  linked from.
