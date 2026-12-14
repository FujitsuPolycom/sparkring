# DeepSeek-V4.1-Flash-1214 on four Sparks with the installer image (`--checkpoint 1214`)

Status: **implemented; all 7 functional checks passed; a 256-request correctness screen returned no degenerate or failed response; measured on one four-Spark ring; median of 3 benchmark runs; not serving-qualified**.

`sudo sparkring install --profile deepseek-v41-flash-tp4 --checkpoint 1214` installed `deepseek-ai/DeepSeek-V4.1-Flash-1214` revision `8108c1f477ea` on one four-Spark ring, which then served it as `DeepSeek-V4.1-Flash-1214-TP4`. The acceptance harness then measured that deployment without installing again.

## Conditions

- **Profile and image:** `deepseek-v41-flash-tp4`, checkpoint `1214`, on installer image `dev-20261016-sparkcache-4a17f1f5198e-status038` (image ID `sha256:f625053225d4…`, as the [installer image lock](../../../runtime/releases/dev-20261016-sparkcache-4a17f1f5198e-status038/installer-image.json) records), the default lock of the installed source commit (no `--image`); SIRCL transport on the cycle of four; API port 8015. The harness drafted the record under the profile's `release` (`dev-20261004-kraken-cuda1342-nccl2323-status034`); the running container's image ID shows the image above.
- **Installation:** package built from source commit `35f0afdaf9ee` with `scripts/build_deb.py --include-source-bundle` on Node A; `sudo sparkring install --profile deepseek-v41-flash-tp4 --checkpoint 1214 --model-path DIR --max-images 100 --yes`, where `DIR` held an identical copy of the revision on each Spark (every file checked against the pin manifest by SHA-256, then hard-linked; 6.37 MB of small files downloaded on Node 0). `--max-images 100` replaced the profile's 4 images per prompt. This was the revision's first start on this image: Node 0's API readiness step took 1,028.9 s, most of it compiling and tuning kernels into the revision's own cache directory; vLLM reported a KV cache of 11,262,438 tokens.
- **Cluster:** one four-Spark ring (`direct-cycle-4`).
- **Client:** a separate machine on Node A's network sent every request.
- **Harness:** [`accept_profile.py`](../../../performance/harnesses/acceptance/accept_profile.py) at commit `35f0afdaf9ee`; the functional checks and the screen ran in a first invocation, the throughput step in a later one.
- **Dashboard:** quiet mode was on while the harness measured, so the SparkRing dashboard sent no request to the model.

## Measurement

- **Functional checks:** counting, arithmetic and code with the profile's thinking-off request settings (`{"chat_template_kwargs": {"thinking": false}}`), an automatic and a forced tool call, a description of a generated two-color image, then the arithmetic question with the chat template's default thinking, which must return reasoning text. Each check passes or fails on the reply's content.
- **Correctness screen:** 8 rounds of 32 requests (24 short questions with known answers and 8 questions about a code hidden in about 6K tokens) through 16 threads at temperature 0 with the thinking-off settings. A failed request is an error; a response in which one word repeats 8 or more times in a row is degenerate; any other response that misses the expected answer is wrong.
- **Throughput:** [llm-inference-bench](https://github.com/local-inference-lab/llm-inference-bench) `llm_decode_bench.py` 0.7.6 at temperature 1.0 with exact token targeting, 1, 8 and 16 concurrent streams, no added context, 20 s per cell after a 5 s warm-up, up to 2,048 output tokens with end of sequence ignored. Decode is the aggregate output rate from stream usage. Prefill is a cold scout-only prompt's length divided by its time to first token. Steps per second and tokens per step come from vLLM's speculative-decoding counters. The benchmark ran 3 times; the tables give each value's median and the sum of request errors.

## Result

**Correctness.** 7 of 7 functional checks passed ([output](dev-20261016-sparkcache-4a17f1f5198e-status038-deepseek-v41-flash-tp4-1214-20261214/functional.txt)). The screen returned 256 responses in 83.8 s: 0 degenerate, 0 failed and 0 wrong ([summary](dev-20261016-sparkcache-4a17f1f5198e-status038-deepseek-v41-flash-tp4-1214-20261214/stress.json)).

**Throughput** (matrices: [run 1](dev-20261016-sparkcache-4a17f1f5198e-status038-deepseek-v41-flash-tp4-1214-20261214/tp4-matrix-run1.json), [run 2](dev-20261016-sparkcache-4a17f1f5198e-status038-deepseek-v41-flash-tp4-1214-20261214/tp4-matrix-run2.json), [run 3](dev-20261016-sparkcache-4a17f1f5198e-status038-deepseek-v41-flash-tp4-1214-20261214/tp4-matrix-run3.json)):

| Decode 1 / 8 / 16 streams (tok/s) | Steps/s | Tokens/step | Prefill 8K / 64K / 128K (tok/s) |
|---|---|---|---|
| 53.3 / 168.2 / 275.5 | 21.8 / 70.5 / 114.4 | 2.52 / 2.40 / 2.40 | 3,977 / 4,216 / 3,954 |

Benchmark request errors: 0.

README profile table values: decode 1 / 8 / 16 users 53.3 / 168 / 276 tok/s, prefill 64K 4,216 tok/s.

**Against 1017.** The [record of the 1017 checkpoint](dev-20261013-dcp2prefill-status038-sircl-tp6-deepseek-v41-flash-tp4-1017-20261017.md) (same harness and llm-inference-bench 0.7.6, image `dev-20261013-dcp2prefill-status038-sircl-tp6`) measured decode 61.2 / 194.9 / 275.2 tok/s at 26.1 / 84.8 / 119.0 steps/s and 2.34 / 2.31 / 2.34 tokens per step, and prefill 4,248 / 4,279 / 4,057 tok/s. 1214 accepted more tokens per step (2.52 / 2.40 / 2.40) at fewer steps per second (21.8 / 70.5 / 114.4), so decode at 1 and 8 streams is 13-14 % lower and at 16 streams equal; prefill is within 1-7 %. The two checkpoints share `config.json`, so the model computes the same per step; the images and the kernel tuning caches differ (this one was tuned during its first start), so this does not isolate the checkpoint.

## Conclusion

On one four-Spark ring, `sparkring install --checkpoint 1214` installed `deepseek-v41-flash-tp4` with DeepSeek's 1214 weights, which served `DeepSeek-V4.1-Flash-1214-TP4`: all 7 functional checks passed; a 256-request correctness screen returned no degenerate or failed response.

## Limitations

- The benchmark ran 3 times on one four-Spark ring. At temperature 1.0 the tokens accepted per speculative step follow the sampled text, so decode rates vary between runs.
- Prefill is one cold prompt per length and run.
- The functional checks and the screen test correctness, not output quality against a reference checkpoint.
- The functional tool-call checks request one call each; a request outside the harness for the weather in three cities returned three parallel `get_weather` calls in one turn through the `deepseek_v41` tool parser.
- `--max-images 100` differs from the profile's default; the other serving settings are the profile's.
- 1214 adds a `chat_template.jinja`; the profile's `deepseek_v41` tokenizer renders prompts with its own encoder and does not read it.
