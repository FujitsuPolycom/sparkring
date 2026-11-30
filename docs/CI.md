# Continuous integration

Status: **implemented**. `.github/workflows/ci.yml` runs on pull requests
and pushes to `main`. Feature-branch pushes without a pull request do not
run this workflow. Jobs use read-only repository permissions.

- `lint` checks maintained Python trees (`spark_transport`, `runtime`,
  `scripts`, `performance`, `integrations`) with Ruff (`--select E,F,W --ignore E501`).
- `shellcheck` validates syntax (`bash -n`) across active entry points,
  launcher scripts, and transport tools, and runs `shellcheck -S warning` on
  `install.sh` and `bootstrap.sh`.
- `tests` runs GPU-free Python contracts across the repository in parallel
  using `pytest-xdist` (`-n auto --dist loadfile`):
  - Image composition contracts (`runtime/images/composition.py` and
    `pytest runtime/images`).
  - Isolated-import suites (`runtime/glm53-flash-e10536a` and the vendored
    SparkCache deploy/contract tests under
    `integrations/sparkcache/4a17f1f5198e/deploy` with `PYTHONPATH` set).
  - Auto-discovered Python tests from the repository root (`python -m pytest .`),
    including SGLang tests (`runtime/deepseek-v41-sglang/`), with explicit
    `--ignore` entries only for suites owned by dedicated jobs below (zero
    duplicate runs) and external image/GPU/upstream-only tests
    (`integrations/vllm/glm53full_speedups/tests`,
    `integrations/vllm/glm_dsa_indexer_split/tests`,
    `runtime/deepseek-v41-gb10/tools/test_engram_packed.py`, and
    `runtime/releases/shared-2026.09.0-rc.1/qualification`).
  - `scripts/test_ci_checks.py` enforces that every tracked `test_*.py` file
    is either covered once by CI or explicitly listed as an external-artifact
    exclusion, so newly added tests cannot be silently orphaned.
- `SIRCL ring sessions` (`sircl`) runs the CPU tests of the
  [SIRCL ring-session package](../spark_transport/sircl/README.md) from the
  repository layout, with its own pytest settings. Its native tests compile
  the progress-thread source with GCC against an in-memory verbs stand-in;
  none needs a GPU or an RDMA device. The job runs them in a private mount
  namespace whose `/sys/class/infiniband` is empty, because a session checks
  its route map against the host's active RDMA devices whenever the host
  lists any, and a hosted runner's network adapter can list one.
- `libsircl C library` (`libsircl`) builds
  [`spark_transport/libsircl`](../spark_transport/libsircl/README.md) and its
  four CUDA 13.3 kernel packs (`nvcc`), checks exported library symbols
  (`tools/check_exports.py`), and runs `make check`, `make check-asan`, and
  the CMake `ctest` suite against the shared-memory verbs stand-in.
- `pinned LIL bridge` (`lil-bridge`) builds the source-pinned
  [LIL deployment companion](../integrations/lil/README.md) with Go and
  exercises `integrations/lil` against the built CLI.
- `generated Compose equivalence` (`compose-profiles`) validates
  `scripts/generate_compose_examples.py --check` and runs the Compose and
  toolchain profile suites with Docker Compose (`SPARKRING_REQUIRE_COMPOSE=1`).
- `Install Builder` (`compose-builder`) compares the Install Builder
  JavaScript engine against `compose.build` under Node 22
  (`SPARKRING_REQUIRE_NODE=1`).
- `docs links` (`docs-links`) checks tracked inline Markdown links and ATX
  heading anchors, including duplicate-heading suffixes. Front-page lists
  without a separating blank line produce advisory warnings. External links,
  reference-style links, HTML anchors, and rendered visual layout are not
  validated by this checker. Inline-code exclusion recognizes single-backtick
  spans. Use percent-encoded destinations for filenames containing spaces or
  parentheses.
- `release safety` (`release-safety`) scans tracked text files and bounded
  `.gz`/`.tar.gz` archive text members for private LAN addresses (including
  bare RFC 1918 `10/8` addresses outside SparkRing's built-in admin default and
  documented fixture allowlists), provider secret tokens (`hf_`, `sk-`, `AKIA`,
  `gh*_`, `xox*`), credential assignments, private/SSH keys, and local user
  paths without printing matched content. It prints only path, line number, and
  rule identifier. Findings exit with status 1; scan failures exit with status
  2. The rule file itself is excluded. On an operator's machine the scan also
  reports the site's own host names and MAC addresses (with their IPv6
  link-local forms), read from the untracked file
  `scripts/config/site-values.txt` (one value per line) or `--site-values
  FILE`; CI has no such file. This bounded pattern scan is not a security
  certification.
- `profile and repository contracts` (`repository-layout`) validates
  deployment profiles, generated exports, catalogued enhancements, immutable
  release inputs, locked profile assets, maintained imports, and image-builder
  contracts.

Run the documentation, workflow, and release checks locally from the repository root:

```bash
python scripts/check_markdown_links.py .
python scripts/check_release_safety.py .
python scripts/check_repository_layout.py
python -m pytest scripts/test_ci_checks.py scripts/test_release_safety.py scripts/test_build_deb.py scripts/test_glm53_flash_profile.py -q
```

The full lint and test commands are defined in the workflow. Hardware-dependent
skips are reported explicitly; a green CPU run does not qualify CUDA, RDMA,
model output, or live deployment performance.

GitHub branch-protection settings are separate from the workflow file.
The intended merge policy requires all jobs listed above, an up-to-date branch,
and enforcement for administrators. Inspect repository settings to confirm
that policy; changing this document does not configure GitHub protection.
