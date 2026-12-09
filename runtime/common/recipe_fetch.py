"""Stdlib-only recipe tarball fetcher, verified cache, and airgap bundle exporter.

This module implements fail-closed remote recipe fetching and local caching for
``FujitsuPolycom/sparkring-recipes`` (``sparkring-recipe-pin/v1``) without any
third-party dependencies so bare-stdlib repository checks stay green.

Trust and safety boundaries:
- Only ``https://`` URLs are accepted; ``http://``, ``file://``, credentials in
  URLs, control characters, and loopback/private/link-local hosts are refused.
- Every HTTP redirect target is re-validated against the same HTTPS/SSRF rules.
- Moving branch refs (such as ``main``) are refused unless
  ``allow_unpinned=True`` (``--allow-unpinned-recipes``) is explicitly set.
- Downloaded tarballs are size-bounded, verified against ``expected_sha256``
  *before* opening or decompressing the archive, inspected member-by-member to
  reject symlinks, hardlinks, device nodes, path traversal, and decompression
  bombs, validated against ``recipes.json`` (``sparkring-recipe-repo/v1``), and
  published into the cache directory via ``process_lock.hold`` + atomic rename.
"""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import hashlib
import io
import ipaddress
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shutil
import tarfile
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from runtime.common import atomic_io, process_lock, recipe_source

PIN_SCHEMA = "sparkring-recipe-pin/v1"
PIN_RELATIVE_PATH = Path("runtime/common/recipe-pin.json")
PULL_SCHEMA = "sparkring-recipe-pull/v1"
BUNDLE_SCHEMA = "sparkring-recipe-bundle/v1"
CACHE_ENV_VAR = "SPARKRING_RECIPE_CACHE_DIR"
ROOT_CACHE_DIR = Path("/var/lib/sparkring/recipes")

DEFAULT_MAX_TARBALL_BYTES = 64 * 1024 * 1024
DEFAULT_MAX_EXTRACT_FILES = 10_000
DEFAULT_MAX_EXTRACT_MEMBER_BYTES = 32 * 1024 * 1024
DEFAULT_MAX_EXTRACT_TOTAL_BYTES = 128 * 1024 * 1024
DEFAULT_TIMEOUT_SECONDS = 60.0
_READ_CHUNK_BYTES = 64 * 1024

_ALLOWED_PIN_KEYS = frozenset({
    "schema",
    "repository",
    "tag",
    "commit",
    "tarball_url",
    "tarball_sha256",
})
_SHORTHAND_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_HOSTNAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?$")
_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
# Exact semver or calver release tags (e.g. v0.1.0-recipes.1, v2026.10.5-recipes.1, 2026.10.5).
_TAG_RE = re.compile(r"^v?\d+\.\d+(?:\.\d+)?(?:-[A-Za-z0-9][A-Za-z0-9.-]*)?$")
_BRANCH_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")

BUNDLE_EXCLUDE_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"})
BUNDLE_EXCLUDE_TOP_DIRS = frozenset({"performance"})
BUNDLE_EXCLUDE_SUFFIXES = frozenset({".pyc", ".pyo"})

# Optional transport override for offline tests (always None in production).
_DEFAULT_OPENER: Any = None


@dataclass(frozen=True)
class FetchResult:
    """Verified recipe cache result produced by :func:`fetch` or :func:`fetch_pinned`."""

    source: recipe_source.RecipeSource
    cache_key: str
    repo: str
    ref: str
    ref_kind: str
    revision: str | None
    tarball_url: str
    tarball_sha256: str
    cached: bool
    verified_sha256: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": PULL_SCHEMA,
            "recipes_root": str(self.source.recipes_root),
            "mode": self.source.mode,
            "cache_key": self.cache_key,
            "repo": self.repo,
            "ref": self.ref,
            "ref_kind": self.ref_kind,
            "revision": self.revision,
            "tarball_url": self.tarball_url,
            "tarball_sha256": self.tarball_sha256,
            "cached": self.cached,
            "verified_sha256": self.verified_sha256,
        }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _check_clean_token(value: Any, label: str) -> str:
    _require(isinstance(value, str) and bool(value), f"{label} must be a nonempty string")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch.isspace() for ch in value):
        raise ValueError(f"{label} must not contain whitespace or control characters")
    return value


def _validate_host(hostname: str | None, label: str) -> str:
    _require(isinstance(hostname, str) and bool(hostname), f"{label} must include a hostname")
    host = hostname.lower().rstrip(".")
    _require(bool(host), f"{label} must include a valid hostname")
    if host == "localhost" or host.endswith(".localhost") or host.endswith(".local"):
        raise ValueError(f"{label} refuses local hostname {hostname!r}")
    # Refuse loopback, private, link-local, multicast, unspecified, or reserved IP literals (SSRF).
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        ip = None
    if ip is not None:
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            raise ValueError(f"{label} refuses non-public IP address {hostname!r}")
        return host
    _require(bool(_HOSTNAME_RE.fullmatch(host)) and ".." not in host, f"{label} has an invalid hostname {hostname!r}")
    return host


def validate_https_url(url: str, *, label: str = "URL", allow_query: bool = False) -> str:
    """Validate an HTTPS URL fail-closed (no HTTP, file://, credentials, control chars, or local IPs)."""
    token = _check_clean_token(url, label)
    parsed = urllib.parse.urlsplit(token)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"{label} must use https:// (got {parsed.scheme or 'none'!r})")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError(f"{label} must not contain embedded credentials")
    _validate_host(parsed.hostname, label)
    # Accessing parsed.port validates the port syntax and range (1..65535).
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"{label} has an invalid port") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"{label} has an out-of-range port")
    if "\\" in parsed.path or any(segment == ".." for segment in parsed.path.split("/")):
        raise ValueError(f"{label} contains an invalid path")
    if parsed.fragment:
        raise ValueError(f"{label} must not contain a URL fragment")
    if not allow_query and parsed.query:
        raise ValueError(f"{label} must not contain query parameters")
    return token


def normalize_repo(repo: str) -> str:
    """Normalize ``owner/repo`` shorthand or an ``https://`` repository URL fail-closed."""
    token = _check_clean_token(repo, "Recipe repository")
    if "\\" in token:
        raise ValueError("Recipe repository must not contain backslashes")
    if "://" not in token:
        if not _SHORTHAND_REPO_RE.fullmatch(token):
            raise ValueError(
                f"Invalid recipe repository {repo!r}; expected 'owner/repo' or an https:// repository URL"
            )
        owner, name = token.split("/", 1)
        if name.endswith(".git"):
            name = name[:-4]
        if owner in (".", "..") or name in ("", ".", ".."):
            raise ValueError(f"Invalid recipe repository shorthand: {repo!r}")
        return f"https://github.com/{owner}/{name}"

    validated = validate_https_url(token, label="Recipe repository", allow_query=False)
    parsed = urllib.parse.urlsplit(validated)
    raw_segments = parsed.path.strip("/").split("/") if parsed.path.strip("/") else []
    if len(raw_segments) < 2 or any(not seg or seg in (".", "..") for seg in raw_segments):
        raise ValueError(f"Recipe repository URL must include owner/repo path: {repo!r}")
    if raw_segments[-1].endswith(".git"):
        stripped = raw_segments[-1][:-4]
        if not stripped or stripped in (".", ".."):
            raise ValueError(f"Invalid recipe repository name in URL: {repo!r}")
        raw_segments[-1] = stripped
    host = parsed.hostname.lower() if parsed.hostname else ""
    netloc = f"{host}:{parsed.port}" if parsed.port else host
    return f"https://{netloc}/{'/'.join(raw_segments)}"


def validate_ref(ref: str, *, allow_unpinned: bool = False) -> tuple[str, str]:
    """Validate a recipe git ref and return ``(kind, normalized_ref)``.

    ``kind`` is ``"commit"`` (40-hex SHA), ``"tag"`` (exact semver/calver tag),
    or ``"branch"`` (only accepted when ``allow_unpinned=True``).
    """
    token = _check_clean_token(ref, "Recipe ref")
    forbidden = ("\\", "..", "@{", "?", "#", "*", "~", "^", ":", "//")
    if (
        any(bad in token for bad in forbidden)
        or token.startswith(("-", "/"))
        or token.endswith(("/", ".", ".lock"))
    ):
        raise ValueError(f"Invalid recipe ref: {ref!r}")
    if _COMMIT_SHA_RE.fullmatch(token):
        return ("commit", token.lower())
    if _TAG_RE.fullmatch(token):
        return ("tag", token)
    if _BRANCH_RE.fullmatch(token):
        if not allow_unpinned:
            raise ValueError(
                f"Refusing moving branch ref {ref!r}; use a pinned release tag (for example v0.1.0-recipes.1) "
                f"or a 40-character commit SHA, or pass --allow-unpinned-recipes"
            )
        return ("branch", token)
    raise ValueError(f"Invalid recipe ref: {ref!r}")


def validate_pin(data: Any, *, source_name: str = str(PIN_RELATIVE_PATH)) -> dict[str, Any]:
    """Validate a ``sparkring-recipe-pin/v1`` JSON document."""
    _require(isinstance(data, dict), f"{source_name}: expected a JSON object")
    unknown = sorted(set(data) - _ALLOWED_PIN_KEYS)
    _require(not unknown, f"{source_name}: unsupported pin fields: {', '.join(unknown)}")
    _require(data.get("schema") == PIN_SCHEMA, f"{source_name}: expected schema {PIN_SCHEMA}")

    repo = normalize_repo(data.get("repository"))

    tag = data.get("tag")
    if tag is not None:
        kind, normalized_tag = validate_ref(tag, allow_unpinned=False)
        _require(kind == "tag", f"{source_name}: tag must be a release tag (got {kind})")
    else:
        normalized_tag = None

    commit = data.get("commit")
    if commit is not None:
        _require(
            isinstance(commit, str) and bool(_COMMIT_SHA_RE.fullmatch(commit)),
            f"{source_name}: commit must be a 40-character hex SHA or null",
        )
        normalized_commit: str | None = commit.lower()
    else:
        normalized_commit = None

    tarball_url = data.get("tarball_url")
    if tarball_url is not None:
        normalized_url: str | None = validate_https_url(
            tarball_url, label=f"{source_name}: tarball_url", allow_query=False
        )
    else:
        normalized_url = None

    tarball_sha256 = data.get("tarball_sha256")
    if tarball_sha256 is not None:
        _require(
            isinstance(tarball_sha256, str) and bool(_SHA256_RE.fullmatch(tarball_sha256)),
            f"{source_name}: tarball_sha256 must be a 64-character lowercase hex SHA-256 or null",
        )
        normalized_sha: str | None = tarball_sha256
    else:
        normalized_sha = None

    return {
        "schema": PIN_SCHEMA,
        "repository": repo,
        "tag": normalized_tag,
        "commit": normalized_commit,
        "tarball_url": normalized_url,
        "tarball_sha256": normalized_sha,
    }


def pin_path(core_root: str | Path | None = None) -> Path:
    core = Path(core_root).resolve() if core_root is not None else recipe_source.CORE_ROOT
    return core / PIN_RELATIVE_PATH


def load_pin(core_root: str | Path | None = None) -> dict[str, Any]:
    """Load and strictly validate ``runtime/common/recipe-pin.json``."""
    path = pin_path(core_root)
    if not path.is_file():
        raise ValueError(f"Missing recipe pin file: {path}")
    return validate_pin(recipe_source.read_json_unique(path), source_name=str(path))


def is_pin_populated(pin: dict[str, Any]) -> bool:
    """Return True iff the pin records both a 40-hex commit and a 64-hex tarball SHA-256."""
    return bool(pin.get("commit")) and bool(pin.get("tarball_sha256"))


def tarball_url_for(
    repo_url: str,
    ref: str,
    ref_kind: str,
    *,
    pin: dict[str, Any] | None = None,
) -> tuple[str, str | None, str | None]:
    """Return ``(tarball_url, expected_sha256, pinned_revision)`` for ``(repo_url, ref)``."""
    normalized_repo = normalize_repo(repo_url)
    expected_sha256: str | None = None
    pinned_revision: str | None = ref if ref_kind == "commit" else None

    if pin is not None and pin.get("repository") == normalized_repo:
        pin_matches = (
            (pin.get("tag") is not None and ref == pin.get("tag"))
            or (pin.get("commit") is not None and ref.lower() == pin.get("commit"))
        )
        if pin_matches:
            if pin.get("commit"):
                pinned_revision = pin["commit"]
            if pin.get("tarball_sha256"):
                expected_sha256 = pin["tarball_sha256"]
            if pin.get("tarball_url"):
                return (pin["tarball_url"], expected_sha256, pinned_revision)

    if ref_kind == "tag":
        encoded = urllib.parse.quote(ref, safe="")
        url = f"{normalized_repo}/archive/refs/tags/{encoded}.tar.gz"
    elif ref_kind == "commit":
        url = f"{normalized_repo}/archive/{ref}.tar.gz"
    elif ref_kind == "branch":
        encoded = urllib.parse.quote(ref, safe="/")
        url = f"{normalized_repo}/archive/refs/heads/{encoded}.tar.gz"
    else:
        raise ValueError(f"Unsupported recipe ref kind: {ref_kind!r}")
    return (url, expected_sha256, pinned_revision)


def cache_root(
    cache_dir: str | Path | None = None,
    *,
    env: dict[str, str] | os._Environ[str] | None = None,
) -> Path:
    """Return the verified recipe cache root directory."""
    if cache_dir is not None:
        return Path(cache_dir).expanduser().resolve()
    environ = os.environ if env is None else env
    override = (environ.get(CACHE_ENV_VAR) or "").strip()
    if override:
        return Path(override).expanduser().resolve()
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        return ROOT_CACHE_DIR
    xdg = (environ.get("XDG_CACHE_HOME") or "").strip()
    if xdg:
        return Path(xdg).expanduser().resolve() / "sparkring" / "recipes"
    return (Path.home() / ".cache" / "sparkring" / "recipes").resolve()


def _cache_key(
    repo_url: str,
    ref: str,
    ref_kind: str,
    *,
    expected_sha256: str | None = None,
    revision: str | None = None,
) -> str:
    if expected_sha256:
        if revision and _COMMIT_SHA_RE.fullmatch(revision):
            return f"{revision[:12]}-{expected_sha256[:16]}"
        return f"sha256-{expected_sha256[:32]}"
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", ref).strip("-")[:32] or "ref"
    digest = hashlib.sha256(f"{repo_url}\0{ref_kind}\0{ref}".encode("utf-8")).hexdigest()[:16]
    return f"{slug}-{digest}"


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler that enforces HTTPS and SSRF checks on every hop."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        validate_https_url(resolved, label="Redirect URL", allow_query=True)
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _build_safe_opener() -> urllib.request.OpenerDirector:
    """Build an OpenerDirector permitting only HTTPS with safe redirect validation."""
    director = urllib.request.OpenerDirector()
    for handler in (
        urllib.request.UnknownHandler(),
        urllib.request.HTTPSHandler(),
        urllib.request.HTTPDefaultErrorHandler(),
        _SafeRedirectHandler(),
        urllib.request.HTTPErrorProcessor(),
    ):
        director.add_handler(handler)
    return director


def _read_bounded(stream: Any, max_bytes: int) -> bytes:
    headers = getattr(stream, "headers", None)
    if headers is not None:
        raw_length = headers.get("Content-Length")
        if raw_length is not None:
            try:
                declared = int(raw_length)
            except ValueError:
                declared = -1
            if declared > max_bytes:
                raise ValueError(
                    f"Recipe tarball Content-Length ({declared} bytes) exceeds limit of {max_bytes} bytes"
                )
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = stream.read(_READ_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ValueError(f"Recipe tarball exceeds maximum allowed size of {max_bytes} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


def download_bytes(
    url: str,
    *,
    max_bytes: int = DEFAULT_MAX_TARBALL_BYTES,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    opener: Any = None,
) -> bytes:
    """Download bounded bytes from a validated HTTPS ``url``."""
    validated = validate_https_url(url, label="Tarball URL", allow_query=True)
    _require(max_bytes > 0, "max_bytes must be positive")
    active_opener = opener if opener is not None else _DEFAULT_OPENER

    if active_opener is not None and not hasattr(active_opener, "open") and callable(active_opener):
        result = active_opener(validated, timeout=timeout)
        if isinstance(result, (bytes, bytearray)):
            raw = bytes(result)
            if len(raw) > max_bytes:
                raise ValueError(f"Recipe tarball exceeds maximum allowed size of {max_bytes} bytes")
            return raw
        if hasattr(result, "__enter__"):
            with result as response:
                return _read_bounded(response, max_bytes)
        if hasattr(result, "read"):
            try:
                return _read_bounded(result, max_bytes)
            finally:
                close = getattr(result, "close", None)
                if callable(close):
                    close()
        raise TypeError("Custom recipe opener must return bytes or a readable stream")

    director = active_opener if active_opener is not None else _build_safe_opener()
    request = urllib.request.Request(
        validated,
        headers={"User-Agent": "sparkring-recipe-fetch/1", "Accept": "application/gzip, application/octet-stream"},
    )
    try:
        with director.open(request, timeout=timeout) as response:
            return _read_bounded(response, max_bytes)
    except urllib.error.HTTPError as exc:
        raise OSError(f"HTTP {exc.code} fetching recipe tarball from {validated}") from exc
    except urllib.error.URLError as exc:
        raise OSError(f"Failed to fetch recipe tarball from {validated}: {exc.reason}") from exc


def _normalize_tar_member_name(raw_name: str) -> str:
    """Validate and normalize a single tar member path, refusing traversal and absolute paths."""
    if not isinstance(raw_name, str) or not raw_name:
        raise ValueError("Recipe tarball contains an empty entry name")
    if "\\" in raw_name or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw_name):
        raise ValueError(f"Recipe tarball entry contains illegal characters: {raw_name!r}")
    if raw_name.startswith("/"):
        raise ValueError(f"Recipe tarball entry uses an absolute path: {raw_name!r}")
    parts = [part for part in raw_name.split("/") if part not in ("", ".")]
    if not parts:
        return ""
    for part in parts:
        if part == ".." or _DRIVE_PREFIX_RE.match(part):
            raise ValueError(f"Recipe tarball entry escapes target directory: {raw_name!r}")
    pure = PurePosixPath(*parts)
    if pure.is_absolute() or ".." in pure.parts:
        raise ValueError(f"Recipe tarball entry escapes target directory: {raw_name!r}")
    return pure.as_posix()


def _detect_strip_prefix(normalized_entries: list[tuple[tarfile.TarInfo, str]]) -> str | None:
    """Return a single top-level directory prefix to strip when ``recipes.json`` lives one level deep."""
    file_names = {norm for member, norm in normalized_entries if member.isfile() and norm}
    if recipe_source.MANIFEST_NAME in file_names:
        return None
    top_parts = {norm.split("/", 1)[0] for _, norm in normalized_entries if norm}
    if len(top_parts) != 1:
        return None
    prefix = next(iter(top_parts))
    if f"{prefix}/{recipe_source.MANIFEST_NAME}" in file_names:
        return prefix
    return None


def _swap_directory_atomic(staged_dir: Path, target_dir: Path) -> None:
    """Atomically publish ``staged_dir`` into ``target_dir`` on both POSIX and Windows."""
    if not target_dir.exists():
        os.replace(staged_dir, target_dir)
        return
    backup = target_dir.parent / f".{target_dir.name}.old.{secrets.token_hex(6)}"
    os.replace(target_dir, backup)
    try:
        os.replace(staged_dir, target_dir)
    except BaseException:
        if not target_dir.exists() and backup.exists():
            os.replace(backup, target_dir)
        raise
    shutil.rmtree(backup, ignore_errors=True)


def extract_tarball_safe(
    raw: bytes,
    target_dir: Path,
    *,
    expected_sha256: str | None = None,
    core_root: str | Path | None = None,
    max_files: int = DEFAULT_MAX_EXTRACT_FILES,
    max_member_bytes: int = DEFAULT_MAX_EXTRACT_MEMBER_BYTES,
    max_total_bytes: int = DEFAULT_MAX_EXTRACT_TOTAL_BYTES,
) -> str:
    """Verify SHA-256 before opening ``raw``, safely extract, validate ``recipes.json``, and publish atomically."""
    actual_sha256 = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None:
        expected = expected_sha256.lower()
        if actual_sha256 != expected:
            raise ValueError(
                f"Recipe tarball SHA-256 mismatch: expected {expected}, got {actual_sha256}"
            )

    target = Path(target_dir)
    parent = target.parent.resolve()
    parent.mkdir(parents=True, exist_ok=True, mode=0o755)
    target = parent / target.name
    if target.is_symlink():
        raise ValueError(f"Recipe cache target must not be a symlink: {target}")

    core = Path(core_root).resolve() if core_root is not None else recipe_source.CORE_ROOT
    staged_dir = parent / f".{target.name}.{secrets.token_hex(8)}.tmp"
    staged_dir.mkdir(mode=0o755)

    try:
        try:
            archive_cm = tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz")
        except (tarfile.TarError, EOFError, OSError) as exc:
            raise ValueError(f"Invalid recipe gzip tarball: {exc}") from exc

        with archive_cm as archive:
            members = archive.getmembers()
            normalized_entries: list[tuple[tarfile.TarInfo, str]] = []
            file_count = 0
            declared_total = 0

            for member in members:
                if (
                    member.issym()
                    or member.islnk()
                    or member.ischr()
                    or member.isblk()
                    or member.isfifo()
                    or member.isdev()
                    or not (member.isfile() or member.isdir())
                ):
                    raise ValueError(f"Recipe tarball contains disallowed non-regular entry: {member.name!r}")
                norm = _normalize_tar_member_name(member.name)
                if member.isfile():
                    _require(bool(norm), "Recipe tarball contains an unnamed file entry")
                    file_count += 1
                    if file_count > max_files:
                        raise ValueError(f"Recipe tarball exceeds maximum file count ({max_files})")
                    if member.size < 0 or member.size > max_member_bytes:
                        raise ValueError(
                            f"Recipe tarball member {norm!r} size ({member.size}) exceeds limit ({max_member_bytes})"
                        )
                    declared_total += member.size
                    if declared_total > max_total_bytes:
                        raise ValueError(
                            f"Recipe tarball extracted size exceeds budget ({max_total_bytes} bytes)"
                        )
                normalized_entries.append((member, norm))

            strip_prefix = _detect_strip_prefix(normalized_entries)
            seen_files: set[str] = set()
            actual_total = 0
            staged_resolved = staged_dir.resolve()

            for member, norm in normalized_entries:
                if strip_prefix is not None:
                    if norm == strip_prefix:
                        continue
                    prefix_slash = strip_prefix + "/"
                    if not norm.startswith(prefix_slash):
                        continue
                    rel = norm[len(prefix_slash):]
                else:
                    rel = norm

                if not rel:
                    continue
                dest = (staged_resolved / rel).resolve()
                if not dest.is_relative_to(staged_resolved):
                    raise ValueError(f"Recipe tarball entry escapes staging directory: {rel!r}")

                if member.isdir():
                    dest.mkdir(parents=True, exist_ok=True, mode=0o755)
                    continue

                if rel in seen_files:
                    raise ValueError(f"Recipe tarball contains duplicate entry: {rel!r}")
                seen_files.add(rel)
                dest.parent.mkdir(parents=True, exist_ok=True, mode=0o755)

                extracted = archive.extractfile(member)
                if extracted is None:
                    raise ValueError(f"Could not read recipe tarball member: {rel!r}")
                written = 0
                with extracted, dest.open("wb") as out:
                    while True:
                        chunk = extracted.read(_READ_CHUNK_BYTES)
                        if not chunk:
                            break
                        written += len(chunk)
                        actual_total += len(chunk)
                        if written > max_member_bytes:
                            raise ValueError(
                                f"Recipe tarball member {rel!r} exceeded size limit during extraction"
                            )
                        if actual_total > max_total_bytes:
                            raise ValueError(
                                f"Recipe tarball exceeded extracted byte budget ({max_total_bytes} bytes)"
                            )
                        out.write(chunk)
                if os.name != "nt":
                    dest.chmod(0o644)

        # Validate recipes.json inside the staged tree before publishing to cache.
        staged_source = recipe_source.RecipeSource(core_root=core, recipes_root=staged_dir, mode="cached")
        staged_source.manifest(required=True)

        _swap_directory_atomic(staged_dir, target)
    except BaseException:
        shutil.rmtree(staged_dir, ignore_errors=True)
        raise

    return actual_sha256


def _meta_path(cache_dir: Path, key: str) -> Path:
    return cache_dir / f"{key}.meta.json"


def _read_cache_meta(cache_dir: Path, key: str) -> dict[str, Any] | None:
    path = _meta_path(cache_dir, key)
    if not path.is_file():
        return None
    try:
        data = recipe_source.read_json_unique(path)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write_cache_meta(cache_dir: Path, key: str, record: dict[str, Any]) -> None:
    atomic_io.atomic_write_text(
        _meta_path(cache_dir, key),
        json.dumps(record, indent=2, sort_keys=True) + "\n",
        mode=0o644,
        dir_mode=0o755,
    )


def _cached_tree_valid(
    target_dir: Path,
    meta: dict[str, Any] | None,
    *,
    core_root: Path,
    expected_sha256: str | None = None,
) -> bool:
    if not target_dir.is_dir() or target_dir.is_symlink():
        return False
    if not (target_dir / recipe_source.MANIFEST_NAME).is_file():
        return False
    if meta is None:
        return False
    if expected_sha256 is not None and meta.get("tarball_sha256") != expected_sha256.lower():
        return False
    try:
        src = recipe_source.RecipeSource(core_root=core_root, recipes_root=target_dir, mode="cached")
        src.manifest(required=True)
    except (OSError, ValueError):
        return False
    return True


def fetch(
    *,
    repo: str | None = None,
    ref: str | None = None,
    allow_unpinned: bool = False,
    expected_sha256: str | None = None,
    core_root: str | Path | None = None,
    cache_dir: str | Path | None = None,
    env: dict[str, str] | os._Environ[str] | None = None,
    force: bool = False,
    opener: Any = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = DEFAULT_MAX_TARBALL_BYTES,
    max_extract_bytes: int = DEFAULT_MAX_EXTRACT_TOTAL_BYTES,
    mode: str = "cached",
) -> FetchResult:
    """Fetch (or reuse cached) recipe repository tarball with strict verification."""
    core = Path(core_root).resolve() if core_root is not None else recipe_source.CORE_ROOT
    pin: dict[str, Any] | None = None
    if pin_path(core).is_file():
        pin = load_pin(core)

    if ref is None:
        if repo is not None:
            raise ValueError(
                "--recipe-repo requires --recipe-ref (a pinned release tag or 40-character commit SHA)"
            )
        return fetch_pinned(
            core_root=core,
            cache_dir=cache_dir,
            env=env,
            force=force,
            opener=opener,
            timeout=timeout,
            max_bytes=max_bytes,
            max_extract_bytes=max_extract_bytes,
        )

    if repo is None:
        if pin is None:
            raise ValueError(
                "--recipe-ref requires --recipe-repo when runtime/common/recipe-pin.json is absent"
            )
        repo_url = pin["repository"]
    else:
        repo_url = normalize_repo(repo)

    ref_kind, normalized_ref = validate_ref(ref, allow_unpinned=allow_unpinned)
    url, pin_sha256, pinned_revision = tarball_url_for(repo_url, normalized_ref, ref_kind, pin=pin)
    effective_expected_sha = expected_sha256.lower() if expected_sha256 else pin_sha256
    if effective_expected_sha is not None:
        _require(
            bool(_SHA256_RE.fullmatch(effective_expected_sha)),
            f"expected_sha256 must be a 64-character lowercase hex SHA-256: {effective_expected_sha!r}",
        )

    return _fetch_resolved(
        repo_url=repo_url,
        ref=normalized_ref,
        ref_kind=ref_kind,
        revision=pinned_revision,
        tarball_url=url,
        expected_sha256=effective_expected_sha,
        core=core,
        cache_dir=cache_dir,
        env=env,
        force=force,
        opener=opener,
        timeout=timeout,
        max_bytes=max_bytes,
        max_extract_bytes=max_extract_bytes,
        mode=mode,
    )


def fetch_pinned(
    *,
    core_root: str | Path | None = None,
    cache_dir: str | Path | None = None,
    env: dict[str, str] | os._Environ[str] | None = None,
    force: bool = False,
    opener: Any = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = DEFAULT_MAX_TARBALL_BYTES,
    max_extract_bytes: int = DEFAULT_MAX_EXTRACT_TOTAL_BYTES,
) -> FetchResult:
    """Fetch (or reuse cached) pinned release declared in ``runtime/common/recipe-pin.json``."""
    core = Path(core_root).resolve() if core_root is not None else recipe_source.CORE_ROOT
    pin = load_pin(core)
    if not is_pin_populated(pin):
        tag_note = f" (tag {pin['tag']})" if pin.get("tag") else ""
        raise ValueError(
            f"Refusing unpinned remote fetch: {pin_path(core)}{tag_note} does not yet populate both "
            f"'commit' and 'tarball_sha256'; pass --recipes-dir PATH or an explicit --recipe-ref"
        )
    ref = pin["tag"] or pin["commit"]
    assert ref is not None
    ref_kind = "tag" if pin.get("tag") else "commit"
    url, expected_sha, revision = tarball_url_for(pin["repository"], ref, ref_kind, pin=pin)
    assert expected_sha is not None
    return _fetch_resolved(
        repo_url=pin["repository"],
        ref=ref,
        ref_kind="pin",
        revision=revision,
        tarball_url=url,
        expected_sha256=expected_sha,
        core=core,
        cache_dir=cache_dir,
        env=env,
        force=force,
        opener=opener,
        timeout=timeout,
        max_bytes=max_bytes,
        max_extract_bytes=max_extract_bytes,
        mode="pinned",
    )


def _fetch_resolved(
    *,
    repo_url: str,
    ref: str,
    ref_kind: str,
    revision: str | None,
    tarball_url: str,
    expected_sha256: str | None,
    core: Path,
    cache_dir: str | Path | None,
    env: dict[str, str] | os._Environ[str] | None,
    force: bool,
    opener: Any,
    timeout: float,
    max_bytes: int,
    max_extract_bytes: int,
    mode: str,
) -> FetchResult:
    root_cache = cache_root(cache_dir, env=env)
    key = _cache_key(repo_url, ref, ref_kind, expected_sha256=expected_sha256, revision=revision)
    target_dir = root_cache / key

    # Fast path: reuse verified cache without acquiring an exclusive lock or touching the network.
    if not force and ref_kind != "branch":
        meta = _read_cache_meta(root_cache, key)
        if _cached_tree_valid(target_dir, meta, core_root=core, expected_sha256=expected_sha256):
            assert meta is not None
            source = recipe_source.RecipeSource(
                core_root=core,
                recipes_root=target_dir,
                mode=mode,
                repo=repo_url,
                ref=ref,
                revision=meta.get("revision") or revision,
            )
            return FetchResult(
                source=source,
                cache_key=key,
                repo=repo_url,
                ref=ref,
                ref_kind=ref_kind,
                revision=meta.get("revision") or revision,
                tarball_url=meta.get("tarball_url") or tarball_url,
                tarball_sha256=meta["tarball_sha256"],
                cached=True,
                verified_sha256=bool(expected_sha256),
            )

    root_cache.mkdir(parents=True, exist_ok=True, mode=0o755)
    lock_file = root_cache / f".{key}.lock"
    with process_lock.hold(lock_file, wait=True, owner={"pid": os.getpid(), "key": key}):
        if not force and ref_kind != "branch":
            meta = _read_cache_meta(root_cache, key)
            if _cached_tree_valid(target_dir, meta, core_root=core, expected_sha256=expected_sha256):
                assert meta is not None
                source = recipe_source.RecipeSource(
                    core_root=core,
                    recipes_root=target_dir,
                    mode=mode,
                    repo=repo_url,
                    ref=ref,
                    revision=meta.get("revision") or revision,
                )
                return FetchResult(
                    source=source,
                    cache_key=key,
                    repo=repo_url,
                    ref=ref,
                    ref_kind=ref_kind,
                    revision=meta.get("revision") or revision,
                    tarball_url=meta.get("tarball_url") or tarball_url,
                    tarball_sha256=meta["tarball_sha256"],
                    cached=True,
                    verified_sha256=bool(expected_sha256),
                )

        raw = download_bytes(tarball_url, max_bytes=max_bytes, timeout=timeout, opener=opener)
        actual_sha = extract_tarball_safe(
            raw,
            target_dir,
            expected_sha256=expected_sha256,
            core_root=core,
            max_total_bytes=max_extract_bytes,
        )
        meta_record = {
            "key": key,
            "repo": repo_url,
            "ref": ref,
            "ref_kind": ref_kind,
            "revision": revision,
            "tarball_url": tarball_url,
            "tarball_sha256": actual_sha,
            "verified_sha256": bool(expected_sha256),
        }
        _write_cache_meta(root_cache, key, meta_record)

    source = recipe_source.RecipeSource(
        core_root=core,
        recipes_root=target_dir,
        mode=mode,
        repo=repo_url,
        ref=ref,
        revision=revision,
    )
    return FetchResult(
        source=source,
        cache_key=key,
        repo=repo_url,
        ref=ref,
        ref_kind=ref_kind,
        revision=revision,
        tarball_url=tarball_url,
        tarball_sha256=actual_sha,
        cached=False,
        verified_sha256=bool(expected_sha256),
    )


def list_cached(
    cache_dir: str | Path | None = None,
    *,
    core_root: str | Path | None = None,
    env: dict[str, str] | os._Environ[str] | None = None,
) -> list[dict[str, Any]]:
    """List verified recipe cache entries under ``cache_root``."""
    root_cache = cache_root(cache_dir, env=env)
    core = Path(core_root).resolve() if core_root is not None else recipe_source.CORE_ROOT
    if not root_cache.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for meta_file in sorted(root_cache.glob("*.meta.json")):
        key = meta_file.name.removesuffix(".meta.json")
        meta = _read_cache_meta(root_cache, key)
        if meta is None:
            continue
        target_dir = root_cache / key
        valid = _cached_tree_valid(target_dir, meta, core_root=core)
        entries.append({
            "key": key,
            "path": str(target_dir),
            "repo": meta.get("repo"),
            "ref": meta.get("ref"),
            "ref_kind": meta.get("ref_kind"),
            "revision": meta.get("revision"),
            "tarball_sha256": meta.get("tarball_sha256"),
            "verified_sha256": bool(meta.get("verified_sha256")),
            "valid": valid,
        })
    return entries


def is_pin_cached(
    pin: dict[str, Any],
    *,
    core_root: str | Path | None = None,
    cache_dir: str | Path | None = None,
    env: dict[str, str] | os._Environ[str] | None = None,
) -> bool:
    """Return True if the populated ``pin`` already exists and validates in the local cache."""
    if not is_pin_populated(pin):
        return False
    core = Path(core_root).resolve() if core_root is not None else recipe_source.CORE_ROOT
    root_cache = cache_root(cache_dir, env=env)
    ref = pin["tag"] or pin["commit"]
    assert ref is not None
    key = _cache_key(
        pin["repository"],
        ref,
        "pin",
        expected_sha256=pin["tarball_sha256"],
        revision=pin["commit"],
    )
    meta = _read_cache_meta(root_cache, key)
    return _cached_tree_valid(root_cache / key, meta, core_root=core, expected_sha256=pin["tarball_sha256"])


def bundle(
    source: recipe_source.RecipeSource | str | Path,
    output_path: str | Path,
    *,
    core_root: str | Path | None = None,
    include_sha256_file: bool = True,
) -> dict[str, Any]:
    """Export ``source`` as a deterministic, reproducible airgap ``.tar.gz`` + ``.sha256``.

    Excludes ``.git/``, ``__pycache__/``, ``performance/``, bytecode files, and
    any output file colliding with ``output_path``. Refuses symlinks inside the
    exported tree so airgap bundles always pass safe extraction.
    """
    resolved_source = (
        source
        if isinstance(source, recipe_source.RecipeSource)
        else recipe_source.resolve(source, core_root=core_root)
    )
    resolved_source.manifest(required=True)
    root = resolved_source.recipes_root.resolve()
    output = Path(output_path).expanduser().resolve()
    sha_path = Path(f"{output}.sha256")
    skip_outputs = {output, sha_path}

    files: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        current_dir = Path(dirpath)
        rel_dir = current_dir.relative_to(root)
        kept_dirs: list[str] = []
        for name in sorted(dirnames):
            if name in BUNDLE_EXCLUDE_DIRS:
                continue
            if rel_dir == Path(".") and name in BUNDLE_EXCLUDE_TOP_DIRS:
                continue
            candidate = current_dir / name
            if candidate.is_symlink():
                rel_sym = candidate.relative_to(root).as_posix()
                raise ValueError(f"Refusing symlink in recipe bundle: {rel_sym}")
            kept_dirs.append(name)
        dirnames[:] = kept_dirs

        for name in sorted(filenames):
            if any(name.endswith(suffix) for suffix in BUNDLE_EXCLUDE_SUFFIXES):
                continue
            file_path = current_dir / name
            if file_path.resolve() in skip_outputs:
                continue
            if file_path.is_symlink():
                rel_sym = file_path.relative_to(root).as_posix()
                raise ValueError(f"Refusing symlink in recipe bundle: {rel_sym}")
            if not file_path.is_file():
                continue
            rel_posix = file_path.relative_to(root).as_posix()
            files.append((rel_posix, file_path))

    files.sort(key=lambda item: item[0])
    _require(
        any(rel == recipe_source.MANIFEST_NAME for rel, _ in files),
        f"Recipe bundle source is missing {recipe_source.MANIFEST_NAME}",
    )

    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, compresslevel=6, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as archive:
            for rel_posix, file_path in files:
                data = file_path.read_bytes()
                info = tarfile.TarInfo(name=rel_posix)
                info.size = len(data)
                info.mtime = 0
                info.mode = 0o644
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                archive.addfile(info, io.BytesIO(data))

    raw = buffer.getvalue()
    digest = hashlib.sha256(raw).hexdigest()
    atomic_io.atomic_write_bytes(output, raw, mode=0o644, dir_mode=0o755)

    sha_file_str: str | None = None
    if include_sha256_file:
        atomic_io.atomic_write_text(
            sha_path,
            f"{digest}  {output.name}\n",
            mode=0o644,
            dir_mode=0o755,
        )
        sha_file_str = str(sha_path)

    return {
        "schema": BUNDLE_SCHEMA,
        "recipes_root": str(root),
        "mode": resolved_source.mode,
        "output": str(output),
        "sha256_file": sha_file_str,
        "sha256": digest,
        "bytes": len(raw),
        "files": len(files),
    }
