"""Scan tracked text and gzip/tar.gz archives for site/credential shapes without printing matched content.

Besides the shapes in RULES, the scan looks for the operator's own site values
when a local, untracked file lists them: one host name or MAC address per line
(``#`` starts a comment), in ``scripts/config/site-values.txt`` or the file
``--site-values`` names. Host names match as whole tokens and MAC addresses
also in their EUI-64 IPv6 link-local form. The values never enter the tree, so
CI, which has no such file, applies only RULES.

    python scripts/check_release_safety.py ROOT [--site-values FILE]
"""
from pathlib import Path
import argparse
import gzip
import io
import ipaddress
import json
import math
import re
import subprocess
import tarfile
import zlib


RULES = {
    "private-lan-address": r"192\.168\.[0-9]{1,3}\.[0-9]{1,3}|(?:^|[^0-9.])172\.(?:1[6-9]|2[0-9]|3[01])\.[0-9]{1,3}\.[0-9]{1,3}",
    "private-ssh-target": r"[A-Za-z0-9_.-]+@(?:192\.168\.|10\.[0-9]|172\.(?:1[6-9]|2[0-9]|3[01])\.)",
    "private-workspace": r"Documents[\\/]sparkring",
    # A local Windows user path: a drive letter or WSL mount followed by Users, or an AppData directory,
    # with any number of separators, so JSON-escaped backslashes match too.
    "local-user-path": r"[A-Za-z]:(?:\\|/)+Users(?:\\|/)|/mnt/[a-z]/Users/|AppData(?:\\|/)",
    "private-key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "ssh-public-key": r"ssh-(?:rsa|ed25519|dss) AAAA",
    "credential-assignment": r"(?:pass(?:word|wd)|secret|api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|bearer)[\"']?\s*[:=]\s*[\"']?[A-Za-z0-9/+_.-]{12,}",
    "provider-token": (
        r"AWS_SECRET_ACCESS_KEY|GITHUB_TOKEN\s*[:=]|xox[baprs]-|gh[pousr]_[A-Za-z0-9]{20,}"
        r"|(?<![A-Za-z0-9_-])(?-i:hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16})(?![A-Za-z0-9_-])"
    ),
}
EXCLUDES = {"scripts/check_release_safety.py"}
# SparkRing's built-in default WireGuard administration subnet (runtime/host/control.py).
ADMIN_DEFAULT_SUBNET = ipaddress.ip_network("10.253.255.0/28")
_OCTET = r"(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"
_PRIVATE_10 = re.compile(rf"(?:^|[^0-9.])(10\.{_OCTET}\.{_OCTET}\.{_OCTET})(?![0-9.])")
# Bounded decompression limits so crafted gzip/tar.gz archives fail closed instead of exhausting memory.
MAX_ARCHIVE_MEMBER_BYTES = 40 * 1024 * 1024
MAX_ARCHIVE_TOTAL_BYTES = 64 * 1024 * 1024
MAX_ARCHIVE_MEMBERS = 2000
# Existing tracked synthetic fixtures, CLI examples and package version labels that hold a 10.x.x.x
# literal. Keyed by path -> exact allowed IP literals so unrelated line edits do not break the scan
# and any newly added 10.x.x.x address in these or other files is still caught.
PRIVATE_10_ALLOWED = {
    "docs/operations/bootstrap.md": frozenset({"10.77.0.0"}),
    "runtime/common/test_serving.py": frozenset({"10.1.2.3"}),
    "runtime/host/test_checkpoint_search.py": frozenset({"10.0.0.5"}),
    "runtime/host/test_control.py": frozenset({"10.0.0.0"}),
    "runtime/host/test_placement.py": frozenset({"10.42.0.1", "10.42.0.3"}),
    "runtime/images/upgrades/checks/image-metadata-labels-a75bd02f.json": frozenset({"10.4.3.29"}),
    "scripts/compose_builder/page.html": frozenset({"10.0.0.10"}),
    "scripts/compose_builder/test_site.py": frozenset({"10.0.0.5"}),
    "scripts/test_deepseek_v4_pair_launcher.py": frozenset({
        "10.0.0.0", "10.42.0.0", "10.42.0.1", "10.42.0.2", "10.42.0.8", "10.42.0.9",
        "10.43.0.0", "10.43.0.1", "10.43.0.4", "10.44.0.1", "10.45.0.1", "10.46.0.1", "10.99.0.0",
    }),
    "scripts/test_preflight.py": frozenset({"10.9.9.9"}),
    "scripts/test_qwen38_launcher_preflight.py": frozenset({"10.42.1.1", "10.42.2.1"}),
    "scripts/test_ring_doctor.py": frozenset({
        "10.0.0.0", "10.0.1.0", "10.0.1.1", "10.0.1.10", "10.0.1.11", "10.0.1.2", "10.0.1.20",
        "10.0.2.0", "10.0.2.1", "10.0.2.10", "10.0.2.11", "10.0.2.2", "10.0.3.0", "10.0.3.1",
        "10.0.3.11", "10.0.3.12", "10.0.3.2", "10.0.4.0", "10.0.4.1", "10.0.4.10", "10.0.4.12",
        "10.0.4.13", "10.0.4.2", "10.99.0.1",
    }),
    "scripts/test_sparkring_cluster.py": frozenset({"10.99.0.0"}),
    "scripts/test_sparkring_site.py": frozenset({"10.0.0.1", "10.1.2.3"}),
    "spark_transport/sircl/tests/test_fabric_ops.py": frozenset({"10.9.9.9"}),
    "spark_transport/tests/test_nccl_probe_validation.py": frozenset({"10.0.0.1"}),
}
_SPDX_NUMERIC_VERSION = re.compile(r"^\d+(?:\.\d+)+(?:[-+~][A-Za-z0-9.+~:%-]+)?$")
_SPDX_CPE = re.compile(r"^cpe:2\.3:[aho]:[A-Za-z0-9._-]+:[A-Za-z0-9._-]+:[A-Za-z0-9._:*~+-]+$")
_SPDX_PURL = re.compile(r"^pkg:[a-z0-9+.-]+/[^@\s]+@[0-9][A-Za-z0-9._:%+~-]*(\?[^\s]*)?$")
# The untracked file of site values (.gitignore lists it).
SITE_VALUES = Path("scripts/config/site-values.txt")
# Lines that keep a site value on purpose: path -> {line: reason}. A file listed here is bound by SHA-256
# elsewhere, so editing it would change a frozen input.
SITE_VALUE_ALLOWED = {
    "performance/records/transport/eager-width-validation-20260817.md": {
        182: "frozen preserved input (runtime/releases/preserved-inputs.json)"},
}
_MAC = re.compile(r"[0-9a-f]{2}(?::[0-9a-f]{2}){5}")


class ArchiveLimitError(ValueError):
    """Raised when a compressed archive exceeds bounded decompression limits."""


def site_patterns(path):
    """One compiled pattern per value of the site-value file at ``path``; none when the file is absent.

    A MAC address also yields its EUI-64 interface identifier as an IPv6 link-local address prints it
    (``fe80::4ebb:47ff:fe2c:931e`` for ``4c:bb:47:2c:93:1e``)."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    patterns = []
    for line in lines:
        value = line.split("#", 1)[0].strip().lower()
        if not value:
            continue
        if _MAC.fullmatch(value):
            octets = [int(part, 16) for part in value.split(":")]
            if not any(octets):
                continue
            octets[0] ^= 0x02
            interface = bytes(octets[:3] + [0xFF, 0xFE] + octets[3:])
            eui = str(ipaddress.IPv6Address(bytes((0xFE, 0x80)) + bytes(6) + interface)).removeprefix("fe80::")
            patterns.append(re.compile(re.escape(value) + "|" + re.escape(value.replace(":", "-")) + "|"
                                       + re.escape(eui) + r"(?![0-9a-f])", re.I))
        else:
            patterns.append(re.compile(r"(?<![\w.-])" + re.escape(value) + r"(?![\w-])", re.I))
    return patterns


def credential_scan_text(text):
    """Normalize numeric Bearer token scores in single-line panel captures only.

    Original bytes remain the input for every other rule. Requiring one line
    preserves diagnostic line numbers; ambiguous or malformed JSON stays raw.
    """
    if len(text.splitlines()) != 1 or not text.lstrip().startswith('{'):
        return text

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('duplicate JSON member')
            result[key] = value
        return result

    class JsonNumber(str):
        """Retain numeric spelling so unrelated assignments cannot shrink."""

    try:
        panel = json.loads(text, object_pairs_hook=unique, parse_float=JsonNumber)
        if not isinstance(panel, dict) or not {'model', 'label', 'k', 'panel', 'n_records', 'wall_s', 'records'} <= panel.keys():
            return text
        rows = panel['records']
        if not isinstance(rows, list) or panel['n_records'] != len(rows):
            return text
        for row in rows:
            if not isinstance(row, dict) or not {'w', 'p', 'top', 'argmax'} <= row.keys():
                return text
            top = row['top']
            if not isinstance(top, dict) or not all(
                type(value) in (int, JsonNumber) and math.isfinite(float(value)) and float(value) <= 0
                for value in top.values()
            ):
                return text
        for row in rows:
            for token, score in row['top'].items():
                if token.strip().lower() == 'bearer' and type(score) is JsonNumber:
                    row['top'][token] = 0
        # Unrelated fractional numbers serialize as strings with their exact
        # lexemes. This keeps credential-shaped values visible to the scanner.
        return json.dumps(panel, ensure_ascii=False)
    except (ValueError, TypeError, OverflowError):
        return text


def spdx_scan_text(text):
    """Strip numeric version/CPE/PURL metadata in single-line SPDX JSON documents only.

    Leaves all other fields (names, descriptions, URLs, suppliers, tokens, IPs) untouched
    so real credentials or addresses inside an SBOM still trigger findings.
    """
    if len(text.splitlines()) != 1 or not text.lstrip().startswith("{"):
        return text
    if '"spdxVersion"' not in text:
        return text
    try:
        document = json.loads(text)
    except (ValueError, TypeError):
        return text
    if (not isinstance(document, dict)
            or not isinstance(document.get("spdxVersion"), str)
            or not document["spdxVersion"].startswith("SPDX-")
            or not isinstance(document.get("packages"), list)):
        return text
    for package in document["packages"]:
        if not isinstance(package, dict):
            continue
        version = package.get("versionInfo")
        if isinstance(version, str) and _SPDX_NUMERIC_VERSION.fullmatch(version):
            package["versionInfo"] = ""
        refs = package.get("externalRefs")
        if not isinstance(refs, list):
            continue
        for ref in refs:
            if not isinstance(ref, dict):
                continue
            locator = ref.get("referenceLocator")
            if not isinstance(locator, str):
                continue
            if _SPDX_CPE.fullmatch(locator):
                ref["referenceLocator"] = ""
            elif _SPDX_PURL.fullmatch(locator):
                # Keep the package name scannable while removing the @version suffix.
                ref["referenceLocator"] = locator.split("@", 1)[0]
    return json.dumps(document, ensure_ascii=False)


def _has_disallowed_private_10(line, allowed_private_10=()):
    """Whether ``line`` contains a bare 10.0.0.0/8 IPv4 address outside built-in and file allowlists."""
    for match in _PRIVATE_10.finditer(line):
        ip = match.group(1)
        if ip in allowed_private_10:
            continue
        if ipaddress.ip_address(ip) in ADMIN_DEFAULT_SUBNET:
            continue
        return True
    return False


def findings(text, site=(), *, allowed_private_10=()):
    spdx_text = spdx_scan_text(text)
    if spdx_text != text:
        text = spdx_text
    credential_text = credential_scan_text(text)
    for number, line in enumerate(text.splitlines(), 1):
        for name, pattern in RULES.items():
            scanned = credential_text if name == "credential-assignment" and credential_text != text else line
            if re.search(pattern, scanned, re.I):
                yield number, name
            elif name == "private-lan-address" and _has_disallowed_private_10(line, allowed_private_10):
                yield number, name
        if any(pattern.search(line) for pattern in site):
            yield number, "site-value"


def _read_bounded(stream, limit, label):
    data = stream.read(limit + 1)
    if len(data) > limit:
        raise ArchiveLimitError(f"{label} exceeds decompressed limit of {limit} bytes")
    return data


def iter_text_members(relative, data, *, member_limit=MAX_ARCHIVE_MEMBER_BYTES,
                      total_limit=MAX_ARCHIVE_TOTAL_BYTES, max_members=MAX_ARCHIVE_MEMBERS):
    """Yield ``(label, text)`` pairs for a plain text file or text members inside ``.gz``/``.tar.gz``.

    Binary non-archive files and binary tar members (containing NUL bytes) are skipped.
    Decompression is strictly bounded against gzip/tar bombs via ``ArchiveLimitError``.
    """
    lower = relative.lower()
    if lower.endswith((".tar.gz", ".tgz")):
        total = 0
        count = 0
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            for member in archive.getmembers():
                if not member.isfile():
                    continue
                count += 1
                if count > max_members:
                    raise ArchiveLimitError(f"{relative} exceeds maximum member count {max_members}")
                remaining = total_limit - total
                cap = min(member_limit, remaining)
                extracted = archive.extractfile(member)
                if extracted is None:
                    continue
                with extracted:
                    raw = _read_bounded(extracted, cap, f"{relative}!{member.name}")
                total += len(raw)
                if b"\0" in raw:
                    continue
                yield f"{relative}!{member.name}", raw.decode("utf-8", errors="replace")
        return
    if lower.endswith(".gz"):
        with gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb") as stream:
            raw = _read_bounded(stream, member_limit, relative)
        if b"\0" in raw:
            return
        yield relative, raw.decode("utf-8", errors="replace")
        return
    if b"\0" in data:
        return
    yield relative, data.decode("utf-8", errors="replace")


def main(root, site_values=None):
    site = site_patterns(site_values if site_values is not None else root / SITE_VALUES)
    try:
        paths = subprocess.run(
            ["git", "ls-files", "-z"], cwd=root, check=True,
            capture_output=True,
        ).stdout.decode("utf-8", "surrogateescape").split("\0")
        count = 0
        for relative in filter(None, paths):
            if relative in EXCLUDES:
                continue
            data = (root / relative).read_bytes()
            allowed_site = SITE_VALUE_ALLOWED.get(relative, {})
            allowed_10 = PRIVATE_10_ALLOWED.get(relative, ())
            try:
                members = list(iter_text_members(relative, data))
            except ArchiveLimitError:
                print(json.dumps({"path": relative, "line": 0, "rule": "archive-limit-exceeded"}))
                count += 1
                continue
            for label, text in members:
                for line, rule in findings(text, site, allowed_private_10=allowed_10):
                    if rule == "site-value" and line in allowed_site:
                        continue
                    # JSON escapes control characters in paths, preventing log injection.
                    print(json.dumps({"path": label, "line": line, "rule": rule}))
                    count += 1
        print(f"Release-safety findings: {count}; matched content is withheld. Site values: {len(site)}.")
        return int(count > 0)
    except (OSError, EOFError, zlib.error, tarfile.TarError, subprocess.SubprocessError):
        # Exception strings can contain command output or sensitive paths.
        print("Release-safety scan failed; tracked content could not be fully inspected.")
        return 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("--site-values", type=Path, help="the untracked file of site host names and MAC addresses")
    options = parser.parse_args()
    raise SystemExit(main(options.root.resolve(), options.site_values))
