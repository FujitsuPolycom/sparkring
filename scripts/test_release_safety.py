"""Credential scanning retains strings while accepting numeric token scores."""
import json

from check_release_safety import findings

SCORE = -12.345678901234567

def panel(top):
    return dict(model='fixture', label='fixture', k=2, panel='fixture.json', n_records=1,
                wall_s=1, records=[dict(w=0, p=0, top=top, argmax='token')])


def test_numeric_token_score_is_not_a_credential():
    text = json.dumps(panel({"Bearer": SCORE, "bearer": SCORE - 5}))
    assert list(findings(text)) == []


def test_credential_strings_and_integers_remain_flagged():
    for value in ("-12.345678901234567", "fixtureCredentialValue", 1234567890123456):
        assert (1, "credential-assignment") in findings(json.dumps({"api_key": value}))


def test_numeric_prefix_does_not_hide_a_credential():
    value = "-12.345678901234suffix"
    assert (1, "credential-assignment") in findings('bearer=' + value)
    assert (1, "credential-assignment") in findings('{"Bearer": ' + value + '}')


def test_other_findings_on_same_line_are_retained():
    value = "fixtureCredentialValue"
    fixture = panel({"Bearer": SCORE})
    fixture['secret'] = value
    text = json.dumps(fixture)
    assert (1, "credential-assignment") in findings(text)


def test_non_panel_numbers_and_malformed_assignments_remain_flagged():
    value = '-12.345678901234'
    for text in ('password: ' + value + ',', json.dumps({'Bearer': float(value)}),
                 json.dumps({'prose': 'password: ' + value + ','})):
        assert (1, 'credential-assignment') in findings(text)


def test_panel_string_scores_and_duplicate_keys_remain_flagged():
    value = 'fixtureCredentialValue'
    assert (1, 'credential-assignment') in findings(json.dumps(panel({'Bearer': value})))
    raw = json.dumps(panel({'Bearer': SCORE}))
    duplicate = raw[:-1] + ', "secret": ' + json.dumps(value) + ', "secret": 0}'
    assert (1, 'credential-assignment') in findings(duplicate)


def test_panel_normalization_preserves_other_numeric_assignments():
    raw = json.dumps(panel({'Bearer': SCORE}))
    value = '-0.000000000001'
    outside = raw[:-1] + ', "password": ' + value + '}'
    inside = raw.replace('"top": {', '"top": {"secret": ' + value + ', ')
    for text in (outside, inside):
        assert (1, 'credential-assignment') in findings(text)


def test_local_windows_user_paths_are_findings():
    # Assembled from pieces so that this file holds no such path.
    drive, users = "C:", "Users"
    for text in (drive + "\\" + users + "\\someone\\work", json.dumps({"lead": drive + "\\" + users + "\\someone"}),
                 drive + "/" + users + "/someone", "/mnt/c/" + users + "/someone", "Local " + "AppData" + "\\Temp"):
        assert (1, "local-user-path") in findings(text), text
    for text in ("C: drive", "the Users guide", "AppData is a directory name", "/mnt/data/users"):
        assert (1, "local-user-path") not in findings(text), text


def test_site_values_from_an_untracked_file_are_findings(tmp_path):
    from check_release_safety import site_patterns
    assert site_patterns(tmp_path / "absent.txt") == []
    values = tmp_path / "site-values.txt"
    # Synthetic values in the shapes of a site's: a host name and a locally administered MAC address.
    values.write_text("# site\nspark-zz99\n02:00:00:12:34:56  # rank 0, port 0\n00:00:00:00:00:00\n", encoding="utf-8")
    site = site_patterns(values)
    assert len(site) == 2
    for text in ("ssh spark-zz99", "SPARK-ZZ99:", "mac 02:00:00:12:34:56", "02-00-00-12-34-56",
                 "fe80::ff:fe12:3456%enp1s0f0np0"):
        assert (1, "site-value") in findings(text, site), text
    for text in ("spark-zz990", "my-spark-zz99-copy", "02:00:00:12:34:57", "fe80::ff:fe12:3457"):
        assert (1, "site-value") not in findings(text, site), text
    assert list(findings("ssh spark-zz99")) == []


def test_the_site_value_allowlist_names_only_frozen_inputs():
    from check_release_safety import SITE_VALUE_ALLOWED
    from pathlib import Path
    frozen = (Path(__file__).resolve().parents[1] / "runtime/releases/preserved-inputs.json").read_text(encoding="utf-8")
    for path, lines in SITE_VALUE_ALLOWED.items():
        assert f'"{path}"' in frozen and all(isinstance(line, int) and reason for line, reason in lines.items())


def test_bare_private_10_addresses_are_findings():
    # Assembled from pieces so that this test file holds no 10.x.x.x literal.
    ten = "10"
    for text in (
        f"host = {ten}.0.0.5",
        f"server {ten}.42.1.19:8000",
        f'"{ten}.253.255.20"',
    ):
        assert (1, "private-lan-address") in findings(text), text
    # SparkRing's built-in default admin CIDR (10.253.255.0/28) and non-IPv4 tokens are not findings.
    for text in (
        f"default {ten}.253.255.0/29",
        f"admin {ten}.253.255.2",
        f"version 2{ten}.1.2.3",
        f"invalid {ten}.999.1.1",
        f"dotted {ten}.1.2.3.4",
    ):
        assert (1, "private-lan-address") not in findings(text), text
    # Per-file allowlist permits only its exact literals; another 10.x.x.x on the same line still fires.
    allowed = frozenset({f"{ten}.0.0.1"})
    assert list(findings(f"ok {ten}.0.0.1", allowed_private_10=allowed)) == []
    assert (1, "private-lan-address") in findings(f"ok {ten}.0.0.1 bad {ten}.50.0.2", allowed_private_10=allowed)


def test_provider_secret_tokens_are_findings():
    # Assembled from pieces so that this test file holds no token literal.
    hf_tok = "hf" + "_" + "A1b2C3d4E5f6G7h8I9j0K1"
    sk_tok = "sk" + "-" + "proj_0123456789abcdef012345"
    aws_tok = "AK" + "IA" + "IOSFODNN7EXAMPLE"
    for text in (f"export HF_TOKEN={hf_tok}", f'"{sk_tok}"', f"key={aws_tok}"):
        assert (1, "provider-token") in findings(text), text
    # Word prefixes, lowercase AWS prefixes, and short strings are not findings.
    for text in (
        "disk" + "-0123456789abcdef0123456789",
        "ak" + "ia" + "0123456789abcdef",
        "hf" + "_short",
        "sk" + "-short",
    ):
        assert (1, "provider-token") not in findings(text), text


def test_gz_and_tar_gz_archives_are_scanned_with_bomb_bounds(tmp_path, monkeypatch, capsys):
    import gzip
    import io
    import subprocess
    import tarfile
    import check_release_safety as safety

    hf_tok = "hf" + "_" + "Z9y8X7w6V5u4T3s2R1q0P9"
    ten_ip = "10" + ".88.77.66"

    # Plain .gz text member with a secret token is caught without disclosing the token.
    gz_path = tmp_path / "fixture.txt.gz"
    gz_path.write_bytes(gzip.compress(f"line1\ntoken={hf_tok}\n".encode("utf-8")))

    # .tar.gz with a clean text member, a binary member, and a member leaking a 10.x.x.x IP.
    tgz_path = tmp_path / "bundle.tar.gz"
    with tarfile.open(tgz_path, "w:gz") as tf:
        for name, raw in (
            ("clean.txt", b"nothing sensitive here\n"),
            ("blob.bin", b"\x00\x01\x02" + ten_ip.encode("utf-8")),
            ("nested/conf.txt", f"endpoint={ten_ip}\n".encode("utf-8")),
        ):
            info = tarfile.TarInfo(name=name)
            info.size = len(raw)
            tf.addfile(info, io.BytesIO(raw))

    tracked = b"fixture.txt.gz\0bundle.tar.gz\0"
    monkeypatch.setattr(
        safety.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, tracked, b""),
    )
    assert safety.main(tmp_path) == 1
    out = capsys.readouterr().out
    assert hf_tok not in out and ten_ip not in out
    records = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
    assert {"path": "fixture.txt.gz", "line": 2, "rule": "provider-token"} in records
    assert {"path": "bundle.tar.gz!nested/conf.txt", "line": 1, "rule": "private-lan-address"} in records
    assert all("blob.bin" not in r["path"] for r in records)

    # Bounded decompression refuses oversized payloads fail-closed.
    bomb = gzip.compress(b"A" * 4096)
    try:
        list(safety.iter_text_members("bomb.txt.gz", bomb, member_limit=1024))
    except safety.ArchiveLimitError:
        pass
    else:
        raise AssertionError("Expected ArchiveLimitError for oversized gzip member")

    # Corrupt .gz fails closed with exit status 2.
    (tmp_path / "corrupt.gz").write_bytes(b"not-a-valid-gzip-stream")
    monkeypatch.setattr(
        safety.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, b"corrupt.gz\0", b""),
    )
    assert safety.main(tmp_path) == 2


def test_spdx_normalization_avoids_version_false_positives_but_catches_real_leaks():
    ten = "10"
    clean_spdx = json.dumps({
        "spdxVersion": "SPDX-2.3",
        "packages": [{
            "name": "libcurand-13-0",
            "versionInfo": f"{ten}.4.0.35-1",
            "externalRefs": [
                {"referenceLocator": f"pkg:deb/ubuntu/libcurand-13-0@{ten}.4.0.35-1?arch=arm64"},
                {"referenceLocator": "cpe:2.3:a:" + "secret" + ":" + "secret-service:5.1.0:*:*:*:*:rust:*:*"},
            ],
        }],
    })
    assert list(findings(clean_spdx)) == []

    hf_tok = "hf" + "_" + "A1b2C3d4E5f6G7h8I9j0K1"
    leaked_spdx = json.dumps({
        "spdxVersion": "SPDX-2.3",
        "packages": [{"name": "pkg", "downloadLocation": f"https://{hf_tok}@example.invalid"}],
    })
    assert (1, "provider-token") in findings(leaked_spdx)
