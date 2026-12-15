"""Pin manifest generation against a fake Hub, and the committed manifests.

No test contacts the network: the Hub is a local fake, and the HTTP client is
checked against a patched ``urlopen``.
"""
import copy
import hashlib
import io
import json

import pytest

from runtime.common import installer, profiles, setup
from scripts import pin_checkpoint

REPOSITORY = "example-owner/Example-Model"
REVISION = "0123456789abcdef0123456789abcdef01234567"
WEIGHTS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
COMMITTED = {
    ("local-inference-lab/Qwen3.8-Flash-Next-NVFP4", "60215d26cf5e42c2db6128774032d57fc62678da"):
        ["qwen38-flash-next-qad-tp4", "qwen38-flash-next-qad-tp8",
         "qwen38-flash-next-step5500-sparkcache-tp4", "qwen38-flash-next-tp2"],
    ("local-inference-lab/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD", "dc5b8ab2fa14bc4fecd6886273b7ebc6095662e2"):
        ["qwen38-flash-next-csf-sparkcache-tp2"],
    ("local-inference-lab/GLM-5.3-Flash-NVFP4-Spark", "a608241037e4c2565356bff7ca293f2133888f88"):
        ["glm53-flash-nvfp4-spark-tp2", "glm53-flash-nvfp4-spark-tp4"],
    ("local-inference-lab/GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD", "dec48abd33efa73c3bb7c95b74eee10cad34f9be"):
        ["glm53-flash-csf-tp8", "glm53-flash-nvfp4-spark-tp2-dcp2", "glm53-flash-nvfp4-sparkcache-crc32-tp2",
         "glm53-flash-nvfp4-sparkcache-crc32-tp4", "glm53-flash-nvfp4-sparkcache-tp2",
         "glm53-flash-nvfp4-sparkcache-tp4"],
    ("local-inference-lab/GLM-5.3-NVFP4", "b472e4ee53f6a9862da5486c56c6ca21be3dab70"):
        ["glm53-nvfp4-tp8", "glm53-nvfp4-tp8-dcp1"],
    ("local-inference-lab/GLM-5.3-NVFP4-CSF", "a4d406932f2db96db8e852867c7939f448e0cd6f"):
        ["glm53-nvfp4-csf-tp6", "glm53-nvfp4-csf-tp8"],
    ("XiaomiMiMo/MiMo-V2.6-Flash-MOPD", "2479e2d0029eca9a34cc7e7f55a121925f81908e"):
        ["mimo-v26-flash-mopd-tp2", "mimo-v26-flash-mopd-tp4"],
    ("deepseek-ai/DeepSeek-V4.1-Flash", "dba1be0a40aa45a94ad051997016db3960a90277"):
        ["deepseek-v41-flash-sparkcache-tp4", "deepseek-v41-flash-tp4", "deepseek-v41-flash-tp8"],
    ("ukisai/Swift-1.5-Qwen3.8-Flash-Next-NVFP4", "3ff0520224f264a2d0ac4ab56ece8f2f13aadb38"):
        ["swift15-qwen38-flash-next-tp2", "swift15-qwen38-flash-next-tp4"],
}
# Revisions pinned only by profiles outside the installer: the Qwen SparkCache
# profiles run the step-4000 checkpoint and keep their own SHA256SUMS.
RETAINED = {
    ("local-inference-lab/Qwen3.8-Flash-Next-NVFP4", "629bc3218833a38b475b719f34aa571666f4a03e"):
        ["qwen38-flash-next-qad-tp4-sparkcache", "qwen38-flash-next-tp2-sparkcache"],
}
# Checkpoints an installer profile lists besides its default, as (profile, name).
LISTED = {
    ("local-inference-lab/Qwen3.8-Flash-Next-NVFP4", "629bc3218833a38b475b719f34aa571666f4a03e"):
        [("qwen38-flash-next-qad-tp4", "qad-step-4000"), ("qwen38-flash-next-tp2", "qad-step-4000")],
    ("local-inference-lab/GLM-5.3-Flash-NVFP4", "175ae8ce3b5af842b0d0140dbeb43e9cfc557c49"):
        [("glm53-flash-nvfp4-spark-tp2", "nvfp4-qad"), ("glm53-flash-nvfp4-spark-tp4", "nvfp4-qad")],
    ("nvidia/GLM-5.3-Flash-NVFP4", "da920bb0b9f4a06727223a349e55468e38352348"):
        [("glm53-flash-nvfp4-spark-tp4", "nvidia-nvfp4")],
    ("local-inference-lab/GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD", "dec48abd33efa73c3bb7c95b74eee10cad34f9be"):
        [("glm53-flash-nvfp4-spark-tp2", "csf"), ("glm53-flash-nvfp4-spark-tp4", "csf")],
    ("JMNI-Labs/Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid", "87c8f2fb738b597de99bf9a885130f4a18a94f3d"):
        [("qwen38-flash-next-qad-tp4", "jmni-qad5500-hybrid"), ("qwen38-flash-next-tp2", "jmni-qad5500-hybrid")],
    ("local-inference-lab/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD", "dc5b8ab2fa14bc4fecd6886273b7ebc6095662e2"):
        [("qwen38-flash-next-tp2", "csf")],
    ("deepseek-ai/DeepSeek-V4.1-Flash-1017", "1bae0e1088993b9b82de08f59de5be5a34e42170"):
        [("deepseek-v41-flash-sparkcache-tp4", "1017"), ("deepseek-v41-flash-tp4", "1017")],
    ("deepseek-ai/DeepSeek-V4.1-Flash-1214", "8108c1f477ea07125394e8be834696f6f9b13cfe"):
        [("deepseek-v41-flash-tp4", "1214")],
}
# Derived checkpoints, a profile's default among them: their manifests (runtime/common/derived_checkpoint.py,
# checked by runtime/common/test_derived_checkpoint.py and runtime/common/test_csf_serving.py) follow the same
# path rule but are not Hub pin manifests.
DERIVED = {
    ("sparkring-derived/Qwen3.8-Flash-Next-NVFP4-QAD5500-MXFP8-Attention", "648b194a96e5f130ab62702113242d8e1ddd6e76"):
        [("qwen38-flash-next-qad-tp4", "qad-step5500-mxfp8-attention"),
         ("qwen38-flash-next-tp2", "qad-step5500-mxfp8-attention")],
    ("sparkring-derived/GLM-5.3-NVFP4-CSF-Serving", "bbd8f71def6bde14a201887796692cb1cc4828a8"):
        [("glm53-nvfp4-csf-tp6", "csf-serving"), ("glm53-nvfp4-csf-tp8", "csf-serving")],
}


class FakeHub:
    """A revision whose small files are served and whose LFS bodies only define hashes.

    ``served`` replaces the bytes returned for a name, to model a Hub or network
    fault. Downloading a weight file fails the test.
    """

    def __init__(self, small, lfs, *, commit=REVISION, served=None, listing=None):
        self.small, self.lfs, self.commit_id = small, lfs, commit
        self.served, self.listing = served or {}, listing
        self.downloads = []

    def commit(self, repository, revision):
        return self.commit_id

    def tree(self, repository, revision):
        if self.listing is not None:
            return self.listing
        items = [{"type": "directory", "path": "extra", "oid": "d" * 40, "size": 0}]
        for name, data in self.small.items():
            items.append({"type": "file", "path": name, "size": len(data), "oid": pin_checkpoint.git_blob_id(data)})
        for name, data in self.lfs.items():
            digest = hashlib.sha256(data).hexdigest()
            pointer = pin_checkpoint.LFS_POINTER.format(oid=digest, size=len(data)).encode()
            items.append({"type": "file", "path": name, "size": len(data), "oid": pin_checkpoint.git_blob_id(pointer),
                          "lfs": {"oid": digest, "size": len(data), "pointerSize": len(pointer)}, "xetHash": "e" * 64})
        return items

    def download(self, repository, revision, name, size):
        assert name not in WEIGHTS, "the generator must never download a weight file"
        self.downloads.append(name)
        data = self.served.get(name, self.small.get(name, self.lfs.get(name)))
        return data[:size + 1]


def revision_files():
    index = json.dumps({"metadata": {"total_size": 7},
                        "weight_map": {"a.weight": WEIGHTS[1], "b.weight": WEIGHTS[0], "c.weight": WEIGHTS[1]}}).encode()
    small = {"config.json": b'{"model_type": "example"}\n', "tokenizer_config.json": b"{}\n",
             "README.md": b"# Example\n", ".gitattributes": b"*.safetensors filter=lfs\n",
             "extra/chat_template.jinja": b"{{ messages }}\n"}
    lfs = {"model.safetensors.index.json": index, WEIGHTS[0]: b"weights-one", WEIGHTS[1]: b"weights-two",
           "tokenizer.json": b'{"version": "1.0"}'}
    return small, lfs


def test_generator_checks_git_blob_ids_of_downloaded_small_files():
    small, lfs = revision_files()
    hub = FakeHub(small, lfs)
    pins = pin_checkpoint.manifest(hub, REPOSITORY, REVISION)
    assert set(pins) == {"schema", "repository", "revision", "index", "weights", "optional", "files"}
    assert (pins["schema"], pins["index"], pins["weights"]) == (pin_checkpoint.SCHEMA, "model.safetensors.index.json", list(WEIGHTS))
    for name, data in small.items():
        assert pins["files"][name] == {"size": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                                       "git_blob": pin_checkpoint.git_blob_id(data)}
    for name, data in lfs.items():
        entry = pins["files"][name]
        assert (entry["sha256"], entry["size"], entry["lfs"], entry["xet_hash"]) == (hashlib.sha256(data).hexdigest(), len(data), True, "e" * 64)
    # Small files and the index are downloaded; LFS weights and tokenizer never are.
    assert sorted(hub.downloads) == sorted([*small, "model.safetensors.index.json"])
    assert "extra" not in pins["files"]

    faults = {
        "same length, other bytes": {"served": {"config.json": b'{"model_type": "exampl3"}\n'}},
        "longer body": {"served": {"config.json": small["config.json"] + b" "}},
        "shorter body": {"served": {"tokenizer_config.json": b"{}"}},
        "index body differs from its LFS SHA-256": {"served": {"model.safetensors.index.json": lfs["model.safetensors.index.json"].replace(b"a.weight", b"z.weight")}},
        "revision resolves elsewhere": {"commit": "f" * 40},
    }
    for label, fault in faults.items():
        with pytest.raises(ValueError):
            pin_checkpoint.manifest(FakeHub(small, lfs, **fault), REPOSITORY, REVISION)
    with pytest.raises(ValueError, match="Git blob id"):
        pin_checkpoint.manifest(FakeHub(small, lfs, served={"config.json": b'{"model_type": "exampl3"}\n'}), REPOSITORY, REVISION)

    listing = FakeHub(small, lfs).tree(REPOSITORY, REVISION)
    pointer = next(item for item in listing if item["path"] == WEIGHTS[0])
    for label, change in {
        "LFS blob id is not the pointer of its SHA-256": lambda items, item: item.update(oid="0" * 40),
        "LFS size disagrees": lambda items, item: item["lfs"].update(size=item["size"] + 1),
        "zero-byte file": lambda items, item: items.append({"type": "file", "path": "empty.txt", "size": 0, "oid": pin_checkpoint.git_blob_id(b"")}),
        "unsafe name": lambda items, item: items.append({**copy.deepcopy(item), "path": "../escape.safetensors"}),
        "cache name": lambda items, item: items.append({**copy.deepcopy(item), "path": ".cache/huggingface/x"}),
        "listed twice": lambda items, item: items.append(copy.deepcopy(item)),
        "weight map names an unlisted file": lambda items, item: items.remove(item),
    }.items():
        items = copy.deepcopy(listing)
        change(items, next(entry for entry in items if entry["path"] == pointer["path"]))
        with pytest.raises(ValueError):
            pin_checkpoint.manifest(FakeHub(small, lfs, listing=items), REPOSITORY, REVISION)

    for repository, revision in ((REPOSITORY, "main"), (REPOSITORY, REVISION[:12]), ("example-owner/../x", REVISION),
                                 ("owner--x/model", REVISION), ("no-owner", REVISION)):
        with pytest.raises(ValueError):
            pin_checkpoint.manifest(FakeHub(small, lfs), repository, revision)


def container_files(shards=("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"), schema=None):
    """An NVFP4-CSF container: metadata/ with the index, tensors/ with the shards, manifest.json at the root."""
    index = json.dumps({"weight_map": {"a.weight": WEIGHTS[0], "b.weight": WEIGHTS[1]}}).encode()
    layout = json.dumps({"schema": schema or pin_checkpoint.CONTAINER_SCHEMA,
                         "shards": [{"file": name} for name in shards]}).encode()
    small = {"config.json": b'{"model_type": "example"}\n', "metadata/config.json": b'{"model_type": "example"}\n',
             "manifest.json": layout, "README.md": b"# Example\n"}
    lfs = {"metadata/model.safetensors.index.json": index, "tensors/" + WEIGHTS[0]: b"weights-one",
           "tensors/" + WEIGHTS[1]: b"weights-two"}
    return small, lfs


def test_a_container_layout_is_pinned_with_its_nested_index_and_shards():
    small, lfs = container_files()
    hub = FakeHub(small, lfs)
    pins = pin_checkpoint.manifest(hub, REPOSITORY, REVISION)
    assert pins["index"] == "metadata/model.safetensors.index.json"
    assert pins["weights"] == ["tensors/" + name for name in WEIGHTS]
    assert {pins["index"], "config.json", *pins["weights"]} <= set(pins["files"]) - set(pins["optional"])
    # The index and manifest.json are read; the shards never are.
    assert sorted(hub.downloads) == sorted([*small, "metadata/model.safetensors.index.json"])
    # The manifest's shards must be exactly the index's weight files, and its schema the container's.
    for change in ({"shards": (WEIGHTS[0],)}, {"schema": "another-layout/1"}):
        small, lfs = container_files(**change)
        with pytest.raises(ValueError, match="manifest.json"):
            pin_checkpoint.manifest(FakeHub(small, lfs), REPOSITORY, REVISION)
    # Without manifest.json the nested index is not a weight index the generator knows.
    small, lfs = container_files()
    del small["manifest.json"]
    with pytest.raises(ValueError, match="has no model.safetensors.index.json"):
        pin_checkpoint.manifest(FakeHub(small, lfs), REPOSITORY, REVISION)


def test_generator_downloads_are_bounded(monkeypatch):
    small, lfs = revision_files()
    # Every small file fits the limit; the index does not and is never requested.
    monkeypatch.setattr(pin_checkpoint, "DOWNLOAD_LIMIT", 64)
    assert max(map(len, small.values())) <= 64 < len(lfs["model.safetensors.index.json"])
    hub = FakeHub(small, lfs)
    with pytest.raises(ValueError, match="download limit"):
        pin_checkpoint.manifest(hub, REPOSITORY, REVISION)
    assert sorted(hub.downloads) == sorted(small)


def test_optional_files_are_only_documentation_and_repository_metadata():
    documentation = [".gitattributes", "README.md", "README", "LICENSE", "LICENSE.txt", "NOTICE", "USAGE.md",
                     "MiMo_V2_6_technical_report.pdf", "assets/architecture.png", "figure.JPG", "docs/README.md",
                     "swift-1.5-flash-next-demo.mp4", "assets/demo.WEBM"]
    served = ["config.json", "generation_config.json", "chat_template.jinja", "tokenizer.json", "tokenizer_config.json",
              "vocab.json", "merges.txt", "preprocessor_config.json", "hf_quant_config.json", "export-manifest.json",
              "configuration_mimo_v2.py", "dflash/mask_embedding.pt", "dflash/model.safetensors.index.json",
              "model.safetensors.index.json", "model-00001-of-00036.safetensors", "audio_tokenizer/model.safetensors",
              "docs/notes.md", "docs/manual.pdf", "license_config.json"]
    assert [name for name in documentation if not pin_checkpoint.optional(name)] == []
    assert [name for name in served if pin_checkpoint.optional(name)] == []

    small, lfs = revision_files()
    pins = pin_checkpoint.manifest(FakeHub(small, lfs), REPOSITORY, REVISION)
    assert pins["optional"] == [".gitattributes", "README.md"]

    for repository, revision in {**COMMITTED, **LISTED}:
        card = {"model_repository": repository, "model_revision": revision}
        pins = json.loads(pin_checkpoint.manifest_path(pin_checkpoint.ROOT, repository, revision).read_text(encoding="utf-8"))
        assert pins["optional"] == sorted(name for name in pins["files"] if pin_checkpoint.optional(name)), card
        required = set(pins["files"]) - set(pins["optional"])
        assert {"config.json", pins["index"], *pins["weights"]} <= required
        assert not [name for name in pins["optional"] if name.endswith((".json", ".jinja", ".py", ".safetensors", ".txt", ".pt"))]


def test_committed_manifests_and_sums_are_generator_output(tmp_path):
    for (repository, revision), profile_ids in {**{key: [] for key in LISTED}, **COMMITTED, **RETAINED}.items():
        path = pin_checkpoint.manifest_path(pin_checkpoint.ROOT, repository, revision)
        text = path.read_bytes().decode("utf-8")
        pins = json.loads(text)
        assert text.replace("\r\n", "\n") == pin_checkpoint.encode(pins)
        assert pin_checkpoint.pinning_profiles(pin_checkpoint.ROOT, repository, revision) == profile_ids
        pin_checkpoint.check_contracts(pin_checkpoint.ROOT, pins, profile_ids)
        for profile_id in profile_ids:
            sums = (pin_checkpoint.ROOT / "profiles" / profile_id / "SHA256SUMS").read_bytes().decode("utf-8")
            assert sums.replace("\r\n", "\n") == pin_checkpoint.checksums(pins)
            assert installer.checkpoint_pins(setup.selection(profile_id)) == pins
        # A listed checkpoint keeps no SHA256SUMS; its selection loads the same manifest.
        for profile_id, name in LISTED.get((repository, revision), []):
            assert installer.checkpoint_pins(setup.selection(profile_id, name)) == pins

    pins = json.loads(pin_checkpoint.manifest_path(pin_checkpoint.ROOT, *next(iter(COMMITTED))).read_text(encoding="utf-8"))
    written = pin_checkpoint.write(tmp_path, pins, ["example-profile"])
    assert [path.relative_to(tmp_path).as_posix() for path in written] == [
        "profiles/checkpoints/local-inference-lab--Qwen3.8-Flash-Next-NVFP4/60215d26cf5e42c2db6128774032d57fc62678da.json",
        "profiles/example-profile/SHA256SUMS"]
    assert all(b"\r" not in path.read_bytes() for path in written)
    assert sorted(p.name for p in written[0].parent.iterdir()) == [written[0].name]
    assert json.loads(written[0].read_text(encoding="utf-8")) == pins

    changed = copy.deepcopy(pins)
    changed["files"]["config.json"]["sha256"] = "b1ecb2697178111fb10b73354a681d10884c19ecd830af1073ea93d2a09a5358"
    with pytest.raises(ValueError, match="config.json"):
        pin_checkpoint.check_contracts(pin_checkpoint.ROOT, changed, ["qwen38-flash-next-tp2"])


class Response(io.BytesIO):
    def __init__(self, body, link=""):
        super().__init__(json.dumps(body).encode() if not isinstance(body, bytes) else body)
        self.headers = {"Link": link} if link else {}


def test_hub_requests_are_anonymous_and_follow_pagination(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_example_value_that_must_not_be_sent")
    base = "https://hub.example"
    pages = {
        f"{base}/api/models/{REPOSITORY}/tree/{REVISION}?recursive=true&expand=true":
            Response([{"type": "file", "path": "a"}], f'<{base}/api/models/{REPOSITORY}/tree/{REVISION}?cursor=2>; rel="next"'),
        f"{base}/api/models/{REPOSITORY}/tree/{REVISION}?cursor=2": Response([{"type": "file", "path": "b"}]),
        f"{base}/api/models/{REPOSITORY}/revision/{REVISION}": Response({"sha": REVISION}),
        f"{base}/{REPOSITORY}/resolve/{REVISION}/sub%20dir/config.json": Response(b"0123456789"),
    }
    requests = []

    def urlopen(request, timeout):
        requests.append(request)
        return pages[request.full_url]

    monkeypatch.setattr(pin_checkpoint.urllib.request, "urlopen", urlopen)
    hub = pin_checkpoint.Hub(base + "/")
    assert [item["path"] for item in hub.tree(REPOSITORY, REVISION)] == ["a", "b"]
    assert hub.commit(REPOSITORY, REVISION) == REVISION
    assert hub.download(REPOSITORY, REVISION, "sub dir/config.json", 4) == b"01234"
    assert requests and all(set(request.headers) == {"User-agent"} for request in requests)

    pages[f"{base}/api/models/{REPOSITORY}/tree/{REVISION}?recursive=true&expand=true"] = Response(
        [], '<https://elsewhere.example/api/next>; rel="next"')
    with pytest.raises(ValueError, match="pagination"):
        hub.tree(REPOSITORY, REVISION)


def test_every_installer_profile_revision_has_a_committed_manifest():
    pinned = {(installer.setup.selection(profile)["model_repository"], installer.setup.selection(profile)["model_revision"])
              for profile in installer.INSTALLABLE}
    assert pinned == set(COMMITTED)
    assert sorted(profile for ids in COMMITTED.values() for profile in ids) == sorted(installer.INSTALLABLE)
    assert all(profiles.local_path(pin_checkpoint.manifest_path(pin_checkpoint.ROOT, *key).relative_to(pin_checkpoint.ROOT).as_posix())
               for key in {**COMMITTED, **LISTED, **DERIVED})
    listed, derived = {}, {}
    for profile in installer.INSTALLABLE:
        configuration = profiles.read_json(profiles.local_path(installer.setup.selection(profile)["configuration"]))
        for name, entry in configuration.get("checkpoints", {}).items():
            if name != configuration["checkpoint"] or "derived" in entry:
                table = derived if "derived" in entry else listed
                table.setdefault((entry["model"]["repository"], entry["model"]["revision"]), []).append((profile, name))
    assert {key: sorted(value) for key, value in listed.items()} == LISTED
    assert {key: sorted(value) for key, value in derived.items()} == DERIVED
