import json
import os
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from asr_kit import models_catalog as catalog
from asr_kit._files import directory_size, managed_cache_size
from asr_kit.backends import BackendRuntime
from asr_kit.config import HomePaths
from asr_kit.errors import ConfigError, TransientError
from asr_kit.shell import CmdResult, run_cmd

HF = "https://huggingface.co"
MIRROR = "https://hf-mirror.com"
GATEWAY = """Traceback (most recent call last):
  File "modelscope.py", line 42, in download
modelscope_hub.errors.ServerError: [E1002] [504] <html>
<head><title>504 Gateway Time-out</title></head>
<body>Powered by Tengine</body></html>"""


@pytest.fixture(autouse=True)
def clean_endpoint(monkeypatch):
    monkeypatch.delenv("HF_ENDPOINT", raising=False)


@pytest.fixture
def paths(tmp_path_factory):
    # Leave room for full ModelScope repo IDs below a long Windows TEMP path.
    return HomePaths(tmp_path_factory.mktemp("m") / "h")


def test_builtin_models_and_case_insensitive_aliases():
    assert [spec.alias for spec in catalog.BUILTIN_MODELS] == [
        "large-v3-turbo-ct2",
        "large-v3",
        "medium",
        "small",
        "base",
        "tiny",
        "paraformer-zh",
        "sensevoice-small",
        "sherpa-pyannote-3dspeaker",
    ]
    assert catalog.resolve_model_spec("large-v3-turbo") == catalog.BUILTIN_MODELS[0]
    assert catalog.resolve_model_spec("LARGE-V3-TURBO-CT2").repo_id == (
        "deepdml/faster-whisper-large-v3-turbo-ct2"
    )
    for size in ("large-v3", "medium", "small", "base", "tiny"):
        spec = catalog.resolve_model_spec(size, engine="faster-whisper")
        assert spec.repo_id == f"Systran/faster-whisper-{size}"
        assert catalog.resolve_model_spec(spec.repo_id) == spec
    sense = catalog.resolve_model_spec("SenseVoiceSmall")
    assert sense == catalog.resolve_model_spec("sensevoicesmall")
    assert sense.repo_id == "iic/SenseVoiceSmall"
    assert sense.engine == "funasr" and sense.source == "modelscope"
    assert sense.aux_repos == ("iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",)
    para = catalog.resolve_model_spec("paraformer-zh")
    assert (
        para.repo_id
        == "iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
    )
    assert para.aux_repos == (
        *sense.aux_repos,
        "iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch",
    )
    assert para.alt_sources == (
        catalog.ModelSource(
            "huggingface",
            "funasr/paraformer-zh",
            ("funasr/fsmn-vad", "funasr/ct-punc", "funasr/fa-zh"),
        ),
    )
    assert sense.alt_sources == (
        catalog.ModelSource("huggingface", "FunAudioLLM/SenseVoiceSmall", ("funasr/fsmn-vad",)),
    )
    for spec in (para, sense):
        assert catalog.resolve_model_spec(spec.alt_sources[0].repo_id) == spec
    sherpa = catalog.resolve_model_spec("sherpa-diarization")
    assert sherpa.alias == "sherpa-pyannote-3dspeaker"
    assert sherpa.engine == "sherpa-onnx" and sherpa.source == "huggingface"
    assert sherpa.repo_id == "csukuangfj/sherpa-onnx-pyannote-segmentation-3-0"
    assert sherpa.aux_repos == ("csukuangfj/speaker-embedding-models",)
    assert dict(sherpa.repo_files) == {
        "csukuangfj/sherpa-onnx-pyannote-segmentation-3-0": ("model.onnx",),
        "csukuangfj/speaker-embedding-models": (
            "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
        ),
    }


def test_catalog_size_and_vram_estimates(paths):
    rows = catalog.list_models(paths=paths)
    assert {row["alias"]: (row["approx_size_mb"], row["min_vram_mb"]) for row in rows} == {
        "large-v3-turbo-ct2": (1600, 4000),
        "large-v3": (3000, 6000),
        "medium": (1500, 4000),
        "small": (500, 2000),
        "base": (150, 1000),
        "tiny": (75, 1000),
        "paraformer-zh": (900, 2000),
        "sensevoice-small": (900, 2000),
        "sherpa-pyannote-3dspeaker": (35, 0),
    }


def test_custom_repos_and_user_aliases():
    assert catalog.resolve_model_spec("org/project").engine == "faster-whisper"
    assert catalog.resolve_model_spec("org/project", engine="funasr").source == "modelscope"
    aliases = {
        "tiny": "my-org/replacement",
        "personal": {"engine": "funasr", "repo_id": "org/test", "aux_repos": ["org/vad"]},
        "short": "SenseVoiceSmall",
    }
    config = {"model_aliases": aliases}
    assert catalog.resolve_model_spec("Tiny", config=config).repo_id == "my-org/replacement"
    spec = catalog.resolve_model_spec("personal", config=config)
    assert spec.alias == "personal" and spec.source == "modelscope"
    assert spec.aux_repos == ("org/vad",)
    assert catalog.resolve_model_spec("short", config=config).repo_id == "iic/SenseVoiceSmall"
    with pytest.raises(ConfigError):
        catalog.resolve_model_spec("tiny", engine="funasr")
    with pytest.raises(ConfigError):
        catalog.resolve_model_spec("not-a-model")
    with pytest.raises(ConfigError):
        catalog.resolve_model_spec("bad", config={"model_aliases": {"bad": {"engine": "funasr"}}})
    with pytest.raises(ConfigError):
        catalog.resolve_model_spec("org/test", engine="cloud-asr")


def test_default_and_mirror_environment(paths, monkeypatch):
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    env = catalog.model_cache_env(paths)
    hf = paths.models_dir / "huggingface"
    assert env["HF_HOME"] == str(hf)
    assert env["HUGGINGFACE_HUB_CACHE"] == env["HF_HUB_CACHE"] == str(hf / "hub")
    assert env["MODELSCOPE_CACHE"] == str(paths.models_dir / "modelscope")
    assert "HF_ENDPOINT" not in env
    monkeypatch.setenv("HF_ENDPOINT", "https://existing.example")
    for mirror in ("default", "modelscope"):
        assert (
            catalog.model_cache_env(paths, mirror=mirror)["HF_ENDPOINT"]
            == "https://existing.example"
        )
    assert (
        catalog.model_cache_env(paths, mirror="hf-mirror")["HF_ENDPOINT"] == "https://hf-mirror.com"
    )
    for custom in ("https://my.example/hf", "http://localhost:8080"):
        assert catalog.model_cache_env(paths, mirror=custom)["HF_ENDPOINT"] == custom
    for alias in ("hf", "huggingface"):
        assert catalog.model_cache_env(paths, mirror=alias)["HF_ENDPOINT"] == HF
    assert catalog.model_cache_env(paths)["HF_ENDPOINT"] == "https://existing.example"
    assert not paths.root.exists()


@pytest.mark.parametrize(
    "mirror",
    ["bogus", "file:///path", "https://", "http://[invalid", "https://bad host", "https://x:bad"],
)
def test_invalid_mirror(mirror, paths):
    with pytest.raises(ConfigError) as error:
        catalog.model_cache_env(paths, mirror=mirror)
    assert error.value.code == "INVALID_MIRROR"
    with pytest.raises(ConfigError, match="mirror"):
        catalog.download_candidates(catalog.resolve_model_spec("tiny"), mirror=mirror)


@pytest.mark.parametrize(
    ("mirror", "dual", "single"),
    [
        ("default", [None, HF, MIRROR], [HF, MIRROR]),
        ("modelscope", [None, HF, MIRROR], [MIRROR, HF]),
        ("hf", [HF, MIRROR, None], [HF, MIRROR]),
        ("huggingface", [HF, MIRROR, None], [HF, MIRROR]),
        ("hf-mirror", [MIRROR, HF, None], [MIRROR, HF]),
    ],
)
def test_candidate_order(mirror, dual, single):
    labels = {None: "modelscope", HF: "huggingface", MIRROR: "hf-mirror"}
    for spec in catalog.BUILTIN_MODELS:
        candidates = catalog.download_candidates(spec, mirror=mirror)
        expected = dual if spec.engine == "funasr" else single
        assert [item.endpoint for item in candidates] == expected
        assert [item.label for item in candidates] == [labels[e] for e in expected]
        for item in candidates:
            assert catalog.ModelSource(
                item.source, item.repo_id, item.aux_repos, item.repo_files
            ) in catalog.all_model_sources(spec)
    custom = catalog.resolve_model_spec("iic/custom")
    assert catalog.download_candidates(custom, mirror=mirror) == [
        catalog.DownloadCandidate("modelscope", "modelscope", "iic/custom", (), None)
    ]


@pytest.mark.parametrize(
    ("endpoint", "expected"),
    [
        ("https://host.example/HF", ["https://host.example/HF", HF, MIRROR]),
        ("HTTPS://HUGGINGFACE.CO:443/", [HF, MIRROR]),
        (MIRROR + "/", [MIRROR, HF]),
        ("invalid", [HF, MIRROR]),
    ],
)
def test_hf_environment_preference_is_deduplicated(monkeypatch, endpoint, expected):
    monkeypatch.setenv("HF_ENDPOINT", endpoint)
    single = catalog.resolve_model_spec("medium")
    for mirror in ("default", "hf", "huggingface"):
        assert [c.endpoint for c in catalog.download_candidates(single, mirror=mirror)] == expected
    for mirror in ("hf-mirror", "modelscope"):
        assert [c.endpoint for c in catalog.download_candidates(single, mirror=mirror)] == [
            MIRROR,
            HF,
        ]
    dual = catalog.resolve_model_spec("paraformer-zh")
    assert [c.endpoint for c in catalog.download_candidates(dual)] == [None, HF, MIRROR]


def _cache(path):
    (path / "subdir").mkdir(parents=True)
    (path / "weights.bin").write_bytes(b"123456")
    (path / "subdir" / "config.json").write_bytes(b"{}")
    return path


def _hf_cache(paths, repo):
    return _cache(paths.models_dir / "huggingface" / "hub" / ("models--" + repo.replace("/", "--")))


def _link(path, target, *, directory=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.symlink_to(os.path.relpath(target, path.parent), target_is_directory=directory)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("This Windows account cannot create symbolic links")
        raise


def _blob(hub, name, content):
    blob = hub / "blobs" / name[:2] / name
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(content)
    return blob


def _link_weights(hub, repo, blob):
    cache = hub / ("models--" + repo.replace("/", "--"))
    local = cache / "blobs" / blob.name
    _link(local, blob)
    _link(cache / "snapshots" / "rev" / "model.bin", local)
    return cache


def test_shared_weights_count_once_and_ignore_unsafe_links(paths):
    assert catalog.total_models_cache_size(paths) == 0
    assert managed_cache_size([paths.models_dir], root=paths.models_dir) == 0
    hub = paths.models_dir / "huggingface" / "hub"
    blob = _blob(hub, "b5abcdef", b"x" * 4096)
    spec = catalog.resolve_model_spec("large-v3-turbo-ct2")
    cache = _link_weights(hub, spec.repo_id, blob)
    (cache / "config.json").write_bytes(b"{}")
    (cache / "config-copy").hardlink_to(cache / "config.json")
    outside = paths.root / "external"
    outside.write_bytes(b"outside")
    _link(cache / "escape", outside)
    _link(cache / "broken", hub / "missing")
    _link(cache / "cycle", cache / "cycle")
    _link(cache / "loop", cache, directory=True)
    _link(cache / "other-dir", hub, directory=True)
    (hub / "other-file").write_bytes(b"abc")
    assert directory_size(cache) == 4  # The general scanner skips all links.
    assert directory_size(cache / "loop") == 0
    assert managed_cache_size([cache, cache], root=paths.models_dir) == 4098
    assert catalog.get_model_info(spec.alias, paths=paths)["size_bytes"] == 4098
    assert catalog.list_models(paths=paths, installed_only=True)[0]["size_bytes"] == 4098
    assert catalog.total_models_cache_size(paths) == 4101


def test_auxiliary_and_total_sizes_deduplicate_across_repos(paths):
    hub = paths.models_dir / "huggingface" / "hub"
    weights = _blob(hub, "ab123", b"model")
    shared = _blob(hub, "cd234", b"aux")
    _link_weights(hub, "funasr/paraformer-zh", weights)
    _link_weights(hub, "funasr/fsmn-vad", shared)
    partial = catalog.get_model_info("paraformer-zh", paths=paths)
    assert not partial["aux_installed"] and partial["aux_size_bytes"] == 3
    punc = _link_weights(hub, "funasr/ct-punc", shared)
    (punc / "config.json").write_bytes(b"{}")
    _link_weights(hub, "funasr/fa-zh", shared)
    _link_weights(hub, "FunAudioLLM/SenseVoiceSmall", weights)
    para, sense = catalog.list_models(paths=paths, installed_only=True)
    assert para["size_bytes"] == sense["size_bytes"] == 5
    assert para["aux_installed"] and para["aux_size_bytes"] == 5
    assert sense["aux_size_bytes"] == 3
    assert catalog.total_models_cache_size(paths) == 10


def test_removal_prunes_only_own_orphaned_shared_blobs(paths):
    hub = paths.models_dir / "huggingface" / "hub"
    unique = _blob(hub, "aa123", b"unique")
    shared = _blob(hub, "bb123", b"common")
    auxiliary = _blob(hub, "cc123", b"aux")
    unrelated = _blob(hub, "bb456", b"unrelated")
    cache = _link_weights(hub, "Systran/faster-whisper-base", unique)
    (cache / "config.json").write_bytes(b"{}")
    (cache / "config-copy").hardlink_to(cache / "config.json")
    _link(cache / "blobs" / "shared", shared)
    _link(cache / "blobs" / "aux", auxiliary)
    other = _link_weights(hub, "Systran/faster-whisper-tiny", shared)
    _link_weights(hub, "funasr/fsmn-vad", auxiliary)
    before = catalog.total_models_cache_size(paths)
    result = catalog.remove_model("base", paths=paths)
    assert result["removed"] and not cache.exists() and not unique.parent.exists()
    assert result["pruned_blobs"] == 1 and result["reclaimed_bytes"] == 8
    assert before - catalog.total_models_cache_size(paths) == result["reclaimed_bytes"]
    assert (other / "snapshots" / "rev" / "model.bin").read_bytes() == b"common"
    assert auxiliary.exists() and unrelated.exists()
    result = catalog.remove_model("tiny", paths=paths)
    assert result["pruned_blobs"] == 1 and result["reclaimed_bytes"] == 6
    assert not shared.exists() and unrelated.exists() and auxiliary.exists()
    missing = catalog.remove_model("tiny", paths=paths)
    assert missing["pruned_blobs"] == missing["reclaimed_bytes"] == 0


def test_removal_never_follows_links_outside_shared_blobs(paths):
    hub = paths.models_dir / "huggingface" / "hub"
    cache = _hf_cache(paths, "Systran/faster-whisper-tiny")
    outside = _cache(paths.root / "external")
    _link(hub / "blobs" / "aa", outside, directory=True)
    _link(cache / "external", hub / "blobs" / "aa" / "weights.bin")
    other = hub / "other"
    other.write_bytes(b"keep")
    _link(cache / "other", other)
    _link(cache / "missing", hub / "blobs" / "missing")
    result = catalog.remove_model("tiny", paths=paths)
    assert result["pruned_blobs"] == 0 and result["reclaimed_bytes"] == 8
    assert other.read_bytes() == b"keep" and (outside / "weights.bin").exists()


def test_redirected_shared_root_aborts_before_removal(paths):
    hub = paths.models_dir / "huggingface" / "hub"
    outside = _cache(paths.root / "external")
    _link(hub / "blobs", outside, directory=True)
    cache = _link_weights(hub, "Systran/faster-whisper-tiny", hub / "blobs" / "weights.bin")
    with pytest.raises(ConfigError, match="Unsafe managed directory"):
        catalog.remove_model("tiny", paths=paths)
    assert cache.exists() and (outside / "weights.bin").exists()


@pytest.mark.parametrize("redirect", ["blobs", "fanout"])
def test_revalidate_shared_blob_containment_after_repo_removal(paths, monkeypatch, redirect):
    hub = paths.models_dir / "huggingface" / "hub"
    blob = _blob(hub, "aa123", b"original")
    cache = _link_weights(hub, "Systran/faster-whisper-tiny", blob)
    outside = paths.root / "external"
    other = _blob(outside, "aa123", b"keep")
    prune = catalog._prune_blobs

    def redirect_before_prune(blobs, candidates):
        assert not cache.exists() and candidates == {blob}
        blob.unlink()
        blob.parent.rmdir()
        if redirect == "blobs":
            blobs.rmdir()
            _link(blobs, outside / "blobs", directory=True)
        else:
            _link(blob.parent, other.parent, directory=True)
        return prune(blobs, candidates)

    monkeypatch.setattr(catalog, "_prune_blobs", redirect_before_prune)
    result = catalog.remove_model("tiny", paths=paths)
    assert result["pruned_blobs"] == result["reclaimed_bytes"] == 0
    assert other.read_bytes() == b"keep"


def test_no_pruning_on_incomplete_reference_scan(paths, monkeypatch):
    hub = paths.models_dir / "huggingface" / "hub"
    blob = _blob(hub, "aa123", b"keep")
    cache = _link_weights(hub, "Systran/faster-whisper-tiny", blob)
    other = _link_weights(hub, "another/model", blob)
    iterdir = Path.iterdir

    def unreadable(path):
        if path == other:
            raise PermissionError
        return iterdir(path)

    monkeypatch.setattr(Path, "iterdir", unreadable)
    result = catalog.remove_model("tiny", paths=paths)
    assert not cache.exists() and blob.exists()
    assert result["pruned_blobs"] == result["reclaimed_bytes"] == 0


def test_hf_variants_keep_catalog_identity_and_shared_aux(paths):
    para = catalog.resolve_model_spec("paraformer-zh")
    sense = catalog.resolve_model_spec("sensevoice-small")
    primary = _hf_cache(paths, "funasr/paraformer-zh")
    other = _hf_cache(paths, "FunAudioLLM/SenseVoiceSmall")
    vad = _hf_cache(paths, "funasr/fsmn-vad")
    assert catalog.resolve_cached_source(para, paths) == (para.alt_sources[0], primary, False)
    assert catalog.resolve_cached_source(sense, paths) == (sense.alt_sources[0], other, True)
    punc = _hf_cache(paths, "funasr/ct-punc")
    fa = _hf_cache(paths, "funasr/fa-zh")
    rows = catalog.list_models(paths=paths, installed_only=True)
    assert [row["alias"] for row in rows] == ["paraformer-zh", "sensevoice-small"]
    assert len(catalog.list_models(paths=paths)) == 9
    for row, cache in zip(rows, (primary, other), strict=True):
        assert row == catalog.get_model_info(row["alias"], paths=paths)
        assert row["cached_source"] == "huggingface"
        assert row["installed"] and row["aux_installed"]
        assert row["cache_path"] == str(cache) and row["size_bytes"] == 8
    result = catalog.remove_model("paraformer-zh", paths=paths)
    assert result["removed_aux"] == ["funasr/ct-punc", "funasr/fa-zh"]
    assert (
        not primary.exists()
        and other.exists()
        and vad.exists()
        and not punc.exists()
        and not fa.exists()
    )
    result = catalog.remove_model("sensevoice-small", paths=paths)
    assert result["removed_aux"] == ["funasr/fsmn-vad"]
    assert not other.exists() and not vad.exists()
    assert not catalog.list_models(paths=paths, installed_only=True)


@pytest.mark.parametrize("shared", [True, False])
def test_remove_orphan_aux_blobs_and_keep_shared_vad(paths, shared):
    hub = paths.models_dir / "huggingface" / "hub"
    primary = _blob(hub, "aa123", b"model")
    vad = _blob(hub, "bb123", b"vad")
    punc = _blob(hub, "cc123", b"punc")
    cache = _link_weights(hub, "funasr/paraformer-zh", primary)
    vad_dir = _link_weights(hub, "funasr/fsmn-vad", vad)
    punc_dir = _link_weights(hub, "funasr/ct-punc", punc)
    (cache / "config.json").write_bytes(b"{}")
    (punc_dir / "config.json").hardlink_to(cache / "config.json")
    if shared:
        _hf_cache(paths, "FunAudioLLM/SenseVoiceSmall")
    before = catalog.total_models_cache_size(paths)
    result = catalog.remove_model("paraformer-zh", paths=paths)
    assert result["cache_paths"] == [str(cache)]
    assert result["removed_aux"] == (
        ["funasr/ct-punc"] if shared else ["funasr/fsmn-vad", "funasr/ct-punc"]
    )
    assert result["pruned_blobs"] == (2 if shared else 3)
    assert result["reclaimed_bytes"] == (11 if shared else 14)
    assert before - catalog.total_models_cache_size(paths) == result["reclaimed_bytes"]
    assert not any(path.exists() for path in (cache, primary, punc_dir, punc))
    assert vad.exists() == vad_dir.exists() == shared


def test_no_aux_cleanup_for_missing_primary(paths):
    vad = _hf_cache(paths, "funasr/fsmn-vad")
    punc = _hf_cache(paths, "funasr/ct-punc")
    result = catalog.remove_model("paraformer-zh", paths=paths)
    assert not result["removed"] and result["removed_aux"] == []
    assert result["pruned_blobs"] == result["reclaimed_bytes"] == 0
    assert vad.exists() and punc.exists()


def test_other_custom_models_protect_primary_and_aux_by_hub(paths):
    hub = paths.models_dir / "huggingface" / "hub"
    sense_vad = catalog.resolve_model_spec("sensevoice-small").aux_repos[0]
    primary = _cache(paths.models_dir / "modelscope" / "iic/SenseVoiceSmall")
    ms_vad = _cache(paths.models_dir / "modelscope" / sense_vad)
    vad = _blob(hub, "aa123", b"vad")
    _link_weights(hub, "funasr/fsmn-vad", vad)
    _hf_cache(paths, "my/project")
    config = {
        "model_aliases": {
            "same": "sensevoice-small",
            "other": {
                "repo_id": "my/project",
                "source": "huggingface",
                "aux_repos": ["funasr/fsmn-vad"],
            },
            "custom": {"repo_id": sense_vad, "source": "modelscope"},
            "unrelated": "bad-alias",
        }
    }
    result = catalog.remove_model("same", paths=paths, config=config)
    assert result["removed_aux"] == [] and not primary.exists()
    assert vad.exists() and ms_vad.exists()
    _cache(primary)
    # An uncached alias no longer needs the HF auxiliary. Only the auxiliary lives on HF.
    catalog.remove_model("other", paths=paths, config=config)
    assert not vad.exists()
    vad = _blob(hub, "aa123", b"vad")
    _link_weights(hub, "funasr/fsmn-vad", vad)
    result = catalog.remove_model("sensevoice-small", paths=paths, config=config)
    assert result["removed_aux"] == ["funasr/fsmn-vad"]
    assert result["pruned_blobs"] == 1 and result["reclaimed_bytes"] == 11
    assert ms_vad.exists() and not vad.exists()


def test_unsafe_auxiliary_aborts_entire_removal(paths):
    primary = _hf_cache(paths, "funasr/paraformer-zh")
    vad = _hf_cache(paths, "funasr/fsmn-vad")
    external = _cache(paths.root / "external")
    _link(primary.parent / "models--funasr--ct-punc", external, directory=True)
    with pytest.raises(ConfigError) as failure:
        catalog.remove_model("paraformer-zh", paths=paths)
    assert failure.value.code == "UNSAFE_PATH"
    assert primary.exists() and vad.exists() and (external / "weights.bin").exists()


def test_prefer_complete_source_and_remove_both(paths):
    spec = catalog.resolve_model_spec("paraformer-zh")
    ms, hf = catalog.all_model_sources(spec)
    root = paths.models_dir / "modelscope"
    primary = _cache(root / ms.repo_id)
    alternate = _hf_cache(paths, hf.repo_id)
    assert catalog.resolve_cached_source(spec, paths) == (ms, primary, False)
    _cache(root / ms.aux_repos[0])
    _hf_cache(paths, hf.aux_repos[1])
    _hf_cache(paths, hf.aux_repos[2])
    assert not catalog.get_model_info(spec.alias, paths=paths)["aux_installed"]
    _hf_cache(paths, hf.aux_repos[0])
    assert catalog.resolve_cached_source(spec, paths) == (hf, alternate, True)
    _cache(root / ms.aux_repos[1])
    assert catalog.resolve_cached_source(spec, paths) == (ms, primary, True)
    result = catalog.remove_model(spec.alias, paths=paths)
    assert result["cache_paths"] == [str(primary), str(alternate)]
    assert result["removed_aux"] == [*ms.aux_repos, *hf.aux_repos]
    assert result["reclaimed_bytes"] == 56 and result["pruned_blobs"] == 0
    assert not primary.exists() and not alternate.exists()
    assert not any((root / repo).exists() for repo in ms.aux_repos)


def test_modern_ms_snapshots(paths):
    spec = catalog.resolve_model_spec("sensevoice-small")
    root = paths.models_dir / "modelscope" / "models"
    primary = root / "iic--SenseVoiceSmall"
    revision = primary / "snapshots" / "master"
    revision.mkdir(parents=True)
    assert not catalog.list_models(paths=paths, installed_only=True)
    (revision / "model.pt").write_bytes(b"real")
    vad = root / spec.aux_repos[0].replace("/", "--") / "snapshots" / "master"
    _cache(vad)
    rows = catalog.list_models(paths=paths, installed_only=True)
    assert len(rows) == 1 and rows[0]["alias"] == spec.alias
    assert rows[0]["aux_installed"] and rows[0]["size_bytes"] == 4
    assert not catalog.remove_model("models/iic--SenseVoiceSmall", paths=paths)["removed"]
    assert catalog.remove_model(spec.alias, paths=paths)["removed"]
    assert not primary.exists() and not vad.exists()


def test_unsafe_alternate_aborts_before_any_deletion(paths, tmp_path):
    primary = _cache(paths.models_dir / "modelscope" / "iic" / "SenseVoiceSmall")
    outside = _cache(tmp_path / "outside")
    link = paths.models_dir / "huggingface" / "hub" / "models--FunAudioLLM--SenseVoiceSmall"
    link.parent.mkdir(parents=True)
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks unavailable")
    with pytest.raises(ConfigError) as error:
        catalog.remove_model("sensevoice-small", paths=paths)
    assert error.value.code == "UNSAFE_PATH" and primary.exists() and outside.exists()


def test_hf_cache_install_status_and_removal(tmp_path):
    paths = HomePaths(tmp_path / "ASR data")
    assert len(catalog.list_models(paths=paths)) == 9
    assert not catalog.list_models(paths=paths, installed_only=True)
    root = paths.models_dir / "huggingface" / "hub"
    known = _cache(root / "models--Systran--faster-whisper-base")
    unknown = _cache(root / "models--org--custom-repo")
    (root / "models--org--unfinished folder").mkdir()
    assert catalog.cached_repo_dir("Systran/faster-whisper-base", "huggingface", paths) == known
    info = catalog.get_model_info("base", paths=paths)
    assert info["installed"] and info["size_bytes"] == 8
    assert info["cache_path"] == str(known)
    assert catalog.get_model_info("tiny", paths=paths)["cache_path"] is None
    assert [row["alias"] for row in catalog.list_models(paths=paths, installed_only=True)] == [
        "base",
        "org/custom-repo",
    ]
    assert catalog.list_models(paths=paths, installed_only=True, engine="funasr") == []
    assert catalog.remove_model("base", paths=paths)["removed"]
    assert not known.exists() and unknown.exists()
    assert not catalog.remove_model("base", paths=paths)["removed"]


def test_size_scan_handles_concurrent_cache_removal(paths, monkeypatch):
    repo = _cache(paths.models_dir / "huggingface" / "hub" / "models--Systran--faster-whisper-base")
    disappearing = repo / "subdir"
    original = Path.lstat

    def remove_before_stat(path):
        if path == disappearing and path.exists():
            (path / "config.json").unlink()
            path.rmdir()
        return original(path)

    monkeypatch.setattr(Path, "lstat", remove_before_stat)
    assert catalog.get_model_info("base", paths=paths)["size_bytes"] == 6
    assert not disappearing.exists()


@pytest.mark.parametrize("layout", ["hub/models", "hub", ""])
def test_ms_layouts_and_aux(paths, layout):
    root = paths.models_dir / "modelscope" / layout
    spec = catalog.resolve_model_spec("paraformer-zh")
    cached = _cache(root / spec.repo_id)
    assert catalog.cached_repo_dir(spec.repo_id, "modelscope", paths) == cached
    info = catalog.get_model_info("paraformer-zh", paths=paths)
    assert info["installed"] and not info["aux_installed"]
    assert info["size_bytes"] == 8
    for repo in spec.aux_repos:
        _cache(root / repo)
    custom = _cache(root / "example" / "model")
    assert catalog.get_model_info("paraformer-zh", paths=paths)["aux_installed"]
    assert catalog.get_model_info("example/model", paths=paths)["cache_path"] == str(custom)
    rows = catalog.list_models(paths=paths, installed_only=True)
    assert {row["alias"] for row in rows} == {"paraformer-zh", "example/model"}
    assert len(rows) == 2
    assert catalog.remove_model("paraformer-zh", paths=paths)["removed"]
    assert not cached.exists()
    assert not any((root / repo).exists() for repo in spec.aux_repos)
    assert catalog.remove_model("example/model", paths=paths)["removed"]
    assert not custom.exists()


@pytest.mark.parametrize(
    "repo", ["org/../bad", "../bad", "org/..", "/absolute", "C:/Windows", r"org\fake/bad"]
)
def test_reject_repo_path_traversal(paths, repo):
    with pytest.raises(ConfigError):
        catalog.remove_model(repo, paths=paths)
    assert not paths.root.exists()


def test_reject_cache_symlink_escape(paths, tmp_path):
    external = _cache(tmp_path / "keep")
    link = paths.models_dir / "huggingface" / "hub" / "models--my-org--model"
    link.parent.mkdir(parents=True)
    try:
        link.symlink_to(external, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks unavailable")
    with pytest.raises(ConfigError) as error:
        catalog.remove_model("my-org/model", paths=paths)
    assert error.value.code == "UNSAFE_PATH"
    assert (external / "weights.bin").read_bytes() == b"123456"


def test_never_remove_modelscope_layout_root(paths):
    keep = _cache(paths.models_dir / "modelscope" / "hub" / "models" / "org" / "repo")
    assert not catalog.remove_model("hub/models", paths=paths)["removed"]
    assert not catalog.remove_model("models/org", paths=paths)["removed"]
    assert keep.is_dir()


def test_missing_backend_is_actionable(paths, monkeypatch):
    monkeypatch.setattr(catalog, "resolve_backend_runtime", lambda *args, **kwargs: None)
    with pytest.raises(ConfigError) as error:
        catalog.pull_model("tiny", paths=paths)
    assert error.value.code == "BACKEND_NOT_INSTALLED"
    assert error.value.suggested_action == "Run `asr-kit backend install faster-whisper` first."


@pytest.mark.parametrize("name", ["large-v3-turbo", "paraformer-zh", "SenseVoiceSmall"])
def test_pull_uses_isolated_python_cache_env_and_aux_repos(paths, monkeypatch, name):
    model = catalog.resolve_model_spec(name)
    python = paths.envs_dir / model.engine / "python"
    runtime = BackendRuntime(model.engine, "isolated", python)
    resolver = Mock(return_value=runtime)
    monkeypatch.setattr(catalog, "resolve_backend_runtime", resolver)
    repos = [model.repo_id, *model.aux_repos]
    downloads = [f"cached/{repo}" for repo in repos]

    def download(argv, **kwargs):
        result_file = Path(argv[4])
        assert result_file.is_file()
        result_file.write_text(json.dumps({"paths": downloads}), encoding="utf-8")
        return CmdResult(0, "native stdout", "", argv)

    execute = Mock(side_effect=download)
    monkeypatch.setattr(catalog, "run_cmd", execute)
    logger = Mock()
    report = catalog.pull_model(name, paths=paths, logger=logger)
    resolver.assert_called_once_with(model.engine, paths=paths)
    args = execute.call_args.args[0]
    assert args[:2] == [str(python), "-c"]
    assert args[3] == model.source and args[5:] == repos
    assert not Path(args[4]).exists()
    assert model.repo_id not in args[2]
    assert execute.call_args.kwargs["env"] == catalog.model_cache_env(paths, mirror=model.source)
    endpoint = HF if model.source == "huggingface" else None
    assert report == {
        "alias": model.alias,
        "repo_id": model.repo_id,
        "engine": model.engine,
        "source": model.source,
        "source_label": model.source,
        "mirror": "default",
        "endpoint": endpoint,
        "paths": downloads,
        "attempts": [
            {
                "source": model.source,
                "hub": model.source,
                "repo_id": model.repo_id,
                "endpoint": endpoint,
                "status": "ok",
            }
        ],
        "fallback_used": False,
    }
    logger.info.assert_called_once()


@pytest.mark.parametrize(
    ("name", "library"), [("tiny", "huggingface_hub"), ("paraformer-zh", "modelscope")]
)
def test_download_ignores_native_stdout(paths, tmp_path, monkeypatch, name, library):
    # Use the real Python subprocess and a local fake downloader. No SDK or network required.
    (tmp_path / f"{library}.py").write_text(
        "import os\n"
        "def snapshot_download(repo):\n"
        "    print('progress')\n"
        "    os.write(1, b'native stdout')\n"
        "    return 'downloaded/' + repo\n",
        encoding="utf-8",
    )
    runtime = BackendRuntime("test", "direct", Path(sys.executable))
    monkeypatch.setattr(catalog, "resolve_backend_runtime", Mock(return_value=runtime))

    def offline_run(argv, *, env, timeout_sec, stream_stderr):
        # Disable imports from real site-packages, even if a hub SDK is installed.
        assert not stream_stderr
        result = run_cmd([argv[0], "-E", "-S", *argv[1:]], cwd=tmp_path, env=env, timeout_sec=10)
        assert "native stdout" in result.stdout
        return result

    monkeypatch.setattr(catalog, "run_cmd", offline_run)
    report = catalog.pull_model(name, paths=paths)
    spec = catalog.resolve_model_spec(name)
    assert report["paths"] == ["downloaded/" + repo for repo in (spec.repo_id, *spec.aux_repos)]


@pytest.mark.parametrize(
    ("code", "output"), [(1, ""), (0, None), (0, "invalid"), (0, '{"paths":[]}')]
)
def test_download_failures(paths, monkeypatch, code, output):
    runtime = BackendRuntime("test", "direct", Path(sys.executable))
    monkeypatch.setattr(catalog, "resolve_backend_runtime", Mock(return_value=runtime))

    def fail(argv, **kwargs):
        report = Path(argv[4])
        if output is None:
            report.unlink()
        else:
            report.write_text(output, encoding="utf-8")
        return CmdResult(code, '{"paths":["ignored"]}', "token=private", argv)

    run = Mock(side_effect=fail)
    monkeypatch.setattr(catalog, "run_cmd", run)
    with pytest.raises(TransientError) as error:
        catalog.pull_model("base", paths=paths)
    assert error.value.code == "MODEL_DOWNLOAD_FAILED"
    assert "private" not in str(error.value.details)
    assert not Path(run.call_args.args[0][4]).exists()


def test_report_removed_on_timeout(paths, monkeypatch):
    runtime = BackendRuntime("test", "direct", Path(sys.executable))
    monkeypatch.setattr(catalog, "resolve_backend_runtime", Mock(return_value=runtime))
    run = Mock(side_effect=TransientError("timeout", code="COMMAND_TIMEOUT"))
    monkeypatch.setattr(catalog, "run_cmd", run)
    with pytest.raises(TransientError) as error:
        catalog.pull_model("base", paths=paths)
    assert error.value.code == "MODEL_DOWNLOAD_FAILED"
    assert run.call_count == 2
    assert all(not Path(call.args[0][4]).exists() for call in run.call_args_list)
    assert all(
        a["reason"] == "timeout" and a["returncode"] is None
        for a in error.value.details["attempts"]
    )


@pytest.fixture
def downloader(monkeypatch):
    runtime = BackendRuntime("test", "direct", Path(sys.executable))
    monkeypatch.setattr(catalog, "resolve_backend_runtime", Mock(return_value=runtime))
    execute = Mock()
    monkeypatch.setattr(catalog, "run_cmd", execute)
    return execute


def test_ms_gateway_error_then_hf_success(paths, monkeypatch, downloader):
    monkeypatch.setenv("HF_ENDPOINT", "https://stale.example")
    logger = Mock()

    def download(argv, *, env, timeout_sec, stream_stderr):
        assert stream_stderr
        if argv[3] == "modelscope":
            return CmdResult(1, "", GATEWAY, argv)
        assert env["HF_ENDPOINT"] == HF
        assert env["HF_HUB_CACHE"] == env["HUGGINGFACE_HUB_CACHE"]
        assert argv[5:] == [
            "funasr/paraformer-zh",
            "funasr/fsmn-vad",
            "funasr/ct-punc",
            "funasr/fa-zh",
        ]
        Path(argv[4]).write_text(json.dumps({"paths": argv[5:]}))
        return CmdResult(0, "native stdout", "", argv)

    downloader.side_effect = download
    result = catalog.pull_model("paraformer-zh", paths=paths, logger=logger, stream=True)
    assert result["fallback_used"] and result["source"] == result["source_label"] == "huggingface"
    assert result["repo_id"] == "funasr/paraformer-zh" and result["endpoint"] == HF
    failed, success = result["attempts"]
    assert failed["source"] == "modelscope" and failed["status"] == "failed"
    assert failed["returncode"] == 1 and "504 Gateway Time-out" in failed["reason"]
    assert "Tengine" not in failed["reason"] and "<html>" not in failed["reason"]
    assert success["source"] == "huggingface" and success["status"] == "ok"
    assert downloader.call_count == 2 and logger.warning.call_count == 1
    assert "504 Gateway Time-out" in logger.warning.call_args.args[0]
    assert "funasr/paraformer-zh" in logger.warning.call_args.args[0]
    assert all(not Path(call.args[0][4]).exists() for call in downloader.call_args_list)


def test_all_download_attempts_fail(paths, downloader):
    downloader.side_effect = [
        CmdResult(10, "", "x" * 2000 + "\n" + GATEWAY + "\ntoken=private", []),
        TransientError("API timed out", code="COMMAND_TIMEOUT"),
        CmdResult(0, "invalid", "", []),
    ]
    with pytest.raises(TransientError) as caught:
        catalog.pull_model("sensevoice-small", paths=paths)
    error = caught.value
    assert error.code == "MODEL_DOWNLOAD_FAILED" and error.retryable
    assert error.details["alias"] == "sensevoice-small"
    attempts = error.details["attempts"]
    assert [a["source"] for a in attempts] == ["modelscope", "huggingface", "hf-mirror"]
    assert [a["returncode"] for a in attempts] == [10, None, 0]
    assert all(a["status"] == "failed" and len(a["stderr"]) <= 1500 for a in attempts)
    assert all(a["source"] in str(error) and a["reason"] in str(error) for a in attempts)
    assert "504 Gateway Time-out" in str(error) and "Invalid download report" in str(error)
    assert "private" not in json.dumps(error.to_dict())
    assert "--mirror" in error.suggested_action and "proxy" in error.suggested_action


def test_whisper_timeout_invalid_report_then_mirror(paths, monkeypatch, downloader):
    monkeypatch.setenv("HF_ENDPOINT", "https://first.example/hub")

    def run(argv, *, env, timeout_sec, stream_stderr):
        assert not stream_stderr
        endpoint = env["HF_ENDPOINT"]
        if endpoint == "https://first.example/hub":
            raise TransientError("timed out", code="COMMAND_TIMEOUT")
        if endpoint == HF:
            return CmdResult(0, "", "progress log", argv)
        assert endpoint == MIRROR and env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
        Path(argv[4]).write_text(json.dumps({"paths": argv[5:]}))
        return CmdResult(0, "", "", argv)

    downloader.side_effect = run
    result = catalog.pull_model("tiny", paths=paths)
    assert result["source_label"] == "hf-mirror" and result["source"] == "huggingface"
    assert result["endpoint"] == MIRROR and result["fallback_used"]
    first, second, third = result["attempts"]
    assert first["reason"] == "timed out"
    assert "Invalid download report" in second["reason"] and second["returncode"] == 0
    assert third["status"] == "ok" and third["repo_id"] == "Systran/faster-whisper-tiny"


@pytest.mark.parametrize("name", ["tiny", "sensevoice-small", "paraformer-zh"])
def test_private_mirror_never_falls_back(paths, downloader, monkeypatch, name):
    monkeypatch.setenv("HF_ENDPOINT", HF)
    monkeypatch.setenv("HUGGINGFACE_CO_STAGING", "1")
    endpoint = "https://private.example/hf"
    downloader.return_value = CmdResult(1, "", "403 Forbidden", [])
    with pytest.raises(TransientError) as caught:
        catalog.pull_model(name, paths=paths, mirror=endpoint)
    downloader.assert_called_once()
    assert downloader.call_args.kwargs["env"]["HF_ENDPOINT"] == endpoint
    assert downloader.call_args.kwargs["env"]["HUGGINGFACE_CO_STAGING"] == "0"
    assert downloader.call_args.args[0][3] == "huggingface"
    assert len(caught.value.details["attempts"]) == 1
    assert caught.value.details["attempts"][0]["endpoint"] == endpoint
    with pytest.raises(ConfigError) as unsupported:
        catalog.pull_model("iic/custom", paths=paths, mirror=endpoint)
    assert unsupported.value.code == "INVALID_MIRROR"
    downloader.assert_called_once()


def test_selective_repo_files_download_and_cache_resolution(paths, downloader):
    def run(argv, *, env, timeout_sec, stream_stderr):
        patterns = json.loads(env["ASR_KIT_DOWNLOAD_PATTERNS"])
        assert patterns == {
            "csukuangfj/sherpa-onnx-pyannote-segmentation-3-0": ["model.onnx"],
            "csukuangfj/speaker-embedding-models": [
                "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
            ],
        }
        assert argv[5:] == [
            "csukuangfj/sherpa-onnx-pyannote-segmentation-3-0",
            "csukuangfj/speaker-embedding-models",
        ]
        Path(argv[4]).write_text(json.dumps({"paths": argv[5:]}))
        return CmdResult(0, "", "", argv)

    downloader.side_effect = run
    result = catalog.pull_model("sherpa-diarization", paths=paths)
    assert result["alias"] == "sherpa-pyannote-3dspeaker"
    assert result["engine"] == "sherpa-onnx"

    hub = paths.models_dir / "huggingface" / "hub"
    seg_repo = hub / "models--csukuangfj--sherpa-onnx-pyannote-segmentation-3-0"
    emb_repo = hub / "models--csukuangfj--speaker-embedding-models"
    (seg_repo / "snapshots" / "rev1").mkdir(parents=True)
    (seg_repo / "snapshots" / "rev1" / "other.onnx").write_bytes(b"wrong")
    spec = catalog.resolve_model_spec("sherpa-diarization")
    # Another file in the same repo must not satisfy the required ONNX file.
    assert catalog.resolve_cached_source(spec, paths) is None

    seg_file = seg_repo / "snapshots" / "rev2" / "model.onnx"
    seg_file.parent.mkdir(parents=True)
    seg_file.write_bytes(b"seg")
    (seg_repo / "refs").mkdir(parents=True)
    (seg_repo / "refs" / "main").write_text("rev2\n", encoding="utf-8")
    partial = catalog.resolve_cached_source(spec, paths)
    assert partial is not None and not partial[2]

    emb_file = (
        emb_repo
        / "snapshots"
        / "rev1"
        / "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
    )
    emb_file.parent.mkdir(parents=True)
    emb_file.write_bytes(b"emb")
    complete = catalog.resolve_cached_source(spec, paths)
    assert complete is not None and complete[2]
    assert (
        catalog.resolve_cached_file(
            "csukuangfj/sherpa-onnx-pyannote-segmentation-3-0",
            "huggingface",
            "model.onnx",
            paths,
        )
        == seg_file
    )
    assert (
        catalog.resolve_cached_file(
            "csukuangfj/speaker-embedding-models",
            "huggingface",
            "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
            paths,
        )
        == emb_file
    )


def test_resolve_cached_file_allows_internal_hf_blob_symlinks_and_rejects_escape(paths, tmp_path):
    hub = paths.models_dir / "huggingface" / "hub"
    repo = hub / "models--org--diar"
    blob = repo / "blobs" / "abc123"
    snap = repo / "snapshots" / "rev1"
    blob.parent.mkdir(parents=True)
    snap.mkdir(parents=True)
    blob.write_bytes(b"onnx-data")
    link = snap / "model.onnx"
    try:
        link.symlink_to(blob)
    except OSError:
        pytest.skip("File symlinks unavailable")
    assert catalog.resolve_cached_file("org/diar", "huggingface", "model.onnx", paths) == link

    outside = tmp_path / "outside.onnx"
    outside.write_bytes(b"escape")
    bad = snap / "escape.onnx"
    bad.symlink_to(outside)
    with pytest.raises(ConfigError) as error:
        catalog.resolve_cached_file("org/diar", "huggingface", "escape.onnx", paths)
    assert error.value.code == "UNSAFE_PATH"
