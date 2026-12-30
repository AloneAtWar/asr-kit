"""Offline speaker diarization with sherpa-onnx in an isolated environment."""

from __future__ import annotations

import array
import inspect
import math
import os
import sys
import time
import wave
from collections import defaultdict
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path
from typing import Any

from ..errors import ConfigError, FallbackError
from ..gpu import find_nvidia_lib_dirs, register_nvidia_dll_dirs
from ..logging_utils import scrub
from .protocol import worker_entrypoint, write_progress_atomic

_CENTROID_MERGE_SIM = 0.65
_TAIL_ABSORB_MIN_SIM = 0.30
_TAIL_MAX_DURATION_SEC = 15.0
_TAIL_MAX_SHARE = 0.01
_CENTROID_MAX_SEC = 18.0
_CENTROID_MAX_CHUNK_SEC = 4.0
_CENTROID_MIN_CHUNK_SEC = 0.4


def _load_pcm16_mono_wav(path: Path, expected_rate: int = 16000) -> Any:
    try:
        with wave.open(str(path), "rb") as wav:
            channels = wav.getnchannels()
            width = wav.getsampwidth()
            rate = wav.getframerate()
            comptype = wav.getcomptype()
            frames = wav.readframes(wav.getnframes())
    except (OSError, wave.Error, EOFError) as exc:
        raise ConfigError(
            f"Could not read WAV audio for diarization: {scrub(str(exc))}",
            code="INVALID_MEDIA",
        ) from exc
    if channels != 1 or width != 2 or comptype != "NONE" or rate != expected_rate:
        raise ConfigError(
            f"Expected mono 16-bit PCM WAV at {expected_rate} Hz, got "
            f"{channels}ch {width * 8}-bit {rate} Hz ({comptype}).",
            code="INVALID_MEDIA",
        )
    if not frames:
        return []
    try:
        np = import_module("numpy")
        return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    except ImportError:
        samples = array.array("h")
        samples.frombytes(frames)
        return [sample / 32768.0 for sample in samples]


def _build_diarizer(sherpa_onnx: Any, request: dict[str, Any], provider: str) -> Any:
    num_threads = max(1, int(request.get("num_threads", 2)))
    num_clusters = int(request.get("num_speakers", -1))
    threshold = float(request.get("cluster_threshold", 0.65))
    min_on = float(request.get("min_duration_on", 0.3))
    min_off = float(request.get("min_duration_off", 0.5))

    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=request["segmentation_model"],
            ),
            num_threads=num_threads,
            provider=provider,
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=request["embedding_model"],
            num_threads=num_threads,
            provider=provider,
        ),
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=num_clusters,
            threshold=threshold,
        ),
        min_duration_on=min_on,
        min_duration_off=min_off,
    )
    if hasattr(config, "validate") and not config.validate():
        raise ConfigError(
            "Invalid sherpa-onnx diarization configuration or missing ONNX model files.",
            code="INVALID_MODEL",
        )
    return sherpa_onnx.OfflineSpeakerDiarization(config)


def _supports_callback(fn: Any) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (ValueError, TypeError):
        return True
    return "callback" in params or any(p.kind == p.VAR_KEYWORD for p in params.values())


def _register_cuda_dlls() -> None:
    register_nvidia_dll_dirs()
    if sys.platform == "win32":
        dirs = [str(path) for path in find_nvidia_lib_dirs().values()]
        if dirs:
            os.environ["PATH"] = os.pathsep.join([*dirs, os.environ.get("PATH", "")])


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def _normalize_vec(values: Sequence[float]) -> list[float] | None:
    norm = math.sqrt(sum(v * v for v in values))
    if norm <= 0.0 or not math.isfinite(norm):
        return None
    return [v / norm for v in values]


def _extract_cluster_centroids(
    sherpa_onnx: Any,
    request: dict[str, Any],
    provider: str,
    samples: Any,
    sample_rate: int,
    turns: Sequence[dict[str, Any]],
) -> dict[str, list[float]]:
    if not hasattr(sherpa_onnx, "SpeakerEmbeddingExtractor"):
        return {}
    spans_by_spk: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for turn in turns:
        spans_by_spk[str(turn["speaker"])].append(
            (float(turn["start_sec"]), float(turn["end_sec"]))
        )
    if len(spans_by_spk) <= 1:
        return {}
    num_threads = max(1, int(request.get("num_threads", 2)))
    cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=request["embedding_model"],
        num_threads=num_threads,
        provider=provider,
    )
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
    total_samples = len(samples)
    min_samples = max(1, int(_CENTROID_MIN_CHUNK_SEC * sample_rate))
    centroids: dict[str, list[float]] = {}
    for spk, spans in spans_by_spk.items():
        ordered = sorted(spans, key=lambda span: span[1] - span[0], reverse=True)
        weighted_sum: list[float] | None = None
        acc_sec = 0.0
        chunks = 0
        for start_sec, end_sec in ordered:
            dur = end_sec - start_sec
            if dur < _CENTROID_MIN_CHUNK_SEC:
                continue
            chunk_dur = min(dur, _CENTROID_MAX_CHUNK_SEC)
            s_idx = max(0, min(total_samples, int(start_sec * sample_rate)))
            e_idx = max(s_idx, min(total_samples, int((start_sec + chunk_dur) * sample_rate)))
            if e_idx - s_idx < min_samples:
                continue
            stream = extractor.create_stream()
            stream.accept_waveform(sample_rate, samples[s_idx:e_idx])
            stream.input_finished()
            if not extractor.is_ready(stream):
                continue
            vec = _normalize_vec([float(v) for v in extractor.compute(stream)])
            if vec is None:
                continue
            if weighted_sum is None:
                weighted_sum = [v * chunk_dur for v in vec]
            else:
                weighted_sum = [
                    acc + v * chunk_dur for acc, v in zip(weighted_sum, vec, strict=True)
                ]
            acc_sec += chunk_dur
            chunks += 1
            if acc_sec >= _CENTROID_MAX_SEC or chunks >= 6:
                break
        if weighted_sum is not None:
            normalized = _normalize_vec(weighted_sum)
            if normalized is not None:
                centroids[spk] = normalized
    return centroids


def _consolidate_cluster_map(
    centroids: dict[str, list[float]],
    durations: dict[str, float],
    *,
    merge_sim: float = _CENTROID_MERGE_SIM,
    max_speakers: int | None = None,
) -> dict[str, str]:
    """Merge fragmented same-speaker clusters and absorb tiny long-audio tail fragments."""
    active_vecs = {spk: list(vec) for spk, vec in centroids.items()}
    active_dur = {spk: float(durations.get(spk, 0.0)) for spk in active_vecs}
    members: dict[str, list[str]] = {spk: [spk] for spk in active_vecs}

    def merge_pair(a: str, b: str) -> None:
        keep, drop = (a, b) if active_dur[a] >= active_dur[b] else (b, a)
        w_keep = max(active_dur[keep], 1e-6)
        w_drop = max(active_dur[drop], 1e-6)
        combined = [
            x * w_keep + y * w_drop
            for x, y in zip(active_vecs[keep], active_vecs[drop], strict=True)
        ]
        if normalized := _normalize_vec(combined):
            active_vecs[keep] = normalized
        active_dur[keep] += active_dur[drop]
        members[keep].extend(members.pop(drop))
        del active_vecs[drop]
        del active_dur[drop]

    # Pass 1: Agglomerative merge of clearly identical speakers split by FastClustering.
    while len(active_vecs) > 1:
        keys = sorted(active_vecs)
        best_sim = -1.0
        best_pair: tuple[str, str] | None = None
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                sim = _dot(active_vecs[keys[i]], active_vecs[keys[j]])
                if sim > best_sim:
                    best_sim = sim
                    best_pair = (keys[i], keys[j])
        if best_pair is None or best_sim < merge_sim:
            break
        merge_pair(best_pair[0], best_pair[1])

    # Pass 2: Absorb tiny residual tail fragments (<1% of total speech and <15s) on long audio.
    total_dur = sum(durations.values())
    if total_dur > 0 and len(active_vecs) > 1:
        tail_cutoff = min(_TAIL_MAX_DURATION_SEC, _TAIL_MAX_SHARE * total_dur)
        majors = [spk for spk, dur in active_dur.items() if dur >= tail_cutoff]
        tails = [spk for spk, dur in active_dur.items() if dur < tail_cutoff]
        if majors and tails:
            for tail in sorted(tails, key=lambda spk: active_dur[spk]):
                if tail not in active_vecs:
                    continue
                best_major = max(majors, key=lambda m: _dot(active_vecs[tail], active_vecs[m]))
                if _dot(active_vecs[tail], active_vecs[best_major]) >= _TAIL_ABSORB_MIN_SIM:
                    merge_pair(best_major, tail)

    # Pass 3: Enforce optional max_speakers bound by merging closest centroids.
    if max_speakers is not None and max_speakers >= 1:
        while len(active_vecs) > max_speakers:
            keys = sorted(active_vecs)
            best_sim = -2.0
            best_pair = None
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    sim = _dot(active_vecs[keys[i]], active_vecs[keys[j]])
                    if sim > best_sim:
                        best_sim = sim
                        best_pair = (keys[i], keys[j])
            if best_pair is None:
                break
            merge_pair(best_pair[0], best_pair[1])

    mapping: dict[str, str] = {}
    for canonical, group in members.items():
        for spk in group:
            mapping[spk] = canonical
    return mapping


def _consolidate_turns(
    sherpa_onnx: Any,
    request: dict[str, Any],
    provider: str,
    samples: Any,
    sample_rate: int,
    turns: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if int(request.get("num_speakers", -1)) > 0 or len(turns) <= 1:
        return turns
    raw_max = request.get("max_speakers")
    max_speakers = int(raw_max) if raw_max is not None else None
    centroids = _extract_cluster_centroids(
        sherpa_onnx, request, provider, samples, sample_rate, turns
    )
    if len(centroids) <= 1:
        return turns
    durations: dict[str, float] = defaultdict(float)
    for turn in turns:
        durations[str(turn["speaker"])] += max(
            0.0, float(turn["end_sec"]) - float(turn["start_sec"])
        )
    merge_sim = float(request.get("consolidate_threshold", _CENTROID_MERGE_SIM))
    mapping = _consolidate_cluster_map(
        centroids, durations, merge_sim=merge_sim, max_speakers=max_speakers
    )
    min_off = float(request.get("min_duration_off", 0.5))
    merged: list[dict[str, Any]] = []
    renumber: dict[str, str] = {}
    for turn in turns:
        canonical = mapping.get(str(turn["speaker"]), str(turn["speaker"]))
        if canonical not in renumber:
            renumber[canonical] = f"SPEAKER_{len(renumber):02d}"
        spk = renumber[canonical]
        start = float(turn["start_sec"])
        end = float(turn["end_sec"])
        if (
            merged
            and merged[-1]["speaker"] == spk
            and start - float(merged[-1]["end_sec"]) <= min_off
        ):
            merged[-1]["end_sec"] = round(max(float(merged[-1]["end_sec"]), end), 3)
        else:
            merged.append({"start_sec": round(start, 3), "end_sec": round(end, 3), "speaker": spk})
    return merged


def _run_provider(sherpa_onnx: Any, request: dict[str, Any], provider: str) -> list[dict[str, Any]]:
    sd = _build_diarizer(sherpa_onnx, request, provider)
    expected_rate = int(getattr(sd, "sample_rate", 16000) or 16000)
    samples = _load_pcm16_mono_wav(Path(request["audio_path"]), expected_rate=expected_rate)
    if len(samples) == 0:
        return []
    progress_raw = request.get("progress_file")
    progress_path = Path(progress_raw) if progress_raw else None
    if progress_path is not None and _supports_callback(sd.process):
        last_step = -1

        def _on_progress(done: int, total: int) -> int:
            nonlocal last_step
            if total <= 0:
                return 0
            step = int(done * 20 // total)
            if done == 1 or done >= total or step > last_step:
                last_step = step
                write_progress_atomic(
                    progress_path,
                    {
                        "stage": "diarization",
                        "progress": round(min(1.0, done / total), 4),
                        "processed_chunks": int(done),
                        "total_chunks": int(total),
                    },
                )
            return 0

        result = sd.process(samples, callback=_on_progress)
    else:
        result = sd.process(samples)
    ordered = (
        result.sort_by_start_time()
        if hasattr(result, "sort_by_start_time")
        else sorted(result, key=lambda item: float(item.start))
    )
    speaker_map: dict[int, str] = {}
    turns: list[dict[str, Any]] = []
    for item in ordered:
        start = max(0.0, float(item.start))
        end = float(item.end)
        if end <= start:
            continue
        raw_id = int(item.speaker)
        if raw_id not in speaker_map:
            speaker_map[raw_id] = f"SPEAKER_{len(speaker_map):02d}"
        turns.append(
            {
                "start_sec": round(start, 3),
                "end_sec": round(end, 3),
                "speaker": speaker_map[raw_id],
            }
        )
    return _consolidate_turns(sherpa_onnx, request, provider, samples, expected_rate, turns)


def handle_request(request: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    requested = str(request.get("device", "auto"))
    try_cuda = requested == "cuda" or (requested == "auto" and bool(request.get("try_cuda")))
    if try_cuda:
        _register_cuda_dlls()
    sherpa_onnx = import_module("sherpa_onnx")
    fallback: str | None = None
    actual_device = "cpu"
    if try_cuda:
        try:
            turns = _run_provider(sherpa_onnx, request, "cuda")
            actual_device = "cuda"
        except ConfigError:
            raise
        except Exception as exc:
            if requested == "cuda":
                raise FallbackError(
                    f"CUDA diarization failed in sherpa-onnx: {scrub(str(exc))}",
                    code="CUDA_UNAVAILABLE",
                    suggested_action=(
                        "Use --device cpu or --device auto, or install a CUDA-enabled "
                        "sherpa-onnx wheel."
                    ),
                ) from exc
            fallback = f"sherpa-onnx CUDA unavailable. Using CPU. {scrub(str(exc))}"
            turns = _run_provider(sherpa_onnx, request, "cpu")
    else:
        turns = _run_provider(sherpa_onnx, request, "cpu")
    elapsed = round(time.monotonic() - started, 3)
    return {
        "turns": turns,
        "actual_device": actual_device,
        "elapsed_sec": elapsed,
        "fallback_reason": fallback,
    }


if __name__ == "__main__":
    raise SystemExit(worker_entrypoint(handle_request))
