"""Speaker attribution and diarizer plugin backends."""

from __future__ import annotations

import inspect
import math
import os
import re
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .backends import resolve_backend_runtime
from .config import DEFAULT_CONFIG, HomePaths
from .errors import ConfigError, FallbackError, UnsupportedFeatureError
from .gpu import acquire_gpu_lock
from .logging_utils import StderrLogger
from .media import extract_audio_wav, is_pcm16_mono_wav
from .models import DiarizationMeta, TranscriptDoc, TranscriptSegment, WordTiming
from .models_catalog import (
    ModelSpec,
    all_model_sources,
    model_cache_env,
    pull_model,
    resolve_cached_file,
    resolve_cached_source,
    resolve_model_spec,
)
from .registry import PluginRegistry
from .workers.protocol import run_worker

_GENERIC_SPEAKER = re.compile(r"^SPEAKER_\d+$")
_LEADING_ATTACH_PUNCT = frozenset(
    "\uff0c\u3002\uff01\uff1f\uff1b\uff1a\u3001,.!?;:\u2026\u2014\u2013~"
    "\u201d\u2019\u300b\u300d\u300f\uff09\u3011)]}"
)
_SNAP_SENTENCE_PUNCT = ("\u3002", "\uff01", "\uff1f", "!", "?")
_SNAP_CLAUSE_PUNCT = ("\uff0c", "\u3001", ",", ";", "\uff1b", ":", "\uff1a")
_NEAREST_TURN_MAX_GAP_SEC = 1.5
_GLITCH_MAX_SEC = 0.45
_GLITCH_MAX_CHARS = 3
_EDGE_GLITCH_MAX_SEC = 0.25
_EDGE_GLITCH_MAX_CHARS = 2
_EDGE_MAIN_MIN_SEC = 1.0
_SNAP_PAUSE_SEC = 0.25
_SNAP_WINDOW_SEC = 0.35
_SNAP_MAX_TOKENS = 4
_SNAP_EDGE_MAX_SEC = 0.45
_SNAP_EDGE_MAX_CHARS = 3


@dataclass
class DiarizerOptions:
    num_speakers: int | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None
    cluster_threshold: float | None = None
    device: str = "auto"
    device_index: int = 0
    model: str | None = None
    mirror: str = "default"
    lock_timeout_sec: float = 600.0
    progress_file: Path | None = None
    stream: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SpeakerTurn:
    start_sec: float
    end_sec: float
    speaker: str


class Diarizer(ABC):
    name: str = "base"

    @abstractmethod
    def is_available(self) -> bool:
        """Return whether this plugin can run with the current configuration."""

    @abstractmethod
    def diarize(self, audio_path: Path, options: DiarizerOptions) -> list[SpeakerTurn]:
        """Identify speaker turns on the same timeline as the audio."""


def _validate_speaker_count(name: str, value: int | None) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ConfigError(f"{name} must be a positive integer.")
    return value


def _validate_nonnegative(name: str, value: Any) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value < 0
    ):
        raise ConfigError(f"{name} must be a non-negative finite number.")
    return float(value)


def _first_onnx(repo_id: str, source: str, required: tuple[str, ...], paths: HomePaths) -> Path:
    for filename in required:
        resolved = resolve_cached_file(repo_id, source, filename, paths)
        if resolved is not None:
            return resolved
    raise ConfigError(
        f"Could not locate ONNX model file for {repo_id}.",
        code="INVALID_MODEL",
        suggested_action="Re-download the diarization model with `asr-kit models pull`.",
    )


class SherpaOnnxDiarizer(Diarizer):
    """Offline speaker diarization backed by sherpa-onnx in an isolated worker."""

    name = "sherpa-onnx"
    default_model = "sherpa-pyannote-3dspeaker"
    worker_module = "asr_kit.workers.sherpa_onnx_worker"

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        paths: HomePaths | None = None,
        logger: StderrLogger | None = None,
    ) -> None:
        self.config = config
        self.paths = paths or HomePaths()
        self.logger = logger
        self.last_meta: dict[str, Any] = {}
        self.last_warnings: list[str] = []

    def is_available(self) -> bool:
        return resolve_backend_runtime(self.name, paths=self.paths) is not None

    def _ensure_model_files(
        self, spec: ModelSpec, mirror: str, *, stream: bool = False
    ) -> tuple[Path, Path, str, str | None]:
        cached = resolve_cached_source(spec, self.paths)
        endpoint: str | None = None
        if cached and cached[2]:
            source = cached[0]
        else:
            result = pull_model(
                spec.alias,
                paths=self.paths,
                mirror=mirror,
                config=self.config,
                engine=self.name,
                logger=self.logger,
                stream=stream,
            )
            source = next(
                item
                for item in all_model_sources(spec)
                if item.source == result["source"] and item.repo_id == result["repo_id"]
            )
            endpoint = result.get("endpoint")
        if not source.aux_repos:
            raise ConfigError(
                f"Diarization model {spec.alias} is missing an embedding repository.",
                code="INVALID_MODEL",
            )
        files_map = dict(source.repo_files)
        seg_candidates = files_map.get(source.repo_id) or ("model.onnx", "model.int8.onnx")
        emb_repo = source.aux_repos[0]
        emb_candidates = files_map.get(emb_repo)
        if not emb_candidates:
            raise ConfigError(
                f"Diarization model {spec.alias} must declare an ONNX filename for {emb_repo}.",
                code="INVALID_MODEL",
            )
        seg_path = _first_onnx(source.repo_id, source.source, seg_candidates, self.paths)
        emb_path = _first_onnx(emb_repo, source.source, emb_candidates, self.paths)
        return seg_path, emb_path, source.source, endpoint

    def diarize(self, audio_path: Path, options: DiarizerOptions) -> list[SpeakerTurn]:
        self.last_meta = {}
        self.last_warnings = []
        runtime = resolve_backend_runtime(self.name, paths=self.paths)
        if runtime is None:
            raise UnsupportedFeatureError(
                f"Diarizer {self.name!r} is unavailable.",
                code="DIARIZATION_NOT_AVAILABLE",
                suggested_action="Install it via `asr-kit backend install sherpa-onnx`.",
            )
        num = _validate_speaker_count("num_speakers", options.num_speakers)
        minimum = _validate_speaker_count("min_speakers", options.min_speakers)
        maximum = _validate_speaker_count("max_speakers", options.max_speakers)
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ConfigError("min_speakers cannot exceed max_speakers.")

        diar_cfg = {
            **DEFAULT_CONFIG["diarization"],
            **(
                self.config.get("diarization", {})
                if isinstance(self.config.get("diarization"), Mapping)
                else {}
            ),
        }
        model_name = options.model or str(diar_cfg.get("model") or self.default_model)
        spec = resolve_model_spec(model_name, engine=self.name, config=self.config)
        threshold_raw = (
            options.cluster_threshold
            if options.cluster_threshold is not None
            else options.extra.get("cluster_threshold", diar_cfg.get("cluster_threshold", 0.65))
        )
        threshold = _validate_nonnegative("cluster_threshold", threshold_raw)
        min_on = _validate_nonnegative(
            "min_duration_on",
            options.extra.get("min_duration_on", diar_cfg.get("min_duration_on", 0.3)),
        )
        min_off = _validate_nonnegative(
            "min_duration_off",
            options.extra.get("min_duration_off", diar_cfg.get("min_duration_off", 0.5)),
        )
        default_threads = max(1, min(8, os.cpu_count() or 1))
        raw_threads = options.extra.get("num_threads", diar_cfg.get("num_threads"))
        num_threads = default_threads if raw_threads is None else raw_threads
        if not isinstance(num_threads, int) or isinstance(num_threads, bool) or num_threads < 1:
            raise ConfigError("num_threads must be a positive integer.")

        if num is not None:
            num_clusters = num
        elif minimum is not None and maximum is not None and minimum == maximum:
            num_clusters = minimum
        else:
            num_clusters = -1
            if minimum is not None:
                warning = (
                    "sherpa-onnx fast clustering does not enforce --min-speakers "
                    "without --num-speakers; using cluster_threshold instead."
                )
                self.last_warnings.append(warning)
                if self.logger:
                    self.logger.warning(warning)

        seg_path, emb_path, source, endpoint = self._ensure_model_files(
            spec, options.mirror, stream=options.stream
        )
        env = model_cache_env(self.paths, mirror=options.mirror)
        if endpoint:
            env["HF_ENDPOINT"] = endpoint
        if source == "huggingface":
            env["HF_HUB_OFFLINE"] = "1"

        device = options.device
        # Standard sherpa-onnx OfflineSpeakerDiarization runs unbatched (batch=1), so CPU
        # ONNX Runtime is faster than CUDA; only attempt CUDA when explicitly requested.
        try_cuda = device == "cuda"

        lock = (
            acquire_gpu_lock(
                options.device_index,
                timeout_sec=options.lock_timeout_sec,
                locks_dir=self.paths.locks_dir,
                engine=self.name,
                media=str(audio_path),
                logger=self.logger,
            )
            if try_cuda
            else nullcontext()
        )

        with TemporaryDirectory(prefix="asr-diar-") as temp_dir:
            if is_pcm16_mono_wav(audio_path, sample_rate=16000):
                wav_path = audio_path
            else:
                wav_path = extract_audio_wav(
                    audio_path, Path(temp_dir) / "diarize.wav", sample_rate=16000
                )
            request: dict[str, Any] = {
                "audio_path": str(wav_path),
                "segmentation_model": str(seg_path),
                "embedding_model": str(emb_path),
                "device": device,
                "try_cuda": try_cuda,
                "num_speakers": num_clusters,
                "max_speakers": maximum if num_clusters == -1 else None,
                "cluster_threshold": threshold,
                "min_duration_on": min_on,
                "min_duration_off": min_off,
                "num_threads": num_threads,
                "progress_file": str(options.progress_file) if options.progress_file else None,
            }
            with lock:
                if self.logger:
                    self.logger.info(f"Diarizing {audio_path.name} with {self.name} ({spec.alias})")
                reply = run_worker(runtime.python_path, self.worker_module, request, env=env)

        if fallback := reply.get("fallback_reason"):
            self.last_warnings.append(str(fallback))
        self.last_meta = {
            "diarization_model": spec.alias,
            "diarization_device": reply.get("actual_device", "cpu"),
            "diarization_elapsed_sec": reply.get("elapsed_sec"),
        }
        turns_raw = reply.get("turns")
        if not isinstance(turns_raw, list):
            raise FallbackError(
                "Invalid diarization worker response.",
                code="WORKER_FAILED",
            )
        return [
            SpeakerTurn(float(item["start_sec"]), float(item["end_sec"]), str(item["speaker"]))
            for item in turns_raw
        ]


DIARIZER_REGISTRY: PluginRegistry[Diarizer] = PluginRegistry("diarizer")
DIARIZER_REGISTRY.register("sherpa-onnx", SherpaOnnxDiarizer, priority=10)


def _create_diarizer(
    name: str,
    config: Mapping[str, Any],
    *,
    paths: HomePaths | None = None,
    logger: StderrLogger | None = None,
) -> Diarizer:
    factory = DIARIZER_REGISTRY.get_factory(name)
    kwargs: dict[str, Any] = {}
    params: Mapping[str, inspect.Parameter]
    try:
        params = inspect.signature(factory).parameters
    except (ValueError, TypeError):
        params = {}
    accepts_var = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_var or "paths" in params:
        kwargs["paths"] = paths
    if accepts_var or "logger" in params:
        kwargs["logger"] = logger
    return factory(config, **kwargs)


def resolve_diarizer(
    backend: str | None,
    config: Mapping[str, Any],
    *,
    paths: HomePaths | None = None,
    logger: StderrLogger | None = None,
) -> Diarizer:
    """Select an explicit backend or the first available plugin in priority order."""
    registered = DIARIZER_REGISTRY.names()
    for name in registered:
        if backend is not None and name != backend:
            continue
        candidate = _create_diarizer(name, config, paths=paths, logger=logger)
        if candidate.is_available():
            return candidate
    details: dict[str, Any] = {"backend": backend, "available": []}
    if registered:
        details["registered"] = registered
    install_hint = (
        f"Install it via `asr-kit backend install {backend or 'sherpa-onnx'}`"
        if backend == "sherpa-onnx" or (backend is None and "sherpa-onnx" in registered)
        else "Disable diarization or configure an available diarizer plugin"
    )
    raise UnsupportedFeatureError(
        "No diarizer is available." if backend is None else f"Diarizer {backend!r} is unavailable.",
        code="DIARIZATION_NOT_AVAILABLE",
        suggested_action=f"{install_hint}, or disable diarization."
        if install_hint.startswith("Install")
        else f"{install_hint}.",
        details=details,
    )


def _alnum_count(text: str) -> int:
    return sum(1 for ch in text if ch.isalnum())


def _speaker_for_span(
    start_sec: float,
    end_sec: float,
    ordered: Sequence[SpeakerTurn],
    *,
    allow_nearest: bool = False,
    max_gap_sec: float = _NEAREST_TURN_MAX_GAP_SEC,
) -> str | None:
    totals: dict[str, float] = {}
    for turn in ordered:
        if turn.end_sec <= start_sec:
            continue
        if turn.start_sec >= end_sec:
            break
        overlap = min(end_sec, turn.end_sec) - max(start_sec, turn.start_sec)
        if overlap > 0:
            totals[turn.speaker] = totals.get(turn.speaker, 0.0) + overlap
    if totals:
        # max keeps the first equal value, in order of earliest overlapping turn.
        return max(totals, key=totals.__getitem__)
    if not allow_nearest or not ordered:
        return None
    midpoint = 0.5 * (start_sec + end_sec)
    best_speaker: str | None = None
    best_dist = max_gap_sec
    for turn in ordered:
        if midpoint < turn.start_sec:
            dist = turn.start_sec - midpoint
        elif midpoint > turn.end_sec:
            dist = midpoint - turn.end_sec
        else:
            dist = 0.0
        if dist < best_dist:
            best_dist = dist
            best_speaker = turn.speaker
    return best_speaker


def _word_runs(labels: Sequence[str | None]) -> list[tuple[str | None, int, int]]:
    runs: list[tuple[str | None, int, int]] = []
    start = 0
    while start < len(labels):
        end = start + 1
        while end < len(labels) and labels[end] == labels[start]:
            end += 1
        runs.append((labels[start], start, end))
        start = end
    return runs


def _smooth_word_speakers(
    words: Sequence[WordTiming], labels: list[str | None]
) -> list[str | None]:
    result = list(labels)
    count = len(result)
    if count == 0:
        return result

    # Attach punctuation-only tokens to an adjacent word.
    for index, word in enumerate(words):
        if _alnum_count(word.text) == 0:
            if index > 0 and result[index - 1] is not None:
                result[index] = result[index - 1]
            elif index + 1 < count and result[index + 1] is not None:
                result[index] = result[index + 1]

    # Fill internal None gaps from surrounding attributed words within the same segment.
    for index, label in enumerate(result):
        if label is not None:
            continue
        left = next((i for i in range(index - 1, -1, -1) if result[i] is not None), None)
        right = next((i for i in range(index + 1, count) if result[i] is not None), None)
        if left is not None and right is not None:
            if result[left] == result[right]:
                result[index] = result[left]
            else:
                mid = 0.5 * (words[index].start_sec + words[index].end_sec)
                left_dist = abs(mid - words[left].end_sec)
                right_dist = abs(words[right].start_sec - mid)
                result[index] = result[left] if left_dist <= right_dist else result[right]
        elif left is not None and words[index].start_sec - words[left].end_sec <= 1.5:
            result[index] = result[left]
        elif right is not None and words[right].start_sec - words[index].end_sec <= 1.5:
            result[index] = result[right]

    # Smooth isolated single-word / sub-0.45s speaker glitches sandwiched inside one speaker.
    for _ in range(2):
        runs = _word_runs(result)
        changed = False
        for idx in range(1, len(runs) - 1):
            spk, start, end = runs[idx]
            prev_spk = runs[idx - 1][0]
            next_spk = runs[idx + 1][0]
            if prev_spk is None or prev_spk != next_spk or spk == prev_spk:
                continue
            dur = words[end - 1].end_sec - words[start].start_sec
            chars = sum(_alnum_count(words[i].text) for i in range(start, end))
            if dur < _GLITCH_MAX_SEC and chars <= _GLITCH_MAX_CHARS:
                for pos in range(start, end):
                    result[pos] = prev_spk
                changed = True
        if not changed:
            break

    # Smooth tiny boundary fragments at segment edges (e.g. a 1-char overlap at the start/end).
    runs = _word_runs(result)
    if len(runs) >= 2:
        first_spk, f_start, f_end = runs[0]
        next_spk, n_start, n_end = runs[1]
        if first_spk is not None and next_spk is not None:
            f_dur = words[f_end - 1].end_sec - words[f_start].start_sec
            n_dur = words[n_end - 1].end_sec - words[n_start].start_sec
            f_chars = sum(_alnum_count(words[i].text) for i in range(f_start, f_end))
            if (
                f_dur < _EDGE_GLITCH_MAX_SEC
                and f_chars <= _EDGE_GLITCH_MAX_CHARS
                and n_dur >= _EDGE_MAIN_MIN_SEC
            ):
                for pos in range(f_start, f_end):
                    result[pos] = next_spk
        runs = _word_runs(result)
    if len(runs) >= 2:
        prev_spk, p_start, p_end = runs[-2]
        last_spk, l_start, l_end = runs[-1]
        if prev_spk is not None and last_spk is not None:
            l_dur = words[l_end - 1].end_sec - words[l_start].start_sec
            p_dur = words[p_end - 1].end_sec - words[p_start].start_sec
            l_chars = sum(_alnum_count(words[i].text) for i in range(l_start, l_end))
            if (
                l_dur < _EDGE_GLITCH_MAX_SEC
                and l_chars <= _EDGE_GLITCH_MAX_CHARS
                and p_dur >= _EDGE_MAIN_MIN_SEC
            ):
                for pos in range(l_start, l_end):
                    result[pos] = prev_spk
    return result


def _snap_speaker_boundaries(
    words: Sequence[WordTiming], labels: list[str | None]
) -> list[str | None]:
    """Snap mid-clause speaker transitions to nearby punctuation or pauses within +/-0.35s."""
    result = list(labels)
    total = len(words)
    if total < 2:
        return result

    for _ in range(2):
        runs = _word_runs(result)
        if len(runs) < 2:
            break
        changed = False
        for idx in range(len(runs) - 1):
            prev_spk, p_start, p_end = runs[idx]
            next_spk, n_start, n_end = runs[idx + 1]
            if prev_spk is None or next_spk is None or p_end != n_start:
                continue
            split = p_end
            prev_text = words[split - 1].text.rstrip()
            gap = words[split].start_sec - words[split - 1].end_sec
            if (
                prev_text.endswith(_SNAP_SENTENCE_PUNCT)
                or prev_text.endswith(_SNAP_CLAUSE_PUNCT)
                or gap >= _SNAP_PAUSE_SEC
            ):
                continue

            split_sec = 0.5 * (words[split - 1].end_sec + words[split].start_sec)
            candidates: list[tuple[int, float, int]] = []
            lo = max(p_start, split - _SNAP_MAX_TOKENS)
            hi = min(n_end, split + _SNAP_MAX_TOKENS)
            for cand in range(lo, hi + 1):
                if cand == split:
                    continue
                if cand == p_start:
                    if p_start != 0:
                        continue
                    p_dur = words[p_end - 1].end_sec - words[p_start].start_sec
                    n_dur = words[n_end - 1].end_sec - words[n_start].start_sec
                    p_chars = sum(_alnum_count(words[i].text) for i in range(p_start, p_end))
                    if (
                        p_dur <= _SNAP_EDGE_MAX_SEC
                        and p_chars <= _SNAP_EDGE_MAX_CHARS
                        and n_dur >= 0.5
                    ):
                        dist = abs(words[p_start].start_sec - split_sec)
                        if dist <= _SNAP_EDGE_MAX_SEC:
                            candidates.append((2, dist, cand))
                    continue
                if cand == n_end:
                    if n_end != total:
                        continue
                    n_dur = words[n_end - 1].end_sec - words[n_start].start_sec
                    p_dur = words[p_end - 1].end_sec - words[p_start].start_sec
                    n_chars = sum(_alnum_count(words[i].text) for i in range(n_start, n_end))
                    if (
                        n_dur <= _SNAP_EDGE_MAX_SEC
                        and n_chars <= _SNAP_EDGE_MAX_CHARS
                        and p_dur >= 0.5
                    ):
                        dist = abs(words[n_end - 1].end_sec - split_sec)
                        if dist <= _SNAP_EDGE_MAX_SEC:
                            candidates.append((2, dist, cand))
                    continue
                cand_sec = 0.5 * (words[cand - 1].end_sec + words[cand].start_sec)
                dist = abs(cand_sec - split_sec)
                if dist > _SNAP_WINDOW_SEC:
                    continue
                c_text = words[cand - 1].text.rstrip()
                c_gap = words[cand].start_sec - words[cand - 1].end_sec
                if c_text.endswith(_SNAP_SENTENCE_PUNCT) or c_gap >= _SNAP_PAUSE_SEC:
                    candidates.append((0, dist, cand))
                elif c_text.endswith(_SNAP_CLAUSE_PUNCT):
                    candidates.append((1, dist, cand))
            if not candidates:
                continue
            best = min(candidates)[2]
            if best < split:
                for pos in range(best, split):
                    result[pos] = next_spk
            else:
                for pos in range(split, best):
                    result[pos] = prev_spk
            changed = True
            break
        if not changed:
            break
    return result


def _split_segment_by_words(
    segment: TranscriptSegment, ordered: Sequence[SpeakerTurn]
) -> list[TranscriptSegment]:
    words = segment.words
    raw_labels = [
        _speaker_for_span(w.start_sec, w.end_sec, ordered, allow_nearest=True) for w in words
    ]
    labels = _snap_speaker_boundaries(words, _smooth_word_speakers(words, raw_labels))
    runs = _word_runs(labels)
    if len(runs) <= 1:
        segment.speaker = runs[0][0] if runs else None
        return [segment]

    pieces: list[TranscriptSegment] = []
    for spk, start, end in runs:
        run_words = list(words[start:end])
        text = "".join(w.text for w in run_words).strip()
        if not text:
            continue
        # Move stranded leading punctuation onto the previous split segment.
        leading = ""
        while text and text[0] in _LEADING_ATTACH_PUNCT:
            leading += text[0]
            text = text[1:].lstrip()
        if leading and pieces:
            pieces[-1].text = pieces[-1].text + leading
        if not text:
            continue
        pieces.append(
            TranscriptSegment(
                0,
                round(run_words[0].start_sec, 3),
                round(run_words[-1].end_sec, 3),
                text,
                spk,
                words=run_words,
            )
        )
    if not pieces:
        segment.speaker = _speaker_for_span(segment.start_sec, segment.end_sec, ordered)
        return [segment]
    return pieces


def _renumber_generic_speakers(doc: TranscriptDoc) -> list[str]:
    ordered_speakers = list(
        dict.fromkeys(
            seg.speaker
            for seg in sorted(doc.segments, key=lambda seg: seg.start_sec)
            if seg.speaker is not None
        )
    )
    if ordered_speakers and all(_GENERIC_SPEAKER.match(name) for name in ordered_speakers):
        mapping = {old: f"SPEAKER_{idx:02d}" for idx, old in enumerate(ordered_speakers)}
        for seg in doc.segments:
            if seg.speaker is not None:
                seg.speaker = mapping[seg.speaker]
        return list(mapping.values())
    return ordered_speakers


def assign_speakers_to_doc(
    doc: TranscriptDoc, turns: Iterable[SpeakerTurn], *, backend: str
) -> TranscriptDoc:
    """Label segments (and split on speaker transitions when word timings exist)."""
    ordered = sorted(turns, key=lambda turn: turn.start_sec)
    if not ordered:
        for segment in doc.segments:
            segment.speaker = None
        doc.diarization = DiarizationMeta(enabled=True, backend=backend, speakers=[])
        return doc

    split_occurred = False
    new_segments: list[TranscriptSegment] = []
    for segment in doc.segments:
        if segment.words:
            pieces = _split_segment_by_words(segment, ordered)
            if len(pieces) > 1 or pieces[0] is not segment:
                split_occurred = True
            new_segments.extend(pieces)
        else:
            segment.speaker = _speaker_for_span(segment.start_sec, segment.end_sec, ordered)
            new_segments.append(segment)

    if split_occurred:
        for index, segment in enumerate(new_segments, start=1):
            segment.id = index
        doc.segments = new_segments

    speakers = _renumber_generic_speakers(doc)
    doc.diarization = DiarizationMeta(enabled=True, backend=backend, speakers=speakers)
    return doc
