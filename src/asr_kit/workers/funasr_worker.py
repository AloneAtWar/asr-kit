"""FunASR Paraformer and SenseVoice inference in an isolated environment."""

from __future__ import annotations

import gc
import re
import time
from collections.abc import Sequence
from importlib import import_module
from typing import Any

from ..errors import FallbackError
from ..logging_utils import scrub
from ..models import TranscriptDoc, TranscriptSegment, WordTiming
from ._common import detecting, finish, out_of_memory, progress
from .protocol import worker_entrypoint

_LANG_TAG = re.compile(r"<\|(zh|en|yue|ja|ko)\|>")
_CONTROL = re.compile(r"<\|[^|<>]*\|>")
_TOKEN_RE = re.compile(r"[A-Za-z]+|\d|[\u4e00-\u9fff]|[^\W_]")
_OPEN_PUNCT = frozenset("\u201c\u2018\u300a\u300c\u300e\uff08\u3010([{")
_SENTENCE_END = ("\u3002", "\uff01", "\uff1f", "!", "?")
_CLAUSE_END = ("\uff0c", "\u3001", ",", ";", "\uff1b")
_VAD_MAX_SEGMENT_MS = 15000
_PAUSE_SPLIT_SEC = 0.8
_CLAUSE_SPLIT_CHARS = 35
_CLAUSE_SPLIT_SEC = 10.0


def _text(raw: str, sensevoice: bool) -> str:
    if sensevoice:
        try:
            post = import_module("funasr.utils.postprocess_utils")
            raw = post.rich_transcription_postprocess(raw)
        except (ImportError, AttributeError):
            pass
    return _CONTROL.sub("", raw).strip()


def _is_ascii_alnum(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


def _strip_non_word(text: str) -> str:
    return "".join(ch for ch in text if ch.isalnum())


def _project_text_to_words(
    surface: str,
    tokens: Sequence[str],
    timestamps: Sequence[Sequence[float | int]],
) -> list[WordTiming]:
    """Attach surface casing and punctuation from punctuated text onto aligned tokens."""
    words: list[WordTiming] = []
    pos = 0
    length = len(surface)
    pending_prefix = ""

    for token, span in zip(tokens, timestamps, strict=False):
        if len(span) < 2:
            continue
        norm_tok = _strip_non_word(token).casefold()
        if not norm_tok:
            continue
        start_sec = max(0.0, float(span[0]) / 1000.0)
        end_sec = max(start_sec, float(span[1]) / 1000.0)

        # Consume non-word characters before the next token.
        trailing = ""
        saw_space = False
        while pos < length and not surface[pos].isalnum():
            ch = surface[pos]
            pos += 1
            if ch.isspace():
                saw_space = True
            elif ch in _OPEN_PUNCT:
                pending_prefix += ch
            elif words and not pending_prefix and not saw_space:
                trailing += ch
            else:
                pending_prefix += ch
        if trailing and words:
            prev = words[-1]
            words[-1] = WordTiming(prev.start_sec, prev.end_sec, prev.text + trailing)
        if (
            saw_space
            and words
            and _is_ascii_alnum(words[-1].text[-1])
            and _is_ascii_alnum(norm_tok[0])
        ):
            pending_prefix = " " + pending_prefix

        # Match the token against surface[pos:], allowing small lookahead for skipped chars.
        matched_text: str | None = None
        scan = pos
        skipped_alnum = 0
        while scan < length and skipped_alnum <= 4:
            if not surface[scan].isalnum():
                scan += 1
                continue
            cand = scan
            matched_chars = 0
            while cand < length and matched_chars < len(norm_tok):
                if surface[cand].isalnum():
                    if surface[cand].casefold() != norm_tok[matched_chars]:
                        break
                    matched_chars += 1
                cand += 1
            if matched_chars == len(norm_tok):
                skipped = surface[pos:scan]
                matched_text = pending_prefix + skipped + surface[scan:cand]
                pos = cand
                pending_prefix = ""
                break
            scan += 1
            skipped_alnum += 1

        if matched_text is None:
            matched_text = pending_prefix + token
            pending_prefix = ""
        words.append(WordTiming(start_sec, end_sec, matched_text))

    if words and pos < length:
        rest = "".join(ch for ch in surface[pos:] if not ch.isalnum() and not ch.isspace())
        if rest:
            prev = words[-1]
            words[-1] = WordTiming(prev.start_sec, prev.end_sec, prev.text + rest)
    return words


def _extract_native_words(
    text: str, timestamps: Sequence[Sequence[float | int]]
) -> list[WordTiming]:
    if not text or not timestamps:
        return []
    tokens = _TOKEN_RE.findall(text)
    if not tokens or len(tokens) != len(timestamps):
        return []
    return _project_text_to_words(text, tokens, timestamps)


def _split_words_into_segments(words: Sequence[WordTiming]) -> list[TranscriptSegment]:
    if not words:
        return []
    segments: list[TranscriptSegment] = []
    bucket: list[WordTiming] = []
    char_count = 0

    def flush() -> None:
        nonlocal bucket, char_count
        if not bucket:
            return
        text = "".join(item.text for item in bucket).strip()
        if text:
            segments.append(
                TranscriptSegment(
                    len(segments) + 1,
                    round(bucket[0].start_sec, 3),
                    round(bucket[-1].end_sec, 3),
                    text,
                    words=list(bucket),
                )
            )
        bucket = []
        char_count = 0

    for word in words:
        if bucket and word.start_sec - bucket[-1].end_sec >= _PAUSE_SPLIT_SEC:
            flush()
        bucket.append(word)
        char_count += len(word.text)
        stripped = word.text.rstrip()
        span = bucket[-1].end_sec - bucket[0].start_sec
        if stripped.endswith(_SENTENCE_END) or (
            stripped.endswith(_CLAUSE_END)
            and (char_count >= _CLAUSE_SPLIT_CHARS or span >= _CLAUSE_SPLIT_SEC)
        ):
            flush()
    flush()
    return segments


def _project_punctuation_to_segments(full_text: str, seg_texts: Sequence[str]) -> list[str]:
    """Restore punctuation from row['text'] onto unpunctuated VAD segments."""
    if not full_text or not seg_texts:
        return list(seg_texts)
    pos = 0
    length = len(full_text)
    out: list[str] = []
    for raw in seg_texts:
        core = _strip_non_word(raw).casefold()
        if not core:
            out.append(raw)
            continue
        start = pos
        matched = 0
        cursor = pos
        while cursor < length and matched < len(core):
            if full_text[cursor].isalnum():
                if full_text[cursor].casefold() != core[matched]:
                    return list(seg_texts)
                matched += 1
            cursor += 1
        if matched != len(core):
            return list(seg_texts)
        while cursor < length and not full_text[cursor].isalnum():
            if full_text[cursor] in _OPEN_PUNCT:
                break
            cursor += 1
        out.append(full_text[start:cursor].strip())
        pos = cursor
    return out


def _align_missing_timestamps(
    funasr: Any,
    rows: list[dict[str, Any]],
    request: dict[str, Any],
    *,
    fa_repo: str,
    hub: str,
    device: str,
) -> list[TranscriptSegment] | None:
    """Use forced alignment (e.g. funasr/fa-zh) when Paraformer omits timestamps."""
    missing = [
        item
        for row in rows
        for item in (row.get("sentence_info") or ())
        if not item.get("timestamp") and _strip_non_word(str(item.get("text", "")))
    ]
    if not missing:
        return None
    try:
        load_utils = import_module("funasr.utils.load_utils")
        audio = load_utils.load_audio_text_image_video(request["media_path"], fs=16000)
        fa_model = funasr.AutoModel(
            model=fa_repo,
            hub=hub,
            device=device,
            disable_update=True,
            disable_pbar=True,
        )
    except Exception:
        return None

    total_samples = len(audio)
    if total_samples == 0:
        return None

    all_segments: list[TranscriptSegment] = []
    for row in rows:
        sentence_info = row.get("sentence_info") or []
        if not sentence_info:
            continue
        row_tokens: list[str] = []
        row_timestamps: list[list[float]] = []
        for item in sentence_info:
            raw_text = _CONTROL.sub("", str(item.get("text", ""))).strip()
            if not raw_text:
                continue
            existing_ts = item.get("timestamp") or []
            if existing_ts:
                toks = _TOKEN_RE.findall(raw_text)
                if len(toks) == len(existing_ts):
                    row_tokens.extend(toks)
                    row_timestamps.extend([[float(s), float(e)] for s, e in existing_ts])
                    continue
            start_ms = max(0.0, float(item.get("start", 0)))
            end_ms = max(start_ms, float(item.get("end", 0)))
            start_idx = max(0, min(total_samples, round(start_ms * 16.0)))
            end_idx = max(start_idx, min(total_samples, round(end_ms * 16.0)))
            if end_idx - start_idx < 160:
                continue
            clean_text = " ".join(re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff]", raw_text))
            if not clean_text:
                continue
            try:
                fa_res = fa_model.generate(
                    input=(audio[start_idx:end_idx], clean_text),
                    data_type=("sound", "text"),
                )
            except Exception:
                continue
            if not fa_res:
                continue
            fa_entry = fa_res[0]
            fa_toks = str(fa_entry.get("text", "")).split()
            fa_ts = fa_entry.get("timestamp") or []
            for tok, span in zip(fa_toks, fa_ts, strict=False):
                if len(span) >= 2:
                    row_tokens.append(tok)
                    row_timestamps.append([start_ms + float(span[0]), start_ms + float(span[1])])
        if not row_tokens:
            continue
        surface = _CONTROL.sub("", str(row.get("text", ""))).strip() or "".join(row_tokens)
        words = _project_text_to_words(surface, row_tokens, row_timestamps)
        all_segments.extend(_split_words_into_segments(words))
    for index, seg in enumerate(all_segments, start=1):
        seg.id = index
    return all_segments or None


def _normalize(
    rows: list[dict[str, Any]],
    request: dict[str, Any],
    sensevoice: bool,
    *,
    aligned_segments: list[TranscriptSegment] | None = None,
) -> TranscriptDoc:
    language = request.get("language")
    detected = None
    duration = request.get("audio_duration_sec")
    segments: list[TranscriptSegment] = []
    for row in rows:
        match = _LANG_TAG.search(row.get("text", ""))
        detected = detected or (match.group(1) if match else row.get("language"))
    if aligned_segments is not None:
        segments = aligned_segments
    else:
        for row in rows:
            items = row.get("sentence_info") or [row]
            cleaned = [_text(str(item.get("text", "")), sensevoice) for item in items]
            row_surface = _text(str(row.get("text", "")), sensevoice)
            if (
                not sensevoice
                and row.get("sentence_info")
                and row_surface
                and all(not item.get("timestamp") for item in items)
            ):
                cleaned = _project_punctuation_to_segments(row_surface, cleaned)
            for item, text in zip(items, cleaned, strict=True):
                raw = item.get("text", "")
                match = _LANG_TAG.search(raw)
                if match and not detected:
                    detected = match.group(1)
                if not text:
                    continue
                tokens = item.get("timestamp") or []
                start = item.get("start", tokens[0][0] if tokens else 0)
                end = item.get("end", tokens[-1][1] if tokens else (duration or 0) * 1000)
                words = _extract_native_words(text, tokens) if not sensevoice else []
                segments.append(
                    TranscriptSegment(
                        len(segments) + 1, start / 1000, end / 1000, text, words=words
                    )
                )
    if not detected and not sensevoice and request.get("model") == "paraformer-zh":
        detected = "zh"
    return TranscriptDoc(
        language=language if language and language != "auto" else detected or "auto",
        detected_language=detected,
        provider="funasr",
        audio_duration_sec=duration,
        segments=segments,
    )


def _infer(request: dict[str, Any], device: str) -> TranscriptDoc:
    funasr = import_module("funasr")
    sensevoice = "sensevoice" in request["repo_id"].lower()
    aux = request.get("aux_repos", ())
    hub = request.get("hub") or ("hf" if request.get("source") == "huggingface" else "ms")
    init: dict[str, Any] = {
        "model": request["repo_id"],
        "hub": hub,
        "device": device,
        "disable_update": True,
        "disable_pbar": True,
    }
    if aux and request.get("vad_filter", True):
        init["vad_model"] = aux[0]
        init["vad_kwargs"] = {"max_single_segment_time": _VAD_MAX_SEGMENT_MS}
    if not sensevoice and len(aux) > 1:
        init["punc_model"] = aux[1]
    model = funasr.AutoModel(**init)
    args: dict[str, Any] = {"input": request["media_path"]}
    if sensevoice:
        args.update(language=request.get("language") or "auto", use_itn=True)
    elif "vad_model" in init:
        args["sentence_timestamp"] = True
    if request.get("hotwords"):
        args["hotword"] = request["hotwords"]
    rows = model.generate(**args)
    aligned = None
    if not sensevoice and not detecting(request) and len(aux) > 2:
        aligned = _align_missing_timestamps(
            funasr, rows, request, fa_repo=aux[2], hub=hub, device=device
        )
    return _normalize(rows, request, sensevoice, aligned_segments=aligned)


def handle_request(request: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    lid = detecting(request)
    if not lid:
        progress(request, 0.0)
    torch = import_module("torch")
    requested = request.get("device", "auto")
    device = "cpu"
    if requested != "cpu" and torch.cuda.is_available():
        device = f"cuda:{request.get('device_index', 0)}"
    elif requested == "cuda":
        raise FallbackError(
            "CUDA is unavailable in this FunASR environment.", code="CUDA_UNAVAILABLE"
        )
    fallback = None
    try:
        doc = _infer(request, device)
    except Exception as exc:
        if device == "cpu" or not out_of_memory(exc):
            raise
        if requested == "cuda":
            raise FallbackError("FunASR ran out of CUDA memory.", code="CUDA_OOM") from exc
        fallback = f"CUDA ran out of memory. Using CPU. {scrub(str(exc))}"
    if fallback:
        gc.collect()
        device = "cpu"
        doc = _infer(request, device)
    if lid:
        return {"language": doc.detected_language, "probability": None}
    return finish(doc, request, started, actual_device=device, fallback_reason=fallback)


if __name__ == "__main__":
    raise SystemExit(worker_entrypoint(handle_request))
