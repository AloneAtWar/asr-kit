"""OpenAI-compatible multipart transcription using only the standard library."""

from __future__ import annotations

import json
import math
import mimetypes
import os
import time
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

from ..config import DEFAULT_CONFIG
from ..errors import ConfigError, FallbackError, TransientError
from ..media import probe_media_duration
from ..models import TranscriptDoc, TranscriptSegment
from ..retry import RetryPolicy, run_with_retry
from .base import ASREngine, TranscribeOptions


def _multipart(media: Path, fields: dict[str, str]) -> tuple[bytes, str]:
    boundary = uuid4().hex
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
        for key, value in fields.items()
    ]
    mime = mimetypes.guess_type(media.name)[0] or "application/octet-stream"
    filename = media.name.translate(str.maketrans({'"': "_", "\r": "_", "\n": "_", "\\": "_"}))
    header = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {mime}\r\n\r\n"
    )
    parts.extend((header.encode(), media.read_bytes(), f"\r\n--{boundary}--\r\n".encode()))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _send(request: Request, timeout: float) -> dict[str, Any]:
    try:
        with urlopen(request, timeout=timeout) as response:
            data = json.load(response)
        if not isinstance(data, dict) or not ("text" in data or "segments" in data):
            raise ValueError("Missing transcript")
        return data
    except HTTPError as exc:
        status = exc.code
        exc.close()
        # The remote service may echo credentials in headers, the reason or the body.
        if status in {401, 403}:
            raise ConfigError(
                "Cloud transcription authentication failed.",
                code="CLOUD_ASR_AUTH_FAILED",
                suggested_action="Check the configured API key and endpoint.",
            ) from None
        if status == 429 or 500 <= status <= 599:
            raise TransientError(
                f"Cloud transcription returned HTTP {status}.", code="CLOUD_ASR_HTTP_ERROR"
            ) from None
        raise FallbackError(
            f"Cloud transcription rejected the request (HTTP {status}).", code="CLOUD_ASR_REJECTED"
        ) from None
    except (OSError, HTTPException):
        raise TransientError(
            "Cloud transcription request failed.", code="CLOUD_ASR_REQUEST_ERROR"
        ) from None
    except ValueError:
        raise FallbackError(
            "Invalid cloud transcription response.", code="CLOUD_ASR_INVALID_RESPONSE"
        ) from None


class CloudASREngine(ASREngine):
    """Cloud transcription through a compatible audio endpoint."""

    name = "cloud-asr"

    @property
    def settings(self) -> dict[str, Any]:
        return {
            **DEFAULT_CONFIG["engines"][self.name],
            **self.config.get("engines", {}).get(self.name, {}),
        }

    def is_available(self) -> bool:
        return bool(os.environ.get(self.settings["api_key_env"], "").strip())

    def transcribe(self, media_path: Path, options: TranscribeOptions) -> TranscriptDoc:
        started = time.monotonic()
        settings = self.settings
        key = os.environ.get(settings["api_key_env"], "").strip()
        if not key or "\r" in key or "\n" in key or not key.isascii():
            raise ConfigError("Missing or invalid cloud API key.", code="CLOUD_ASR_AUTH_FAILED")
        model = settings["model"] if options.model in (None, "auto") else options.model
        fields = {"model": model, "response_format": "verbose_json"}
        if options.language and options.language != "auto":
            fields["language"] = options.language
        if options.prompt:
            fields["prompt"] = options.prompt
        body, content_type = _multipart(media_path, fields)
        url = settings["base_url"].rstrip("/") + "/audio/transcriptions"
        if not url.startswith(("http://", "https://")):
            raise ConfigError("Expected an HTTP(S) cloud endpoint.")
        req = Request(url, data=body, headers={"Content-Type": content_type}, method="POST")
        req.add_unredirected_header("Authorization", f"Bearer {key}")
        policy = RetryPolicy(**self.config.get("retry", {}))
        if self.logger:
            self.logger.info(f"Transcribing {media_path.name} with {self.name} ({model})")
        result = run_with_retry(lambda: _send(req, settings.get("timeout_sec", 300)), policy=policy)
        try:
            detected = result.get("language")
            if detected is not None and not isinstance(detected, str):
                raise ValueError("Invalid language")
            duration = float(result.get("duration") or 0)
            audio_duration = (
                duration
                if duration > 0 and math.isfinite(duration)
                else probe_media_duration(media_path)
            )
            segments = []
            for i, item in enumerate(result.get("segments") or [], 1):
                start, end = float(item["start"]), float(item["end"])
                if not math.isfinite(end) or not 0 <= start <= end:
                    raise ValueError("Invalid timestamp")
                segments.append(TranscriptSegment(i, start, end, item["text"].strip()))
            if not segments and result.get("text"):
                segments.append(
                    TranscriptSegment(1, 0, audio_duration or 0, result["text"].strip())
                )
            if key in (detected or "") or any(key in seg.text for seg in segments):
                raise ValueError("Invalid echoed credentials")
        except (ValueError, KeyError, TypeError, AttributeError):
            raise FallbackError(
                "Invalid cloud transcript.", code="CLOUD_ASR_INVALID_RESPONSE"
            ) from None
        elapsed = time.monotonic() - started
        return TranscriptDoc(
            language=fields.get("language") or detected or "auto",
            detected_language=detected,
            provider=self.name,
            audio_duration_sec=audio_duration,
            segments=segments,
            runtime_meta={
                "engine": self.name,
                "model": model,
                "actual_device": "cloud",
                "elapsed_sec": round(elapsed, 3),
                "rtf": round(elapsed / audio_duration, 4) if audio_duration else None,
            },
        )
