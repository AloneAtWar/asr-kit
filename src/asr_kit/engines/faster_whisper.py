"""CTranslate2 ASR adapter."""

from .base import LocalEngine


class FasterWhisperEngine(LocalEngine):
    """Multilingual Whisper inference with CTranslate2."""

    name = "faster-whisper"
    worker_module = "asr_kit.workers.faster_whisper_worker"
    default_model = "large-v3-turbo-ct2"
    lid_model = "tiny"
