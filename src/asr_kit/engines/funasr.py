"""FunASR adapter."""

from .base import LocalEngine


class FunASREngine(LocalEngine):
    """Paraformer and SenseVoice inference with FunASR."""

    name = "funasr"
    worker_module = "asr_kit.workers.funasr_worker"
    default_model = "paraformer-zh"
    lid_model = "sensevoice-small"
    needs_duration = True
