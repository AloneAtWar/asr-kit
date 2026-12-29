"""The three v0.1 recognizers. Importing this package never loads an ML library."""

from ..registry import PluginRegistry
from .base import ASREngine, TranscribeOptions
from .cloud_asr import CloudASREngine
from .faster_whisper import FasterWhisperEngine
from .funasr import FunASREngine

ASR_REGISTRY = PluginRegistry[ASREngine]("engine")
ASR_REGISTRY.register(FasterWhisperEngine.name, FasterWhisperEngine, priority=10)
ASR_REGISTRY.register(FunASREngine.name, FunASREngine, priority=20)
ASR_REGISTRY.register(CloudASREngine.name, CloudASREngine, priority=30)

__all__ = [
    "ASR_REGISTRY",
    "ASREngine",
    "CloudASREngine",
    "FasterWhisperEngine",
    "FunASREngine",
    "TranscribeOptions",
]
