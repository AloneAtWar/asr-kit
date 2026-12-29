"""Public transcript types and version identifiers for asr-kit."""

from .errors import ASRKitError, ConfigError, FallbackError, TransientError, UnsupportedFeatureError
from .models import SCHEMA_VERSION, DiarizationMeta, TranscriptDoc, TranscriptSegment

__version__ = "0.1.4"

__all__ = [
    "SCHEMA_VERSION",
    "ASRKitError",
    "ConfigError",
    "DiarizationMeta",
    "FallbackError",
    "TranscriptDoc",
    "TranscriptSegment",
    "TransientError",
    "UnsupportedFeatureError",
    "__version__",
]
