"""Machine-readable failures shared by the CLI and plugins."""

from typing import Any


class ASRKitError(Exception):
    code: str = "ASR_KIT_ERROR"
    retryable: bool = False
    fallbackable: bool = False

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        suggested_action: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        self.suggested_action = suggested_action
        self.details = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "type": type(self).__name__,
            "message": str(self),
            "retryable": self.retryable,
            "fallbackable": self.fallbackable,
            "suggested_action": self.suggested_action,
            "details": self.details.copy(),
        }


class TransientError(ASRKitError):
    code = "TRANSIENT_ERROR"
    retryable = True


class FallbackError(ASRKitError):
    code = "FALLBACK_REQUIRED"
    fallbackable = True


class ConfigError(ASRKitError):
    code = "CONFIG_ERROR"


class UnsupportedFeatureError(ASRKitError):
    code = "UNSUPPORTED_FEATURE"
