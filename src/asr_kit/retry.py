"""Retry transient failures without retrying deterministic plugin errors."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from .errors import ASRKitError, ConfigError

T = TypeVar("T")


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_sec: float = 2.0
    backoff_factor: float = 2.0
    max_delay_sec: float = 30.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ConfigError("max_attempts must be positive.")
        if self.base_delay_sec < 0 or self.max_delay_sec < 0 or self.backoff_factor < 1:
            raise ConfigError("Retry delays must be nonnegative and backoff_factor at least one.")


def run_with_retry(
    fn: Callable[[], T],
    *,
    policy: RetryPolicy | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    cfg = policy or RetryPolicy()
    delay = min(cfg.base_delay_sec, cfg.max_delay_sec)
    attempt = 1
    while True:
        try:
            return fn()
        except ASRKitError as exc:
            if not exc.retryable or attempt >= cfg.max_attempts:
                raise
            sleep_fn(delay)
            delay = min(delay * cfg.backoff_factor, cfg.max_delay_sec)
            attempt += 1
