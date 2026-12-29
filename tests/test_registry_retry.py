from unittest.mock import Mock

import pytest

from asr_kit.errors import ConfigError, FallbackError, TransientError
from asr_kit.registry import PluginRegistry
from asr_kit.retry import RetryPolicy, run_with_retry


def test_registry_priorities_factories_and_discovery():
    registry = PluginRegistry[str]("engine")
    registry.register("c", str, priority=2, description="string")
    registry.register("b", lambda: "b", priority=2)

    @registry.register("first", priority=1)
    def make_first(name, suffix):
        """Build the greeting.

        An additional docstring line.
        """
        return name + suffix

    assert "first" in registry
    assert registry.get_factory("first") is make_first
    assert registry.create("first", "hello", suffix="!") == "hello!"
    assert registry.create("b") == "b"
    assert registry.names() == ["first", "b", "c"]
    assert registry.describe() == [
        {"name": "first", "priority": 1, "description": "Build the greeting."},
        {"name": "b", "priority": 2, "description": ""},
        {"name": "c", "priority": 2, "description": "string"},
    ]
    with pytest.raises(ConfigError) as error:
        registry.create("unknown")
    assert error.value.code == "UNKNOWN_ENGINE"
    assert error.value.details["available"] == registry.names()


def test_retry_exponential_capped_then_success():
    fn = Mock(side_effect=[TransientError("again")] * 4 + ["done"])
    delays = []
    policy = RetryPolicy(max_attempts=5, max_delay_sec=5)
    assert run_with_retry(fn, policy=policy, sleep_fn=delays.append) == "done"
    assert delays == [2, 4, 5, 5]
    assert fn.call_count == 5


def test_retry_exhaustion_raises_last_error_without_extra_sleep():
    errors = [TransientError(str(i)) for i in range(3)]
    fn = Mock(side_effect=errors)
    delays = []
    with pytest.raises(TransientError) as error:
        run_with_retry(fn, sleep_fn=delays.append)
    assert error.value is errors[-1]
    assert delays == [2, 4]
    assert fn.call_count == 3


@pytest.mark.parametrize("error", [ConfigError("bad"), FallbackError("skip"), TimeoutError("raw")])
def test_non_retryable_errors_propagate_immediately(error):
    fn = Mock(side_effect=error)
    sleep = Mock()
    with pytest.raises(type(error)) as raised:
        run_with_retry(fn, sleep_fn=sleep)
    assert raised.value is error
    fn.assert_called_once_with()
    sleep.assert_not_called()


@pytest.mark.parametrize(
    "overrides", [{"max_attempts": 0}, {"base_delay_sec": -1}, {"backoff_factor": 0}]
)
def test_invalid_policies(overrides):
    with pytest.raises(ConfigError):
        RetryPolicy(**overrides)
