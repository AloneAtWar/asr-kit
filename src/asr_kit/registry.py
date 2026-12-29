"""Small, deterministic registry for explicitly registered plugins."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Generic, TypeVar, overload

from .errors import ConfigError

T = TypeVar("T")


@dataclass(frozen=True)
class _Entry(Generic[T]):
    factory: Callable[..., T]
    priority: int
    description: str


class PluginRegistry(Generic[T]):
    """Lower priorities come first, with names breaking ties."""

    def __init__(self, kind: str = "plugin") -> None:
        self.kind = kind
        self._entries: dict[str, _Entry[T]] = {}

    @overload
    def register(
        self, name: str, factory: Callable[..., T], *, priority: int = 100, description: str = ""
    ) -> Callable[..., T]: ...

    @overload
    def register(
        self, name: str, factory: None = None, *, priority: int = 100, description: str = ""
    ) -> Callable[[Callable[..., T]], Callable[..., T]]: ...

    def register(
        self,
        name: str,
        factory: Callable[..., T] | None = None,
        *,
        priority: int = 100,
        description: str = "",
    ) -> Callable[..., T] | Callable[[Callable[..., T]], Callable[..., T]]:
        """Add or replace a factory directly or as a decorator."""

        def add(fn: Callable[..., T]) -> Callable[..., T]:
            summary = description or (fn.__doc__ or "").strip().partition("\n")[0]
            self._entries[name] = _Entry(fn, priority, summary)
            return fn

        return add if factory is None else add(factory)

    def get_factory(self, name: str) -> Callable[..., T]:
        if name not in self._entries:
            raise ConfigError(
                f"Unknown {self.kind}: {name}",
                code=f"UNKNOWN_{self.kind.upper()}",
                details={"available": self.names()},
            )
        return self._entries[name].factory

    def create(self, name: str, *args: Any, **kwargs: Any) -> T:
        return self.get_factory(name)(*args, **kwargs)

    def __contains__(self, name: str) -> bool:
        return name in self._entries

    def names(self) -> list[str]:
        return sorted(self._entries, key=lambda name: (self._entries[name].priority, name))

    def describe(self) -> list[dict[str, object]]:
        return [
            {
                "name": name,
                "priority": self._entries[name].priority,
                "description": self._entries[name].description,
            }
            for name in self.names()
        ]
