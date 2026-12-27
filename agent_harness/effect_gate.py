"""Execution-boundary hook used by the optional MCP adapter.

The gate is application-owned. FastAPI/FastMCP authenticates the request;
this hook decides whether the exact side effect may be released.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol


class ExecutionGate(Protocol):
    def execute(
        self,
        *,
        tool: str,
        arguments: Mapping[str, Any],
        execute: Callable[[], Any],
    ) -> Any:
        """Authorize and execute one frozen side effect."""


@dataclass(frozen=True)
class FrozenEffect:
    tool: str
    arguments: dict[str, Any]


class EffectGate:
    """Adapter for mandate/revocation/verification control planes.

    authorize must return a callable that executes the already-frozen
    effect, or raise to deny it. The handler is never called before that point.
    """

    def __init__(
        self,
        authorize: Callable[[FrozenEffect], Callable[[], Any]],
    ) -> None:
        self._authorize = authorize

    def execute(
        self,
        *,
        tool: str,
        arguments: Mapping[str, Any],
        execute: Callable[[], Any],
    ) -> Any:
        frozen = FrozenEffect(tool=tool, arguments=dict(arguments))
        release = self._authorize(frozen)
        if not callable(release):
            raise PermissionError("execution gate did not return a release callable")
        return release()
