"""Optional FastAPI MCP exposure for verified agent harnesses.

The harness remains dependency-free. FastAPI and FastMCP are loaded only when
build_mcp_app is called. MCP is transport/discovery; authorization, mandates,
execution and verification remain owned by the application.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
from typing import Any, Callable, Sequence

from .effect_gate import ExecutionGate


@dataclass(frozen=True)
class MCPTool:
    """A deliberately classified function exposed through MCP."""

    name: str
    function: Callable[..., Any]
    description: str
    side_effect: bool = False
    requires_mandate: bool = True

    def validate(self) -> None:
        if not self.name or not self.name.replace("_", "").isalnum():
            raise ValueError("MCP tool names must be non-empty alphanumeric identifiers")
        if not callable(self.function):
            raise TypeError(f"MCP tool {self.name!r} is not callable")
        if not self.description.strip():
            raise ValueError(f"MCP tool {self.name!r} needs a non-empty description")


def _named_function(
    spec: MCPTool,
    execution_gate: ExecutionGate | None = None,
) -> Callable[..., Any]:
    """Give FastMCP a stable tool name and gate side effects before release."""

    @wraps(spec.function)
    def exposed(*args: Any, **kwargs: Any) -> Any:
        def execute() -> Any:
            return spec.function(*args, **kwargs)

        if spec.side_effect and execution_gate is not None:
            return execution_gate.execute(
                tool=spec.name,
                arguments=kwargs,
                execute=execute,
            )
        return execute()

    exposed.__name__ = spec.name
    exposed.__qualname__ = spec.name
    exposed.__doc__ = spec.description
    return exposed


def build_mcp_app(
    tools: Sequence[MCPTool],
    *,
    auth: Any | None = None,
    execution_gate: ExecutionGate | None = None,
    path: str = "/mcp",
    public_url: str | None = None,
) -> Any:
    """Build a FastAPI application with auth and optional effect gating.

    Side-effecting tools require FastMCP auth. When execution_gate is supplied,
    they also require the application-owned execution-boundary hook before the
    function can run. Read-only tools do not pass through that hook.
    """

    if not path.startswith("/"):
        raise ValueError("MCP path must start with '/'")

    specs = tuple(tools)
    for spec in specs:
        spec.validate()

    if auth is None and any(spec.side_effect for spec in specs):
        raise ValueError(
            "side-effecting MCP tools require a FastMCP auth provider; "
            "FastAPI route dependencies do not protect MCP tools"
        )

    try:
        from fastapi import FastAPI
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            'FastAPI MCP support is optional; install with '
            '"pip install fastapi[mcp]>=0.169.0"'
        ) from exc

    app = FastAPI()
    mcp = app.mcp(path, auth=auth)

    for spec in specs:
        mcp.tool(_named_function(spec, execution_gate))

    if public_url is not None:
        if not public_url.startswith(("http://", "https://")):
            raise ValueError("public_url must be an HTTP(S) URL")
        app.state.fastapi_public_url = public_url

    return app
