import sys
import types
import unittest

from agent_harness.effect_gate import EffectGate, FrozenEffect
from agent_harness.mcp import MCPTool, build_mcp_app


class _FakeMCP:
    def __init__(self):
        self.tools = []

    def tool(self, function):
        self.tools.append(function)
        return function


class _FakeFastAPI:
    instances = []

    def __init__(self):
        self.state = types.SimpleNamespace()
        self.mcp_calls = []
        self.server = _FakeMCP()
        self.mcp = self._mcp
        self.instances.append(self)

    def _mcp(self, path, auth=None):
        self.mcp_calls.append((path, auth))
        return self.server


class MCPTests(unittest.TestCase):
    def setUp(self):
        self.previous_fastapi = sys.modules.get("fastapi")
        fake = types.ModuleType("fastapi")
        fake.FastAPI = _FakeFastAPI
        sys.modules["fastapi"] = fake

    def tearDown(self):
        if self.previous_fastapi is None:
            sys.modules.pop("fastapi", None)
        else:
            sys.modules["fastapi"] = self.previous_fastapi

    def test_read_only_tool_is_exposed_at_declared_path(self):
        def inspect() -> dict:
            return {"status": "observed"}

        app = build_mcp_app(
            [MCPTool("inspect", inspect, "Inspect current observed state.")],
            path="/assistant",
            public_url="https://example.test",
        )

        self.assertEqual(app.mcp_calls, [("/assistant", None)])
        self.assertEqual([tool.__name__ for tool in app.server.tools], ["inspect"])
        self.assertEqual(app.server.tools[0](), {"status": "observed"})
        self.assertEqual(app.state.fastapi_public_url, "https://example.test")

    def test_side_effect_tool_requires_mcp_authentication(self):
        with self.assertRaisesRegex(ValueError, "auth provider"):
            build_mcp_app(
                [MCPTool("execute", lambda: None, "Execute an action.", side_effect=True)]
            )

    def test_authentication_is_forwarded_to_mcp_server(self):
        auth = object()
        app = build_mcp_app(
            [MCPTool("execute", lambda: "ok", "Execute an authorized action.", side_effect=True)],
            auth=auth,
        )
        self.assertEqual(app.mcp_calls, [("/mcp", auth)])

    def test_invalid_tool_contract_is_rejected_before_app_creation(self):
        with self.assertRaisesRegex(ValueError, "description"):
            build_mcp_app([MCPTool("inspect", lambda: None, "")])

    def test_side_effect_passes_through_execution_gate_before_handler(self):
        events = []

        def handler(**kwargs):
            events.append(("handler", kwargs))
            return "done"

        def authorize(effect: FrozenEffect):
            events.append(("authorized", effect.tool, effect.arguments))
            return lambda: handler(**effect.arguments)

        gate = EffectGate(authorize)
        app = build_mcp_app(
            [MCPTool("execute", handler, "Execute an action.", side_effect=True)],
            auth=object(),
            execution_gate=gate,
        )

        self.assertEqual(app.server.tools[0](target="resource-1"), "done")
        self.assertEqual(events[0], ("authorized", "execute", {"target": "resource-1"}))
        self.assertEqual(events[1], ("handler", {"target": "resource-1"}))

    def test_gate_denial_prevents_side_effect_handler(self):
        called = []
        gate = EffectGate(lambda _: (_ for _ in ()).throw(PermissionError("revoked")))
        app = build_mcp_app(
            [MCPTool("execute", lambda: called.append(True), "Execute an action.", side_effect=True)],
            auth=object(),
            execution_gate=gate,
        )

        with self.assertRaisesRegex(PermissionError, "revoked"):
            app.server.tools[0]()
        self.assertEqual(called, [])


if __name__ == "__main__":
    unittest.main()
