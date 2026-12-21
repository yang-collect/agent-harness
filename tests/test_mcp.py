import asyncio
import json
import os
import socket
import sys
from contextlib import AsyncExitStack, asynccontextmanager
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import patch

import uvicorn
from httpx import ASGITransport, AsyncClient
from langchain_core.messages import AIMessage, ToolMessage
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from harness.agents.configured import aopen_agent, open_agent
from harness.config import ConfigError
from server.app import create_app
from tests.helpers import RecordingModel, tool_call

_INPUT = {"messages": [{"role": "user", "content": "Find the document."}]}


class _ConfigFiles:
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.global_file = self.directory / "global.yaml"
        self.agent_file = self.directory / "assistant.yaml"

    def write_global(self, *, server_url="http://127.0.0.1:1/mcp", timeout=5):
        self.global_file.write_text(
            dedent(f"""\
            models:
              main: {{protocol: local-demo, model: assistant}}
            subagents:
              editor: {{description: Read a page, config: editor.yaml}}
            mcp_servers:
              docs:
                transport: streamable_http
                url: {server_url}
                call_timeout_seconds: {timeout}
              unused:
                transport: streamable_http
                url: http://127.0.0.1:1/mcp
                token_env: HARNESS_MCP_UNUSED_TOKEN
            """),
            encoding="utf-8",
        )

    def write_agent(self, content):
        self.agent_file.write_text("model: main\n" + dedent(content), encoding="utf-8")


class MCPConfigTests(_ConfigFiles, IsolatedAsyncioTestCase):
    async def test_validate_before_discovery(self):
        self.write_global()
        cases = [
            ("mcp: {missing: [search]}", "unknown MCP server"),
            ("mcp: {docs: [docs.read_page]}", "requires an explicit alias"),
            ("mcp: {docs: [search, search]}", "duplicate remote tool"),
            (
                "tools: [current_time]\nmcp: {docs: [{name: search, alias: current_time}]}",
                "duplicate tool alias",
            ),
            (
                "mcp: {docs: [search]}\ntool_approval: {mcp: true}",
                "tool_approval requires a checkpointer",
            ),
        ]
        for config, error in cases:
            with self.subTest(config=config):
                self.write_agent(config)
                with self.assertRaisesRegex(ConfigError, error):
                    async with aopen_agent(self.global_file, self.agent_file):
                        self.fail("invalid configuration was accepted")

    async def test_approved_remote_route_cannot_be_delegated_under_a_different_alias(
        self,
    ):
        from langgraph.checkpoint.memory import InMemorySaver

        self.write_global()
        self.write_agent("""
            mcp: {docs: [search]}
            tool_approval: {tools: [docs__search]}
            subagents: [editor]
        """)
        (self.directory / "editor.yaml").write_text(
            "model: main\nmcp: {docs: [{name: search, alias: renamed}]}\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ConfigError, "editor.yaml.*requires approval"):
            async with aopen_agent(
                self.global_file, self.agent_file, checkpointer=InMemorySaver()
            ):
                self.fail("protected tool was granted to a child")

    def test_sync_entry_points_to_aopen_agent(self):
        self.write_global()
        self.write_agent("mcp: {docs: [search]}\n")
        with (
            self.assertRaisesRegex(ConfigError, "requires aopen_agent"),
            open_agent(self.global_file, self.agent_file),
        ):
            self.fail("synchronous MCP graph was accepted")


@asynccontextmanager
async def _http_server():
    from fastmcp import FastMCP
    from fastmcp.server.middleware import Middleware
    from fastmcp.tools import ToolResult

    requests = {"catalogs": 0, "tools": [], "authorization": []}

    class CountCatalogs(Middleware):
        async def on_list_tools(self, context, call_next):
            requests["catalogs"] += 1
            return await call_next(context)

    mcp = FastMCP("docs", middleware=[CountCatalogs()])

    @mcp.tool(output_schema=None)
    async def search(query: str) -> str | ToolResult:
        """Find matching documents."""
        requests["tools"].append(("search", query))
        if query == "slow":
            await asyncio.sleep(1)
        if query == "fail":
            return ToolResult(content="remote error detail", is_error=True)
        if query == "large":
            return ToolResult(content=[], structured_content={"result": "界" * 65536})
        return f"Found: {query}"

    @mcp.tool(name="docs.read_page")
    def read_page(page: str) -> ToolResult:
        """Read a page by its exact title."""
        requests["tools"].append(("docs.read_page", page))
        return ToolResult(content=[], structured_content={"title": page})

    app = mcp.http_app(transport="streamable-http", stateless_http=True)

    async def observe(scope, receive, send):
        if scope["type"] == "http":
            requests["authorization"].append(
                dict(scope["headers"]).get(b"authorization")
            )
        await app(scope, receive, send)

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(observe, log_level="critical", ws="none")
        )
        running = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(5):
                while not server.started:
                    if running.done():
                        await running
                        raise RuntimeError("MCP test server stopped during startup")
                    await asyncio.sleep(0.01)
            yield f"http://127.0.0.1:{port}/mcp", requests
        finally:
            server.should_exit = True
            await running


@skipUnless(find_spec("fastmcp"), "install the mcp extra to run transport tests")
class MCPIntegrationTests(_ConfigFiles, IsolatedAsyncioTestCase):
    async def test_shares_catalog_and_scopes_tools_for_subagents(self):
        async with _http_server() as (url, requests):
            self.write_global(server_url=url)
            self.write_agent("mcp: {docs: [search]}\nsubagents: [editor]\n")
            (self.directory / "editor.yaml").write_text(
                dedent("""\
                model: {protocol: local-demo, model: editor}
                system_prompt: Read the requested page.
                mcp: {docs: [{name: docs.read_page, alias: docs_read_page}]}
                """),
                encoding="utf-8",
            )
            model = RecordingModel(
                responses=[
                    tool_call("docs_read_page", {"page": "Overview"}),
                    tool_call("docs__search", {"query": "Overview"}),
                    tool_call("delegate", {"name": "editor", "task": "Read Overview"}),
                    AIMessage(content="Finished"),
                ]
            )
            editor = RecordingModel(
                responses=[
                    tool_call("docs_read_page", {"page": "Overview"}),
                    AIMessage(content="Page read"),
                ]
            )
            models = {"assistant": model, "editor": editor}
            async with aopen_agent(
                self.global_file,
                self.agent_file,
                adapters={"local-demo": lambda *, model, **_: models[model]},
            ) as agent:
                result = await agent.ainvoke(_INPUT)

            self.assertEqual(requests["catalogs"], 1)
            self.assertEqual(
                requests["tools"],
                [
                    ("search", "Overview"),
                    ("docs.read_page", "Overview"),
                ],
            )
            tool_messages = [
                message
                for message in result["messages"]
                if isinstance(message, ToolMessage)
            ]
            self.assertEqual(
                [message.status for message in tool_messages],
                ["error", "success", "success"],
            )
            (page,) = [
                message
                for message in editor.requests[-1]
                if isinstance(message, ToolMessage)
            ]
            self.assertEqual(json.loads(page.text), {"title": "Overview"})
            self.assertEqual(
                page.artifact, {"structured_content": {"title": "Overview"}}
            )

    async def test_workbench_approval_and_telemetry_use_native_config(self):
        async with _http_server() as (url, requests):
            self.write_global(server_url=url)
            text = self.global_file.read_text(encoding="utf-8")
            self.global_file.write_text(
                text.replace(
                    f"url: {url}\n",
                    f"url: {url}\n    token_env: HARNESS_MCP_TEST_TOKEN\n",
                ),
                encoding="utf-8",
            )
            self.write_agent(
                "mcp: {docs: [{name: search, alias: knowledge_lookup}]}\n"
                "tool_approval: {mcp: true}\n"
            )
            self.enterContext(
                patch.dict(os.environ, {"HARNESS_MCP_TEST_TOKEN": "test-only"})
            )
            model = RecordingModel(
                responses=[
                    tool_call("knowledge_lookup", {"query": "approve"}),
                    AIMessage(content="Done"),
                    tool_call("knowledge_lookup", {"query": "reject"}),
                    AIMessage(content="Done"),
                ]
            )
            self.enterContext(patch("server.app.DemoModel", return_value=model))
            exporter = InMemorySpanExporter()
            provider = TracerProvider()
            self.addCleanup(provider.shutdown)
            provider.add_span_processor(SimpleSpanProcessor(exporter))
            app = create_app(
                self.global_file,
                self.agent_file,
                tracer=provider.get_tracer("mcp-test"),
            )
            async with (
                app.router.lifespan_context(app),
                AsyncClient(
                    transport=ASGITransport(app=app), base_url="http://localhost"
                ) as client,
            ):
                session = (await client.post("/api/sessions")).json()["id"]

                async def submit(**body):
                    response = await client.post(
                        f"/api/sessions/{session}/run", json=body
                    )
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertTrue(
                        response.text.strip().splitlines()[-2].endswith("state"),
                        response.text,
                    )
                    return json.loads(response.text.strip().splitlines()[-1][6:])

                (pending,) = (await submit(message="Search for approve"))["pending"]
                self.assertEqual(pending["name"], "knowledge_lookup")
                self.assertEqual(requests["tools"], [])
                state = await submit(resume={pending["id"]: {"type": "approve"}})
                self.assertIn(
                    "Found: approve", [message["text"] for message in state["messages"]]
                )
                (pending,) = (await submit(message="Search for reject"))["pending"]
                await submit(resume={pending["id"]: {"type": "reject"}})

            self.assertEqual(requests["tools"], [("search", "approve")])
            self.assertEqual(set(requests["authorization"]), {b"Bearer test-only"})
            spans = exporter.get_finished_spans()
            (span,) = [
                span
                for span in spans
                if span.attributes.get("harness.tool.source") == "mcp"
            ]
            self.assertEqual(span.attributes["harness.mcp.server"], "docs")
            self.assertEqual(span.attributes["harness.mcp.tool"], "search")
            self.assertEqual(span.attributes["gen_ai.tool.name"], "knowledge_lookup")
            self.assertNotIn(
                "test-only", "".join(str(span.attributes) for span in spans)
            )

    async def test_budget_errors_and_validation_are_attributed_without_replaying_calls(
        self,
    ):
        async with _http_server() as (url, requests):
            self.write_global(server_url=url, timeout=0.3)
            self.write_agent("mcp: {docs: [search]}\ncall_limits: {mcp_calls: 1}\n")
            for query, kind in [
                ("slow", "timeout"),
                ("fail", "reported_failure"),
                (3, "invalid_arguments"),
            ]:
                with self.subTest(query=query):
                    tool_calls = [
                        tool_call("docs__search", {"query": query}),
                        tool_call("docs__search", {"query": "blocked by budget"}),
                    ]
                    tool_calls[1].tool_calls[0]["id"] = "second-call"
                    model = RecordingModel(
                        responses=[*tool_calls, AIMessage(content="Done")]
                    )
                    async with aopen_agent(
                        self.global_file,
                        self.agent_file,
                        adapters={"local-demo": lambda recording=model, **_: recording},
                    ) as agent:
                        result = await agent.ainvoke(_INPUT)
                    failed, blocked = [
                        message
                        for message in result["messages"]
                        if isinstance(message, ToolMessage)
                    ]
                    self.assertEqual(failed.status, "error")
                    self.assertEqual(
                        failed.response_metadata["tool_error"]["source"], "mcp"
                    )
                    self.assertEqual(
                        failed.response_metadata["tool_error"]["kind"], kind
                    )
                    self.assertEqual(
                        blocked.response_metadata["call_limit"]["dimension"],
                        "mcp_calls",
                    )
            self.assertEqual(
                requests["tools"], [("search", "slow"), ("search", "fail")]
            )

    async def test_large_structured_output_is_bounded_before_checkpointing(self):
        async with _http_server() as (url, _):
            self.write_global(server_url=url)
            self.write_agent("mcp: {docs: [search]}\n")
            model = RecordingModel(
                responses=[
                    tool_call("docs__search", {"query": "large"}),
                    AIMessage(content="Done"),
                ]
            )
            async with aopen_agent(
                self.global_file,
                self.agent_file,
                adapters={"local-demo": lambda **_: model},
            ) as agent:
                result = await agent.ainvoke(_INPUT)
        message = result["messages"][-2]
        self.assertEqual(message.status, "success")
        self.assertIsNone(message.artifact)
        self.assertTrue(message.text.endswith("[truncated]"))
        self.assertLessEqual(len(message.text.encode("utf-8")), 64 * 1024)

    async def test_server_disconnection_is_reported_as_a_tool_error(self):
        model = RecordingModel(
            responses=[
                tool_call("docs__search", {"query": "Overview"}),
                AIMessage(content="Done"),
            ]
        )
        async with AsyncExitStack() as stack:
            async with _http_server() as (url, _):
                self.write_global(server_url=url)
                self.write_agent("mcp: {docs: [search]}\n")
                agent = await stack.enter_async_context(
                    aopen_agent(
                        self.global_file,
                        self.agent_file,
                        adapters={"local-demo": lambda **_: model},
                    )
                )
            result = await agent.ainvoke(_INPUT)
        message = result["messages"][-2]
        self.assertEqual(message.status, "error")
        self.assertEqual(
            message.response_metadata["tool_error"]["kind"], "connection_error"
        )

    async def test_stdio_reuses_process_and_closes_on_success_or_failed_build(self):
        (self.directory / "stdio_server.py").write_text(
            dedent("""\
            import os
            from pathlib import Path
            from fastmcp import FastMCP

            Path('pid').write_text(str(os.getpid()))
            mcp = FastMCP('stdio-test')

            @mcp.tool
            def identify() -> str:
                return f"{os.getpid()}:{os.environ['MCP_MESSAGE']}"

            mcp.run(transport='stdio', show_banner=False)
            """),
            encoding="utf-8",
        )
        self.global_file.write_text(
            dedent(f"""\
            models:
              main: {{protocol: local-demo, model: assistant}}
            mcp_servers:
              local:
                transport: stdio
                command: {json.dumps(sys.executable)}
                args: [stdio_server.py]
                env: {{MCP_MESSAGE: HARNESS_MCP_STDIO_MESSAGE}}
            """),
            encoding="utf-8",
        )
        self.enterContext(
            patch.dict(os.environ, {"HARNESS_MCP_STDIO_MESSAGE": "child"})
        )
        self.write_agent("mcp: {local: [identify]}\n")
        model = RecordingModel(
            responses=[tool_call("local__identify", {}), AIMessage(content="Done")]
        )
        pid_file = self.directory / "pid"
        async with aopen_agent(
            self.global_file,
            self.agent_file,
            adapters={"local-demo": lambda **_: model},
        ) as agent:
            pid = int(pid_file.read_text())
            result = await agent.ainvoke(_INPUT)
            self.assertEqual(result["messages"][-2].text, f"{pid}:child")
            os.kill(pid, 0)
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

        self.write_agent("mcp: {local: [missing]}\n")
        with self.assertRaisesRegex(ConfigError, "unknown remote tool 'missing'"):
            async with aopen_agent(self.global_file, self.agent_file):
                self.fail("missing remote tool accepted")
        new_pid = int(pid_file.read_text())
        self.assertNotEqual(pid, new_pid)
        with self.assertRaises(ProcessLookupError):
            os.kill(new_pid, 0)

    async def test_stdio_discovery_timeout_reaps_unresponsive_process(self):
        (self.directory / "hang.py").write_text(
            dedent("""\
            import os
            import time
            from pathlib import Path

            Path('pid').write_text(str(os.getpid()))
            time.sleep(60)
            """),
            encoding="utf-8",
        )
        self.global_file.write_text(
            dedent(f"""\
            models:
              main: {{protocol: local-demo, model: assistant}}
            mcp_servers:
              local:
                transport: stdio
                command: {json.dumps(sys.executable)}
                args: [hang.py]
                discovery_timeout_seconds: 0.5
            """),
            encoding="utf-8",
        )
        self.write_agent("mcp: {local: [identify]}\n")
        with self.assertRaisesRegex(ConfigError, r"discovery failed \(timeout\)"):
            async with aopen_agent(self.global_file, self.agent_file):
                self.fail("unresponsive MCP server was accepted")
        pid = int((self.directory / "pid").read_text())
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)
