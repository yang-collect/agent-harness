import asyncio
import json
import os
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from httpx import ASGITransport, AsyncClient
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import START, MessagesState, StateGraph
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
)
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import (
    InMemoryLogRecordExporter,
    SimpleLogRecordProcessor,
)
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from requests import Response

from harness.agents.configured import open_agent
from harness.agents.execution import open_execution
from harness.agents.subagents import SubagentsMiddleware, SubagentSpec
from harness.limits import CallLimitExceededError
from server.app import CONFIG_DIR, create_app
from tests.helpers import RecordingModel, tool_call


class SessionTelemetryTests(IsolatedAsyncioTestCase):
    async def test_host_mcp_tool_has_mcp_source_in_telemetry(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        global_path, writer_path, editor_path = (
            root / name for name in ("global.yaml", "writer.yaml", "editor.yaml")
        )
        global_path.write_text(
            "models: {writer: {protocol: demo, model: writer}, editor: {protocol: demo, model: editor}}\n"
            "subagents: {editor: {description: Edit, config: editor.yaml}}\n",
            encoding="utf-8",
        )
        writer_path.write_text(
            "model: writer\nname: writer\ntools: [host_docs]\nmcp_tools: [host_docs]\n"
            "subagents: [editor]\ncall_limits: {mcp_calls: 1}\n",
            encoding="utf-8",
        )
        editor_path.write_text(
            "model: editor\nsystem_prompt: Edit\ntools: [host_docs]\n", encoding="utf-8"
        )

        @tool
        def lookup() -> str:
            """Find the document."""
            return "found"

        # 末尾断言 metadata 仍是同一对象且内容不变,钉住:插桩读取工具元数据
        # 做来源分类时不得替换或改写 lookup.metadata,否则宿主侧会被污染。
        inherited = {"owner": "fixture"}
        lookup.metadata = inherited
        models = {
            "writer": RecordingModel(
                responses=[
                    tool_call("lookup", {}),
                    tool_call("delegate", {"name": "editor", "task": "Edit."}),
                    AIMessage(content="Done"),
                ]
            ),
            "editor": RecordingModel(
                responses=[
                    tool_call("lookup", {}),
                    AIMessage(content="Edited"),
                ]
            ),
        }
        spans = InMemorySpanExporter()
        provider = TracerProvider()
        self.addCleanup(provider.shutdown)
        provider.add_span_processor(SimpleSpanProcessor(spans))
        with open_agent(
            global_path,
            writer_path,
            tools={"host_docs": lookup},
            adapters={"demo": lambda *, model: models[model]},
            tracer=provider.get_tracer("test"),
        ) as agent:
            await agent.ainvoke({"messages": [("user", "Find and edit.")]})

        tool_spans = [
            span.attributes
            for span in spans.get_finished_spans()
            if span.name == "harness.tool.call"
        ]
        self.assertEqual(
            {
                (
                    attrs["langfuse.observation.metadata.agent_name"],
                    attrs["gen_ai.tool.name"],
                ): attrs.get("harness.tool.source")
                for attrs in tool_spans
            },
            {
                ("writer", "lookup"): "mcp",
                ("editor", "lookup"): "tool",
                ("writer", "delegate"): "subagent",
            },
        )
        self.assertTrue(all("harness.mcp.server" not in attrs for attrs in tool_spans))
        self.assertIs(lookup.metadata, inherited)
        self.assertEqual(inherited, {"owner": "fixture"})

    async def test_cancelled_model_start_before_budget_is_excluded_from_count(self):
        started = asyncio.Event()

        class PendingStart(AsyncCallbackHandler):
            run_inline = True

            async def on_chat_model_start(self, *args, **kwargs):
                started.set()
                await asyncio.Future()

        model = RecordingModel(
            responses=[AIMessage(content="Unused")], callbacks=[PendingStart()]
        )
        spans = InMemorySpanExporter()
        provider = TracerProvider()
        self.addCleanup(provider.shutdown)
        provider.add_span_processor(SimpleSpanProcessor(spans))
        with open_execution(
            create_agent(model),
            limits={"llm_calls": 0},
            tracer=provider.get_tracer("test"),
            logger=None,
        ) as agent:
            task = asyncio.create_task(agent.ainvoke({"messages": [("user", "Stop.")]}))
            try:
                await asyncio.wait_for(started.wait(), timeout=2)
            finally:
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
        self.assertEqual(model.requests, [])
        (root,) = (
            span
            for span in spans.get_finished_spans()
            if span.name == "harness.agent.run"
        )
        self.assertEqual(root.attributes["harness.outcome"], "cancelled")
        self.assertEqual(root.attributes["harness.model_calls"], 0)

    async def test_blocked_model_calls_are_excluded_from_executed_count(self):
        for limit in (0, 1, 2):
            with self.subTest(limit=limit):
                spans = InMemorySpanExporter()
                provider = TracerProvider()
                self.addCleanup(provider.shutdown)
                provider.add_span_processor(SimpleSpanProcessor(spans))
                logs = InMemoryLogRecordExporter()
                logger_provider = LoggerProvider()
                self.addCleanup(logger_provider.shutdown)
                logger_provider.add_log_record_processor(SimpleLogRecordProcessor(logs))
                child = RecordingModel(responses=[AIMessage(content="Changed")])
                first = tool_call("delegate", {"name": "editor", "task": "Edit."})
                if limit == 2:
                    first = AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": role,
                                "name": "delegate",
                                "args": {"name": role, "task": "Edit."},
                            }
                            for role in ("editor", "reviewer")
                        ],
                    )
                parent = RecordingModel(responses=[first])
                raw = create_agent(
                    parent,
                    middleware=[
                        SubagentsMiddleware(
                            [
                                SubagentSpec(role, "Edit", "Edit clearly.", model=child)
                                for role in ("editor", "reviewer")
                            ]
                        ),
                    ],
                )
                with (
                    open_execution(
                        raw,
                        limits={"llm_calls": limit},
                        tracer=provider.get_tracer("test"),
                        logger=logger_provider.get_logger("test"),
                    ) as agent,
                    self.assertRaises(CallLimitExceededError),
                ):
                    await agent.ainvoke({"messages": [("user", "Edit.")]})
                self.assertEqual(len(parent.requests), int(limit > 0))
                self.assertEqual(len(child.requests), int(limit > 1))
                records = [entry.log_record for entry in logs.get_finished_logs()]
                (finished,) = (
                    record
                    for record in records
                    if record.event_name == "harness.run.finished"
                )
                self.assertEqual(finished.attributes["harness.model_calls"], limit)
                self.assertEqual(finished.attributes["harness.outcome"], "blocked")
                (blocked,) = (
                    record
                    for record in records
                    if record.event_name == "harness.limit.blocked"
                )
                self.assertEqual(
                    blocked.attributes["harness.limit.dimension"], "llm_calls"
                )
                self.assertEqual(blocked.attributes["harness.limit.value"], limit)
                (attempt,) = (
                    span
                    for span in spans.get_finished_spans()
                    if span.attributes.get("langchain.run_id")
                    == blocked.attributes["langchain.run_id"]
                )
                self.assertEqual(attempt.attributes["harness.outcome"], "blocked")
                self.assertIs(attempt.attributes["harness.executed"], False)
                self.assertEqual(len(attempt.events), 1)
                self.assertEqual(attempt.events[0].name, "harness.limit.blocked")

    async def test_nested_stream_without_explicit_config_preserves_default_mode(self):
        provider = TracerProvider()
        self.addCleanup(provider.shutdown)
        observed = []
        for tracer in (None, provider.get_tracer("test")):
            agent = create_agent(RecordingModel(responses=[AIMessage(content="Done")]))
            with open_execution(agent, limits={}, tracer=tracer, logger=None) as graph:

                async def run_agent(state: MessagesState):
                    observed.append(
                        [tuple(chunk) async for chunk in graph.astream(state)]
                    )
                    return {}

                workflow = StateGraph(MessagesState)
                workflow.add_node("run_agent", run_agent)
                workflow.add_edge(START, "run_agent")
                await workflow.compile().ainvoke({"messages": [("user", "test")]})
        self.assertEqual(observed, [[("model",)], [("model",)]])

    async def test_explicit_none_and_default_stream_mode_still_instrument(self):
        provider = TracerProvider()
        self.addCleanup(provider.shutdown)
        spans = InMemorySpanExporter()
        provider.add_span_processor(SimpleSpanProcessor(spans))
        model = RecordingModel(responses=[AIMessage(content="Done")])
        with open_execution(
            create_agent(model),
            limits={},
            tracer=provider.get_tracer("test"),
            logger=None,
        ) as graph:
            # 显式 None 视同缺省,必须经插桩路径:模型被调用且产生根 Span。
            result = await graph.ainvoke(
                {"messages": [("user", "Hi")]}, stream_mode=None
            )
            self.assertEqual(result["messages"][-1].content, "Done")
            # 显式默认值同样经插桩(修复前会以重复关键字参数崩溃)。
            result = graph.invoke({"messages": [("user", "Hi")]}, stream_mode="values")
            self.assertEqual(result["messages"][-1].content, "Done")
        self.assertEqual(len(model.requests), 2)
        self.assertEqual(
            len(
                [
                    span
                    for span in spans.get_finished_spans()
                    if span.name == "harness.agent.run"
                ]
            ),
            2,
        )

    async def test_nested_stream_observes_its_own_namespace(self):
        provider = TracerProvider()
        self.addCleanup(provider.shutdown)
        logs = LoggerProvider()
        self.addCleanup(logs.shutdown)
        exporter = InMemoryLogRecordExporter()
        logs.add_log_record_processor(SimpleLogRecordProcessor(exporter))

        def report_error(state):
            return {
                "messages": [ToolMessage("Failed", status="error", tool_call_id="1")]
            }

        inner = StateGraph(MessagesState)
        inner.add_node("report_error", report_error)
        inner.add_edge(START, "report_error")
        with open_execution(
            inner.compile(),
            limits={},
            tracer=provider.get_tracer("test"),
            logger=logs.get_logger("test"),
        ) as graph:
            for options in ({"version": "v2"}, {"subgraphs": True}):
                received = []

                async def run_graph(
                    state: MessagesState,
                    config: RunnableConfig,
                    *,
                    options=options,
                    received=received,
                ):
                    for _ in range(2):
                        async for chunk in graph.astream(
                            state, config, stream_mode=["updates"], **options
                        ):
                            received.append(chunk)
                    return {}

                outer = StateGraph(MessagesState)
                outer.add_node("run_graph", run_graph)
                outer.add_edge(START, "run_graph")
                await outer.compile().ainvoke({"messages": [("user", "test")]})
                self.assertEqual(len(received), 2)
                self.assertEqual(
                    received[0]["type"] if "version" in options else received[0][1],
                    "updates",
                )
        records = [
            record.log_record.event_name for record in exporter.get_finished_logs()
        ]
        self.assertEqual(records.count("harness.tool.error_result"), 4)

    async def test_configured_model_identity_is_exported_for_adapters_missing_a_name(
        self,
    ):
        config = Path(self.enterContext(TemporaryDirectory())) / "global.yaml"
        config.write_text(
            "models:\n  default:\n    protocol: local-demo\n"
            "    model: gateway-model\n    provider: gateway-vendor\n",
            encoding="utf-8",
        )
        model = RecordingModel(
            responses=[
                AIMessage(
                    content="Hello",
                    response_metadata={"model": "resolved-model"},
                    usage_metadata={
                        "input_tokens": 7,
                        "output_tokens": 3,
                        "total_tokens": 10,
                    },
                )
            ]
        )
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        self.addCleanup(provider.shutdown)
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        app = create_app(config, tracer=provider.get_tracer("test"))
        self.enterContext(patch("server.app.DemoModel", return_value=model))
        async with (
            app.router.lifespan_context(app),
            AsyncClient(
                transport=ASGITransport(app=app), base_url="http://localhost"
            ) as client,
        ):
            session_id = (await client.post("/api/sessions")).json()["id"]
            response = await client.post(
                f"/api/sessions/{session_id}/run", json={"message": "Hello"}
            )
            self.assertEqual(response.status_code, 200)
            self.assertNotIn("event: error", response.text)

        (span,) = (s for s in exporter.get_finished_spans() if s.name == "gen_ai.chat")
        self.assertEqual(span.attributes["gen_ai.provider.name"], "gateway-vendor")
        self.assertEqual(
            span.attributes["langfuse.observation.metadata.provider"], "gateway-vendor"
        )
        self.assertEqual(span.attributes["gen_ai.request.model"], "gateway-model")
        self.assertEqual(span.attributes["gen_ai.response.model"], "resolved-model")
        self.assertEqual(
            span.attributes["langfuse.observation.model.name"], "gateway-model"
        )
        self.assertEqual(span.attributes["gen_ai.usage.total_tokens"], 10)

    async def test_workspace_exports_to_yaml_collector_with_environment_overrides(self):
        config = Path(self.enterContext(TemporaryDirectory())) / "global.yaml"
        config.write_text(
            (CONFIG_DIR / "demo.yaml").read_text(encoding="utf-8")
            + "\ntelemetry:\n  endpoint: http://collector.example.com:4318/\n"
            "  protocol: http/protobuf\n",
            encoding="utf-8",
        )

        for env, expected_urls in (
            (
                {},
                {
                    "http://collector.example.com:4318/v1/traces",
                    "http://collector.example.com:4318/v1/logs",
                },
            ),
            (
                {
                    "OTEL_EXPORTER_OTLP_ENDPOINT": "https://deployment.example.com/otlp",
                    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "https://traces.example.com/ingest",
                },
                {
                    "https://traces.example.com/ingest",
                    "https://deployment.example.com/otlp/v1/logs",
                },
            ),
            (
                {
                    "LANGFUSE_BASE_URL": "https://langfuse.example.com",
                    "LANGFUSE_PUBLIC_KEY": "pk-test",
                    "LANGFUSE_SECRET_KEY": "sk-test",
                },
                {
                    "https://langfuse.example.com/api/public/otel/v1/traces",
                    "http://collector.example.com:4318/v1/logs",
                },
            ),
        ):
            with (
                self.subTest(env=sorted(env)),
                patch.dict(os.environ, env, clear=True),
                patch("requests.sessions.Session.send") as send,
            ):
                response = Response()
                response.status_code = 200
                send.return_value = response
                app = create_app(config)
                async with (
                    app.router.lifespan_context(app),
                    AsyncClient(
                        transport=ASGITransport(app=app), base_url="http://localhost"
                    ) as client,
                ):
                    session_id = (await client.post("/api/sessions")).json()["id"]
                    result = await client.post(
                        f"/api/sessions/{session_id}/run", json={"message": "Hello"}
                    )
                    self.assertEqual(result.status_code, 200)
                    self.assertNotIn("event: error", result.text)

                self.assertEqual(
                    {call.args[0].url for call in send.call_args_list}, expected_urls
                )

    async def test_langfuse_exports_session_traces_without_collector(self):
        requests = []

        def receive(request, **_):
            requests.append(request)
            response = Response()
            response.status_code = 200
            return response

        env = {
            "LANGFUSE_BASE_URL": "https://langfuse.example.com/",
            "LANGFUSE_PUBLIC_KEY": "pk-test",
            "LANGFUSE_SECRET_KEY": "sk-test",
        }
        self.enterContext(patch.dict(os.environ, env, clear=True))
        self.enterContext(patch("requests.sessions.Session.send", side_effect=receive))
        app = create_app()
        async with (
            app.router.lifespan_context(app),
            AsyncClient(
                transport=ASGITransport(app=app), base_url="http://localhost"
            ) as client,
        ):
            session_id = (await client.post("/api/sessions")).json()["id"]
            response = await client.post(
                f"/api/sessions/{session_id}/run", json={"message": "Hello"}
            )
            self.assertEqual(response.status_code, 200, response.text)

        self.assertEqual(len(requests), 1)
        (request,) = requests
        self.assertEqual(
            request.url, "https://langfuse.example.com/api/public/otel/v1/traces"
        )
        self.assertEqual(request.headers["Authorization"], "Basic cGstdGVzdDpzay10ZXN0")
        self.assertEqual(request.headers["x-langfuse-ingestion-version"], "4")
        self.assertEqual(request.headers["Content-Type"], "application/x-protobuf")
        payload = ExportTraceServiceRequest.FromString(request.body)
        spans = [
            span
            for resource in payload.resource_spans
            for scope in resource.scope_spans
            for span in scope.spans
        ]
        self.assertIn("harness.agent.run", {span.name for span in spans})
        self.assertIn("gen_ai.chat", {span.name for span in spans})
        self.assertEqual(
            {
                attr.value.string_value
                for span in spans
                for attr in span.attributes
                if attr.key == "langfuse.session.id"
            },
            {session_id},
        )

    async def test_session_records_messages_tools_and_interrupt_resumes(self):
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        self.addCleanup(provider.shutdown)
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        log_exporter = InMemoryLogRecordExporter()
        logs = LoggerProvider()
        self.addCleanup(logs.shutdown)
        logs.add_log_record_processor(SimpleLogRecordProcessor(log_exporter))
        app = create_app(
            tracer=provider.get_tracer("test"), telemetry_logger=logs.get_logger("test")
        )
        async with (
            app.router.lifespan_context(app),
            AsyncClient(
                transport=ASGITransport(app=app), base_url="http://localhost"
            ) as client,
        ):
            thread_id = (await client.post("/api/sessions")).json()["id"]
            path = f"/api/sessions/{thread_id}/run"

            async def submit(**body):
                response = await client.post(path, json=body)
                self.assertEqual(response.status_code, 200, response.text)
                return json.loads(response.text.strip().splitlines()[-1][6:])

            await submit(message="session marker")
            (approval,) = (await submit(message="计算 2 + 2"))["pending"]
            await submit(resume={approval["id"]: {"type": "approve"}})
            (question,) = (await submit(message="帮我制定一份学习计划"))["pending"]
            await submit(resume={question["id"]: {"answer": "Python"}})
            (rejected,) = (await submit(message="计算 3 + 3"))["pending"]
            await submit(resume={rejected["id"]: {"type": "reject"}})

        spans = exporter.get_finished_spans()
        roots = [span for span in spans if span.name == "harness.agent.run"]
        self.assertEqual(len(roots), 7)
        self.assertEqual(len({span.context.trace_id for span in roots}), 7)
        self.assertEqual(
            [span.attributes["harness.outcome"] for span in roots],
            ["ok", "interrupted", "ok", "interrupted", "ok", "interrupted", "ok"],
        )
        self.assertEqual(
            {span.attributes["langfuse.session.id"] for span in spans}, {thread_id}
        )
        for suspended, resumed, event in (
            (roots[1], roots[2], approval),
            (roots[3], roots[4], question),
            (roots[5], roots[6], rejected),
        ):
            self.assertEqual(
                suspended.attributes["harness.turn.id"],
                resumed.attributes["harness.turn.id"],
            )
            self.assertIn(event["id"], resumed.attributes["langfuse.observation.input"])
            self.assertIn(
                event["id"], suspended.attributes["langfuse.observation.output"]
            )
        tools = [span for span in spans if span.name == "harness.tool.call"]
        self.assertTrue(
            any(span.attributes["gen_ai.tool.name"] == "calculate" for span in tools)
        )
        self.assertTrue(
            any(
                span.attributes["gen_ai.tool.name"] == "ask_clarification"
                for span in tools
            )
        )
        models = [span for span in spans if span.name == "gen_ai.chat"]
        self.assertTrue(
            any(
                "session marker" in span.attributes["langfuse.observation.input"]
                for span in models
            )
        )
        self.assertIn("Python", roots[4].attributes["langfuse.observation.output"])
        rejected_output = json.loads(
            roots[-1].attributes["langfuse.observation.output"]
        )
        (error_result,) = rejected_output["tool_errors"]
        self.assertEqual(error_result["name"], "calculate")
        self.assertEqual(error_result["status"], "error")
        records = [item.log_record for item in log_exporter.get_finished_logs()]
        finished = [
            record for record in records if record.event_name == "harness.run.finished"
        ]
        self.assertEqual(
            {(record.trace_id, record.span_id) for record in finished},
            {(span.context.trace_id, span.context.span_id) for span in roots},
        )
        for record in finished:
            self.assertEqual(record.attributes["harness.thread.id"], thread_id)

    async def test_tuple_stream_mode_preserves_unlabeled_update_chunks(self):
        provider = TracerProvider()
        self.addCleanup(provider.shutdown)
        app = create_app(tracer=provider.get_tracer("test"))
        async with app.router.lifespan_context(app):
            graph = app.state.graph.with_config(
                configurable={"thread_id": "tuple-stream"}
            )
            updates = [
                chunk
                async for chunk in graph.astream(
                    {"messages": [("user", "test")]}, stream_mode=("updates",)
                )
            ]
        self.assertTrue(updates)
        self.assertTrue(all(isinstance(chunk, dict) for chunk in updates))

    async def test_nested_stream_defaults_to_state_values_with_telemetry(self):
        provider = TracerProvider()
        self.addCleanup(provider.shutdown)
        agent = create_agent(RecordingModel(responses=[AIMessage(content="Done")]))
        chunks = []
        with open_execution(
            agent, limits={}, tracer=provider.get_tracer("test"), logger=None
        ) as graph:

            async def run_agent(state: MessagesState, config: RunnableConfig) -> dict:
                async for chunk in graph.astream(state, config):
                    chunks.append(chunk)
                return {}

            workflow = StateGraph(MessagesState)
            workflow.add_node("run_agent", run_agent)
            workflow.add_edge(START, "run_agent")
            await workflow.compile().ainvoke({"messages": [("user", "test")]})

        self.assertTrue(chunks)
        self.assertTrue(all("messages" in chunk for chunk in chunks), chunks)
        self.assertEqual(chunks[-1]["messages"][-1].content, "Done")


class RedactionUnitTests(IsolatedAsyncioTestCase):
    """脱敏是凭据防泄露的最后防线,直接钉住 _payload/_redact_json 的行为。"""

    def test_sensitive_keys_are_dropped_across_case_and_separator_variants(self):
        from harness.community.telemetry import payload, sensitive_key

        for key in (
            "api_key",
            "apiKey",
            "API-KEY",
            "x-api-key",
            "password",
            "PASSWORD",
            "user-password",
            "secret",
            "secrets",
            "secret_key",
            "secretKey",
            "secret_token",
            "passwd",
            "session_token",
            "aws_credentials",
            "authorization",
            "Proxy-Authorization",
            "cookie",
            "Set-Cookie",
        ):
            self.assertTrue(sensitive_key(key), key)
        # 形近但无敏感含义的键必须保留。
        for key in ("keyboard", "keys", "authorize", "cookiejar_enabled", "tokenizer"):
            self.assertFalse(sensitive_key(key), key)

        payload = payload(
            {"API_KEY": "k1", "nested": {"user-password": "k2", "keep": 1}}
        )
        self.assertEqual(payload, {"nested": {"keep": 1}})

    def test_nested_structures_and_lists_are_redacted_recursively(self):
        from harness.community.telemetry import payload

        payload = payload(
            {
                "safe": [
                    {"token": "x", "inner": [{"secret": "y"}, (1, "note", "z")]}
                ],
                "deep": {"deeper": {"deep_password": "v"}},
            }
        )
        # 契约:只按键名脱敏,列表/元组中的字符串值不扫描。
        self.assertEqual(
            payload,
            {"safe": [{"inner": [{}, [1, "note", "z"]]}], "deep": {"deeper": {}}},
        )

    def test_non_string_keys_are_dropped(self):
        from harness.community.telemetry import payload

        self.assertEqual(payload({1: "a", "b": 2}), {"b": 2})

    def test_stringified_json_is_redacted_and_reserialized(self):
        from harness.community.telemetry import redact_json

        redacted = redact_json('{"query": "hi", "api_key": "sk-123"}')
        self.assertIsInstance(redacted, str)
        self.assertNotIn("sk-123", redacted)
        self.assertEqual(json.loads(redacted), {"query": "hi"})

        # 列表形态与嵌套同样处理。
        list_redacted = redact_json('[{"secret": "s"}, {"plain": 1}]')
        self.assertEqual(json.loads(list_redacted), [{}, {"plain": 1}])

        # 非 JSON、非法 JSON 与无敏感内容的 JSON 原样返回。
        self.assertEqual(redact_json("plain text"), "plain text")
        self.assertEqual(redact_json('{"api_key": broken'), '{"api_key": broken')
        self.assertEqual(redact_json('{"plain": 1}'), '{"plain": 1}')

    def test_unserializable_objects_are_replaced_by_type_names(self):
        from harness.community.telemetry import payload

        class Opaque:
            pass

        self.assertEqual(payload(Opaque()), {"omitted_type": "Opaque"})
        self.assertEqual(payload({"k": Opaque()}), {"k": {"omitted_type": "Opaque"}})

    def test_messages_redact_tool_results_and_invalid_tool_call_args(self):
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

        from harness.community.telemetry import payload

        tool_message = ToolMessage(
            content='{"db_password": "p", "rows": [1]}', tool_call_id="call-1"
        )
        payload = payload(
            [
                HumanMessage("hello"),
                AIMessage(
                    content="",
                    tool_calls=[{"name": "t", "args": {"q": 1}, "id": "call-1"}],
                    invalid_tool_calls=[
                        {
                            "name": "t",
                            "args": '{"api_key": "leak"}',
                            "id": "call-2",
                            "error": None,
                        }
                    ],
                ),
                tool_message,
            ]
        )
        self.assertEqual(payload[0]["role"], "human")
        # 工具结果内容被重新序列化且不含敏感值。
        self.assertEqual(json.loads(payload[2]["content"]), {"rows": [1]})
        # 无效工具调用的参数同样脱敏。
        self.assertEqual(
            json.loads(payload[1]["invalid_tool_calls"][0]["args"]), {}
        )
        # 正常工具调用的参数结构保留。
        self.assertEqual(payload[1]["tool_calls"][0]["args"], {"q": 1})


class _RecordingLogger:
    """记录 emit 调用的假 Logger,供事件断言。"""

    def __init__(self):
        self.calls = []

    def emit(self, **kwargs):
        self.calls.append(kwargs)


class _ExplodingMapping(Mapping):
    """isinstance Mapping 但任何读取都抛错的载荷,模拟观测路径内部故障。"""

    def __len__(self):
        return 1

    def __iter__(self):
        yield "boom"

    def __getitem__(self, key):
        raise RuntimeError("boom")


class CaptureIsolationTests(IsolatedAsyncioTestCase):
    """钉住 D4-004/D4-005 修复行为:采集异常只降级、capture_failed 限频上报。"""

    def _telemetry(self, logger, provider):
        from harness.community.telemetry import ExecutionTelemetry

        return ExecutionTelemetry(
            provider.get_tracer("test"), logger, "writer", {"messages": []}, {}
        )

    def test_observe_update_failure_is_isolated_and_rate_limited(self):
        provider = TracerProvider()
        self.addCleanup(provider.shutdown)
        logger = _RecordingLogger()
        telemetry = self._telemetry(logger, provider)
        # 观测失败不向外传播,且发出 capture_failed 事件(负初值保证首次必上报)。
        telemetry.observe_update(_ExplodingMapping())
        telemetry.observe_update(_ExplodingMapping())
        self.assertEqual(
            [call["event_name"] for call in logger.calls],
            ["harness.run.started", "harness.telemetry.capture_failed"],
        )
        (event,) = [
            call
            for call in logger.calls
            if call["event_name"] == "harness.telemetry.capture_failed"
        ]
        self.assertEqual(event["attributes"]["harness.capture.stage"], "observe_update")
        self.assertEqual(event["attributes"]["harness.capture.error"], "RuntimeError")

    async def test_astream_events_routes_through_instrumentation(self):
        # 钉住 astream_events 仅经 self.astream 消费事件的假设:预算与遥测
        # 必须生效(见 execution.py 兼容垫片区注释),上游改变消费路径时先在这里失败。
        provider = TracerProvider()
        self.addCleanup(provider.shutdown)
        spans = InMemorySpanExporter()
        provider.add_span_processor(SimpleSpanProcessor(spans))
        model = RecordingModel(responses=[AIMessage(content="Done")])
        with open_execution(
            create_agent(model),
            limits={},
            tracer=provider.get_tracer("test"),
            logger=None,
        ) as graph:
            events = [
                event
                async for event in graph.astream_events(
                    {"messages": [("user", "Hi")]}, version="v2"
                )
            ]
        self.assertTrue(events)
        self.assertEqual(len(model.requests), 1)
        self.assertTrue(
            any(
                span.name == "harness.agent.run"
                for span in spans.get_finished_spans()
            )
        )

    def test_oversize_output_is_truncated_with_bounded_preview(self):
        from uuid import uuid4

        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        self.addCleanup(provider.shutdown)
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        telemetry = self._telemetry(_RecordingLogger(), provider)
        run_id = uuid4()
        telemetry.on_tool_start(
            {"name": "report"}, "", run_id=run_id, parent_run_id=telemetry.callback_id
        )
        # JSON 序列化 + UTF-8 编码后远超 16 KiB 的工具输出。
        telemetry.on_tool_end({"text": "字" * 20000}, run_id=run_id)
        (tool_span,) = exporter.get_finished_spans()
        self.assertEqual(tool_span.name, "harness.tool.call")
        self.assertEqual(
            tool_span.attributes["harness.payload.output.status"], "truncated"
        )
        self.assertEqual(
            tool_span.attributes["harness.payload.output.reason"],
            "inline_limit_exceeded",
        )
        self.assertGreater(
            tool_span.attributes["harness.payload.output.size_bytes"], 16384
        )
        preview = tool_span.attributes["langfuse.observation.output"]
        self.assertLessEqual(len(preview.encode("utf-8")), 16384)
