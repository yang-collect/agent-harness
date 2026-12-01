import json
import os
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from httpx import ASGITransport, AsyncClient
from langchain.agents import create_agent
from langchain_core.messages import AIMessage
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

from harness.agents.execution import open_execution
from server.app import create_app
from tests.helpers import RecordingModel


class SessionTelemetryTests(IsolatedAsyncioTestCase):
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
