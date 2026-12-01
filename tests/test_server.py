import asyncio
import json
from contextlib import AsyncExitStack
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from httpx import ASGITransport, AsyncClient
from langchain_core.messages import AIMessage

from server.app import create_app


class ServerTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        stack = await self.enterAsyncContext(AsyncExitStack())
        self.app = create_app()
        await stack.enter_async_context(self.app.router.lifespan_context(self.app))
        self.client = await stack.enter_async_context(
            AsyncClient(
                transport=ASGITransport(app=self.app), base_url="http://localhost"
            )
        )

    async def create_session(self):
        response = await self.client.post("/api/sessions")
        self.assertEqual(response.status_code, 201)
        return f"/api/sessions/{response.json()['id']}"

    async def run_agent(self, session, **body):
        response = await self.client.post(f"{session}/run", json=body)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("text/event-stream", response.headers["content-type"])
        events = [
            (frame.splitlines()[0][7:], json.loads(frame.splitlines()[1][6:]))
            for frame in response.text.strip().split("\n\n")
        ]
        self.assertEqual(events[-1][0], "state", events)
        return events

    async def test_streams_and_remembers_messages_in_their_session(self):
        session = await self.create_session()
        other = await self.create_session()
        events = await self.run_agent(session, message="项目代号是松林")
        self.assertGreater(len([event for event, _ in events if event == "delta"]), 1)
        state = (await self.run_agent(session, message="我上一条说了什么？"))[-1][1]
        self.assertEqual(len(state["messages"]), 4)
        self.assertIn("项目代号是松林", state["messages"][-1]["text"])
        self.assertEqual((await self.client.get(other)).json()["messages"], [])

    async def test_approval_can_only_resume_the_current_interrupt(self):
        session = await self.create_session()
        state = (await self.run_agent(session, message="计算 (24 + 8) / 4"))[-1][1]
        (pending,) = state["pending"]
        self.assertEqual(pending["type"], "tool_approval")
        self.assertEqual(pending["name"], "calculate")
        self.assertFalse(any(item["role"] == "tool" for item in state["messages"]))
        response = await self.client.post(
            f"{session}/run", json={"resume": {"stale": {"type": "approve"}}}
        )
        self.assertEqual(response.status_code, 409)
        response = await self.client.post(
            f"{session}/run", json={"resume": {pending["id"]: {"answer": "yes"}}}
        )
        self.assertEqual(response.status_code, 422)
        state = (
            await self.run_agent(session, resume={pending["id"]: {"type": "approve"}})
        )[-1][1]
        self.assertEqual(state["pending"], [])
        self.assertTrue(any(item["text"] == "8.0" for item in state["messages"]))

    async def test_rejected_tool_is_exposed_as_an_error_result(self):
        session = await self.create_session()
        (pending,) = (await self.run_agent(session, message="计算 2 + 2"))[-1][1][
            "pending"
        ]
        state = (
            await self.run_agent(session, resume={pending["id"]: {"type": "reject"}})
        )[-1][1]
        (tool,) = [item for item in state["messages"] if item["role"] == "tool"]
        self.assertEqual(tool["status"], "error")
        self.assertEqual(state["pending"], [])

    async def test_blank_clarification_keeps_the_question_available(self):
        session = await self.create_session()
        state = (await self.run_agent(session, message="帮我制定一份学习计划"))[-1][1]
        (pending,) = state["pending"]
        self.assertEqual(pending["type"], "clarification")
        response = await self.client.post(
            f"{session}/run", json={"resume": {pending["id"]: {"answer": "  "}}}
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual((await self.client.get(session)).json()["pending"], [pending])
        state = (
            await self.run_agent(session, resume={pending["id"]: {"answer": "Python"}})
        )[-1][1]
        self.assertEqual(state["pending"], [])
        self.assertIn("Python", state["messages"][-1]["text"])

    async def test_serves_the_workspace_and_assets(self):
        response = await self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn('lang="zh-CN"', response.text)
        self.assertEqual((await self.client.get("/static/app.js")).status_code, 200)

    async def test_welcome_time_prompt_runs_the_shanghai_time_tool(self):
        session = await self.create_session()
        state = (await self.run_agent(session, message="上海现在几点？"))[-1][1]
        (tool,) = [item for item in state["messages"] if item["role"] == "tool"]
        self.assertEqual(tool["name"], "current_time")
        self.assertTrue(tool["text"].endswith("+08:00"))

    async def test_disconnect_closes_the_graph_stream_and_releases_the_session(self):
        session = await self.create_session()
        sending = asyncio.Event()
        closed = asyncio.Event()

        async def stream(*args, **kwargs):
            try:
                yield AIMessage(content="Partial reply"), {"langgraph_node": "model"}
            finally:
                closed.set()

        first_receive = True

        async def receive():
            nonlocal first_receive
            if first_receive:
                first_receive = False
                return {"type": "http.request", "body": b'{"message":"test"}'}
            await sending.wait()
            return {"type": "http.disconnect"}

        async def send(event):
            if event["type"] == "http.response.body":
                sending.set()
                await asyncio.Future()

        scope = {
            "type": "http",
            "asgi": {"spec_version": "2.3"},
            "method": "POST",
            "path": f"{session}/run",
            "headers": [
                (b"host", b"localhost"),
                (b"content-type", b"application/json"),
            ],
            "query_string": b"",
        }
        with patch.object(self.app.state.graph, "astream", stream):
            await asyncio.wait_for(self.app(scope, receive, send), timeout=3)
            self.assertTrue(closed.is_set())
        self.assertFalse((await self.client.get(session)).json()["busy"])
