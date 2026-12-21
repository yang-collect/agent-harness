import asyncio
import json
import multiprocessing
import os
import signal
import socket
import subprocess
import sys
from contextlib import AsyncExitStack, asynccontextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import uvicorn
from httpx import ASGITransport, AsyncClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from harness.agents.definition import _BUILTIN_TOOLS
from harness.documents import AttachmentText
from server.app import create_app
from server.chat_messages import ChatAttachment, chat_attachment_message


def parse_events(chunk):
    return [
        (frame.splitlines()[0][7:], json.loads(frame.splitlines()[1][6:]))
        for frame in chunk.strip().split("\n\n")
    ]


def message_stream(stream):
    async def tagged(*args, **kwargs):
        async for pair in stream(*args, **kwargs):
            yield "messages", pair

    return tagged


@dataclass(frozen=True)
class CliWorkerFixture:
    root: Path
    mode: str

    def build_pipeline(self):
        # main.py 在父进程调用 build_pipeline() 得到服务 API 用的 documents 管道,
        # worker 子进程则在 _run_worker 里再次调用,得到只跑 run_once 的管道;
        # 同一 fixture 要满足两种契约,故按进程名分叉返回不同的桩。
        if multiprocessing.current_process().name == "MainProcess":
            return SimpleNamespace(
                list_documents=lambda *_: [{"id": "published"}],
                submit=lambda *_: None,
                reprocess=lambda *_: None,
                max_source_bytes=1024,
                close=lambda: (self.root / "parent-closed").touch(),
            )
        (self.root / "worker-pid").write_text(str(os.getpid()), encoding="ascii")
        if self.mode == "startup-failure":
            raise ValueError("private connection string")
        if self.mode == "startup-timeout":
            Event().wait()
        return SimpleNamespace(
            run_once=self.run_once, close=lambda: (self.root / "closed").touch()
        )

    def run_once(self):
        if self.mode == "crash":
            raise RuntimeError("private response")
        if self.mode == "stubborn-adapter":
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import os, signal, sys\n"
                        "from pathlib import Path\n"
                        "from threading import Event\n"
                        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                        "Path(sys.argv[1]).write_text(str(os.getpid()))\n"
                        "Event().wait()\n"
                    ),
                    str(self.root / "adapter-pid"),
                ],
                check=True,
            )
        if self.mode == "stuck":
            if os.name == "posix":
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                child = subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        "from threading import Event; Event().wait()",
                    ]
                )
                (self.root / "adapter-pid").write_text(str(child.pid), encoding="ascii")
                (self.root / "polling").touch()
                # 子进程组的终止信号先结束适配器，worker 留待强制终止。
                child.wait()
            else:
                (self.root / "polling").touch()
            Event().wait()
        (self.root / "polling").touch()
        return False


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

    async def stream_run(self, path, send, app=None):
        async def receive():
            if not request_received.is_set():
                request_received.set()
                return {"type": "http.request", "body": b'{"message":"test"}'}
            await asyncio.Future()

        request_received = asyncio.Event()
        scope = {
            "type": "http",
            "asgi": {"spec_version": "2.4"},
            "method": "POST",
            "path": f"{path}/run",
            "headers": [
                (b"host", b"localhost"),
                (b"content-type", b"application/json"),
            ],
            "query_string": b"",
        }
        await asyncio.wait_for((app or self.app)(scope, receive, send), timeout=3)

    async def create_session(self):
        response = await self.client.post("/api/sessions")
        self.assertEqual(response.status_code, 201)
        return f"/api/sessions/{response.json()['id']}"

    async def run_agent(self, session, **body):
        response = await self.client.post(f"{session}/run", json=body)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("text/event-stream", response.headers["content-type"])
        events = parse_events(response.text)
        self.assertEqual(events[-1][0], "state", events)
        return events

    async def test_streams_and_remembers_messages_in_their_session(self):
        session = await self.create_session()
        other = await self.create_session()
        events = await self.run_agent(session, message="项目代号是松林")
        self.assertEqual(
            "".join(data["text"] for event, data in events if event == "delta"),
            events[-1][1]["messages"][-1]["text"],
        )
        state = (await self.run_agent(session, message="我上一条说了什么？"))[-1][1]
        self.assertEqual(len(state["messages"]), 4)
        self.assertIn("项目代号是松林", state["messages"][-1]["text"])
        self.assertEqual((await self.client.get(other)).json()["messages"], [])

    async def test_summary_preserves_display_history_and_attachment_versions(self):
        pipeline = SimpleNamespace(
            run_once=lambda: False,
            read_attachment_text=lambda *args, **kwargs: AttachmentText(
                "附件", "附件正文", False
            ),
        )
        attachment = {"document_id": "a" * 32, "generation": "original"}
        with TemporaryDirectory() as directory:
            config = Path(directory) / "agent.yaml"
            config.write_text(
                "model: default\nsummary:\n  trigger: {unit: messages, value: 2}\n"
                "  keep: {unit: messages, value: 1}\n",
                encoding="utf-8",
            )
            app = create_app(agent_config=config, documents=pipeline)
            async with (
                app.router.lifespan_context(app),
                AsyncClient(
                    transport=ASGITransport(app=app), base_url="http://localhost"
                ) as client,
            ):
                session = (await client.post("/api/sessions")).json()["id"]
                path = f"/api/sessions/{session}"
                for body in (
                    {"message": "第一条", "attachments": [attachment]},
                    {"message": "第二条"},
                    {"message": "第三条"},
                ):
                    response = await client.post(f"{path}/run", json=body)
                    self.assertEqual(response.status_code, 200, response.text)
                state = (await client.get(path)).json()
                graph_state = await app.state.graph.aget_state(
                    {"configurable": {"thread_id": session}}
                )
        self.assertTrue(
            any(
                message.additional_kwargs.get("lc_source") == "summarization"
                for message in graph_state.values["messages"]
            )
        )
        self.assertEqual(parse_events(response.text)[-1], ("state", state))
        users = [message for message in state["messages"] if message["role"] == "user"]
        self.assertEqual(
            [message["text"] for message in users], ["第一条", "第二条", "第三条"]
        )
        self.assertEqual(users[0]["attachments"], [{**attachment, "title": "附件"}])

    async def test_demo_remembers_an_attachment_only_message(self):
        pipeline = SimpleNamespace(
            run_once=lambda: False,
            read_attachment_text=lambda *args, **kwargs: AttachmentText(
                "Guide.pdf", "Attachment body", False
            ),
        )
        app = create_app(documents=pipeline)
        attachment = {"document_id": "b" * 32, "generation": "one"}
        async with (
            app.router.lifespan_context(app),
            AsyncClient(
                transport=ASGITransport(app=app), base_url="http://localhost"
            ) as client,
        ):
            session = (await client.post("/api/sessions")).json()["id"]
            path = f"/api/sessions/{session}"
            await client.post(f"{path}/run", json={"attachments": [attachment]})
            await client.post(f"{path}/run", json={"message": "上一条是什么？"})
            messages = (await client.get(path)).json()["messages"]
        self.assertEqual(messages[0]["text"], "")
        self.assertEqual(
            messages[0]["attachments"], [{**attachment, "title": "Guide.pdf"}]
        )
        self.assertIn("Guide.pdf", messages[-1]["text"])

    def test_attachment_message_distributes_remaining_budget_and_preserves_references(
        self,
    ):
        received = []

        def read(scope, document, generation, *, max_chars):
            received.append((scope, document, generation, max_chars))
            body = "短正文" if generation == "first" else "😀" * 50_000
            return AttachmentText(generation, body[:max_chars], len(body) > max_chars)

        attachments = [
            ChatAttachment(document_id="a" * 32, generation=generation)
            for generation in ("first", "second", "third")
        ]
        message = chat_attachment_message(
            SimpleNamespace(read_attachment_text=read),
            None,
            [*attachments, attachments[0]],
        )
        # 期望值由配额均分推得:总预算 48_000 字符,3 个附件先各得 48_000//3=16_000;
        # 第一个附件实际只读到 3 个字符,剩余 47_997 对半取整为 23_998 与 23_999。
        self.assertEqual([call[-1] for call in received], [16_000, 23_998, 23_999])
        self.assertEqual(message.text.count("😀") + len("短正文"), 48_000)
        self.assertEqual(message.text.count("[附件正文已截取]"), 2)
        self.assertEqual(
            message.response_metadata["workspace_attachments"],
            [{**item.model_dump(), "title": item.generation} for item in attachments],
        )

    async def test_chat_attachment_without_document_service_returns_503(self):
        session = (await self.client.post("/api/sessions")).json()["id"]
        response = await self.client.post(
            f"/api/sessions/{session}/run",
            json={
                "attachments": [{"document_id": "a" * 32, "generation": "unavailable"}]
            },
        )
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"]["code"], "attachments_unavailable")
        self.assertIn("文档服务尚未启用", response.json()["detail"]["message"])

    async def test_queued_document_submit_rechecks_worker_before_writing(self):
        worker_stopped = Event()
        queued = asyncio.Event()
        release = asyncio.Event()
        writes = []

        @asynccontextmanager
        async def poll():
            yield worker_stopped

        async def delay_write(fn, *args, **kwargs):
            queued.set()
            await release.wait()
            return fn(*args, **kwargs)

        pipeline = SimpleNamespace(
            max_source_bytes=1024, submit=lambda *args: writes.append(args)
        )
        app = create_app(documents=pipeline, document_worker=poll)
        with patch("server.documents.run_in_threadpool", delay_write):
            async with (
                app.router.lifespan_context(app),
                AsyncClient(
                    transport=ASGITransport(app=app), base_url="http://localhost"
                ) as client,
            ):
                request = asyncio.create_task(
                    client.post(
                        "/api/documents/local/default",
                        json={
                            "kind": "manual",
                            "title": "Guide",
                            "body": "content",
                            "request_key": "one",
                        },
                    )
                )
                try:
                    await asyncio.wait_for(queued.wait(), timeout=2)
                    worker_stopped.set()
                finally:
                    release.set()
                    response = await request
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"]["code"], "worker_unavailable")
        self.assertEqual(writes, [])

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

    async def test_retry_keeps_one_committed_user_message(self):
        session = await self.create_session()
        from server.demo import DemoModel

        with (
            patch.object(
                DemoModel, "_reply", side_effect=RuntimeError("first attempt")
            ),
            self.assertLogs("server.sessions", level="ERROR"),
        ):
            failed = (await self.run_agent(session, message="保留这条问题"))[-1][1]
        self.assertTrue(failed["can_retry"])
        self.assertEqual(failed["messages"], [{"role": "user", "text": "保留这条问题"}])
        repaired = (await self.run_agent(session, retry=True))[-1][1]
        self.assertFalse(repaired["can_retry"])
        self.assertEqual(
            [item["text"] for item in repaired["messages"] if item["role"] == "user"],
            ["保留这条问题"],
        )

    async def test_display_replaces_tool_output_by_id_after_context_compaction(self):
        session = await self.create_session()
        user = HumanMessage(id="previous", content="Earlier")
        tool = ToolMessage("Long result", id="tool", tool_call_id="one", name="lookup")
        summary = HumanMessage(
            id="summary",
            content="Internal summary",
            additional_kwargs={"lc_source": "summarization"},
        )

        async def stream(*args, **kwargs):
            yield "values", {"messages": [user, tool]}
            yield (
                "values",
                {
                    "messages": [
                        summary,
                        tool.model_copy(update={"content": "Short result"}),
                    ]
                },
            )

        with patch.object(self.app.state.graph, "astream", stream):
            state = (await self.run_agent(session, message="Continue"))[-1][1]
        self.assertEqual(
            [item["text"] for item in state["messages"]], ["Earlier", "Short result"]
        )
        self.assertEqual((await self.client.get(session)).json(), state)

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
        self.assertEqual(response.headers["cache-control"], "no-cache")
        self.assertRegex(response.text, r'src="/static/app\.js\?v=\d+"')

        script = await self.client.get("/static/app.js")
        self.assertEqual(script.status_code, 200)
        self.assertEqual(script.headers["cache-control"], "no-cache")
        cached = await self.client.get(
            "/static/app.js", headers={"If-None-Match": script.headers["etag"]}
        )
        self.assertEqual(cached.status_code, 304)
        self.assertEqual(cached.headers["cache-control"], "no-cache")

    async def test_welcome_time_prompt_runs_the_shanghai_time_tool(self):
        session = await self.create_session()
        state = (await self.run_agent(session, message="上海现在几点？"))[-1][1]
        (tool,) = [item for item in state["messages"] if item["role"] == "tool"]
        self.assertEqual(tool["name"], "current_time")
        self.assertTrue(tool["text"].endswith("+08:00"))

    async def test_sse_flushes_a_batch_while_the_agent_waits_for_more_output(self):
        session = await self.create_session()
        flushed = asyncio.Event()
        loop = asyncio.get_running_loop()
        start = None
        writes = []

        async def stream(*args, **kwargs):
            nonlocal start
            start = loop.time()
            for message_id, content in (
                ("first", "甲"),
                ("first", "乙"),
                ("first", "丙"),
                ("second", "丁"),
                ("first", "戊"),
            ):
                yield (
                    AIMessage(id=message_id, content=content),
                    {"langgraph_node": "model"},
                )
            await flushed.wait()
            yield AIMessage(id="second", content="己"), {"langgraph_node": "model"}

        async def send(event):
            if event.get("body"):
                if len(writes) == 1:
                    # 默认 flush 间隔 50ms(DEFAULT_SSE_FLUSH_INTERVAL_MS):
                    # 第二次写出距首条须 ≥ 0.04s,证明批量 flush 确实等到了间隔,
                    # 而非逐条立即写出。
                    self.assertGreaterEqual(loop.time() - start, 0.04)
                writes.append(parse_events(event["body"].decode()))
                if len(writes) == 2:
                    flushed.set()

        with patch.object(self.app.state.graph, "astream", message_stream(stream)):
            try:
                await self.stream_run(session, send)
            finally:
                flushed.set()
        first, batch, tail, final = writes
        self.assertEqual(first, [("delta", {"id": "first", "text": "甲"})])
        self.assertEqual(
            batch,
            [
                ("delta", {"id": "first", "text": "乙丙"}),
                ("delta", {"id": "second", "text": "丁"}),
                ("delta", {"id": "first", "text": "戊"}),
            ],
        )
        self.assertEqual(tail, [("delta", {"id": "second", "text": "己"})])
        self.assertEqual(final[0][0], "state")
        self.assertFalse(final[0][1]["busy"])

    async def test_sse_writes_first_delta_and_flushes_at_four_kibibytes(self):
        app = create_app(sse_flush_interval_ms=10_000)
        first_sent = asyncio.Event()
        batch_sent = asyncio.Event()
        writes = []

        async def stream(*args, **kwargs):
            metadata = {"langgraph_node": "model"}
            yield AIMessage(id="message", content="开头"), metadata
            await first_sent.wait()
            # 「界」的 UTF-8 编码占 3 字节:683*3 + 682*3 + 1 = 4096,恰好凑满
            # _SSE_FLUSH_BYTES(4KiB),验证按字节而非字符数触发合并 flush。
            for content in ("界" * 683, "界" * 682, "x"):
                yield AIMessage(id="message", content=content), metadata
            await batch_sent.wait()

        async def send(event):
            if event.get("body"):
                writes.append(parse_events(event["body"].decode()))
                if len(writes) == 1:
                    first_sent.set()
                elif len(writes) == 2:
                    batch_sent.set()

        async with app.router.lifespan_context(app):
            session_id = app.state.sessions.create()["id"]
            with patch.object(app.state.graph, "astream", message_stream(stream)):
                try:
                    await self.stream_run(f"/api/sessions/{session_id}", send, app)
                finally:
                    first_sent.set()
                    batch_sent.set()
        first, batch, final = writes
        self.assertEqual(first, [("delta", {"id": "message", "text": "开头"})])
        self.assertEqual(
            batch, [("delta", {"id": "message", "text": "界" * 1365 + "x"})]
        )
        self.assertEqual(final[0][0], "state")

    async def test_sse_heartbeats_during_idle_agent_execution(self):
        session = await self.create_session()
        before_delta = asyncio.Event()
        after_delta = asyncio.Event()
        writes = []

        async def stream(*args, **kwargs):
            await before_delta.wait()
            yield AIMessage(id="message", content="开始"), {"langgraph_node": "model"}
            await after_delta.wait()

        async def send(event):
            if event.get("body"):
                writes.append(event["body"].decode())
                if len(writes) == 1:
                    before_delta.set()
                elif len(writes) == 3:
                    after_delta.set()

        with (
            patch("server.app._SSE_HEARTBEAT_SECONDS", 0.02),
            patch.object(self.app.state.graph, "astream", message_stream(stream)),
        ):
            try:
                await self.stream_run(session, send)
            finally:
                before_delta.set()
                after_delta.set()
        first_heartbeat, delta, second_heartbeat, final = writes
        self.assertEqual(first_heartbeat, ": keep-alive\n\n")
        self.assertEqual(
            parse_events(delta), [("delta", {"id": "message", "text": "开始"})]
        )
        self.assertEqual(second_heartbeat, first_heartbeat)
        self.assertEqual(parse_events(final)[0][0], "state")

    async def test_sse_can_disable_batching(self):
        app = create_app(sse_flush_interval_ms=0)
        writes = []

        async def stream(*args, **kwargs):
            for content in ("甲", "乙"):
                yield (
                    AIMessage(id="message", content=content),
                    {"langgraph_node": "model"},
                )

        async def send(event):
            if event.get("body"):
                writes.append(parse_events(event["body"].decode()))

        async with app.router.lifespan_context(app):
            session_id = app.state.sessions.create()["id"]
            with patch.object(app.state.graph, "astream", message_stream(stream)):
                await self.stream_run(f"/api/sessions/{session_id}", send, app)
        first, second, final = writes
        self.assertEqual(first, [("delta", {"id": "message", "text": "甲"})])
        self.assertEqual(second, [("delta", {"id": "message", "text": "乙"})])
        self.assertEqual(final[0][0], "state")

    async def test_slow_subscriber_does_not_block_the_agent(self):
        session = await self.create_session()
        blocked = asyncio.Event()
        release = asyncio.Event()
        finished = asyncio.Event()
        writes = []

        async def stream(*args, **kwargs):
            message = AIMessage(id="message", content="text")
            metadata = {"langgraph_node": "model"}
            yield message, metadata
            await blocked.wait()
            for _ in range(1024):
                yield message, metadata

        aget_state = self.app.state.graph.aget_state

        async def read_state(config):
            state = await aget_state(config)
            if "harness_request_id" in config["configurable"]:
                finished.set()
            return state

        async def send(event):
            if event.get("body"):
                writes.append(parse_events(event["body"].decode()))
                blocked.set()
                await release.wait()

        with (
            patch.object(self.app.state.graph, "astream", message_stream(stream)),
            patch.object(self.app.state.graph, "aget_state", read_state),
        ):
            response = asyncio.create_task(self.stream_run(session, send))
            try:
                await asyncio.wait_for(finished.wait(), timeout=2)
                self.assertFalse(response.done())
                self.assertFalse((await self.client.get(session)).json()["busy"])
            finally:
                release.set()
                await response
        # 慢订阅不阻塞图执行;缓冲溢出后客户端收到可区分的终止错误帧而非静默截断。
        self.assertEqual(
            writes,
            [
                [("delta", {"id": "message", "text": "text"})],
                [
                    (
                        "error",
                        {
                            "code": "stream_overflow",
                            "message": "响应缓冲已溢出，本次执行被中断。请刷新会话后重试。",
                        },
                    )
                ],
            ],
        )

    async def test_final_state_read_failure_ends_stream_and_releases_session(self):
        session = await self.create_session()
        aget_state = self.app.state.graph.aget_state

        async def read_state(config):
            if "harness_request_id" in config["configurable"]:
                raise RuntimeError("final state unavailable")
            return await aget_state(config)

        with (
            patch.object(self.app.state.graph, "aget_state", read_state),
            self.assertLogs("server.sessions", level="ERROR"),
        ):
            response = await self.client.post(
                f"{session}/run", json={"message": "hello"}
            )
        self.assertEqual(response.status_code, 200)
        error, data = parse_events(response.text)[-1]
        self.assertEqual(error, "error")
        self.assertEqual(data["code"], "state_unavailable")
        state = (await self.client.get(session)).json()
        self.assertFalse(state["busy"])
        self.assertEqual(state["messages"][-1]["role"], "assistant")

    async def test_http_disconnect_keeps_an_approved_tool_running_once(self):
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        disconnected = asyncio.Event()
        release = Event()
        calls = []
        run_path = None
        calculate = _BUILTIN_TOOLS["calculate"]

        def calculate_once(expression: str):
            calls.append(expression)
            loop.call_soon_threadsafe(started.set)
            if not release.wait(timeout=10):
                raise TimeoutError("test did not release calculate")
            return calculate.func(expression)

        app = create_app()

        async def track_connection(scope, receive, send):
            try:
                await app(scope, receive, send)
            finally:
                if scope.get("path") == run_path and scope["method"] == "POST":
                    disconnected.set()

        tool = calculate.model_copy(update={"func": calculate_once})
        with socket.socket() as listener, patch.dict(_BUILTIN_TOOLS, calculate=tool):
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            server = uvicorn.Server(
                uvicorn.Config(track_connection, log_level="warning", ws="none")
            )
            # 屏蔽 uvicorn 的信号捕获:测试进程不允许被安装 SIGINT/SIGTERM 处理器,
            # 停机改由直接置 should_exit 驱动。
            with patch.object(server, "capture_signals", nullcontext):
                task = asyncio.create_task(server.serve(sockets=[listener]))
                try:
                    async with asyncio.timeout(5):
                        while not server.started:
                            await asyncio.sleep(0.01)
                    async with AsyncClient(
                        base_url=f"http://127.0.0.1:{port}"
                    ) as client:
                        session = (await client.post("/api/sessions")).json()["id"]
                        path = f"/api/sessions/{session}"
                        await client.post(f"{path}/run", json={"message": "计算 2 + 2"})
                        (pending,) = (await client.get(path)).json()["pending"]
                        run_path = f"{path}/run"
                        async with client.stream(
                            "POST",
                            run_path,
                            json={"resume": {pending["id"]: {"type": "approve"}}},
                        ) as response:
                            self.assertEqual(response.status_code, 200)
                            await asyncio.wait_for(started.wait(), timeout=5)
                        await asyncio.wait_for(disconnected.wait(), timeout=5)
                        self.assertTrue((await client.get(path)).json()["busy"])
                        for body in ({"retry": True}, {"message": "next"}):
                            self.assertEqual(
                                (await client.post(run_path, json=body)).status_code,
                                409,
                            )
                        other = (await client.post("/api/sessions")).json()["id"]
                        response = await client.post(
                            f"/api/sessions/{other}/run", json={"message": "hello"}
                        )
                        self.assertIn("event: state", response.text)
                        release.set()
                        async with asyncio.timeout(5):
                            while (state := (await client.get(path)).json())["busy"]:
                                await asyncio.sleep(0.01)
                        self.assertEqual(calls, ["2 + 2"])
                        self.assertFalse(state["pending"])
                        self.assertTrue(
                            any(item["text"] == "4" for item in state["messages"])
                        )
                finally:
                    release.set()
                    server.should_exit = True
                    await asyncio.wait_for(task, timeout=5)

    async def test_cli_shutdown_reaps_pending_document_worker(self):
        modes = ["normal", "stuck", "crash", "startup-failure", "startup-timeout"]
        if os.name == "posix":
            modes.append("stubborn-adapter")
        for mode in modes:
            with self.subTest(mode=mode):
                await self._check_cli_worker_lifecycle(mode)

    async def test_shutdown_waits_for_cancelled_document_request(self):
        reading, release = Event(), Event()
        drained = asyncio.Event()

        def list_documents(*_):
            reading.set()
            if not release.wait(timeout=3):
                raise TimeoutError("Test did not release the database read")
            return [{"id": "published"}]

        async def shutdown(_sessions):
            drained.set()

        app = create_app(documents=SimpleNamespace(list_documents=list_documents))
        lifespan = app.router.lifespan_context(app)
        await lifespan.__aenter__()
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://localhost"
        ) as client:
            request = asyncio.create_task(client.get("/api/documents/local/default"))
            await asyncio.to_thread(reading.wait, 2)
            self.assertTrue(reading.is_set())
            request.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await request
            with patch("server.app.WorkspaceSessions.shutdown", shutdown):
                teardown = asyncio.create_task(lifespan.__aexit__(None, None, None))
                try:
                    await asyncio.wait_for(drained.wait(), timeout=2)
                    done, _ = await asyncio.wait({teardown}, timeout=0.05)
                    self.assertFalse(
                        done, "Lifespan ended while the database read was still active"
                    )
                finally:
                    release.set()
                    await asyncio.wait_for(teardown, timeout=2)

    async def _check_cli_worker_lifecycle(self, mode):
        from main import main

        root = Path(self.enterContext(TemporaryDirectory()))
        session_draining = asyncio.Event()
        finish_sessions = asyncio.Event()

        async def shutdown(_sessions):
            session_draining.set()
            await finish_sessions.wait()

        async def wait_for_file(name):
            path = root / name
            async with asyncio.timeout(3):
                while not path.exists():
                    await asyncio.sleep(0.01)
            return path

        async def exercise(app):
            lifespan = app.router.lifespan_context(app)
            if mode.startswith("startup-"):
                expected = (
                    r"failed to start \(ValueError\)"
                    if mode.endswith("failure")
                    else "startup timed out"
                )
                with self.assertRaisesRegex(RuntimeError, expected):
                    await lifespan.__aenter__()
                self.assertTrue((root / "parent-closed").exists())
                return
            await lifespan.__aenter__()
            try:
                if mode == "crash":
                    # 崩溃后按预算重启 3 次(间隔见 _RESTART_DELAY_SECONDS 补丁),
                    # 预算耗尽才置位 stopped,等待窗口需覆盖 4 次子进程拉起。
                    async with asyncio.timeout(15):
                        while not app.state.document_worker_stopped.is_set():
                            await asyncio.sleep(0.01)
                elif mode == "stubborn-adapter":
                    await wait_for_file("adapter-pid")
                else:
                    await wait_for_file("polling")
            finally:
                started = monotonic()
                teardown = asyncio.create_task(lifespan.__aexit__(None, None, None))
                try:
                    await asyncio.wait_for(session_draining.wait(), timeout=2)
                    async with AsyncClient(
                        transport=ASGITransport(app=app), base_url="http://localhost"
                    ) as client:
                        path = "/api/documents/local/default"
                        response = await client.get(path)
                        self.assertEqual(
                            response.json()["items"], [{"id": "published"}]
                        )
                        for response in (
                            await client.post(
                                path,
                                json={
                                    "kind": "manual",
                                    "title": "Doc",
                                    "body": "Text",
                                    "request_key": "new",
                                },
                            ),
                            await client.post(
                                f"{path}/upload?title=Doc&format=txt",
                                content=b"text",
                                headers={"Idempotency-Key": "upload"},
                            ),
                            await client.post(
                                f"{path}/published/reprocess",
                                json={"request_key": "again"},
                            ),
                        ):
                            self.assertEqual(response.status_code, 503)
                            self.assertEqual(
                                response.json()["detail"]["code"], "worker_unavailable"
                            )
                    self.assertFalse((root / "parent-closed").exists())
                    if mode == "normal":
                        await wait_for_file("closed")
                finally:
                    finish_sessions.set()
                    await asyncio.wait_for(teardown, timeout=3)
                self.assertLess(monotonic() - started, 3)
                self.assertTrue((root / "parent-closed").exists())

        def run(app, **_kwargs):
            asyncio.run(exercise(app))

        with (
            patch(
                "sys.argv",
                [
                    "main.py",
                    "--global-config",
                    "config/demo.yaml",
                    "--documents-dsn",
                    "test",
                ],
            ),
            patch(
                "main.DocumentWorkerConfig", return_value=CliWorkerFixture(root, mode)
            ),
            patch("main.uvicorn.run", side_effect=run),
            patch("server.app.WorkspaceSessions.shutdown", shutdown),
            patch(
                "server.document_worker._STARTUP_TIMEOUT",
                1.5 if mode == "startup-timeout" else 5,
            ),
            patch(
                "server.document_worker._GRACEFUL_TIMEOUT",
                0.8 if mode == "normal" else 0.1,
            ),
            patch("server.document_worker._TERMINATE_TIMEOUT", 0.35),
            patch("server.document_worker._RESTART_DELAY_SECONDS", 0.2),
            patch("server.document_worker._RESTART_RESET_SECONDS", 3600.0),
        ):
            await asyncio.to_thread(main)

        self.assertTrue((root / "parent-closed").exists())
        self.assertEqual(
            (root / "closed").exists(), mode in {"normal", "crash", "stubborn-adapter"}
        )
        if os.name == "posix":
            files = ["worker-pid"]
            if mode in {"stuck", "stubborn-adapter"}:
                files.append("adapter-pid")
            for name in files:
                pid = int((root / name).read_text(encoding="ascii"))
                with self.assertRaises(ProcessLookupError):
                    os.kill(pid, 0)

    async def test_cli_shutdown_drains_active_sse_then_cancels_the_run(self):
        from main import main

        with (
            patch("sys.argv", ["main.py", "--global-config", "config/demo.yaml"]),
            patch("main.uvicorn.run") as run,
            patch("main.getenv", return_value=None),
        ):
            main()
        app = run.call_args.args[0]
        self.assertEqual(run.call_args.kwargs["timeout_graceful_shutdown"], 5)
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def stream(*args, **kwargs):
            started.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()
            yield

        async def state(*args, **kwargs):
            return SimpleNamespace(values={}, interrupts=(), next=())

        @asynccontextmanager
        async def open_graph(*args, **kwargs):
            yield SimpleNamespace(astream=stream, aget_state=state)

        with (
            socket.socket() as listener,
            patch("server.app.aopen_agent", open_graph),
            patch("server.sessions._SHUTDOWN_TIMEOUT_SECONDS", 0),
        ):
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            server = uvicorn.Server(
                uvicorn.Config(
                    app, log_level="critical", ws="none", timeout_graceful_shutdown=0
                )
            )
            # 屏蔽 uvicorn 的信号捕获:测试进程不允许被安装 SIGINT/SIGTERM 处理器,
            # 停机改由直接置 should_exit 驱动。
            with patch.object(server, "capture_signals", nullcontext):
                task = asyncio.create_task(server.serve(sockets=[listener]))
                try:
                    async with asyncio.timeout(5):
                        while not server.started:
                            await asyncio.sleep(0.01)
                    async with AsyncClient(
                        base_url=f"http://127.0.0.1:{port}"
                    ) as client:
                        session = (await client.post("/api/sessions")).json()["id"]
                        async with client.stream(
                            "POST",
                            f"/api/sessions/{session}/run",
                            json={"message": "hello"},
                        ) as response:
                            self.assertEqual(response.status_code, 200)
                            await asyncio.wait_for(started.wait(), timeout=2)
                            server.should_exit = True
                            await asyncio.wait_for(cancelled.wait(), timeout=2)
                finally:
                    server.should_exit = True
                    await asyncio.wait_for(task, timeout=5)
