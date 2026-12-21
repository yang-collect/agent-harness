"""本地 Agent 工作台的 HTTP 与 SSE 接口入口。"""

import asyncio
import json
import os
from collections.abc import AsyncGenerator, Callable
from contextlib import (
    AbstractAsyncContextManager,
    AsyncExitStack,
    aclosing,
    asynccontextmanager,
)
from itertools import groupby
from pathlib import Path
from threading import Event
from uuid import UUID

from fastapi import FastAPI, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.memory import InMemorySaver
from opentelemetry._logs import Logger
from opentelemetry.trace import Tracer
from sqlalchemy.exc import OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeout
from starlette.requests import ClientDisconnect
from starlette.types import Receive, Scope, Send

from harness.agents.configured import aopen_agent
from harness.community.telemetry import open_otlp_telemetry
from harness.config import load_global_config
from harness.documents import DocumentPipeline, PipelineError

from .demo import DemoModel
from .documents import (
    DocumentRequests,
    document_capabilities,
    document_http_error,
    document_router,
)
from .sessions import (
    InvalidResume,
    RunInput,
    RunSubscription,
    SessionConflict,
    SessionError,
    SessionEvent,
    SessionNotFound,
    SessionUnavailable,
    WorkspaceSessions,
)

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
STATIC_DIR = Path(__file__).resolve().parent / "static"
_WORKSPACE_CACHE_HEADERS = {"Cache-Control": "no-cache"}
DEFAULT_SSE_FLUSH_INTERVAL_MS = 50
_SSE_FLUSH_BYTES = 4 * 1024
_SSE_HEARTBEAT_SECONDS = 15
# 将会话类异常映射为对应的 HTTP 状态码，供全局异常处理器使用。
_SESSION_ERROR_STATUS = {
    SessionNotFound: 404,
    SessionConflict: 409,
    InvalidResume: 422,
    SessionUnavailable: 503,
}


class WorkspaceStaticFiles(StaticFiles):
    def file_response(
        self,
        full_path: os.PathLike | str,
        stat_result: os.stat_result,
        scope: Scope,
        status_code: int = 200,
    ) -> Response:
        response = super().file_response(full_path, stat_result, scope, status_code)
        response.headers.update(_WORKSPACE_CACHE_HEADERS)
        return response


def _frame(event: SessionEvent) -> str:
    name, data = event
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _sse(events: RunSubscription, interval: float) -> AsyncGenerator[str]:
    loop = asyncio.get_running_loop()
    first_delta = True
    while True:
        heartbeat_deadline = loop.time() + _SSE_HEARTBEAT_SECONDS
        try:
            async with asyncio.timeout_at(heartbeat_deadline):
                event = await events.receive()
        except TimeoutError:
            yield ": keep-alive\n\n"
            continue
        if event is None:
            return

        if event[0] != "delta" or interval == 0:
            yield _frame(event)
            continue
        if first_delta:
            first_delta = False
            yield _frame(event)
            continue

        deadline = min(loop.time() + interval, heartbeat_deadline)
        deltas = [event[1]]
        text_bytes = len(event[1]["text"].encode("utf-8"))
        control = None
        # 每批的截止时间由首条待写增量确定。达到字节阈值或收到控制事件时提前写出。
        try:
            async with asyncio.timeout_at(deadline):
                while text_bytes < _SSE_FLUSH_BYTES and loop.time() < deadline:
                    event = await events.receive()
                    if event is None or event[0] != "delta":
                        control = event
                        break
                    deltas.append(event[1])
                    text_bytes += len(event[1]["text"].encode("utf-8"))
        except TimeoutError:
            pass

        frames = [
            _frame(
                (
                    "delta",
                    {
                        "id": message_id,
                        "text": "".join(delta["text"] for delta in group),
                    },
                )
            )
            for message_id, group in groupby(deltas, key=lambda delta: delta["id"])
        ]
        yield "".join(frames)
        if control is not None:
            yield _frame(control)


class EventStream(StreamingResponse):
    def __init__(self, subscription: RunSubscription, interval: float) -> None:
        self._subscription = subscription
        self._body = _sse(subscription, interval)
        super().__init__(
            self._body,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def stream() -> None:
            async with aclosing(self._body):
                try:
                    await self.stream_response(send)
                except OSError:
                    # ASGI 2.4 可以通过 send 报告连接断开。
                    pass

        # 同时监听断开，让等待首个事件或工具执行结果的连接也能立即解除订阅。
        tasks = (
            asyncio.create_task(stream()),
            asyncio.create_task(self.listen_for_disconnect(receive)),
        )
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            self._subscription.close()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


def create_app(
    global_config: Path | None = None,
    agent_config: Path = CONFIG_DIR / "assistant.yaml",
    *,
    tracer: Tracer | None = None,
    telemetry_logger: Logger | None = None,
    sse_flush_interval_ms: int = DEFAULT_SSE_FLUSH_INTERVAL_MS,
    documents: DocumentPipeline | None = None,
    document_worker: Callable[[], AbstractAsyncContextManager[Event]] | None = None,
) -> FastAPI:
    """以单进程方式提供工作台服务，并在启动阶段构建 Agent。"""
    if type(sse_flush_interval_ms) is not int or sse_flush_interval_ms < 0:
        raise ValueError("sse_flush_interval_ms must be a non-negative integer")
    sse_flush_interval = sse_flush_interval_ms / 1_000
    selected_config = global_config or CONFIG_DIR / "demo.yaml"
    # 仅当使用内置的 demo.yaml 时才进入演示模式（/api/info 会返回 mode=demo）。
    demo = selected_config.resolve() == CONFIG_DIR / "demo.yaml"
    document_requests = DocumentRequests()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        global_settings = await asyncio.to_thread(load_global_config, selected_config)
        async with AsyncExitStack() as stack:
            # 只有调用方未注入 tracer/logger（如测试场景）时才开启 OTLP 导出。
            configured = stack.enter_context(
                open_otlp_telemetry(
                    endpoint=global_settings.telemetry.endpoint,
                    protocol=global_settings.telemetry.protocol,
                    export_traces=tracer is None,
                    export_logs=telemetry_logger is None,
                )
            )
            # configured 为 None 表示未启用 OTLP，此时退回到调用方传入（或空）的 tracer/logger。
            env_tracer, env_logger = configured or (None, None)
            app.state.graph = await stack.enter_async_context(
                aopen_agent(
                    selected_config,
                    agent_config,
                    # 注册演示模型适配器：配置文件中引用 "local-demo" 时即使用 DemoModel。
                    adapters={"local-demo": lambda **_: DemoModel()},
                    checkpointer=InMemorySaver(),
                    tracer=tracer or env_tracer,
                    telemetry_logger=telemetry_logger or env_logger,
                    global_settings=global_settings,
                )
            )
            workers = await stack.enter_async_context(AsyncExitStack())
            stopped = (
                await workers.enter_async_context(document_worker())
                if documents is not None and document_worker is not None
                else None
            )
            app.state.document_worker_stopped = stopped
            app.state.sessions = WorkspaceSessions(
                app.state.graph, documents, document_requests=document_requests
            )
            try:
                yield
            finally:
                if stopped is not None:
                    stopped.set()
                # 并行停止文档 worker 和后台会话，再释放 Agent 资源。
                shutdown = asyncio.create_task(app.state.sessions.shutdown())
                try:
                    await workers.aclose()
                finally:
                    try:
                        await shutdown
                    finally:
                        try:
                            await document_requests.drain()
                        finally:
                            del app.state.sessions

    app = FastAPI(title="Harness Workspace", lifespan=lifespan)
    # 仅允许本机访问，避免服务被局域网内其它主机直接访问。
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @app.exception_handler(SessionError)
    async def session_error(_request: Request, error: SessionError) -> JSONResponse:
        # 按 MRO 就近匹配子类异常;未登记的 SessionError 子类兜底为 503,
        # 避免新增异常类型时精确查找 KeyError 变成 500。
        status = next(
            (
                code
                for cls in type(error).__mro__
                if (code := _SESSION_ERROR_STATUS.get(cls)) is not None
            ),
            503,
        )
        return JSONResponse({"detail": str(error)}, status_code=status)

    @app.exception_handler(ClientDisconnect)
    async def client_disconnect(
        _request: Request, _error: ClientDisconnect
    ) -> Response:
        # 客户端已断开，响应无法送达；按约定码收尾，避免 500 噪音。
        return Response(status_code=499)

    def sessions() -> WorkspaceSessions:
        return app.state.sessions

    @app.get("/")
    async def index():
        return FileResponse(STATIC_DIR / "index.html", headers=_WORKSPACE_CACHE_HEADERS)

    @app.get("/documents", include_in_schema=False)
    async def documents_page():
        return FileResponse(
            STATIC_DIR / "documents.html", headers=_WORKSPACE_CACHE_HEADERS
        )

    @app.get("/api/documents")
    async def documents_info():
        return document_capabilities(documents)

    @app.get("/api/info")
    async def info():
        return {"mode": "demo" if demo else "model"}

    @app.get("/api/sessions")
    async def list_sessions():
        return sessions().list()

    @app.post("/api/sessions", status_code=201)
    async def create_session():
        return sessions().create()

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: UUID):
        return await sessions().state(session_id)

    @app.post("/api/sessions/{session_id}/run")
    async def run(session_id: UUID, body: RunInput):
        try:
            subscription = await sessions().start_run(session_id, body)
        except (PipelineError, OperationalError, PoolTimeout) as error:
            raise document_http_error(error) from error
        return EventStream(subscription, sse_flush_interval)

    if documents is not None:
        app.include_router(document_router(documents, document_requests))
    app.mount("/static", WorkspaceStaticFiles(directory=STATIC_DIR), name="static")
    return app
