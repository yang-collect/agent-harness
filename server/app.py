"""本地 Agent 工作台的 HTTP 与 SSE 接口入口。"""

import asyncio
import json
import logging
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
# SSE 阈值:50ms 刷新窗口与 4KB 批量阈值是首字延迟与帧开销的折中;
# 心跳 15s 低于常见反向代理(如 nginx 默认 60s)的空闲读超时,留足余量。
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
_LOGGER = logging.getLogger(__name__)
# 停机收尾等待在途文档 I/O 的上限。uvicorn 的 graceful-shutdown 不约束 lifespan,
# 线程池中卡死的数据库调用若无此上限会让停机无限悬挂,只能强退进程。
_DRAIN_TIMEOUT_SECONDS = 10


class WorkspaceStaticFiles(StaticFiles):
    def file_response(
        self,
        full_path: os.PathLike | str,
        stat_result: os.stat_result,
        scope: Scope,
        status_code: int = 200,
    ) -> Response:
        """在默认静态文件响应上追加 no-cache 缓存头，保证前端更新后即时生效。"""
        response = super().file_response(full_path, stat_result, scope, status_code)
        response.headers.update(_WORKSPACE_CACHE_HEADERS)
        return response


def _frame(event: SessionEvent) -> str:
    """把一条会话事件编码为 SSE 文本帧。"""
    name, data = event
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _sse(events: RunSubscription, interval: float) -> AsyncGenerator[str]:
    """把订阅事件流转成 SSE 帧序列，并穿插心跳与增量攒批。

    等待下一条事件以 15 秒为限，超时先发 keep-alive 注释帧，防止反向代理把空闲连接
    掐断；收到 None 表示执行结束。非增量事件立即写出；增量事件中首条立即写出以保证
    首字反馈，后续增量按 interval 窗口与 4KB 字节阈值攒批，同一消息的多条增量合并为
    一帧，攒批中遇到控制事件立即刷出，窗口截止时间不超过心跳截止时间。
    """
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
        # 首条增量立即写出,不被批量窗口延迟,保证「开始回答」的反馈即时;
        # 后续增量才进入攒批。
        if first_delta:
            first_delta = False
            yield _frame(event)
            continue

        # 批量等待窗口不超过当前心跳截止时间:interval 配得很大时,两次写出之间
        # 的静默也不会超过心跳间隔,代理不会把连接当空闲掐断。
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
        """包装事件订阅与 SSE 生成器，构造 text/event-stream 流式响应。"""
        self._subscription = subscription
        self._body = _sse(subscription, interval)
        super().__init__(
            self._body,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """并发写出 SSE 响应并监听客户端断开，结束后关闭订阅并回收任务。

        两个任务先完成者胜出；无论哪条路径退出，都要关闭订阅并取消剩余任务，避免泄漏。
        """
        async def stream() -> None:
            """写出响应体，客户端断开引发的 OSError 直接忽略。"""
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
        """启动时装配遥测、Agent 图与文档 worker，停机时按序回收资源。

        启动阶段加载全局配置，按需开启 OTLP 导出，构建带内存检查点的 Agent 图；传入
        文档 pipeline 与 worker 时一并启动文档 worker，最后创建会话管理器。停机阶段
        先置位 worker 停止标记，并行等待后台会话退出与 worker 上下文关闭，再限时排空
        在途文档 I/O，最后移除 app.state.sessions。
        """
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
                            await asyncio.wait_for(
                                document_requests.drain(), _DRAIN_TIMEOUT_SECONDS
                            )
                        except TimeoutError:
                            _LOGGER.error(
                                "Document request drain timed out with %d pending I/O",
                                len(document_requests),
                            )
                        finally:
                            del app.state.sessions

    app = FastAPI(title="Harness Workspace", lifespan=lifespan)
    # 仅允许本机访问，避免服务被局域网内其它主机直接访问。
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @app.exception_handler(SessionError)
    async def session_error(_request: Request, error: SessionError) -> JSONResponse:
        """把会话类异常转换为对应状态码的 JSON 响应。

        按异常类型的 MRO 就近查表取状态码，未登记的子类兜底为 503，响应体携带原始
        错误信息。
        """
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
        """客户端断开时按约定返回 499，避免被计为 500 错误。"""
        # 客户端已断开，响应无法送达；按约定码收尾，避免 500 噪音。
        return Response(status_code=499)

    def sessions() -> WorkspaceSessions:
        """返回当前应用持有的会话管理器。"""
        return app.state.sessions

    @app.get("/")
    async def index():
        """处理 GET /，返回工作台首页 HTML。"""
        return FileResponse(STATIC_DIR / "index.html", headers=_WORKSPACE_CACHE_HEADERS)

    @app.get("/documents", include_in_schema=False)
    async def documents_page():
        """处理 GET /documents，返回文档工作台页面，不列入 OpenAPI 文档。"""
        return FileResponse(
            STATIC_DIR / "documents.html", headers=_WORKSPACE_CACHE_HEADERS
        )

    @app.get("/api/documents")
    async def documents_info():
        """处理 GET /api/documents，返回文档能力开关与支持的格式清单。"""
        return document_capabilities(documents)

    @app.get("/api/info")
    async def info():
        """处理 GET /api/info，返回运行模式：demo 为演示模式，model 为已配置真实模型。"""
        return {"mode": "demo" if demo else "model"}

    @app.get("/api/sessions")
    async def list_sessions():
        """处理 GET /api/sessions，按创建时间倒序返回会话列表。"""
        return sessions().list()

    @app.post("/api/sessions", status_code=201)
    async def create_session():
        """处理 POST /api/sessions，创建新会话并返回其摘要，状态码为 201。"""
        return sessions().create()

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: UUID):
        """处理 GET /api/sessions/{session_id}，返回会话的公开状态。"""
        return await sessions().state(session_id)

    @app.post("/api/sessions/{session_id}/run")
    async def run(session_id: UUID, body: RunInput):
        """处理 POST /api/sessions/{session_id}/run，启动一轮执行并以 SSE 推送事件流。

        先启动执行并获得订阅；文档相关的异常统一转换为 HTTP 错误，响应体由
        EventStream 按 sse_flush_interval 逐帧写出。
        """
        try:
            subscription = await sessions().start_run(session_id, body)
        except (PipelineError, OperationalError, PoolTimeout) as error:
            raise document_http_error(error) from error
        return EventStream(subscription, sse_flush_interval)

    if documents is not None:
        app.include_router(document_router(documents, document_requests))
    app.mount("/static", WorkspaceStaticFiles(directory=STATIC_DIR), name="static")
    return app
