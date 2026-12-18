"""本地 Agent 工作台的 HTTP 与 SSE 接口入口。"""

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import AsyncExitStack, aclosing, asynccontextmanager
from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.memory import InMemorySaver
from opentelemetry._logs import Logger
from opentelemetry.trace import Tracer
from starlette.types import Receive, Scope, Send

from harness.agents.configured import aopen_agent
from harness.community.telemetry import open_otlp_telemetry
from harness.config import load_global_config

from .demo import DemoModel
from .sessions import (
    InvalidResume,
    RunInput,
    Session,
    SessionConflict,
    SessionError,
    SessionEvent,
    SessionNotFound,
    WorkspaceSessions,
)

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
STATIC_DIR = Path(__file__).resolve().parent / "static"
# 将会话类异常映射为对应的 HTTP 状态码，供全局异常处理器使用。
_SESSION_ERROR_STATUS = {
    SessionNotFound: 404,
    SessionConflict: 409,
    InvalidResume: 422,
}


async def _sse(events: AsyncGenerator[SessionEvent]) -> AsyncIterator[str]:
    """把 SessionEvent 序列化为 SSE 帧：event 行、data 行（JSON），以空行结尾。"""
    async with aclosing(events):
        async for event, data in events:
            yield f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class EventStream(StreamingResponse):
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # 客户端断开时，send 可能在迭代器恰好挂起在 yield 处时被取消，
        # 用 aclosing 保证底层生成器最终一定会被关闭。
        async with aclosing(self.body_iterator):
            await super().__call__(scope, receive, send)


def create_app(
    global_config: Path | None = None,
    agent_config: Path = CONFIG_DIR / "assistant.yaml",
    *,
    tracer: Tracer | None = None,
    telemetry_logger: Logger | None = None,
) -> FastAPI:
    """以单进程方式提供工作台服务，并在启动阶段构建 Agent。"""
    selected_config = global_config or CONFIG_DIR / "demo.yaml"
    # 仅当使用内置的 demo.yaml 时才进入演示模式（/api/info 会返回 mode=demo）。
    demo = selected_config.resolve() == CONFIG_DIR / "demo.yaml"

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
            app.state.sessions = WorkspaceSessions(app.state.graph)
            try:
                yield
            finally:
                # 先释放会话管理器，再退出 aopen_agent 上下文关闭图。
                del app.state.sessions

    app = FastAPI(title="Harness Workspace", lifespan=lifespan)
    # 仅允许本机访问，避免服务被局域网内其它主机直接访问。
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @app.exception_handler(SessionError)
    async def session_error(_request: Request, error: SessionError) -> JSONResponse:
        return JSONResponse(
            {"detail": str(error)}, status_code=_SESSION_ERROR_STATUS[type(error)]
        )

    def sessions() -> WorkspaceSessions:
        return app.state.sessions

    async def reserve_session(session_id: UUID) -> AsyncIterator[Session]:
        # 通过依赖注入在请求开始前独占会话，响应结束后自动释放。
        async with sessions().reserve(session_id) as session:
            yield session

    @app.get("/")
    async def index():
        return FileResponse(STATIC_DIR / "index.html")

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
    async def run(
        body: RunInput, session: Annotated[Session, Depends(reserve_session)]
    ):
        events = await sessions().prepare_run(session, body)
        return EventStream(
            _sse(events),
            media_type="text/event-stream",
            # X-Accel-Buffering 禁用 Nginx 等反向代理的响应缓冲，保证 SSE 事件即时送达。
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app
