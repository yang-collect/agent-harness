"""HTTP and SSE entry points for the local Agent workspace."""

import json
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import ExitStack, aclosing, asynccontextmanager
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

from harness.agents.configured import open_agent
from harness.community.telemetry import open_otlp_telemetry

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
_SESSION_ERROR_STATUS = {
    SessionNotFound: 404,
    SessionConflict: 409,
    InvalidResume: 422,
}


async def _sse(events: AsyncGenerator[SessionEvent]) -> AsyncIterator[str]:
    async with aclosing(events):
        async for event, data in events:
            yield f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class EventStream(StreamingResponse):
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # A disconnect can cancel send while the iterator is suspended at a yield.
        async with aclosing(self.body_iterator):
            await super().__call__(scope, receive, send)


def create_app(
    global_config: Path | None = None,
    agent_config: Path = CONFIG_DIR / "assistant.yaml",
    *,
    tracer: Tracer | None = None,
    telemetry_logger: Logger | None = None,
) -> FastAPI:
    """Serve a single-process workspace and build the Agent during startup."""
    selected_config = global_config or CONFIG_DIR / "demo.yaml"
    demo = selected_config.resolve() == CONFIG_DIR / "demo.yaml"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        with ExitStack() as stack:
            configured = stack.enter_context(
                open_otlp_telemetry(
                    export_traces=tracer is None, export_logs=telemetry_logger is None
                )
            )
            env_tracer, env_logger = configured or (None, None)
            app.state.graph = stack.enter_context(
                open_agent(
                    selected_config,
                    agent_config,
                    adapters={"local-demo": lambda **_: DemoModel()},
                    checkpointer=InMemorySaver(),
                    tracer=tracer or env_tracer,
                    telemetry_logger=telemetry_logger or env_logger,
                )
            )
            app.state.sessions = WorkspaceSessions(app.state.graph)
            try:
                yield
            finally:
                del app.state.sessions

    app = FastAPI(title="Harness Workspace", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @app.exception_handler(SessionError)
    async def session_error(_request: Request, error: SessionError) -> JSONResponse:
        return JSONResponse(
            {"detail": str(error)}, status_code=_SESSION_ERROR_STATUS[type(error)]
        )

    def sessions() -> WorkspaceSessions:
        return app.state.sessions

    async def reserve_session(session_id: UUID) -> AsyncIterator[Session]:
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
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app
