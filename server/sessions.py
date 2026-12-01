"""Run workspace sessions and translate LangGraph state to the client contract."""

import logging
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Any, Literal
from uuid import UUID, uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, Interrupt, StateSnapshot
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

LOGGER = logging.getLogger(__name__)

type SessionEvent = tuple[Literal["delta", "error", "state"], dict[str, Any]]

type Text = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=12000)
]


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: Text


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["approve", "reject"]


class RunInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: Text | None = None
    resume: Annotated[dict[str, Answer | Decision], Field(min_length=1)] | None = None
    retry: Literal[True] | None = None

    @model_validator(mode="after")
    def single_action(self):
        if (
            sum(value is not None for value in (self.message, self.resume, self.retry))
            != 1
        ):
            raise ValueError("Choose one of message, resume or retry")
        return self


class SessionError(Exception):
    """The requested operation cannot be applied to the session."""


class SessionNotFound(SessionError):
    pass


class SessionConflict(SessionError):
    pass


class InvalidResume(SessionError):
    pass


@dataclass
class Session:
    id: UUID
    title: str | None = None
    busy: bool = False
    turn_id: UUID | None = None

    @property
    def config(self) -> RunnableConfig:
        return {"configurable": {"thread_id": str(self.id)}, "recursion_limit": 60}

    def summary(self) -> dict[str, Any]:
        return {"id": str(self.id), "title": self.title or "新会话"}


def _pending(item: Interrupt) -> dict[str, Any]:
    value = item.value
    if isinstance(value, dict):
        match value.get("type"):
            case "clarification":
                return {
                    "id": item.id,
                    "type": "clarification",
                    "question": value["question"],
                }
            case "tool_approval":
                return {
                    "id": item.id,
                    "type": "tool_approval",
                    "name": value["name"],
                    "args": value["args"],
                }
    return {"id": item.id, "type": "unsupported"}


def _public_state(session: Session, snapshot: StateSnapshot) -> dict[str, Any]:
    messages = []
    for message in snapshot.values.get("messages", []):
        match message:
            case HumanMessage():
                messages.append({"role": "user", "text": message.text})
            case AIMessage() if message.text:
                messages.append({"role": "assistant", "text": message.text})
            case ToolMessage() if (
                message.name == "ask_clarification" and message.status == "success"
            ):
                messages.append({"role": "answer", "text": message.text})
            case ToolMessage():
                messages.append(
                    {
                        "role": "tool",
                        "text": message.text,
                        "name": message.name,
                        "status": message.status,
                    }
                )
    return {
        **session.summary(),
        "busy": session.busy,
        "messages": messages,
        "pending": [_pending(item) for item in snapshot.interrupts],
        "can_retry": bool(snapshot.next and not snapshot.interrupts),
    }


class WorkspaceSessions:
    """Own in-memory session metadata and coordinate graph execution per session."""

    def __init__(self, graph: CompiledStateGraph) -> None:
        self._graph = graph
        self._sessions: dict[UUID, Session] = {}

    def list(self) -> list[dict[str, Any]]:
        return [session.summary() for session in reversed(self._sessions.values())]

    def create(self) -> dict[str, Any]:
        session = Session(uuid4())
        self._sessions[session.id] = session
        return session.summary()

    async def state(self, session_id: UUID) -> dict[str, Any]:
        session = self._find(session_id)
        return _public_state(session, await self._graph.aget_state(session.config))

    @asynccontextmanager
    async def reserve(self, session_id: UUID) -> AsyncIterator[Session]:
        session = self._find(session_id)
        if session.busy:
            raise SessionConflict("当前会话正在执行。")
        session.busy = True
        try:
            yield session
        finally:
            session.busy = False

    async def prepare_run(
        self, session: Session, body: RunInput
    ) -> AsyncGenerator[SessionEvent]:
        # Validate before the HTTP layer starts streaming a successful response.
        snapshot = await self._graph.aget_state(session.config)
        run_input = _run_input(body, snapshot)
        if body.message is not None or session.turn_id is None:
            session.turn_id = uuid4()
        if body.message and session.title is None:
            session.title = " ".join(body.message.split())[:42]
        return _stream_run(self._graph, session, run_input)

    def _find(self, session_id: UUID) -> Session:
        try:
            return self._sessions[session_id]
        except KeyError:
            raise SessionNotFound("会话不存在。") from None


def _run_input(
    body: RunInput, snapshot: StateSnapshot
) -> dict[str, Any] | Command | None:
    pending = {item.id: _pending(item)["type"] for item in snapshot.interrupts}
    if body.resume is not None:
        if pending.keys() != body.resume.keys():
            raise SessionConflict("待处理事项已变化，请刷新会话。")
        responses = {}
        for key, response in body.resume.items():
            expected = Answer if pending[key] == "clarification" else Decision
            if pending[key] == "unsupported" or not isinstance(response, expected):
                raise InvalidResume("提交内容与待处理事项不匹配。")
            responses[key] = response.model_dump()
        return Command(resume=responses)
    if pending:
        raise SessionConflict("请先处理当前的审批或澄清。")
    if body.retry:
        if not snapshot.next:
            raise SessionConflict("当前没有可重试的执行。")
        return None
    if snapshot.next:
        raise SessionConflict("当前执行尚未完成，请先重试。")
    return {"messages": [HumanMessage(content=body.message)]}


async def _stream_run(
    graph: CompiledStateGraph,
    session: Session,
    run_input: dict[str, Any] | Command | None,
) -> AsyncGenerator[SessionEvent]:
    config = session.config
    config["configurable"].update(
        harness_turn_id=str(session.turn_id), harness_request_id=str(uuid4())
    )
    try:
        async with aclosing(
            graph.astream(run_input, config, stream_mode="messages")
        ) as stream:
            async for message, metadata in stream:
                if (
                    isinstance(message, AIMessage)
                    and metadata.get("langgraph_node") == "model"
                    and message.text
                ):
                    yield "delta", {"id": message.id, "text": message.text}
    except Exception:
        LOGGER.exception("Agent execution failed for session %s", session.id)
        yield "error", {"message": "Agent 执行失败。请检查服务端日志，或重试当前执行。"}

    state = _public_state(session, await graph.aget_state(config))
    state["busy"] = False
    yield "state", state
