"""运行工作台会话，并把 LangGraph 状态转换为对客户端的契约。"""

import asyncio
import logging
from collections import deque
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal
from uuid import UUID, uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command, Interrupt, StateSnapshot
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from harness._internal import (
    LC_SOURCE_METADATA_KEY,
    LC_SOURCE_SUMMARIZATION,
    REQUEST_ID_CONFIG_KEY,
    TURN_ID_CONFIG_KEY,
)
from harness.agents.execution import AgentGraph
from harness.documents import DocumentPipeline

from .chat_messages import (
    MAX_CHAT_ATTACHMENTS,
    ChatAttachment,
    chat_attachment_message,
    read_user_message,
    user_message_title,
)
from .documents import DocumentRequests

LOGGER = logging.getLogger(__name__)

# 流式事件的统一类型：delta 为增量文本，error 为错误信息，state 为完整会话快照。
type SessionEvent = tuple[Literal["delta", "error", "state"], dict[str, Any]]
_SUBSCRIPTION_CAPACITY = 256
_SHUTDOWN_TIMEOUT_SECONDS = 30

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
    attachments: list[ChatAttachment] = Field(
        default_factory=list, max_length=MAX_CHAT_ATTACHMENTS
    )
    resume: Annotated[dict[str, Answer | Decision], Field(min_length=1)] | None = None
    retry: Literal[True] | None = None

    @model_validator(mode="after")
    def single_action(self):
        if sum((self.new_turn, self.resume is not None, self.retry is not None)) != 1:
            raise ValueError(
                "Choose a message with optional attachments, resume or retry"
            )
        return self

    @property
    def new_turn(self) -> bool:
        return self.message is not None or bool(self.attachments)


class SessionError(Exception):
    """无法对会话执行所请求的操作。"""


class SessionNotFound(SessionError):
    pass


class SessionConflict(SessionError):
    pass


class InvalidResume(SessionError):
    pass


class SessionUnavailable(SessionError):
    pass


class RunSubscription:
    """为一次响应缓冲事件，写入操作无需等待订阅者。"""

    def __init__(self) -> None:
        self._events: deque[SessionEvent] = deque()
        self._ready = asyncio.Event()
        self._finished = False

    def publish(self, event: SessionEvent) -> None:
        if self._finished:
            return
        if len(self._events) >= _SUBSCRIPTION_CAPACITY:
            # 慢订阅缓冲溢出:清掉积压后补一条可区分的终止错误帧,
            # 客户端不会把溢出中断误读为正常结束。
            self._events.clear()
            self.finish(
                (
                    "error",
                    {
                        "code": "stream_overflow",
                        "message": "响应缓冲已溢出，本次执行被中断。请刷新会话后重试。",
                    },
                )
            )
            return
        self._events.append(event)
        self._ready.set()

    def finish(self, terminal: SessionEvent | None) -> None:
        # 终止帧绕过容量检查直接入队,保证在溢出清空后仍能送达。
        if terminal is not None and not self._finished:
            self._events.append(terminal)
            self._ready.set()
        self._finished = True
        self._ready.set()

    def close(self) -> None:
        self._events.clear()
        self.finish(None)

    async def receive(self) -> SessionEvent | None:
        while not self._events:
            if self._finished:
                return None
            self._ready.clear()
            await self._ready.wait()
        return self._events.popleft()


@dataclass
class Session:
    id: UUID
    title: str | None = None
    busy: bool = False
    turn_id: UUID | None = None
    messages: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def config(self) -> RunnableConfig:
        # thread_id 把会话绑定到 LangGraph 的检查点线程；recursion_limit 防止图执行失控。
        return {"configurable": {"thread_id": str(self.id)}, "recursion_limit": 60}

    def summary(self) -> dict[str, Any]:
        return {"id": str(self.id), "title": self.title or "新会话"}


def _pending(item: Interrupt) -> dict[str, Any]:
    # 把 LangGraph 的 Interrupt 归一化为客户端可渲染的结构；未知类型标记为 unsupported。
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


def _record_messages(session: Session, values: dict[str, Any]) -> None:
    for message in values.get("messages", ()):
        if message.id is None:
            continue
        match message:
            case HumanMessage() if (
                message.additional_kwargs.get(LC_SOURCE_METADATA_KEY)
                != LC_SOURCE_SUMMARIZATION
            ):
                text, attachments = read_user_message(message)
                item = {"role": "user", "text": text}
                if attachments:
                    item["attachments"] = attachments
            case AIMessage() if message.text:
                item = {"role": "assistant", "text": message.text}
            case ToolMessage() if (
                message.name == "ask_clarification" and message.status == "success"
            ):
                item = {"role": "answer", "text": message.text}
            case ToolMessage():
                item = {
                    "role": "tool",
                    "text": message.text,
                    "name": message.name,
                    "status": message.status,
                }
            case _:
                continue
        session.messages[message.id] = item


def _public_state(session: Session, snapshot: StateSnapshot) -> dict[str, Any]:
    return {
        **session.summary(),
        "busy": session.busy,
        "messages": list(session.messages.values()),
        "pending": [_pending(item) for item in snapshot.interrupts],
        # 还有待执行节点且当前没有挂起的中断时，允许客户端重试。
        "can_retry": bool(snapshot.next and not snapshot.interrupts),
    }


class WorkspaceSessions:
    """在内存中维护会话元数据，并按会话协调图的执行。"""

    def __init__(
        self,
        graph: AgentGraph,
        documents: DocumentPipeline | None = None,
        *,
        document_requests: DocumentRequests | None = None,
    ) -> None:
        self._graph = graph
        self._documents = documents
        self._document_requests = document_requests or DocumentRequests()
        self._sessions: dict[UUID, Session] = {}
        self._runs: set[asyncio.Task[None]] = set()
        self._closing = False

    def list(self) -> list[dict[str, Any]]:
        # 会话按创建时间倒序返回，最新的排在最前。
        return [session.summary() for session in reversed(self._sessions.values())]

    def create(self) -> dict[str, Any]:
        session = Session(uuid4())
        self._sessions[session.id] = session
        return session.summary()

    async def state(self, session_id: UUID) -> dict[str, Any]:
        session = self._find(session_id)
        return _public_state(session, await self._graph.aget_state(session.config))

    async def start_run(self, session_id: UUID, body: RunInput) -> RunSubscription:
        if self._closing:
            raise SessionUnavailable("服务正在关闭。")
        session = self._find(session_id)
        if session.busy:
            raise SessionConflict("当前会话正在执行。")
        session.busy = True
        try:
            # 在发送 HTTP 响应头前校验请求，并把占用权交给应用持有的任务。
            snapshot = await self._graph.aget_state(session.config)
            run_input = await _run_input(
                body, snapshot, self._documents, self._document_requests
            )
            if self._closing:
                raise SessionUnavailable("服务正在关闭。")
            if isinstance(run_input, HumanMessage) or session.turn_id is None:
                session.turn_id = uuid4()
            if isinstance(run_input, HumanMessage) and session.title is None:
                title = user_message_title(run_input)
                session.title = " ".join(title.split())[:42]
            graph_input = (
                {"messages": [run_input.model_copy(update={"id": str(uuid4())})]}
                if isinstance(run_input, HumanMessage)
                else run_input
            )
            subscription = RunSubscription()
            task = asyncio.create_task(self._run(session, graph_input, subscription))
            self._runs.add(task)
            task.add_done_callback(self._runs.discard)
        except BaseException:
            session.busy = False
            raise
        return subscription

    async def shutdown(self) -> None:
        self._closing = True
        if self._runs:
            _, pending = await asyncio.wait(
                self._runs, timeout=_SHUTDOWN_TIMEOUT_SECONDS
            )
            if pending:
                LOGGER.warning("Cancelling %d agent runs during shutdown", len(pending))
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)

    async def _run(
        self,
        session: Session,
        run_input: dict[str, Any] | Command | None,
        subscription: RunSubscription,
    ) -> None:
        config = session.config
        request_id = uuid4()
        config["configurable"].update(
            {
                TURN_ID_CONFIG_KEY: str(session.turn_id),
                REQUEST_ID_CONFIG_KEY: str(request_id),
            }
        )
        terminal: SessionEvent | None = None
        try:
            try:
                async with aclosing(
                    self._graph.astream(
                        run_input, config, stream_mode=["messages", "values"]
                    )
                ) as stream:
                    deltas = 0
                    async for mode, data in stream:
                        if mode == "values":
                            _record_messages(session, data)
                            continue
                        message, metadata = data
                        if (
                            isinstance(message, AIMessage)
                            and metadata.get("langgraph_node") == "model"
                            and (content := message.text)
                        ):
                            subscription.publish(
                                ("delta", {"id": message.id, "text": content})
                            )
                            deltas += 1
                            # 已排队的图事件可能连续返回，让 SSE 有机会取走突发增量。
                            if deltas % (_SUBSCRIPTION_CAPACITY // 2) == 0:
                                await asyncio.sleep(0)
            except Exception:
                LOGGER.exception("Agent execution failed for session %s", session.id)
                subscription.publish(
                    (
                        "error",
                        {
                            "message": "Agent 执行失败。请检查服务端日志，或重试当前执行。"
                        },
                    )
                )

            try:
                snapshot = await self._graph.aget_state(config)
                _record_messages(session, snapshot.values)
                state = _public_state(session, snapshot)
                state["busy"] = False
                terminal = "state", state
            except Exception:
                LOGGER.exception(
                    "Final state unavailable for session %s (request %s)",
                    session.id,
                    request_id,
                )
                terminal = (
                    "error",
                    {
                        "code": "state_unavailable",
                        "message": "无法读取最终会话状态。请刷新会话。",
                    },
                )
        finally:
            session.busy = False
            subscription.finish(terminal)

    def _find(self, session_id: UUID) -> Session:
        try:
            return self._sessions[session_id]
        except KeyError:
            raise SessionNotFound("会话不存在。") from None


async def _run_input(
    body: RunInput,
    snapshot: StateSnapshot,
    documents: DocumentPipeline | None,
    document_requests: DocumentRequests,
) -> HumanMessage | Command | None:
    # 当前图上的挂起中断及其类型，作为 resume/retry 校验的依据。
    pending = {item.id: _pending(item)["type"] for item in snapshot.interrupts}
    if body.resume is not None:
        # resume 的键必须与当前挂起的中断一一对应，防止用过期的待办快照提交回答。
        if pending.keys() != body.resume.keys():
            raise SessionConflict("待处理事项已变化，请刷新会话。")
        responses = {}
        for key, response in body.resume.items():
            expected = Answer if pending[key] == "clarification" else Decision
            if pending[key] == "unsupported" or not isinstance(response, expected):
                raise InvalidResume("提交内容与待处理事项不匹配。")
            responses[key] = response.model_dump()
        # 用 Command(resume=...) 恢复图中挂起的中断。
        return Command(resume=responses)
    if pending:
        raise SessionConflict("请先处理当前的审批或澄清。")
    if body.retry:
        if not snapshot.next:
            raise SessionConflict("当前没有可重试的执行。")
        # retry 时传入 None，让 LangGraph 从上一个检查点重新执行。
        return None
    if snapshot.next:
        raise SessionConflict("当前执行尚未完成，请先重试。")
    if body.attachments:
        return await document_requests.run(
            chat_attachment_message, documents, body.message, body.attachments
        )
    return HumanMessage(content=body.message)
