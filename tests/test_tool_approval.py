from unittest import IsolatedAsyncioTestCase

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from harness.middleware import ToolApprovalMiddleware
from tests.helpers import RecordingModel


class AsyncToolApprovalTests(IsolatedAsyncioTestCase):
    async def test_async_tool_waits_for_approval_while_unselected_tool_runs(self):
        calls = []

        @tool
        async def read() -> str:
            """Read a draft."""
            calls.append("read")
            return "Draft"

        @tool
        async def publish() -> str:
            """Publish a draft."""
            calls.append("publish")
            return "Published"

        model = RecordingModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "read", "name": "read", "args": {}},
                        {"id": "publish", "name": "publish", "args": {}},
                    ],
                ),
                AIMessage(content="Done"),
            ]
        )
        agent = create_agent(
            model,
            tools=[read, publish],
            middleware=[ToolApprovalMiddleware(["publish"])],
            checkpointer=InMemorySaver(),
        )
        config = {"configurable": {"thread_id": "publish"}}
        paused = await agent.ainvoke(
            {"messages": [{"role": "user", "content": "Read and publish."}]}, config
        )
        (request,) = paused["__interrupt__"]
        self.assertEqual(request.value["name"], "publish")
        self.assertEqual(calls, ["read"])

        result = await agent.ainvoke(
            Command(resume={request.id: {"type": "approve"}}), config
        )
        self.assertEqual(calls, ["read", "publish"])
        self.assertEqual(
            {
                message.tool_call_id: message.text
                for message in result["messages"]
                if isinstance(message, ToolMessage)
            },
            {"read": "Draft", "publish": "Published"},
        )
