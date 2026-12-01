from unittest import IsolatedAsyncioTestCase, TestCase

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import ValidationError

from harness.middleware import ClarificationMiddleware, ToolErrorMiddleware
from tests.helpers import RecordingModel, tool_call


class ClarificationTests(TestCase):
    def test_invalid_answer_leaves_clarification_pending_for_retry(self):
        model = RecordingModel(
            responses=[
                tool_call("ask_clarification", {"question": "Which edition?"}),
                AIMessage(content="I will use the print edition."),
            ]
        )
        agent = create_agent(
            model,
            middleware=[ToolErrorMiddleware(), ClarificationMiddleware()],
            checkpointer=InMemorySaver(),
        )
        config = {"configurable": {"thread_id": "edition"}}

        paused = agent.invoke(
            {"messages": [{"role": "user", "content": "Review the book."}]}, config
        )
        (request,) = paused["__interrupt__"]
        self.assertEqual(
            request.value, {"type": "clarification", "question": "Which edition?"}
        )
        self.assertEqual(
            request.response_schema["properties"]["answer"]["type"], "string"
        )
        with self.assertRaises(ValidationError):
            agent.invoke(Command(resume={request.id: {"answer": "  "}}), config)
        self.assertEqual(agent.get_state(config).interrupts[0].id, request.id)

        result = agent.invoke(
            Command(resume={request.id: {"answer": "Print edition"}}), config
        )
        answer = model.requests[-1][-1]
        self.assertIsInstance(answer, ToolMessage)
        self.assertEqual(answer.tool_call_id, "ask_clarification")
        self.assertEqual(answer.text, "Print edition")
        self.assertEqual(len(model.requests), 2)
        self.assertEqual(result["messages"][-1].text, "I will use the print edition.")


class AsyncClarificationTests(IsolatedAsyncioTestCase):
    async def test_routes_parallel_answers_to_their_tool_calls(self):
        model = RecordingModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "format",
                            "name": "ask_clarification",
                            "args": {"question": "Which format?"},
                        },
                        {
                            "id": "audience",
                            "name": "ask_clarification",
                            "args": {"question": "Which audience?"},
                        },
                    ],
                ),
                AIMessage(content="Done"),
            ]
        )
        agent = create_agent(
            model, middleware=[ClarificationMiddleware()], checkpointer=InMemorySaver()
        )
        config = {"configurable": {"thread_id": "format-and-audience"}}
        paused = await agent.ainvoke(
            {"messages": [{"role": "user", "content": "Draft the release notes."}]},
            config,
        )
        requests = {item.value["question"]: item.id for item in paused["__interrupt__"]}
        resumed = await agent.ainvoke(
            Command(
                resume={
                    requests["Which audience?"]: {"answer": "Developers"},
                    requests["Which format?"]: {"answer": "Markdown"},
                }
            ),
            config,
        )
        self.assertEqual(
            {
                message.tool_call_id: message.text
                for message in resumed["messages"]
                if isinstance(message, ToolMessage)
            },
            {"format": "Markdown", "audience": "Developers"},
        )
