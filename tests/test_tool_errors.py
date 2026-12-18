from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase

from langchain.agents import create_agent
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, interrupt

from harness.agents.configured import open_agent
from harness.agents.subagents import SubagentsMiddleware, SubagentSpec
from harness.config import ConfigError
from harness.middleware import ToolErrorMiddleware
from tests.helpers import RecordingModel, tool_call


@tool
def lookup(number: int) -> str:
    """Look up an item by number."""
    return f"Item {number}"


@tool
def slow_operation() -> str:
    """Call a slow service."""
    raise TimeoutError("private backend endpoint")


@tool
def unknown_failure() -> str:
    """Call a service with an unclassified failure."""
    raise RuntimeError("private runtime detail")


@tool
def needs_confirmation() -> str:
    """Ask for confirmation before proceeding."""
    return interrupt("Proceed?")


@tool
async def remote_lookup(runtime: ToolRuntime) -> Command:
    """Return a failed response in an MCP tool's normalized message format."""
    return Command(
        update={
            "messages": [
                ToolMessage(
                    "private remote detail",
                    tool_call_id=runtime.tool_call_id,
                    status="error",
                    artifact={"resource": "retained"},
                    response_metadata={"existing": True},
                )
            ]
        }
    )


def tool_messages(messages):
    return [message for message in messages if isinstance(message, ToolMessage)]


class ToolErrorTests(TestCase):
    def test_preserves_existing_timeout_for_the_same_tool_call(self):
        request = SimpleNamespace(
            tool=lookup, tool_call={"id": "one", "name": "lookup", "args": {}}
        )
        middleware = ToolErrorMiddleware()
        for reported, expected in (
            ("timeout", "timeout"),
            ([], "reported_failure"),
            (None, "reported_failure"),
        ):
            metadata = (
                {"tool_error": {"kind": reported, "exception_type": "TimeoutError"}}
                if reported is not None
                else {}
            )
            message = ToolMessage(
                "Private details",
                tool_call_id="one",
                status="error",
                response_metadata=metadata,
            )
            result = middleware.wrap_tool_call(
                request, lambda _, message=message: message
            )
            error = result.response_metadata["tool_error"]
            self.assertEqual(error["kind"], expected)
            self.assertNotIn("Private details", result.content)
            if expected == "timeout":
                self.assertEqual(error["exception_type"], "TimeoutError")
                self.assertIn("Check whether the operation completed", result.content)
        unmatched = message.model_copy(update={"tool_call_id": "another"})
        self.assertIs(
            middleware.wrap_tool_call(request, lambda _: unmatched), unmatched
        )

    def test_attributes_parallel_failures_by_call_id_and_preserves_success(self):
        model = RecordingModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "missing", "name": "missing", "args": {}},
                        {
                            "id": "input",
                            "name": "lookup",
                            "args": {"number": "private input"},
                        },
                        {"id": "timeout", "name": "slow_operation", "args": {}},
                        {"id": "runtime", "name": "unknown_failure", "args": {}},
                        {"id": "success", "name": "lookup", "args": {"number": 1}},
                    ],
                ),
                AIMessage(content="Handled"),
            ]
        )
        agent = create_agent(
            model,
            tools=[lookup, slow_operation, unknown_failure],
            middleware=[ToolErrorMiddleware()],
        )
        result = agent.invoke({"messages": [HumanMessage("Find it")]})
        self.assertEqual(result["messages"][-1].text, "Handled")
        replies = {
            message.tool_call_id: message
            for message in tool_messages(model.requests[-1])
        }
        for call_id, kind in (
            ("missing", "unknown_tool"),
            ("input", "invalid_arguments"),
            ("timeout", "timeout"),
            ("runtime", "execution_error"),
        ):
            with self.subTest(call_id=call_id):
                self.assertEqual(replies[call_id].status, "error")
                self.assertEqual(
                    replies[call_id].response_metadata["tool_error"]["kind"], kind
                )
                self.assertEqual(
                    replies[call_id].response_metadata["tool_error"]["source"], "tool"
                )
                self.assertIn(kind, replies[call_id].text)
                self.assertNotIn("private", replies[call_id].text)
        self.assertEqual(replies["success"].text, "Item 1")
        self.assertNotIn("tool_error", replies["success"].response_metadata)

    def test_interrupt_can_be_resumed(self):
        model = RecordingModel(
            responses=[tool_call("needs_confirmation", {}), AIMessage(content="Done")]
        )
        agent = create_agent(
            model,
            tools=[needs_confirmation],
            middleware=[ToolErrorMiddleware()],
            checkpointer=InMemorySaver(),
        )
        config = {"configurable": {"thread_id": "confirmation"}}
        paused = agent.invoke({"messages": [HumanMessage("Start")]}, config)
        self.assertEqual(paused["__interrupt__"][0].value, "Proceed?")
        result = agent.invoke(Command(resume="Approved"), config)
        self.assertEqual(tool_messages(result["messages"])[0].text, "Approved")

    def test_yaml_rejects_an_mcp_alias_outside_the_agents_tool_list(self):
        with TemporaryDirectory() as directory:
            global_path = Path(directory) / "global.yaml"
            global_path.write_text("{}", encoding="utf-8")
            agent_path = Path(directory) / "agent.yaml"
            agent_path.write_text(
                "model: {protocol: fixture, model: chat}\n"
                "tool_errors: {mcp_tools: [not_enabled]}\n",
                encoding="utf-8",
            )
            with (
                self.assertRaisesRegex(
                    ConfigError, r"tool_errors\.mcp_tools.*not_enabled"
                ),
                open_agent(global_path, agent_path, tools={"not_enabled": lookup}),
            ):
                self.fail("The Agent accepted an inactive MCP alias")


class AsyncToolErrorTests(IsolatedAsyncioTestCase):
    async def test_yaml_attributes_mcp_command_using_registered_alias(self):
        model = RecordingModel(
            responses=[tool_call("remote_lookup", {}), AIMessage(content="Recovered")]
        )
        with TemporaryDirectory() as directory:
            global_path = Path(directory) / "global.yaml"
            global_path.write_text("{}", encoding="utf-8")
            agent_path = Path(directory) / "agent.yaml"
            agent_path.write_text(
                "model: {protocol: fixture, model: chat}\n"
                "tools: [docs]\n"
                "tool_errors: {mcp_tools: [docs]}\n"
                "tool_output: {max_tokens_per_result: 100, max_total_tokens: 200}\n",
                encoding="utf-8",
            )
            with open_agent(
                global_path,
                agent_path,
                tools={"docs": remote_lookup},
                adapters={"fixture": lambda **kwargs: model},
            ) as agent:
                await agent.ainvoke({"messages": [HumanMessage("Search")]})
        actual = tool_messages(model.requests[-1])[0]
        self.assertEqual(actual.tool_call_id, "remote_lookup")
        self.assertEqual(actual.response_metadata["tool_error"]["source"], "mcp")
        self.assertEqual(
            actual.response_metadata["tool_error"]["kind"], "reported_failure"
        )
        self.assertEqual(actual.artifact, {"resource": "retained"})
        self.assertTrue(actual.response_metadata["existing"])
        self.assertNotIn("private", actual.text)

    async def test_attributes_handled_delegate_failure_to_subagent(self):
        model = RecordingModel(
            responses=[
                tool_call("delegate", {"name": "editor", "task": "   "}),
                AIMessage(content="Recovered"),
            ]
        )
        agent = create_agent(
            model,
            middleware=[
                ToolErrorMiddleware(),
                SubagentsMiddleware(
                    [SubagentSpec("editor", "Edit", "Edit briefly.", model=model)]
                ),
            ],
        )
        await agent.ainvoke({"messages": [HumanMessage("Delegate")]})
        reply = tool_messages(model.requests[-1])[0]
        self.assertEqual(reply.response_metadata["tool_error"]["source"], "subagent")
        self.assertEqual(reply.response_metadata["tool_error"]["subagent"], "editor")
        self.assertEqual(
            reply.response_metadata["tool_error"]["kind"], "reported_failure"
        )
