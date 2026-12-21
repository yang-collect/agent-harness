from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase

from langchain.agents import create_agent
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from harness.agents.configured import open_agent
from harness.agents.subagents import SubagentsMiddleware, SubagentSpec
from harness.middleware import ToolOutputMiddleware
from tests.helpers import RecordingModel, tool_call


@tool
def report() -> str:
    """Return a report."""
    return "intro " + "字" * 500 + " conclusion"


@tool
def tiny_result() -> str:
    """Return a short result."""
    return "OK"


@tool
async def mcp_result(runtime: ToolRuntime) -> Command:
    """Return an MCP-shaped result with text, media and a host artifact."""
    return Command(
        update={
            "messages": [
                ToolMessage(
                    [
                        {"type": "text", "text": "MCP facts: " + "A" * 120},
                        {"type": "image", "url": "https://example.com/figure.png"},
                    ],
                    tool_call_id=runtime.tool_call_id,
                    artifact={"resource_id": "figure"},
                    status="error",
                )
            ]
        }
    )


def tool_messages(messages):
    return [message for message in messages if isinstance(message, ToolMessage)]


class ToolOutputTests(TestCase):
    def test_limits_utf8_text_preserving_both_ends_and_short_results(self):
        model = RecordingModel(
            responses=[
                tool_call("report", {}),
                tool_call("tiny_result", {}),
                AIMessage(content="Done"),
            ]
        )
        agent = create_agent(
            model,
            tools=[report, tiny_result],
            middleware=[ToolOutputMiddleware(max_tokens_per_result=80)],
        )
        result = agent.invoke({"messages": [HumanMessage("Start")]})
        clipped, short = tool_messages(model.requests[-1])
        self.assertLessEqual(len(clipped.text.encode("utf-8")), 80)
        self.assertTrue(clipped.text.startswith("intro"))
        self.assertIn("[truncated]", clipped.text)
        self.assertTrue(clipped.text.endswith("conclusion"))
        self.assertEqual(clipped.tool_call_id, "report")
        self.assertEqual(short.text, "OK")
        self.assertEqual(tool_messages(result["messages"]), [clipped, short])

    def test_changed_outputs_emit_output_changed_events(self):
        class FakeLogger:
            def __init__(self):
                self.calls = []

            def emit(self, **kwargs):
                self.calls.append(kwargs)

        logger = FakeLogger()
        middleware = ToolOutputMiddleware(
            max_tokens_per_result=20, max_total_tokens=40, telemetry_logger=logger
        )
        messages = [
            HumanMessage("Start"),
            ToolMessage("c" * 30, tool_call_id="call-3", name="report"),
            ToolMessage("b" * 50, tool_call_id="call-2", name="report"),
            ToolMessage("a" * 50, tool_call_id="call-1", name="report"),
        ]
        updates = middleware.before_model({"messages": messages}, None)
        # 从最新向前分配:call-1/call-2 按单结果限额截断(各占 20 字节),
        # call-3 因总预算耗尽被清空,三条改写都发事件。
        self.assertEqual(len(logger.calls), 3)
        by_call = {call["attributes"]["gen_ai.tool.call.id"]: call for call in logger.calls}
        truncated = by_call["call-1"]
        self.assertEqual(truncated["event_name"], "harness.tool.output_changed")
        self.assertEqual(truncated["attributes"]["harness.reason"], "per_result_limit")
        self.assertEqual(truncated["attributes"]["harness.tool.output_bytes.before"], 50)
        self.assertEqual(truncated["attributes"]["harness.tool.output_bytes.after"], 20)
        self.assertEqual(truncated["attributes"]["harness.limit.value"], 20)
        cleared = by_call["call-3"]
        self.assertEqual(cleared["attributes"]["harness.reason"], "total_token_budget")
        self.assertEqual(cleared["attributes"]["harness.tool.output_bytes.before"], 30)
        self.assertEqual(cleared["attributes"]["harness.tool.output_bytes.after"], 0)
        self.assertEqual(len(updates["messages"]), 3)
        # 未配置遥测时行为不变,只改写不发事件。
        plain = ToolOutputMiddleware(max_tokens_per_result=20, max_total_tokens=40)
        self.assertIsNotNone(plain.before_model({"messages": messages}, None))

    def test_structured_list_content_stays_intact_until_truncated(self):
        class FakeLogger:
            def __init__(self):
                self.calls = []

            def emit(self, **kwargs):
                self.calls.append(kwargs)

        content = [
            {"type": "text", "text": "MCP facts: " + "A" * 40},
            {"type": "image", "url": "https://example.com/figure.png"},
        ]
        messages = [
            HumanMessage("Start"),
            ToolMessage(content, tool_call_id="call-1", name="report"),
        ]
        # 未截断:块列表内容原样保留,不拍平、不更新、不发 output_changed 事件。
        logger = FakeLogger()
        relaxed = ToolOutputMiddleware(
            max_tokens_per_result=200, max_total_tokens=400, telemetry_logger=logger
        )
        self.assertIsNone(relaxed.before_model({"messages": messages}, None))
        self.assertEqual(messages[1].content, content)
        self.assertEqual(logger.calls, [])
        # 超出单结果限额:才把拍平截断文本写回并发出事件。
        tight_logger = FakeLogger()
        tight = ToolOutputMiddleware(
            max_tokens_per_result=30, max_total_tokens=100, telemetry_logger=tight_logger
        )
        updates = tight.before_model({"messages": messages}, None)
        (updated,) = updates["messages"]
        self.assertIn("MCP facts", updated.content)
        self.assertIn("[truncated]", updated.content)
        (event,) = tight_logger.calls
        self.assertEqual(event["attributes"]["harness.reason"], "per_result_limit")

    def test_parallel_calls_share_budget_and_preserve_every_tool_call_id(self):
        model = RecordingModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"id": f"call-{index}", "name": "report", "args": {}}
                        for index in range(4)
                    ],
                ),
                AIMessage(content="Done"),
            ]
        )
        agent = create_agent(
            model,
            tools=[report],
            middleware=[
                ToolOutputMiddleware(max_tokens_per_result=64, max_total_tokens=96)
            ],
        )
        agent.invoke({"messages": [HumanMessage("Start")]})
        results = tool_messages(model.requests[-1])
        self.assertEqual(
            [message.tool_call_id for message in results],
            [f"call-{index}" for index in range(4)],
        )
        self.assertLessEqual(sum(len(message.text.encode()) for message in results), 96)
        # 预算从最新向前分配:4 个结果按 64/32/0/0 字节分掉总预算 96,
        # 最旧的 call-0 分文不得被清空,但 4 个 tool_call_id 必须全部保留。
        self.assertEqual(results[0].text, "")
        self.assertTrue(results[-1].text.endswith("conclusion"))

    def test_yaml_budget_runs_before_conversation_summary(self):
        main = RecordingModel(responses=[AIMessage(content="Done")])
        summary = RecordingModel(responses=[AIMessage(content="History")])
        with TemporaryDirectory() as directory:
            global_path = Path(directory) / "global.yaml"
            global_path.write_text("{}", encoding="utf-8")
            agent_path = Path(directory) / "agent.yaml"
            agent_path.write_text(
                "model: {protocol: fixture, model: main}\n"
                "tool_output: {max_tokens_per_result: 80, max_total_tokens: 160}\n"
                "summary:\n"
                "  model: {protocol: fixture, model: compact}\n"
                "  trigger: {unit: messages, value: 4}\n"
                "  keep: {unit: messages, value: 2}\n",
                encoding="utf-8",
            )
            with open_agent(
                global_path,
                agent_path,
                adapters={
                    "fixture": lambda *, model: {"main": main, "compact": summary}[
                        model
                    ]
                },
            ) as agent:
                agent.invoke(
                    {
                        "messages": [
                            HumanMessage("Find it"),
                            tool_call("report", {}),
                            ToolMessage(
                                "intro " + "z" * 400 + " conclusion",
                                tool_call_id="report",
                            ),
                            AIMessage(content="Found it"),
                            HumanMessage("Continue"),
                        ]
                    }
                )
        summary_input = "\n".join(message.text for message in summary.requests[0])
        self.assertIn("[truncated]", summary_input)
        self.assertNotIn("z" * 100, summary_input)


class AsyncToolOutputTests(IsolatedAsyncioTestCase):
    async def test_caps_mcp_shaped_command_and_delegated_reply_for_the_parent(self):
        parent = RecordingModel(
            responses=[
                tool_call("mcp_result", {}),
                tool_call("delegate", {"name": "editor", "task": "Review"}),
                AIMessage(content="Done"),
            ]
        )
        child = RecordingModel(
            responses=[AIMessage(content="Findings: " + "B" * 200 + " end")]
        )
        agent = create_agent(
            parent,
            tools=[mcp_result],
            middleware=[
                ToolOutputMiddleware(max_tokens_per_result=80),
                SubagentsMiddleware(
                    [
                        SubagentSpec(
                            "editor", "Review documents", "Be concise.", model=child
                        )
                    ]
                ),
            ],
        )
        await agent.ainvoke({"messages": [HumanMessage("Start")]})
        mcp, delegated = tool_messages(parent.requests[-1])
        self.assertTrue(mcp.text.startswith("MCP facts:"))
        self.assertNotIn("figure.png", mcp.text)
        self.assertEqual(mcp.status, "error")
        self.assertEqual(mcp.artifact, {"resource_id": "figure"})
        self.assertTrue(delegated.text.startswith("Findings:"))
        self.assertTrue(delegated.text.endswith("end"))
        self.assertEqual(delegated.tool_call_id, "delegate")
        self.assertTrue(
            all(len(message.text.encode()) <= 80 for message in (mcp, delegated))
        )
