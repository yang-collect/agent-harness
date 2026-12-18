from asyncio import Event, create_task, gather, wait_for
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
from unittest import IsolatedAsyncioTestCase
from uuid import uuid4

from langchain.tools import tool
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, interrupt

from harness.agents.configured import open_agent
from harness.config import ConfigError, load_agent_config
from harness.limits import CallLimitExceededError
from harness.usage import TokenUsageCallbackHandler
from tests.helpers import RecordingModel, tool_call
from tests.test_usage import StreamingModel


class CallLimitTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.global_path = self.write(
            "global.yaml",
            """
            subagents:
              editor: {description: Edit the draft, config: editor.yaml}
            """,
        )

    def write(self, name, content):
        path = self.root / name
        path.write_text(dedent(content).lstrip(), encoding="utf-8")
        return path

    def agent(self, settings, models, **kwargs):
        return open_agent(
            self.global_path,
            self.write(
                "agent.yaml",
                "model: {protocol: demo, model: writer}\n" + dedent(settings).lstrip(),
            ),
            adapters={"demo": lambda *, model: models[model]},
            **kwargs,
        )

    def test_config_accepts_zero_and_rejects_invalid_counts(self):
        def config(limit):
            return self.write(
                "agent.yaml",
                f"model: writer\ncall_limits: {{llm_calls: {limit}}}\n",
            )

        self.assertEqual(load_agent_config(config(0)).call_limits.llm_calls, 0)
        for value in (-1, "true", '"3"', 1.5):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ConfigError, r"call_limits\.llm_calls"),
            ):
                load_agent_config(config(value))

    def test_limits_reset_for_new_turn_on_same_thread(self):
        writer = RecordingModel(
            responses=[AIMessage(content="First"), AIMessage(content="Second")]
        )
        config = {"configurable": {"thread_id": "shared"}}
        with self.agent(
            "call_limits: {llm_calls: 1}",
            {"writer": writer},
            checkpointer=InMemorySaver(),
        ) as agent:
            agent = agent.with_config(tags=["test-call-limits"])
            first = agent.invoke({"messages": [("user", "First turn")]}, config)
            second = agent.invoke({"messages": [("user", "Second turn")]}, config)

        self.assertEqual(first["messages"][-1].text, "First")
        self.assertEqual(second["messages"][-1].text, "Second")

    def test_total_limit_blocks_a_model_even_with_llm_quota_left(self):
        @tool
        def lookup() -> str:
            """Look up a document."""
            return "Found"

        writer = RecordingModel(
            responses=[tool_call("lookup", {}), AIMessage(content="Unexpected")]
        )
        with (
            self.agent(
                "tools: [lookup]\ncall_limits: {total_calls: 2, llm_calls: 3}",
                {"writer": writer},
                tools={"lookup": lookup},
            ) as agent,
            self.assertRaises(CallLimitExceededError) as blocked,
        ):
            agent.invoke({"messages": [("user", "Look it up")]})

        self.assertEqual(blocked.exception.dimension, "total_calls")
        self.assertEqual(len(writer.requests), 1)

    def test_interrupted_tool_gets_fresh_budget_when_resumed(self):
        @tool
        def confirm() -> str:
            """Ask for confirmation before acting."""
            return interrupt("Proceed?")

        writer = RecordingModel(
            responses=[tool_call("confirm", {}), AIMessage(content="Done")]
        )
        config = {"configurable": {"thread_id": "approval"}}
        with self.agent(
            "tools: [confirm]\ncall_limits: {tool_calls: 1, llm_calls: 1}",
            {"writer": writer},
            tools={"confirm": confirm},
            checkpointer=InMemorySaver(),
        ) as agent:
            interrupted = agent.invoke({"messages": [("user", "Confirm")]}, config)
            resumed = agent.invoke(Command(resume="Approved"), config)

        self.assertIn("__interrupt__", interrupted)
        self.assertEqual(resumed["messages"][-2].text, "Approved")
        self.assertEqual(resumed["messages"][-1].text, "Done")

    def test_failed_tool_execution_consumes_its_slot(self):
        executions = []

        @tool
        def lookup() -> str:
            """Look up a document."""
            executions.append("attempted")
            raise TimeoutError("Service timed out")

        retry = AIMessage(
            content="", tool_calls=[{"id": "retry", "name": "lookup", "args": {}}]
        )
        writer = RecordingModel(
            responses=[tool_call("lookup", {}), retry, AIMessage(content="Unavailable")]
        )
        with self.agent(
            "tools: [lookup]\ncall_limits: {tool_calls: 1}\ntool_errors: {}",
            {"writer": writer},
            tools={"lookup": lookup},
        ) as agent:
            result = agent.invoke({"messages": [("user", "Try the lookup")]})

        self.assertEqual(executions, ["attempted"])
        blocked = next(
            message
            for message in result["messages"]
            if isinstance(message, ToolMessage) and message.tool_call_id == "retry"
        )
        self.assertEqual(
            blocked.response_metadata["call_limit"]["dimension"], "tool_calls"
        )

    async def test_parallel_mcp_attempts_share_quota_and_count_once_toward_total(self):
        executions = []

        @tool
        async def fetch(query: str) -> str:
            """Fetch a document."""
            executions.append(query)
            return query

        writer = RecordingModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "fetch", "args": {"query": "first"}, "id": "one"},
                        {"name": "fetch", "args": {"query": "second"}, "id": "two"},
                    ],
                ),
                AIMessage(content="Done"),
            ]
        )
        with self.agent(
            """
            tools: [docs]
            mcp_tools: [docs]
            tool_errors: {}
            call_limits: {total_calls: 3, tool_calls: 2, mcp_calls: 1}
            """,
            {"writer": writer},
            tools={"docs": fetch},
        ) as agent:
            result = await agent.ainvoke({"messages": [("user", "Fetch both")]})

        self.assertEqual(len(executions), 1)
        messages = [
            message
            for message in result["messages"]
            if isinstance(message, ToolMessage)
        ]
        self.assertEqual({message.tool_call_id for message in messages}, {"one", "two"})
        blocked = next(message for message in messages if message.status == "error")
        self.assertEqual(
            blocked.response_metadata["call_limit"]["dimension"], "mcp_calls"
        )
        self.assertEqual(result["messages"][-1].text, "Done")

    async def test_mcp_limit_uses_tool_classification_without_error_middleware(self):
        @tool
        def fetch(query: str) -> str:
            """Fetch a document."""
            self.fail("An MCP tool ran with no MCP calls left")

        writer = RecordingModel(
            responses=[
                tool_call("fetch", {"query": "draft"}),
                AIMessage(content="Done"),
            ]
        )
        with self.agent(
            "tools: [docs]\nmcp_tools: [docs]\ncall_limits: {mcp_calls: 0}",
            {"writer": writer},
            tools={"docs": fetch},
        ) as agent:
            result = await agent.ainvoke({"messages": [("user", "Fetch a document")]})

        (blocked,) = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        self.assertEqual(
            blocked.response_metadata["call_limit"]["dimension"], "mcp_calls"
        )

    async def test_parallel_delegation_shares_root_llm_quota(self):
        self.write(
            "editor.yaml",
            "model: {protocol: demo, model: editor}\nsystem_prompt: Edit.",
        )
        writer = RecordingModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "one",
                            "name": "delegate",
                            "args": {"name": "editor", "task": "Edit A"},
                        },
                        {
                            "id": "two",
                            "name": "delegate",
                            "args": {"name": "editor", "task": "Edit B"},
                        },
                    ],
                )
            ]
        )
        editor = RecordingModel(responses=[AIMessage(content="Edited")])
        with (
            self.agent(
                "subagents: [editor]\ncall_limits: {llm_calls: 2}",
                {"writer": writer, "editor": editor},
            ) as agent,
            self.assertRaises(CallLimitExceededError) as blocked,
        ):
            await agent.ainvoke({"messages": [("user", "Edit both")]})

        self.assertEqual(blocked.exception.dimension, "llm_calls")
        self.assertEqual(len(writer.requests), 1)
        self.assertEqual(len(editor.requests), 1)

    def test_summary_spends_the_same_llm_quota_as_main_model(self):
        writer = RecordingModel(responses=[AIMessage(content="Done")])
        summary = RecordingModel(responses=[AIMessage(content="Condensed")])
        with (
            self.agent(
                """
            call_limits: {llm_calls: 1}
            summary:
              model: {protocol: demo, model: summary}
              trigger: {unit: messages, value: 3}
              keep: {unit: messages, value: 1}
            """,
                {"writer": writer, "summary": summary},
            ) as agent,
            self.assertRaises(CallLimitExceededError) as blocked,
        ):
            list(
                agent.stream(
                    {"messages": [("user", "A"), ("assistant", "B"), ("user", "C")]}
                )
            )

        self.assertEqual(blocked.exception.dimension, "llm_calls")
        self.assertEqual(len(summary.requests), 1)
        self.assertEqual(writer.requests, [])

    async def test_concurrent_root_invocations_have_independent_limits(self):
        writer = RecordingModel(responses=[AIMessage(content="Done")])
        with self.agent("call_limits: {llm_calls: 1}", {"writer": writer}) as agent:
            results = await gather(
                agent.ainvoke({"messages": [("user", "First")]}, {"run_name": "first"}),
                agent.ainvoke(
                    {"messages": [("user", "Second")]}, {"run_name": "second"}
                ),
            )

        self.assertEqual(
            [result["messages"][-1].text for result in results], ["Done", "Done"]
        )

    async def test_reused_active_run_id_cannot_replace_another_budget(self):
        started = Event()
        finish = Event()

        class BlockingModel(RecordingModel):
            async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
                if messages[-1].text == "First":
                    started.set()
                    await finish.wait()
                return self._generate(messages, stop, run_manager, **kwargs)

        @tool
        async def lookup() -> str:
            """Look up a document."""
            return "Found"

        writer = BlockingModel(
            responses=[
                AIMessage(content="Done"),
                tool_call("lookup", {}),
                AIMessage(content="Unexpected second call"),
            ]
        )
        config = {"run_id": uuid4()}
        with self.agent(
            "tools: [lookup]\ncall_limits: {llm_calls: 1}",
            {"writer": writer},
            tools={"lookup": lookup},
        ) as agent:
            first = create_task(
                agent.ainvoke({"messages": [("user", "First")]}, config)
            )
            try:
                await wait_for(started.wait(), timeout=3)
                second = await agent.ainvoke({"messages": [("user", "Second")]}, config)
            finally:
                finish.set()
                with self.assertRaises(CallLimitExceededError):
                    await first

        self.assertEqual(second["messages"][-1].text, "Done")
        self.assertEqual(len(writer.requests), 2)

    def test_model_invoked_inside_tool_spends_llm_quota(self):
        helper = RecordingModel(responses=[AIMessage(content="Looked up")])

        @tool
        def lookup() -> str:
            """Look up a document with a model."""
            return helper.invoke("Lookup").text

        writer = RecordingModel(
            responses=[tool_call("lookup", {}), AIMessage(content="Done")]
        )
        with (
            self.agent(
                "tools: [lookup]\ncall_limits: {llm_calls: 1}\ntool_errors: {}",
                {"writer": writer},
                tools={"lookup": lookup},
            ) as agent,
            self.assertRaises(CallLimitExceededError) as blocked,
        ):
            agent.invoke({"messages": [("user", "Lookup")]})

        self.assertEqual(blocked.exception.dimension, "llm_calls")
        self.assertEqual(helper.requests, [])
        self.assertEqual(len(writer.requests), 1)

    def test_delegate_consumes_a_slot_in_the_child_tools_budget(self):
        self.write(
            "editor.yaml",
            "model: {protocol: demo, model: editor}\nsystem_prompt: Edit.\ntools: [edit]",
        )

        @tool
        def edit() -> str:
            """Edit the draft."""
            self.fail("the child tool exceeded the shared limit")

        writer = RecordingModel(
            responses=[
                tool_call("delegate", {"name": "editor", "task": "Edit it"}),
                AIMessage(content="Done"),
            ]
        )
        editor = RecordingModel(
            responses=[tool_call("edit", {}), AIMessage(content="No edit")]
        )
        with self.agent(
            "subagents: [editor]\ncall_limits: {tool_calls: 1}",
            {"writer": writer, "editor": editor},
            tools={"edit": edit},
        ) as agent:
            result = agent.invoke({"messages": [("user", "Edit this")]})

        blocked = next(
            message
            for message in editor.requests[-1]
            if isinstance(message, ToolMessage)
        )
        self.assertEqual(
            blocked.response_metadata["call_limit"]["dimension"], "tool_calls"
        )
        self.assertEqual(result["messages"][-1].text, "Done")

    async def test_stream_chunks_share_one_call_and_preserve_usage_callback(self):
        writer = StreamingModel(responses=[])
        usage = TokenUsageCallbackHandler()
        with (
            self.agent("call_limits: {llm_calls: 1}", {"writer": writer}) as agent,
            usage,
        ):
            chunks = [
                chunk.text
                async for chunk, _ in agent.astream(
                    {"messages": [("user", "Hello")]},
                    {"callbacks": [usage]},
                    stream_mode="messages",
                )
            ]

        self.assertEqual("".join(chunks), "Hello")
        self.assertEqual(usage.report().reported_calls, 1)

    async def test_zero_quota_blocks_async_event_stream_before_provider_call(self):
        writer = RecordingModel(responses=[AIMessage(content="Should not run")])
        with (
            self.agent("call_limits: {llm_calls: 0}", {"writer": writer}) as agent,
            self.assertRaises(CallLimitExceededError) as blocked,
        ):
            async for _ in agent.astream_events(
                {"messages": [("user", "Hi")]}, version="v2"
            ):
                pass

        self.assertEqual(blocked.exception.limit, 0)
        self.assertEqual(writer.requests, [])
