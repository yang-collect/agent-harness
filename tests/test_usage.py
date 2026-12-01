from asyncio import CancelledError, Event, Future, create_task, gather, run, wait_for
from unittest import TestCase

from langchain.agents import create_agent
from langchain_core.caches import InMemoryCache
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGenerationChunk
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from harness.agents.subagents import SubagentsMiddleware, SubagentSpec
from harness.middleware import SummarizationMiddleware
from harness.usage import TokenUsageCallbackHandler
from tests.helpers import RecordingModel


def message(text, input_tokens, output_tokens, **details):
    return AIMessage(
        content=text,
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            **details,
        },
    )


def user_input(text):
    return {"messages": [HumanMessage(content=text)]}


class StreamingModel(RecordingModel):
    fail: bool = False

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        yield ChatGenerationChunk(message=AIMessageChunk(content="Hel"))
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="lo",
                usage_metadata={
                    "input_tokens": 7,
                    "output_tokens": 3,
                    "total_tokens": 10,
                },
            )
        )
        if self.fail:
            raise RuntimeError("Stream failed")


class UsageTests(TestCase):
    def test_checkpoint_history_does_not_count_again(self):
        model = RecordingModel(
            responses=[
                message("First", 10, 2),
                message("Second", 15, 4).model_copy(
                    update={"response_metadata": {"model": "resolved-model"}}
                ),
            ]
        )
        agent = create_agent(model, name="assistant", checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": "conversation"}}
        first, second = TokenUsageCallbackHandler(), TokenUsageCallbackHandler()

        agent.invoke(user_input("First"), {**config, "callbacks": [first]})
        result = agent.invoke(user_input("Second"), {**config, "callbacks": [second]})

        self.assertEqual(len(result["messages"]), 4)
        self.assertEqual(first.report().total["total_tokens"], 12)
        report = second.report()
        self.assertEqual(report.total["total_tokens"], 19)
        self.assertEqual(report.reported_calls, 1)
        (call,) = report.calls
        self.assertEqual(call.agent_name, "assistant")
        self.assertEqual(call.response_model, "resolved-model")

    def test_summary_tokens_count_even_when_summary_is_rewritten_as_a_user_message(
        self,
    ):
        summarizer = RecordingModel(
            responses=[
                message("Earlier context", 40, 5, input_token_details={"cache_read": 9})
            ]
        )
        model = RecordingModel(
            responses=[
                message(
                    "Answer",
                    12,
                    3,
                    input_token_details={"cache_read": 2},
                    output_token_details={"reasoning": 1},
                )
            ]
        )
        agent = create_agent(
            model,
            middleware=[
                SummarizationMiddleware(
                    summarizer, trigger=("messages", 3), keep=("messages", 1)
                )
            ],
        )
        usage = TokenUsageCallbackHandler()

        agent.invoke(
            {
                "messages": [
                    HumanMessage("Old"),
                    AIMessage("Reply"),
                    HumanMessage("New"),
                ]
            },
            {"callbacks": [usage]},
        )

        report = usage.report()
        self.assertEqual(
            [call.purpose for call in report.calls], ["summarization", "chat"]
        )
        self.assertEqual(
            report.total,
            {
                "input_tokens": 52,
                "output_tokens": 8,
                "total_tokens": 60,
                "input_token_details": {"cache_read": 11},
                "output_token_details": {"reasoning": 1},
            },
        )

    def test_async_parallel_delegation_includes_tool_model_calls(self):
        tool_model = RecordingModel(responses=[message("Tool answer", 6, 2)])

        async def answer(state: dict) -> dict:
            return {"answer": (await tool_model.ainvoke(state["query"])).text}

        graph = StateGraph(dict)
        graph.add_node("model", answer)
        graph.add_edge(START, "model")
        graph.add_edge("model", END)
        lookup_graph = graph.compile(name="parent")

        async def lookup(query: str) -> str:
            """Find an answer using a model."""
            return (await lookup_graph.ainvoke({"query": query}))["answer"]

        child = RecordingModel(responses=[message("Child answer", 8, 2)] * 2)
        parent = RecordingModel(
            responses=[
                AIMessage(
                    content="",
                    usage_metadata={
                        "input_tokens": 10,
                        "output_tokens": 1,
                        "total_tokens": 11,
                    },
                    tool_calls=[
                        {
                            "id": "first",
                            "name": "delegate",
                            "args": {"name": "worker", "task": "Task A"},
                        },
                        {
                            "id": "second",
                            "name": "delegate",
                            "args": {"name": "worker", "task": "Task B"},
                        },
                        {"id": "third", "name": "lookup", "args": {"query": "Info"}},
                    ],
                ),
                message("Done", 20, 2),
            ]
        )
        agent = create_agent(
            parent,
            tools=[lookup],
            name="parent",
            middleware=[
                SubagentsMiddleware(
                    [SubagentSpec("worker", "Find answers", "Find the answer.")],
                    default_model=child,
                )
            ],
        )
        usage = TokenUsageCallbackHandler()

        run(agent.ainvoke(user_input("Find answers"), {"callbacks": [usage]}))

        report = usage.report()
        self.assertEqual(report.total["total_tokens"], 61)
        self.assertCountEqual(
            [(call.agent_name, call.caller) for call in report.calls],
            [
                ("parent", "agent"),
                ("parent", "agent"),
                ("parent", "tool"),
                ("worker", "agent"),
                ("worker", "agent"),
            ],
        )
        self.assertEqual(len({call.run_id for call in report.calls}), 5)

    def test_missing_usage_is_distinct_from_reported_zero(self):
        model = RecordingModel(responses=[AIMessage("Unknown"), message("Zero", 0, 0)])
        usage = TokenUsageCallbackHandler()

        model.invoke("First", {"callbacks": [usage]})
        model.invoke("Second", {"callbacks": [usage]})

        report = usage.report()
        self.assertEqual(report.reported_calls, 1)
        self.assertEqual(report.missing_usage_calls, 1)
        self.assertIsNone(report.calls[0].usage)
        self.assertEqual(report.calls[1].usage["total_tokens"], 0)

    def test_agent_stream_counts_final_usage_once(self):
        agent = create_agent(StreamingModel(responses=[]))
        usage = TokenUsageCallbackHandler()

        chunks = list(
            agent.stream(
                user_input("Hello"), {"callbacks": [usage]}, stream_mode="messages"
            )
        )

        self.assertEqual("".join(chunk.text for chunk, _ in chunks), "Hello")
        report = usage.report()
        self.assertEqual(report.reported_calls, 1)
        self.assertEqual(report.total["total_tokens"], 10)

    def test_failed_stream_keeps_usage_already_reported(self):
        usage = TokenUsageCallbackHandler()
        agent = create_agent(StreamingModel(responses=[], fail=True))

        with self.assertRaisesRegex(RuntimeError, "Stream failed"):
            list(
                agent.stream(
                    user_input("Hello"), {"callbacks": [usage]}, stream_mode="messages"
                )
            )

        (call,) = usage.report().calls
        self.assertEqual(call.outcome, "error")
        self.assertEqual(call.usage["total_tokens"], 10)

    def test_cancelled_invocation_reports_model_without_terminal_callback(self):
        usage = TokenUsageCallbackHandler()

        async def cancel_after_model_starts():
            started = Event()

            class BlockingModel(RecordingModel):
                async def _agenerate(
                    self, messages, stop=None, run_manager=None, **kwargs
                ):
                    started.set()
                    await Future()

            agent = create_agent(BlockingModel(responses=[]))

            with self.assertRaises(CancelledError), usage:
                task = create_task(
                    agent.ainvoke(user_input("Hello"), {"callbacks": [usage]})
                )
                await wait_for(started.wait(), timeout=1)
                task.cancel()
                await task

        run(cancel_after_model_starts())

        (call,) = usage.report().calls
        self.assertEqual(call.outcome, "cancelled")
        self.assertIsNone(call.usage)

    def test_langchain_response_cache_does_not_repeat_billable_usage(self):
        usage = TokenUsageCallbackHandler()
        model = RecordingModel(cache=InMemoryCache(), responses=[message("Hit", 8, 2)])

        model.invoke("Same", {"callbacks": [usage]})
        model.invoke("Same", {"callbacks": [usage]})

        report = usage.report()
        self.assertEqual(len(model.requests), 1)
        self.assertEqual(report.total["total_tokens"], 10)
        self.assertEqual(report.missing_usage_calls, 0)
        self.assertTrue(report.calls[1].cache_hit)

    def test_cache_replay_does_not_hide_usage_of_running_cache_miss(self):
        async def invoke_with_shared_cache():
            cached = Event()
            replay_finished = Event()

            class SharedCache(InMemoryCache):
                async def aupdate(self, prompt, llm_string, return_val):
                    await super().aupdate(prompt, llm_string, return_val)
                    cached.set()
                    await replay_finished.wait()

            model = RecordingModel(
                cache=SharedCache(), responses=[message("Hit", 8, 2)]
            )
            first, second = TokenUsageCallbackHandler(), TokenUsageCallbackHandler()
            task = create_task(model.ainvoke("Same", {"callbacks": [first]}))
            try:
                await wait_for(cached.wait(), timeout=1)
                await model.ainvoke("Same", {"callbacks": [second]})
            finally:
                replay_finished.set()
                await task
            return first.report(), second.report()

        first, second = run(invoke_with_shared_cache())

        self.assertEqual(first.total["total_tokens"], 10)
        self.assertEqual(second.total["total_tokens"], 0)
        self.assertTrue(second.calls[0].cache_hit)

    def test_concurrent_runs_keep_their_own_reports(self):
        agent = create_agent(RecordingModel(responses=[message("Answer", 8, 2)] * 2))
        first, second = TokenUsageCallbackHandler(), TokenUsageCallbackHandler()

        async def invoke_both():
            await gather(
                agent.ainvoke(user_input("First"), {"callbacks": [first]}),
                agent.ainvoke(user_input("Second"), {"callbacks": [second]}),
            )

        run(invoke_both())

        self.assertEqual(first.report().total["total_tokens"], 10)
        self.assertEqual(second.report().total["total_tokens"], 10)
        self.assertNotEqual(
            first.report().calls[0].run_id, second.report().calls[0].run_id
        )
