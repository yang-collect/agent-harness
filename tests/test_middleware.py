import json
from asyncio import run
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from langchain.agents import create_agent
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from harness.middleware import (
    MemoryContext,
    MemoryMiddleware,
    SummarizationMiddleware,
    TaskNotesMiddleware,
    TodoListMiddleware,
    TokenEstimationMiddleware,
    ToolHistoryMiddleware,
    ToolHistoryPolicy,
)
from harness.skills import SkillRegistry
from harness.skills.middleware import SkillsMiddleware
from tests.helpers import RecordingModel, tool_call

ESTIMATED_OUTPUT_TOKENS = 3000


class AsyncOnlyStore(InMemoryStore):
    def batch(self, ops):
        raise AssertionError("Async graph must use the async store methods")


def user_message(text):
    return {"messages": [HumanMessage(content=text)]}


def tool_results(result):
    return [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]


class MiddlewareTests(TestCase):
    def test_tool_history_stops_after_largest_batch_meets_budget(self):
        model = RecordingModel(responses=[AIMessage(content="Done.")])
        agent = create_agent(
            model,
            middleware=[
                ToolHistoryMiddleware(
                    trigger_tokens=700,
                    keep_recent_batches=0,
                    policies={"lookup": ToolHistoryPolicy("omit")},
                )
            ],
        )
        history = [HumanMessage("Review outputs.")]
        for call_id, content in (("small", "a" * 800), ("large", "b" * 4000)):
            history.extend(
                [
                    AIMessage(
                        "",
                        tool_calls=[{"id": call_id, "name": "lookup", "args": {}}],
                    ),
                    ToolMessage(content, tool_call_id=call_id),
                    AIMessage("Read."),
                ]
            )
        first, second = tool_results(agent.invoke({"messages": history}))
        sent_first, sent_second = tool_results({"messages": model.requests[0]})
        self.assertEqual(sent_first.content, first.content)
        self.assertEqual(sent_second.content, "[Earlier tool output omitted]")
        self.assertEqual(second.content, "b" * 4000)

    def test_async_tool_history_waits_for_model_response_and_preserves_errors(self):
        @tool
        def lookup() -> str:
            """Read the source."""
            return "result " * 200

        model = RecordingModel(
            responses=[
                tool_call("lookup", {}),
                AIMessage(content="Read."),
                AIMessage(content="Done."),
            ]
        )
        agent = create_agent(
            model,
            tools=[lookup],
            middleware=[
                ToolHistoryMiddleware(
                    trigger_tokens=1,
                    keep_recent_batches=0,
                    policies={"lookup": ToolHistoryPolicy("omit")},
                )
            ],
            checkpointer=InMemorySaver(),
        )

        async def invoke():
            config = {"configurable": {"thread_id": "history"}}
            await agent.ainvoke(
                {
                    "messages": [
                        HumanMessage("Try lookup."),
                        AIMessage(
                            "",
                            tool_calls=[{"id": "failed", "name": "lookup", "args": {}}],
                        ),
                        ToolMessage(
                            "failure " * 200, tool_call_id="failed", status="error"
                        ),
                        AIMessage("Lookup failed."),
                        HumanMessage("Try again."),
                    ]
                },
                config,
            )
            return await agent.ainvoke(user_message("Continue."), config)

        result = run(invoke())
        failed, latest = tool_results({"messages": model.requests[1]})
        self.assertEqual(failed.content, "failure " * 200)
        self.assertEqual(latest.content, "result " * 200)
        failed, old = tool_results({"messages": model.requests[2]})
        self.assertEqual(failed.content, "failure " * 200)
        self.assertEqual(old.content, "[Earlier tool output omitted]")
        self.assertEqual(tool_results(result)[-1].content, "result " * 200)

    def test_token_estimate_weights_chinese_in_strings_and_text_blocks(self):
        agent = create_agent(
            RecordingModel(responses=[AIMessage(content="Done")]),
            middleware=[TokenEstimationMiddleware()],
        )
        mixed_text = "Summarize 发布说明并列出主要变更和影响范围。"
        for content, expected_input in (
            ("Summarize the release notes.", 11),
            (mixed_text, 24),
            ([{"type": "text", "text": mixed_text}], 24),
        ):
            with self.subTest(content=content):
                (event,) = agent.stream(user_message(content), stream_mode="custom")
                self.assertEqual(
                    event["estimated_input_tokens"],
                    expected_input + ESTIMATED_OUTPUT_TOKENS,
                )

    def test_async_token_estimates_include_tool_schemas_and_grow_after_tool_call(self):
        @tool
        def lookup() -> str:
            """Look up the title of the document in the editorial index."""
            return "Quarterly release notes"

        async def stream():
            model = RecordingModel(
                responses=[tool_call("lookup", {}), AIMessage(content="Done")]
            )
            agent = create_agent(
                model,
                tools=[lookup],
                system_prompt="Help with notes.",
                middleware=[TokenEstimationMiddleware()],
            )
            return [
                event
                async for event in agent.astream(
                    user_message("List titles."), stream_mode="custom"
                )
            ]

        first, second = run(stream())
        self.assertEqual(first["type"], "token_estimate")
        self.assertEqual(second["type"], "token_estimate")
        # The message-only heuristic gives 9 tokens for the prompt and 7 for the user.
        self.assertGreater(
            first["estimated_input_tokens"], 16 + ESTIMATED_OUTPUT_TOKENS
        )
        self.assertGreater(
            second["estimated_input_tokens"], first["estimated_input_tokens"]
        )

    def test_summary_keeps_recent_messages_and_todo_tracks_progress(self):
        summarizer = RecordingModel(
            responses=[AIMessage(content="Project requires a checklist.")]
        )
        todos = [{"content": "Prepare checklist", "status": "in_progress"}]
        model = RecordingModel(
            responses=[
                tool_call("write_todos", {"todos": todos}),
                AIMessage(content="Checklist ready."),
            ]
        )
        agent = create_agent(
            model,
            middleware=[
                SummarizationMiddleware(
                    summarizer, trigger=("messages", 5), keep=("messages", 2)
                ),
                TodoListMiddleware(),
            ],
        )

        result = agent.invoke(
            {
                "messages": [
                    HumanMessage(content="Original project brief"),
                    AIMessage(content="I read the brief."),
                    HumanMessage(content="Use a checklist."),
                    AIMessage(content="Will do."),
                    HumanMessage(content="Prepare the checklist now."),
                ]
            }
        )

        first_model_request = [message.text for message in model.requests[0]]
        self.assertIn("Original project brief", summarizer.requests[0][0].text)
        self.assertTrue(
            any("Project requires a checklist." in text for text in first_model_request)
        )
        self.assertIn("Prepare the checklist now.", first_model_request)
        self.assertNotIn("Original project brief", first_model_request)
        self.assertEqual(result["todos"], todos)

    def test_async_task_notes_merge_parallel_updates_and_read_omitted_notes(self):
        finding = {"key": "fact", "kind": "finding", "text": "Original finding"}
        progress = {"key": "stage", "kind": "progress", "text": "Draft completed"}
        other = [
            {"key": f"decision-{index}", "kind": "decision", "text": "x" * 500}
            for index in range(5)
        ]
        model = RecordingModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "finding",
                            "name": "update_task_notes",
                            "args": {"upsert": [finding]},
                        },
                        {
                            "id": "progress",
                            "name": "update_task_notes",
                            "args": {"upsert": [progress]},
                        },
                    ],
                ),
                tool_call("update_task_notes", {"upsert": other}),
                tool_call("read_task_notes", {"kind": "finding"}),
                tool_call(
                    "update_task_notes",
                    {
                        "upsert": [{**finding, "text": "Corrected finding"}],
                        "remove": ["stage"],
                    },
                ),
                AIMessage(content="Done."),
            ]
        )
        agent = create_agent(model, middleware=[TaskNotesMiddleware()])
        result = run(agent.ainvoke(user_message("Track the review.")))

        after_parallel = [message.text for message in model.requests[1]]
        self.assertTrue(any("Original finding" in text for text in after_parallel))
        self.assertTrue(any("Draft completed" in text for text in after_parallel))
        preview = next(
            message.text
            for message in model.requests[2]
            if message.text.startswith("Saved task notes (")
        )
        self.assertLessEqual(len(preview.partition("\n")[2]), 2_000)
        self.assertNotIn("Original finding", preview)
        read_result = next(
            msg for msg in tool_results(result) if msg.name == "read_task_notes"
        )
        self.assertEqual(json.loads(read_result.text), [finding])
        self.assertEqual(result["task_notes"]["fact"]["text"], "Corrected finding")
        self.assertNotIn("stage", result["task_notes"])

    def test_memory_is_shared_between_threads_for_the_same_user(self):
        store = InMemoryStore()
        checkpointer = InMemorySaver()
        writer = RecordingModel(
            responses=[
                tool_call(
                    "save_memory",
                    {"key": "response_style", "value": "Prefer short paragraphs."},
                ),
                AIMessage(content="Saved."),
            ]
        )
        reader = RecordingModel(
            responses=[
                tool_call("get_memory", {"key": "response_style"}),
                AIMessage(content="Checked."),
            ]
        )
        memory = MemoryContext(user_id="alice@example.com")
        writing_agent = create_agent(
            writer,
            middleware=[MemoryMiddleware()],
            context_schema=MemoryContext,
            store=store,
            checkpointer=checkpointer,
        )
        reading_agent = create_agent(
            reader,
            middleware=[MemoryMiddleware()],
            context_schema=MemoryContext,
            store=store,
            checkpointer=checkpointer,
        )

        writing_agent.invoke(
            user_message("Remember my style."),
            {"configurable": {"thread_id": "first"}},
            context=memory,
        )
        alice = reading_agent.invoke(
            user_message("What is my style?"),
            {"configurable": {"thread_id": "second"}},
            context=memory,
        )
        bob = reading_agent.invoke(
            user_message("What is my style?"),
            {"configurable": {"thread_id": "third"}},
            context=MemoryContext(user_id="bob@example.com"),
        )

        self.assertEqual(
            json.loads(tool_results(alice)[0].text),
            {"key": "response_style", "value": "Prefer short paragraphs."},
        )
        self.assertEqual(
            json.loads(tool_results(bob)[0].text),
            {"key": "response_style", "value": None},
        )

    def test_async_model_can_update_list_and_forget_memory(self):
        model = RecordingModel(
            responses=[
                tool_call("save_memory", {"key": "name", "value": "Old name"}),
                AIMessage(content="Saved."),
                tool_call("save_memory", {"key": "name", "value": "New name"}),
                tool_call("list_memories", {}),
                tool_call("delete_memory", {"key": "name"}),
                tool_call("get_memory", {"key": "name"}),
                AIMessage(content="Forgotten."),
            ]
        )
        agent = create_agent(
            model,
            middleware=[MemoryMiddleware()],
            context_schema=MemoryContext,
            store=AsyncOnlyStore(),
        )
        context = MemoryContext(user_id="alice")

        async def run_agent():
            await agent.ainvoke(
                user_message("Remember the original name."), context=context
            )
            return await agent.ainvoke(
                user_message("Update and then forget my name."), context=context
            )

        result = run(run_agent())

        outputs = {message.name: message.text for message in tool_results(result)}
        self.assertEqual(
            json.loads(outputs["list_memories"]), [{"key": "name", "value": "New name"}]
        )
        self.assertEqual(
            json.loads(outputs["get_memory"]), {"key": "name", "value": None}
        )

    def test_missing_user_or_store_is_reported_to_the_model(self):
        for store, context, expected in (
            (InMemoryStore(), None, "user_id"),
            (None, MemoryContext(user_id="alice"), "Store"),
        ):
            with self.subTest(expected=expected):
                model = RecordingModel(
                    responses=[
                        tool_call("list_memories", {}),
                        AIMessage(content="Unavailable."),
                    ]
                )
                agent = create_agent(
                    model,
                    middleware=[MemoryMiddleware()],
                    context_schema=MemoryContext,
                    store=store,
                )

                result = agent.invoke(user_message("Read my memory."), context=context)

                error = tool_results(result)[0]
                self.assertEqual(error.status, "error")
                self.assertIn(expected, error.text)

    def test_memory_context_accepts_explicit_skills(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        (Path(directory.name) / "SKILL.md").write_text(
            "---\nname: writing\ndescription: Write clearly\n---\nUse a direct opening.\n",
            encoding="utf-8",
        )
        model = RecordingModel(
            responses=[tool_call("list_memories", {}), AIMessage(content="Done.")]
        )
        agent = create_agent(
            model,
            middleware=[
                MemoryMiddleware(),
                SkillsMiddleware(SkillRegistry(directory.name)),
            ],
            context_schema=MemoryContext,
            store=InMemoryStore(),
        )

        result = agent.invoke(
            user_message("Start writing."),
            context=MemoryContext(user_id="alice", active_skills=("writing",)),
        )

        self.assertIn("Use a direct opening.", model.requests[0][0].text)
        self.assertEqual(json.loads(tool_results(result)[0].text), [])
