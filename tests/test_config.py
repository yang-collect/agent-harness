import asyncio
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
from threading import Event
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch
from urllib.parse import urlsplit

from langchain.tools import tool
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import ValidationError

from harness.agents.configured import aopen_agent, open_agent
from harness.config import ConfigError, load_agent_config, load_global_config
from harness.skills import SkillRegistry
from harness.skills.middleware import SkillsContext
from tests.helpers import RecordingModel, tool_call
from tests.test_nacos import json_response, login_response, skill_zip


@tool
def heading() -> str:
    """Return the document heading."""
    return "Release notes"


class AsyncConfigTests(IsolatedAsyncioTestCase):
    async def test_failed_child_cloud_build_releases_already_open_registries(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        global_file = root / "global.yaml"
        global_file.write_text(
            "models: {main: {protocol: demo, model: demo}}\n"
            "cloud:\n  skills: {enabled: true, base_url: 'http://localhost', username: test, password_env: PASS}\n"
            "subagents: {child: {description: Review, config: child.yaml}}\n",
            encoding="utf-8",
        )
        agent_file = root / "agent.yaml"
        agent_file.write_text(
            "model: main\nsubagents: [child]\nskills: {cloud_names: [guide]}\n",
            encoding="utf-8",
        )
        (root / "child.yaml").write_text(
            "model: main\nsystem_prompt: Review\nskills: {cloud_names: [missing]}\n",
            encoding="utf-8",
        )
        released = Event()

        class Nacos:
            @contextmanager
            def open_skill_registry(self, name, **kwargs):
                if name == "missing":
                    raise RuntimeError("child resource unavailable")
                try:
                    yield SkillRegistry(())
                finally:
                    released.set()

        with (
            patch("harness.agents.resources.nacos_client", return_value=Nacos()),
            self.assertRaisesRegex(RuntimeError, "child resource unavailable"),
        ):
            async with aopen_agent(
                global_file,
                agent_file,
                adapters={"demo": lambda **kwargs: RecordingModel(responses=[])},
            ):
                self.fail("The failed build must not yield a graph")
        self.assertTrue(released.is_set())

    async def test_cancelled_cloud_build_waits_for_worker_and_closes_resources(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        global_file = root / "global.yaml"
        global_file.write_text(
            "models: {main: {protocol: demo, model: demo}}\n"
            "cloud:\n  skills: {enabled: true, base_url: 'http://localhost', username: test, password_env: PASS}\n",
            encoding="utf-8",
        )
        agent_file = root / "agent.yaml"
        agent_file.write_text(
            "model: main\nskills: {cloud_names: [guide]}\n", encoding="utf-8"
        )
        entered = asyncio.Event()
        release = Event()
        closed = Event()
        loop = asyncio.get_running_loop()

        class Nacos:
            @contextmanager
            def open_skill_registry(self, *args, **kwargs):
                # open_skill_registry 是同步上下文管理器,在线程池中执行:
                # 用 threading.Event 卡住「资源准备中」的线程,再经
                # call_soon_threadsafe 从线程内通知事件循环,以便在准备未完成时
                # 取消任务,验证取消后 finally 仍会关闭资源。
                loop.call_soon_threadsafe(entered.set)
                if not release.wait(timeout=2):
                    raise TimeoutError("Nacos preparation blocked the event loop")
                try:
                    yield SkillRegistry(())
                finally:
                    closed.set()

        async def build():
            async with aopen_agent(
                global_file,
                agent_file,
                adapters={"demo": lambda **kwargs: RecordingModel(responses=[])},
            ):
                self.fail("The cancelled build must not yield a graph")

        with patch("harness.agents.resources.nacos_client", return_value=Nacos()):
            task = asyncio.create_task(build())
            try:
                await asyncio.wait_for(entered.wait(), 3)
                task.cancel()
            finally:
                release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await task
        self.assertTrue(closed.is_set())


class ConfigTests(TestCase):
    def setUp(self):
        temporary = self.enterContext(TemporaryDirectory())
        self.root = Path(temporary)
        self.global_file = self.write(
            "env/global.yaml",
            """
            models:
              main: {protocol: demo, model: writer}
              compact: {protocol: demo, model: summarizer}
            subagents:
              editor:
                description: Edit the document
                config: ../roles/editor.yaml
            """,
        )
        self.agent_file = self.root / "roles/writer.yaml"
        self.write(
            "roles/editor.yaml",
            """
            model: {protocol: demo, model: editor}
            system_prompt: Edit for clarity.
            """,
        )

    def write(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dedent(content).lstrip(), encoding="utf-8")
        return path

    def test_top_level_clarification_rejects_boolean_checkpointer_at_build_time(self):
        self.agent_file.write_text(
            "model: main\nclarification: true\n", encoding="utf-8"
        )
        for invalid in (None, False, True):
            with (
                self.subTest(checkpointer=invalid),
                self.assertRaisesRegex(
                    ConfigError, "clarification requires a checkpointer"
                ),
                open_agent(
                    self.global_file,
                    self.agent_file,
                    checkpointer=invalid,
                    adapters={"demo": lambda **kwargs: RecordingModel(responses=[])},
                ),
            ):
                pass

    def test_unknown_history_tool_is_rejected_with_config_path(self):
        self.agent_file.write_text(
            "model: main\ntools: [current_time]\n"
            "tool_history:\n  trigger_tokens: 100\n  groups:\n"
            "    old: {tools: [current_time, retired_tool], action: omit}\n",
            encoding="utf-8",
        )
        with (
            self.assertRaises(ConfigError) as caught,
            open_agent(
                self.global_file,
                self.agent_file,
                adapters={"demo": lambda **kwargs: RecordingModel(responses=[])},
            ),
        ):
            self.fail("Agent opened with an unregistered history tool")
        error = str(caught.exception)
        self.assertIn(str(self.agent_file), error)
        self.assertIn("tool_history.groups.old.tools", error)
        self.assertIn("retired_tool", error)
        self.assertNotIn("current_time", error)

    def test_injected_tool_names_are_valid_for_history_and_reserved_for_binding(self):
        settings = """
            model: main
            subagents: [editor]
            skills: {paths: [skills]}
            clarification: true
            task_notes: true
        """
        (self.agent_file.parent / "skills").mkdir()
        names = [
            "delegate",
            "load_skill",
            "read_skill_resource",
            "ask_clarification",
            "read_task_notes",
            "update_task_notes",
        ]
        history = (
            "tool_history:\n  trigger_tokens: 10\n  groups:\n"
            f"    injected: {{tools: [{', '.join(names)}], action: omit}}\n"
        )
        self.write("roles/writer.yaml", dedent(settings) + history)
        kwargs = {
            "adapters": {"demo": lambda **_: RecordingModel(responses=[])},
            "checkpointer": InMemorySaver(),
        }
        with open_agent(self.global_file, self.agent_file, **kwargs):
            pass
        self.write("roles/writer.yaml", dedent(settings) + "tools: [host_alias]\n")
        for name in names:
            conflicting_tool = tool(name)(heading.func)
            with (
                self.subTest(name=name),
                self.assertRaisesRegex(
                    ConfigError,
                    f"tool name '{name}' is already used by a middleware-reserved tool name",
                ),
                open_agent(
                    self.global_file,
                    self.agent_file,
                    tools={"host_alias": conflicting_tool},
                    **kwargs,
                ),
            ):
                self.fail("Agent opened with a conflicting injected tool name")

    def test_removed_nested_mcp_classification_is_rejected(self):
        path = self.write(
            "roles/legacy.yaml", "model: main\ntool_errors: {mcp_tools: [docs]}"
        )
        with self.assertRaisesRegex(
            ConfigError, r"legacy.yaml: tool_errors\.mcp_tools:"
        ):
            load_agent_config(path)

    def test_loading_yaml_does_not_import_agent_runtime(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys\n"
                    "from harness.config import load_agent_config\n"
                    "config = load_agent_config(sys.argv[1])\n"
                    "assert config.docker_sandbox.image == 'alpine:3.22'\n"
                    "assert config.tool_output.max_tokens_per_result == 2000\n"
                    "assert not {'harness.middleware', 'harness.tools', 'langchain', 'langgraph.graph'} & sys.modules.keys()"
                ),
                str(self.write("config.yaml", "model: main\ntool_output: {}\n")),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_tool_history_applies_yaml_groups_to_requests_only(self):
        @tool
        def lookup(kind: str) -> str:
            """Return a long source document."""
            return kind + " " + "lookup " * 500

        @tool
        def diagnostics() -> str:
            """Return long diagnostic output."""
            return "BEGIN " + "diagnostics " * 500 + " END"

        self.write(
            "roles/writer.yaml",
            """
            model: main
            tools: [lookup, diagnostics, heading]
            tool_history:
              trigger_tokens: 500
              keep_recent_batches: 1
              groups:
                lookups: {tools: [lookup], action: omit}
                logs: {tools: [diagnostics], action: excerpt, max_excerpt_bytes: 50}
                titles: {tools: [heading], action: keep}
            """,
        )
        fresh = tool_call("lookup", {"kind": "fresh"})
        fresh.tool_calls[0]["id"] = "fresh-lookup"
        recording = RecordingModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "old", "name": "lookup", "args": {"kind": "old"}},
                        {"id": "logs", "name": "diagnostics", "args": {}},
                        {"id": "title", "name": "heading", "args": {}},
                    ],
                ),
                fresh,
                AIMessage(content="Done"),
            ]
        )
        with open_agent(
            self.global_file,
            self.agent_file,
            tools={"lookup": lookup, "diagnostics": diagnostics, "heading": heading},
            adapters={"demo": lambda *, model: recording},
        ) as agent:
            result = agent.invoke({"messages": [{"role": "user", "content": "Review"}]})

        def contents(messages):
            return {
                message.tool_call_id: message.content
                for message in messages
                if isinstance(message, ToolMessage)
            }

        original = contents(result["messages"])
        self.assertEqual(contents(recording.requests[1])["old"], original["old"])
        seen = contents(recording.requests[2])
        self.assertEqual(set(seen), set(original))
        self.assertEqual(seen["old"], "[Earlier tool output omitted]")
        self.assertTrue(seen["logs"].startswith("BEGIN"))
        self.assertTrue(seen["logs"].endswith("END"))
        self.assertLessEqual(len(seen["logs"].encode()), 50)
        self.assertEqual(seen["title"], original["title"])
        self.assertEqual(seen["fresh-lookup"], original["fresh-lookup"])
        self.assertGreater(len(original["logs"]), 50)

    def test_builds_agent_with_registered_tool_local_skill_and_subagent(self):
        self.write(
            "roles/writer.yaml",
            """
            name: writer
            system_prompt: Write the release notes.
            model: main
            tools: [document_heading]
            skills:
              paths: [./skills]
            subagents: [editor]
            """,
        )
        self.write(
            "roles/skills/release/SKILL.md",
            """
            ---
            name: release
            description: Format release notes
            ---
            List breaking changes first.
            """,
        )
        writer = RecordingModel(
            responses=[
                tool_call("heading", {}),
                tool_call("load_skill", {"name": "release"}),
                tool_call("delegate", {"name": "editor", "task": "Edit the notes."}),
                AIMessage(content="Done"),
            ]
        )
        self.write(
            "roles/editor.yaml",
            """
            model: {protocol: demo, model: editor}
            system_prompt: Edit for clarity.
            skills: {paths: [./editor-skills]}
            """,
        )
        self.write(
            "roles/editor-skills/release/SKILL.md",
            "---\nname: release\ndescription: Edit release notes\n---\nCheck each entry.\n",
        )
        editor = RecordingModel(
            responses=[
                tool_call("load_skill", {"name": "release"}),
                AIMessage(content="Edited"),
            ]
        )

        with open_agent(
            self.global_file,
            self.agent_file,
            tools={"document_heading": heading},
            adapters={
                "demo": lambda *, model: {"writer": writer, "editor": editor}[model]
            },
        ) as agent:
            result = agent.invoke(
                {"messages": [{"role": "user", "content": "Draft."}]},
                context=SkillsContext(
                    active_skills=("release",),
                    skill_registry=SkillRegistry(self.agent_file.parent / "skills"),
                ),
            )

        self.assertIn("Write the release notes.", writer.requests[0][0].text)
        self.assertIn("Edit the document", writer.requests[0][0].text)
        self.assertIn("Edit for clarity.", editor.requests[0][0].text)
        self.assertIn("Edit release notes", editor.requests[0][0].text)
        self.assertNotIn("List breaking changes first.", editor.requests[0][0].text)
        self.assertEqual(
            [
                message.text
                for message in editor.requests[1]
                if isinstance(message, ToolMessage)
            ],
            ["Check each entry.\n"],
        )
        self.assertEqual(
            [
                message.text
                for message in result["messages"]
                if isinstance(message, ToolMessage)
            ],
            ["Release notes", "List breaking changes first.\n", "Edited"],
        )

    def test_open_agent_streams_token_estimate_with_resolved_skills(self):
        self.write(
            "roles/writer.yaml",
            """
            model: main
            system_prompt: Write release notes.
            token_estimation: true
            skills:
              paths: [./skills]
            """,
        )
        self.write(
            "roles/skills/release/SKILL.md",
            """
            ---
            name: release
            description: Format release notes
            ---
            List breaking changes first.
            """,
        )
        model = RecordingModel(responses=[AIMessage(content="Done")])
        with open_agent(
            self.global_file, self.agent_file, adapters={"demo": lambda **kwargs: model}
        ) as agent:
            events = list(
                agent.stream(
                    {"messages": [{"role": "user", "content": "Draft."}]},
                    stream_mode="custom",
                )
            )

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "token_estimate")
        self.assertGreater(events[0]["estimated_input_tokens"], 50)

    def test_task_notes_survive_summary_and_stay_in_their_thread(self):
        self.write(
            "roles/writer.yaml",
            """
            model: main
            task_notes: true
            summary:
              model: compact
              trigger: {unit: messages, value: 6}
              keep: {unit: messages, value: 2}
            """,
        )
        note = {
            "key": "csv-api",
            "kind": "decision",
            "text": "Keep the public CSV API unchanged.",
            "source": "migration.md#csv",
        }
        writer = RecordingModel(
            responses=[
                tool_call("update_task_notes", {"upsert": [note]}),
                AIMessage(content="Recorded."),
                AIMessage(content="Still working."),
                AIMessage(content="Resumed."),
                AIMessage(content="New task."),
            ]
        )
        summarizer = RecordingModel(responses=[AIMessage(content="Earlier work.")])
        checkpointer = InMemorySaver()
        config = {"configurable": {"thread_id": "release"}}
        with open_agent(
            self.global_file,
            self.agent_file,
            checkpointer=checkpointer,
            adapters={
                "demo": lambda *, model: {"writer": writer, "summarizer": summarizer}[
                    model
                ]
            },
        ) as agent:
            for text in (
                "Start the release.",
                "Inspect the implementation.",
                "Continue.",
            ):
                result = agent.invoke({"messages": [("user", text)]}, config)
            other = agent.invoke(
                {"messages": [("user", "Start a new task.")]},
                {"configurable": {"thread_id": "other"}},
            )

        self.assertEqual(len(summarizer.requests), 1)
        self.assertEqual(result["task_notes"], {"csv-api": note})
        self.assertTrue(any(note["source"] in msg.text for msg in writer.requests[-2]))
        self.assertFalse(any(note["source"] in msg.text for msg in result["messages"]))
        self.assertFalse(any(note["source"] in msg.text for msg in writer.requests[-1]))
        self.assertFalse(other.get("task_notes"))

    def test_open_agent_enables_clarification_from_yaml(self):
        self.write(
            "roles/writer.yaml",
            """
            model: main
            clarification: true
            call_limits: {total_calls: 2}
            """,
        )
        writer = RecordingModel(
            responses=[
                tool_call("ask_clarification", {"question": "Which version?"}),
                AIMessage(content="Done"),
            ]
        )
        config = {"configurable": {"thread_id": "release-notes"}}
        with open_agent(
            self.global_file,
            self.agent_file,
            adapters={"demo": lambda *, model: writer},
            checkpointer=InMemorySaver(),
        ) as agent:
            result = agent.invoke(
                {"messages": [{"role": "user", "content": "Draft."}]}, config
            )
            (request,) = result["__interrupt__"]
            resumed = agent.invoke(
                Command(resume={request.id: {"answer": "Version 2"}}), config
            )

        self.assertEqual(request.value["question"], "Which version?")
        self.assertEqual(resumed["messages"][-2].text, "Version 2")

    def test_tool_approval_requires_a_checkpointer(self):
        self.write(
            "roles/writer.yaml",
            """
            model: main
            tools: [document_heading]
            tool_approval: {tools: [document_heading]}
            """,
        )
        with (
            self.assertRaisesRegex(
                ConfigError, "tool_approval requires a checkpointer"
            ),
            open_agent(
                self.global_file, self.agent_file, tools={"document_heading": heading}
            ),
        ):
            self.fail("opened an agent without a checkpointer")

    def test_tool_approval_rejects_unknown_aliases(self):
        self.write(
            "roles/writer.yaml",
            """
            model: main
            tools: [document_heading]
            tool_approval: {tools: [heading]}
            """,
        )
        with (
            self.assertRaisesRegex(
                ConfigError, "tool_approval.tools: inactive.*heading"
            ),
            open_agent(
                self.global_file,
                self.agent_file,
                tools={"document_heading": heading},
                checkpointer=InMemorySaver(),
            ),
        ):
            self.fail("opened an agent with an inactive approval alias")

    def test_tool_approval_routes_local_and_mcp_calls_by_interrupt_id(self):
        self.write(
            "roles/writer.yaml",
            """
            model: main
            tools: [write_document, remote_publish]
            mcp_tools: [remote_publish]
            tool_approval: {tools: [write_document], mcp: true}
            call_limits: {tool_calls: 1}
            """,
        )
        writes = []
        publishes = []

        @tool
        def save(title: str) -> str:
            """Save a local draft."""
            writes.append(title)
            return "Saved"

        @tool
        def publish(title: str) -> str:
            """Publish the draft via an MCP tool."""
            publishes.append(title)
            return "Published"

        writer = RecordingModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "local", "name": "save", "args": {"title": "Draft"}},
                        {"id": "remote", "name": "publish", "args": {"title": "Draft"}},
                    ],
                ),
                AIMessage(content="Done"),
            ]
        )
        config = {"configurable": {"thread_id": "approval"}}
        with open_agent(
            self.global_file,
            self.agent_file,
            tools={"write_document": save, "remote_publish": publish},
            adapters={"demo": lambda *, model: writer},
            checkpointer=InMemorySaver(),
        ) as agent:
            paused = agent.invoke(
                {"messages": [{"role": "user", "content": "Save and publish."}]}, config
            )
            tickets = {item.value["name"]: item for item in paused["__interrupt__"]}
            self.assertEqual(set(tickets), {"save", "publish"})
            self.assertEqual(tickets["publish"].value["type"], "tool_approval")
            self.assertEqual(tickets["publish"].value["args"], {"title": "Draft"})
            self.assertEqual((writes, publishes), ([], []))

            with self.assertRaises(ValidationError):
                agent.invoke(
                    Command(resume={tickets["save"].id: {"type": "edit"}}), config
                )
            self.assertEqual((writes, publishes), ([], []))

            result = agent.invoke(
                Command(
                    resume={
                        tickets["publish"].id: {"type": "reject"},
                        tickets["save"].id: {"type": "approve"},
                    }
                ),
                config,
            )

        self.assertEqual((writes, publishes), (["Draft"], []))
        results = {
            message.tool_call_id: message
            for message in result["messages"]
            if isinstance(message, ToolMessage)
        }
        self.assertEqual(results["local"].text, "Saved")
        self.assertEqual(results["remote"].status, "error")
        self.assertIn("rejected", results["remote"].text)

    def test_tool_alias_policy_uses_resolved_model_name(self):
        self.write(
            "roles/writer.yaml",
            """
            model: main
            tools: [local, classified]
            mcp_tools: [classified]
            tool_errors: {}
            tool_approval: {tools: [classified]}
            call_limits: {mcp_calls: 1}
            """,
        )

        def old_lookup() -> str:
            """Look up a document locally."""
            raise TimeoutError

        attempts = []

        @tool
        def remote_lookup() -> str:
            """Look up a document remotely."""
            attempts.append("remote_lookup")
            raise TimeoutError

        model = RecordingModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "old_lookup", "name": "old_lookup", "args": {}},
                        *(
                            {"id": f"remote-{i}", "name": "remote_lookup", "args": {}}
                            for i in range(3)
                        ),
                    ],
                ),
                AIMessage(content="Done"),
            ]
        )
        config = {"configurable": {"thread_id": "tool-alias"}}
        with open_agent(
            self.global_file,
            self.agent_file,
            tools={"local": old_lookup, "classified": remote_lookup},
            adapters={"demo": lambda **_: model},
            checkpointer=InMemorySaver(),
        ) as agent:
            result = agent.invoke({"messages": [("user", "Find the document")]}, config)
            pending = result["__interrupt__"]
            self.assertEqual(
                [item.value["name"] for item in pending], ["remote_lookup"] * 3
            )
            result = agent.invoke(
                Command(
                    resume={
                        item.id: {"type": "reject" if i == 0 else "approve"}
                        for i, item in enumerate(pending)
                    }
                ),
                config,
            )

        outcomes = {
            message.tool_call_id: message
            for message in result["messages"]
            if isinstance(message, ToolMessage)
        }
        self.assertEqual(attempts, ["remote_lookup"])
        self.assertEqual(
            outcomes["old_lookup"].response_metadata["tool_error"]["source"], "tool"
        )
        remote_results = [outcomes[f"remote-{i}"] for i in range(3)]
        (rejected,) = [
            message for message in remote_results if "rejected" in message.text
        ]
        (executed,) = [
            message
            for message in remote_results
            if "tool_error" in message.response_metadata
        ]
        (blocked,) = [
            message
            for message in remote_results
            if "call_limit" in message.response_metadata
        ]
        self.assertEqual(rejected.status, "error")
        self.assertEqual(executed.response_metadata["tool_error"]["source"], "mcp")
        self.assertEqual(
            blocked.response_metadata["call_limit"]["dimension"], "mcp_calls"
        )

    def test_reports_top_level_only_settings_in_subagent_config(self):
        self.write("roles/writer.yaml", "model: main\nsubagents: [editor]")
        editor = self.write(
            "roles/editor.yaml",
            """
            model: main
            system_prompt: Edit the draft.
            tools: [local_question]
            clarification: true
            call_limits: {llm_calls: 0}
            """,
        )

        @tool
        def ask_clarification() -> str:
            """Return a local question without pausing execution."""
            return "Which draft?"

        with (
            self.assertLogs("harness.agents.definition", level="WARNING") as logs,
            open_agent(
                self.global_file,
                self.agent_file,
                tools={"local_question": ask_clarification},
                adapters={"demo": lambda **_: RecordingModel(responses=[])},
            ),
        ):
            pass

        warning = "\n".join(logs.output)
        for setting in (str(editor.resolve()), "clarification", "call_limits"):
            self.assertIn(setting, warning)

    def test_summary_uses_configured_model_threshold_and_prompt(self):
        self.write(
            "roles/writer.yaml",
            """
            model: main
            summary:
              model: compact
              trigger: {unit: messages, value: 4}
              keep: {unit: messages, value: 2}
              prompt: "Condense this: {messages}"
            """,
        )
        writer = RecordingModel(responses=[AIMessage(content="Done")])
        summary = RecordingModel(responses=[AIMessage(content="Short history")])
        with open_agent(
            self.global_file,
            self.agent_file,
            adapters={
                "demo": lambda *, model: {"writer": writer, "summarizer": summary}[
                    model
                ]
            },
        ) as agent:
            agent.invoke(
                {
                    "messages": [
                        {"role": "user", "content": "Old question"},
                        {"role": "assistant", "content": "Old answer"},
                        {"role": "user", "content": "Recent question"},
                        {"role": "assistant", "content": "Recent answer"},
                        {"role": "user", "content": "Continue"},
                    ]
                }
            )
        self.assertIn("Condense this:", summary.requests[0][-1].text)
        self.assertTrue(
            any("Short history" in message.text for message in writer.requests[0])
        )
        self.assertEqual(writer.requests[0][-1].text, "Continue")

    def test_loads_cloud_resources_from_separate_urls_and_keeps_skill_files_open(self):
        self.write(
            "env/global.yaml",
            """
            models:
              main: {protocol: demo, model: writer}
            cloud:
              prompt:
                enabled: true
                base_url: https://prompt.example/nacos
                username: reader
                password_env: REGISTRY_PASSWORD
              skills:
                enabled: true
                base_url: https://skills.example/nacos
                username: reader
                password_env: REGISTRY_PASSWORD
            """,
        )
        self.write(
            "roles/writer.yaml",
            """
            model: main
            system_prompt: Local instructions.
            cloud_prompt: {key: release, label: stable}
            skills:
              paths: [./skills]
              cloud_names: [summarize]
              version: "1.0.0"
            """,
        )
        self.write(
            "roles/skills/local/SKILL.md",
            "---\nname: local\ndescription: Local skill\n---\nLocal body.\n",
        )
        self.write(
            "roles/skills/summarize/SKILL.md",
            "---\nname: summarize\ndescription: Local summary\n---\nLocal summary body.\n",
        )
        writer = RecordingModel(
            responses=[
                tool_call(
                    "read_skill_resource",
                    {"name": "summarize", "relative_path": "references/style.md"},
                ),
                AIMessage(content="Done"),
            ]
        )
        with (
            patch.dict("os.environ", {"REGISTRY_PASSWORD": "test"}),
            patch("harness.community.nacosclient.build_opener") as opener,
        ):
            request = opener.return_value.open
            request.side_effect = [
                login_response(),
                json_response({"code": 0, "data": {"template": "Cloud instructions."}}),
                login_response(),
                skill_zip(),
            ]
            with open_agent(
                self.global_file,
                self.agent_file,
                adapters={"demo": lambda *, model: writer},
            ) as agent:
                result = agent.invoke(
                    {"messages": [{"role": "user", "content": "Draft."}]}
                )
        self.assertEqual(
            [
                urlsplit(call.args[0].full_url).hostname
                for call in request.call_args_list
            ],
            ["prompt.example", "prompt.example", "skills.example", "skills.example"],
        )
        self.assertIn("Cloud instructions.", writer.requests[0][0].text)
        self.assertIn("Local skill", writer.requests[0][0].text)
        self.assertEqual(result["messages"][-2].text, "Use plain language.\n")

    def test_shared_cloud_prompt_is_fetched_once_across_definitions(self):
        self.write(
            "env/global.yaml",
            """
            models:
              main: {protocol: demo, model: writer}
            cloud:
              prompt:
                enabled: true
                base_url: https://prompt.example/nacos
                username: reader
                password_env: REGISTRY_PASSWORD
            subagents:
              child: {description: Review, config: child.yaml}
            """,
        )
        self.write(
            "roles/writer.yaml",
            """
            model: main
            cloud_prompt: {key: release, label: stable}
            subagents: [child]
            """,
        )
        self.write(
            "env/child.yaml",
            """
            model: main
            cloud_prompt: {key: release, label: stable}
            """,
        )
        writer = RecordingModel(responses=[AIMessage(content="Done")])
        clients = []
        prompts = []

        class Nacos:
            def load_prompt(self, key, version=None, label=None):
                prompts.append((key, version, label))
                return "Cloud instructions."

        def factory(endpoint):
            clients.append(endpoint.base_url)
            return Nacos()

        with patch(
            "harness.agents.resources.nacos_client", side_effect=factory
        ), open_agent(
            self.global_file,
            self.agent_file,
            adapters={"demo": lambda *, model: writer},
        ) as agent:
                agent.invoke(
                    {"messages": [{"role": "user", "content": "Draft."}]}
                )
        # 主 Agent 与 Subagent 共享同一 cloud_prompt:只建一个 client、只拉取一次。
        self.assertEqual(clients, ["https://prompt.example/nacos"])
        self.assertEqual(prompts, [("release", None, "stable")])
        self.assertIn("Cloud instructions.", writer.requests[0][0].text)

    def test_disabled_cloud_uses_local_prompt(self):
        self.write(
            "roles/writer.yaml",
            """
            model: main
            system_prompt: Local instructions.
            cloud_prompt: {key: release}
            skills: {cloud_names: [summarize]}
            """,
        )
        writer = RecordingModel(responses=[AIMessage(content="Done")])
        with open_agent(
            self.global_file,
            self.agent_file,
            adapters={"demo": lambda *, model: writer},
        ) as agent:
            agent.invoke({"messages": [{"role": "user", "content": "Draft."}]})
        self.assertEqual(writer.requests[0][0].text, "Local instructions.")

    def test_rejects_invalid_yaml_fields_with_file_and_field_location(self):
        for snippet, field in (
            ("model: main\nsytem_prompt: hello", "sytem_prompt"),
            ("model: main\nmodel: compact", "model"),
            ("model: main\nsummary: {trigger: {unit: messages, value: 0}}", "summary"),
            (
                "model: main\ncloud_prompt: {key: a, label: x, version: '1'}",
                "cloud_prompt",
            ),
            (
                "model: main\nsummary: {trigger: {unit: tokens, value: 1000}, prompt: 'Summarize.'}",
                "summary.prompt",
            ),
            (
                "model: main\nsummary: {trigger: {unit: messages, value: 5}, keep: {unit: messages, value: 6}}",
                "summary",
            ),
            (
                "model: main\ntool_history: {trigger_tokens: 10, groups: {a: {tools: [heading], action: omit}, b: {tools: [heading], action: keep}}}",
                "tool_history",
            ),
        ):
            with self.subTest(snippet=snippet):
                self.write("roles/writer.yaml", snippet)
                with self.assertRaisesRegex(ConfigError, f"writer.yaml:.*{field}"):
                    load_agent_config(self.agent_file)
        self.write("env/global.yaml", "cloud: {skills: {enabled: true}}")
        with self.assertRaisesRegex(ConfigError, "global.yaml:.*cloud"):
            load_global_config(self.global_file)

    def test_rejects_unresolved_references_before_building_a_model(self):
        for snippet, reference in (
            ("model: missing", "missing"),
            ("model: main\ntools: [unregistered]", "unregistered"),
            ("model: main\nmcp_tools: [unregistered]", "mcp_tools.*unregistered"),
            ("model: main\nsubagents: [unknown_role]", "unknown_role"),
            (
                "model: main\nsummary: {model: missing, trigger: {unit: messages, value: 8}}",
                "missing",
            ),
        ):
            with self.subTest(reference=reference):
                self.write("roles/writer.yaml", snippet)
                with (
                    self.assertRaisesRegex(ConfigError, reference),
                    open_agent(
                        self.global_file,
                        self.agent_file,
                        adapters={
                            "demo": lambda *, model: self.fail(f"Built model {model}")
                        },
                    ),
                ):
                    self.fail("An invalid Agent was built")

    def test_reports_cycles_in_subagent_configuration(self):
        self.write("roles/writer.yaml", "model: main\nsubagents: [editor]")
        self.write("roles/editor.yaml", "model: main\nsubagents: [editor]")
        with (
            self.assertRaisesRegex(ConfigError, "cycle.*editor"),
            open_agent(self.global_file, self.agent_file),
        ):
            self.fail("A cyclic Agent was built")
