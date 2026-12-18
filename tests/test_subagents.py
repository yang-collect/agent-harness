from asyncio import run
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from langchain.agents import create_agent
from langchain.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from harness.agents.subagents import SubagentsMiddleware, SubagentSpec
from harness.skills import SkillRegistry
from harness.skills.middleware import SkillsContext, SkillsMiddleware
from tests.helpers import RecordingModel, tool_call


def delegate(name, task):
    return tool_call("delegate", {"name": name, "task": task})


class UnavailableModel(RecordingModel):
    def _generate(self, *args, **kwargs):
        raise RuntimeError("Private provider error")


class SubagentsTests(TestCase):
    def test_role_skills_use_own_catalog_with_parent_invocation_context(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        registries = {}
        for role in ("parent", "writer", "editor"):
            directory = root / role
            directory.mkdir()
            (directory / "SKILL.md").write_text(
                f"---\nname: guide\ndescription: {role} catalog\n---\n{role} instructions\n",
                encoding="utf-8",
            )
            (directory / "resource.txt").write_text(
                f"{role} resource", encoding="utf-8"
            )
            registries[role] = SkillRegistry(directory)
        registries["empty"] = SkillRegistry(())
        context = SkillsContext(
            active_skills=("guide",), skill_registry=registries["parent"]
        )
        names = ("writer", "editor", "empty")
        for async_execution in (False, True):
            with self.subTest(async_execution=async_execution):
                models = {
                    name: RecordingModel(
                        responses=[
                            *(
                                [
                                    tool_call("load_skill", {"name": "guide"}),
                                    tool_call(
                                        "read_skill_resource",
                                        {
                                            "name": "guide",
                                            "relative_path": "resource.txt",
                                        },
                                    ),
                                ]
                                if name != "empty"
                                else []
                            ),
                            AIMessage(content="Done"),
                        ]
                    )
                    for name in names
                }
                parent = RecordingModel(
                    responses=[
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "id": name,
                                    "name": "delegate",
                                    "args": {"name": name, "task": name},
                                }
                                for name in names
                            ],
                        ),
                        AIMessage(content="Done"),
                    ]
                )
                agent = create_agent(
                    parent,
                    context_schema=SkillsContext,
                    middleware=[
                        SkillsMiddleware(),
                        SubagentsMiddleware(
                            [
                                SubagentSpec(
                                    name,
                                    f"{name} role",
                                    f"You are {name}.",
                                    model=models[name],
                                    skills=registries[name],
                                )
                                for name in names
                            ]
                        ),
                    ],
                )
                payload = {"messages": [{"role": "user", "content": "Delegate."}]}
                if async_execution:
                    run(agent.ainvoke(payload, context=context))
                else:
                    agent.invoke(payload, context=context)
                self.assertIn("parent instructions", parent.requests[0][0].text)
                for name, model in models.items():
                    prompt = model.requests[0][0].text
                    self.assertNotIn("parent catalog", prompt)
                    self.assertNotIn("Instructions for selected Skill", prompt)
                    if name == "empty":
                        self.assertNotIn("Available Skills", prompt)
                        continue
                    self.assertIn(f"{name} catalog", prompt)
                    self.assertEqual(
                        [
                            m.text
                            for m in model.requests[-1]
                            if isinstance(m, ToolMessage)
                        ],
                        [f"{name} instructions\n", f"{name} resource"],
                    )

    def test_delegation_runs_the_selected_roles_tools(self):
        def count_words(text: str) -> int:
            """Count words in text."""
            return len(text.split())

        writer = RecordingModel(responses=[AIMessage(content="Copy")])
        editor = RecordingModel(
            responses=[
                tool_call("count_words", {"text": "one two three"}),
                AIMessage(content="Three words"),
            ]
        )
        parent = RecordingModel(
            responses=[
                delegate("editor", "Count the words in 'one two three'."),
                AIMessage(content="The editor counted three words."),
            ]
        )
        agent = create_agent(
            parent,
            middleware=[
                SubagentsMiddleware(
                    [
                        SubagentSpec(
                            "writer", "Write copy", "You write copy.", model=writer
                        ),
                        SubagentSpec(
                            "editor",
                            "Edit copy",
                            "You edit copy.",
                            model=editor,
                            tools=[count_words],
                        ),
                    ]
                )
            ],
        )

        result = agent.invoke(
            {"messages": [{"role": "user", "content": "Get a word count."}]}
        )

        self.assertEqual(writer.requests, [])
        editor_tool_result = next(
            msg for msg in editor.requests[1] if isinstance(msg, ToolMessage)
        )
        self.assertEqual(editor_tool_result.text, "3")
        parent_tool_result = next(
            msg for msg in result["messages"] if isinstance(msg, ToolMessage)
        )
        self.assertEqual(parent_tool_result.text, "Three words")

    def test_parent_delegates_and_receives_only_the_final_answer(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        child_skill = root / "child"
        child_skill.mkdir()
        (child_skill / "SKILL.md").write_text(
            "---\nname: french\ndescription: Translate into French\n---\n"
            "Use standard French spelling.\n",
            encoding="utf-8",
        )
        parent_skill = root / "parent"
        parent_skill.mkdir()
        (parent_skill / "SKILL.md").write_text(
            "---\nname: organize\ndescription: Organize the work\n---\nPlan first.\n",
            encoding="utf-8",
        )
        child = RecordingModel(
            responses=[
                tool_call("load_skill", {"name": "french"}),
                AIMessage(content="Bonjour"),
            ],
        )
        parent = RecordingModel(
            responses=[
                delegate("translator", "Translate Hello into French."),
                AIMessage(content="Translation: Bonjour"),
            ],
        )
        middleware = SubagentsMiddleware(
            [
                SubagentSpec(
                    name="translator",
                    description="Translate short phrases into another language",
                    system_prompt="You are a translator.",
                    model=child,
                    skills=SkillRegistry(child_skill),
                )
            ]
        )
        agent = create_agent(
            parent,
            system_prompt="You coordinate writing tasks.",
            middleware=[middleware, SkillsMiddleware(SkillRegistry(parent_skill))],
            checkpointer=InMemorySaver(),
        )

        result = agent.invoke(
            {"messages": [{"role": "user", "content": "Parent-only note: secret"}]},
            {"configurable": {"thread_id": "parent-thread"}},
        )

        parent_prompt = parent.requests[0][0].text
        self.assertIn("You coordinate writing tasks.", parent_prompt)
        self.assertIn("Translate short phrases into another language", parent_prompt)
        self.assertIn("Organize the work", parent_prompt)
        self.assertNotIn("Translate into French", parent_prompt)
        self.assertIn("You are a translator.", child.requests[0][0].text)
        self.assertIn("Translate into French", child.requests[0][0].text)
        self.assertNotIn("Organize the work", child.requests[0][0].text)
        self.assertEqual(
            [message.text for message in child.requests[0][1:]],
            ["Translate Hello into French."],
        )
        child_tool_result = next(
            msg for msg in child.requests[1] if isinstance(msg, ToolMessage)
        )
        self.assertEqual(child_tool_result.text, "Use standard French spelling.\n")
        tool_results = [
            msg.text for msg in result["messages"] if isinstance(msg, ToolMessage)
        ]
        self.assertEqual(tool_results, ["Bonjour"])

    def test_async_parallel_delegations_have_independent_messages(self):
        child = RecordingModel(responses=[AIMessage(content="Done")])
        parent = RecordingModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "first",
                            "name": "delegate",
                            "args": {"name": "writer", "task": "Task A"},
                        },
                        {
                            "id": "second",
                            "name": "delegate",
                            "args": {"name": "writer", "task": "Task B"},
                        },
                    ],
                ),
                AIMessage(content="Both done"),
            ]
        )
        agent = create_agent(
            parent,
            middleware=[
                SubagentsMiddleware(
                    [SubagentSpec("writer", "Write copy", "You write copy.")],
                    default_model=child,
                )
            ],
        )

        result = run(
            agent.ainvoke({"messages": [{"role": "user", "content": "Two tasks"}]})
        )

        self.assertCountEqual(
            [[message.text for message in request[1:]] for request in child.requests],
            [["Task A"], ["Task B"]],
        )
        self.assertEqual(result["messages"][-1].text, "Both done")

    def test_unknown_role_and_blank_task_are_reported_to_the_parent(self):
        for name, task, error_text in (
            ("unknown", "Write copy", "unknown"),
            ("writer", "   ", "task"),
        ):
            with self.subTest(name=name, task=task):
                child = RecordingModel(responses=[AIMessage(content="Done")])
                parent = RecordingModel(
                    responses=[delegate(name, task), AIMessage(content="Recovered")]
                )
                agent = create_agent(
                    parent,
                    middleware=[
                        SubagentsMiddleware(
                            [
                                SubagentSpec(
                                    "writer",
                                    "Write copy",
                                    "You write copy.",
                                    model=child,
                                )
                            ]
                        )
                    ],
                )

                result = agent.invoke(
                    {"messages": [{"role": "user", "content": "Please delegate."}]}
                )

                error = next(
                    msg for msg in result["messages"] if isinstance(msg, ToolMessage)
                )
                self.assertEqual(error.status, "error")
                self.assertIn(error_text, error.text)
                self.assertEqual(child.requests, [])

    def test_duplicate_role_names_raise_at_configuration_time(self):
        child = RecordingModel(responses=[AIMessage(content="Done")])
        writer = SubagentSpec("writer", "Write copy", "You write copy.", model=child)

        with self.assertRaisesRegex(ValueError, "writer"):
            SubagentsMiddleware([writer, writer])

    def test_child_model_failure_is_reported_to_the_parent(self):
        child = UnavailableModel(responses=[])
        parent = RecordingModel(
            responses=[delegate("writer", "Write copy"), AIMessage(content="Recovered")]
        )
        agent = create_agent(
            parent,
            middleware=[
                SubagentsMiddleware(
                    [
                        SubagentSpec(
                            "writer", "Write copy", "You write copy.", model=child
                        )
                    ]
                )
            ],
        )

        result = agent.invoke(
            {"messages": [{"role": "user", "content": "Please delegate."}]}
        )

        error = next(msg for msg in result["messages"] if isinstance(msg, ToolMessage))
        self.assertEqual(error.status, "error")
        self.assertIn("writer", error.text)
        self.assertNotIn("Private provider error", error.text)
        self.assertEqual(result["messages"][-1].text, "Recovered")
