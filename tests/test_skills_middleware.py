from asyncio import run
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage

from harness.skills import SkillRegistry
from harness.skills.middleware import SkillsContext, SkillsMiddleware
from tests.helpers import RecordingModel, tool_call


class SkillsMiddlewareTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        skill = Path(temporary.name) / "summarize"
        references = skill / "references"
        references.mkdir(parents=True)
        (skill / "SKILL.md").write_text(
            "---\nname: summarize\ndescription: Summarize long articles\n---\n"
            "Summarize with three bullets. See references/style.md.\n",
            encoding="utf-8",
        )
        (references / "style.md").write_text("Use plain language.\n", encoding="utf-8")
        self.registry = SkillRegistry(skill)

    def create_agent(self, *responses):
        model = RecordingModel(responses=list(responses))
        agent = create_agent(
            model,
            system_prompt="You are a writing assistant.",
            middleware=[SkillsMiddleware(self.registry)],
            context_schema=SkillsContext,
        )
        return agent, model

    def test_model_sees_catalog_then_fetches_instructions(self):
        agent, model = self.create_agent(
            tool_call("load_skill", {"name": "summarize"}),
            AIMessage(content="Summary"),
        )

        result = agent.invoke(
            {"messages": [{"role": "user", "content": "Summarize this."}]}
        )

        prompt = model.requests[0][0].text
        self.assertIn("You are a writing assistant.", prompt)
        self.assertIn("summarize", prompt)
        self.assertIn("Summarize long articles", prompt)
        self.assertNotIn("Summarize with three bullets", prompt)
        tool_result = next(
            message for message in model.requests[1] if isinstance(message, ToolMessage)
        )
        self.assertIn("Summarize with three bullets", tool_result.text)
        self.assertEqual(result["messages"][-1].text, "Summary")

    def test_model_can_answer_without_loading_a_skill(self):
        agent, model = self.create_agent(AIMessage(content="Hello"))

        result = agent.invoke({"messages": [{"role": "user", "content": "Hello"}]})

        self.assertEqual(len(model.requests), 1)
        self.assertFalse(
            any(isinstance(message, ToolMessage) for message in result["messages"])
        )

    def test_explicit_skill_is_loaded_before_first_model_call(self):
        agent, model = self.create_agent(AIMessage(content="Summary"))

        agent.invoke(
            {"messages": [{"role": "user", "content": "Summarize this."}]},
            context=SkillsContext(active_skills=("summarize",)),
        )

        self.assertIn("Summarize with three bullets", model.requests[0][0].text)

    def test_async_model_can_fetch_skill_resources(self):
        agent, _ = self.create_agent(
            tool_call("load_skill", {"name": "summarize"}),
            tool_call(
                "read_skill_resource",
                {"name": "summarize", "relative_path": "references/style.md"},
            ),
            AIMessage(content="Summary"),
        )

        result = run(
            agent.ainvoke(
                {"messages": [{"role": "user", "content": "Summarize this."}]}
            )
        )

        contents = [
            message.text
            for message in result["messages"]
            if isinstance(message, ToolMessage)
        ]
        self.assertEqual(
            contents,
            [
                "Summarize with three bullets. See references/style.md.\n",
                "Use plain language.\n",
            ],
        )

    def test_unknown_skill_is_reported_to_model_as_tool_error(self):
        agent, model = self.create_agent(
            tool_call("load_skill", {"name": "missing"}),
            AIMessage(content="That Skill is unavailable."),
        )

        agent.invoke(
            {"messages": [{"role": "user", "content": "Load a missing Skill."}]}
        )

        result = next(
            message for message in model.requests[1] if isinstance(message, ToolMessage)
        )
        self.assertEqual(result.status, "error")
        self.assertIn("missing", result.text)
