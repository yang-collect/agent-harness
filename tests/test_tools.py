import json
from datetime import UTC, datetime
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from langchain_core.messages import AIMessage, ToolMessage

from harness.agents.configured import open_agent
from harness.config import ConfigError, load_agent_config
from tests.helpers import RecordingModel, tool_call


class BuiltinToolTests(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.global_file = root / "global.yaml"
        self.global_file.write_text("models: {demo: {protocol: fake, model: test}}\n")
        self.agent_file = root / "agent.yaml"

    def invoke(self, name, arguments, *, tools=None, config=""):
        self.agent_file.write_text(f"model: demo\ntools: [{name}]\n{config}")
        model = RecordingModel(
            responses=[tool_call(name, arguments), AIMessage(content="Done")]
        )
        with open_agent(
            self.global_file,
            self.agent_file,
            adapters={"fake": lambda **kwargs: model},
            tools=tools,
        ) as agent:
            result = agent.invoke({"messages": [{"role": "user", "content": "Run it"}]})
        return next(msg for msg in result["messages"] if isinstance(msg, ToolMessage))

    def test_current_time_returns_an_aware_iso_timestamp(self):
        before = datetime.now(UTC)
        message = self.invoke("current_time", {"timezone": "Asia/Shanghai"})
        timestamp = datetime.fromisoformat(message.text)
        self.assertEqual(timestamp.isoformat()[-6:], "+08:00")
        self.assertLessEqual(before, timestamp)
        self.assertLessEqual(timestamp, datetime.now(UTC))

    def test_string_length_counts_unicode_code_points(self):
        message = self.invoke("string_length", {"text": " \u4e2d\U0001f642e\u0301\n"})
        self.assertEqual(json.loads(message.text), 6)

    def test_calculate_obeys_arithmetic_precedence(self):
        message = self.invoke("calculate", {"expression": "(-2 + 5) ** 2 / 2"})
        self.assertEqual(json.loads(message.text), 4.5)

    def test_calculate_reports_unsupported_or_invalid_arithmetic(self):
        for expression in ("abs(3)", "1 / 0", "2 ** 1000000", "1e1000", "True"):
            with self.subTest(expression=expression):
                message = self.invoke("calculate", {"expression": expression})
                self.assertEqual(message.status, "error")

    def test_existing_custom_alias_takes_precedence(self):
        def string_length(text: str) -> str:
            """Return a custom response."""
            return f"custom: {text}"

        message = self.invoke(
            "string_length", {"text": "abc"}, tools={"string_length": string_length}
        )
        self.assertEqual(message.text, "custom: abc")

    def test_docker_limits_must_be_positive(self):
        self.agent_file.write_text(
            "model: demo\ntools: [docker_run]\ndocker_sandbox: {timeout_seconds: 0}\n"
        )
        with self.assertRaisesRegex(ConfigError, r"docker_sandbox\.timeout_seconds"):
            load_agent_config(self.agent_file)

    def test_docker_reports_missing_configured_image_to_agent(self):
        def missing_image(argv, **kwargs):
            self.assertEqual(argv[-3:], ["alpine:missing", "-c", "id"])
            return CompletedProcess(argv, 1, "", "Error: No such image: alpine:missing")

        with patch("subprocess.run", side_effect=missing_image):
            message = self.invoke(
                "docker_run",
                {"command": "id"},
                config="docker_sandbox: {image: 'alpine:missing'}\n",
            )
        self.assertEqual(message.status, "error")
        self.assertIn("No such image: alpine:missing", message.text)
