import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit

from langchain.agents import create_agent
from langchain.messages import AIMessage, HumanMessage, ToolMessage

from harness.middleware import MemoryContext
from harness.skills import SkillError
from harness.skills.cloud import (
    CloudSkillsClient,
    SkillChange,
    SkillChanges,
    SkillSyncError,
)
from harness.skills.middleware import SkillsMiddleware
from tests.helpers import RecordingModel, tool_call


def markdown(name, description, body):
    return f"---\nname: {name}\ndescription: {description}\n---\n{body}\n"


class CloudSkillsTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.cache = Path(temporary.name)
        self.client = CloudSkillsClient(
            "https://cloud.example", self.cache, token="example-token"
        )

    def test_pulls_changes_using_user_id_and_cached_revision(self):
        document = markdown("writing", "Write a report", "Use an outline.")
        response = {
            "base_revision": 0,
            "revision": 7,
            "changes": [
                {"skill_id": "writing-id", "markdown": document},
            ],
        }
        user_id = "alice+team@example.com"

        with patch("harness.skills.cloud.build_opener") as build_opener:
            build_opener.return_value.open.side_effect = [
                io.BytesIO(json.dumps(response).encode()),
                io.BytesIO(b'{"base_revision":7,"revision":7,"changes":[]}'),
            ]
            self.assertEqual(self.client.sync(user_id), 7)
            self.assertEqual(self.client.sync(user_id), 7)
            requests = [
                call.args[0] for call in build_opener.return_value.open.call_args_list
            ]

        self.assertEqual(urlsplit(requests[0].full_url).path, "/v1/skills/changes")
        self.assertEqual(
            requests[0].get_header("Authorization"), "Bearer example-token"
        )
        self.assertEqual(
            parse_qs(urlsplit(requests[0].full_url).query),
            {
                "user_id": [user_id],
                "after_revision": ["0"],
            },
        )
        self.assertEqual(
            parse_qs(urlsplit(requests[1].full_url).query)["after_revision"], ["7"]
        )
        reopened = CloudSkillsClient("https://cloud.example", self.cache)
        self.assertEqual(
            reopened.registry(user_id).load_skill("writing"), "Use an outline.\n"
        )
        self.assertEqual(
            [path.read_text() for path in self.cache.rglob("SKILL.md")], [document]
        )

    def test_updates_are_atomic_and_old_snapshots_remain_readable(self):
        self.client.apply_changes(
            "alice",
            SkillChanges(
                0,
                1,
                (
                    SkillChange(
                        "writing-id",
                        markdown("writing", "Old description", "Old instructions"),
                    ),
                    SkillChange(
                        "retired-id", markdown("retired", "Retired skill", "Old")
                    ),
                ),
            ),
        )
        pinned = self.client.registry("alice")
        self.client.apply_changes(
            "bob",
            SkillChanges(
                0,
                1,
                (
                    SkillChange(
                        "writing-id",
                        markdown("writing", "Bob description", "Bob instructions"),
                    ),
                ),
            ),
        )

        with self.assertRaises(SkillSyncError):
            self.client.apply_changes(
                "alice",
                SkillChanges(
                    1,
                    2,
                    (
                        SkillChange(
                            "writing-id",
                            markdown("writing", "New description", "New instructions"),
                        ),
                        SkillChange("broken-id", "missing YAML"),
                    ),
                ),
            )
        self.assertEqual(
            self.client.registry("alice").load_skill("writing"), "Old instructions\n"
        )

        applied = self.client.apply_changes(
            "alice",
            SkillChanges(
                1,
                2,
                (
                    SkillChange(
                        "writing-id",
                        markdown("writing", "New description", "New instructions"),
                    ),
                    SkillChange("retired-id", None),
                ),
            ),
        )
        self.assertEqual(applied, 2)
        self.assertEqual(pinned.load_skill("retired"), "Old\n")
        self.assertEqual(pinned.load_skill("writing"), "Old instructions\n")
        current = self.client.registry("alice")
        self.assertEqual(
            [(skill.name, skill.description) for skill in current.list_skills()],
            [
                ("writing", "New description"),
            ],
        )
        with self.assertRaises(SkillError):
            current.load_skill("retired")
        self.assertEqual(
            self.client.registry("bob").load_skill("writing"), "Bob instructions\n"
        )

    def test_stale_changes_cannot_overwrite_newer_revision(self):
        self.client.apply_changes(
            "alice",
            SkillChanges(
                0,
                2,
                (
                    SkillChange(
                        "writing-id",
                        markdown("writing", "New description", "New instructions"),
                    ),
                ),
            ),
        )

        stale = self.client.apply_changes(
            "alice",
            SkillChanges(
                0,
                1,
                (
                    SkillChange(
                        "writing-id",
                        markdown("writing", "Old description", "Old instructions"),
                    ),
                ),
            ),
        )

        self.assertEqual(stale, 2)
        with self.assertRaisesRegex(SkillSyncError, "revision"):
            self.client.apply_changes(
                "alice", SkillChanges(1, 3, (SkillChange("writing-id", None),))
            )
        self.assertEqual(
            self.client.registry("alice").load_skill("writing"), "New instructions\n"
        )

    def test_sync_retries_if_a_push_advances_the_base_revision(self):
        other_client = CloudSkillsClient("https://cloud.example", self.cache)
        document = markdown("writing", "Write a report", "Use an outline.")
        requested = []

        def respond(request, **kwargs):
            revision = int(
                parse_qs(urlsplit(request.full_url).query)["after_revision"][0]
            )
            requested.append(revision)
            if revision == 0:
                other_client.apply_changes(
                    "alice", SkillChanges(0, 1, (SkillChange("writing-id", document),))
                )
            batch = {
                "base_revision": revision,
                "revision": 2,
                "changes": [
                    {
                        "skill_id": "review-id",
                        "markdown": markdown(
                            "review", "Review a report", "Add comments."
                        ),
                    },
                ],
            }
            return io.BytesIO(json.dumps(batch).encode())

        with patch("harness.skills.cloud.build_opener") as build_opener:
            build_opener.return_value.open.side_effect = respond
            self.assertEqual(self.client.sync("alice"), 2)

        self.assertEqual(requested, [0, 1])
        registry = self.client.registry("alice")
        self.assertEqual(registry.load_skill("writing"), "Use an outline.\n")
        self.assertEqual(registry.load_skill("review"), "Add comments.\n")

    def test_network_failure_preserves_the_cached_registry(self):
        self.client.apply_changes(
            "alice",
            SkillChanges(
                0,
                1,
                (
                    SkillChange(
                        "writing-id",
                        markdown("writing", "Write a report", "Use an outline."),
                    ),
                ),
            ),
        )

        with patch("harness.skills.cloud.build_opener") as build_opener:
            build_opener.return_value.open.side_effect = URLError("offline")
            with self.assertRaises(SkillSyncError):
                self.client.sync("alice")

        self.assertEqual(
            self.client.registry("alice").load_skill("writing"), "Use an outline.\n"
        )

    def test_rejects_file_paths_and_ambiguous_skill_names(self):
        document = markdown("writing", "Description", "Instructions")
        for changes in (
            (SkillChange("../escape", document),),
            (
                SkillChange("one", document),
                SkillChange("two", document),
            ),
        ):
            with self.subTest(changes=changes), self.assertRaises(SkillSyncError):
                self.client.apply_changes("alice", SkillChanges(0, 1, changes))
        self.assertEqual(self.client.registry("alice").list_skills(), ())
        self.assertEqual(list(self.cache.rglob("SKILL.md")), [])

    def test_same_agent_reads_new_catalog_and_instructions(self):
        model = RecordingModel(
            responses=[
                AIMessage(content="No skill yet"),
                tool_call("load_skill", {"name": "writing"}),
                AIMessage(content="First revision used"),
                tool_call("load_skill", {"name": "writing"}),
                AIMessage(content="Second revision used"),
                AIMessage(content="Skill removed"),
            ]
        )
        agent = create_agent(
            model, middleware=[SkillsMiddleware()], context_schema=MemoryContext
        )

        def invoke():
            return agent.invoke(
                {"messages": [HumanMessage(content="Write a report.")]},
                context=MemoryContext(
                    user_id="alice", skill_registry=self.client.registry("alice")
                ),
            )

        invoke()
        self.client.apply_changes(
            "alice",
            SkillChanges(
                0,
                1,
                (
                    SkillChange(
                        "writing-id",
                        markdown("writing", "Write a report", "Use an outline."),
                    ),
                ),
            ),
        )
        first = invoke()
        self.client.apply_changes(
            "alice",
            SkillChanges(
                1,
                2,
                (
                    SkillChange(
                        "writing-id",
                        markdown("writing", "Write a summary", "Start with findings."),
                    ),
                ),
            ),
        )
        second = invoke()
        self.client.apply_changes(
            "alice", SkillChanges(2, 3, (SkillChange("writing-id", None),))
        )
        invoke()

        self.assertIn("Write a report", model.requests[1][0].text)
        self.assertIn("Write a summary", model.requests[3][0].text)
        self.assertNotIn("Write a report", model.requests[3][0].text)
        for result, expected in (
            (first, "Use an outline.\n"),
            (second, "Start with findings.\n"),
        ):
            tool_result = next(
                message
                for message in result["messages"]
                if isinstance(message, ToolMessage)
            )
            self.assertEqual(tool_result.text, expected)
        self.assertIn("No Skills are available", model.requests[5][0].text)
