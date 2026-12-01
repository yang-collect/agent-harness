from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from harness.skills import SkillError, SkillRegistry


class SkillRegistryTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write_skill(self, directory, description, body):
        directory.mkdir(parents=True)
        path = directory / "SKILL.md"
        path.write_bytes(
            f"---\nname: {directory.name}\ndescription: {description}\n---\n".encode()
            + body
        )
        return path

    def test_discovery_indexes_metadata_without_decoding_markdown(self):
        self.write_skill(self.root / "summarize", "Summarize text", b"\xff")

        registry = SkillRegistry(self.root)

        self.assertEqual(
            [(skill.name, skill.description) for skill in registry.list_skills()],
            [("summarize", "Summarize text")],
        )
        with self.assertRaisesRegex(SkillError, "SKILL.md"):
            registry.load_skill("summarize")

    def test_first_directory_wins_and_body_is_read_on_demand(self):
        local = self.root / "project"
        shared = self.root / "shared"
        primary = self.write_skill(local / "summarize", "Local skill", b"Old\n")
        self.write_skill(shared / "summarize", "Shared skill", b"Shared\n")
        registry = SkillRegistry([local, shared])
        primary.write_text(
            "---\nname: summarize\ndescription: Local skill\n---\nUpdated\n",
            encoding="utf-8",
        )

        self.assertEqual(registry.list_skills()[0].description, "Local skill")
        self.assertEqual(registry.load_skill("summarize"), "Updated\n")

    def test_accepts_single_skill_directory_with_multiline_yaml(self):
        path = self.write_skill(
            self.root / "summarize",
            ">-\n  Summarize\n  Chinese text",
            "总结\n".encode(),
        )

        registry = SkillRegistry(path.parent)

        self.assertEqual(
            registry.list_skills()[0].description, "Summarize Chinese text"
        )
        self.assertEqual(registry.load_skill("summarize"), "总结\n")

    def test_reports_invalid_front_matter_with_filename(self):
        path = self.write_skill(self.root / "broken", "[unfinished", b"Body\n")

        with self.assertRaises(SkillError) as caught:
            SkillRegistry(self.root)

        self.assertIn(str(path.resolve()), str(caught.exception))

    def test_reads_resources_inside_skill_and_rejects_escape(self):
        skill = self.root / "summarize"
        self.write_skill(skill, "Summarize text", b"Body\n")
        outside = self.root / "outside.md"
        outside.write_text("outside", encoding="utf-8")
        references = skill / "references"
        references.mkdir()
        (references / "guide.md").write_text("guide", encoding="utf-8")
        (references / "link.md").symlink_to(outside)
        registry = SkillRegistry(self.root)

        self.assertEqual(
            registry.read_resource("summarize", "references/guide.md"), "guide"
        )
        for path in ("../outside.md", str(outside), "references/link.md"):
            with self.subTest(path=path), self.assertRaises(SkillError):
                registry.read_resource("summarize", path)
