import io
import json
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage

from harness.community.nacosclient import NacosClient, NacosError
from harness.skills import SkillError
from harness.skills.middleware import SkillsContext, SkillsMiddleware
from tests.helpers import RecordingModel, tool_call


def json_response(payload):
    return io.BytesIO(json.dumps(payload).encode())


def login_response():
    return json_response(
        {
            "accessToken": "access-token",
            "tokenTtl": 18000,
            "globalAdmin": False,
            "username": "reader",
        }
    )


def skill_zip(*extra_files):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr(
            "summarize/SKILL.md",
            "---\nname: summarize\ndescription: Summarize long articles\nversion: 1.0.0\n---\n"
            "Use three bullets. Read references/style.md.\n",
        )
        archive.writestr("summarize/references/style.md", "Use plain language.\n")
        for file in extra_files:
            archive.writestr(file, "Unexpected content")
    buffer.seek(0)
    return buffer


class NacosTests(TestCase):
    def setUp(self):
        self.client = NacosClient(
            "https://nacos.example/nacos/",
            username="reader",
            password="example-password",
            namespace_id="harness-dev",
        )
        opener = patch("harness.community.nacosclient.build_opener")
        self.addCleanup(opener.stop)
        self.open = opener.start().return_value.open

    def test_loads_published_prompt_and_skill_resources_into_agent(self):
        # 令牌缓存在客户端实例上:两次资源加载只登录一次。
        self.open.side_effect = [
            login_response(),
            json_response(
                {
                    "code": 0,
                    "message": "success",
                    "data": {
                        "promptKey": "editor/summary",
                        "version": "2.0.0",
                        "template": "You are an editor for {{audience}}.",
                        "variables": [{"name": "audience"}],
                        "md5": "prompt-md5",
                    },
                }
            ),
            skill_zip(),
        ]
        prompt = self.client.load_prompt("editor/summary", label="stable")
        model = RecordingModel(
            responses=[
                tool_call("load_skill", {"name": "summarize"}),
                tool_call(
                    "read_skill_resource",
                    {
                        "name": "summarize",
                        "relative_path": "references/style.md",
                    },
                ),
                AIMessage(content="Summary"),
            ]
        )
        agent = create_agent(
            model,
            system_prompt=prompt,
            middleware=[SkillsMiddleware()],
            context_schema=SkillsContext,
        )
        with self.client.open_skill_registry("summarize", version="1.0.0") as registry:
            result = agent.invoke(
                {"messages": [{"role": "user", "content": "Summarize this."}]},
                context=SkillsContext(skill_registry=registry),
            )

        login, prompt_request, skill_request = [
            call.args[0] for call in self.open.call_args_list
        ]
        self.assertEqual(urlsplit(login.full_url).path, "/nacos/v3/auth/user/login")
        self.assertEqual(login.get_method(), "POST")
        self.assertEqual(
            parse_qs(login.data.decode()),
            {
                "username": ["reader"],
                "password": ["example-password"],
            },
        )
        for request, path, query in (
            (
                prompt_request,
                "/nacos/v3/client/ai/prompt",
                {"promptKey": ["editor/summary"], "label": ["stable"]},
            ),
            (
                skill_request,
                "/nacos/v3/client/ai/skills",
                {"name": ["summarize"], "version": ["1.0.0"]},
            ),
        ):
            url = urlsplit(request.full_url)
            self.assertEqual(url.path, path)
            self.assertEqual(
                parse_qs(url.query), {"namespaceId": ["harness-dev"], **query}
            )
            self.assertEqual(request.get_header("Authorization"), "Bearer access-token")
        self.assertIn("You are an editor for {{audience}}.", model.requests[0][0].text)
        self.assertIn("Summarize long articles", model.requests[0][0].text)
        self.assertEqual(
            [msg.text for msg in result["messages"] if isinstance(msg, ToolMessage)],
            [
                "Use three bullets. Read references/style.md.\n",
                "Use plain language.\n",
            ],
        )
        with self.assertRaises(SkillError):
            registry.load_skill("summarize")

    def test_rejects_skill_archives_with_unsafe_paths(self):
        for name in (
            "summarize/../escape.txt",
            "/absolute.txt",
            "summarize/bad\\path.txt",
        ):
            with self.subTest(name=name):
                self.open.side_effect = [login_response(), skill_zip(name)]
                with (
                    self.assertRaisesRegex(NacosError, "ZIP"),
                    self.client.open_skill_registry("summarize"),
                ):
                    self.fail("The unsafe Skill package was accepted")

    def test_reports_missing_prompt_without_echoing_response_or_credentials(self):
        url = "https://nacos.example/nacos/v3/client/ai/prompt"
        self.open.side_effect = [
            login_response(),
            HTTPError(
                url,
                404,
                "Not Found",
                {},
                io.BytesIO(b"access-token example-password"),
            ),
        ]
        with self.assertRaisesRegex(NacosError, "HTTP 404") as error:
            self.client.load_prompt("missing")
        self.assertNotIn("access-token", str(error.exception))
        self.assertNotIn("example-password", str(error.exception))

    def test_reports_invalid_prompt_response(self):
        self.open.side_effect = [
            login_response(),
            json_response({"code": 0, "data": None}),
        ]
        with self.assertRaisesRegex(NacosError, "template"):
            self.client.load_prompt("broken")
