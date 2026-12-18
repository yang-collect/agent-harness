import json
from asyncio import run
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

from httpx import AsyncClient, Client, MockTransport, Response
from langchain.agents import create_agent
from langchain_core.messages import AIMessage

from harness.llm import LLMConfig, create_chat_model
from harness.usage import TokenUsageCallbackHandler
from tests.helpers import RecordingModel


class LLMConfigTests(TestCase):
    def test_custom_protocol_receives_connection_settings_and_options(self):
        def adapter(*, model, base_url, api_key, timeout, max_retries, temperature):
            self.assertEqual(model, "internal-model")
            self.assertEqual(base_url, "https://gateway.example/llm")
            self.assertEqual(api_key, "test-key")
            self.assertEqual(timeout, 5)
            self.assertEqual(max_retries, 0)
            self.assertEqual(temperature, 0)
            return RecordingModel(responses=[AIMessage(content="Custom reply")])

        config = LLMConfig(
            protocol="internal",
            model="internal-model",
            base_url="https://gateway.example/llm",
            api_key="test-key",
            timeout=5,
            max_retries=0,
            options={"temperature": 0},
        )
        model = create_chat_model(config, adapters={"internal": adapter})
        self.assertEqual(model.invoke("Hello").text, "Custom reply")
        self.assertNotIn("test-key", repr(config))

    def test_missing_selected_environment_variable_fails_at_creation(self):
        config = LLMConfig(
            protocol="openai-chat-completions",
            model="model",
            api_key_env="UNSET_HARNESS_TEST_KEY",
        )
        with (
            patch.dict("os.environ", {}, clear=True),
            self.assertRaisesRegex(ValueError, "UNSET_HARNESS_TEST_KEY"),
        ):
            create_chat_model(config)

    def test_options_cannot_change_selected_protocol(self):
        with self.assertRaisesRegex(ValueError, "use_responses_api"):
            create_chat_model(
                LLMConfig(
                    protocol="openai-chat-completions",
                    model="model",
                    options={"use_responses_api": True},
                )
            )

    def test_sdk_client_cannot_bypass_configured_endpoint(self):
        config = LLMConfig(
            protocol="anthropic-messages",
            model="model",
            base_url="https://gateway.example",
            api_key="test-key",
            options={"client": object()},
        )
        with self.assertRaisesRegex(ValueError, "client"):
            create_chat_model(config)

    def test_unknown_protocol_lists_supported_protocols(self):
        with self.assertRaisesRegex(ValueError, "anthropic-messages"):
            create_chat_model(LLMConfig(protocol="unknown", model="model"))


@skipUnless(find_spec("langchain_openai"), "Install the openai extra")
class OpenAIProtocolTests(TestCase):
    def test_chat_completions_runs_agent_tool_loop_and_tracks_usage(self):
        request_count = 0

        def handle(request):
            nonlocal request_count
            request_count += 1
            self.assertEqual(request.url.path, "/compat/v1/chat/completions")
            self.assertEqual(request.headers["authorization"], "Bearer test-key")
            payload = json.loads(request.content)
            self.assertEqual(payload["model"], "gateway/model:latest")
            self.assertEqual(payload["tools"][0]["function"]["name"], "lookup")
            if request_count == 1:
                reply = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_lookup",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": '{"value": 5}'},
                        }
                    ],
                }
                finish_reason = "tool_calls"
            else:
                self.assertEqual(payload["messages"][-1]["role"], "tool")
                self.assertEqual(payload["messages"][-1]["tool_call_id"], "call_lookup")
                self.assertEqual(payload["messages"][-1]["content"], "10")
                reply = {"role": "assistant", "content": "The answer is 10."}
                finish_reason = "stop"
            return Response(
                200,
                json={
                    "id": f"chatcmpl_{request_count}",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "gateway/model:latest",
                    "choices": [
                        {"index": 0, "message": reply, "finish_reason": finish_reason}
                    ],
                    "usage": {
                        "prompt_tokens": 11,
                        "completion_tokens": 4,
                        "total_tokens": 15,
                    },
                },
            )

        def lookup(value: int) -> int:
            """Double a value."""
            return value * 2

        with (
            Client(transport=MockTransport(handle)) as client,
            patch.dict("os.environ", {"TEST_GATEWAY_KEY": "test-key"}),
            TokenUsageCallbackHandler() as usage,
        ):
            model = create_chat_model(
                LLMConfig(
                    protocol="openai-chat-completions",
                    model="gateway/model:latest",
                    provider="gateway-vendor",
                    base_url="https://gateway.example/compat/v1",
                    api_key_env="TEST_GATEWAY_KEY",
                    options={"http_client": client},
                )
            )
            agent = create_agent(model, tools=[lookup])
            result = agent.invoke(
                {"messages": [{"role": "user", "content": "Double five"}]},
                {"callbacks": [usage]},
            )

        self.assertEqual(result["messages"][-1].text, "The answer is 10.")
        self.assertEqual(request_count, 2)
        report = usage.report()
        self.assertEqual(report.total["total_tokens"], 30)
        self.assertEqual({call.provider for call in report.calls}, {"gateway-vendor"})
        self.assertEqual(
            {call.request_model for call in report.calls}, {"gateway/model:latest"}
        )

    def test_chat_stream_collects_gateway_usage_when_enabled(self):
        def handle(request):
            self.assertEqual(request.url.path, "/v1/chat/completions")
            payload = json.loads(request.content)
            self.assertTrue(payload["stream"])
            self.assertEqual(payload["stream_options"], {"include_usage": True})
            chunks = [
                {
                    "choices": [
                        {"index": 0, "delta": {"role": "assistant", "content": "Hello"}}
                    ]
                },
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 8,
                        "completion_tokens": 2,
                        "total_tokens": 10,
                    },
                },
            ]
            events = []
            for chunk in chunks:
                event = {
                    "id": "chatcmpl_stream",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "example-model",
                    **chunk,
                }
                events.append(f"data: {json.dumps(event)}\n\n")
            events.append("data: [DONE]\n\n")
            return Response(
                200,
                headers={"content-type": "text/event-stream"},
                text="".join(events),
            )

        with (
            Client(transport=MockTransport(handle)) as client,
            TokenUsageCallbackHandler() as usage,
        ):
            model = create_chat_model(
                LLMConfig(
                    protocol="openai-chat-completions",
                    model="example-model",
                    base_url="https://gateway.example/v1",
                    api_key="test-key",
                    options={"http_client": client, "stream_usage": True},
                )
            )
            chunks = list(model.stream("Hello", {"callbacks": [usage]}))

        self.assertEqual("".join(chunk.text for chunk in chunks), "Hello")
        self.assertEqual(usage.report().total["total_tokens"], 10)
        self.assertEqual(usage.report().reported_calls, 1)

    def test_responses_protocol_routes_async_requests_and_normalizes_usage(self):
        def handle(request):
            self.assertEqual(request.url.path, "/v1/responses")
            payload = json.loads(request.content)
            self.assertIn("input", payload)
            self.assertNotIn("messages", payload)
            return Response(
                200,
                json={
                    "id": "resp_test",
                    "object": "response",
                    "created_at": 0,
                    "model": "example-model",
                    "status": "completed",
                    "output": [
                        {
                            "id": "msg_test",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": "Hello",
                                    "annotations": [],
                                }
                            ],
                        }
                    ],
                    "usage": {
                        "input_tokens": 12,
                        "input_tokens_details": {"cached_tokens": 5},
                        "output_tokens": 6,
                        "output_tokens_details": {"reasoning_tokens": 2},
                        "total_tokens": 18,
                    },
                },
            )

        async def invoke():
            async with AsyncClient(transport=MockTransport(handle)) as client:
                model = create_chat_model(
                    LLMConfig(
                        protocol="openai-responses",
                        model="example-model",
                        base_url="https://gateway.example/v1/",
                        api_key="test-key",
                        options={"http_async_client": client},
                    )
                )
                return await model.ainvoke("Hello")

        result = run(invoke())
        self.assertEqual(result.text, "Hello")
        self.assertEqual(result.usage_metadata["total_tokens"], 18)
        self.assertEqual(result.usage_metadata["input_token_details"]["cache_read"], 5)
        self.assertEqual(result.usage_metadata["output_token_details"]["reasoning"], 2)


@skipUnless(find_spec("langchain_anthropic"), "Install the anthropic extra")
class AnthropicProtocolTests(TestCase):
    def test_messages_protocol_passes_anthropic_usage_to_the_harness(self):
        from httpx2 import Client, MockTransport, Response

        def handle(request):
            self.assertEqual(request.url.path, "/proxy/v1/messages")
            self.assertIn(
                (
                    request.headers.get("x-api-key"),
                    request.headers.get("authorization"),
                ),
                (("test-key", None), (None, "Bearer test-key")),
            )
            payload = json.loads(request.content)
            self.assertEqual(payload["model"], "example-anthropic")
            self.assertEqual(payload["max_tokens"], 128)
            return Response(
                200,
                json={
                    "id": "msg_test",
                    "type": "message",
                    "role": "assistant",
                    "model": "example-anthropic",
                    "content": [{"type": "text", "text": "Hello"}],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": 17,
                        "output_tokens": 3,
                        "cache_creation_input_tokens": 2,
                        "cache_read_input_tokens": 5,
                    },
                },
            )

        with (
            Client(transport=MockTransport(handle)) as client,
            patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}),
            TokenUsageCallbackHandler() as usage,
        ):
            model = create_chat_model(
                LLMConfig(
                    protocol="anthropic-messages",
                    model="example-anthropic",
                    base_url="https://gateway.example/proxy",
                    max_retries=0,
                    options={"http_client": client, "max_tokens": 128},
                )
            )
            result = model.invoke("Hello", {"callbacks": [usage]})

        self.assertEqual(result.text, "Hello")
        self.assertEqual(
            usage.report().total,
            {
                "input_tokens": 24,
                "output_tokens": 3,
                "total_tokens": 27,
                "input_token_details": {"cache_read": 5, "cache_creation": 2},
            },
        )
