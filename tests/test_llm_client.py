from __future__ import annotations

import json
import unittest
from unittest.mock import patch
from urllib.error import URLError

from llm_client import (
    CARD_FIELDS,
    LLMResponseError,
    LLMServiceError,
    LLMTimeoutError,
    OllamaClient,
)
from tests.support import FakeOllama, FakeReply, card_reply, chat_reply


class OllamaClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.card = {
            "word": "apple",
            "phonetic": "/ˈæpəl/",
            "meaning": "苹果",
            "example": "I eat an apple every day.",
            "tip": "apple 以元音音素开头，前面用 an。",
        }

    def test_success_request_shape_and_field_cleanup(self) -> None:
        extra = dict(self.card, extra="模型多返回的字段")
        with FakeOllama(FakeReply(body=card_reply(extra))) as server:
            client = OllamaClient(server.base_url, "qwen-test", timeout=2)
            result = client.generate_card("apple")

        self.assertEqual(tuple(result), CARD_FIELDS)
        self.assertEqual(result["meaning"], "苹果")
        self.assertNotIn("extra", result)
        self.assertEqual(len(server.requests), 1)
        path, payload = server.requests[0]
        self.assertEqual(path, "/api/chat")
        self.assertIsNotNone(payload)
        assert payload is not None
        self.assertEqual(payload["model"], "qwen-test")
        self.assertEqual(payload["stream"], False)
        self.assertEqual(payload["format"], "json")
        self.assertEqual(len(payload["messages"]), 1)
        prompt = payload["messages"][0]["content"]
        self.assertIn("apple", prompt)
        for field in CARD_FIELDS:
            self.assertIn(field, prompt)

    def test_html_wrapped_chat_message_is_not_accepted(self) -> None:
        body = {
            "message": {
                "role": "assistant",
                "content": "<p>not json</p>",
            }
        }
        with FakeOllama(FakeReply(body=body)) as server:
            client = OllamaClient(server.base_url, "qwen-test", timeout=2)
            with self.assertRaises(LLMResponseError):
                client.generate_card("apple")

    def test_invalid_card_contents_are_rejected(self) -> None:
        missing = dict(self.card)
        missing.pop("tip")
        cases = {
            "not-json": "plain text",
            "json-array": "[]",
            "missing-field": json.dumps(missing, ensure_ascii=False),
            "empty-field": json.dumps(dict(self.card, example="   "), ensure_ascii=False),
            "wrong-type": json.dumps(dict(self.card, meaning=["苹果"]), ensure_ascii=False),
            "wrong-word": json.dumps(dict(self.card, word="banana"), ensure_ascii=False),
            "placeholder-tip": json.dumps(dict(self.card, tip="无。"), ensure_ascii=False),
            "placeholder-example": json.dumps(
                dict(self.card, example="N/A"), ensure_ascii=False
            ),
            "example-without-word": json.dumps(
                dict(self.card, example="She drinks tea every morning."),
                ensure_ascii=False,
            ),
        }
        for name, content in cases.items():
            with self.subTest(case=name):
                with FakeOllama(FakeReply(body=chat_reply(content))) as server:
                    client = OllamaClient(server.base_url, "qwen-test", timeout=2)
                    with self.assertRaises(LLMResponseError):
                        client.generate_card("apple")

    def test_invalid_envelopes_are_rejected(self) -> None:
        bodies = [
            [],
            {},
            {"message": "text"},
            {"message": {"content": 123}},
            {"message": {"content": "{}"}},
        ]
        for body in bodies:
            with self.subTest(body=body):
                with FakeOllama(FakeReply(body=body)) as server:
                    client = OllamaClient(server.base_url, "qwen-test", timeout=2)
                    with self.assertRaises(LLMResponseError):
                        client.generate_card("apple")

    def test_non_json_http_body_is_rejected(self) -> None:
        with FakeOllama(FakeReply(body=b"<html>not json</html>")) as server:
            client = OllamaClient(server.base_url, "qwen-test", timeout=2)
            with self.assertRaises(LLMResponseError):
                client.generate_card("apple")

    def test_missing_model_http_404_has_actionable_message(self) -> None:
        with FakeOllama(FakeReply(status=404, body={"error": "model not found"})) as server:
            client = OllamaClient(server.base_url, "qwen-test", timeout=2)
            with self.assertRaises(LLMServiceError) as caught:
                client.generate_card("apple")
        message = str(caught.exception)
        self.assertIn("404", message)
        self.assertIn("ollama pull qwen-test", message)

    def test_http_500_is_service_error(self) -> None:
        with FakeOllama(FakeReply(status=500, body={"error": "boom"})) as server:
            client = OllamaClient(server.base_url, "qwen-test", timeout=2)
            with self.assertRaises(LLMServiceError) as caught:
                client.generate_card("apple")
        self.assertIn("500", str(caught.exception))

    def test_unavailable_service_is_friendly_error(self) -> None:
        client = OllamaClient("http://127.0.0.1:11434", "qwen-test", timeout=0.5)
        refused = URLError(ConnectionRefusedError(111, "connection refused"))
        with patch("llm_client.urlopen", side_effect=refused):
            with self.assertRaises(LLMServiceError) as caught:
                client.generate_card("apple")
        self.assertIn("无法连接 Ollama 服务", str(caught.exception))

    def test_slow_response_times_out(self) -> None:
        reply = FakeReply(body=card_reply(self.card), delay=0.8)
        with FakeOllama(reply) as server:
            client = OllamaClient(server.base_url, "qwen-test", timeout=0.15)
            with self.assertRaises(LLMTimeoutError):
                client.generate_card("apple")


if __name__ == "__main__":
    unittest.main()
