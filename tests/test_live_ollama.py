"""可选的真实 Ollama 验收，默认跳过，不在 CI 中调用模型。"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from config import Settings
from llm_client import CARD_FIELDS, OllamaClient
from main import WordCardApp
from storage import WordLibrary


@unittest.skipUnless(
    os.environ.get("RUN_OLLAMA_TESTS") == "1",
    "设置 RUN_OLLAMA_TESTS=1 后运行真实模型验收",
)
class LiveOllamaTests(unittest.TestCase):
    def test_real_model_generate_review_and_persist(self) -> None:
        settings = Settings.from_env()
        lines = iter(
            [
                "apple",
                "APPLE",
                "banana",
                "/review",
                "",
                "/know",
                "/next",
                "",
                "/know",
                "/next",
                "/reset",
                "/next",
                "",
                "/know",
                "/exit",
            ]
        )
        output: list[str] = []

        class ScriptedInput:
            def __call__(self, prompt: str) -> str:
                try:
                    return next(lines)
                except StopIteration as exc:
                    raise EOFError from exc

        class FirstChoiceRng:
            def choice(self, cards: list[dict]) -> dict:
                return cards[0]

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "data" / "words.json"
            library = WordLibrary.load(path)
            app = WordCardApp(
                OllamaClient(settings.base_url, settings.model, settings.timeout),
                library,
                settings,
                input_fn=ScriptedInput(),
                output_fn=output.append,
                rng=FirstChoiceRng(),
            )
            code = app.run()
            text = "\n".join(output)
            self.assertEqual(code, 0, text)
            self.assertNotIn("生成失败", text)
            self.assertIn("已添加单词卡：apple", text)
            self.assertIn("不重复添加", text)
            self.assertIn("【正面】apple", text)
            self.assertIn("【正面】banana", text)
            self.assertIn("【背面】", text)
            self.assertIn("全部单词都已标记为掌握", text)
            self.assertIn("已清除 2 个掌握标记", text)

            reloaded = WordLibrary.load(path)
            self.assertEqual(len(reloaded.all_cards()), 2)
            for word in ("apple", "banana"):
                card = reloaded.find(word)
                self.assertIsNotNone(card)
                assert card is not None
                for field in CARD_FIELDS:
                    self.assertIsInstance(card[field], str, field)
                    self.assertTrue(card[field].strip(), field)
                self.assertIn(word, card["example"].casefold())
            self.assertIs(reloaded.find("apple")["mastered"], True)
            self.assertIs(reloaded.find("banana")["mastered"], False)


if __name__ == "__main__":
    unittest.main()
