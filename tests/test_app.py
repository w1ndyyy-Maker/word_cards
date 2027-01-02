from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import storage
from config import Settings
from llm_client import LLMResponseError, LLMServiceError, LLMTimeoutError, OllamaClient
from main import WordCardApp, normalize_english_word
from storage import WordLibrary
from tests.support import FakeOllama, FakeReply, card_reply


def make_card(word: str, meaning: str | None = None) -> dict[str, str]:
    return {
        "word": word,
        "phonetic": "/test/",
        "meaning": meaning or f"{word} 的中文释义",
        "example": f"This is an example with {word}.",
        "tip": f"{word} 的用法提醒。",
    }


class ScriptedInput:
    def __init__(self, lines: list[str]) -> None:
        self._lines = iter(lines)
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        try:
            return next(self._lines)
        except StopIteration as exc:
            raise EOFError from exc


class FirstChoiceRng:
    def __init__(self) -> None:
        self.pools: list[list[str]] = []

    def choice(self, cards: list[dict]) -> dict:
        self.pools.append([card["word"] for card in cards])
        return cards[0]


class StubClient:
    def __init__(self, responses: dict[str, object] | None = None) -> None:
        self.responses = responses or {}
        self.calls: list[str] = []

    def generate_card(self, word: str) -> dict[str, str]:
        self.calls.append(word)
        response = self.responses.get(word)
        if response is None:
            raise AssertionError(f"测试没有为 {word} 准备模型回复。")
        if isinstance(response, BaseException):
            raise response
        return dict(response)  # type: ignore[arg-type]


class WordCardAppTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.temp_path = Path(self.temp.name)
        self.path = self.temp_path / "data" / "words.json"
        self.library = WordLibrary.load(self.path)

    def settings(self) -> Settings:
        return Settings(
            base_url="http://127.0.0.1:9",
            model="fake-model",
            timeout=2.0,
            data_file=self.path,
        )

    def run_app(
        self,
        lines: list[str],
        client: StubClient | OllamaClient | None = None,
    ) -> tuple[int, list[str], ScriptedInput]:
        scripted = ScriptedInput(lines)
        output: list[str] = []
        app = WordCardApp(
            client if client is not None else StubClient(),
            self.library,
            self.settings(),
            input_fn=scripted,
            output_fn=output.append,
            rng=FirstChoiceRng(),
        )
        return app.run(), output, scripted

    def reload(self) -> WordLibrary:
        return WordLibrary.load(self.path)

    def seed(self, *words: str, mastered: tuple[str, ...] = ()) -> None:
        for word in words:
            self.library.add_card(word, make_card(word))
        for word in mastered:
            self.library.mark_mastered(word)

    def test_manual_entry_normalizes_and_duplicate_does_not_call_model(self) -> None:
        client = StubClient({"apple": make_card("apple", "苹果")})
        code, output, _ = self.run_app(["  Apple  ", "APPLE", "/exit"], client)
        self.assertEqual(code, 0)
        self.assertEqual(client.calls, ["apple"])
        self.assertTrue(any("已添加单词卡：apple" in line for line in output))
        self.assertTrue(any("不重复添加" in line for line in output))
        saved = self.reload().all_cards()
        self.assertEqual(len(saved), 1)
        self.assertIs(saved[0]["mastered"], False)

    def test_invalid_input_and_commands_do_not_call_model(self) -> None:
        client = StubClient()
        lines = ["", "two words", "苹果", "apple123", "/unknown", "/know", "/next", "/exit"]
        code, output, _ = self.run_app(lines, client)
        self.assertEqual(code, 0)
        self.assertEqual(client.calls, [])
        text = "\n".join(output)
        self.assertIn("输入不能为空", text)
        self.assertIn("只能录入单个英文单词", text)
        self.assertIn("未知指令", text)
        self.assertIn("当前在录入模式", text)

    def test_word_validation_allows_common_internal_punctuation(self) -> None:
        self.assertEqual(normalize_english_word(" O’clock "), "o'clock")
        self.assertEqual(normalize_english_word("well-known"), "well-known")
        for invalid in ["", "two words", "-apple", "apple-", "a_b", "苹果"]:
            with self.subTest(invalid=invalid):
                self.assertIsNone(normalize_english_word(invalid))

    def test_review_front_flips_and_next_avoids_current_card(self) -> None:
        self.seed("apple", "banana")
        lines = ["/review", "", "", "/next", "", "/add", "/exit"]
        code, output, scripted = self.run_app(lines)
        self.assertEqual(code, 0)
        self.assertEqual(
            output.count("【正面】apple"),
            1,
        )
        self.assertEqual(output.count("【正面】banana"), 1)
        first_front = output.index("【正面】apple")
        first_back = output.index("【背面】")
        self.assertFalse(any("苹果" in line for line in output[first_front:first_back]))
        self.assertTrue(any("释义：apple 的中文释义" in line for line in output))
        self.assertTrue(any("释义：banana 的中文释义" in line for line in output))
        self.assertIn("当前已经显示背面", "\n".join(output))
        self.assertTrue(any("已返回录入模式" in line for line in output))
        self.assertEqual(scripted.prompts[-1], "录入> ")

    def test_know_marks_immediately_and_all_mastered_next_is_safe(self) -> None:
        self.seed("apple")
        code, output, _ = self.run_app(["/review", "/know", "/next", "/exit"])
        self.assertEqual(code, 0)
        self.assertTrue(self.reload().find("apple")["mastered"])
        text = "\n".join(output)
        self.assertIn("标记为已掌握，并立即保存", text)
        self.assertIn("全部单词都已标记为掌握", text)
        self.assertEqual(text.count("【正面】apple"), 1)

    def test_empty_library_review_is_safe_and_stays_in_entry_mode(self) -> None:
        code, output, scripted = self.run_app(["/review", "/next", "/exit"])
        self.assertEqual(code, 0)
        text = "\n".join(output)
        self.assertIn("词库为空", text)
        self.assertIn("请先用 /review", text)
        self.assertTrue(all(prompt == "录入> " for prompt in scripted.prompts))

    def test_reset_from_entry_recovers_when_every_card_is_mastered(self) -> None:
        self.seed("apple", mastered=("apple",))
        lines = ["/review", "/reset", "/review", "", "/exit"]
        code, output, _ = self.run_app(lines)
        self.assertEqual(code, 0)
        self.assertTrue(any("全部单词都已标记为掌握" in line for line in output))
        self.assertTrue(any("已清除 1 个掌握标记" in line for line in output))
        self.assertIn("【背面】", output)
        self.assertFalse(self.reload().find("apple")["mastered"])

    def test_reset_in_review_saves_all_flags_and_keeps_cards(self) -> None:
        self.seed("apple", "banana", mastered=("banana",))
        code, output, _ = self.run_app(["/review", "/reset", "/exit"])
        self.assertEqual(code, 0)
        reloaded = self.reload()
        self.assertEqual(len(reloaded.all_cards()), 2)
        self.assertEqual(reloaded.due_cards(), reloaded.all_cards())
        self.assertIn("已清除 1 个掌握标记", "\n".join(output))

    def test_eof_saves_library_and_exits_without_traceback(self) -> None:
        client = StubClient({"apple": make_card("apple")})
        code, output, _ = self.run_app(["apple"], client)
        self.assertEqual(code, 0)
        text = "\n".join(output)
        self.assertIn("收到退出信号，正在保存词库", text)
        self.assertIn("词库已保存", text)
        self.assertEqual(len(self.reload().all_cards()), 1)

    def test_keyboard_interrupt_saves_library(self) -> None:
        calls = 0

        def interrupt_input(prompt: str) -> str:
            nonlocal calls
            calls += 1
            if calls == 1:
                return "apple"
            raise KeyboardInterrupt

        output: list[str] = []
        app = WordCardApp(
            StubClient({"apple": make_card("apple")}),
            self.library,
            self.settings(),
            input_fn=interrupt_input,
            output_fn=output.append,
        )
        self.assertEqual(app.run(), 0)
        self.assertIn("收到退出信号", "\n".join(output))
        self.assertIsNotNone(self.reload().find("apple"))

    def test_import_txt_with_bom_blanks_duplicates_and_invalid_lines(self) -> None:
        source = self.temp_path / "清单 with space.txt"
        source.write_text(
            "\n  \nApple\napple\n苹果\n\nbanana\n",
            encoding="utf-8-sig",
        )
        client = StubClient(
            {"apple": make_card("apple"), "banana": make_card("banana")}
        )
        code, output, _ = self.run_app([f'/import "{source}"', "/exit"], client)
        self.assertEqual(code, 0)
        self.assertEqual(client.calls, ["apple", "banana"])
        self.assertEqual(len(self.reload().all_cards()), 2)
        text = "\n".join(output)
        self.assertIn("第 5 行不是单个英文单词", text)
        self.assertIn("第 4 行“apple”已在词库中", text)
        self.assertIn("成功 2，重复跳过 1，无效 1", text)
        self.assertIn("空行忽略 3", text)

    def test_import_blank_only_file_never_calls_model(self) -> None:
        source = self.temp_path / "blank.txt"
        source.write_text("\n \r\n\t\n", encoding="utf-8")
        client = StubClient()
        code, output, _ = self.run_app([f'/import "{source}"', "/exit"], client)
        self.assertEqual(code, 0)
        self.assertEqual(client.calls, [])
        self.assertIn("清单只有空行或没有内容", "\n".join(output))
        self.assertEqual(self.reload().all_cards(), [])

    def test_import_file_errors_are_readable_and_safe(self) -> None:
        missing = self.temp_path / "missing.txt"
        wrong_suffix = self.temp_path / "words.csv"
        wrong_suffix.write_text("apple\n", encoding="utf-8")
        bad_encoding = self.temp_path / "bad.txt"
        bad_encoding.write_bytes(b"\xff\xfe\x00bad")
        directory = self.temp_path / "folder.txt"
        directory.mkdir()
        cases = [
            (missing, "找不到单词清单"),
            (wrong_suffix, "必须是 .txt 文件"),
            (bad_encoding, "不是有效的 UTF-8 文本"),
            (directory, "不是普通文件"),
        ]
        for source, expected in cases:
            with self.subTest(source=source):
                client = StubClient()
                code, output, _ = self.run_app([f'/import "{source}"', "/exit"], client)
                self.assertEqual(code, 0)
                self.assertEqual(client.calls, [])
                self.assertIn(expected, "\n".join(output))
        self.assertIn("用法：/import", "\n".join(self.run_app(["/import", "/exit"])[1]))

    def test_import_format_failure_continues_to_next_word(self) -> None:
        source = self.temp_path / "words.txt"
        source.write_text("apple\nbanana\n", encoding="utf-8")
        client = StubClient(
            {
                "apple": LLMResponseError("示例字段缺失"),
                "banana": make_card("banana"),
            }
        )
        code, output, _ = self.run_app([f"/import {source}", "/exit"], client)
        self.assertEqual(code, 0)
        self.assertEqual(client.calls, ["apple", "banana"])
        self.assertEqual([card["word"] for card in self.reload().all_cards()], ["banana"])
        text = "\n".join(output)
        self.assertIn("成功 1", text)
        self.assertIn("模型返回不合格 1", text)

    def test_import_aborts_on_service_failure_or_timeout(self) -> None:
        source = self.temp_path / "words.txt"
        source.write_text("apple\nbanana\ncherry\n", encoding="utf-8")
        for error in [LLMServiceError("服务不可用"), LLMTimeoutError("响应超时")]:
            with self.subTest(error=type(error).__name__):
                self.library = WordLibrary.load(self.temp_path / f"{type(error).__name__}.json")
                client = StubClient(
                    {
                        "apple": error,
                        "banana": make_card("banana"),
                        "cherry": make_card("cherry"),
                    }
                )
                code, output, _ = self.run_app([f"/import {source}", "/exit"], client)
                self.assertEqual(code, 0)
                self.assertEqual(client.calls, ["apple"])
                self.assertEqual(self.library.all_cards(), [])
                text = "\n".join(output)
                self.assertIn("导入中止", text)
                self.assertIn("中止后未处理 2", text)

    def test_save_failure_does_not_report_card_as_added(self) -> None:
        client = StubClient({"apple": make_card("apple")})
        with patch.object(storage.os, "replace", side_effect=OSError("disk full")):
            code, output, _ = self.run_app(["apple", "/exit"], client)
        self.assertEqual(code, 1)
        text = "\n".join(output)
        self.assertNotIn("已添加单词卡", text)
        self.assertIn("保存失败", text)
        self.assertIn("退出前保存失败", text)
        self.assertIsNone(self.reload().find("apple"))

    def test_end_to_end_over_real_http_with_fake_ollama(self) -> None:
        card = make_card("apple", "苹果")
        with FakeOllama(FakeReply(body=card_reply(card))) as server:
            settings = Settings(
                base_url=server.base_url,
                model="fake-model",
                timeout=2.0,
                data_file=self.path,
            )
            scripted = ScriptedInput(["apple", "/review", "", "/know", "/exit"])
            output: list[str] = []
            app = WordCardApp(
                OllamaClient(settings.base_url, settings.model, settings.timeout),
                self.library,
                settings,
                input_fn=scripted,
                output_fn=output.append,
                rng=FirstChoiceRng(),
            )
            code = app.run()

        self.assertEqual(code, 0)
        self.assertEqual(len(server.requests), 1)
        self.assertEqual(server.requests[0][0], "/api/chat")
        self.assertIn("【正面】apple", output)
        self.assertIn("释义：苹果", "\n".join(output))
        saved = self.reload().find("apple")
        self.assertIsNotNone(saved)
        assert saved is not None
        self.assertIs(saved["mastered"], True)


if __name__ == "__main__":
    unittest.main()
