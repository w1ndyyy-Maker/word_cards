from __future__ import annotations

import tempfile
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from config import Settings
from storage import WordLibrary

try:
    import tkinter as tk
    from gui import WordCardDesktop
except ImportError:  # 无 Tk 的 Linux 环境只跳过界面测试，不影响离线核心测试。
    tk = None  # type: ignore[assignment]
    WordCardDesktop = None  # type: ignore[assignment,misc]


def make_card(word: str, meaning: str) -> dict[str, str]:
    return {
        "word": word,
        "phonetic": "/test/",
        "meaning": meaning,
        "example": f"This is an example with {word}.",
        "tip": f"{word} 的用法提醒。",
    }


class StubClient:
    def __init__(self, responses: dict[str, dict[str, str]]) -> None:
        self.responses = responses
        self.calls: list[str] = []

    def generate_card(self, word: str) -> dict[str, str]:
        self.calls.append(word)
        return dict(self.responses[word])


class FirstChoiceRng:
    def choice(self, cards: list[dict]) -> dict:
        return cards[0]


class GuiFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        if tk is None or WordCardDesktop is None:
            self.skipTest("当前 Python 没有安装 Tkinter，跳过桌面界面测试")
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root_dir = Path(self.temp.name)
        self.path = self.root_dir / "data" / "words.json"
        self.library = WordLibrary.load(self.path)
        self.client = StubClient(
            {
                "book": make_card("book", "书"),
                "cat": make_card("cat", "猫"),
            }
        )
        self.settings = Settings(
            base_url="http://127.0.0.1:9",
            model="fake-model",
            timeout=2.0,
            data_file=self.path,
        )
        try:
            self.root = tk.Tk()
            self.root.withdraw()
        except tk.TclError as exc:
            self.skipTest(f"当前环境没有 Tk 图形显示：{exc}")
        self.addCleanup(self._destroy_root)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.mock_info = self.stack.enter_context(patch("gui.messagebox.showinfo"))
        self.mock_warning = self.stack.enter_context(patch("gui.messagebox.showwarning"))
        self.mock_error = self.stack.enter_context(patch("gui.messagebox.showerror"))
        self.mock_confirm = self.stack.enter_context(
            patch("gui.messagebox.askyesno", return_value=True)
        )
        self.app = WordCardDesktop(
            self.root,
            self.settings,
            self.client,
            self.library,
            rng=FirstChoiceRng(),
        )
        self.root.update()

    def _destroy_root(self) -> None:
        if hasattr(self, "app"):
            try:
                self.app._on_close()
                return
            except (tk.TclError, AttributeError):
                pass
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def wait_until_idle(self, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while self.app.busy and time.monotonic() < deadline:
            self.root.update()
            time.sleep(0.01)
        self.root.update()
        self.assertFalse(self.app.busy, "后台任务未在限定时间内结束")

    def test_add_duplicate_and_background_task(self) -> None:
        self.app._show_page("add")
        self.app.word_var.set("book")
        self.app._add_word()
        self.wait_until_idle()
        self.assertEqual(self.client.calls, ["book"])
        self.assertEqual(self.app.result_word_var.get(), "book")
        self.assertIn("已添加并保存", self.app.add_hint_var.get())
        self.assertEqual(self.library.find("book")["meaning"], "书")
        self.app.word_var.set("BOOK")
        self.app._add_word()
        self.assertEqual(self.client.calls, ["book"])
        self.assertIn("已经在词库中", self.app.add_hint_var.get())

    def test_review_toggle_mark_next_reset_and_persistence(self) -> None:
        self.library.add_card("book", make_card("book", "书"))
        self.library.add_card("cat", make_card("cat", "猫"))
        self.app._refresh_all()
        self.app._show_page("review")
        self.assertEqual(self.app.current_card["word"], "book")
        self.assertFalse(self.app.revealed)
        self.app.reveal_button.invoke()
        self.assertTrue(self.app.revealed)
        self.assertEqual(self.app.back_meaning_var.get(), "书")
        self.app.know_button.invoke()
        self.assertIs(self.library.find("book")["mastered"], True)
        self.assertEqual(self.app.know_button.cget("text"), "已掌握")
        self.app.next_button.invoke()
        self.assertEqual(self.app.current_card["word"], "cat")
        self.assertFalse(self.app.revealed)
        self.app.reveal_button.invoke()
        self.app.know_button.invoke()
        self.assertEqual(self.app.review_message_var.get(), "全部单词都已掌握，本轮完成。可清空掌握标记重新开始。")
        self.assertIn("disabled", self.app.next_button.state())
        self.app.reset_button.invoke()
        self.assertEqual(self.app.current_card["word"], "book")
        self.assertFalse(self.app.revealed)
        self.assertEqual(self.library.due_cards(), self.library.all_cards())
        self.assertEqual(
            WordLibrary.load(self.path).due_cards(),
            WordLibrary.load(self.path).all_cards(),
        )

    def test_txt_import_runs_in_background_and_reports_summary(self) -> None:
        source = self.root_dir / "words.txt"
        source.write_text("\nbook\n苹果\nbook\ncat\n", encoding="utf-8-sig")
        self.app._show_page("add")
        self.app._start_import(str(source))
        self.wait_until_idle()
        self.assertEqual(self.client.calls, ["book", "cat"])
        self.assertEqual([card["word"] for card in self.library.all_cards()], ["book", "cat"])
        self.assertEqual(self.app.current_page, "library")
        message = self.mock_info.call_args.args[1]
        self.assertIn("成功 2", message)
        self.assertIn("重复跳过 1", message)
        self.assertIn("无效 1", message)
        self.assertIn("空行忽略 1", message)


if __name__ == "__main__":
    unittest.main()
