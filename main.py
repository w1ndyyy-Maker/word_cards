"""AI 单词卡片生成与背诵助手：命令行入口。"""

from __future__ import annotations

import random
import re
import sys
from pathlib import Path
from typing import Any, Callable, Protocol

from config import ConfigError, Settings
from llm_client import (
    LLMResponseError,
    LLMServiceError,
    LLMTimeoutError,
    OllamaClient,
)
from storage import (
    DuplicateWordError,
    StorageError,
    WordLibrary,
    WordNotFoundError,
)


_WORD_PATTERN = re.compile(r"[a-z]+(?:['-][a-z]+)*\Z")


class CardGenerator(Protocol):
    def generate_card(self, word: str) -> dict[str, str]:
        """生成并校验一张单词卡。"""


def normalize_english_word(raw: str) -> str | None:
    """返回可查询的小写英文单词；不合格时返回 None。"""

    candidate = (
        raw.strip()
        .replace("’", "'")
        .replace("‘", "'")
        .casefold()
    )
    if candidate and _WORD_PATTERN.fullmatch(candidate):
        return candidate
    return None


class WordCardApp:
    """录入与背诵程序；依赖可注入，便于不联网测试完整交互。"""

    def __init__(
        self,
        client: CardGenerator,
        library: WordLibrary,
        settings: Settings,
        *,
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], Any] = print,
        rng: Any | None = None,
    ) -> None:
        self.client = client
        self.library = library
        self.settings = settings
        self.input_fn = input_fn
        self.output_fn = output_fn
        self.rng = rng if rng is not None else random.Random()
        self.mode = "entry"
        self.current_word: str | None = None
        self.revealed = False

    def run(self) -> int:
        self.output_fn("========== AI 单词卡片生成与背诵助手 ==========")
        self.output_fn(f"模型：{self.settings.model}")
        self.output_fn(f"服务：{self.settings.base_url}")
        self.output_fn(f"词库：{self.library.path.resolve()}")
        self.output_fn("输入 /help 查看操作说明。首次录入需要 Ollama 服务已启动。")

        while True:
            prompt = self._prompt()
            try:
                raw = self.input_fn(prompt)
                keep_running = (
                    self._handle_entry(raw)
                    if self.mode == "entry"
                    else self._handle_review(raw)
                )
            except (EOFError, KeyboardInterrupt):
                self.output_fn("")
                self.output_fn("收到退出信号，正在保存词库...")
                break
            if not keep_running:
                break

        return self._finish()

    def _prompt(self) -> str:
        if self.mode == "entry":
            return "录入> "
        if self.revealed:
            return "背诵> "
        return "背诵（回车翻面）> "

    def _finish(self) -> int:
        try:
            self.library.save()
        except StorageError as exc:
            self.output_fn(f"退出前保存失败：{exc}")
            return 1
        self.output_fn(f"词库已保存：{self.library.path.resolve()}")
        self.output_fn("再见。")
        return 0

    # ---------- 录入模式 ----------

    def _handle_entry(self, raw: str) -> bool:
        text = raw.strip()
        if not text:
            self.output_fn("输入不能为空：请输入一个英文单词，或输入 /help 查看指令。")
            return True

        if text.startswith("/"):
            command, argument = self._split_command(text)
            return self._dispatch_entry_command(command, argument)

        word = normalize_english_word(text)
        if word is None:
            self.output_fn(
                "只能录入单个英文单词（可含词内连字符或撇号）；"
                "短语、中文、数字和标点请修改后重试。"
            )
            return True
        self._create_card(word)
        return True

    def _dispatch_entry_command(self, command: str, argument: str) -> bool:
        if command in {"/exit", "/help", "/review", "/know", "/next", "/reset", "/add"}:
            if argument:
                return self._reject_argument(command)
        if command == "/exit":
            return False
        if command == "/help":
            self._show_entry_help()
        elif command == "/review":
            self._enter_review()
        elif command == "/import":
            self._import_file(argument)
        elif command == "/know":
            self.output_fn("当前在录入模式。请先用 /review 抽一张卡，再使用 /know。")
        elif command == "/next":
            self.output_fn("当前在录入模式。请先用 /review 进入背诵模式。")
        elif command == "/reset":
            # 即使全部卡片都已掌握、无法进入背诵模式，也要能恢复未掌握状态。
            self._reset_mastered()
        elif command == "/add":
            self.output_fn("当前已经在录入模式，可以直接输入英文单词。")
        else:
            self.output_fn(f"未知指令：{command}。输入 /help 查看可用指令。")
        return True

    def _create_card(self, word: str) -> None:
        existing = self.library.find(word)
        if existing is not None:
            self._show_duplicate(existing)
            return
        try:
            details = self.client.generate_card(word)
            card = self.library.add_card(word, details)
        except (LLMResponseError, LLMServiceError, LLMTimeoutError) as exc:
            self.output_fn(f"生成失败：{exc}")
            return
        except DuplicateWordError:
            existing = self.library.find(word)
            if existing is not None:
                self._show_duplicate(existing)
            else:
                self.output_fn(f"单词“{word}”已经在词库中，未重复添加。")
            return
        except StorageError as exc:
            self.output_fn(f"保存失败：{exc}")
            return
        self._show_added_card(card)

    def _show_duplicate(self, card: dict[str, Any]) -> None:
        status = "已掌握" if card["mastered"] else "未掌握"
        self.output_fn(
            f"单词“{card['word']}”已在词库中（当前状态：{status}），不重复添加。"
        )

    def _show_added_card(self, card: dict[str, Any]) -> None:
        self.output_fn(f"已添加单词卡：{card['word']}")
        self.output_fn(f"  音标：{card['phonetic']}")
        self.output_fn(f"  释义：{card['meaning']}")
        self.output_fn(f"  例句：{card['example']}")
        self.output_fn(f"  提醒：{card['tip']}")

    # ---------- 背诵模式 ----------

    def _enter_review(self) -> None:
        due = self.library.due_cards()
        if not due:
            self._show_no_due()
            return
        self.mode = "review"
        self.current_word = None
        self.revealed = False
        self._draw_card(due)

    def _draw_card(self, due: list[dict[str, Any]]) -> None:
        pool = due
        if self.current_word is not None:
            current = self.current_word.casefold()
            without_current = [
                card for card in due if card["word"].casefold() != current
            ]
            if without_current:
                pool = without_current
        card = self.rng.choice(pool)
        self.current_word = card["word"]
        self.revealed = False
        self.output_fn("")
        self.output_fn(f"【正面】{self.current_word}")
        self.output_fn("按回车翻面，或输入 /know、/next、/reset、/add、/exit。")

    def _handle_review(self, raw: str) -> bool:
        text = raw.strip()
        if not text:
            self._flip_card()
            return True
        if text.startswith("/"):
            command, argument = self._split_command(text)
            return self._dispatch_review_command(command, argument)
        self.output_fn(
            "背诵模式不录入新单词：按回车翻面，或输入 /next 换一张、"
            "/add 返回录入模式。"
        )
        return True

    def _dispatch_review_command(self, command: str, argument: str) -> bool:
        if command in {"/exit", "/help", "/add", "/know", "/next", "/reset"}:
            if argument:
                return self._reject_argument(command)
        if command == "/exit":
            return False
        if command == "/help":
            self._show_review_help()
        elif command == "/add":
            self.mode = "entry"
            self.current_word = None
            self.revealed = False
            self.output_fn("已返回录入模式，可以继续输入英文单词。")
        elif command == "/know":
            self._mark_current_mastered()
        elif command == "/next":
            self._next_card()
        elif command == "/reset":
            self._reset_mastered()
        elif command in {"/import", "/review"}:
            self.output_fn(f"请先输入 /add 返回录入模式，再使用 {command}。")
        else:
            self.output_fn(f"未知指令：{command}。输入 /help 查看可用指令。")
        return True

    def _flip_card(self) -> None:
        if self.current_word is None:
            self.output_fn("当前没有正在背诵的卡片，请返回录入模式后用 /review 抽卡。")
            return
        if self.revealed:
            self.output_fn("当前已经显示背面，输入 /next 可以换一张。")
            return
        try:
            card = self.library.find(self.current_word)
        except StorageError as exc:
            self.output_fn(f"读取卡片失败：{exc}")
            return
        if card is None:
            self.output_fn("当前卡片已不在词库中，请用 /next 重新抽卡。")
            return
        self.revealed = True
        self.output_fn("")
        self.output_fn("【背面】")
        self.output_fn(f"单词：{card['word']}")
        self.output_fn(f"音标：{card['phonetic']}")
        self.output_fn(f"释义：{card['meaning']}")
        self.output_fn(f"例句：{card['example']}")
        self.output_fn(f"提醒：{card['tip']}")

    def _mark_current_mastered(self) -> None:
        if self.current_word is None:
            self.output_fn("当前没有卡片，请用 /next 抽取一张。")
            return
        try:
            changed = self.library.mark_mastered(self.current_word)
        except WordNotFoundError:
            self.output_fn("当前卡片已不在词库中，请用 /next 重新抽卡。")
            return
        except StorageError as exc:
            self.output_fn(f"保存掌握标记失败，状态保持不变：{exc}")
            return
        if changed:
            self.output_fn(f"已将“{self.current_word}”标记为已掌握，并立即保存。")
        else:
            self.output_fn(f"“{self.current_word}”已经标记为已掌握，无需重复标记。")

    def _next_card(self) -> None:
        due = self.library.due_cards()
        if not due:
            self._show_no_due()
            return
        self._draw_card(due)

    def _reset_mastered(self) -> None:
        try:
            count = self.library.reset_mastered()
        except StorageError as exc:
            self.output_fn(f"重置掌握标记失败，原状态保持不变：{exc}")
            return
        if count:
            self.output_fn(f"已清除 {count} 个掌握标记，全部卡片恢复为未掌握并已保存。")
        else:
            self.output_fn("当前没有掌握标记，无需重置。")

    def _show_no_due(self) -> None:
        if not self.library.all_cards():
            self.output_fn("词库为空，暂无待背单词。请先输入英文单词或使用 /import 导入清单。")
        else:
            self.output_fn(
                "全部单词都已标记为掌握，暂无待背单词。"
                "可以继续录入新单词，或输入 /reset 清空掌握标记后重新背诵。"
            )

    # ---------- 清单导入 ----------

    def _import_file(self, argument: str) -> None:
        path_text = argument.strip()
        if len(path_text) >= 2 and path_text[0] == path_text[-1] and path_text[0] in {"'", '"'}:
            path_text = path_text[1:-1].strip()
        if not path_text:
            self.output_fn("用法：/import <txt文件路径>。路径含空格时可以用引号包住。")
            return

        path = Path(path_text).expanduser()
        if path.suffix.casefold() != ".txt":
            self.output_fn("清单文件必须是 .txt 文件，本次未读取。")
            return
        try:
            if not path.exists():
                self.output_fn(f"找不到单词清单：{path}")
                return
            if not path.is_file():
                self.output_fn(f"清单路径不是普通文件：{path}")
                return
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            self.output_fn(f"单词清单不是有效的 UTF-8 文本，本次未导入：{path}")
            return
        except OSError as exc:
            self.output_fn(f"无法读取单词清单 {path}：{exc}")
            return

        lines = text.splitlines()
        entries: list[tuple[int, str]] = []
        blank_count = 0
        for line_number, line in enumerate(lines, start=1):
            stripped = line.strip()
            if stripped:
                entries.append((line_number, stripped))
            else:
                blank_count += 1

        if not entries:
            self.output_fn("清单只有空行或没有内容，没有可导入的单词，未调用模型。")
            return

        success = 0
        duplicates = 0
        invalid = 0
        format_failures = 0
        unprocessed = 0

        for position, (line_number, raw_word) in enumerate(entries):
            word = normalize_english_word(raw_word)
            if word is None:
                invalid += 1
                self.output_fn(
                    f"第 {line_number} 行不是单个英文单词，已跳过：{raw_word}"
                )
                continue
            existing = self.library.find(word)
            if existing is not None:
                duplicates += 1
                self.output_fn(
                    f"第 {line_number} 行“{word}”已在词库中（当前状态："
                    f"{'已掌握' if existing['mastered'] else '未掌握'}），已跳过。"
                )
                continue

            try:
                details = self.client.generate_card(word)
                self.library.add_card(word, details)
            except LLMResponseError as exc:
                format_failures += 1
                self.output_fn(f"第 {line_number} 行“{word}”生成失败：{exc}")
                continue
            except (LLMServiceError, LLMTimeoutError) as exc:
                self.output_fn(f"导入中止：{exc}")
                unprocessed = len(entries) - position - 1
                break
            except DuplicateWordError:
                duplicates += 1
                self.output_fn(f"第 {line_number} 行“{word}”已在词库中，已跳过。")
                continue
            except StorageError as exc:
                self.output_fn(f"导入中止：{exc}")
                unprocessed = len(entries) - position - 1
                break
            else:
                success += 1
                self.output_fn(f"第 {line_number} 行：已添加 {word}")

        summary = (
            f"导入结束：成功 {success}，重复跳过 {duplicates}，无效 {invalid}，"
            f"模型返回不合格 {format_failures}，空行忽略 {blank_count}"
        )
        if unprocessed:
            summary += f"，中止后未处理 {unprocessed}"
        self.output_fn(summary + "。")

    # ---------- 通用辅助 ----------

    @staticmethod
    def _split_command(text: str) -> tuple[str, str]:
        parts = text.split(maxsplit=1)
        command = parts[0].casefold()
        argument = parts[1].strip() if len(parts) == 2 else ""
        return command, argument

    def _reject_argument(self, command: str) -> bool:
        self.output_fn(f"指令 {command} 不接受参数。输入 /help 查看用法。")
        return True

    def _show_entry_help(self) -> None:
        self.output_fn("录入模式：")
        self.output_fn("  直接输入英文单词        生成并保存单词卡")
        self.output_fn("  /import <txt文件路径>   按行批量导入，每行一个单词")
        self.output_fn("  /review                 进入背诵模式并随机抽卡")
        self.output_fn("  /reset                  仅清除全部掌握标记，不删除卡片")
        self.output_fn("  /help                   显示本帮助")
        self.output_fn("  /exit                   保存并退出")

    def _show_review_help(self) -> None:
        self.output_fn("背诵模式：")
        self.output_fn("  回车                    从正面翻到背面")
        self.output_fn("  /know                   把当前单词标记为已掌握并立即保存")
        self.output_fn("  /next                   从尚未掌握的卡片中随机换一张")
        self.output_fn("  /reset                  清空全部掌握标记并立即保存")
        self.output_fn("  /add                    返回录入模式")
        self.output_fn("  /help                   显示本帮助")
        self.output_fn("  /exit                   保存并退出")


def _configure_console() -> None:
    """让中文和音标在重定向输出或非默认终端中也不因编码中断。"""

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def main() -> int:
    _configure_console()
    try:
        settings = Settings.from_env()
        client = OllamaClient(
            settings.base_url,
            settings.model,
            settings.timeout,
        )
        library = WordLibrary.load(settings.data_file)
    except ConfigError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 2
    except StorageError as exc:
        print(f"词库错误：{exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 2

    app = WordCardApp(client, library, settings)
    return app.run()


if __name__ == "__main__":
    raise SystemExit(main())
