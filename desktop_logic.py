"""Tkinter 图形界面复用的纯逻辑，不依赖窗口和真实模型。"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from main import normalize_english_word


class ImportFileError(ValueError):
    """导入清单无法读取或没有可处理的内容。"""


@dataclass(frozen=True)
class ImportEntry:
    line_number: int
    original: str
    word: str


@dataclass(frozen=True)
class ImportPlan:
    path: Path
    entries: tuple[ImportEntry, ...]
    blank_lines: int
    invalid_lines: tuple[tuple[int, str], ...]


def read_import_plan(path_text: str) -> ImportPlan:
    """读取并分类 txt 清单，不调用模型、不修改词库。"""

    text = path_text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        text = text[1:-1].strip()
    if not text:
        raise ImportFileError("请选择要导入的 .txt 单词清单。")

    path = Path(text).expanduser()
    if path.suffix.casefold() != ".txt":
        raise ImportFileError("清单文件必须是 .txt 文件。")
    try:
        if not path.exists():
            raise ImportFileError(f"找不到单词清单：{path}")
        if not path.is_file():
            raise ImportFileError(f"清单路径不是普通文件：{path}")
        content = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ImportFileError("单词清单不是有效的 UTF-8 文本。") from exc
    except OSError as exc:
        raise ImportFileError(f"无法读取单词清单：{exc}") from exc

    entries: list[ImportEntry] = []
    invalid_lines: list[tuple[int, str]] = []
    blank_lines = 0
    for line_number, raw_line in enumerate(content.splitlines(), start=1):
        original = raw_line.strip()
        if not original:
            blank_lines += 1
            continue
        word = normalize_english_word(original)
        if word is None:
            invalid_lines.append((line_number, original))
        else:
            entries.append(ImportEntry(line_number, original, word))

    if not entries and not invalid_lines:
        raise ImportFileError("清单只有空行或没有内容，没有可导入的单词。")
    return ImportPlan(path, tuple(entries), blank_lines, tuple(invalid_lines))


def pick_review_card(
    due_cards: Iterable[dict[str, Any]],
    current_word: str | None,
    rng: random.Random,
) -> dict[str, Any] | None:
    """用 random.choice 抽卡；有其他候选时避免立刻重复当前词。"""

    due = list(due_cards)
    if not due:
        return None
    if current_word:
        current = current_word.casefold()
        alternatives = [card for card in due if card["word"].casefold() != current]
        if alternatives:
            due = alternatives
    return rng.choice(due)


def filter_cards(
    cards: Iterable[dict[str, Any]],
    query: str = "",
    status: str = "全部",
) -> list[dict[str, Any]]:
    """按单词/释义搜索，并按掌握状态筛选，保留词库顺序。"""

    needle = query.strip().casefold()
    result: list[dict[str, Any]] = []
    for card in cards:
        if status == "未掌握" and card["mastered"]:
            continue
        if status == "已掌握" and not card["mastered"]:
            continue
        if needle and needle not in card["word"].casefold() and needle not in card["meaning"].casefold():
            continue
        result.append(card)
    return result


def summarize_results(
    *,
    success: int,
    duplicates: int,
    invalid: int,
    format_failures: int,
    blank_lines: int,
    unprocessed: int = 0,
) -> str:
    summary = (
        f"成功 {success}，重复跳过 {duplicates}，无效 {invalid}，"
        f"模型返回不合格 {format_failures}，空行忽略 {blank_lines}"
    )
    if unprocessed:
        summary += f"，中止后未处理 {unprocessed}"
    return summary
