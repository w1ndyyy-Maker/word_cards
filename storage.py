"""单词词库的加载、校验和原子保存。"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping


_CARD_FIELDS = ("word", "phonetic", "meaning", "example", "tip")
_DETAIL_FIELDS = ("phonetic", "meaning", "example", "tip")


class StorageError(Exception):
    """词库操作失败。"""


class LibraryCorruptError(StorageError):
    """词库无法解析或结构不符合约定。"""


class DuplicateWordError(StorageError):
    """词库中已经存在同一个单词。"""


class WordNotFoundError(StorageError):
    """词库中没有指定单词。"""


def _identity(word: str) -> str:
    return word.strip().casefold()


def _clean_loaded_word(raw_word: str, index: int, path: Path) -> dict[str, Any]:
    if not isinstance(raw_word, dict):
        raise LibraryCorruptError(
            f"词库文件 {path} 的第 {index} 个词条不是对象，原文件未修改。"
            "请先备份并修复文件。"
        )

    for field in _CARD_FIELDS:
        value = raw_word.get(field)
        if not isinstance(value, str) or not value.strip():
            raise LibraryCorruptError(
                f"词库文件 {path} 的第 {index} 个词条字段“{field}”缺失或为空，"
                "原文件未修改。请先备份并修复文件。"
            )
    mastered = raw_word.get("mastered")
    if type(mastered) is not bool:
        raise LibraryCorruptError(
            f"词库文件 {path} 的第 {index} 个词条字段“mastered”不是布尔值，"
            "原文件未修改。请先备份并修复文件。"
        )

    return {
        "word": raw_word["word"].strip(),
        "phonetic": raw_word["phonetic"].strip(),
        "meaning": raw_word["meaning"].strip(),
        "example": raw_word["example"].strip(),
        "tip": raw_word["tip"].strip(),
        "mastered": mastered,
    }


class WordLibrary:
    """内存中的词库以及对应的 JSON 文件。"""

    def __init__(self, path: Path, words: list[dict[str, Any]] | None = None) -> None:
        self.path = Path(path)
        self._words: list[dict[str, Any]] = words if words is not None else []

    @classmethod
    def load(cls, path: Path) -> "WordLibrary":
        """加载词库；首次运行时创建数据目录和空词库。"""

        path = Path(path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise StorageError(
                f"无法创建词库目录 {path.parent}。请检查路径和写入权限。原因：{exc}"
            ) from exc

        if not path.exists():
            library = cls(path, [])
            library.save()
            return library

        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise LibraryCorruptError(
                f"词库文件 {path} 不是有效的 UTF-8 文本，原文件未修改。"
                "请先备份并修复文件。"
            ) from exc
        except OSError as exc:
            raise StorageError(
                f"无法读取词库文件 {path}。请检查路径和读取权限。原因：{exc}"
            ) from exc

        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LibraryCorruptError(
                f"词库文件 {path} 不是有效的 JSON，原文件未修改。"
                f"请先备份并修复文件（解析错误：{exc.msg}）。"
            ) from exc

        if not isinstance(raw, dict) or not isinstance(raw.get("words"), list):
            raise LibraryCorruptError(
                f'词库文件 {path} 的结构不正确，应为 {{"words": [...]}}，'
                "原文件未修改。请先备份并修复文件。"
            )

        words: list[dict[str, Any]] = []
        seen: set[str] = set()
        for index, raw_word in enumerate(raw["words"], start=1):
            word = _clean_loaded_word(raw_word, index, path)
            identity = _identity(word["word"])
            if identity in seen:
                raise LibraryCorruptError(
                    f"词库文件 {path} 中存在重复单词“{word['word']}”，原文件未修改。"
                    "请先备份并修复文件。"
                )
            seen.add(identity)
            words.append(word)
        return cls(path, words)

    def all_cards(self) -> list[dict[str, Any]]:
        """返回词库副本，避免调用方绕过保存方法直接改状态。"""

        return [dict(card) for card in self._words]

    def find(self, word: str) -> dict[str, Any] | None:
        identity = _identity(word)
        for card in self._words:
            if _identity(card["word"]) == identity:
                return dict(card)
        return None

    def due_cards(self) -> list[dict[str, Any]]:
        return [dict(card) for card in self._words if not card["mastered"]]

    def add_card(self, word: str, details: Mapping[str, Any]) -> dict[str, Any]:
        """新增词条并立即保存；写盘失败时不留下半成品。"""

        identity = _identity(word)
        if not identity:
            raise ValueError("单词不能为空。")
        if self.find(identity) is not None:
            raise DuplicateWordError(f"单词“{word.strip()}”已经在词库中。")

        card: dict[str, Any] = {"word": identity}
        for field in _DETAIL_FIELDS:
            value = details.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"卡片字段“{field}”必须是非空字符串。")
            card[field] = value.strip()
        card["mastered"] = False

        self._words.append(card)
        try:
            self.save()
        except StorageError:
            self._words.pop()
            raise
        return dict(card)

    def mark_mastered(self, word: str) -> bool:
        """标记为已掌握并立即保存；返回是否发生了状态变化。"""

        card = self._find_record(word)
        if card["mastered"]:
            return False
        card["mastered"] = True
        try:
            self.save()
        except StorageError:
            card["mastered"] = False
            raise
        return True

    def reset_mastered(self) -> int:
        """清空全部掌握标记并立即保存；返回被清除标记的卡片数量。"""

        changed = [card for card in self._words if card["mastered"]]
        if not changed:
            return 0
        for card in changed:
            card["mastered"] = False
        try:
            self.save()
        except StorageError:
            for card in changed:
                card["mastered"] = True
            raise
        return len(changed)

    def save(self) -> None:
        """先写同目录临时文件，再原子替换正式词库。"""

        temp_path: Path | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                dir=self.path.parent,
                delete=False,
            ) as handle:
                temp_path = Path(handle.name)
                json.dump({"words": self._words}, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, self.path)
            temp_path = None
        except OSError as exc:
            raise StorageError(
                f"保存词库失败：{self.path}。请检查磁盘空间和写入权限。原因：{exc}"
            ) from exc
        finally:
            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def _find_record(self, word: str) -> dict[str, Any]:
        identity = _identity(word)
        for card in self._words:
            if _identity(card["word"]) == identity:
                return card
        raise WordNotFoundError(f"词库中没有单词“{word.strip()}”。")
