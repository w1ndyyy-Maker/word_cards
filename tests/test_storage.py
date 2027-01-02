from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import storage
from storage import (
    DuplicateWordError,
    LibraryCorruptError,
    StorageError,
    WordLibrary,
)


def details(meaning: str = "苹果") -> dict[str, str]:
    return {
        "word": "ignored-by-storage",
        "phonetic": "/ˈæpəl/",
        "meaning": meaning,
        "example": "I eat an apple every day.",
        "tip": "an apple，不用 a apple。",
    }


class StorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "data" / "words.json"

    def reload(self) -> WordLibrary:
        return WordLibrary.load(self.path)

    def test_first_load_creates_directory_and_empty_library(self) -> None:
        library = self.reload()
        self.assertEqual(library.all_cards(), [])
        self.assertTrue(self.path.is_file())
        self.assertEqual(json.loads(self.path.read_text("utf-8")), {"words": []})

    def test_add_persists_utf8_and_all_fields(self) -> None:
        library = self.reload()
        card = library.add_card("Apple", details())
        self.assertEqual(card["word"], "apple")
        self.assertIs(card["mastered"], False)
        raw = self.path.read_text("utf-8")
        self.assertIn("苹果", raw)
        self.assertNotIn("\\u82f9", raw)
        self.assertEqual(self.reload().find("APPLE"), card)

    def test_duplicate_is_case_insensitive_and_file_is_unchanged(self) -> None:
        library = self.reload()
        library.add_card("apple", details())
        before = self.path.read_bytes()
        with self.assertRaises(DuplicateWordError):
            library.add_card("APPLE", details("另一个释义"))
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(len(library.all_cards()), 1)

    def test_invalid_details_do_not_change_library(self) -> None:
        library = self.reload()
        broken = details()
        broken["tip"] = ""
        with self.assertRaises(ValueError):
            library.add_card("apple", broken)
        self.assertEqual(library.all_cards(), [])
        self.assertEqual(self.reload().all_cards(), [])

    def test_mark_mastered_is_immediate_and_survives_reload(self) -> None:
        library = self.reload()
        library.add_card("apple", details())
        self.assertTrue(library.mark_mastered("APPLE"))
        self.assertIs(self.reload().find("apple")["mastered"], True)
        self.assertFalse(library.mark_mastered("apple"))

    def test_reset_only_clears_flags_and_survives_reload(self) -> None:
        library = self.reload()
        library.add_card("apple", details())
        library.add_card("banana", details("香蕉"))
        library.mark_mastered("apple")
        self.assertEqual(library.reset_mastered(), 1)
        reloaded = self.reload()
        self.assertEqual(len(reloaded.all_cards()), 2)
        self.assertEqual(reloaded.due_cards(), reloaded.all_cards())
        self.assertEqual(library.reset_mastered(), 0)

    def test_corrupt_json_is_reported_and_never_overwritten(self) -> None:
        self.path.parent.mkdir(parents=True)
        original = '{"words": [broken'
        self.path.write_text(original, encoding="utf-8")
        with self.assertRaises(LibraryCorruptError):
            self.reload()
        self.assertEqual(self.path.read_text("utf-8"), original)

    def test_invalid_schema_and_encoding_are_reported(self) -> None:
        cases = {
            "root-list": "[]",
            "missing-words": "{}",
            "not-object": '{"words": ["apple"]}',
            "missing-field": json.dumps(
                {"words": [{k: v for k, v in details().items() if k != "tip"} | {"word": "apple", "mastered": False}]},
                ensure_ascii=False,
            ),
            "bad-mastered": json.dumps(
                {"words": [details() | {"word": "apple", "mastered": 1}]},
                ensure_ascii=False,
            ),
            "duplicate": json.dumps(
                {"words": [details() | {"word": "apple", "mastered": False}] * 2},
                ensure_ascii=False,
            ),
        }
        self.path.parent.mkdir(parents=True)
        for name, text in cases.items():
            with self.subTest(case=name):
                self.path.write_text(text, encoding="utf-8")
                with self.assertRaises(LibraryCorruptError):
                    self.reload()
                self.assertEqual(self.path.read_text("utf-8"), text)

        raw = b"\xff\xfe\x00bad"
        self.path.write_bytes(raw)
        with self.assertRaises(LibraryCorruptError):
            self.reload()
        self.assertEqual(self.path.read_bytes(), raw)

    def test_failed_save_rolls_back_add_mark_and_reset(self) -> None:
        library = self.reload()
        library.add_card("apple", details())
        before = self.path.read_bytes()

        with patch.object(storage.os, "replace", side_effect=OSError("disk full")):
            with self.assertRaises(StorageError):
                library.add_card("banana", details("香蕉"))
        self.assertIsNone(library.find("banana"))
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(
            [p.name for p in self.path.parent.iterdir() if p.suffix == ".tmp"], []
        )

        with patch.object(storage.os, "replace", side_effect=OSError("disk full")):
            with self.assertRaises(StorageError):
                library.mark_mastered("apple")
        self.assertIs(library.find("apple")["mastered"], False)
        self.assertEqual(self.path.read_bytes(), before)

        library.mark_mastered("apple")
        before_reset = self.path.read_bytes()
        with patch.object(storage.os, "replace", side_effect=OSError("disk full")):
            with self.assertRaises(StorageError):
                library.reset_mastered()
        self.assertIs(library.find("apple")["mastered"], True)
        self.assertEqual(self.path.read_bytes(), before_reset)

    def test_unwritable_parent_is_a_storage_error(self) -> None:
        blocked = Path(self.temp.name) / "not-a-directory"
        blocked.write_text("file", encoding="utf-8")
        with self.assertRaises(StorageError):
            WordLibrary.load(blocked / "words.json")


if __name__ == "__main__":
    unittest.main()
