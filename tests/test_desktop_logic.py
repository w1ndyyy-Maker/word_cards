from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from desktop_logic import (
    ImportFileError,
    filter_cards,
    pick_review_card,
    read_import_plan,
    summarize_results,
)


class FirstChoiceRng:
    def __init__(self) -> None:
        self.pools: list[list[str]] = []

    def choice(self, cards: list[dict]) -> dict:
        self.pools.append([card["word"] for card in cards])
        return cards[0]


class DesktopLogicTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_import_plan_classifies_blank_invalid_and_valid_lines(self) -> None:
        path = self.root / "清单.txt"
        path.write_text("\nApple\n苹果\n\nbanana\nwell-known\n", encoding="utf-8-sig")
        plan = read_import_plan(f'"{path}"')
        self.assertEqual(plan.entries, (
            type(plan.entries[0])(2, "Apple", "apple"),
            type(plan.entries[0])(5, "banana", "banana"),
            type(plan.entries[0])(6, "well-known", "well-known"),
        ))
        self.assertEqual(plan.invalid_lines, ((3, "苹果"),))
        self.assertEqual(plan.blank_lines, 2)

    def test_import_blank_only_and_bad_paths(self) -> None:
        blank = self.root / "blank.txt"
        blank.write_text("\n \r\n\t\n", encoding="utf-8")
        invalid_only = self.root / "invalid.txt"
        invalid_only.write_text("苹果\n香蕉\n", encoding="utf-8")
        wrong_suffix = self.root / "words.csv"
        wrong_suffix.write_text("apple\n", encoding="utf-8")

        plan = read_import_plan(str(invalid_only))
        self.assertEqual(plan.entries, ())
        self.assertEqual(len(plan.invalid_lines), 2)
        for path, expected in [
            (blank, "只有空行"),
            (self.root / "missing.txt", "找不到"),
            (wrong_suffix, "必须是 .txt"),
            (self.root, "必须是 .txt"),
        ]:
            with self.subTest(path=path):
                with self.assertRaises(ImportFileError) as caught:
                    read_import_plan(str(path))
                self.assertIn(expected, str(caught.exception))

    def test_review_pick_avoids_current_when_alternative_exists(self) -> None:
        cards = [
            {"word": "apple"},
            {"word": "banana"},
            {"word": "cherry"},
        ]
        rng = FirstChoiceRng()
        chosen = pick_review_card(cards, "apple", rng)
        self.assertEqual(chosen["word"], "banana")
        self.assertEqual(rng.pools[-1], ["banana", "cherry"])
        self.assertEqual(pick_review_card(cards[1:2], "banana", rng)["word"], "banana")
        self.assertIsNone(pick_review_card([], None, rng))

    def test_filter_and_summary(self) -> None:
        cards = [
            {"word": "apple", "meaning": "苹果", "mastered": True},
            {"word": "banana", "meaning": "香蕉", "mastered": False},
            {"word": "environment", "meaning": "环境", "mastered": False},
        ]
        self.assertEqual([c["word"] for c in filter_cards(cards, "", "未掌握")], ["banana", "environment"])
        self.assertEqual([c["word"] for c in filter_cards(cards, "苹", "全部")], ["apple"])
        self.assertEqual([c["word"] for c in filter_cards(cards, "IRON", "全部")], ["environment"])
        self.assertEqual(filter_cards(cards, "", "已掌握")[0]["word"], "apple")
        self.assertEqual(
            summarize_results(
                success=2,
                duplicates=1,
                invalid=1,
                format_failures=0,
                blank_lines=3,
                unprocessed=2,
            ),
            "成功 2，重复跳过 1，无效 1，模型返回不合格 0，空行忽略 3，中止后未处理 2",
        )


if __name__ == "__main__":
    unittest.main()
