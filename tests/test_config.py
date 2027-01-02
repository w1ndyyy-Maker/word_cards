from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import patch

from config import ConfigError, Settings


class SettingsTests(unittest.TestCase):
    def test_defaults(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            settings = Settings.from_env()
        self.assertEqual(settings.base_url, "http://127.0.0.1:11434")
        self.assertEqual(settings.model, "qwen2.5:1.5b-instruct")
        self.assertEqual(settings.timeout, 120.0)
        self.assertEqual(settings.data_file.name, "words.json")

    def test_environment_overrides(self) -> None:
        target = Path.cwd() / "temporary" / "cards.json"
        env = {
            "OLLAMA_BASE_URL": "http://localhost:12345/",
            "OLLAMA_MODEL": "qwen2.5:0.5b-instruct",
            "OLLAMA_TIMEOUT": "12.5",
            "WORD_CARDS_DATA": str(target),
        }
        with patch.dict(os.environ, env, clear=True):
            settings = Settings.from_env()
        self.assertEqual(settings.base_url, "http://localhost:12345")
        self.assertEqual(settings.model, "qwen2.5:0.5b-instruct")
        self.assertEqual(settings.timeout, 12.5)
        self.assertEqual(settings.data_file, target.resolve())

    def test_invalid_values_are_rejected(self) -> None:
        bad_values = [
            {"OLLAMA_BASE_URL": "127.0.0.1:11434"},
            {"OLLAMA_BASE_URL": "ftp://example.com"},
            {"OLLAMA_MODEL": ""},
            {"OLLAMA_TIMEOUT": "0"},
            {"OLLAMA_TIMEOUT": "-3"},
            {"OLLAMA_TIMEOUT": "inf"},
            {"OLLAMA_TIMEOUT": "abc"},
            {"WORD_CARDS_DATA": ""},
        ]
        for env in bad_values:
            with self.subTest(env=env):
                with patch.dict(os.environ, env, clear=True):
                    with self.assertRaises(ConfigError):
                        Settings.from_env()


if __name__ == "__main__":
    unittest.main()
