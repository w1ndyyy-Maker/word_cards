"""项目配置。

默认值面向课程要求中的本地 Ollama；需要换模型、调整超时或测试时，
可以用环境变量覆盖，无需修改源码。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen2.5:1.5b-instruct"
DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_DATA_FILE = BASE_DIR / "data" / "words.json"


class ConfigError(ValueError):
    """配置值不合法。"""


@dataclass(frozen=True)
class Settings:
    """一次运行使用的配置。"""

    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    timeout: float = DEFAULT_TIMEOUT_SECONDS
    data_file: Path = DEFAULT_DATA_FILE

    @classmethod
    def from_env(cls) -> "Settings":
        base_url = os.environ.get("OLLAMA_BASE_URL", DEFAULT_BASE_URL).strip().rstrip("/")
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ConfigError(
                "OLLAMA_BASE_URL 必须是 http:// 或 https:// 开头的完整地址，"
                "例如 http://127.0.0.1:11434。"
            )

        model = os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL).strip()
        if not model:
            raise ConfigError("OLLAMA_MODEL 不能为空。")

        timeout_text = os.environ.get("OLLAMA_TIMEOUT", str(DEFAULT_TIMEOUT_SECONDS)).strip()
        try:
            timeout = float(timeout_text)
        except ValueError as exc:
            raise ConfigError("OLLAMA_TIMEOUT 必须是大于 0 的数字，例如 120。") from exc
        if not timeout > 0 or timeout == float("inf"):
            raise ConfigError("OLLAMA_TIMEOUT 必须是大于 0 的有限数字。")

        data_text = os.environ.get("WORD_CARDS_DATA", str(DEFAULT_DATA_FILE)).strip()
        if not data_text:
            raise ConfigError("WORD_CARDS_DATA 不能为空。")
        data_file = Path(data_text).expanduser().resolve()

        return cls(
            base_url=base_url,
            model=model,
            timeout=timeout,
            data_file=data_file,
        )
