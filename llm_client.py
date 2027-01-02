"""调用 Ollama，并严格校验单词卡返回格式。"""

from __future__ import annotations

import json
import re
import socket
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


CARD_FIELDS = ("word", "phonetic", "meaning", "example", "tip")
_PLACEHOLDERS = {
    "无",
    "没有",
    "暂无",
    "暂无内容",
    "不适用",
    "不详",
    "n/a",
    "na",
    "none",
    "null",
    "-",
    "—",
    "...",
}
_NON_MEANING_FIELDS = ("phonetic", "example", "tip")


class LLMError(Exception):
    """所有模型相关错误的基类。"""


class LLMServiceError(LLMError):
    """服务未启动、无法连接，或返回 HTTP 错误。"""


class LLMTimeoutError(LLMError):
    """等待模型响应超时。"""


class LLMResponseError(LLMError):
    """模型返回的数据不符合约定。"""


def build_prompt(word: str) -> str:
    """构造固定字段、固定输出类型的提示词。"""

    return (
        "你是一位严谨的英语词汇老师。请为下面的英文单词制作一张单词卡。\n"
        f"目标单词：{word}\n\n"
        "只输出一个 JSON 对象，不要输出 Markdown 代码块、解释或其他文字。\n"
        "JSON 必须包含且只包含以下五个字段，每个字段的值都是非空字符串：\n"
        '{"word":"目标单词","phonetic":"音标","meaning":"中文释义",'
        '"example":"一个简单英文例句","tip":"一条易混或用法提醒"}\n\n'
        "格式示例（仅用于说明格式，必须把全部内容替换成目标单词的卡片）：\n"
        '{"word":"tea","phonetic":"/tiː/","meaning":"茶","example":"She drinks a cup of tea.",'
        '"tip":"a cup of tea（一杯茶）"}\n\n'
        "字段要求：\n"
        "1. word：目标单词本身。\n"
        "2. phonetic：准确的国际音标，用 / / 包围。\n"
        "3. meaning：简洁的中文释义。\n"
        "4. example：只写一个语法正确、简单自然的英文例句，必须包含目标单词本身，"
        "不要改变词形。\n"
        "5. tip：只写一个常见英文固定搭配或短语，并在后面的中文括号里解释意思，"
        "格式为“英文搭配（中文解释）”。不要比较其他单词，不要罗列词性，"
        "不要讲语法规则。tip 必须写出具体内容，禁止写“无”“暂无”“N/A”等占位。\n"
        "每个字段都必须有实际内容，不能留空，也不能用“无”“N/A”等占位。"
    )


def _error_detail(raw: bytes) -> str:
    """从 Ollama 的错误响应中提取一小段可读信息。"""

    text = raw.decode("utf-8", errors="replace").strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict) and isinstance(payload.get("error"), str):
        text = payload["error"]
    text = " ".join(text.split())
    return text[:160]


class OllamaClient:
    """Ollama /api/chat 的最小客户端。"""

    def __init__(self, base_url: str, model: str, timeout: float = 120.0) -> None:
        if not base_url.strip():
            raise ValueError("Ollama 地址不能为空。")
        if not model.strip():
            raise ValueError("模型名称不能为空。")
        if not timeout > 0 or timeout == float("inf"):
            raise ValueError("请求超时必须大于 0。")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.endpoint = f"{self.base_url}/api/chat"

    def generate_card(self, word: str) -> dict[str, str]:
        """请求模型生成一张卡片，成功时只返回五个约定字段。"""

        requested_word = word.strip()
        if not requested_word:
            raise ValueError("要生成的单词不能为空。")

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": build_prompt(requested_word)}],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0},
        }
        request = Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )

        try:
            with urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
        except HTTPError as exc:
            try:
                try:
                    detail = _error_detail(exc.read())
                except OSError:
                    detail = ""
            finally:
                exc.close()
            if exc.code == 404:
                message = (
                    f"Ollama 找不到模型“{self.model}”（HTTP 404）。"
                    f"请先执行 ollama pull {self.model}。"
                )
            else:
                message = f"Ollama 返回 HTTP {exc.code}，本次生成失败。"
            if detail:
                message += f" 服务信息：{detail}"
            raise LLMServiceError(message) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise LLMTimeoutError(
                f"等待 Ollama 响应超过 {self.timeout:g} 秒，请稍后重试，"
                "或在 config.py / OLLAMA_TIMEOUT 中调大超时。"
            ) from exc
        except URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise LLMTimeoutError(
                    f"等待 Ollama 响应超过 {self.timeout:g} 秒，请稍后重试，"
                    "或在 config.py / OLLAMA_TIMEOUT 中调大超时。"
                ) from exc
            raise LLMServiceError(
                "无法连接 Ollama 服务。请确认已安装并启动 Ollama，且地址与端口正确。"
            ) from exc
        except OSError as exc:
            raise LLMServiceError(
                "无法连接 Ollama 服务。请确认已安装并启动 Ollama，且地址与端口正确。"
            ) from exc
        except ValueError as exc:
            raise LLMServiceError(
                "Ollama 地址无效，请检查 config.py 或 OLLAMA_BASE_URL。"
            ) from exc

        return self._parse_envelope(raw, requested_word)

    def _parse_envelope(self, raw: bytes, requested_word: str) -> dict[str, str]:
        try:
            envelope: Any = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LLMResponseError("Ollama 返回的数据无法解析，生成失败。") from exc

        if not isinstance(envelope, dict):
            raise LLMResponseError("Ollama 返回的数据结构不正确，生成失败。")
        message = envelope.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise LLMResponseError("Ollama 响应中缺少模型回复内容，生成失败。")

        return self._parse_card(message["content"], requested_word)

    def _parse_card(self, content: str, requested_word: str) -> dict[str, str]:
        try:
            card: Any = json.loads(content.strip())
        except json.JSONDecodeError as exc:
            raise LLMResponseError("模型没有返回有效的 JSON 单词卡，本次结果未保存。") from exc
        if not isinstance(card, dict):
            raise LLMResponseError("模型返回的单词卡不是 JSON 对象，本次结果未保存。")

        bad_fields = [
            field
            for field in CARD_FIELDS
            if not isinstance(card.get(field), str) or not card[field].strip()
        ]
        if bad_fields:
            names = "、".join(bad_fields)
            raise LLMResponseError(
                f"模型返回的单词卡缺少字段或字段为空（{names}），本次结果未保存。"
            )

        cleaned = {field: card[field].strip() for field in CARD_FIELDS}
        placeholders = [
            field
            for field in _NON_MEANING_FIELDS
            if cleaned[field].casefold().rstrip("。.!！") in _PLACEHOLDERS
        ]
        if placeholders:
            names = "、".join(placeholders)
            raise LLMResponseError(
                f"模型返回的单词卡把字段“{names}”写成了空泛占位内容，本次结果未保存。"
            )
        example_word = re.escape(requested_word.casefold())
        if not re.search(
            rf"(?<![a-z]){example_word}(?![a-z])",
            cleaned["example"].casefold(),
        ):
            raise LLMResponseError(
                f"模型返回的例句没有包含目标单词“{requested_word}”，本次结果未保存。"
            )
        if cleaned["word"].casefold() != requested_word.casefold():
            raise LLMResponseError(
                f"模型返回的单词“{cleaned['word']}”与请求的“{requested_word}”不一致，"
                "本次结果未保存。"
            )
        return cleaned
