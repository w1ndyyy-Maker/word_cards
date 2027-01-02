"""测试用的模拟 Ollama HTTP 服务。"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable


@dataclass
class FakeReply:
    status: int = 200
    body: Any = None
    delay: float = 0.0


def chat_reply(content: str) -> dict[str, Any]:
    return {
        "model": "fake-model",
        "message": {"role": "assistant", "content": content},
        "done": True,
    }


def card_reply(card: dict[str, Any]) -> dict[str, Any]:
    return chat_reply(json.dumps(card, ensure_ascii=False))


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class FakeOllama:
    """只实现 /api/chat 的本地假服务，记录实际收到的请求。"""

    def __init__(
        self,
        reply: FakeReply | None = None,
        responder: Callable[[dict[str, Any] | None], FakeReply] | None = None,
    ) -> None:
        self.reply = reply or FakeReply(body=chat_reply("{}"))
        self.responder = responder
        self.requests: list[tuple[str, dict[str, Any] | None]] = []
        self._server: _Server | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        if self._server is None:
            raise RuntimeError("假服务尚未启动。")
        port = self._server.server_address[1]
        return f"http://127.0.0.1:{port}"

    def __enter__(self) -> "FakeOllama":
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    length = 0
                raw = self.rfile.read(length)
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    payload = None
                owner.requests.append((self.path, payload))

                reply = (
                    owner.responder(payload)
                    if owner.responder is not None
                    else owner.reply
                )
                if reply.delay:
                    time.sleep(reply.delay)

                if isinstance(reply.body, bytes):
                    data = reply.body
                elif isinstance(reply.body, str):
                    data = reply.body.encode("utf-8")
                else:
                    data = json.dumps(reply.body, ensure_ascii=False).encode("utf-8")

                try:
                    self.send_response(reply.status)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

            def log_message(self, format: str, *args: Any) -> None:
                pass

        self._server = _Server(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2)
