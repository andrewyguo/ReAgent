"""A stand-in for the Qwen server's OpenAI-compatible API, for tests: it answers each chat request
from a function of the request and records every request it gets."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4"


class StubLLM:
    def __init__(self, answer):
        """`answer(body) -> (status, content, finish_reason)` for each /chat/completions body."""
        self.answer = answer
        self.requests: list[dict] = []
        self._server = None

    def __enter__(self):
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, payload):
                data = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path.rstrip("/") == "/v1/models":
                    self._send(200, {"data": [{"id": MODEL, "max_model_len": 32768}]})
                else:
                    self._send(404, {})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
                stub.requests.append(body)
                status, content, finish = stub.answer(body)
                if status != 200:
                    self._send(status, {"error": content})
                    return
                self._send(200, {"choices": [{"message": {"content": content}, "finish_reason": finish}],
                                 "usage": {"prompt_tokens": 100, "completion_tokens": 20}})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
