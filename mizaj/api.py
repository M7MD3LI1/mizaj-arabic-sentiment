"""Minimal HTTP API using only the Python standard library.

  GET  /health           -> {"status": "ok", ...}
  POST /predict          -> {"text": "..."}  returns label + probabilities

Run:  python -m mizaj serve --port 8000
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .model import load_model, predict_text


def make_handler(model):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 (stdlib naming)
            if self.path == "/health":
                self._send_json({"status": "ok", "labels": ["negative", "positive"]})
            else:
                self._send_json({"error": "not found"}, status=404)

        def do_POST(self):  # noqa: N802
            if self.path != "/predict":
                self._send_json({"error": "not found"}, status=404)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                text = payload["text"]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("text must be a non-empty string")
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send_json({"error": f"bad request: {exc}"}, status=400)
                return
            self._send_json(predict_text(model, text))

        def log_message(self, format, *args):  # keep console quiet
            pass

    return Handler


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    model = load_model()
    server = ThreadingHTTPServer((host, port), make_handler(model))
    print(f"listening on http://{host}:{port}  (POST /predict, GET /health)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
