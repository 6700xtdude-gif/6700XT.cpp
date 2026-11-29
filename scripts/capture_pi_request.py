"""Capture pi's raw /v1/chat/completions body without loading the model.

Diagnostic proxy: binds the idle n22_serve port (8199 by default), answers the
health/models probes, saves every POST body verbatim, and returns a canned SSE
reply so pi exits normally. No GPU work is performed.

Usage:
    python scripts/capture_pi_request.py [port] [outfile]
"""

import json
import sys
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8199
OUTFILE = sys.argv[2] if len(sys.argv) > 2 else "reports/pi_request_capture_2026-11-28.json"


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Capture(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        print(f"[capture {stamp()}] " + (fmt % args), flush=True)

    def _send(self, code, payload, ctype="application/json"):
        raw = payload.encode("utf-8") if isinstance(payload, str) else payload
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path.startswith("/health"):
            self._send(200, '{"status":"ok","busy":false,"engine":"capture"}')
        elif self.path.startswith("/v1/models"):
            self._send(
                200,
                '{"object":"list","data":[{"id":"taylormade-qwen38-flash-next",'
                '"object":"model","owned_by":"6700XT"}]}',
            )
        else:
            self._send(404, '{"error":"not found"}')

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(n).decode("utf-8", "replace")
        print(
            f"[capture {stamp()}] POST {self.path} bytes={len(body)} "
            f"keys={list(json.loads(body).keys()) if body else []}",
            flush=True,
        )
        with open(OUTFILE, "w", encoding="utf-8") as f:
            f.write(body)

        try:
            obj = json.loads(body)
            summary = {
                "captured_at_utc": stamp(),
                "top_level_keys": list(obj.keys()),
                "flags": {
                    k: obj.get(k)
                    for k in (
                        "stream",
                        "temperature",
                        "max_tokens",
                        "enable_thinking",
                        "chat_template",
                        "reasoning_effort",
                        "top_p",
                    )
                    if k in obj
                },
                "tools": obj.get("tools"),
                "messages": [
                    {
                        "index": i,
                        "role": m.get("role"),
                        "extra_keys": [k for k in m.keys() if k not in ("role", "content")],
                        "content_len": len(m.get("content") or ""),
                        "content_head": (m.get("content") or "")[:400],
                        "content_tail": (m.get("content") or "")[-600:],
                    }
                    for i, m in enumerate(obj.get("messages", []))
                ],
            }
            with open(OUTFILE + ".summary.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
        except Exception as exc:  # keep the capture even if parsing fails
            print(f"[capture] summary failed: {exc}", flush=True)

        if not self.path.startswith("/v1/chat/completions"):
            self._send(404, '{"error":"not found"}')
            return

        chunk = (
            '{"id":"chatcmpl-capture","object":"chat.completion.chunk","created":0,'
            '"model":"taylormade-qwen38-flash-next","choices":[{"index":0,'
            '"delta":{"role":"assistant","content":"captured"},"finish_reason":null}]}'
        )
        done = (
            '{"id":"chatcmpl-capture","object":"chat.completion.chunk","created":0,'
            '"model":"taylormade-qwen38-flash-next","choices":[{"index":0,'
            '"delta":{},"finish_reason":"stop"}]}'
        )
        usage_chunk = (
            '{"id":"chatcmpl-capture","object":"chat.completion.chunk","created":0,'
            '"model":"taylormade-qwen38-flash-next","choices":[],'
            '"usage":{"prompt_tokens":884,"completion_tokens":1,"total_tokens":885}}'
        )
        self._send(
            200,
            f"data: {chunk}\n\ndata: {done}\n\ndata: {usage_chunk}\n\ndata: [DONE]\n\n",
            ctype="text/event-stream",
        )


if __name__ == "__main__":
    print(f"[capture] listening on 0.0.0.0:{PORT} -> {OUTFILE}", flush=True)
    HTTPServer(("0.0.0.0", PORT), Capture).serve_forever()
