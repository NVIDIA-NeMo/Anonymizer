# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reference server for perplexity-ai/PII-Tracer as an additional entity detector.

Answers the same OpenAI-compatible chat contract as the GLiNER2 server: ``POST /v1/chat/completions`` with the text
in the last message returns ``{"entities": [{text, label, start, end, score}]}`` as the assistant content, and
``GET /v1/models`` lists the model. ``labels`` in the request is ignored (PII-Tracer has a fixed taxonomy; the
detection workflow maps its labels to Anonymizer's), ``threshold`` filters span scores.

Loads a pinned revision with ``trust_remote_code`` (the repository's ``modeling_pii_masking.py``); review that file
before changing the revision. Texts longer than 1,024 tokens are split into 1,024-token windows that overlap by half:
recall falls as inputs grow, even within the model's 4,096-token limit, and short windows recover it. Requires ``torch`` and ``transformers>=5.2``; standard library otherwise.

    python tools/serve_pii_tracer.py --host 127.0.0.1 --port 8002 [--device cuda]

Set ``ANONYMIZER_PII_TRACER_TOKEN`` to require ``Authorization: Bearer <token>``.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Protocol

MODEL_ID = "perplexity-ai/PII-Tracer"
MODEL_REVISION = "d25c16f2e57e321f6d2527715c01df9112f956f5"
TOKEN_ENV = "ANONYMIZER_PII_TRACER_TOKEN"
WINDOW, STRIDE = 1024, 512  # tokens per window, tokens between window starts
MAX_BODY_BYTES = 16 * 1024 * 1024


class Detector(Protocol):
    def detect(self, text: str, threshold: float) -> list[dict[str, Any]]: ...


class PiiTracer:
    """The loaded model; calls are serialized because one GPU model serves every request."""

    def __init__(self, device: str) -> None:
        from transformers import AutoModel

        self._model = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION, trust_remote_code=True)
        self._model = self._model.to(device).eval()
        self._lock = threading.Lock()

    def detect(self, text: str, threshold: float) -> list[dict[str, Any]]:
        offsets = self._model.tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]
        windows = token_windows(offsets, len(text))
        best: dict[tuple[int, int, str], float] = {}
        with self._lock:
            for start, end in windows:
                spans, _ = self._model.predict(text[start:end])
                for span in spans:
                    key = (span.start + start, span.end + start, span.label)
                    best[key] = max(float(span.score), best.get(key, float("-inf")))
        return [
            {"text": text[s:e], "label": label, "start": s, "end": e, "score": score}
            for (s, e, label), score in sorted(best.items())
            if score >= threshold
        ]


def token_windows(
    offsets: list[tuple[int, int]], text_length: int, window: int = WINDOW, stride: int = STRIDE
) -> list[tuple[int, int]]:
    """Character ranges of overlapping token windows; the whole text when it fits in one window."""
    if len(offsets) <= window:
        return [(0, text_length)]
    windows = []
    for first in range(0, len(offsets), stride):
        last = min(first + window, len(offsets)) - 1
        windows.append((offsets[first][0], offsets[last][1]))
        if last == len(offsets) - 1:
            break
    return windows


def request_text(body: dict[str, Any]) -> str:
    """The text to scan: the content of the last message, with content parts joined."""
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages or not isinstance(messages[-1], dict):
        return ""
    content = messages[-1].get("content", "")
    if isinstance(content, list):
        return "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return str(content)


def make_handler(tracer: Detector, token: str | None) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return None  # request lines may carry nothing sensitive, but keep the server quiet like the GLiNER one

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self) -> bool:
            if token is None:
                return True
            given = self.headers.get("Authorization", "")
            return hmac.compare_digest(given, f"Bearer {token}")

        def do_GET(self) -> None:
            if not self._authorized():
                return self._send(401, {"error": "unauthorized"})
            if self.path.rstrip("/") != "/v1/models":
                return self._send(404, {"error": "not found"})
            self._send(
                200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "revision": MODEL_REVISION}]}
            )

        def do_POST(self) -> None:
            if not self._authorized():
                return self._send(401, {"error": "unauthorized"})
            if self.path.rstrip("/") != "/v1/chat/completions":
                return self._send(404, {"error": "not found"})
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY_BYTES:
                return self._send(413, {"error": "request too large"})
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                threshold = float(body.get("threshold", 0.0))
            except (ValueError, TypeError):
                return self._send(400, {"error": "invalid request"})
            entities = tracer.detect(request_text(body), threshold)
            self._send(
                200,
                {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": MODEL_ID,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": json.dumps({"entities": entities})},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                },
            )

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--device", default="cuda", help="torch device, e.g. cuda, mps or cpu")
    args = parser.parse_args()
    server = ThreadingHTTPServer(
        (args.host, args.port), make_handler(PiiTracer(args.device), os.environ.get(TOKEN_ENV))
    )
    print(f"PII-Tracer serving {MODEL_ID}@{MODEL_REVISION[:7]} on http://{args.host}:{args.port}/v1", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
