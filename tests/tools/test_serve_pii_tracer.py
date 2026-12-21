# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The PII-Tracer reference server's HTTP contract, with a fake model (no torch or transformers needed)."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import ThreadingHTTPServer
from typing import Any

import httpx
import pytest
import serve_pii_tracer

from anonymizer.engine.detection.backend import _extract_raw_entities


class _FakeTracer:
    def __init__(self) -> None:
        self.calls: list[tuple[str, float]] = []

    def detect(self, text: str, threshold: float) -> list[dict[str, Any]]:
        self.calls.append((text, threshold))
        start = text.find("Ann")
        return [{"text": "Ann", "label": "private_person", "start": start, "end": start + 3, "score": 0.97}]


@pytest.fixture
def server(request: pytest.FixtureRequest) -> Iterator[tuple[str, _FakeTracer]]:
    tracer = _FakeTracer()
    token = getattr(request, "param", None)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve_pii_tracer.make_handler(tracer, token))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}", tracer
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_chat_completion_returns_entities_the_detection_parser_reads(server: tuple[str, _FakeTracer]) -> None:
    url, tracer = server
    body = {"model": "x", "messages": [{"role": "user", "content": "Hi, Ann here."}], "labels": ["a"], "threshold": 0.4}

    reply = httpx.post(f"{url}/v1/chat/completions", json=body).json()

    content = reply["choices"][0]["message"]["content"]
    assert _extract_raw_entities(content) == [
        {"text": "Ann", "label": "private_person", "start": 4, "end": 7, "score": 0.97}
    ]
    assert tracer.calls == [("Hi, Ann here.", 0.4)]


def test_content_parts_are_joined() -> None:
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]}

    assert serve_pii_tracer.request_text(body) == "ab"
    assert serve_pii_tracer.request_text({}) == ""


def test_models_lists_the_pinned_revision(server: tuple[str, _FakeTracer]) -> None:
    url, _ = server

    data = httpx.get(f"{url}/v1/models").json()["data"]

    assert data == [{"id": serve_pii_tracer.MODEL_ID, "object": "model", "revision": serve_pii_tracer.MODEL_REVISION}]


@pytest.mark.parametrize("server", ["s3cret"], indirect=True)
def test_a_configured_token_is_required(server: tuple[str, _FakeTracer]) -> None:
    url, tracer = server
    body = {"messages": [{"role": "user", "content": "Ann"}]}

    assert httpx.post(f"{url}/v1/chat/completions", json=body).status_code == 401
    ok = httpx.post(f"{url}/v1/chat/completions", json=body, headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 200 and len(tracer.calls) == 1


def test_invalid_json_is_a_400(server: tuple[str, _FakeTracer]) -> None:
    url, _ = server

    reply = httpx.post(f"{url}/v1/chat/completions", content=b"{not json", headers={"Content-Type": "application/json"})

    assert reply.status_code == 400 and json.loads(reply.text) == {"error": "invalid request"}


def test_token_windows_keep_a_short_text_whole() -> None:
    offsets = [(i, i + 1) for i in range(10)]
    assert serve_pii_tracer.token_windows(offsets, 10, window=10, stride=5) == [(0, 10)]


def test_token_windows_overlap_by_half_and_reach_the_end() -> None:
    offsets = [(2 * i, 2 * i + 1) for i in range(25)]  # one-character tokens separated by spaces
    windows = serve_pii_tracer.token_windows(offsets, 49, window=10, stride=5)
    assert windows == [(0, 19), (10, 29), (20, 39), (30, 49)]
