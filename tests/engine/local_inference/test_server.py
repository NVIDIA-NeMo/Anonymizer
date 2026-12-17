# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import gc
import hashlib
import json
import os
import re
import socket
import sys
import threading
import types
import weakref
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request as StarletteRequest

from anonymizer.engine.local_inference.gliner2 import MODEL_ID, MODEL_REVISION, backend, server
from anonymizer.engine.local_inference.gliner2.backend import LoadedModel
from anonymizer.engine.local_inference.gliner2.contract import DetectionRequest, GlinerEntity, Label, WireSpan


def _entity(text: str, label: str = "pii", score: float = 0.9) -> GlinerEntity:
    return GlinerEntity(span=WireSpan(0, len(text)), label=Label(label), text=text, score=score)


def _loaded() -> LoadedModel:
    return LoadedModel(model=cast(Any, object()), device="cpu", dtype="float32", attention="standard")


def test_main_serves_an_inherited_listener(monkeypatch: pytest.MonkeyPatch) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(socket.SOMAXCONN)
        inherited_fd = os.dup(listener.fileno())
        observed_address: list[tuple[str, int]] = []
        runner = Mock()
        runner.run.side_effect = lambda *, sockets: observed_address.append(sockets[0].getsockname())
        monkeypatch.setattr(sys, "argv", ["server", "--fd", str(inherited_fd)])

        with (
            patch.object(server.uvicorn, "Config", return_value=Mock()),
            patch.object(server.uvicorn, "Server", return_value=runner),
        ):
            server.main()

        assert observed_address == [listener.getsockname()]


def test_dispatch_skips_cancelled_future_without_affecting_live_job() -> None:
    async def run_dispatch() -> None:
        detector = server.BatchDetector()
        loop = asyncio.get_running_loop()
        cancelled = loop.create_future()
        cancelled.cancel()
        live = loop.create_future()
        params = server.DetectParams(
            labels=("first_name",),
            threshold=0.3,
            chunk_length=384,
            overlap=128,
            flat_ner=False,
            inference_batch_size=8,
        )
        jobs = [
            server.DetectJob(text="cancelled", params=params, future=cancelled),
            server.DetectJob(text="live", params=params, future=live),
        ]
        expected = [[_entity("Alice")], [_entity("Bob")]]

        with patch.object(server, "detect_entities_for_texts", return_value=expected):
            await detector._dispatch(jobs, cast(Any, object()))

        assert cancelled.cancelled()
        assert live.result() == expected[1]
        detector._executor.shutdown(wait=True)

    asyncio.run(run_dispatch())


def test_models_requires_token_and_reports_checkpoint_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(server.TOKEN_ENV, "secret")
    client = TestClient(server.app, raise_server_exceptions=False)
    unauthorized = client.get("/v1/models")
    with patch.object(server, "loaded", _loaded()):
        authorized = client.get("/v1/models", headers={"Authorization": "Bearer secret"})
    assert unauthorized.status_code == 401
    assert authorized.status_code == 200
    metadata = authorized.json()["data"][0]
    assert metadata["id"] == MODEL_ID
    assert metadata["revision"] == MODEL_REVISION


@pytest.mark.parametrize(
    ("chunk_options", "expected_window"),
    [({}, (128, 32)), ({"chunk_length": 256, "overlap": 64}, (256, 64))],
)
def test_chat_completion_returns_anonymizer_entity_contract(
    monkeypatch: pytest.MonkeyPatch, chunk_options: dict[str, int], expected_window: tuple[int, int]
) -> None:
    monkeypatch.setenv(server.TOKEN_ENV, "secret")
    entities = [_entity("Alice", label="first_name", score=0.9)]
    with (
        patch.object(server, "loaded", _loaded()),
        patch.object(server.detector, "detect", AsyncMock(return_value=entities)) as detect,
    ):
        client = TestClient(server.app, raise_server_exceptions=False)
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer secret"},
            json={
                "model": MODEL_ID,
                "messages": [{"role": "user", "content": "Alice"}],
                "labels": ["first_name"],
                **chunk_options,
            },
        )
    assert response.status_code == 200
    content = json.loads(response.json()["choices"][0]["message"]["content"])
    assert content == {"entities": [{"text": "Alice", "label": "first_name", "start": 0, "end": 5, "score": 0.9}]}
    assert detect.await_args is not None
    params = detect.await_args.args[1]
    assert (params.chunk_length, params.overlap) == expected_window


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b"[]",
        b'{"threshold": "high"}',
        b'{"chunk_length": null}',
        b'{"labels": "name"}',
    ],
)
def test_malformed_detection_request_is_rejected_with_422(monkeypatch: pytest.MonkeyPatch, body: bytes) -> None:
    monkeypatch.setenv(server.TOKEN_ENV, "secret")
    with patch.object(server, "loaded", _loaded()), patch.object(server.detector, "detect", AsyncMock()) as detect:
        client = TestClient(server.app, raise_server_exceptions=False)
        unauthorized = client.post("/v1/chat/completions", content=body)
        response = client.post("/v1/chat/completions", headers={"Authorization": "Bearer secret"}, content=body)
    assert unauthorized.status_code == 401
    assert response.status_code == 422
    detect.assert_not_awaited()


def test_detection_request_reads_text_from_the_last_message_and_ignores_unknown_keys() -> None:
    request = DetectionRequest.model_validate(
        {
            "messages": [
                {"role": "system", "content": "ignored"},
                {"role": "user", "content": [{"type": "text", "text": "Alice "}, {"text": "Smith"}]},
            ],
            "labels": ["name", 3],
            "max_tokens": 5,
        }
    )
    assert request.text() == "Alice Smith"
    assert request.labels == ["name", "3"]
    assert DetectionRequest.model_validate({"messages": "nope"}).text() == ""


def test_default_inference_batch_size_is_32() -> None:
    assert DetectionRequest().batch_size == 32


def test_launch_ownership_constants_match_the_managed_tool_contract() -> None:
    from inference_service_compiler import backends, launch_ownership, models

    assert server.LAUNCH_TOKEN_ENVIRONMENT_VARIABLE == "ANONYMIZER_INFERENCE_LAUNCH_TOKEN"
    assert server.LAUNCH_OWNERSHIP_HEADER == "X-Anonymizer-Launch-Token"
    assert server.LAUNCH_OWNERSHIP_PATH == "/_anonymizer/launch-ownership"
    assert server.LAUNCH_OWNERSHIP_PROOF_FIELD == "launch_token_sha256"
    for constant in (
        "LAUNCH_TOKEN_ENVIRONMENT_VARIABLE",
        "LAUNCH_OWNERSHIP_HEADER",
        "LAUNCH_OWNERSHIP_PATH",
        "LAUNCH_OWNERSHIP_PROOF_FIELD",
    ):
        assert getattr(server, constant) == getattr(launch_ownership, constant), constant
    assert models.GLINER2_MODEL_ID == MODEL_ID
    assert backends.GLINER2_TOKEN_ENV == server.TOKEN_ENV
    assert backends.GLINER2_DEVICE_ENV == server.DEVICE_ENV


def test_launch_ownership_proves_the_inherited_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(server.TOKEN_ENV, "api-secret")
    monkeypatch.setenv(server.LAUNCH_TOKEN_ENVIRONMENT_VARIABLE, "launch-secret")
    client = TestClient(server.app, raise_server_exceptions=False)
    path = server.LAUNCH_OWNERSHIP_PATH
    header = server.LAUNCH_OWNERSHIP_HEADER

    right = client.get(path, headers={header: "launch-secret"})
    wrong = client.get(path, headers={header: "other"})
    missing = client.get(path)

    assert right.status_code == 200
    assert right.json() == {"launch_token_sha256": hashlib.sha256(b"launch-secret").hexdigest()}
    assert (wrong.status_code, wrong.json()) == (404, {"detail": "not found"})
    assert (missing.status_code, missing.json()) == (404, {"detail": "not found"})
    assert client.get("/v1/models", headers={header: "launch-secret"}).status_code == 401


def test_launch_ownership_is_not_found_without_a_launch_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(server.LAUNCH_TOKEN_ENVIRONMENT_VARIABLE, raising=False)
    client = TestClient(server.app, raise_server_exceptions=False)
    response = client.get(server.LAUNCH_OWNERSHIP_PATH, headers={server.LAUNCH_OWNERSHIP_HEADER: ""})
    assert (response.status_code, response.json()) == (404, {"detail": "not found"})


_SECRET_TEXT = "Alice Smith keeps the ledger at 12 Quay Street"


class OutOfMemoryError(RuntimeError):
    """Stands in for torch's out-of-memory error, which the server matches by class name."""


class _Activation:
    """A weakref-able stand-in for the tensors alive in the failing forward pass."""


def _split_words(text: str, lower: bool = True) -> Iterator[tuple[str, int, int]]:
    start = 0
    for word in text.split():
        start = text.index(word, start)
        yield word.lower() if lower else word, start, start + len(word)
        start += len(word)


class _FailingModel:
    def __init__(self, make_error: Callable[[], Exception]) -> None:
        self.make_error = make_error
        self.processor = SimpleNamespace(word_splitter=_split_words)
        self.activations: list[weakref.ref[_Activation]] = []

    def batch_extract_entities(self, texts: list[str], labels: list[str], **options: object) -> list[object]:
        activation = _Activation()
        self.activations.append(weakref.ref(activation))
        raise self.make_error()  # Not bound to a local: real model code holds no reference to its own error.


_ERRORS: list[tuple[str, Callable[[], Exception], int]] = [
    ("cuda", lambda: OutOfMemoryError("CUDA out of memory. Tried to allocate 2.51 GiB"), 503),
    (
        "cpu-allocator",
        lambda: RuntimeError(
            "[enforce fail at alloc_cpu.cpp:121] data. DefaultCPUAllocator: can't allocate memory: "
            "you tried to allocate 2696462336 bytes. Error code 12 (Cannot allocate memory)"
        ),
        503,
    ),
    ("other", lambda: RuntimeError("boom"), 500),
    ("invalid", lambda: ValueError("Unexpected GLiNER2 batch result shape."), 422),
]


@pytest.mark.parametrize(
    ("make_error", "status"), [(make, status) for _, make, status in _ERRORS], ids=[e[0] for e in _ERRORS]
)
def test_failed_detection_frees_its_memory_and_answers_without_request_text(
    monkeypatch: pytest.MonkeyPatch, make_error: Callable[[], Exception], status: int
) -> None:
    monkeypatch.delenv(server.TOKEN_ENV, raising=False)
    model = _FailingModel(make_error)
    loaded = LoadedModel(model=cast(Any, model), device="cpu", dtype="float32", attention="standard")
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        with (
            patch.object(server, "resolve_device", return_value="cpu"),
            patch.object(server, "load_model", return_value=loaded),
            patch.object(server, "build_budget", return_value=None),
            patch.object(server, "_release_device_memory", create=True) as release,
            patch.object(server, "detector", server.BatchDetector()),
            TestClient(server.app, raise_server_exceptions=False) as client,
        ):
            response = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": _SECRET_TEXT}], "labels": ["first_name"]},
            )
            assert response.status_code == status
            assert _SECRET_TEXT not in response.text
            assert "Alice" not in response.text
            assert len(model.activations) == 1
            assert model.activations[0]() is None, "the failing frame's activations outlived the request"
            detail = response.json()["detail"]
            if status == 503:
                assert "memory" in detail
                release.assert_called_once_with("cpu")
            else:
                release.assert_not_called()
            if status == 500:
                assert "RuntimeError" in detail
                assert "boom" not in detail
    finally:
        if gc_was_enabled:
            gc.enable()


@pytest.mark.parametrize("make_error", [make for _, make, _ in _ERRORS], ids=[e[0] for e in _ERRORS])
def test_dispatch_gives_futures_a_fresh_exception_without_a_traceback(make_error: Callable[[], Exception]) -> None:
    raised: list[Exception] = []

    def make_and_record() -> Exception:
        error = make_error()
        raised.append(error)  # Held on purpose, to compare identity; this test does not check memory.
        return error

    model = _FailingModel(make_and_record)

    async def run_dispatch() -> BaseException | None:
        detector = server.BatchDetector()
        future: asyncio.Future[list[GlinerEntity]] = asyncio.get_running_loop().create_future()
        params = server.DetectParams(
            labels=("first_name",),
            threshold=0.3,
            chunk_length=128,
            overlap=32,
            flat_ner=False,
            inference_batch_size=8,
        )
        try:
            with patch.object(server, "_release_device_memory", create=True):
                await detector._dispatch(
                    [server.DetectJob(text=_SECRET_TEXT, params=params, future=future)],
                    cast(Any, model),
                )
        finally:
            detector._executor.shutdown(wait=True)
        return future.exception()

    failure = asyncio.run(run_dispatch())

    assert failure is not None
    assert len(raised) == 1
    assert failure is not raised[0]
    assert raised[0].__traceback__ is not None
    assert failure.__traceback__ is None
    assert _SECRET_TEXT not in str(failure)


class _Panic(BaseException):
    """Stands in for a model-side panic (such as a Rust panic) that does not derive from Exception."""


class _FlakyModel:
    """Fails on its first call with ``make_error``, then returns empty results."""

    def __init__(self, make_error: Callable[[], BaseException]) -> None:
        self.make_error = make_error
        self.processor = SimpleNamespace(word_splitter=_split_words)
        self.activations: list[weakref.ref[_Activation]] = []

    def batch_extract_entities(self, texts: list[str], labels: list[str], **options: object) -> list[object]:
        activation = _Activation()
        self.activations.append(weakref.ref(activation))
        if len(self.activations) == 1:
            raise self.make_error()
        return [{"entities": {}} for _ in texts]


@contextmanager
def _serving(model: object) -> Generator[TestClient]:
    loaded = LoadedModel(model=cast(Any, model), device="cpu", dtype="float32", attention="standard")
    with (
        patch.object(server, "resolve_device", return_value="cpu"),
        patch.object(server, "load_model", return_value=loaded),
        patch.object(server, "build_budget", return_value=None),
        patch.object(server, "_release_device_memory", create=True),
        patch.object(server, "detector", server.BatchDetector()),
        TestClient(server.app, raise_server_exceptions=False) as client,
    ):
        yield client


@contextmanager
def _gc_disabled() -> Generator[None]:
    gc.collect()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


def _post(client: TestClient, text: str, timeout: float = 10.0) -> int:
    """Post one detection request; fail instead of hanging when the server never answers."""
    statuses: list[int] = []
    body = {"messages": [{"role": "user", "content": text}], "labels": ["first_name"]}
    thread = threading.Thread(
        target=lambda: statuses.append(client.post("/v1/chat/completions", json=body).status_code), daemon=True
    )
    thread.start()
    thread.join(timeout)
    assert statuses, "the server did not answer"
    return statuses[0]


def _frames_holding(text: str) -> list[str]:
    here = sys._getframe()
    return [
        obj.f_code.co_name
        for obj in gc.get_objects()
        if isinstance(obj, types.FrameType) and obj is not here and text in obj.f_locals.values()
    ]


def test_failed_request_leaves_no_frame_holding_its_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(server.TOKEN_ENV, raising=False)
    marker = "Marker Quokka at 7 Lantern Row"
    model = _FailingModel(lambda: RuntimeError("boom"))
    with _gc_disabled(), _serving(model) as client:
        assert _post(client, marker) == 500
        assert _frames_holding(marker) == []
        assert not any(isinstance(obj, StarletteRequest) for obj in gc.get_objects())


def test_model_panic_answers_500_and_the_worker_keeps_serving(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(server.TOKEN_ENV, raising=False)
    model = _FlakyModel(lambda: _Panic("panicked"))
    with _gc_disabled(), _serving(model) as client:
        assert _post(client, "Alice Smith") == 500
        assert model.activations[0]() is None
        assert _post(client, "Bob Jones") == 200


def test_worker_holds_no_job_after_a_successful_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(server.TOKEN_ENV, raising=False)
    jobs: list[weakref.ref[server.DetectJob]] = []

    class RecordingJob(server.DetectJob):
        def __init__(self, **fields: Any) -> None:
            super().__init__(**fields)
            jobs.append(weakref.ref(self))

    model = _FlakyModel(lambda: RuntimeError("first call only"))
    with _gc_disabled(), patch.object(server, "DetectJob", RecordingJob), _serving(model) as client:
        assert _post(client, "Alice Smith") == 500
        assert _post(client, "Bob Jones") == 200
        assert len(jobs) == 2
        assert [job() for job in jobs] == [None, None]


def test_a_failing_memory_release_still_answers_and_keeps_the_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(server.TOKEN_ENV, raising=False)
    model = _FlakyModel(lambda: OutOfMemoryError("CUDA out of memory"))
    with _gc_disabled(), _serving(model) as client:
        with patch.object(server, "_release_device_memory", side_effect=RuntimeError("sticky device error")):
            assert _post(client, "Alice Smith") == 503
        assert _post(client, "Bob Jones") == 200


def test_each_waiting_request_gets_its_own_exception_object() -> None:
    async def run_dispatch() -> list[BaseException | None]:
        detector = server.BatchDetector()
        loop = asyncio.get_running_loop()
        futures = [loop.create_future() for _ in range(3)]
        params = server.DetectParams(
            labels=("first_name",),
            threshold=0.3,
            chunk_length=384,
            overlap=128,
            flat_ner=False,
            inference_batch_size=8,
        )
        jobs = [server.DetectJob(text=f"text {i}", params=params, future=future) for i, future in enumerate(futures)]
        with patch.object(server, "detect_entities_for_texts", side_effect=RuntimeError("boom")):
            await detector._dispatch(jobs, cast(Any, object()))
        detector._executor.shutdown(wait=True)
        return [future.exception() for future in futures]

    errors = asyncio.run(run_dispatch())
    assert len({id(error) for error in errors}) == 3
    assert all(isinstance(error, server.DetectorFailed) for error in errors)


class _OutOfMemoryError(RuntimeError):
    """Named like torch's allocation failure."""


class _TokenModel:
    """``t37`` is 37 model tokens; finds every ``Alice``. With ``fail``, every call runs out of memory."""

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[list[str]] = []
        self.processor = SimpleNamespace(
            word_splitter=_split_words,
            tokenizer=SimpleNamespace(tokenize=self._tokenize),
            transform_record=lambda text, schema: SimpleNamespace(input_ids=[0] * 20),
        )

    @staticmethod
    def _tokenize(word: str) -> list[str]:
        return ["x"] * int(word[1:]) if word[:1] == "t" and word[1:].isdigit() else [word]

    def create_schema(self) -> SimpleNamespace:
        return SimpleNamespace(entities=lambda labels: labels)

    def batch_extract_entities(self, texts: list[str], labels: list[str], **options: object) -> list[object]:
        if self.fail:
            raise _OutOfMemoryError("CUDA out of memory. Tried to allocate 2.51 GiB")
        self.calls.append(list(texts))
        return [
            {
                "entities": {
                    "first_name": [
                        {"text": "Alice", "start": i, "end": i + 5, "confidence": 0.9}
                        for i in range(len(text))
                        if text.startswith("Alice", i)
                    ]
                }
            }
            for text in texts
        ]


@contextmanager
def _serving_with_a_real_budget(model: object) -> Generator[TestClient]:
    loaded = LoadedModel(model=cast(Any, model), device="cpu", dtype="float32", attention="standard")
    with (
        patch.object(server, "resolve_device", return_value="cpu"),
        patch.object(server, "load_model", return_value=loaded),
        patch.object(server, "_release_device_memory", create=True),
        patch.object(server, "detector", server.BatchDetector()),
        TestClient(server.app, raise_server_exceptions=False) as client,
    ):
        assert isinstance(server.detector._budget, backend._CpuBudget)
        yield client


_BOUNDED_TEXT = "t600 t600 Alice b c Alice"


def _detect_body(text: str) -> dict[str, object]:
    return {
        "messages": [{"role": "user", "content": text}],
        "labels": ["first_name"],
        "chunk_length": 3,
        "overlap": 0,
    }


def test_server_with_a_real_budget_splits_a_long_window_and_keeps_document_offsets() -> None:
    model = _TokenModel()
    with _serving_with_a_real_budget(model) as client:
        response = client.post("/v1/chat/completions", json=_detect_body(_BOUNDED_TEXT))
    assert response.status_code == 200
    entities = json.loads(response.json()["choices"][0]["message"]["content"])["entities"]
    starts = [index for index in range(len(_BOUNDED_TEXT)) if _BOUNDED_TEXT.startswith("Alice", index)]
    assert [(e["start"], e["end"], e["text"]) for e in entities] == [(s, s + 5, "Alice") for s in starts]
    sent = [text for call in model.calls for text in call]
    assert "t600 t600 Alice" not in sent  # The 1,201-token window went to the model in parts.
    assert "b c Alice" in sent


def test_server_with_a_real_budget_answers_503_naming_the_window_tokens() -> None:
    with _serving_with_a_real_budget(_TokenModel(fail=True)) as client:
        response = client.post("/v1/chat/completions", json=_detect_body(_BOUNDED_TEXT))
    assert response.status_code == 503
    assert re.search(r"one window of \d+ model tokens", response.json()["detail"])
    assert "Alice" not in response.text


def test_a_failing_cleanup_after_out_of_memory_still_answers_503(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend, "_release_device_memory", Mock(side_effect=RuntimeError("sticky device error")))
    with _serving_with_a_real_budget(_TokenModel(fail=True)) as client:
        response = client.post("/v1/chat/completions", json=_detect_body(_BOUNDED_TEXT))
    assert response.status_code == 503
    assert re.search(r"one window of \d+ model tokens", response.json()["detail"])


def test_a_failing_cleanup_after_detection_still_returns_the_entities(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend._CpuBudget, "after_group", Mock(side_effect=RuntimeError("sticky device error")))
    with _serving_with_a_real_budget(_TokenModel()) as client:
        response = client.post("/v1/chat/completions", json=_detect_body(_BOUNDED_TEXT))
    assert response.status_code == 200
    entities = json.loads(response.json()["choices"][0]["message"]["content"])["entities"]
    assert [e["text"] for e in entities] == ["Alice", "Alice"]
