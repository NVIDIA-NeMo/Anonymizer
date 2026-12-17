# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import gc
import json
import logging
import random
import re
import sys
import unicodedata
import weakref
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from anonymizer.engine.detection.backend import _GlinerDetectionBackend
from anonymizer.engine.local_inference.gliner2 import backend
from anonymizer.engine.local_inference.gliner2.backend import (
    _best_disjoint,
    _keep_outermost,
    _maximum_score_non_overlapping,
    _resolve_document_overlaps,
    detect_entities_for_texts,
    flatten_result,
    overlap_policy,
)
from anonymizer.engine.local_inference.gliner2.contract import (
    DetectorOutOfMemory,
    Device,
    GlinerEntity,
    Label,
    OverlapPolicy,
    WireSpan,
)
from anonymizer.engine.schemas import SourceTextRef, SourceView


def _split_words(text: str, lower: bool = True) -> Iterator[tuple[str, int, int]]:
    for match in re.finditer(r"\S+", text):
        yield match.group().lower() if lower else match.group(), match.start(), match.end()


def _wire(entity: GlinerEntity) -> dict[str, Any]:
    return {
        "text": entity.text,
        "label": entity.label,
        "start": entity.span.start,
        "end": entity.span.end,
        "score": entity.score,
    }


class _FakeModel:
    def __init__(self, results: list[dict[str, Any]]) -> None:
        self.results = results
        self.processor = SimpleNamespace(word_splitter=_split_words)
        self.calls: list[tuple[list[str], list[str], dict[str, Any]]] = []

    def batch_extract_entities(
        self,
        texts: list[str],
        labels: list[str],
        **kwargs: object,
    ) -> list[dict[str, Any]]:
        self.calls.append((texts, labels, kwargs))
        return self.results


def test_flatten_result_converts_label_keyed_entities() -> None:
    result = flatten_result(
        {
            "entities": {
                "first_name": [
                    {"text": "Alice", "confidence": 0.91, "start": 0, "end": 5},
                ]
            }
        }
    )
    assert [_wire(entity) for entity in result] == [
        {"text": "Alice", "label": "first_name", "start": 0, "end": 5, "score": 0.91}
    ]


def test_overlap_policy_retains_alternatives_when_not_flat() -> None:
    assert overlap_policy(True) == "disallow"
    assert overlap_policy(False) == "allow"


def _entity(text: str, start: int, end: int, score: float = 0.8, label: str = "pii") -> GlinerEntity:
    return GlinerEntity(span=WireSpan(start, end), label=Label(label), text=text, score=score)


def test_longest_overlap_contract_handles_disjoint_nested_straddling_and_same_span() -> None:
    entities = [
        _entity("outer", 0, 10, 0.7),
        _entity("nested", 2, 5, 0.99),
        _entity("straddling", 8, 14, 0.6),
        _entity("disjoint", 20, 25, 0.5),
        _entity("same-span-lower", 20, 25, 0.4),
    ]
    assert _resolve_document_overlaps(entities, "longest") == [
        entities[0],
        entities[2],
        entities[3],
    ]


def test_allow_overlap_contract_keeps_nested_straddling_and_same_span_alternatives() -> None:
    outer = _entity("Alice Johnson", 0, 13, 0.9)
    inner = _entity("Alice", 0, 5, 0.6, label="first_name")
    straddling = _entity("Johnson calls", 6, 19, 0.7)
    duplicate = replace(inner, score=0.5)
    assert _resolve_document_overlaps([outer, inner, straddling, duplicate], "allow") == [inner, outer, straddling]


@pytest.mark.parametrize(
    ("original", "native"),
    [
        ("user_name", "username"),
        ("state", "state_or_region"),
        ("postcode", "postal_code"),
        ("bank_routing_number", "routing_number"),
        ("credit_debit_card", "payment_card"),
    ],
)
def test_inference_labels_are_mapped_and_restored(original: str, native: str) -> None:
    model = _FakeModel([{"entities": {native: [{"text": "synthetic", "start": 0, "end": 9, "confidence": 0.8}]}}])
    result = detect_entities_for_texts(
        model,
        ["synthetic"],
        [original, "occupation"],
        threshold=0.3,
        chunk_length=128,
        overlap=32,
        flat_ner=False,
        inference_batch_size=1,
    )
    assert model.calls[0][1] == [native, "occupation"]
    assert result[0][0].label == original


def test_alias_collisions_restore_each_requested_label_without_duplicate_inference() -> None:
    model = _FakeModel([{"entities": {"username": [{"text": "synthetic", "start": 0, "end": 9, "confidence": 0.8}]}}])
    result = detect_entities_for_texts(
        model,
        ["synthetic"],
        ["user_name", "username", "user_name"],
        threshold=0.3,
        chunk_length=128,
        overlap=32,
        flat_ner=False,
        inference_batch_size=1,
    )
    assert model.calls[0][1] == ["username"]
    assert [entity.label for entity in result[0]] == ["user_name", "username"]


def test_inference_and_document_merge_keep_nested_candidates() -> None:
    model = _FakeModel(
        [
            {
                "entities": {
                    "first_name": [{"text": "Alice", "start": 0, "end": 5, "confidence": 0.7}],
                    "full_name": [{"text": "Alice Johnson", "start": 0, "end": 13, "confidence": 0.9}],
                }
            }
        ]
    )
    result = detect_entities_for_texts(
        model,
        ["Alice Johnson"],
        ["first_name", "full_name"],
        threshold=0.3,
        chunk_length=128,
        overlap=32,
        flat_ner=False,
        inference_batch_size=1,
    )
    assert model.calls[0][2]["overlap_policy"] == "allow"
    assert [entity.text for entity in result[0]] == ["Alice", "Alice Johnson"]


def test_disallow_overlap_contract_uses_maximum_total_score() -> None:
    outer = _entity("outer", 0, 10, 0.9)
    left = _entity("left", 0, 5, 0.6)
    right = _entity("right", 5, 10, 0.6)
    assert _resolve_document_overlaps([outer, left, right], "disallow") == [left, right]


@pytest.mark.parametrize("policy", ["allow", "longest", "disallow"])
def test_overlap_contract_retains_different_labels_for_the_same_span(policy: OverlapPolicy) -> None:
    name = _entity("Alice", 0, 5, 0.9)
    identifier = _entity("Alice", 0, 5, 0.8, label="identifier")

    assert _resolve_document_overlaps([name, identifier], policy) == [identifier, name]


def test_disallow_equal_score_tie_uses_confidence_start_end_ranking() -> None:
    outer = _entity("outer", 2, 10, 0.8)
    inner = _entity("inner", 5, 8, 0.8)

    assert _resolve_document_overlaps([inner, outer], "disallow") == [outer]


def _brute_force_best(candidates: list[GlinerEntity]) -> set[GlinerEntity]:
    """Maximum total score, then most picks, then smallest sorted rank: the documented preference order."""
    best: tuple[float, int, tuple[tuple[float, int, int], ...]] | None = None
    best_picks: set[GlinerEntity] = set()
    for mask in range(1 << len(candidates)):
        picks = [candidate for index, candidate in enumerate(candidates) if mask >> index & 1]
        spans = sorted(pick.span for pick in picks)
        if any(left.end > right.start for left, right in zip(spans, spans[1:], strict=False)):
            continue
        key = (-sum(pick.score for pick in picks), -len(picks), tuple(sorted(pick.rank for pick in picks)))
        if best is None or key < best:
            best, best_picks = key, set(picks)
    return best_picks


@pytest.mark.parametrize("seed", range(40))
def test_maximum_score_selection_matches_brute_force_including_ties(seed: int) -> None:
    rng = random.Random(seed)
    boundaries = {
        (start, start + rng.randint(1, 6)) for start in (rng.randint(0, 14) for _ in range(rng.randint(0, 9)))
    }
    # Scores are multiples of 1/8 so float sums are exact and ties are common.
    candidates = [
        GlinerEntity(WireSpan(start, end), Label("pii"), "x" * (end - start), rng.choice([0.25, 0.5, 0.5, 0.75, 1.0]))
        for start, end in sorted(boundaries)
    ]
    assert set(_maximum_score_non_overlapping(candidates)) == _brute_force_best(candidates)


def test_keep_outermost_and_best_disjoint_are_independent_policies() -> None:
    outer = _entity("outer", 0, 10, 0.5)
    left = _entity("left", 0, 5, 0.4)
    right = _entity("right", 5, 10, 0.4)
    assert _keep_outermost([outer, left, right]) == [outer]
    assert _best_disjoint([outer, left, right]) == [left, right]


def test_detect_entities_remaps_and_deduplicates_overlapping_word_chunks() -> None:
    model = _FakeModel(
        [
            {"entities": {"name": [{"text": "Alice", "confidence": 0.8, "start": 5, "end": 10}]}},
            {"entities": {"name": [{"text": "Alice", "confidence": 0.9, "start": 0, "end": 5}]}},
        ]
    )
    result = detect_entities_for_texts(
        model,
        ["xxxx Alice yyyy"],
        ["name"],
        threshold=0.3,
        chunk_length=2,
        overlap=1,
        flat_ner=False,
        inference_batch_size=2,
    )
    assert [[_wire(e) for e in entities] for entities in result] == [
        [{"text": "Alice", "label": "name", "start": 5, "end": 10, "score": 0.9}]
    ]
    assert model.calls[0][0] == ["xxxx Alice", "Alice yyyy"]
    assert model.calls[0][2]["include_spans"] is True
    assert model.calls[0][2]["include_confidence"] is True
    assert model.calls[0][2]["overlap_policy"] == "allow"


@pytest.mark.parametrize(
    ("chunk_length", "overlap", "message"),
    [(0, 0, "chunk_length"), (10, -1, "overlap"), (10, 10, "less than")],
)
def test_detect_entities_rejects_invalid_chunk_settings(
    chunk_length: int,
    overlap: int,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        detect_entities_for_texts(
            _FakeModel([]),
            ["text"],
            ["name"],
            threshold=0.3,
            chunk_length=chunk_length,
            overlap=overlap,
            flat_ner=False,
            inference_batch_size=1,
        )


@pytest.mark.parametrize(
    ("text", "value", "start", "label"),
    [("Ask May", "May", 4, "first_name"), ("Visit https://example.org", "https://example.org", 6, "url")],
)
def test_synthetic_suffix_is_removed_without_losing_the_source_entity(
    text: str, value: str, start: int, label: str
) -> None:
    model = _FakeModel(
        [{"entities": {label: [{"text": value + ".", "confidence": 0.9, "start": start, "end": len(text) + 1}]}}]
    )
    result = detect_entities_for_texts(
        model,
        [text],
        [label],
        threshold=0.3,
        chunk_length=384,
        overlap=128,
        flat_ner=False,
        inference_batch_size=1,
    )[0]
    wire = [_wire(entity) for entity in result]
    assert wire == [{"text": value, "label": label, "start": start, "end": len(text), "score": 0.9}]
    parsed = _GlinerDetectionBackend(source_instance="gliner-pii-detector").to_detection_result(
        detection_result_id="r1",
        source_view=SourceView(
            source_text_ref=SourceTextRef(record_id="record-1", field_id="text"),
            start_position=0,
            end_position=len(text),
        ),
        canonical_text=text,
        raw_output=json.dumps({"entities": wire}),
    )
    assert [(entity.value, entity.start_position, entity.end_position) for entity in parsed.observations] == [
        (value, start, len(text))
    ]


def test_boundary_punctuation_does_not_consume_the_next_source_character() -> None:
    text = "Ask May today"
    model = _FakeModel(
        [
            {"entities": {"first_name": [{"text": "May.", "confidence": 0.8, "start": 4, "end": 8}]}},
            {"entities": {"first_name": [{"text": "May", "confidence": 0.9, "start": 0, "end": 3}]}},
        ]
    )
    result = detect_entities_for_texts(
        model,
        [text],
        ["first_name"],
        threshold=0.3,
        chunk_length=2,
        overlap=1,
        flat_ner=False,
        inference_batch_size=2,
    )[0]
    assert model.calls[0][0] == ["Ask May", "May today"]
    assert [_wire(entity) for entity in result] == [
        {"text": "May", "label": "first_name", "start": 4, "end": 7, "score": 0.9}
    ]
    assert text[result[0].span.start : result[0].span.end] == result[0].text


def test_synthetic_only_prediction_does_not_remove_valid_entities() -> None:
    model = _FakeModel(
        [
            {
                "entities": {
                    "first_name": [
                        {"text": "May", "confidence": 0.9, "start": 4, "end": 7},
                        {"text": ".", "confidence": 0.8, "start": 7, "end": 8},
                    ]
                }
            }
        ]
    )
    result = detect_entities_for_texts(
        model,
        ["Ask May"],
        ["first_name"],
        threshold=0.3,
        chunk_length=384,
        overlap=128,
        flat_ner=False,
        inference_batch_size=1,
    )[0]
    assert [entity.text for entity in result] == ["May"]


def test_word_windows_preserve_unicode_whitespace_and_document_coordinates() -> None:
    text = "  İpek\t\nvisits José  today "
    model = _FakeModel(
        [
            {"entities": {"first_name": [{"text": "İpek", "confidence": 0.9, "start": 0, "end": 4}]}},
            {"entities": {"first_name": [{"text": "José", "confidence": 0.9, "start": 7, "end": 11}]}},
            {"entities": {"first_name": [{"text": "José", "confidence": 0.8, "start": 0, "end": 4}]}},
        ]
    )
    result = detect_entities_for_texts(
        model,
        [text],
        ["first_name"],
        threshold=0.3,
        chunk_length=2,
        overlap=1,
        flat_ner=False,
        inference_batch_size=3,
    )[0]
    assert model.calls[0][0] == ["İpek\t\nvisits", "visits José", "José  today"]
    assert [(e.text, *e.span) for e in result] == [("İpek", 2, 6), ("José", 15, 19)]
    assert all(text[e.span.start : e.span.end] == e.text for e in result)


@pytest.mark.parametrize("text", ["", " \t\n "])
def test_empty_or_whitespace_source_skips_inference(text: str) -> None:
    model = _FakeModel([])
    assert detect_entities_for_texts(
        model,
        [text],
        ["name"],
        threshold=0.3,
        chunk_length=384,
        overlap=128,
        flat_ner=False,
        inference_batch_size=1,
    ) == [[]]
    assert model.calls == []


@pytest.mark.parametrize(
    ("source", "value", "start", "end"),
    [
        ("Ask May", "June", 4, 7),
        ("Ask May", "MayX", 4, 8),
        ("Ask May", "may", 4, 7),
        ("Ask May", " May", 4, 7),
        ("Ask May", "May..", 4, 9),
        ("Ask May", ".", 9, 10),
        ("Ask May.", "May..", 4, 9),
        ("Ask May", "May", -1, 3),
        ("Ask May", "May", 4, 4),
    ],
)
def test_unexplained_span_errors_still_fail_without_logging_values(
    source: str,
    value: str,
    start: int,
    end: int,
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = _FakeModel(
        [
            {
                "entities": {
                    "first_name": [
                        {"text": value, "confidence": 0.9, "start": start, "end": end},
                    ]
                }
            }
        ]
    )
    with pytest.raises(ValueError, match="inconsistent offsets") as error:
        detect_entities_for_texts(
            model,
            [source],
            ["first_name"],
            threshold=0.3,
            chunk_length=384,
            overlap=128,
            flat_ner=False,
            inference_batch_size=1,
        )
    assert value not in str(error.value)
    assert source not in str(error.value)
    assert value not in caplog.text


@pytest.mark.parametrize("value", ["", " \t\n "])
def test_blank_entity_text_is_rejected_even_for_a_whitespace_source_span(value: str) -> None:
    model = _FakeModel([{"entities": {"first_name": [{"text": value, "confidence": 0.9, "start": 3, "end": 6}]}}])
    with pytest.raises(ValueError, match="inconsistent offsets"):
        detect_entities_for_texts(
            model,
            ["Ask \t May"],
            ["first_name"],
            threshold=0.3,
            chunk_length=384,
            overlap=128,
            flat_ner=False,
            inference_batch_size=1,
        )


def test_batch_word_windows_keep_document_offsets_separate() -> None:
    model = _FakeModel(
        [
            {"entities": {"first_name": [{"text": "May.", "confidence": 0.9, "start": 4, "end": 8}]}},
            {"entities": {"first_name": [{"text": "June", "confidence": 0.9, "start": 5, "end": 9}]}},
        ]
    )
    result = detect_entities_for_texts(
        model,
        ["Ask May", "Call June"],
        ["first_name"],
        threshold=0.3,
        chunk_length=384,
        overlap=128,
        flat_ner=False,
        inference_batch_size=2,
    )
    assert [(row[0].text, *row[0].span) for row in result] == [("May", 4, 7), ("June", 5, 9)]


@pytest.mark.parametrize(
    ("requested", "expected"),
    [("auto", "float32"), ("FP32", "float32"), ("float32", "float32"), ("bf16", "bfloat16"), ("bfloat16", "bfloat16")],
)
def test_resolve_dtype_is_float32_unless_bfloat16_is_requested(requested: str, expected: str) -> None:
    assert backend.resolve_dtype(requested) == expected


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        ("auto", "standard"),
        ("standard", "standard"),
        ("disentangled_flash", "disentangled_flash"),
        ("Disentangled_Flash", "disentangled_flash"),
    ],
)
def test_resolve_attention_is_standard_unless_flash_is_requested(requested: str, expected: str) -> None:
    assert backend.resolve_attention(requested) == expected


@pytest.mark.parametrize("call", [lambda: backend.resolve_dtype("fp16"), lambda: backend.resolve_attention("sdpa")])
def test_unsupported_precision_or_attention_is_rejected(call: Any) -> None:
    with pytest.raises(ValueError, match="Unsupported GLiNER2"):
        call()


class _LoadableModel:
    def __init__(self, *, flash_error: Exception | None) -> None:
        self.flash_error = flash_error
        self.flash_enabled = False

    def enable_disentangled_flash(self) -> None:
        if self.flash_error is not None:
            raise self.flash_error
        self.flash_enabled = True

    def batch_extract_entities(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        return [{"entities": {}}]


def _patch_loading(monkeypatch: pytest.MonkeyPatch, flash_error: Exception | None) -> list[str]:
    import huggingface_hub

    loads: list[str] = []

    def load_weights(snapshot: Path, device: str, dtype: str) -> _LoadableModel:
        loads.append(dtype)
        return _LoadableModel(flash_error=flash_error)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **_: "/snapshot")
    monkeypatch.setattr(backend, "_load_weights", load_weights)
    return loads


@pytest.mark.parametrize("device", ["cuda", "cpu"])
def test_default_loads_float32_with_standard_attention(monkeypatch: pytest.MonkeyPatch, device: Device) -> None:
    loads = _patch_loading(monkeypatch, flash_error=None)
    loaded = backend.load_model(device)
    assert (loaded.dtype, loaded.attention) == ("float32", "standard")
    assert not cast(_LoadableModel, loaded.model).flash_enabled
    assert loads == ["float32"]


def test_flash_is_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_loading(monkeypatch, flash_error=None)
    loaded = backend.load_model("cuda", attention="disentangled_flash")
    assert loaded.attention == "disentangled_flash"
    assert cast(_LoadableModel, loaded.model).flash_enabled


def test_bfloat16_is_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    loads = _patch_loading(monkeypatch, flash_error=None)
    loaded = backend.load_model("cuda", dtype="bfloat16")
    assert loaded.dtype == "bfloat16"
    assert loads == ["bfloat16"]


def test_flash_that_cannot_load_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_loading(monkeypatch, flash_error=ImportError("no disentangled_flash"))
    with pytest.raises(RuntimeError, match=backend.ATTENTION_ENV):
        backend.load_model("cuda", attention="disentangled_flash")


def test_flatten_result_does_not_print_a_malformed_entity() -> None:
    with pytest.raises(ValueError) as raised:
        flatten_result({"entities": {"id": ["MRN-QA-000001"]}})
    assert "MRN-QA-000001" not in str(raised.value)


# --- Bounded windows and batches (model-free) -----------------------------------------------------------------------

_SCHEMA_TOKENS = 20


def _fake_tokenize(word: str) -> list[str]:
    """``t37`` is 37 tokens, a run of ``z`` one token per character, any other word one token."""
    match = re.fullmatch(r"t(\d+)", word)
    if match:
        return ["x"] * int(match.group(1))
    if word and set(word) == {"z"}:
        return ["z"] * len(word)
    return [word]


class _OutOfMemoryError(RuntimeError):
    """Named like torch's allocation failure, which the backend recognises by class name."""


class _TokenizingModel:
    """A fake model: finds every ``Alice`` and scores it higher the nearer it is to the start of its window."""

    def __init__(self, *, fail_above: int | None = None) -> None:
        self.processor = SimpleNamespace(
            word_splitter=_split_words,
            tokenizer=SimpleNamespace(tokenize=_fake_tokenize),
            transform_record=lambda text, schema: SimpleNamespace(input_ids=[0] * _SCHEMA_TOKENS),
        )
        self.fail_above = fail_above
        self.calls: list[list[str]] = []

    def create_schema(self) -> SimpleNamespace:
        return SimpleNamespace(entities=lambda labels: labels)

    def batch_extract_entities(self, texts: list[str], labels: list[str], **kwargs: object) -> list[dict[str, Any]]:
        if self.fail_above is not None and len(texts) > self.fail_above:
            raise _OutOfMemoryError("CUDA out of memory. Tried to allocate 2.51 GiB")
        self.calls.append(list(texts))
        return [
            {
                "entities": {
                    "first_name": [
                        {"text": "Alice", "start": m.start(), "end": m.end(), "confidence": 0.9 - m.start() / 10_000}
                        for m in re.finditer("Alice", text)
                    ]
                }
            }
            for text in texts
        ]


class _FakeBudget:
    def __init__(self, available: float, a: float = 1.0, b: float = 0.0) -> None:
        self.available = available
        self.a = a
        self.b = b
        self.reads = 0
        self.releases = 0
        self.groups = 0

    def bytes_available(self) -> float:
        self.reads += 1
        return self.available

    def window_bytes(self, tokens: int) -> float:
        return self.a * tokens * tokens + self.b * tokens

    def make_room(self, planned: float) -> float | None:
        return None

    def release(self) -> None:
        self.releases += 1

    def after_group(self) -> None:
        self.groups += 1


def _detect(
    model: object,
    texts: list[str],
    *,
    budget: object | None,
    window_tokens: int | None = 1024,
    **kwargs: Any,
):
    settings: dict[str, Any] = {"chunk_length": 1000, "overlap": 10, "inference_batch_size": 32} | kwargs
    return detect_entities_for_texts(
        cast(Any, model),
        texts,
        ["first_name"],
        threshold=0.3,
        flat_ner=False,
        budget=cast(Any, budget),
        window_tokens=window_tokens,
        **settings,
    )


@pytest.mark.parametrize(
    ("lengths", "available", "cap"),
    [
        ([100, 300, 200, 50, 300, 10], 300_000, 32),
        ([100] * 40, 10**12, 8),
        ([520] * 9 + [2650], 6 * 520 * 520, 32),
        ([7] * 5, 1, 32),
    ],
)
def test_plan_batches_respect_budget_and_cap_longest_first(lengths: list[int], available: int, cap: int) -> None:
    budget = _FakeBudget(available)
    batches = list(backend._plan_batches(lengths, cast(Any, budget), cap))
    assert sorted(index for batch in batches for index in batch) == list(range(len(lengths)))
    ordered = [lengths[index] for batch in batches for index in batch]
    assert ordered == sorted(lengths, reverse=True)
    for batch in batches:
        longest = max(lengths[index] for index in batch)
        assert len(batch) <= cap
        assert len(batch) == 1 or len(batch) * budget.window_bytes(longest) <= available
    assert budget.reads == len(batches)


def test_plan_batches_places_a_dense_window_alone() -> None:
    lengths = [100, 2650, 100, 100]
    budget = _FakeBudget(available=1.5 * 2650 * 2650)
    assert list(backend._plan_batches(lengths, cast(Any, budget), 32)) == [[1], [0, 2, 3]]


def test_bounded_batches_return_results_in_input_order_and_match_one_call() -> None:
    texts = [f"t{n} Alice says hi" if n else "Alice" for n in (0, 300, 5, 200, 0, 450)]
    model = _TokenizingModel()
    bounded = _detect(model, texts, budget=_FakeBudget(available=2 * 800 * 800), inference_batch_size=3)
    assert all(len(call) <= 3 for call in model.calls)
    assert len(model.calls) > 1
    assert bounded == _detect(_TokenizingModel(), texts, budget=None)


@pytest.mark.parametrize(
    ("counts", "min_overlap"),
    [
        ((7, 40, 3, 12, 33, 9, 25, 40, 1, 1, 18, 30, 30, 30, 2, 40, 11, 5, 39, 20, 20, 20, 20, 20), 64),
        ((40, 90, 3, 120, 7, 60, 200, 15, 15, 15, 80, 1, 1, 130), 0),
    ],
)
def test_long_window_split_bounds_overlap_and_coverage(counts: tuple[int, ...], min_overlap: int) -> None:
    text = " ".join(f"t{n}" for n in counts)
    processor = cast(Any, _TokenizingModel().processor)
    count = backend._word_counter(processor)
    units = backend._window_tokens(processor, count, text)

    def count_text(part: str) -> int:
        return backend._count_text_tokens(processor, count, part)

    parts = backend._split_window(text, units, 256, 64, count_text)
    assert len(parts) > 1
    assert parts[0][0] == 0
    assert parts[-1][1] == len(text)
    assert all(count_text(text[start:end]) <= 256 for start, end in parts)
    for (start, end), (next_start, next_end) in zip(parts, parts[1:], strict=False):
        assert start < next_start <= end + 1 < next_end
        assert next_start > end or count_text(text[next_start:end]) >= min_overlap


def test_a_word_longer_than_the_window_is_cut_by_characters() -> None:
    text = "a " + "z" * 25 + " b"
    processor = cast(Any, _TokenizingModel().processor)
    count = backend._word_counter(processor)

    def count_text(part: str) -> int:
        return backend._count_text_tokens(processor, count, part)

    parts = backend._split_window(text, backend._window_tokens(processor, count, text), 10, 3, count_text)
    assert all(count_text(text[start:end]) <= 10 for start, end in parts)
    covered = {position for start, end in parts for position in range(start, end)}
    assert set(range(2, 27)) <= covered


def test_split_window_entities_come_back_in_document_coordinates_once_with_the_higher_score() -> None:
    prefix = " ".join(["t30"] * 12)
    text = f"{prefix} Alice {prefix}"
    alice = text.index("Alice")
    model = _TokenizingModel()
    result = _detect(model, [text], budget=_FakeBudget(available=10**12), window_tokens=256)
    assert len(model.calls[0]) > 1
    holding = [part for part in model.calls[0] if "Alice" in part]
    assert len(holding) >= 2
    best = max(0.9 - part.index("Alice") / 10_000 for part in holding)
    assert [_wire(entity) for entity in result[0]] == [
        {"text": "Alice", "label": "first_name", "start": alice, "end": alice + 5, "score": best}
    ]


def test_out_of_memory_batches_are_halved_to_the_same_entities() -> None:
    texts = [f"t{n} Alice and Alice" for n in (10, 20, 30, 40, 50, 60, 70)]
    model = _TokenizingModel(fail_above=2)
    budget = _FakeBudget(available=10**12)
    result = _detect(model, texts, budget=budget)
    assert all(len(call) <= 2 for call in model.calls)
    assert budget.releases > 0
    assert result == _detect(_TokenizingModel(), texts, budget=None)


def test_out_of_memory_on_one_window_raises_without_text() -> None:
    secret = "Alice Moreno t900"
    with pytest.raises(DetectorOutOfMemory) as raised:
        _detect(_TokenizingModel(fail_above=0), [secret], budget=_FakeBudget(available=10**12), window_tokens=None)
    message = str(raised.value)
    assert "Alice" not in message and "Moreno" not in message
    assert raised.value.window_tokens == _SCHEMA_TOKENS + 902
    assert raised.value.__context__ is None


def test_calibration_that_runs_out_of_memory_falls_back_to_cpu_constants(monkeypatch: pytest.MonkeyPatch) -> None:
    released: list[Device] = []

    def calibrate(_: object) -> backend._CostModel:
        raise _OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(backend, "_calibrate_cuda", calibrate)
    monkeypatch.setattr(backend, "_release_device_memory", released.append)
    assert backend._calibrate_or_fall_back(cast(Any, object()), "cuda") == backend._CPU_COST
    assert released == ["cuda"]


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
def test_calibration_lets_interrupts_through(monkeypatch: pytest.MonkeyPatch, error: type[BaseException]) -> None:
    def calibrate(_: object) -> backend._CostModel:
        raise error

    monkeypatch.setattr(backend, "_calibrate_cuda", calibrate)
    with pytest.raises(error):
        backend._calibrate_or_fall_back(cast(Any, object()), "cuda")


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, None), ("", None), ("1024", 1024), ("8GiB", 8 << 30), ("512 MiB", 512 << 20), ("2GB", 2 * 10**9)],
)
def test_memory_limit_parses_sizes(value: str | None, expected: int | None) -> None:
    assert backend._parse_memory_limit(value) == expected


@pytest.mark.parametrize("value", ["lots", "0", "-1GiB", "8 parsecs"])
def test_memory_limit_rejects_bad_sizes(value: str) -> None:
    with pytest.raises(ValueError, match=backend.MEMORY_LIMIT_ENV):
        backend._parse_memory_limit(value)


def test_cpu_budget_is_half_the_available_memory_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend, "_host_available_memory", lambda: 10 << 30)
    assert backend._CpuBudget().bytes_available() == 5 << 30
    assert backend._CpuBudget(cap=1 << 30).bytes_available() == 1 << 30
    monkeypatch.setattr(backend, "_host_available_memory", lambda: None)
    assert backend._CpuBudget().bytes_available() == 2 << 30


class _WeakList(list):
    """A list a weak reference can point at."""


class _WeakDict(dict):
    """A dict a weak reference can point at."""


def test_bounded_extraction_frees_texts_and_options_without_a_collection() -> None:
    texts = _WeakList(["Alice", "t30 Alice", "t9 Alice"])
    options = _WeakDict(threshold=0.3)
    model = _TokenizingModel(fail_above=1)
    text_ref, options_ref = weakref.ref(texts), weakref.ref(options)
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        results = backend._extract_in_batches(
            cast(Any, model), texts, [21, 50, 29], ["first_name"], options, cast(Any, _FakeBudget(10**12)), 32, 1
        )
        assert len(results) == 3
        del texts, options, results
        assert text_ref() is None
        assert options_ref() is None
    finally:
        if gc_was_enabled:
            gc.enable()


class _CountingTokenizer:
    def __init__(self) -> None:
        self.characters = 0

    def tokenize(self, word: str) -> list[str]:
        self.characters += len(word)
        return _fake_tokenize(word)


def test_cutting_a_long_word_probes_text_proportional_to_its_length() -> None:
    length, limit = 20_000, 10
    text = "z" * length
    tokenizer = _CountingTokenizer()
    processor = cast(Any, SimpleNamespace(word_splitter=_split_words, tokenizer=tokenizer))

    def probe(part: str) -> int:
        return sum(len(tokenizer.tokenize(word)) for word, _, _ in _split_words(part, True))

    pieces = backend._cut_word(text, backend._Unit(0, length, length), limit, probe)
    assert [piece.end - piece.start for piece in pieces] == [limit] * (length // limit)
    # Galloping keeps every probe within twice its piece: about 2 * limit * log2(limit) characters per piece. The
    # bisection over the rest of the word it replaces probed about length**2 / limit characters here.
    assert tokenizer.characters <= 12 * length
    del processor


@pytest.mark.parametrize(
    "word", ["a\u0301" * 30, "ab\u200dc" * 15, "e\u0323\u0301" * 20, "\U0001f469\u200d\U0001f4bb" * 15]
)
def test_cuts_never_split_a_grapheme_cluster(word: str) -> None:
    def probe(part: str) -> int:
        return len(part)

    pieces = backend._cut_word(word, backend._Unit(0, len(word), len(word)), 7, probe)
    assert pieces[0].start == 0 and pieces[-1].end == len(word)
    for piece in pieces[1:]:
        assert not unicodedata.category(word[piece.start]).startswith("M")
        assert "‍" not in (word[piece.start], word[piece.start - 1])


def test_memory_limit_rejects_a_size_that_rounds_to_zero() -> None:
    with pytest.raises(ValueError, match="at least one byte"):
        backend._parse_memory_limit("0.1")


def _cgroup_root(tmp_path: Path, own: str | None, files: dict[str, str]) -> Path:
    (tmp_path / "proc/self").mkdir(parents=True)
    (tmp_path / "proc/self/cgroup").write_text(f"0::{own}\n" if own else "")
    (tmp_path / "proc/meminfo").write_text("MemTotal: 100 kB\nMemAvailable: 64 kB\n")
    for name, content in files.items():
        path = tmp_path / "sys/fs/cgroup" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    return tmp_path


@pytest.mark.parametrize(
    ("own", "files", "expected"),
    [
        (
            "/app.slice/gliner",
            {"app.slice/gliner/memory.max": "1000\n", "app.slice/gliner/memory.current": "400\n"},
            600,
        ),
        (
            "/app.slice/gliner",
            {"app.slice/gliner/memory.max": "max\n", "memory.max": "900", "memory.current": "100"},
            800,
        ),
        (None, {"memory.max": "max\n"}, 64 * 1024),
        ("/gone", {}, 64 * 1024),
    ],
)
def test_host_available_memory_reads_the_process_cgroup_first(
    tmp_path: Path, own: str | None, files: dict[str, str], expected: int
) -> None:
    assert backend._host_available_memory(_cgroup_root(tmp_path, own, files)) == expected


@pytest.mark.parametrize(
    ("quota_left", "mem_available", "expected"),
    [(16 << 30, 1 << 30, 1 << 30), (1 << 30, 16 << 30, 1 << 30)],
)
def test_host_available_memory_takes_the_smaller_of_quota_and_mem_available(
    tmp_path: Path, quota_left: int, mem_available: int, expected: int
) -> None:
    limit = 20 << 30
    root = _cgroup_root(
        tmp_path, "/gliner", {"gliner/memory.max": str(limit), "gliner/memory.current": str(limit - quota_left)}
    )
    (root / "proc/meminfo").write_text(f"MemAvailable: {mem_available // 1024} kB\n")
    assert backend._host_available_memory(root) == expected


class _FakeCuda:
    def __init__(self) -> None:
        self.peak = 0
        self.reserved = 6 << 30
        self.allocated = 1 << 30
        self.emptied = 0

    def synchronize(self) -> None:
        return None

    def reset_peak_memory_stats(self) -> None:
        self.peak = 0

    def memory_allocated(self) -> int:
        return self.allocated

    def max_memory_allocated(self) -> int:
        return self.allocated + self.peak

    def memory_reserved(self) -> int:
        return self.reserved

    def mem_get_info(self) -> tuple[int, int]:
        return 10 << 30, 40 << 30

    def empty_cache(self) -> None:
        self.emptied += 1


@pytest.fixture
def fake_cuda(monkeypatch: pytest.MonkeyPatch) -> _FakeCuda:
    cuda = _FakeCuda()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    return cuda


class _PeakModel(_TokenizingModel):
    """Reports a peak of ``peak(L)`` bytes for a window of L model tokens (schema plus one token per word)."""

    def __init__(self, cuda: _FakeCuda, peak: Any) -> None:
        super().__init__()
        self.cuda = cuda
        self.peak = peak

    def batch_extract_entities(self, texts: list[str], labels: list[str], **kwargs: object) -> list[dict[str, Any]]:
        self.cuda.peak = int(self.peak(_SCHEMA_TOKENS + len(texts[0].split())))
        return [{"entities": {}} for _ in texts]


def test_calibration_fits_both_terms_with_the_margin(fake_cuda: _FakeCuda) -> None:
    cost = backend._calibrate_cuda(cast(Any, _PeakModel(fake_cuda, lambda n: 300 * n * n + 90_000 * n)))
    assert cost.per_token_squared == pytest.approx(300 * 1.25, rel=1e-3)
    assert cost.per_token == pytest.approx(90_000 * 1.25, rel=1e-3)


@pytest.mark.parametrize(
    ("peak", "linear"),
    [(lambda n: 1_000_000 * n - n * n, True), (lambda n: 500 * n * n - 50_000 * n, False)],
)
def test_calibration_clamps_a_negative_term(fake_cuda: _FakeCuda, peak: Any, linear: bool) -> None:
    cost = backend._calibrate_cuda(cast(Any, _PeakModel(fake_cuda, peak)))
    assert cost.per_token_squared >= 0 and cost.per_token >= 0
    assert (cost.per_token_squared == 0) is linear
    assert (cost.per_token == 0) is not linear


def test_cuda_budget_reads_free_memory_and_own_cache_less_headroom(fake_cuda: _FakeCuda) -> None:
    free, own_cache, headroom = 10 << 30, 5 << 30, 0.05 * (40 << 30)
    assert backend._CudaBudget(backend._CPU_COST).bytes_available() == pytest.approx(
        0.8 * (free + own_cache - headroom)
    )
    # Under a cap, what the process has allocated (1 GiB here) counts against it.
    assert backend._CudaBudget(backend._CPU_COST, cap=3 << 30).bytes_available() == 2 << 30


def test_cuda_budget_returns_the_cache_after_a_large_group(fake_cuda: _FakeCuda) -> None:
    budget = backend._CudaBudget(backend._CPU_COST, baseline_reserved=5 << 30)
    budget.after_group()
    assert fake_cuda.emptied == 0
    fake_cuda.reserved = (6 << 30) + 1
    budget.after_group()
    assert fake_cuda.emptied == 1


def test_build_budget_follows_the_device_and_the_limit(fake_cuda: _FakeCuda, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(backend.MEMORY_LIMIT_ENV, "2GiB")
    model = _PeakModel(fake_cuda, lambda n: 300 * n * n + 90_000 * n)

    def loaded(device: Device) -> backend.LoadedModel:
        return backend.LoadedModel(model=cast(Any, model), device=device, dtype="float32", attention="standard")

    assert backend.build_budget(loaded("cpu")) == backend._CpuBudget(cap=2 << 30)
    assert backend.build_budget(loaded("mps")) == backend._MpsBudget(cap=2 << 30)
    cuda = backend.build_budget(loaded("cuda"))
    assert isinstance(cuda, backend._CudaBudget)
    assert cuda.cap == 2 << 30 and cuda.baseline_reserved == fake_cuda.reserved
    assert fake_cuda.emptied == 1  # The baseline is read after the calibration's cache is returned.
    assert cuda.cost.per_token_squared == pytest.approx(300 * 1.25, rel=1e-3)


def test_host_available_memory_survives_a_cgroup_file_that_is_not_utf8(tmp_path: Path) -> None:
    root = _cgroup_root(tmp_path, None, {"memory.max": "900\n", "memory.current": "100\n"})
    (root / "proc/self/cgroup").write_bytes(b"0::/\xff\xfe\n")
    assert backend._host_available_memory(root) == 800


def test_a_long_run_of_combining_marks_is_cut_at_the_limit_with_bounded_probing() -> None:
    word, limit = "a" + "́" * 5_000, 10
    probed = [0]

    def probe(part: str) -> int:
        probed[0] += len(part)
        return len(part)

    pieces = backend._cut_word(word, backend._Unit(0, len(word), len(word)), limit, probe)
    assert pieces[0].start == 0 and pieces[-1].end == len(word)
    assert all(piece.end - piece.start <= limit for piece in pieces)
    assert len(pieces) <= len(word) // limit + 1
    assert probed[0] <= 12 * len(word)


@pytest.mark.parametrize("marks", [1, 5, 31])
def test_clusters_within_the_back_off_are_never_split(marks: int) -> None:
    word = ("a" + "́" * marks) * 40
    pieces = backend._cut_word(word, backend._Unit(0, len(word), len(word)), 40, len)
    for piece in pieces[1:]:
        assert not unicodedata.category(word[piece.start]).startswith("M")


class _BrokenKernelModel(_PeakModel):
    def batch_extract_entities(self, texts: list[str], labels: list[str], **kwargs: object) -> list[dict[str, Any]]:
        raise RuntimeError("kernel failed on Alice Moreno")


def test_calibration_failure_of_any_kind_falls_back_and_logs_only_the_class(
    fake_cuda: _FakeCuda, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv(backend.MEMORY_LIMIT_ENV, raising=False)
    monkeypatch.setattr(backend, "_release_device_memory", lambda device: None)
    model = _BrokenKernelModel(fake_cuda, lambda n: 0)
    loaded = backend.LoadedModel(model=cast(Any, model), device="cuda", dtype="float32", attention="standard")
    with caplog.at_level("WARNING"):
        budget = backend.build_budget(loaded)
    assert isinstance(budget, backend._CudaBudget)
    assert budget.cost == backend._CPU_COST
    assert "RuntimeError" in caplog.text
    assert "Alice" not in caplog.text and "kernel failed" not in caplog.text


class _CachingCuda(_FakeCuda):
    """A caching allocator: a batch reuses a cached block only of its exact size, else reserves a new segment.

    The batch's activations are freed into the cache when it returns; only empty_cache gives cached blocks back.
    ``allocated`` stays at the model weights.
    """

    def __init__(self, weights: int) -> None:
        super().__init__()
        self.allocated = weights
        self.reserved = weights
        self.cache: list[int] = []
        self.peak_reserved = weights

    def run(self, cost: int) -> None:
        if cost in self.cache:
            self.cache.remove(cost)
        else:
            self.reserved += cost
        self.peak_reserved = max(self.peak_reserved, self.reserved)
        self.cache.append(cost)

    def empty_cache(self) -> None:
        self.emptied += 1
        self.reserved -= sum(self.cache)
        self.cache = []

    def mem_get_info(self) -> tuple[int, int]:
        return 70 << 30, 80 << 30


def test_a_memory_limit_bounds_what_the_process_holds_across_a_group(monkeypatch: pytest.MonkeyPatch) -> None:
    weights, limit = 200_000, 1_000_000
    cuda = _CachingCuda(weights)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    cost = backend._CostModel(1.0, 0.0)
    budget = backend._CudaBudget(cost, cap=limit, baseline_reserved=weights)
    lengths = [800, 700, 500, 500, 300, 300, 300, 200, 200, 100, 100, 100, 100] + [150] * 40 + [120] * 40
    texts = [f"w{index}" for index in range(len(lengths))]
    length_of = dict(zip(texts, lengths, strict=True))

    class _Model:
        def batch_extract_entities(self, batch: list[str], labels: list[str], **options: object) -> list[object]:
            cuda.run(int(len(batch) * cost.window_bytes(max(length_of[text] for text in batch))))
            return [{"entities": {}} for _ in batch]

    backend._extract_in_batches(cast(Any, _Model()), texts, lengths, ["x"], {}, budget, 32, 1)
    # Every window here fits the limit beside the weights, so the process never holds more than the limit.
    assert cuda.peak_reserved <= limit


def test_calibration_fallback_survives_a_failing_cleanup(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def calibrate(_: object) -> backend._CostModel:
        raise _OutOfMemoryError("CUDA out of memory")

    def release(_: object) -> None:
        raise RuntimeError("sticky device error")

    monkeypatch.setattr(backend, "_calibrate_cuda", calibrate)
    monkeypatch.setattr(backend, "_release_device_memory", release)
    with caplog.at_level(logging.WARNING):
        assert backend._calibrate_or_fall_back(cast(Any, object()), "cuda") == backend._CPU_COST
    assert "sticky device error" not in caplog.text
