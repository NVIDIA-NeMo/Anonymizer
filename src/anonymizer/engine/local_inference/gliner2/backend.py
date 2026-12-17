# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native GLiNER2 loading and inference for the native server."""

from __future__ import annotations

import bisect
import gc
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from operator import attrgetter
from pathlib import Path
from typing import NamedTuple, Protocol, cast, get_args

try:
    from .contract import (  # noqa: TID252 - direct-script fallback keeps server dependencies isolated
        ATTENTION_ENV,
        Attention,
        AttentionRequest,
        Device,
        DeviceRequest,
        Dtype,
        DtypeRequest,
        GlinerEntity,
        Label,
        OverlapPolicy,
        WireSpan,
    )
except ImportError:  # Direct execution inside the isolated server environment.
    from contract import (  # ty: ignore[unresolved-import] -- direct-script import path
        ATTENTION_ENV,
        Attention,
        AttentionRequest,
        Device,
        DeviceRequest,
        Dtype,
        DtypeRequest,
        GlinerEntity,
        Label,
        OverlapPolicy,
        WireSpan,
    )

SUPPORTED_DEVICES = get_args(DeviceRequest)
SUPPORTED_DTYPES = get_args(DtypeRequest)
SUPPORTED_ATTENTION = get_args(AttentionRequest)
MODEL_ID = "fastino/gliner2-privacy-filter-PII-multi"
MODEL_REVISION = "59894c087cb2923b01f337d4ee72f6ff84d5bdd6"

_DTYPE_ALIASES: Mapping[str, str] = {"fp32": "float32", "bf16": "bfloat16"}
_WARMUP_TEXT = "Alice Smith lives in Paris."
_WARMUP_LABELS = ["first_name", "city"]

# Use checkpoint-native inference names without changing Anonymizer's label scope.
_INFERENCE_LABELS: Mapping[str, str] = {
    "user_name": "username",
    "state": "state_or_region",
    "postcode": "postal_code",
    "bank_routing_number": "routing_number",
    "credit_debit_card": "payment_card",
}

logger = logging.getLogger(__name__)


class _WordSplitter(Protocol):
    def __call__(self, text: str, lower: bool, /) -> Iterable[tuple[str, int, int]]: ...


class _Processor(Protocol):
    @property
    def word_splitter(self) -> _WordSplitter: ...


class GLiNER2Like(Protocol):
    """The part of the GLiNER2 model this module uses."""

    @property
    def processor(self) -> _Processor: ...

    def batch_extract_entities(self, texts: list[str], labels: list[str], **options: object) -> Sequence[object]: ...


class _LoadableGLiNER2(GLiNER2Like, Protocol):
    """A freshly loaded model, which can also switch to DisentangledFlash attention."""

    def enable_disentangled_flash(self) -> None: ...


@dataclass(frozen=True)
class LoadedModel:
    """A loaded GLiNER2 model and the device/precision/attention it actually runs with."""

    model: GLiNER2Like
    device: Device
    dtype: Dtype
    attention: Attention


def resolve_device(requested: str) -> Device:
    """Resolve and validate a native inference device."""
    import torch

    normalized = requested.strip().lower()
    if normalized not in SUPPORTED_DEVICES:
        raise ValueError(f"Unsupported GLiNER2 device {requested!r}; expected one of {SUPPORTED_DEVICES!r}.")
    device = cast(DeviceRequest, normalized)
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested for local GLiNER2, but it is unavailable. "
            "In Colab, select Runtime > Change runtime type > GPU and retry."
        )
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested for local GLiNER2, but it is unavailable on this machine.")
    return device


def resolve_dtype(requested: str) -> Dtype:
    """Resolve the inference precision: float32 unless bfloat16 is requested explicitly.

    bfloat16 raises batch throughput but shifts scores enough to drop borderline entities at the default
    threshold, so it is opt-in on every device.
    """
    normalized = requested.strip().lower()
    normalized = _DTYPE_ALIASES.get(normalized, normalized)
    if normalized not in SUPPORTED_DTYPES:
        raise ValueError(f"Unsupported GLiNER2 dtype {requested!r}; expected one of {SUPPORTED_DTYPES!r}.")
    dtype = cast(DtypeRequest, normalized)
    if dtype == "auto":
        return "float32"
    return dtype


def resolve_attention(requested: str) -> Attention:
    """Resolve the attention implementation: standard unless DisentangledFlash is requested explicitly.

    In gliner2 2.1.0 DisentangledFlash prepares position plans for every distinct input length and keeps
    them, so latency and GPU memory grow with the number of distinct lengths seen. It suits fixed-length
    batch workloads only.
    """
    normalized = requested.strip().lower()
    if normalized not in SUPPORTED_ATTENTION:
        raise ValueError(f"Unsupported GLiNER2 attention {requested!r}; expected one of {SUPPORTED_ATTENTION!r}.")
    attention = cast(AttentionRequest, normalized)
    return "standard" if attention == "auto" else attention


def load_model(device: Device, *, dtype: str = "auto", attention: str = "auto") -> LoadedModel:
    """Download the pinned checkpoint and load it on ``device`` with the resolved precision and attention.

    A DisentangledFlash request that cannot be enabled raises.
    """
    from huggingface_hub import snapshot_download

    resolved_dtype = resolve_dtype(dtype)
    resolved_attention = resolve_attention(attention)
    snapshot = Path(snapshot_download(repo_id=MODEL_ID, revision=MODEL_REVISION))
    model = _load_weights(snapshot, device, resolved_dtype)
    if resolved_attention == "disentangled_flash":
        try:
            model.enable_disentangled_flash()
            _warm_up(model)
        except Exception as exc:
            raise RuntimeError(
                f"DisentangledFlash attention was requested via {ATTENTION_ENV} but could not be enabled "
                f"on {device}: {exc}"
            ) from exc
    return LoadedModel(model=model, device=device, dtype=resolved_dtype, attention=resolved_attention)


def _load_weights(snapshot: Path, device: Device, dtype: Dtype) -> _LoadableGLiNER2:
    import torch
    from gliner2 import GLiNER2

    model = GLiNER2.from_pretrained(snapshot, map_location=device)
    if dtype == "bfloat16":
        model = model.to(dtype=torch.bfloat16)
    model.eval()
    return model


def _warm_up(model: GLiNER2Like) -> None:
    """Run one tiny extraction so kernel compilation failures surface at load time."""
    model.batch_extract_entities([_WARMUP_TEXT], _WARMUP_LABELS, batch_size=1, threshold=0.5)


def _is_out_of_memory(exc: BaseException) -> bool:
    """Recognize an allocation failure by class name and message, without importing torch."""
    if isinstance(exc, MemoryError) or any(cls.__name__ == "OutOfMemoryError" for cls in type(exc).__mro__):
        return True
    if isinstance(exc, RuntimeError):
        message = str(exc).lower()
        return "can't allocate memory" in message or "out of memory" in message
    return False


def _release_device_memory(device: Device) -> None:
    """Collect unreachable objects, then return the device allocator's cached blocks."""
    gc.collect()
    if device == "cpu":
        return
    try:
        import torch
    except ImportError:
        return
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def overlap_policy(flat_ner: bool) -> OverlapPolicy:
    """Map `flat_ner` to GLiNER2's overlap policy; without it, overlapping alternatives are kept."""
    return "disallow" if flat_ner else "allow"


def flatten_result(result: object) -> list[GlinerEntity]:
    """Convert GLiNER2's label-keyed result into entities in chunk coordinates."""
    if not isinstance(result, dict):
        raise ValueError(f"Unexpected GLiNER2 result type: {type(result)!r}")
    entities_by_label = result.get("entities", {})
    if not isinstance(entities_by_label, dict):
        raise ValueError("Unexpected GLiNER2 result: 'entities' must be a mapping.")

    flattened: list[GlinerEntity] = []
    for label, values in entities_by_label.items():
        if not isinstance(values, list):
            raise ValueError(f"Unexpected GLiNER2 values for label {label!r}: expected a list.")
        for value in values:
            if not isinstance(value, dict):
                raise ValueError(
                    f"Unexpected GLiNER2 entity for label {label!r}: a {type(value).__name__}, not a mapping"
                )
            flattened.append(
                GlinerEntity(
                    span=WireSpan(int(value["start"]), int(value["end"])),
                    label=Label(str(label)),
                    text=str(value["text"]),
                    score=float(value["confidence"]),
                )
            )
    return flattened


class Chunk(NamedTuple):
    """A word window of one input text, with its character offset in that text."""

    text_index: int
    offset: int
    text: str


def detect_entities_for_texts(
    model: GLiNER2Like,
    texts: list[str],
    labels: list[str],
    *,
    threshold: float,
    chunk_length: int,
    overlap: int,
    flat_ner: bool,
    inference_batch_size: int,
) -> list[list[GlinerEntity]]:
    """Detect entities in overlapping native word windows with source-safe spans."""
    if not labels:
        return [[] for _ in texts]
    _validate_chunk_params(chunk_length, overlap)
    if inference_batch_size < 1:
        raise ValueError("inference_batch_size must be >= 1")

    chunks = [
        chunk
        for text_index, source_text in enumerate(texts)
        for chunk in _create_text_chunks(text_index, source_text, chunk_length, overlap, model.processor.word_splitter)
    ]
    results: list[list[GlinerEntity]] = [[] for _ in texts]
    if not chunks:
        return results

    requested_labels_by_inference_label: dict[str, list[Label]] = {}
    for label in dict.fromkeys(labels):
        inference_label = _INFERENCE_LABELS.get(label, label)
        requested_labels_by_inference_label.setdefault(inference_label, []).append(Label(label))

    policy = overlap_policy(flat_ner)
    raw_results = model.batch_extract_entities(
        [chunk.text for chunk in chunks],
        list(requested_labels_by_inference_label),
        batch_size=inference_batch_size,
        threshold=threshold,
        include_confidence=True,
        include_spans=True,
        overlap_policy=policy,
    )
    if not isinstance(raw_results, list) or len(raw_results) != len(chunks):
        raise ValueError("Unexpected GLiNER2 batch result shape.")
    for chunk, raw_result in zip(chunks, raw_results, strict=True):
        for raw_entity in flatten_result(raw_result):
            entity = _ground_chunk_entity(raw_entity, chunk.text)
            if entity is None:
                continue
            shifted = entity.shifted(chunk.offset)
            for requested_label in requested_labels_by_inference_label.get(shifted.label, []):
                results[chunk.text_index].append(replace(shifted, label=requested_label))
    return [_resolve_document_overlaps(entities, policy) for entities in results]


def _validate_chunk_params(chunk_length: int, overlap: int) -> None:
    if chunk_length < 1:
        raise ValueError("chunk_length must be >= 1")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    if overlap >= chunk_length:
        raise ValueError("overlap must be less than chunk_length")


def _create_text_chunks(
    text_index: int,
    text: str,
    chunk_length: int,
    overlap: int,
    word_splitter: _WordSplitter,
) -> list[Chunk]:
    """Window the model's native word boundaries without changing source coordinates."""
    words = [(start, end) for _, start, end in word_splitter(text, False)]
    chunks: list[Chunk] = []
    for first in range(0, len(words), chunk_length - overlap):
        last = min(first + chunk_length, len(words))
        start, end = words[first][0], words[last - 1][1]
        chunks.append(Chunk(text_index, start, text[start:end]))
        if last == len(words):
            break
    return chunks


def _ground_chunk_entity(entity: GlinerEntity, chunk: str) -> GlinerEntity | None:
    """Remove the pinned GLiNER2 implementation's single synthetic terminal period."""
    start, end = entity.span
    invalid_span = f"GLiNER2 returned inconsistent offsets [{start}, {end}) for a chunk of length {len(chunk)}"
    if not entity.text.strip():
        raise ValueError(invalid_span)
    if 0 <= start < end <= len(chunk) and entity.text == chunk[start:end]:
        return entity
    appended = bool(chunk) and not chunk.endswith((".", "!", "?"))
    if appended and 0 <= start <= len(chunk) and end == len(chunk) + 1 and entity.text == chunk[start:] + ".":
        if start == len(chunk):
            return None
        return replace(entity, span=WireSpan(start, len(chunk)), text=chunk[start:])
    raise ValueError(invalid_span)


def _keep_outermost(candidates: Sequence[GlinerEntity]) -> list[GlinerEntity]:
    """Drop every entity whose span lies strictly inside another candidate's span."""
    return [e for e in candidates if not any(other.span.strictly_contains(e.span) for other in candidates)]


def _best_disjoint(candidates: Sequence[GlinerEntity]) -> list[GlinerEntity]:
    """Keep the entities on the span set of maximum total score, with every label on each chosen span."""
    representatives: dict[WireSpan, GlinerEntity] = {}
    for entity in candidates:
        representatives.setdefault(entity.span, entity)
    chosen = {entity.span for entity in _maximum_score_non_overlapping(list(representatives.values()))}
    return [e for e in candidates if e.span in chosen]


Resolver = Callable[[Sequence[GlinerEntity]], list[GlinerEntity]]
_RESOLVERS: Mapping[OverlapPolicy, Resolver] = {"allow": list, "longest": _keep_outermost, "disallow": _best_disjoint}


def _resolve_document_overlaps(entities: Sequence[GlinerEntity], policy: OverlapPolicy) -> list[GlinerEntity]:
    """Apply GLiNER2 overlap semantics again after document-offset remapping."""
    distinct: list[GlinerEntity] = []
    seen: set[tuple[WireSpan, Label]] = set()
    for entity in sorted(entities, key=attrgetter("rank")):
        if (entity.span, entity.label) not in seen:
            seen.add((entity.span, entity.label))
            distinct.append(entity)
    return sorted(_RESOLVERS[policy](distinct), key=lambda e: (*e.span, e.label))


class Selection(NamedTuple):
    """A set of disjoint entities and its total score."""

    score: float
    picks: tuple[GlinerEntity, ...]

    def with_pick(self, entity: GlinerEntity) -> Selection:
        return Selection(self.score + entity.score, (*self.picks, entity))

    def order(self) -> tuple[float, int, tuple[tuple[float, int, int], ...]]:
        """Preference key, smallest first: higher score, then more picks, then better-ranked picks."""
        return (-self.score, -len(self.picks), tuple(sorted(e.rank for e in self.picks)))


def _maximum_score_non_overlapping(candidates: Sequence[GlinerEntity]) -> list[GlinerEntity]:
    """Return the maximum-total-score disjoint span set."""
    by_end = sorted(candidates, key=lambda e: (e.span.end, e.span.start, -e.score))
    ends = [e.span.end for e in by_end]
    best = [Selection(0.0, ())]
    for index, entity in enumerate(by_end):
        predecessor = bisect.bisect_right(ends, entity.span.start, 0, index) - 1
        # min() keeps the earlier argument on ties, so skipping the entity wins unless taking it is strictly better.
        best.append(min(best[index], best[predecessor + 1].with_pick(entity), key=Selection.order))
    return list(best[-1].picks)
