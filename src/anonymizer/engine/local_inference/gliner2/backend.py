# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native GLiNER2 loading and inference for the native server."""

from __future__ import annotations

import bisect
import gc
import logging
import os
import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from operator import attrgetter
from pathlib import Path
from typing import NamedTuple, Protocol, cast, get_args

try:
    from .contract import (  # noqa: TID252 - direct-script fallback keeps server dependencies isolated
        ATTENTION_ENV,
        MEMORY_LIMIT_ENV,
        Attention,
        AttentionRequest,
        DetectorOutOfMemory,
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
        MEMORY_LIMIT_ENV,
        Attention,
        AttentionRequest,
        DetectorOutOfMemory,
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


class _Tokenizer(Protocol):
    def tokenize(self, text: str, /) -> list[str]: ...


class _Record(Protocol):
    @property
    def input_ids(self) -> Sequence[int]: ...


class _Processor(Protocol):
    @property
    def word_splitter(self) -> _WordSplitter: ...


class _TokenizingProcessor(_Processor, Protocol):
    @property
    def tokenizer(self) -> _Tokenizer: ...

    def transform_record(self, text: str, schema: object) -> _Record: ...


class _SchemaBuilder(Protocol):
    def entities(self, entity_types: list[str]) -> object: ...


class GLiNER2Like(Protocol):
    """The part of the GLiNER2 model this module uses."""

    @property
    def processor(self) -> _Processor: ...

    def batch_extract_entities(self, texts: list[str], labels: list[str], **options: object) -> Sequence[object]: ...


class _BoundedGLiNER2(GLiNER2Like, Protocol):
    """What bounded windows and batches also need: the processor's tokenizer and the schema builder."""

    @property
    def processor(self) -> _TokenizingProcessor: ...

    def create_schema(self) -> _SchemaBuilder: ...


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

    Before disentangled-flash 1.1.2, DisentangledFlash kept separate position plans for every distinct input
    length, so latency and GPU memory grew with the number of distinct lengths seen. 1.1.2 fixes this, and the
    server requires it. DisentangledFlash stays opt-in.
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


def _clean_up(cleanup: Callable[[], object]) -> None:
    """Run a memory cleanup whose failure must not replace the outcome it follows; log the class name only."""
    try:
        cleanup()
    except Exception as exc:
        logger.warning("GLiNER2 memory cleanup failed: %s", type(exc).__name__)


# --- Memory budget -------------------------------------------------------------------------------------------------

_MIB = 1 << 20
_GIB = 1 << 30
# Peak bytes for one window of L model tokens (schema plus text) are about a*L^2 + b*L; a batch of n windows padded to
# L costs n times that. Measured on CPU, float32, standard attention, gliner2 2.1.0 (within 6% at every measured shape).
_CPU_BYTES_PER_TOKEN_SQUARED = 222.0
_CPU_BYTES_PER_TOKEN = 118_000.0
_COST_MARGIN = 1.25
_CPU_SHARE = 0.5
_CPU_DEFAULT_AVAILABLE = 4 * _GIB
_CUDA_SHARE = 0.8
_CUDA_MIN_HEADROOM = 512 * _MIB
_CUDA_HEADROOM_SHARE = 0.05
# Return cached CUDA blocks after a group once the reserved pool grew this far above its post-load size.
_CUDA_TRIM_ABOVE = _GIB
_MEMORY_UNITS: Mapping[str, int] = {
    "": 1,
    "b": 1,
    "kb": 10**3,
    "mb": 10**6,
    "gb": 10**9,
    "kib": 1 << 10,
    "mib": _MIB,
    "gib": _GIB,
}


@dataclass(frozen=True)
class _CostModel:
    """Bytes one window of ``tokens`` model tokens needs: ``per_token_squared * L^2 + per_token * L``."""

    per_token_squared: float
    per_token: float

    def window_bytes(self, tokens: int) -> float:
        return self.per_token_squared * tokens * tokens + self.per_token * tokens


_CPU_COST = _CostModel(_CPU_BYTES_PER_TOKEN_SQUARED * _COST_MARGIN, _CPU_BYTES_PER_TOKEN * _COST_MARGIN)


class MemoryBudget(Protocol):
    """What batch planning needs from a device: the bytes a batch may use now, and a window's cost."""

    def bytes_available(self) -> float: ...

    def window_bytes(self, tokens: int) -> float: ...

    def make_room(self, planned: float) -> float | None:
        """Before a batch planned to use ``planned`` bytes: free what it needs, and return the new bytes available
        if that changed them (``None`` otherwise)."""
        ...

    def release(self) -> None: ...

    def after_group(self) -> None: ...


@dataclass(frozen=True)
class _CpuBudget:
    """Half of the memory available to this process, read before every batch."""

    cost: _CostModel = _CPU_COST
    cap: int | None = None

    def bytes_available(self) -> float:
        available = _host_available_memory()
        if available is None:
            available = self.cap if self.cap is not None else _CPU_DEFAULT_AVAILABLE
        return _capped(_CPU_SHARE * available, self.cap)

    def window_bytes(self, tokens: int) -> float:
        return self.cost.window_bytes(tokens)

    def make_room(self, planned: float) -> float | None:
        return None

    def release(self) -> None:
        _release_device_memory("cpu")

    def after_group(self) -> None:
        return None


@dataclass(frozen=True)
class _MpsBudget(_CpuBudget):
    """The memory Metal recommends for this process, less what it holds, with the CPU cost constants.

    No safety factor, as planned: Metal's recommendation already leaves room for the system.
    """

    def bytes_available(self) -> float:
        import torch

        free = torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()
        return _capped(max(free, 0), self.cap)

    def release(self) -> None:
        _release_device_memory("mps")


@dataclass(frozen=True)
class _CudaBudget:
    """Free device memory plus this process's unused cache, less headroom, read before every batch.

    With a ``cap`` the cap bounds what the process holds: a batch may use the cap less what is allocated, and
    ``make_room`` returns the allocator's cached blocks first whenever reserved memory plus the batch would cross it.
    Without a cap, cached blocks count as available: the allocator reuses them, and the device's free memory is the
    bound.
    """

    cost: _CostModel
    cap: int | None = None
    baseline_reserved: int = 0

    def bytes_available(self) -> float:
        import torch

        free, total = torch.cuda.mem_get_info()
        own_cache = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        headroom = max(_CUDA_MIN_HEADROOM, _CUDA_HEADROOM_SHARE * total)
        device = max(_CUDA_SHARE * (free + own_cache - headroom), 0.0)
        if self.cap is None:
            return device
        return max(min(device, float(self.cap - torch.cuda.memory_allocated())), 0.0)

    def make_room(self, planned: float) -> float | None:
        import torch

        if self.cap is None or torch.cuda.memory_reserved() + planned <= self.cap:
            return None
        torch.cuda.empty_cache()
        # What the allocator could not return still counts against the cap.
        return max(min(self.bytes_available(), float(self.cap - torch.cuda.memory_reserved())), 0.0)

    def window_bytes(self, tokens: int) -> float:
        return self.cost.window_bytes(tokens)

    def release(self) -> None:
        _release_device_memory("cuda")

    def after_group(self) -> None:
        """Return the cache a large group left reserved, so neighbours on the device can use it."""
        import torch

        if torch.cuda.memory_reserved() > self.baseline_reserved + _CUDA_TRIM_ABOVE:
            torch.cuda.empty_cache()


def _capped(value: float, cap: int | None) -> float:
    return value if cap is None else min(value, float(cap))


def _host_available_memory(root: Path = Path("/")) -> int | None:
    """Memory left to this process: the smaller of its cgroup v2 quota left and MemAvailable.

    A quota can exceed what the host has free, so both are read; whichever is readable is used when only one is.
    """
    quota = _cgroup_memory_left(root)
    host = _mem_available(root)
    readable = [value for value in (quota, host) if value is not None]
    return min(readable) if readable else None


def _cgroup_memory_left(root: Path) -> int | None:
    for group in _own_cgroups(root):
        try:
            limit = (group / "memory.max").read_text().strip()
            if limit != "max":
                current = int((group / "memory.current").read_text().strip())
                return max(int(limit) - current, 0)
        except (OSError, ValueError):
            continue
    return None


def _mem_available(root: Path) -> int | None:
    try:
        for line in (root / "proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _own_cgroups(root: Path) -> list[Path]:
    """This process's cgroup v2 directory (from /proc/self/cgroup), then the cgroup root."""
    base = root / "sys/fs/cgroup"
    groups: list[Path] = []
    try:
        for line in (root / "proc/self/cgroup").read_text().splitlines():
            if line.startswith("0::/") and line.strip() != "0::/":
                groups.append(base / line.strip()[4:])
    except (OSError, ValueError):  # ValueError covers a file that is not UTF-8.
        pass
    return [*groups, base]


def _parse_memory_limit(value: str | None) -> int | None:
    """Parse ``ANONYMIZER_LOCAL_GLINER2_MEMORY_LIMIT``: bytes, or a number with KB/MB/GB/KiB/MiB/GiB."""
    if value is None or not value.strip():
        return None
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([a-zA-Z]*)\s*", value)
    unit = _MEMORY_UNITS.get(match.group(2).lower()) if match else None
    if match is None or unit is None or float(match.group(1)) <= 0:
        raise ValueError(f"{MEMORY_LIMIT_ENV} must be a positive size such as 8GiB or 512MiB, not {value!r}.")
    limit = int(float(match.group(1)) * unit)
    if limit <= 0:
        raise ValueError(f"{MEMORY_LIMIT_ENV} must be at least one byte, not {value!r}.")
    return limit


def build_budget(loaded: LoadedModel) -> MemoryBudget:
    """The memory budget for the loaded model's device, calibrated on CUDA."""
    cap = _parse_memory_limit(os.getenv(MEMORY_LIMIT_ENV))
    if loaded.device == "cpu":
        return _CpuBudget(cap=cap)
    if loaded.device == "mps":
        return _MpsBudget(cap=cap)
    return _cuda_budget(cast(_BoundedGLiNER2, loaded.model), cap)


def _cuda_budget(model: _BoundedGLiNER2, cap: int | None) -> _CudaBudget:
    import torch

    cost = _calibrate_or_fall_back(model, "cuda")
    torch.cuda.empty_cache()  # Read the trim baseline without the calibration's cached blocks.
    return _CudaBudget(cost=cost, cap=cap, baseline_reserved=torch.cuda.memory_reserved())


def _calibrate_or_fall_back(model: _BoundedGLiNER2, device: Device) -> _CostModel:
    """Calibrate the cost model; if calibration fails for any reason, plan with the CPU constants.

    ``except Exception`` lets KeyboardInterrupt and SystemExit through.
    """
    try:
        return _calibrate_cuda(model)
    except Exception as exc:
        failure = type(exc).__name__  # The class name only: no message text, no exception or frames kept.
    _clean_up(lambda: _release_device_memory(device))
    logger.warning("GLiNER2 memory calibration failed (%s); planning batches with the CPU cost constants", failure)
    return _CPU_COST


def _calibrate_cuda(model: _BoundedGLiNER2) -> _CostModel:
    """Fit a and b from the peak allocation of two synthetic windows at batch size 1.

    Checked on one A100 run in float32 with standard attention, which gave a = 236.1 bytes per token² and
    b = 90,624 bytes per token. dtype and the attention kernel change them, which is why they are calibrated on
    the running model rather than fixed.
    """
    import torch

    schema_tokens = _schema_tokens(model, _WARMUP_LABELS)
    points: list[tuple[int, float]] = []
    for text_tokens in (_WINDOW_TOKENS, _WINDOW_TOKENS // 2):
        text = _synthetic_text(model.processor, text_tokens)
        tokens = schema_tokens + _count_text_tokens(model.processor, _word_counter(model.processor), text)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        model.batch_extract_entities([text], _WARMUP_LABELS, batch_size=1, threshold=0.5)
        torch.cuda.synchronize()
        points.append((tokens, float(torch.cuda.max_memory_allocated() - base)))
    (l1, p1), (l2, p2) = points
    determinant = l1 * l1 * l2 - l2 * l2 * l1
    a = (p1 * l2 - p2 * l1) / determinant if determinant else 0.0
    b = (l1 * l1 * p2 - l2 * l2 * p1) / determinant if determinant else max(p1 / l1, p2 / l2)
    if a < 0:
        a, b = 0.0, max(p1 / l1, p2 / l2)
    if b < 0:
        a, b = max(p1 / (l1 * l1), p2 / (l2 * l2)), 0.0
    logger.info("GLiNER2 memory calibration: %.1f bytes/token^2, %.0f bytes/token", a, b)
    return _CostModel(a * _COST_MARGIN, b * _COST_MARGIN)


def _synthetic_text(processor: _TokenizingProcessor, text_tokens: int) -> str:
    words = ("alice", "smith", "lives", "in", "paris", "and", "works", "at", "acme")
    count = _word_counter(processor)
    chosen: list[str] = []
    total = 0
    while total < text_tokens:
        word = words[len(chosen) % len(words)]
        chosen.append(word)
        total += count(word)
    return " ".join(chosen)


# --- Bounded windows and batches -----------------------------------------------------------------------------------

_WINDOW_TOKENS = 1024
"""Most text tokens in one model window; a word window over it is split into overlapping parts."""
_WINDOW_OVERLAP_TOKENS = 128
"""Text tokens consecutive parts of a split window share."""


class _Unit(NamedTuple):
    """A word (or a piece of an over-long word) of a window: character range in the window, and model tokens."""

    start: int
    end: int
    tokens: int


def _word_counter(processor: _TokenizingProcessor) -> Callable[[str], int]:
    """Model tokens of one lower-cased word, as the processor tokenizes text words."""
    tokenize = processor.tokenizer.tokenize
    cache: dict[str, int] = {}

    def count(word: str) -> int:
        tokens = cache.get(word)
        if tokens is None:
            tokens = cache[word] = len(tokenize(word))
        return tokens

    return count


def _count_text_tokens(processor: _Processor, count: Callable[[str], int], text: str) -> int:
    return sum(count(word) for word, _, _ in processor.word_splitter(text, True))


def _schema_tokens(model: _BoundedGLiNER2, labels: list[str]) -> int:
    """Model tokens of the schema plus the empty text's synthetic period: L of a window minus its text tokens."""
    schema = model.create_schema().entities(labels)
    return len(model.processor.transform_record("", schema).input_ids)


def _window_tokens(processor: _Processor, count: Callable[[str], int], text: str) -> list[_Unit]:
    """The model's words of a window with their token counts."""
    return [_Unit(start, end, count(word)) for word, start, end in processor.word_splitter(text, True)]


def _cut_word(text: str, unit: _Unit, limit: int, count_text: Callable[[str], int]) -> list[_Unit]:
    """Cut a word over ``limit`` tokens by characters into the longest pieces of at most ``limit`` tokens.

    Each piece gallops from its start (``limit``, then twice as many characters, ...) before bisecting, so the text
    probed is proportional to the piece, not to the rest of the word. Cuts avoid separating a combining mark from its
    base or splitting at a zero-width joiner, within 32 code points.
    """

    def fits(end: int) -> bool:
        return count_text(text[start:end]) <= limit

    pieces: list[_Unit] = []
    start = unit.start
    while start < unit.end:
        low, step = start + 1, limit
        while start + step < unit.end and fits(start + step):
            low, step = start + step, step * 2
        high = min(start + step, unit.end)
        if high == unit.end and fits(high):
            low = high
        else:
            high -= 1
            while low < high:
                middle = (low + high + 1) // 2
                if fits(middle):
                    low = middle
                else:
                    high = middle - 1
        low = _grapheme_boundary(text, start, low, unit.end)
        pieces.append(_Unit(start, low, count_text(text[start:low])))
        start = low
    return pieces


_GRAPHEME_BACKOFF = 32


def _grapheme_boundary(text: str, start: int, cut: int, end: int) -> int:
    """Move a cut back while it would separate a combining mark or a zero-width joiner from its base.

    The back-off stops after ``_GRAPHEME_BACKOFF`` code points or at the piece start; then (a long run of marks with
    no base) the original cut stands, so such a run is not cut into one-character pieces.
    """

    def inside(position: int) -> bool:
        return unicodedata.category(text[position]).startswith("M") or "\u200d" in (text[position], text[position - 1])

    if not start < cut < end:
        return cut
    moved = cut
    while inside(moved):
        moved -= 1
        if moved <= start or cut - moved > _GRAPHEME_BACKOFF:
            return cut  # No boundary close enough: keep the piece full rather than cut it short.
    return moved


def _split_window(
    text: str,
    units: Sequence[_Unit],
    limit: int,
    overlap: int,
    count_text: Callable[[str], int],
    probe_text: Callable[[str], int] | None = None,
) -> list[tuple[int, int]]:
    """Split a window into parts of at most ``limit`` tokens at word boundaries.

    Consecutive parts share at least ``overlap`` tokens, less only where the next word would not fit otherwise.
    ``probe_text`` counts the pieces tried while cutting an over-long word (default ``count_text``).
    """
    probe = probe_text or count_text
    bounded = [
        piece for unit in units for piece in (_cut_word(text, unit, limit, probe) if unit.tokens > limit else [unit])
    ]
    parts: list[tuple[int, int]] = []
    first = 0
    while True:
        last, total = first, 0
        while last < len(bounded) and total + bounded[last].tokens <= limit:
            total += bounded[last].tokens
            last += 1
        last = max(last, first + 1)
        # Adjacent pieces of a cut word re-join into one word; count the part as the model will see it.
        while last > first + 1 and count_text(text[bounded[first].start : bounded[last - 1].end]) > limit:
            last -= 1
        parts.append((bounded[first].start, bounded[last - 1].end))
        if last == len(bounded):
            return parts
        # Step back over up to ``overlap`` tokens, but never so far that the next part could not take a new word.
        following, shared = last, 0
        while (
            following - 1 > first
            and shared < overlap
            and shared + bounded[following - 1].tokens + bounded[last].tokens <= limit
        ):
            following -= 1
            shared += bounded[following].tokens
        first = following


def _bounded_chunks(
    processor: _TokenizingProcessor, chunks: Sequence[Chunk], limit: int | None, count: Callable[[str], int]
) -> tuple[list[Chunk], list[int]]:
    """Split every window over ``limit`` text tokens; return the windows and their text-token counts."""
    tokenize = processor.tokenizer.tokenize

    def count_text(text: str) -> int:
        return _count_text_tokens(processor, count, text)

    def probe_text(text: str) -> int:
        # Pieces probed while cutting a word are not cached: each is seen once.
        return sum(len(tokenize(word)) for word, _, _ in processor.word_splitter(text, True))

    bounded: list[Chunk] = []
    lengths: list[int] = []
    for chunk in chunks:
        units = _window_tokens(processor, count, chunk.text)
        tokens = sum(unit.tokens for unit in units)
        if limit is None or tokens <= limit:
            bounded.append(chunk)
            lengths.append(tokens)
            continue
        for start, end in _split_window(chunk.text, units, limit, _WINDOW_OVERLAP_TOKENS, count_text, probe_text):
            part = chunk.text[start:end]
            bounded.append(Chunk(chunk.text_index, chunk.offset + start, part))
            lengths.append(count_text(part))
    return bounded, lengths


def _batch_size(available: float, per_window: float, most: int) -> int:
    """Windows of ``per_window`` bytes that fit ``available``: at least one, at most ``most``."""
    return max(1, min(most, int(available // per_window) if per_window > 0 else most))


def _plan_batches(lengths: Sequence[int], budget: MemoryBudget, cap: int) -> Iterator[list[int]]:
    """Group window indices longest first; each batch fits the budget read just before it, at most ``cap`` windows.

    A batch costs its size times its first (longest) window's cost. A window over the budget is sent alone, not
    refused; if it still runs out of memory, the caller raises. Before each batch the budget may free cached memory
    (``make_room``); the batch is then re-sized to what is available after that.
    """
    order = sorted(range(len(lengths)), key=lambda index: (-lengths[index], index))
    position = 0
    while position < len(order):
        per_window = budget.window_bytes(lengths[order[position]])
        remaining = min(cap, len(order) - position)
        size = _batch_size(budget.bytes_available(), per_window, remaining)
        after = budget.make_room(size * per_window)
        if after is not None:
            size = _batch_size(after, per_window, remaining)
        yield order[position : position + size]
        position += size


def _extract_in_batches(
    model: GLiNER2Like,
    texts: Sequence[str],
    lengths: Sequence[int],
    labels: list[str],
    options: Mapping[str, object],
    budget: MemoryBudget,
    cap: int,
    text_count: int,
) -> list[object]:
    """Run planned batches, retrying a batch that runs out of memory in halves; results in input order."""
    results: list[object] = [None] * len(texts)
    # An explicit stack, not a recursive closure: a closure would form a reference cycle holding the request's texts.
    for planned in _plan_batches(lengths, budget, cap):
        pending = [planned]
        while pending:
            batch = pending.pop()
            try:
                raw = model.batch_extract_entities([texts[i] for i in batch], labels, batch_size=len(batch), **options)
            except Exception as exc:
                if not _is_out_of_memory(exc):
                    raise
            else:
                if not isinstance(raw, list) or len(raw) != len(batch):
                    raise ValueError("Unexpected GLiNER2 batch result shape.")
                for index, result in zip(batch, raw, strict=True):
                    results[index] = result
                continue
            # Released outside the handler, so the failing frames are already gone.
            _clean_up(budget.release)
            if len(batch) == 1:
                raise DetectorOutOfMemory(texts=text_count, window_tokens=lengths[batch[0]])
            half = len(batch) // 2
            pending.append(batch[half:])
            pending.append(batch[:half])
    _clean_up(budget.after_group)
    return results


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
    budget: MemoryBudget | None = None,
    window_tokens: int | None = _WINDOW_TOKENS,
) -> list[list[GlinerEntity]]:
    """Detect entities in overlapping native word windows with source-safe spans.

    With a ``budget``, windows over ``window_tokens`` text tokens are split into overlapping parts and batches are
    packed by model tokens to fit the budget, ``inference_batch_size`` being an upper bound. Without one, all windows
    go to the model in one call batched by count only.
    """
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
    inference_labels = list(requested_labels_by_inference_label)
    options: dict[str, object] = {
        "threshold": threshold,
        "include_confidence": True,
        "include_spans": True,
        "overlap_policy": policy,
    }
    if budget is None:
        raw_results = model.batch_extract_entities(
            [chunk.text for chunk in chunks], inference_labels, batch_size=inference_batch_size, **options
        )
    else:
        bounded = cast(_BoundedGLiNER2, model)  # The loaded GLiNER2 model; the count-only path needs less.
        count = _word_counter(bounded.processor)
        chunks, text_tokens = _bounded_chunks(bounded.processor, chunks, window_tokens, count)
        schema_tokens = _schema_tokens(bounded, inference_labels)
        raw_results = _extract_in_batches(
            model,
            [chunk.text for chunk in chunks],
            [schema_tokens + tokens for tokens in text_tokens],
            inference_labels,
            options,
            budget,
            inference_batch_size,
            len(texts),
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
