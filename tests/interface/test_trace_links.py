# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline comparison of caller-declared trace remapping through the public SDK."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import count

import pandas as pd
import pytest

import anonymizer as a
from anonymizer.engine.constants import COL_TEXT, RECORD_ID_COLUMN

Path = tuple[str | int, ...]


@dataclass(frozen=True)
class ToolLink:
    definition: Path
    references: tuple[Path, ...]
    preserve: bool = False


class Detector:
    def __init__(self, omit: str | None = None) -> None:
        self.omit = omit
        self.calls = 0

    def run(self, dataframe: pd.DataFrame, **_: object) -> a.DetectorResult:
        self.calls += 1
        rows = []
        for identifier, value in dataframe[[RECORD_ID_COLUMN, COL_TEXT]].itertuples(index=False, name=None):
            if identifier == self.omit:
                continue
            span = (a.DetectedSpan(0, len(value), "tool_id", value),) if value.startswith("TK-") else ()
            rows.append(a.DetectorRow(identifier, span))
        return a.DetectorResult(tuple(reversed(rows)))


def _read_id(trace: object, path: Path, json_paths: set[Path]) -> str:
    node = trace
    for depth, part in enumerate(path):
        if path[:depth] in json_paths:
            while isinstance(node, str):
                node = json.loads(node)
        if isinstance(part, str) and isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(part, int) and isinstance(node, list) and 0 <= part < len(node):
            node = node[part]
        else:
            raise ValueError("Missing tool link path.")
    if not isinstance(node, str) or not node.strip():
        raise ValueError("Expected a nonblank string tool ID.")
    return node


def redact_trace_links(
    sdk: a.Anonymizer,
    data: a.TraceInput,
    links: Sequence[ToolLink],
    *,
    detect: a.Detect,
    json_paths: Sequence[Path] = (),
) -> object | None:
    """Return the verified trace for export, or None if it cannot be verified.

    The caller must supply every call and reference in one ID namespace, including
    preserved IDs. Use source paths on a trace without drops.
    """
    if len(data.traces) != 1 or "drop" in data.dispositions.values():
        raise ValueError("Expected one trace with no dropped paths.")
    if not links:
        return None

    documents = set(json_paths)
    trace = data.traces[0]
    groups: dict[str, ToolLink] = {}
    paths: set[Path] = set()
    try:
        for link in links:
            sites = (link.definition, *link.references)
            original = _read_id(trace, link.definition, documents)
            if original in groups or len(set(sites)) != len(sites) or paths.intersection(sites):
                return None
            if any(_read_id(trace, path, documents) != original for path in link.references):
                return None
            groups[original] = link
            paths.update(sites)
    except ValueError:
        return None

    # The label is the entire rendered ID. It encodes only an ordinal in this run.
    fresh_ids = (value for value in (f"anon-call-{i}" for i in count(1)) if value not in groups)
    expected: dict[Path, str] = {}
    labels: dict[Path, str] = {}
    for original, link in groups.items():
        replacement = original if link.preserve else next(fresh_ids)
        for path in (link.definition, *link.references):
            expected[path] = replacement
            if not link.preserve:
                labels[path] = replacement

    try:
        declared = data.structured(json_paths=json_paths, labels=labels)
    except a.InvalidConfigError:
        return None
    strategy = a.Redact(format_template="{label}", normalize_label=False)
    result = sdk.run(data=declared, config=a.AnonymizerConfig(detect=detect, replace=strategy))
    released = result.traces[0]
    if released is None:
        return None
    try:
        if all(_read_id(released, path, documents) == identifier for path, identifier in expected.items()):
            return released
    except ValueError:
        return None
    return None


_DETECT = a.Detect(entity_labels=["tool_id"], builtin_regexes=False)


@pytest.mark.parametrize("atif", [False, True], ids=["native", "atif"])
def test_structural_ids_need_distinct_masks_even_when_json_schema_still_matches(atif: bool) -> None:
    originals = ("TK-1200", "TK-1201", "anon-call-1")
    trace: dict[str, object]
    if atif:
        trace = {
            "steps": [
                {
                    "step_id": i + 1,
                    "tool_calls": [{"tool_call_id": identifier}],
                    "observation": {"results": [{"source_call_id": identifier, "content": "success"}]},
                }
                for i, identifier in enumerate(originals)
            ]
        }
        definitions = [("steps", i, "tool_calls", 0, "tool_call_id") for i in range(len(originals))]
        references = [("steps", i, "observation", "results", 0, "source_call_id") for i in range(len(originals))]
    else:
        trace = {
            "messages": [
                message
                for identifier in originals
                for message in [
                    {"role": "assistant", "tool_calls": [{"id": identifier}]},
                    {"role": "tool", "id": identifier, "content": "success"},
                ]
            ]
        }
        definitions = [("messages", 2 * i, "tool_calls", 0, "id") for i in range(len(originals))]
        references = [("messages", 2 * i + 1, "id") for i in range(len(originals))]
    links = [
        ToolLink(definition, (reference,), preserve=i == 2)
        for i, (definition, reference) in enumerate(zip(definitions, references, strict=True))
    ]
    data = a.bind_traces([trace], select=[*definitions[:2], *references[:2]])
    sdk = a.Anonymizer(detection_workflow=Detector())
    stock = sdk.run(data=data, config=a.AnonymizerConfig(detect=_DETECT, replace=a.Redact()))
    assert not stock.withheld
    assert [_read_id(stock.traces[0], path, set()) for path in definitions] == [
        "[REDACTED_TOOL_ID]",
        "[REDACTED_TOOL_ID]",
        "anon-call-1",
    ]
    assert [_read_id(stock.traces[0], path, set()) for path in references] == [
        _read_id(stock.traces[0], path, set()) for path in definitions
    ]

    released = redact_trace_links(sdk, data, links, detect=_DETECT)
    assert [_read_id(released, path, set()) for path in definitions] == ["anon-call-2", "anon-call-3", "anon-call-1"]
    assert [_read_id(released, path, set()) for path in references] == ["anon-call-2", "anon-call-3", "anon-call-1"]


@pytest.mark.parametrize("omit", [None, "2"], ids=["all-fields", "last-reference-missing"])
def test_trace_remapping_protects_escaped_repeated_reference_or_withholds_trace(omit: str | None) -> None:
    arguments = ("arguments",)
    trace = {"id": "TK-1200", "arguments": r'{ "refs": ["TK-1200", "TK-12\u00300"], "neutral": true }'}
    data = a.bind_traces([trace], select=[("id",), arguments])
    links = [ToolLink(("id",), ((*arguments, "refs", 0), (*arguments, "refs", 1)))]
    sdk = a.Anonymizer(detection_workflow=Detector(omit))
    result = redact_trace_links(sdk, data, links, detect=_DETECT, json_paths=[arguments])
    assert result == (
        None
        if omit
        else {"id": "anon-call-1", "arguments": '{ "refs": ["anon-call-1", "anon-call-1"], "neutral": true }'}
    )


@pytest.mark.parametrize("identifier", ["", "different", 123, None])
def test_invalid_declared_reference_prevents_export_and_detection(identifier: object) -> None:
    detector = Detector()
    data = a.bind_traces([{"id": "TK-1200", "ref": identifier}], select=[()])
    sdk = a.Anonymizer(detection_workflow=detector)
    assert redact_trace_links(sdk, data, [ToolLink(("id",), (("ref",),))], detect=_DETECT) is None
    assert detector.calls == 0


def test_trace_remapping_detects_change_to_a_declared_preserved_id() -> None:
    detector = Detector()
    data = a.bind_traces([{"id": "TK-1200", "ref": "TK-1200"}], select=[()])
    sdk = a.Anonymizer(detection_workflow=detector)
    assert redact_trace_links(sdk, data, [ToolLink(("id",), (("ref",),), preserve=True)], detect=_DETECT) is None
    assert detector.calls == 1


def test_ambiguous_source_ids_prevent_export_and_detection() -> None:
    detector = Detector()
    data = a.bind_traces([{"first": "TK-1200", "second": "TK-1200"}], select=[()])
    sdk = a.Anonymizer(detection_workflow=detector)
    links = [ToolLink(("first",), ()), ToolLink(("second",), ())]
    assert redact_trace_links(sdk, data, links, detect=_DETECT) is None
    assert detector.calls == 0


def test_empty_declarations_prevent_export_and_detection() -> None:
    detector = Detector()
    data = a.bind_traces([{"first": "TK-1200", "second": "TK-1201"}], select=[()])
    sdk = a.Anonymizer(detection_workflow=detector)
    assert redact_trace_links(sdk, data, [], detect=_DETECT) is None
    assert detector.calls == 0


def test_duplicate_decoded_keys_prevent_export_and_detection() -> None:
    detector = Detector()
    data = a.bind_traces([{"id": "TK-1200", "arguments": '{"ref":"TK-1201","ref":"TK-1200"}'}], select=[()])
    sdk = a.Anonymizer(detection_workflow=detector)
    links = [ToolLink(("id",), (("arguments", "ref"),))]
    assert redact_trace_links(sdk, data, links, detect=_DETECT, json_paths=[("arguments",)]) is None
    assert detector.calls == 0
