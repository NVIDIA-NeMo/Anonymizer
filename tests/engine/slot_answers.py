# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scripted answers for Substitute's per-slot request, which the model must answer by id.

``SlotAnswers`` scripts the model call of a map workflow. ``by_id`` turns an adapter stub's answer in the pair shape
into the id shape, reading the request from its ``_slots_for_replace`` cell. ``wire_answers`` answers at the HTTP
boundary, where the response schema DataDesigner sends says which shape is asked for. Each raises when it cannot find
the request it must answer, so a stub cannot fall back to an answer the response schema would reject."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import pandas as pd

from anonymizer.engine.constants import COL_ENTITIES_FOR_REPLACE, COL_REPLACEMENT_MAP, COL_SLOTS_FOR_REPLACE
from anonymizer.engine.graph_core.session import normalize
from anonymizer.engine.ndd.adapter import FailedRecord
from anonymizer.engine.ndd.backend import BackendRun
from anonymizer.engine.replace.llm_replace_workflow import LlmReplaceWorkflow


class SlotAnswers(LlmReplaceWorkflow):
    """Answers each request line by its id with ``names[shown spelling]``, and omits a line whose spelling has no
    name. ``failed`` is reported by the first call. Each call's batch frame is kept in ``calls``."""

    def __init__(self, names: Mapping[str, str], failed: Sequence[FailedRecord] = ()) -> None:
        self.names = dict(names)
        self.failed = list(failed)
        self.calls: list[pd.DataFrame] = []

    def _run_slot_generation(self, dataframe: pd.DataFrame, **_: Any) -> BackendRun:
        self.calls.append(dataframe.copy())
        out = dataframe.copy().reset_index(drop=True)
        out[COL_REPLACEMENT_MAP] = pd.Series(
            [
                {
                    "replacements": [
                        {"id": line["id"], "synthetic": self.names[line["value"]]}
                        for line in lines
                        if line["value"] in self.names
                    ]
                }
                for lines in out[COL_SLOTS_FOR_REPLACE]
            ],
            dtype=object,
        )
        failed = self.failed if len(self.calls) == 1 else []
        return BackendRun(out, failed, tuple(range(len(out))), None)


def by_id(frame: pd.DataFrame) -> pd.DataFrame:
    """``frame``, a stubbed workflow output, with its per-slot request answered by id.

    A frame without ``_replacement_map`` is not a map answer and is returned as is, as is the pair request's
    (``_entities_for_replace``: Substitute under a stable Session, and Rewrite). For the per-slot request, each line of a
    row's ``_slots_for_replace`` cell takes the first pair-shaped entry whose original is the line's value, folded,
    under one of its labels, else under any label; a line with none stays unanswered. An entry that already has an id
    is kept as is. Raises when a map answer has neither request, or a per-slot row lists no line."""
    if COL_REPLACEMENT_MAP not in frame.columns:
        return frame
    if COL_SLOTS_FOR_REPLACE not in frame.columns:
        if COL_ENTITIES_FOR_REPLACE in frame.columns:
            return frame
        raise AssertionError("A map answer for a frame that carries neither the per-slot nor the pair request")
    cells = []
    for lines, cell in zip(frame[COL_SLOTS_FOR_REPLACE], frame[COL_REPLACEMENT_MAP]):
        if not isinstance(lines, list) or not lines:
            raise AssertionError("A per-slot request row lists no id line")
        items = cell.get("replacements") if isinstance(cell, Mapping) else None
        if not isinstance(items, list):
            cells.append(cell)  # a malformed answer, kept as scripted
            continue
        answers = [item for item in items if isinstance(item, Mapping) and "id" in item]
        pairs = [item for item in items if isinstance(item, Mapping) and "id" not in item]
        for line in lines:
            labels = str(line["labels_str"]).split(", ")
            same = [e for e in pairs if normalize(str(e.get("original"))) == normalize(str(line["value"]))]
            chosen = next((e for e in same if e.get("label") in labels), same[0] if same else None)
            if chosen is not None:
                answers.append({"id": line["id"], "synthetic": chosen["synthetic"]})
        cells.append({**cell, "replacements": answers})
    return frame.assign(**{COL_REPLACEMENT_MAP: pd.Series(cells, index=frame.index, dtype=object)})


_SCHEMA = re.compile(r"<response_schema>\s*(\{.*?\})\s*</response_schema>", re.S)
_ALIAS_LINE = re.compile(r'^- (c\d+) "(.*)" \(', re.M)  # one rendered per-slot request line


def wire_answers(text: str, synthetic: Callable[[str], str]) -> dict[str, list[dict[str, str]]] | None:
    """At the HTTP boundary: ``None`` unless the response schema in the request ``text`` is the per-slot one (its
    replacement items carry ``id``); then every request line answered by id with ``synthetic(shown value)``. Raises
    when the schema asks for ids and no request line is found."""
    schemas = [json.loads(found) for found in _SCHEMA.findall(text)]
    if not any('"id"' in json.dumps(schema.get("$defs", {})) for schema in schemas):
        return None
    lines = _ALIAS_LINE.findall(text)
    if not lines:
        raise AssertionError("The per-slot response schema was sent with no id line to answer")
    return {"replacements": [{"id": alias, "synthetic": synthetic(value)} for alias, value in lines]}
