# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the three Replace judges share: the replacement pairs they read, and the ``prepare`` and passthrough rule
built on them.

A judge scores what Replace applied: of the map's pairs, only those Replace used for at least one span of the row's
text. A pair whose entity is nested in another (the outer span is replaced) or whose original never occurs at an
entity span is not sent to the judge.
"""

from __future__ import annotations

from typing import ClassVar

import pandas as pd

from anonymizer.engine.constants import COL_FINAL_ENTITIES, COL_REPLACEMENT_MAP, COL_TEXT
from anonymizer.engine.evaluation.judge_base import _BaseJudgeWorkflow
from anonymizer.engine.replace.strategies import _parse_replacements, replacement_edits
from anonymizer.engine.row_partitioning import cell_text
from anonymizer.engine.schemas import EntitiesSchema, EntityReplacementMapSchema


def replacement_pairs(raw_map: object) -> list[dict[str, str]]:
    """Flatten COL_REPLACEMENT_MAP into Jinja-friendly ``{original, label, synthetic}`` dicts.

    Accepts the dict-wrapper form ``{"replacements": [...]}``, an ``EntityReplacementMapSchema`` instance, or a JSON
    string. Returns an empty list for anything malformed.
    """
    return [
        {"original": r.original, "label": r.label, "synthetic": r.synthetic}
        for r in EntityReplacementMapSchema.from_raw(raw_map, on_invalid="drop")
    ]


def applied_pairs(raw_map: object, text: object, raw_entities: object) -> list[dict[str, str]]:
    """``replacement_pairs(raw_map)`` less the pairs Replace did not apply to ``text`` at ``raw_entities``' spans.

    Replace's own rule decides (``replacement_edits``, with the value-only fallback Replace allows): a pair is
    applied when some edit replaced its original with its synthetic.
    """
    pairs = replacement_pairs(raw_map)
    if not pairs:
        return pairs
    source = cell_text(text)
    entities = EntitiesSchema.from_raw(raw_entities).entities
    spans = tuple((e.start_position, e.end_position, e.value, e.label) for e in entities)
    # Over-counts toward including: these are all final entities, without Replace's covered-span collapse
    # (``accepted_mentions``), so an inner pair under an outer span that has no substitute can stand as an edit here
    # and count as applied although Replace kept the outer span. Such a pair is judged, as every pair was before.
    edits, _ = replacement_edits(source, spans, _parse_replacements(raw_map), allow_value_fallback=True)
    applied = {(source[edit.span.slice], edit.replacement) for edit in edits}
    return [pair for pair in pairs if (pair["original"], pair["synthetic"]) in applied]


class _ReplaceJudgeWorkflow(_BaseJudgeWorkflow):
    """A Replace judge: its prompt reads the row's applied replacement pairs from ``PAIRS_COL``, and a row with fewer
    than ``MIN_PAIRS`` of them trivially passes. A frame without the text and entity columns keeps every map pair."""

    PAIRS_COL: ClassVar[str]
    MIN_PAIRS: ClassVar[int] = 1

    def prepare(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        working_df = dataframe.copy()
        if COL_TEXT in working_df.columns and COL_FINAL_ENTITIES in working_df.columns:
            working_df[self.PAIRS_COL] = [
                applied_pairs(raw_map, text, entities)
                for raw_map, text, entities in zip(
                    working_df[COL_REPLACEMENT_MAP], working_df[COL_TEXT], working_df[COL_FINAL_ENTITIES]
                )
            ]
        else:
            working_df[self.PAIRS_COL] = working_df[COL_REPLACEMENT_MAP].apply(replacement_pairs)
        return working_df

    def _passthrough_mask(self, dataframe: pd.DataFrame) -> pd.Series:
        return dataframe[self.PAIRS_COL].apply(lambda items: items is None or len(items) < self.MIN_PAIRS)
