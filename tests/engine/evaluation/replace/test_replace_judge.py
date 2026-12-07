# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import cast

import pandas as pd
import pytest

from anonymizer.engine.constants import COL_FINAL_ENTITIES, COL_REPLACEMENT_MAP, COL_TEXT
from anonymizer.engine.evaluation.judge_base import _JudgeAdapter
from anonymizer.engine.evaluation.replace.attribute_fidelity_judge import AttributeFidelityJudgeWorkflow
from anonymizer.engine.evaluation.replace.relational_consistency_judge import RelationalConsistencyJudgeWorkflow
from anonymizer.engine.evaluation.replace.replace_judge import _ReplaceJudgeWorkflow
from anonymizer.engine.evaluation.replace.type_fidelity_judge import TypeFidelityJudgeWorkflow

_JUDGES = [TypeFidelityJudgeWorkflow, RelationalConsistencyJudgeWorkflow, AttributeFidelityJudgeWorkflow]

_TEXT = "Alice Smith met Bob in Paris."
_ENTITIES = {
    "entities": [
        {"value": "Alice Smith", "label": "full_name", "start_position": 0, "end_position": 11},
        {"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5},
        {"value": "Bob", "label": "first_name", "start_position": 16, "end_position": 19},
        {"value": "Paris", "label": "city", "start_position": 23, "end_position": 28},
    ]
}
_MAP = {
    "replacements": [
        {"original": "Alice Smith", "label": "full_name", "synthetic": "Maya Jones"},
        # Nested in "Alice Smith": Replace keeps the outer span, so this pair is never applied.
        {"original": "Alice", "label": "first_name", "synthetic": "Maya"},
        {"original": "Bob", "label": "first_name", "synthetic": "Tom"},
        {"original": "Paris", "label": "city", "synthetic": "Lyon"},
        # Its original is not in the text at all.
        {"original": "Carol", "label": "first_name", "synthetic": "Dana"},
    ]
}


def _judge(cls: type[_ReplaceJudgeWorkflow]) -> _ReplaceJudgeWorkflow:
    return cls(adapter=cast(_JudgeAdapter, object()))


@pytest.mark.parametrize("cls", _JUDGES)
def test_judges_read_only_the_pairs_replace_applied(cls: type[_ReplaceJudgeWorkflow]) -> None:
    frame = pd.DataFrame({COL_TEXT: [_TEXT], COL_FINAL_ENTITIES: [_ENTITIES], COL_REPLACEMENT_MAP: [_MAP]})
    pairs = _judge(cls).prepare(frame)[cls.PAIRS_COL].iloc[0]
    assert [pair["original"] for pair in pairs] == ["Alice Smith", "Bob", "Paris"]


@pytest.mark.parametrize("cls", _JUDGES)
def test_judges_read_every_pair_without_text_and_entities(cls: type[_ReplaceJudgeWorkflow]) -> None:
    pairs = _judge(cls).prepare(pd.DataFrame({COL_REPLACEMENT_MAP: [_MAP]}))[cls.PAIRS_COL].iloc[0]
    assert len(pairs) == 5


def test_a_row_whose_pairs_were_not_applied_passes_through() -> None:
    entities = {"entities": [{"value": "Bob", "label": "first_name", "start_position": 16, "end_position": 19}]}
    unapplied = {"replacements": [{"original": "Carol", "label": "first_name", "synthetic": "Dana"}]}
    judge = _judge(TypeFidelityJudgeWorkflow)
    frame = judge.prepare(
        pd.DataFrame({COL_TEXT: [_TEXT], COL_FINAL_ENTITIES: [entities], COL_REPLACEMENT_MAP: [unapplied]})
    )
    assert judge._passthrough_mask(frame).tolist() == [True]


def test_a_row_without_entity_spans_keeps_every_pair() -> None:
    judge = _judge(TypeFidelityJudgeWorkflow)
    frame = judge.prepare(
        pd.DataFrame({COL_TEXT: [_TEXT], COL_FINAL_ENTITIES: [{"entities": []}], COL_REPLACEMENT_MAP: [_MAP]})
    )
    assert len(frame[TypeFidelityJudgeWorkflow.PAIRS_COL].iloc[0]) == 5
