# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the three Replace judges share: the replacement pairs they read, and the ``prepare`` and passthrough rule
built on them."""

from __future__ import annotations

from typing import ClassVar

import pandas as pd

from anonymizer.engine.constants import COL_REPLACEMENT_MAP
from anonymizer.engine.evaluation.judge_base import _BaseJudgeWorkflow
from anonymizer.engine.schemas import EntityReplacementMapSchema


def replacement_pairs(raw_map: object) -> list[dict[str, str]]:
    """Flatten COL_REPLACEMENT_MAP into Jinja-friendly ``{original, label, synthetic}`` dicts.

    Accepts the dict-wrapper form ``{"replacements": [...]}``, an ``EntityReplacementMapSchema`` instance, or a JSON
    string. Returns an empty list for anything malformed.
    """
    return [
        {"original": r.original, "label": r.label, "synthetic": r.synthetic}
        for r in EntityReplacementMapSchema.from_raw(raw_map, on_invalid="drop")
    ]


class _ReplaceJudgeWorkflow(_BaseJudgeWorkflow):
    """A Replace judge: its prompt reads the row's replacement pairs from ``PAIRS_COL``, and a row with fewer than
    ``MIN_PAIRS`` pairs trivially passes."""

    PAIRS_COL: ClassVar[str]
    MIN_PAIRS: ClassVar[int] = 1

    def prepare(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        working_df = dataframe.copy()
        working_df[self.PAIRS_COL] = working_df[COL_REPLACEMENT_MAP].apply(replacement_pairs)
        return working_df

    def _passthrough_mask(self, dataframe: pd.DataFrame) -> pd.Series:
        return dataframe[self.PAIRS_COL].apply(lambda items: items is None or len(items) < self.MIN_PAIRS)
