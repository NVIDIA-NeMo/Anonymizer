# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from anonymizer.engine.constants import COL_FINAL_ENTITIES, COL_JUDGE_EVALUATION, COL_REVIEW_FINDINGS
from anonymizer.engine.graph_core.execution import Advisory, AdvisoryStatus, TargetOutcome
from anonymizer.engine.io.output_shape import to_output_shape
from anonymizer.engine.io.writer import write_output
from anonymizer.engine.protection_policy import ADVISORY_CHECKS
from anonymizer.interface.anonymizer import _build_user_dataframe, _with_review_findings

_ENTITIES = {"entities": [{"value": "Alice", "label": "first_name", "start_position": 0, "end_position": 5}]}
_JUDGE = {"privacy": {"score": 9, "reasoning": "ok"}, "quality": {"score": 8, "reasoning": "ok"}}


def _arrow_column(cell: dict, rows: int) -> pd.Series:
    """A column as run() and evaluate() can load it: an Arrow struct, one cell per row."""
    array = pa.array([cell] * rows)
    return pd.Series(array, dtype=pd.ArrowDtype(array.type))


def _plain(value: object) -> object:
    """A read-back cell with Parquet's numpy arrays taken as lists."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value.tolist()]
    return value


@pytest.mark.parametrize(
    ("output_column", "nested_column", "cell"),
    [("text_replaced", COL_FINAL_ENTITIES, _ENTITIES), ("text_rewritten", COL_JUDGE_EVALUATION, _JUDGE)],
    ids=["substitute-run", "rewrite-evaluate"],
)
def test_nested_result_columns_round_trip_through_parquet(
    tmp_path: Path, output_column: str, nested_column: str, cell: dict
) -> None:
    trace = pd.DataFrame({"text": ["Alice works at Acme"] * 2, output_column: ["X works at Acme"] * 2})
    trace[nested_column] = _arrow_column(cell, 2)

    # run() and evaluate() shape the trace before they build the user frame from it.
    user_df = _build_user_dataframe(to_output_shape(trace), resolved_text_column="text")
    user_df.to_parquet(tmp_path / "output.parquet")

    saved = pd.read_parquet(tmp_path / "output.parquet")
    assert user_df[nested_column].dtype == object
    assert user_df[nested_column].tolist() == [cell, cell]
    assert saved[nested_column].map(_plain).tolist() == [cell, cell]


def _outcome(*advisories: tuple[str, AdvisoryStatus]) -> TargetOutcome:
    return TargetOutcome("success", "met", True, True, advisories=tuple(Advisory(c, "v", s) for c, s in advisories))


_OUTCOMES = (
    _outcome(
        ("no_detected_value_added", "failed"), ("undetected_value_kept", "failed"), ("placeholder_in_text", "failed")
    ),
    _outcome(
        ("no_detected_value_added", "passed"), ("undetected_value_kept", "passed"), ("placeholder_in_text", "passed")
    ),
    _outcome(
        ("no_detected_value_added", "could_not_assess"),
        ("undetected_value_kept", "could_not_assess"),
        ("placeholder_in_text", "could_not_assess"),
    ),
)
_NAMES = [["detected_value_in_output", "variant_kept", "placeholder_in_output"], [], ["could_not_assess"]]


@pytest.mark.parametrize("suffix", [".parquet", ".csv"])
def test_review_findings_round_trip_through_both_file_formats(tmp_path: Path, suffix: str) -> None:
    """Parquet keeps the list; CSV joins the names with ``;`` (empty for none). Either reads back as the same names."""
    trace = pd.DataFrame({"text": ["a", "b", "c"], "text_replaced": ["x", "y", "z"]})
    trace = _with_review_findings(trace, resolved_text_column="text", outcomes=_OUTCOMES, checks=ADVISORY_CHECKS)
    user_df = _build_user_dataframe(trace, resolved_text_column="text")
    assert user_df[COL_REVIEW_FINDINGS].tolist() == _NAMES

    path = write_output(user_df, tmp_path / f"output{suffix}")

    if suffix == ".csv":
        saved = pd.read_csv(path, keep_default_na=False)
        assert saved[COL_REVIEW_FINDINGS].tolist() == [
            "detected_value_in_output;variant_kept;placeholder_in_output",
            "",
            "could_not_assess",
        ]
        names = [cell.split(";") if cell else [] for cell in saved[COL_REVIEW_FINDINGS]]
    else:
        names = pd.read_parquet(path)[COL_REVIEW_FINDINGS].map(_plain).tolist()
    assert names == _NAMES
    assert user_df[COL_REVIEW_FINDINGS].tolist() == _NAMES  # writing CSV does not change the frame


def test_review_findings_is_replace_only_and_needs_outcomes_and_checks() -> None:
    replace = pd.DataFrame({"text": ["a"], "text_replaced": ["x"]})
    rewrite = pd.DataFrame({"text": ["a"], "text_rewritten": ["x"]})

    assert COL_REVIEW_FINDINGS not in _with_review_findings(
        replace, resolved_text_column="text", outcomes=None, checks=ADVISORY_CHECKS
    )
    assert COL_REVIEW_FINDINGS not in _with_review_findings(
        replace, resolved_text_column="text", outcomes=_OUTCOMES[1:2], checks=()
    )
    assert COL_REVIEW_FINDINGS not in _with_review_findings(
        rewrite, resolved_text_column="text", outcomes=_OUTCOMES[:1], checks=ADVISORY_CHECKS
    )


def test_a_row_missing_a_check_that_ran_reads_could_not_assess() -> None:
    replace = pd.DataFrame({"text": ["a"], "text_replaced": ["x"]})
    partial = (_outcome(("no_detected_value_added", "passed")),)

    traced = _with_review_findings(replace, resolved_text_column="text", outcomes=partial, checks=ADVISORY_CHECKS)

    assert traced[COL_REVIEW_FINDINGS].tolist() == [["could_not_assess"]]
