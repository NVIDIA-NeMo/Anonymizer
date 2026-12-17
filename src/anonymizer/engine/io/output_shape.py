# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The shape of nested values in the frames a result returns, and its reverse for frames handed back to ``evaluate``.

At the output boundary every nested cell the library produces follows one rule: plain JSON types (dict, list, str,
int, float, bool, None); keys that are names, never data; None for an empty object and for NaN. Two values were keyed
by data and become lists of records: the entity classification (``{label: classification}``) and the skipped-span
label counts inside the replacement application (``{label: count}``). The rule applies whatever the column's dtype:
DataDesigner returns some nested columns as Arrow structs, lists or maps, which become plain Python first. Inside the
engine, and in prompts, the values keep their working form; :func:`from_output_shape` restores it when a returned frame
comes back.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa

from anonymizer.engine import constants
from anonymizer.engine.cells import plain
from anonymizer.engine.constants import (
    COL_ATTRIBUTE_FIDELITY_INVALID_ENTITIES,
    COL_DETECTION_INVALID_ENTITIES,
    COL_ENTITY_CLASSIFICATION,
    COL_FINAL_ENTITIES,
    COL_JUDGE_EVALUATION,
    COL_MISSED_ENTITIES,
    COL_RELATIONAL_CONSISTENCY_INVALID_RELATIONS,
    COL_REPLACEMENT_APPLICATION,
    COL_TYPE_FIDELITY_INVALID_REPLACEMENTS,
    is_reserved_column,
)

# The user-facing nested columns. The internal columns are named by constant below, so a caller's own input column is
# never reshaped, whatever its name.
USER_NESTED_COLUMNS = frozenset(
    {
        COL_FINAL_ENTITIES,
        COL_JUDGE_EVALUATION,
        COL_MISSED_ENTITIES,
        COL_DETECTION_INVALID_ENTITIES,
        COL_TYPE_FIDELITY_INVALID_REPLACEMENTS,
        COL_RELATIONAL_CONSISTENCY_INVALID_RELATIONS,
        COL_ATTRIBUTE_FIDELITY_INVALID_ENTITIES,
    }
)
_LABEL_COUNTS = "skipped_span_label_counts"


def _records(mapping: object, key: str, value: str) -> list[dict[str, Any]] | None:
    if isinstance(mapping, str):
        mapping = json.loads(mapping)
    if not isinstance(mapping, dict):
        return None
    return [{key: str(k), value: plain(v)} for k, v in mapping.items()]


def _shape(column: str, cell: Any) -> Any:
    if column == COL_ENTITY_CLASSIFICATION and isinstance(cell, dict):
        return _records(cell, "label", "classification") or None
    if column == COL_REPLACEMENT_APPLICATION and isinstance(cell, dict) and _LABEL_COUNTS in cell:
        return plain({**cell, _LABEL_COUNTS: None}) | {
            _LABEL_COUNTS: _records(cell[_LABEL_COUNTS], "label", "count") or None
        }
    return plain(cell)


def _shaped(column: object) -> bool:
    """A user nested column, an internal column or a combined Rewrite round column: names the reader refuses in input,
    so a caller's own column is never one of them."""
    return column in USER_NESTED_COLUMNS or (is_reserved_column(column) and column != constants.RECORD_ID_COLUMN)


def _nested_cells(series: pd.Series) -> list[Any] | None:
    """The cells of a column that can hold nested values, as Python values (an Arrow null is ``pd.NA``), or None for a
    column of scalars, which keeps its dtype.

    A column with no value in any row, such as a structured response no row could use, arrives with the Arrow null
    type. It has no scalar dtype to keep, so its cells are shaped and become None like any other missing nested value.
    """
    dtype = series.dtype
    if isinstance(dtype, pd.ArrowDtype):
        if pa.types.is_null(dtype.pyarrow_dtype):
            return series.tolist()
        if not pa.types.is_nested(dtype.pyarrow_dtype):
            return None
        if pa.types.is_map(dtype.pyarrow_dtype):  # a map cell arrives as a list of (key, value) pairs
            return [dict(v) if isinstance(v, list) else v for v in series]
        return series.tolist()
    if pd.api.types.is_object_dtype(dtype) or any(isinstance(v, (dict, list, tuple)) for v in series):
        return series.tolist()
    return None


def to_output_shape(frame: pd.DataFrame) -> pd.DataFrame:
    """A copy of ``frame`` whose produced nested columns, object or Arrow, follow the nested-value rule."""
    out = frame.copy()
    for column in out.columns:
        cells = _nested_cells(out[column]) if _shaped(column) else None
        if cells is not None:
            out[column] = pd.Series([_shape(column, v) for v in cells], index=out.index, dtype=object)
    return out


def from_output_shape(frame: pd.DataFrame) -> pd.DataFrame:
    """The working form of the values :func:`to_output_shape` changed by key; other cells are already readable."""
    out = frame.copy()
    if COL_ENTITY_CLASSIFICATION in out.columns:
        out[COL_ENTITY_CLASSIFICATION] = pd.Series(
            [_mapping(v, "label", "classification") for v in out[COL_ENTITY_CLASSIFICATION]],
            index=out.index,
            dtype=object,
        )
    if COL_REPLACEMENT_APPLICATION in out.columns:
        out[COL_REPLACEMENT_APPLICATION] = pd.Series(
            [_application(v) for v in out[COL_REPLACEMENT_APPLICATION]], index=out.index, dtype=object
        )
    return out


def _mapping(cell: Any, key: str, value: str) -> Any:
    if isinstance(cell, (list, np.ndarray)):
        return {item[key]: item[value] for item in cell}
    return cell


def _application(cell: Any) -> Any:
    if isinstance(cell, dict) and isinstance(cell.get(_LABEL_COUNTS), (list, np.ndarray, type(None))):
        counts = _mapping(cell[_LABEL_COUNTS], "label", "count") or {}
        return {**cell, _LABEL_COUNTS: json.dumps(counts, sort_keys=True)}
    return cell
