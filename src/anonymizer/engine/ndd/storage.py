# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Logical JSON storage contracts for workflow seed handoffs.

Discover nested seed values alongside registered engine columns. User text that happens
to contain JSON remains text; existing DD field-level contracts remain intact.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from data_designer.config.column_configs import LLMStructuredColumnConfig
from data_designer.config.utils.storage_encoding import read_dataframe_storage_plan
from data_designer.config.utils.storage_schema import JSON_STORAGE_RUN_KEY, JsonStoragePlan, compile_json_storage_schema

from anonymizer.engine.cells import is_missing, to_python
from anonymizer.engine.constants import (
    COL_ADMISSION_RESULTS,
    COL_ADMITTED_CANDIDATES,
    COL_AUGMENTATION_ADMISSION_RESULTS,
    COL_AUGMENTATION_ATTEMPTS,
    COL_AUGMENTATION_DETECTION_RESULT,
    COL_AUGMENTED_CANDIDATES,
    COL_AUGMENTED_ENTITIES,
    COL_DETECTED_ENTITIES,
    COL_DISPOSITION_COVERAGE,
    COL_DISPOSITION_EXPLICIT_ENTITIES,
    COL_DISPOSITION_LATENT_ENTITIES,
    COL_ENTITIES_BY_VALUE,
    COL_ENTITIES_FOR_REPLACE,
    COL_ENTITY_CLASSIFICATION,
    COL_ENTITY_CLASSIFICATION_LLM,
    COL_ENTITY_CLASSIFICATION_LOCAL,
    COL_ENTITY_CLASSIFICATION_UNMAPPED_LABELS,
    COL_FINAL_ENTITIES,
    COL_LATENT_ENTITIES,
    COL_MERGED_ENTITIES,
    COL_RAW_SENSITIVITY_DISPOSITION,
    COL_RECONCILED_CANDIDATES,
    COL_REPLACEMENT_APPLICATION,
    COL_REPLACEMENT_MAP,
    COL_SEED_DETECTION_RESULT,
    COL_SEED_ENTITIES,
    COL_SEED_VALIDATION_CANDIDATES,
    COL_SENSITIVITY_DISPOSITION,
    COL_SLOT_REDRAW_FORBIDDEN,
    COL_SLOTS_FOR_REPLACE,
    COL_VALIDATION_CANDIDATES,
    COL_VALIDATION_DECISIONS,
    COL_VALIDATION_INVENTORIES,
    COL_VALIDATION_SKELETON,
)

if TYPE_CHECKING:
    from data_designer.config.column_types import ColumnConfigT


JSON_STORAGE_COLUMNS = frozenset(
    {
        COL_ADMISSION_RESULTS,
        COL_ADMITTED_CANDIDATES,
        COL_AUGMENTATION_ADMISSION_RESULTS,
        COL_AUGMENTATION_ATTEMPTS,
        COL_AUGMENTATION_DETECTION_RESULT,
        COL_AUGMENTED_CANDIDATES,
        COL_AUGMENTED_ENTITIES,
        COL_ENTITY_CLASSIFICATION,
        COL_ENTITY_CLASSIFICATION_LOCAL,
        COL_ENTITY_CLASSIFICATION_LLM,
        COL_ENTITY_CLASSIFICATION_UNMAPPED_LABELS,
        COL_DISPOSITION_EXPLICIT_ENTITIES,
        COL_DISPOSITION_LATENT_ENTITIES,
        COL_DISPOSITION_COVERAGE,
        COL_RAW_SENSITIVITY_DISPOSITION,
        COL_SENSITIVITY_DISPOSITION,
        COL_DETECTED_ENTITIES,
        COL_ENTITIES_BY_VALUE,
        COL_ENTITIES_FOR_REPLACE,
        COL_FINAL_ENTITIES,
        COL_LATENT_ENTITIES,
        COL_MERGED_ENTITIES,
        COL_RECONCILED_CANDIDATES,
        COL_REPLACEMENT_APPLICATION,
        COL_REPLACEMENT_MAP,
        COL_SEED_DETECTION_RESULT,
        COL_SEED_ENTITIES,
        COL_SEED_VALIDATION_CANDIDATES,
        COL_SLOT_REDRAW_FORBIDDEN,
        COL_SLOTS_FOR_REPLACE,
        COL_VALIDATION_CANDIDATES,
        COL_VALIDATION_DECISIONS,
        COL_VALIDATION_INVENTORIES,
        COL_VALIDATION_SKELETON,
    }
)


def _json_value(value: object) -> bool:
    """Allow only lossless JSON values. Arrow owns native dates, binary data and other typed cells."""
    if isinstance(value, dict):
        return all(isinstance(k, str) and _json_value(v) for k, v in value.items())
    if isinstance(value, np.ndarray):
        # Inspect the original dtype before tolist() can turn nanosecond timestamps into integers.
        return value.dtype.kind in "biufUO" and all(_json_value(item) for item in value.flat)
    if isinstance(value, np.generic):
        if value.dtype.kind not in "biufU":
            return False
        value = value.item()
    if isinstance(value, (list, tuple)):
        return all(_json_value(v) for v in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return value is None or isinstance(value, (bool, str, int))


def prepare_json_storage_seed(
    dataframe: pd.DataFrame, *, json_columns: Iterable[str] = JSON_STORAGE_COLUMNS
) -> pd.DataFrame:
    """Carry explicit DD storage metadata without mutating input logical values.

    Each planned column is rebuilt as an object column of plain Python values.
    pandas would otherwise reuse an Arrow-backed column's old nested dtype on
    write, and DD's JSON encoder rejects the numpy arrays, numpy scalars and NaN
    that a batch read can return. No guessed parsing or string conversion is
    used, and unrelated columns are left untouched.
    """
    frame = dataframe.copy()
    plan = read_dataframe_storage_plan(frame)
    columns = dict(plan.columns)
    for name in json_columns:
        if name in frame.columns:
            columns.setdefault(name, [[]])
    for name, series in frame.items():
        if not isinstance(name, str):
            continue
        if name not in columns and not any(isinstance(v, (dict, list, tuple, np.ndarray)) for v in series):
            continue
        if name not in columns:
            if not all(is_missing(value) or _json_value(value) for value in series):
                continue
            columns[name] = [[]]
        values = [None if is_missing(value) else to_python(value) for value in series.tolist()]
        frame[name] = pd.Series(values, index=frame.index, dtype=object)
    if columns:
        frame.attrs[JSON_STORAGE_RUN_KEY] = JsonStoragePlan(columns=columns).model_dump()
    return frame


def prepare_json_storage_column(column: ColumnConfigT) -> ColumnConfigT:
    """Declare storage for known named outputs, never implicitly for side effects."""
    if isinstance(column, LLMStructuredColumnConfig):
        schema = column.output_format
        if not isinstance(schema, dict):
            schema = schema.model_json_schema()
        _, paths = compile_json_storage_schema(schema)
        if paths:
            return column
    if column.name in JSON_STORAGE_COLUMNS and column.storage_encoding is None:
        return column.model_copy(update={"storage_encoding": "json"})
    return column
