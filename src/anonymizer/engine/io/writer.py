# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

import pandas as pd

from anonymizer.engine.constants import COL_REVIEW_FINDINGS
from anonymizer.engine.errors import AnonymizerIOError, InvalidInputError
from anonymizer.engine.io.constants import SUPPORTED_IO_FORMATS


def write_output(dataframe: pd.DataFrame, output_path: str | Path) -> Path:
    """Write dataframe to csv/parquet based on output suffix."""
    path = Path(output_path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_IO_FORMATS:
        raise InvalidInputError(f"Unsupported output format for path: {path}")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if suffix == ".csv":
            _csv_cells(dataframe).to_csv(path, index=False)
            return path
        dataframe.to_parquet(path, index=False)
        return path
    except (OSError, ValueError) as error:
        raise AnonymizerIOError(f"Failed to write output data to path: {path}") from error


def _csv_cells(dataframe: pd.DataFrame) -> pd.DataFrame:
    """CSV has no list cells: ``review_findings`` is written as its names joined by ``;``, empty for none."""
    if COL_REVIEW_FINDINGS not in dataframe.columns:
        return dataframe
    joined = [
        ";".join(names) if isinstance(names, (list, tuple)) else names for names in dataframe[COL_REVIEW_FINDINGS]
    ]
    return dataframe.assign(**{COL_REVIEW_FINDINGS: joined})
