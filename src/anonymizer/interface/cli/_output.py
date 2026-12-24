# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

from anonymizer.config.replace_strategies import Annotate
from anonymizer.engine.io.writer import write_output
from anonymizer.interface.errors import InvalidConfigError
from anonymizer.interface.results import AnonymizerResult, PreviewResult


def same_file(left: str | Path, right: str | Path) -> bool:
    """Compare planned paths and existing inode aliases, including hard links."""
    a, b = Path(left).resolve(), Path(right).resolve()
    if a == b:
        return True
    try:
        return a.samefile(b)
    except FileNotFoundError:
        return False


def check_output_paths(output: str | Path, working: str | Path) -> None:
    if same_file(output, working):
        raise InvalidConfigError(f"Working file path must differ from the output path: {working}")


def write_result(
    result: AnonymizerResult | PreviewResult, output_path: str | Path, working_path: str | Path | None = None
) -> Path:
    """Write the result's delivery table (``result.delivery()``: the approved output text only, without ids, source
    text or rows that were not released) to ``output_path`` and return that path. An Annotate result has no delivery
    table: its output is the tagged original, so the whole table is written. ``working_path``, when given, also
    receives the private working table. Failed records may be absent.

    Raises:
        ValueError: the result carries no outcome for each row, so nothing says what was approved. No file is
            written, the working file included.
    """
    annotate = isinstance(result.replace_method, Annotate)
    table = result.dataframe if annotate else result.delivery()
    if working_path is not None:
        check_output_paths(output_path, working_path)
        write_output(result.dataframe, working_path)
    return write_output(table, output_path)
