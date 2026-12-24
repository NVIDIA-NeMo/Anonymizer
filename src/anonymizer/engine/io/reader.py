# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from collections.abc import Callable, Hashable
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from anonymizer.config.anonymizer_config import AnonymizerInput, TextRecordsInput, infer_input_source_suffix
from anonymizer.engine.constants import (
    COL_REPLACED_TEXT,
    COL_REWRITTEN_TEXT,
    COL_TAGGED_TEXT,
    COL_TEXT,
    RECORD_ID_COLUMN,
    RESULT_COLUMNS,
    is_reserved_column,
)
from anonymizer.engine.errors import AnonymizerIOError, InvalidInputError
from anonymizer.engine.io.constants import SUPPORTED_IO_FORMATS
from anonymizer.engine.resolved_input import ResolvedInput

logger = logging.getLogger("anonymizer")


def read_input(input_data: AnonymizerInput | TextRecordsInput, *, nrows: int | None = None) -> ResolvedInput:
    """Load input into a :class:`ResolvedInput` with the canonical internal text column.

    Args:
        input_data: File-backed input or ordered in-memory text records.
        nrows: Maximum rows to read.  ``None`` reads the entire file.
    """
    if isinstance(input_data, TextRecordsInput):
        records = input_data.records if nrows is None else input_data.records[: max(nrows, 0)]
        record_ids = [record.id for record in records]
        dataframe = pd.DataFrame(
            {
                "id": record_ids,
                COL_TEXT: [record.text for record in records],
                RECORD_ID_COLUMN: record_ids,
            }
        )
        logger.info("📂 Loaded %d in-memory %s", len(dataframe), "row" if len(dataframe) == 1 else "rows")
        return ResolvedInput(
            dataframe=dataframe,
            requested_text_column="text",
            resolved_text_column="text",
            resolved_id_column="id",
        )

    dataframe = _load_dataframe(input_data, nrows=nrows)
    selected_text_column = input_data.text_column
    if selected_text_column not in dataframe.columns:
        raise InvalidInputError(f"Input text column '{selected_text_column}' not found.")
    _validate_internal_column_collision(dataframe, selected_text_column=selected_text_column)
    record_ids = _read_record_ids(dataframe, input_data.id_column)
    resolved = _resolve_output_column_collisions(dataframe, selected_text_column=selected_text_column)
    renamed = resolved.dataframe.rename(columns={resolved.resolved_text_column: COL_TEXT})
    if record_ids is None:
        return resolved.with_dataframe(renamed)
    renamed[RECORD_ID_COLUMN] = record_ids
    id_position = list(dataframe.columns).index(input_data.id_column)
    return replace(resolved, dataframe=renamed, resolved_id_column=str(resolved.dataframe.columns[id_position]))


def _read_record_ids(dataframe: pd.DataFrame, id_column: str | None) -> list[str] | None:
    """The record ids from ``id_column``, compared as text; ``None`` when no id column is configured.

    Ids must be present and unique, as for in-memory records: they name rows in failures and outcomes.
    """
    if id_column is None:
        return None
    if id_column not in dataframe.columns:
        raise InvalidInputError(f"Input id column '{id_column}' not found.")
    column = dataframe[id_column]
    if column.isna().any() or any(not str(value).strip() for value in column):
        raise InvalidInputError(f"Input id column '{id_column}' has empty values; every record needs an id.")
    record_ids = [str(value) for value in column]
    if len(set(record_ids)) != len(record_ids):
        raise InvalidInputError(f"Input id column '{id_column}' has duplicate ids; ids must be unique.")
    return record_ids


def derived_columns(text: str) -> dict[str, str]:
    """Use the same names for input collision checks, output and evaluation."""
    return {
        COL_REPLACED_TEXT: f"{text}_replaced",
        COL_TAGGED_TEXT: f"{text}_with_spans",
        COL_REWRITTEN_TEXT: f"{text}_rewritten",
    }


# Fixed user-facing output column names that don't depend on the text column: the result and evaluation columns
# (see ``_build_user_dataframe`` in ``anonymizer.interface.anonymizer``), derived from the ``COL_*`` constants.
_STATIC_OUTPUT_COLUMNS: tuple[str, ...] = tuple(sorted(RESULT_COLUMNS))

# Suffix appended to input columns whose names collide with anonymizer output
# columns; mirrors how pandas disambiguates duplicate column names on read.
_INPUT_RENAME_SUFFIX = "__input"


def _validate_internal_column_collision(dataframe: pd.DataFrame, *, selected_text_column: str) -> None:
    """Hard-error if the user's input has a column named like one the pipeline uses internally.

    The pipeline would read such a column as its own (an input ``_rewritten_text`` is released as the rewritten
    text), so none may be supplied. The selected text column is exempt: it is renamed to the internal text name
    before the pipeline runs.
    """
    reserved = [c for c in dataframe.columns if is_reserved_column(c) and c != selected_text_column]
    if not reserved:
        return
    hint = f" or set text_column={COL_TEXT!r}" if COL_TEXT in reserved else ""
    raise InvalidInputError(
        f"Input contains reserved internal column(s) {reserved!r} while text_column={selected_text_column!r}. "
        f"Remove or rename {'it' if len(reserved) == 1 else 'them'}{hint}."
    )


def _resolve_output_column_collisions(
    dataframe: pd.DataFrame,
    *,
    selected_text_column: str,
) -> ResolvedInput:
    """Rename input columns whose names collide with Anonymizer output columns.

    The pipeline writes a known set of output columns derived from the text
    column (e.g. ``{text_col}_replaced``) plus a few fixed names such as
    ``final_entities``. If the input already contains any of those names the
    output would silently overwrite the user's data, so we rename the input
    column in place by appending ``__input`` (with a numeric suffix if needed
    to avoid a secondary collision) and emit a warning.

    Resolution is a fixed-point loop: when the selected text column itself
    collides with a fixed output name (e.g. ``text_column='final_entities'``)
    it is renamed the same way, AND the derived candidate names (e.g.
    ``final_entities__input_replaced``) are re-checked against the remaining
    user columns. That second pass is necessary — without it, an input column
    that matches a *post-rename* derived name (``final_entities__input_replaced``)
    would never be reserved, and ``_rename_output_columns`` would later
    overwrite it, producing duplicate user-facing labels.

    The returned ``ResolvedInput.resolved_text_column`` reflects the final
    non-colliding identifier; ``requested_text_column`` retains what the user
    asked for.
    """
    rename_map: dict[str, str] = {}
    resolved_text_column = selected_text_column
    original_columns: set[str] = set(dataframe.columns)

    # Iterate until no new collisions surface. If the selected text column is
    # renamed, the derived output names change too, so the loop re-checks those
    # post-rename names before returning.
    while True:
        effective_columns = (original_columns - set(rename_map.keys())) | set(rename_map.values())

        candidate_outputs = set(derived_columns(resolved_text_column).values())
        candidate_outputs.update(_STATIC_OUTPUT_COLUMNS)
        # A text column named like an internal column (other than the internal text name) would come back beside it.
        if resolved_text_column != COL_TEXT and is_reserved_column(resolved_text_column):
            candidate_outputs.add(resolved_text_column)

        new_collisions = sorted(name for name in candidate_outputs if name in effective_columns)
        if not new_collisions:
            break

        for original_name in new_collisions:
            new_name = _next_available_name(
                f"{original_name}{_INPUT_RENAME_SUFFIX}",
                effective_columns | set(rename_map.values()),
            )
            rename_map[original_name] = new_name
            effective_columns.add(new_name)

        if resolved_text_column in rename_map:
            resolved_text_column = rename_map[resolved_text_column]

    if not rename_map:
        return ResolvedInput(
            dataframe=dataframe,
            requested_text_column=selected_text_column,
            resolved_text_column=selected_text_column,
        )

    logger.warning(
        "Renamed %d input column(s) that collide with Anonymizer output column names. "
        "Update your input schema to remove this warning.",
        len(rename_map),
    )
    return ResolvedInput(
        dataframe=dataframe.rename(columns=rename_map),
        requested_text_column=selected_text_column,
        resolved_text_column=resolved_text_column,
    )


def _next_available_name(candidate: str, existing: set[str]) -> str:
    """Return *candidate*, or ``candidate_2``/``_3``/... if it's already taken."""
    if candidate not in existing:
        return candidate
    counter = 2
    while f"{candidate}_{counter}" in existing:
        counter += 1
    return f"{candidate}_{counter}"


def _read_parquet_partial(source: str, *, nrows: int | None = None) -> pd.DataFrame:
    """Read a Parquet file, stopping early when *nrows* is set.

    Returns a schema-preserving empty DataFrame when *nrows* is zero or negative.
    """
    if nrows is None:
        return pd.read_parquet(source)
    if nrows <= 0:
        schema = pq.ParquetFile(source).schema_arrow
        empty = pa.table(
            {name: pa.array([], type=field.type) for name, field in zip(schema.names, schema)},
        )
        return empty.to_pandas()
    pf = pq.ParquetFile(source)
    batches: list[pa.RecordBatch] = []
    rows_so_far = 0
    for batch in pf.iter_batches(batch_size=nrows):
        batches.append(batch)
        rows_so_far += len(batch)
        if rows_so_far >= nrows:
            break
    table = pa.Table.from_batches(batches, schema=pf.schema_arrow)
    return table.slice(0, nrows).to_pandas()


def _reject_nul_bytes(source: str, converters: dict[Hashable, Callable[[str], str]] | None) -> None:
    """Refuse a local CSV file holding a NUL byte, naming its column and 1-based row but never the value: pandas' C
    reader ends a field at a NUL, so an id could equal another row's and a text cell would be cut short. A file
    without one is scanned once, in blocks; only a file with one is read again, by the slower python reader, to find
    the cell. A remote source is not scanned."""
    path = Path(source)
    if not path.is_file():
        return
    with path.open("rb") as handle:
        if not any(b"\0" in block for block in iter(lambda: handle.read(1 << 20), b"")):
            return
    where = "a column name"
    frame = pd.read_csv(source, engine="python", converters=converters, dtype=str, keep_default_na=False)
    for column in frame.columns:
        rows = [row for row, value in enumerate(frame[column], start=1) if "\0" in str(value)]
        if rows:
            where = f"column {str(column).replace(chr(0), '')!r}, row {rows[0]}"
            break
    raise InvalidInputError(f"Input CSV has a NUL byte in {where}; remove the NUL bytes or supply the data as Parquet.")


def _load_dataframe(input_data: AnonymizerInput, *, nrows: int | None = None) -> pd.DataFrame:
    source_str = str(input_data.source)
    suffix = infer_input_source_suffix(source_str)
    if suffix not in SUPPORTED_IO_FORMATS:
        supported_formats = " or ".join(SUPPORTED_IO_FORMATS)
        raise InvalidInputError(f"Unsupported input format: {suffix}. Use {supported_formats}.")
    if nrows is not None and nrows <= 0:
        logger.debug("nrows=%d; returning empty DataFrame", nrows)
    try:
        if suffix == ".csv":
            # Ids keep their exact text: "001" and "1" stay two ids, and "NA" or "null" is an id, not a missing
            # value. A converter skips pandas' missing-value reading for that column only; an empty cell reads as
            # "", which _read_record_ids refuses.
            id_column = input_data.id_column
            converters: dict[Hashable, Callable[[str], str]] | None = None if id_column is None else {id_column: str}
            _reject_nul_bytes(source_str, converters)
            df = pd.read_csv(source_str, nrows=nrows, converters=converters)
        else:
            df = _read_parquet_partial(source_str, nrows=nrows)
    except (OSError, pd.errors.ParserError, ValueError) as error:
        raise AnonymizerIOError(f"Failed to read input data from: {source_str}") from error
    if nrows is not None:
        logger.info(
            "👀 Preview mode: 📂 Loaded %d records",
            len(df),
        )
    else:
        logger.info("📂 Loaded %d records", len(df))
    return df
