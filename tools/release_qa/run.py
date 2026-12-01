#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run each mode over a record set with the installed Anonymizer build and save what a caller sees.

Run it once per build, with that build's interpreter, and compare the two output directories with
``compare.py``. Only the public ``anonymizer`` API is used, so a released wheel and a branch checkout run
the same script. Model configs and providers are the caller's own files; nothing here names an endpoint.

    <venv>/bin/python tools/release_qa/run.py records.jsonl out/branch \\
        --model-configs models.yaml --model-providers providers.yaml --repeats 3

Each run writes ``<out>/<mode>/run<n>/result.json``. An exception's message is printed to stderr and never
written to a file, because it can carry record text; the file keeps the exception type and stack frames.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anonymizer
from anonymizer import (
    Annotate,
    Anonymizer,
    AnonymizerConfig,
    Hash,
    Redact,
    Rewrite,
    Substitute,
    TextRecord,
    TextRecordsInput,
)

HASH_KEY_ENV = "ANONYMIZER_HASH_KEY"

# Each mode with its default config. A build that renames a config class needs a branch here.
MODES: dict[str, Callable[[], AnonymizerConfig]] = {
    "redact": lambda: AnonymizerConfig(replace=Redact()),
    "hash": lambda: AnonymizerConfig(replace=Hash(key=os.environ[HASH_KEY_ENV])),
    "annotate": lambda: AnonymizerConfig(replace=Annotate()),
    "substitute": lambda: AnonymizerConfig(replace=Substitute()),
    "rewrite": lambda: AnonymizerConfig(rewrite=Rewrite()),
}

# User-facing result columns, read by name because the engine's constants are not public and differ by build.
ENTITIES_COLUMN = "final_entities"
REVIEW_COLUMN = "needs_human_review"
# The release decision of a build that does not expose one; distinct from an explicit false.
UNAVAILABLE = "unavailable"


def _json(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if hasattr(value, "tolist"):
        return _json(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    return str(value)


def _entities(cell: Any) -> list[list[Any]]:
    cell = _json(cell)
    items = cell.get("entities", []) if isinstance(cell, dict) else cell or []
    return sorted(
        [e.get("value"), e.get("label"), e.get("start_position"), e.get("end_position")]
        for e in items
        if isinstance(e, dict)
    )


def _outcome(result: Any, row: int) -> dict[str, Any]:
    """The per-row outcome, on builds that have ``AnonymizerResult.outcome``.

    ``protected`` is the release decision: true when the run released the row's text. A build that does not expose
    it (v0.6.0 and older have no ``outcome``) records ``"unavailable"``, which never reads as an explicit false.
    """
    if not hasattr(result, "outcome"):
        return {"protected": UNAVAILABLE}
    o = result.outcome(row)
    return {
        "qualification": str(o.qualification),
        "terminal": str(o.terminal),
        "advisories": sorted([a.check, str(a.status)] for a in o.advisories),
        "protected": _json(getattr(o, "protected", UNAVAILABLE)),
    }


def run_cell(az: Anonymizer, config: AnonymizerConfig, data: TextRecordsInput) -> dict[str, Any]:
    """One ``run()`` call, reduced to the fields compare.py reads."""
    started = time.monotonic()
    try:
        result = az.run(config=config, data=data)
    except Exception as exc:
        error_type = f"{type(exc).__module__}.{type(exc).__qualname__}"
        print(f"{error_type}: {exc}", file=sys.stderr)
        return {
            "wall_s": round(time.monotonic() - started, 1),
            "error_type": error_type,
            "frames": [f"{f.filename}:{f.name}:{f.lineno}" for f in traceback.extract_tb(exc.__traceback__)],
        }
    df = result.dataframe
    text = result.resolved_text_column
    out_col = next(c for c in (f"{text}_rewritten", f"{text}_replaced") if c in df.columns)
    id_column = getattr(result, "id_column", None)
    ids = list(df[id_column]) if id_column in df.columns else list(df.index)
    # Rewrite's user frame has no final_entities; the trace frame has them, one row per user row.
    entity_frame = df if ENTITIES_COLUMN in df.columns else result.trace_dataframe
    has_entities = ENTITIES_COLUMN in entity_frame.columns and len(entity_frame) == len(df)
    rows = []
    for i in range(len(df)):
        row: dict[str, Any] = {"id": str(ids[i])}
        row["output"] = _json(df[out_col].iloc[i])
        row["entities"] = _entities(entity_frame[ENTITIES_COLUMN].iloc[i]) if has_entities else None
        if REVIEW_COLUMN in df.columns:
            row[REVIEW_COLUMN] = _json(df[REVIEW_COLUMN].iloc[i])
        row.update(_outcome(result, i))
        rows.append(row)
    return {
        "wall_s": round(time.monotonic() - started, 1),
        "columns": list(df.columns),
        "rows": rows,
        "failed": sorted([str(f.record_id), str(f.step)] for f in result.failed_records or []),
    }


def read_records(path: Path) -> TextRecordsInput:
    """JSONL with one ``{"id": ..., "text": ...}`` object per non-blank line."""
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return TextRecordsInput(records=[TextRecord(id=str(r["id"]), text=r["text"]) for r in map(json.loads, lines)])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("records", type=Path, help='JSONL, one {"id": ..., "text": ...} per line.')
    parser.add_argument("out", type=Path, help="Output directory; must not exist or must be empty.")
    parser.add_argument("--model-configs", required=True, help="Your model configs YAML (Anonymizer model_configs).")
    parser.add_argument("--model-providers", required=True, help="Your providers YAML (Anonymizer model_providers).")
    parser.add_argument("--modes", default=",".join(MODES), help="Comma-separated subset of %(default)s.")
    parser.add_argument("--repeats", type=int, default=3, help="Runs per mode (default 3); compare.py needs 2+.")
    args = parser.parse_args(argv)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    unknown = [m for m in modes if m not in MODES]
    if not modes or unknown:
        parser.error(f"--modes: unknown mode(s) {unknown!r}; choose from {list(MODES)!r}")
    if args.repeats < 1:
        parser.error(f"--repeats must be at least 1, got {args.repeats!r}")
    if "hash" in modes and not os.environ.get(HASH_KEY_ENV):
        parser.error(f"mode 'hash' reads its key from {HASH_KEY_ENV}; set it or leave hash out of --modes")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"output directory {str(args.out)!r} is not empty; compare.py would read old runs")

    data = read_records(args.records)
    build = {"version": getattr(anonymizer, "__version__", None), "module": anonymizer.__file__}
    for mode in modes:
        for n in range(1, args.repeats + 1):
            out = args.out / mode / f"run{n}"
            out.mkdir(parents=True, exist_ok=True)
            az = Anonymizer(
                model_configs=args.model_configs,
                model_providers=args.model_providers,
                artifact_path=str(out / "artifacts"),
            )
            cell = {"build": build, "mode": mode, "run": n, **run_cell(az, MODES[mode](), data)}
            (out / "result.json").write_text(json.dumps(cell, ensure_ascii=False, indent=1), encoding="utf-8")
            print(mode, n, cell["wall_s"], cell.get("error_type", "ok"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
