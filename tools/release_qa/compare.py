#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare two run.py output directories record by record and mode by mode, separating model noise from changes.

    python tools/release_qa/compare.py out/release out/branch [--json diff.json]

Each field of each record is read from every repeat on both sides:

- same: every run on both sides gave the same value.
- noise: at least one side gave more than one value across its own repeats, even when both sides gave the same set.
- changed: each side gave one value in all of its runs (at least two), and the two values differ.
- unconfirmed: the sides do not agree and one side has fewer than two runs (one, or none when that build did not run
  the mode), so noise cannot be ruled out.

The output text of Substitute and Rewrite is sampled by a model, so a difference there is reported as text and is
never "changed"; the checks derived from it (leaked values, placeholders) are compared instead. Exit 1 when any
cell is changed.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

SAMPLED_TEXT_MODES = {"substitute", "rewrite"}
FIELDS = ("error", "failed", "missing", "entities", "leaks", "placeholders", "output",
          "needs_human_review", "qualification", "terminal", "advisories", "protected")  # fmt: skip
# A bracketed [SUBSTITUTE_*] token, or the loose numbered forms the Rewrite placeholder check flags (any case, brackets
# optional, ``_``, ``-`` or one space between words, separator before the number optional); see ``placeholder_in_text``
# in src/anonymizer/engine/replace/llm_replace_workflow.py. That check matches only its map's own labels; this has no
# map, so ordinary text such as "substitute teacher 1" also counts.
PLACEHOLDER = re.compile(
    r"\[SUBSTITUTE_[A-Z0-9_]+\]|(?<![^\W_])substitute(?:[_\- ][^\W\d_]+)+[_\- ]?\d+(?!\d)", re.IGNORECASE
)


def load(root: Path) -> dict[str, list[dict[str, Any]]]:
    """Every ``<mode>/run<n>/result.json`` under ``root``, grouped by mode."""
    side: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(root.glob("*/run*/result.json")):
        mode = path.parent.parent.name
        side.setdefault(mode, []).append({**json.loads(path.read_text(encoding="utf-8")), "mode": mode})
    if not side:
        raise SystemExit(f"error: no <mode>/run<n>/result.json under {root}")
    return side


def _leaks(mode: str, row: dict[str, Any]) -> list[str]:
    """Detected values that survive as a whole word in their own row's output (word-bounded, case-sensitive).

    Annotate keeps each value inside its tag by design, so it has no leak check.
    """
    output = row.get("output")
    if mode == "annotate" or not isinstance(output, str):
        return []
    values = {str(e[0]) for e in row.get("entities") or [] if e and e[0]}
    return sorted(v for v in values if re.search(rf"(?<!\w){re.escape(v)}(?!\w)", output))


def view(cell: dict[str, Any], record_id: str) -> dict[str, Any]:
    if "error_type" in cell:
        return {"error": cell["error_type"]}
    failed = sorted(step for rid, step in cell.get("failed", []) if rid == record_id)
    row = next((r for r in cell.get("rows", []) if r["id"] == record_id), None)
    if row is None:
        return {"missing": True, "failed": failed}
    output = row.get("output")
    return {
        "failed": failed,
        "entities": row.get("entities"),
        "leaks": _leaks(cell["mode"], row),
        "placeholders": len(PLACEHOLDER.findall(output)) if isinstance(output, str) else 0,
        "output": output,
        **{k: row.get(k) for k in ("needs_human_review", "qualification", "terminal", "advisories", "protected")},
    }


def classify(a: list[str], b: list[str]) -> str:
    """One field's verdict from its serialized value in each run of side a and side b."""
    if a and b and len(set(a) | set(b)) == 1:
        return "same"
    if len(a) < 2 or len(b) < 2:
        return "unconfirmed"
    return "changed" if len(set(a)) == 1 and len(set(b)) == 1 else "noise"


def compare(side_a: dict[str, list[dict[str, Any]]], side_b: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    cells = []
    for mode in sorted(set(side_a) | set(side_b)):
        runs_a, runs_b = side_a.get(mode, []), side_b.get(mode, [])
        ids = {r["id"] for c in runs_a + runs_b for r in c.get("rows", [])}
        ids |= {rid for c in runs_a + runs_b for rid, _ in c.get("failed", [])}
        for record_id in sorted(ids) or ["(all)"]:
            views_a = [view(c, record_id) for c in runs_a]
            views_b = [view(c, record_id) for c in runs_b]
            fields: dict[str, dict[str, Any]] = {}
            for name in FIELDS:
                a = [json.dumps(v.get(name), ensure_ascii=False, sort_keys=True) for v in views_a]
                b = [json.dumps(v.get(name), ensure_ascii=False, sort_keys=True) for v in views_b]
                verdict = classify(a, b)
                sampled = all(isinstance(v.get(name), str) for v in views_a + views_b)
                if verdict == "changed" and name == "output" and mode in SAMPLED_TEXT_MODES and sampled:
                    verdict = "text"
                if verdict != "same":
                    fields[name] = {"verdict": verdict, "a": list(dict.fromkeys(a)), "b": list(dict.fromkeys(b))}
            cells.append({"mode": mode, "id": record_id, "fields": fields, "verdict": _cell_verdict(fields)})
    return cells


def _cell_verdict(fields: dict[str, dict[str, Any]]) -> str:
    verdicts = {f["verdict"] for f in fields.values()}
    for verdict in ("changed", "unconfirmed", "noise", "text"):
        if verdict in verdicts:
            names = ",".join(n for n, f in fields.items() if f["verdict"] == verdict)
            return f"{verdict} ({names})"
    return "same"


def _persistent(runs: list[dict[str, Any]], record_id: str) -> str:
    """An error, failure, leak or placeholder that holds, with one value, in every run of one side."""
    views = [view(c, record_id) for c in runs]
    if not views:
        return ""
    found = []
    for name in ("error", "failed", "leaks", "placeholders"):
        values = [v.get(name) for v in views]
        if all(values) and len({json.dumps(v, sort_keys=True) for v in values}) == 1:
            found.append(f"{name}={json.dumps(values[0], ensure_ascii=False)[:80]}")
    return "; ".join(found)


def _wall(runs: list[dict[str, Any]]) -> str:
    walls = [c["wall_s"] for c in runs if "wall_s" in c]
    return f"{statistics.median(walls):.1f}" if walls else "-"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a", type=Path, help="Baseline run.py output, for example the released wheel.")
    parser.add_argument("b", type=Path, help="Candidate run.py output, for example the branch.")
    parser.add_argument("--json", type=Path, help="Also write every differing field with both sides' values.")
    args = parser.parse_args(argv)
    side_a, side_b = load(args.a), load(args.b)
    cells = compare(side_a, side_b)

    modes = sorted({c["mode"] for c in cells})
    print("| record | " + " | ".join(modes) + " |")
    print("|---|" + "---|" * len(modes))
    by_key = {(c["id"], c["mode"]): c["verdict"] for c in cells}
    for record_id in sorted({c["id"] for c in cells}):
        print(f"| {record_id} | " + " | ".join(by_key.get((record_id, m), "-") for m in modes) + " |")
    print("\n| mode | runs a / b | median wall a / b (s) |\n|---|---|---|")
    for m in modes:
        print(f"| {m} | {len(side_a.get(m, []))} / {len(side_b.get(m, []))} | "
              f"{_wall(side_a.get(m, []))} / {_wall(side_b.get(m, []))} |")  # fmt: skip
    # A diff hides a defect both builds share: list what failed, leaked or held a placeholder in every run of a side.
    print("\n| mode | record | every run of a | every run of b |\n|---|---|---|---|")
    for mode in modes:
        for record_id in sorted({c["id"] for c in cells if c["mode"] == mode}):
            marks = [_persistent(side.get(mode, []), record_id) for side in (side_a, side_b)]
            if any(marks):
                print(f"| {mode} | {record_id} | {marks[0] or '-'} | {marks[1] or '-'} |")
    changed = [c for c in cells if c["verdict"].startswith("changed")]
    for c in changed:
        print(f"\nchanged: {c['mode']} {c['id']}")
        for name, f in c["fields"].items():
            if f["verdict"] == "changed":
                print(f"  {name}: a={f['a'][0][:200]}\n  {' ' * len(name)}  b={f['b'][0][:200]}")
    if args.json:
        args.json.write_text(json.dumps(cells, ensure_ascii=False, indent=1), encoding="utf-8")
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
