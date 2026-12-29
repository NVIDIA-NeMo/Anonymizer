# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the public trace recipe with a detector that finds nothing on its own."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import anonymizer as a
from anonymizer.engine.constants import COL_TEXT, RECORD_ID_COLUMN


def _recipe(extension: str) -> str:
    page = Path(__file__).resolve().parents[2] / "docs" / "concepts" / f"bound-workflows.{extension}"
    section = page.read_text().split("### Protect values inside serialized tool arguments\n", 1)[1].split("\n## ", 1)[0]
    return "\n".join(re.findall(r"^```python\n(.*?)^```", section, re.MULTILINE | re.DOTALL))


@pytest.mark.parametrize("omit_note", [False, True])
def test_tool_arguments_guide(omit_note: bool) -> None:
    calls: list[list[str]] = []

    class Detector:
        def run(self, dataframe: pd.DataFrame, **_: object) -> a.DetectorResult:
            calls.append(dataframe[COL_TEXT].tolist())
            rows = zip(dataframe[RECORD_ID_COLUMN], dataframe[COL_TEXT], strict=True)
            return a.DetectorResult(
                tuple(a.DetectorRow(key) for key, text in rows if not (omit_note and text.startswith("Call")))
            )

    code = _recipe("md")
    assert code == _recipe("mdx")
    scope: dict[str, Any] = {"sdk": a.Anonymizer(detection_workflow=Detector())}
    exec(code, scope)
    # Preview and observation each run detection. The full run reuses the second answer.
    assert calls == [["A-741", "Call Alice today"]] * 2
    field = scope["name_field"]
    assert not field.detected
    assert field.declared == (a.DetectedSpan(5, 10, "first_name", "Alice"),)
    result = scope["result"]
    assert scope["sample"].traces == result.traces
    if omit_note:
        assert result.traces == [None]
        assert scope["note"] in result.withheld[0]
        assert scope["protected_args"] is None
    else:
        assert not result.withheld
        (mention,) = field.mentions
        assert any(origin.stage == "structured" for origin in field.origins(mention))
        assert scope["protected_args"] == {
            "order_id": "[REDACTED_ORDER_ID]",
            "note": "Call [REDACTED_FIRST_NAME] today",
            "retry": False,
        }
