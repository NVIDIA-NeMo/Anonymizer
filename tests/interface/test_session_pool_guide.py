# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the Session pool guide with repeated answers, exhaustion and restore."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import anonymizer as a
from anonymizer import graph as g


def _recipe(extension: str) -> str:
    page = Path(__file__).resolve().parents[2] / "docs" / "concepts" / f"bound-workflows.{extension}"
    section = page.read_text().split("### Supply alternatives when proposals collide\n", 1)[1].split("\n## ", 1)[0]
    (code,) = re.findall(r"^```python\n(.*?)^```", section, re.MULTILINE | re.DOTALL)
    return code


def test_session_pool_guide() -> None:
    code = _recipe("md")
    assert code == _recipe("mdx")
    scope: dict[str, Any] = {}
    exec(code, scope)
    first, again = scope["first"], scope["again"]
    assert first.session_changes.added == again.session_changes.reused == 3
    assert first.released[3]["name"] == "[SUBSTITUTE_FIRST_NAME_1]"
    for row, basis in enumerate(("proposal", "pool", "placeholder"), start=1):
        field = first.field(row, "name")
        (choice,) = field.substitutions
        assert choice.mention == field.mentions[0]
        assert (choice.basis, choice.scope) == (basis, "primary")
        assert again.field(row, "name").substitutions[0].basis == "by_value"
    for result, status in [(first, "failed"), (again, "passed")]:
        field = result.field(3, "name")
        assert field.edits[0].replacement == first.released[3]["name"]
        assert any(check.check == "placeholder_in_text" and check.status == status for check in field.checks)

    # With a fresh Session the pool is available, but a missing proposal must still fail.
    plan = scope["people"].detect(scope["names"], detector=scope["read_name"])
    requests: list[int] = []

    def omit(request: a.Proposal) -> dict[str, str]:
        requests.append(request.attempt)
        return {}

    missing = scope["client"].execute(
        plan.replace(scope["strategy"], proposer=omit), session=g.Session(stable_replacements=True)
    )
    assert set(requests) == {0, 1}
    assert not missing.released
    assert all(not field.substitutions for field in missing.fields)
