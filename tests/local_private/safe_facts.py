# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local example only. Caller must authorize every fact and literal before using it."""

from __future__ import annotations

import re
from collections.abc import Callable

import anonymizer as a


def _bounded(text: str, fact: str) -> bool:
    return re.search(r"(?<!\w)" + re.escape(fact) + r"(?!\w)", text) is not None


def _conflicting_number(text: str, fact: str, declared: tuple[str, ...]) -> bool:
    # Only the declared, exact surrounding wording can identify this conflict.
    chunks = re.split(r"(\d+)", fact)
    if len(chunks) == 1:
        return False
    pattern = r"(?<!\w)" + "".join(r"\d+" if i % 2 else re.escape(part) for i, part in enumerate(chunks)) + r"(?!\w)"
    return any(match.group() not in declared for match in re.finditer(pattern, text))


def safe_facts_review(
    safe_facts: tuple[str, ...], sensitive_literal: str
) -> tuple[Callable[[a.RewriteReview], a.RewriteFinding], Callable[[str, a.RewriteFinding, int], str]]:
    """Return callbacks for exact, caller-approved facts and one sensitive literal.

    Contextual numeric conflicts are withheld. Exact matching cannot recognize
    paraphrases, alternative formats or other identifiers.
    """
    if not safe_facts or not sensitive_literal or any(not fact or sensitive_literal in fact for fact in safe_facts):
        raise ValueError("Each safe fact must be nonempty and exclude the sensitive literal")

    def evaluate(view: a.RewriteReview) -> a.RewriteFinding:
        if any(not _bounded(view.source, fact) for fact in safe_facts):
            return view.finding(None, reason="safe_fact_not_in_source")
        if any(_conflicting_number(view.candidate, fact, safe_facts) for fact in safe_facts):
            return view.finding(False, reason="conflicting_numeric_context")
        name = a.check_source_names(view)
        if name.satisfied is False:
            return name
        if sensitive_literal in view.candidate:
            return view.finding(False, reason="remove_sensitive_literal", repair=True)
        for index, fact in enumerate(safe_facts):
            if not _bounded(view.candidate, fact):
                return view.finding(False, reason=f"restore_safe_fact:{index}", repair=True)
        return view.finding(True)

    def repair(candidate: str, finding: a.RewriteFinding, attempts_left: int) -> str:
        if finding.name_matches:
            return a.mask_source_names(candidate, finding, attempts_left)
        if finding.reason == "remove_sensitive_literal":
            return candidate.replace(sensitive_literal, "[sensitive]")
        if finding.reason.startswith("restore_safe_fact:"):
            index = int(finding.reason.removeprefix("restore_safe_fact:"))
            return candidate + " " + safe_facts[index]
        raise ValueError("Unexpected finding")

    return evaluate, repair
