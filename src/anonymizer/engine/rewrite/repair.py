# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from typing import Any, cast

from data_designer.config import custom_column_generator
from data_designer.config.column_configs import CustomColumnConfig
from data_designer.config.column_types import ColumnConfigT
from data_designer.engine.models.parsers.errors import ParserException
from data_designer.engine.models.recipes.response_recipes import PydanticResponseRecipe
from pydantic import BaseModel, ConfigDict, Field

from anonymizer.config.models import RewriteModelSelection
from anonymizer.config.rewrite import PrivacyGoal
from anonymizer.engine.constants import (
    COL_ANY_HIGH_LEAKED,
    COL_LEAKAGE_MASS,
    COL_LEAKED_PRIVACY_ITEMS,
    COL_PRIVACY_QA,
    COL_PRIVACY_QA_REANSWER,
    COL_REWRITE_BASELINE_TEXT,
    COL_REWRITTEN_TEXT,
    COL_REWRITTEN_TEXT_NEXT,
    COL_TEXT,
    COL_UTILITY_SCORE,
)
from anonymizer.engine.edits import Conflicting, Edit, Edits, Gap
from anonymizer.engine.graph_core.span import Span
from anonymizer.engine.ndd.adapter import NddAdapter
from anonymizer.engine.ndd.model_loader import resolve_model_alias
from anonymizer.engine.ndd.model_response import RetryBudget, ask, log_unavailable, no_response, row_key
from anonymizer.engine.prompt_utils import substitute_placeholders, user_instructions_section
from anonymizer.engine.rewrite.parsers import (
    parse_privacy_answers,
    parse_privacy_qa,
)
from anonymizer.engine.rewrite.review import ReviewRun
from anonymizer.engine.schemas.rewrite import (
    PrivacyAnswer,
    PrivacyAnswerItemSchema,
    PrivacyQAPairsSchema,
    RewriteOutputSchema,
)

logger = logging.getLogger("anonymizer.rewrite.repair")

REPAIR_BUDGET = RetryBudget(corrections=3, restarts=0)


# ---------------------------------------------------------------------------
# Generator params
# ---------------------------------------------------------------------------


def _keeps_word(edits: Edits) -> bool:
    """At least one entire alphanumeric run in the draft must lie outside every edit."""
    text = edits.source
    for gap in edits.pieces():
        if not isinstance(gap, Gap):
            continue
        left, right = gap.span.start, gap.span.end
        # Ignore partial words where a quote cuts through an alphanumeric run.
        while left < right and left and text[left - 1].isalnum() and text[left].isalnum():
            left += 1
        while left < right < len(text) and text[right].isalnum() and text[right - 1].isalnum():
            right -= 1
        if any(map(str.isalnum, text[left:right])):
            return True
    return False


class _Edit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    before: str
    after: str


class _TargetedRepair(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    edits: list[_Edit] = Field(min_length=1)

    def apply(self, candidate: str) -> str:
        """Resolve every quote against one evaluated draft, never against another edit."""
        changes = []
        for edit in self.edits:
            before = edit.before
            if not before.strip() or before == edit.after:
                raise ParserException("Each edit must change a nonblank quote.")
            if any("".join(part.splitlines()) != part for part in (before, edit.after)):
                raise ParserException("Use separate edits per line. Neither string may contain a line break.")
            start = candidate.find(before)
            if start < 0 or candidate.find(before, start + 1) >= 0:
                raise ParserException("Each before quote must match exactly once in previous_rewrite.")
            changes.append(Edit(Span(start, start + len(before)), edit.after))

        try:
            edits = Edits(candidate, changes)
        except Conflicting:
            raise ParserException("The before quotes must not overlap.") from None
        if not _keeps_word(edits):
            raise ParserException("Quote only affected phrases and leave complete words outside the edits.")
        result = edits.apply()
        if result == candidate:
            raise ParserException("The edits must change the draft.")
        return result


class RepairParams(BaseModel):
    privacy_goal_str: str
    max_privacy_leak: float
    instructions: str | None = None


# ---------------------------------------------------------------------------
# Prompt helpers
# ---------------------------------------------------------------------------


def _leaked_items_text(
    privacy_answers: list[PrivacyAnswerItemSchema],
    privacy_qa: PrivacyQAPairsSchema,
) -> str:
    """Format leaked privacy items for the repair prompt."""
    qa_lookup: dict[int, Any] = {item.id: item for item in privacy_qa.items}
    lines = []
    for answer in privacy_answers:
        if answer.answer == PrivacyAnswer.yes:
            item = qa_lookup.get(answer.id)
            if item:
                evidence_str = ""
                if answer.evidence:
                    quoted = "; ".join(f'"{e}"' for e in answer.evidence)
                    evidence_str = f"\n  Evidence: {quoted}"
                lines.append(
                    f'- [{item.sensitivity.upper()}] {item.entity_label}: "{item.entity_value}" -- {item.question} '
                    f"(confidence_leakage_occurred: {answer.confidence:.2f}; reason: {answer.reason})"
                    f"{evidence_str}"
                )
    return "\n".join(lines)


def _render_repair_prompt(row: dict[str, Any], params: RepairParams, *, targeted: bool = False) -> str:
    """Build the repair prompt from row values (no Jinja2)."""
    prompt = """You are helping to rewrite text for privacy protection.

<privacy_goal>
<<PRIVACY_GOAL>>
</privacy_goal>
<<USER_INSTRUCTIONS>>
<original_text>
<<ORIGINAL_TEXT>>
</original_text>

<previous_rewrite>
<<REWRITTEN_TEXT>>
</previous_rewrite>

<privacy_issues>
The following questions about sensitive information can still be answered from the rewrite.
Leakage mass: <<LEAKAGE_MASS>> (target: < <<MAX_PRIVACY_LEAK>>)<<HIGH_WARN>>
<<LEAKED_ITEMS>>
</privacy_issues>

<adversarial_goal>
Assume a motivated reader is actively trying to infer these attributes.
Your rewrite is successful ONLY if the attribute can no longer be reliably inferred.
</adversarial_goal>

<inference_rules>
To prevent inference, you MUST remove or weaken all evidence enabling it.

Use one or more of the following:
- Generalize or remove specific details
- Break combinations of clues (not just individual phrases)
- Replace concrete descriptions with vague or abstract ones
- Introduce ambiguity so multiple interpretations are plausible
- Replace implication-causing statements with alternative explanations that do NOT uniquely support the attribute
- Remove or rewrite statements that imply a condition through patterns or context
- Disrupt causal or narrative chains that lead to inference

If multiple clues point to the same attribute, you MUST break the combination.
</inference_rules>

<critical_warnings>
- DO NOT simply rephrase the same evidence
- DO NOT preserve combinations of clues that reveal the attribute
- If a reasonable reader can still guess the attribute, it is NOT fixed
</critical_warnings>

<success_criteria>
A privacy issue is FIXED only if:
- A reasonable reader cannot confidently infer the attribute
- Multiple plausible interpretations exist
- The original inference is no longer the most likely explanation

If the attribute is still the most natural conclusion, the issue is NOT fixed.
</success_criteria>

"""
    if targeted:
        prompt += """<targeted_edits>
Fix every privacy issue above by editing only the phrases in <previous_rewrite> that enable the inference.
Break combinations of clues. Preserve unrelated facts, numbers, dates, actions, sequence, and wording.
Maintain coherence and naturalness (utility score: <<UTILITY_SCORE>>).

Return only an edits array in the requested JSON object. Each edit has two strings:
- before: copy an exact, nonblank quote from <previous_rewrite>, including case, punctuation and whitespace.
  It must occur exactly once. Include nearby words if needed to make it unique.
- after: replace just that quote with safe wording. Keep any unrelated words you included for uniqueness.
  Use an empty string for deletion if appropriate.

All edits refer to the same draft. Use separate, non-overlapping quotes. Each must change the draft.
Use one line per edit. Neither string may contain a line break.
Leave unrelated text, including at least one complete word, outside the quotes. Do not return a full rewrite.
</targeted_edits>
"""
    else:
        prompt += """<task>
Fix the privacy leaks by suppressing inference.

Before rewriting, internally identify all leakage patterns and how they arise (phrases, combinations, narrative implications). Use this to guide your rewrite. Do NOT output this analysis.

You MUST do the following for EACH leaked item:
- Identify all phrases, clues, and narrative patterns enabling the inference
- Remove, weaken, or rewrite them so the attribute is no longer the most likely conclusion
- Break combinations of clues, not just individual phrases

Requirements:
- Rewrite as much as needed; do not preserve partially leaking sentences
- Any phrase or pattern contributing to a leaked attribute MUST be modified or removed
- Even subtle or indirect contributors MUST be neutralized
- Treat common life-pattern signals (e.g., routine, schedule, aging, daily activities) as leakage ONLY when they contribute
- Fix shared patterns across multiple leaks
- Do not alter content that does not contribute to leakage
- Ensure multiple plausible interpretations remain

Before finalizing:
- Ask: "What would a motivated reader guess?"
- If the leaked attribute is still the most likely guess, revise again

Maintain overall coherence, consistency, and naturalness (utility score: <<UTILITY_SCORE>>).

Provide ONLY the rewritten text.
</task>
"""
    baseline = row.get(COL_REWRITE_BASELINE_TEXT)
    if no_response(baseline):
        baseline = row.get(COL_TEXT, "")
    utility = row.get(COL_UTILITY_SCORE, 0.0)
    replacements = {
        "<<PRIVACY_GOAL>>": params.privacy_goal_str,
        "<<USER_INSTRUCTIONS>>": user_instructions_section(params.instructions, jinja=False),
        "<<MAX_PRIVACY_LEAK>>": str(params.max_privacy_leak),
        "<<ORIGINAL_TEXT>>": str(baseline),
        "<<REWRITTEN_TEXT>>": str(row.get(COL_REWRITTEN_TEXT, "")),
        "<<LEAKAGE_MASS>>": str(row.get(COL_LEAKAGE_MASS, 0.0)),
        "<<HIGH_WARN>>": "\nWARNING: HIGH-SENSITIVITY LEAK DETECTED - must be fixed!"
        if bool(row.get(COL_ANY_HIGH_LEAKED, False))
        else "",
        "<<LEAKED_ITEMS>>": str(row.get(COL_LEAKED_PRIVACY_ITEMS, "")),
        "<<UTILITY_SCORE>>": "not available" if no_response(utility) else str(utility),
    }
    return substitute_placeholders(prompt, replacements)


# ---------------------------------------------------------------------------
# Custom column generators
# ---------------------------------------------------------------------------


@custom_column_generator(required_columns=[COL_PRIVACY_QA_REANSWER, COL_PRIVACY_QA])
def _inject_leaked_items_column(row: dict[str, Any]) -> dict[str, Any]:
    """Format leaked privacy items into a text block for the repair prompt."""
    privacy_answers = parse_privacy_answers(row.get(COL_PRIVACY_QA_REANSWER))
    privacy_qa = parse_privacy_qa(row.get(COL_PRIVACY_QA))
    row[COL_LEAKED_PRIVACY_ITEMS] = _leaked_items_text(privacy_answers, privacy_qa)
    return row


def _make_repair_column(repairer_alias: str, review: ReviewRun | None = None, revision: int = 0) -> Any:
    """Factory that creates a repair column generator bound to a resolved model alias."""

    @custom_column_generator(
        required_columns=[
            COL_LEAKED_PRIVACY_ITEMS,
            COL_REWRITTEN_TEXT,
            COL_REWRITE_BASELINE_TEXT,
            COL_TEXT,
            COL_LEAKAGE_MASS,
            COL_ANY_HIGH_LEAKED,
            COL_UTILITY_SCORE,
        ],
        model_aliases=[repairer_alias],
    )
    async def _repair_column(row: dict[str, Any], generator_params: RepairParams, models: dict) -> dict[str, Any]:
        decision = None
        candidate = None
        if review is not None:
            claim = review.claim(review.order(row), revision, row)
            if claim is None:
                row[COL_REWRITTEN_TEXT_NEXT] = None
                return row
            current, decision = claim
            if decision.repair == "local":
                decision.next_candidate = review.repair(current)
                row[COL_REWRITTEN_TEXT_NEXT] = decision.next_candidate
                return row
            if review.config is not None and review.config.targeted_repair:
                candidate = current.candidate
            if current.requests_repair and current.finding and not current.finding.name_matches:
                finding = current.finding
                instruction = "Restore the preserved source content in the candidate."
                if finding.original is not None:
                    instruction += f" Keep this original text exactly: {finding.original!r}."
                if finding.candidate_span is not None:
                    span = finding.candidate_span
                    instruction += f" Replace candidate characters [{span.start}, {span.end})."
                generator_params = generator_params.model_copy(
                    update={"instructions": "\n".join(filter(None, (generator_params.instructions, instruction)))}
                )
        targeted = candidate is not None
        recipe = PydanticResponseRecipe(data_type=_TargetedRepair if targeted else RewriteOutputSchema)
        prompt = recipe.apply_recipe_to_user_prompt(_render_repair_prompt(row, generator_params, targeted=targeted))

        def parse(text: str) -> tuple[RewriteOutputSchema, bool]:
            response = recipe.parse(text)
            if candidate is None:
                return cast(RewriteOutputSchema, response), False
            patched = cast(_TargetedRepair, response).apply(candidate)
            return RewriteOutputSchema(rewritten_text=patched), False

        response = await ask(
            models[repairer_alias], prompt, parse, REPAIR_BUDGET, step=COL_REWRITTEN_TEXT_NEXT, key=row_key(row)
        )
        if response.value is None:
            # Keep the row with no next text: it is withheld and flagged, never released as the failing candidate.
            log_unavailable(logger, COL_REWRITTEN_TEXT_NEXT, response, kept="the row and withholding its rewrite")
            row[COL_REWRITTEN_TEXT_NEXT] = None
            return row
        if decision is not None:
            decision.next_candidate = response.value.rewritten_text
        row[COL_REWRITTEN_TEXT_NEXT] = response.value.rewritten_text
        return row

    return _repair_column


# ---------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------


class RepairWorkflow:
    """Repair rewritten text that failed privacy evaluation.

    The orchestrator is responsible for filtering to rows where
    _needs_repair=True before calling this workflow. A local repair callback can
    handle a requested correction in place of the model.
    """

    def __init__(self, adapter: NddAdapter) -> None:
        self._adapter = adapter

    def columns(
        self,
        *,
        selected_models: RewriteModelSelection,
        privacy_goal: PrivacyGoal,
        effective_threshold: float,
        instructions: str | None = None,
        review: ReviewRun | None = None,
        revision: int = 0,
    ) -> list[ColumnConfigT]:
        repairer_alias = resolve_model_alias("repairer", selected_models)

        return [
            # Step 1 -- Format leaked items for repair prompt (pure Python)
            CustomColumnConfig(
                name=COL_LEAKED_PRIVACY_ITEMS,
                generator_function=_inject_leaked_items_column,
            ),
            # Step 2 -- Repair rewritten text (LLM via custom column)
            CustomColumnConfig(
                name=COL_REWRITTEN_TEXT_NEXT,
                generator_function=_make_repair_column(repairer_alias, review, revision),
                generator_params=RepairParams(
                    privacy_goal_str=privacy_goal.to_prompt_string(),
                    max_privacy_leak=effective_threshold,
                    instructions=instructions,
                ),
            ),
        ]
