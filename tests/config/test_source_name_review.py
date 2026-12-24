# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import replace

import pytest
from pydantic_core import PydanticSerializationError

import anonymizer as a
from anonymizer.engine.graph_core.authoring import GraphScope

_SOURCE = "President\nAmara Davies spoke. See Flores v. Patel, 123 U.S. 456 (2012)."
_CANDIDATE = "Amara spoke. See Flores v. Patel, 123 U.S. 456 (2012)."


def test_source_name_rule_is_local_and_opt_in() -> None:
    assert a.Rewrite().evaluator is None
    with pytest.raises(ValueError, match="preserved"):
        a.Rewrite(evaluator=a.check_source_names, preserve=("email",))
    with pytest.raises(ValueError, match="check_source_names"):
        a.Rewrite(evaluator=lambda v: v.finding(True), repair=a.mask_source_names)
    for callback in (None, a.mask_source_names):
        config = a.Rewrite(evaluator=a.check_source_names, repair=callback)
        with pytest.raises(PydanticSerializationError):
            config.model_dump_json()


def test_unasked_names_are_bound_to_one_review_and_rechecked_after_edits() -> None:
    view = a.RewriteReview(GraphScope().datum(_SOURCE), _CANDIDATE, 1, (), ())
    finding = a.check_source_names(view)
    assert finding.satisfied is False and finding.repair
    assert finding.original is None and finding.source_span is None
    assert view.accepts(finding) and not replace(view).accepts(finding)
    assert [view.candidate[m.candidate_span.slice] for m in finding.name_matches] == ["Amara", "Flores", "Patel"]
    for match in finding.name_matches:
        assert view.source[match.source_span.slice] == view.candidate[match.candidate_span.slice]
        assert "Amara" not in repr(match)
    for altered in (
        replace(finding, target=object()),
        replace(finding, revision=2),
        replace(finding, revision=True),
        replace(finding, repair=False),
        replace(finding, original="unrelated"),
        replace(finding, satisfied=True),
    ):
        assert not view.accepts(altered)
        with pytest.raises(ValueError):
            a.mask_source_names(_CANDIDATE, altered, 0)
    with pytest.raises(ValueError):
        a.mask_source_names(_CANDIDATE + " x", finding, 0)
    with pytest.raises(ValueError):
        a.mask_source_names(_CANDIDATE, finding, -1)
    revised = a.mask_source_names(_CANDIDATE, finding, 0)
    assert revised == "[***] spoke. See [***] v. [***], 123 U.S. 456 (2012)."
    current = replace(view, candidate=revised, revision=2)
    assert not current.accepts(finding)
    passed = a.check_source_names(current)
    assert current.accepts(passed) and passed.satisfied and not passed.name_matches
    with pytest.raises(ValueError):
        a.mask_source_names(revised, passed, 0)


@pytest.mark.parametrize("combined", [False, True])
def test_required_check_rejects_overridden_review_schedule(combined: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    sdk = a.Anonymizer()
    runner = sdk._combined_rewrite_runner if combined else sdk._rewrite_runner
    monkeypatch.setattr(runner, "build_graph" if combined else "_evaluate_repair_stages", lambda: None)
    config = a.AnonymizerConfig(rewrite=a.Rewrite(evaluator=a.check_source_names, use_combined_graph=combined))
    with pytest.raises(a.InvalidConfigError, match="built-in Rewrite runner"):
        sdk.validate_config(config)
