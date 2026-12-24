# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bound identity coverage is a Substitute policy, independent of detection."""

from __future__ import annotations

import logging
import re
from typing import Any
from unittest.mock import Mock

import pytest

import anonymizer as a
from anonymizer import graph as g

_NAMES = a.Detect(entity_labels=["first_name"], builtin_regexes=False)
_CONFIG = a.AnonymizerConfig(detect=_NAMES, replace=a.Substitute())


def _detect(view: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
    return tuple(
        a.DetectedSpan(m.start(), m.end(), "first_name", m.group()) for m in re.finditer("Alice|Bob", view.text)
    )


def _propose(request: a.Proposal) -> dict[str, str]:
    return {entry.alias: "Maya" for entry in request.entries}


@pytest.mark.parametrize("stable", [False, True])
def test_covered_sibling_in_withheld_record_cannot_own_a_shared_proposal(stable: bool) -> None:
    sdk = a.Anonymizer()
    session = g.Session(stable_replacements=stable)
    data = a.bind(
        [
            {"id": 1, "subject": "Alice", "body": "Bob"},
            {"id": 2, "subject": "Alice", "body": "OK"},
        ],
        fields=["subject", "body"],
    )
    owner = g.SubjectKey("owner")
    links = [g.Identity(data.datum(i, "subject"), g.Span(0, 5), owner) for i in (1, 2)]
    detector = Mock(side_effect=_detect)
    proposal = Mock(side_effect=_propose)
    plan = data.detect(_NAMES, detector=detector)
    observed = sdk.execute(plan)
    strict = plan.resolve(require_bound=True).resolve(accepted=links, require_bound=False)
    recipe = sdk.stock(strict.replace(a.Substitute(), proposer=proposal))
    result = sdk.execute(recipe, observation=observed, session=session)
    assert detector.call_count == 4
    proposal.assert_called_once()
    assert proposal.call_args.args[0].source.row_id == 2
    assert result.released == {2: {"subject": "Maya", "body": "OK"}}
    assert session.size == int(stable)
    subject = result.field(1, "subject")
    assert subject.candidate is None and not subject.substitutions
    assert subject.associations[0].basis == "accepted"
    missing = result.field(1, "body")
    (link,) = missing.associations
    assert (link.status, link.basis, link.subject) == ("unresolved", "unbound", None)
    assert link.reason == missing.reason == "identity_required"
    assert missing.coverage == "complete"


def test_a_held_value_cannot_cover_a_missing_identity_even_after_restore() -> None:
    sdk = a.Anonymizer()
    session = g.Session(stable_replacements=True)
    data = a.bind([{"id": 1, "text": "Alice met Alice"}], fields=["text"])
    proposer = Mock(side_effect=_propose)
    first = sdk.run(data=data, config=_CONFIG, detector=_detect, proposer=proposer, session=session)
    assert first.released == {1: {"text": "Maya met Maya"}}
    prior = session.snapshot().to_bytes()
    restored = g.Session.restore(g.SessionSnapshot.from_bytes(prior))
    proposer.reset_mock()
    identity = g.Identity(data.datum(1, "text"), g.Span(0, 5), g.SubjectKey("one"))
    strict = data.resolve(declarations=[identity], require_bound=True)
    result = sdk.run(data=strict, config=_CONFIG, detector=_detect, proposer=proposer, session=restored)
    assert not result.released
    assert [link.status for link in result.fields[0].associations] == ["bound", "unresolved"]
    proposer.assert_not_called()
    assert restored.snapshot().to_bytes() == prior


@pytest.mark.parametrize("strict_first", [True, False])
def test_directory_requirement_survives_preview_and_preserves_specific_refusals(strict_first: bool) -> None:
    data = a.bind(
        [{"id": i, "name": name, "account": 1} for i, name in enumerate(["Bob", "Alice", "Alice"])],
        fields=["name"],
        about="account",
    )
    directory: dict[str | int, dict[str, str]] = {1: {"name": "Alice"}, 2: {"name": "Alice"}}
    if strict_first:
        selected = data.resolve(require_bound=True).resolve(directory=directory)
    else:
        selected = data.resolve(directory=directory).resolve(require_bound=True)
    selected = selected.resolve(require_bound=False)
    proposal = Mock(side_effect=_propose)
    result = a.Anonymizer().preview(data=selected, config=_CONFIG, detector=_detect, proposer=proposal, num_records=2)
    assert not result.released
    assert [field.reason for field in result.fields] == ["identity_required", "ambiguous"]
    proposal.assert_not_called()


@pytest.mark.parametrize("bad", [1, 0, None, "false", []])
def test_identity_requirement_needs_an_explicit_boolean(bad: Any) -> None:
    data = a.bind([{"id": 1, "name": "Bob"}], fields=["name"])
    with pytest.raises(a.InvalidConfigError, match="require_bound"):
        data.detect(_NAMES).resolve(require_bound=bad)


def test_identity_requirement_cannot_be_ignored_by_other_strategies() -> None:
    sdk = a.Anonymizer()
    data = a.bind([{"id": 1, "name": "Alice"}], fields=["name"]).resolve(require_bound=True)
    detector = Mock(side_effect=_detect)
    plan = data.detect(_NAMES, detector=detector)
    for operation in (plan.replace(a.Redact()), plan.assess(lambda _: True)):
        with pytest.raises(a.InvalidConfigError, match="Substitute"):
            sdk.execute(operation)
    detector.assert_not_called()
    assert sdk.execute(plan).fields[0].status == "answered"


def test_strict_inspection_and_failure_log_distinguish_an_unanswered_proposal(caplog: pytest.LogCaptureFixture) -> None:
    sdk = a.Anonymizer()
    session = g.Session(stable_replacements=True)
    data = a.bind(
        [{"id": 1, "title": "Alice", "body": "Alice"}, {"id": 2, "title": "Alice", "body": "OK"}],
        fields=["title", "body"],
    )
    links = [g.Identity(data.datum(i, "title"), g.Span(0, 5), g.SubjectKey(str(i))) for i in (1, 2)]
    plan = data.detect(_NAMES, detector=_detect)
    observed = sdk.execute(plan)
    proposer = Mock(return_value={})
    resolved = plan.resolve(declarations=links)
    default = sdk.stock(resolved.replace(a.Substitute(), proposer=proposer))
    strict = sdk.stock(resolved.resolve(require_bound=True).replace(a.Substitute(), proposer=proposer))
    for recipe, required in ((default, False), (strict, True)):
        assert recipe.inspect().require_bound is required
        view = recipe.inspect(session=session, observation=observed)
        assert view.require_bound is required and view.reuses_observation
    proposer.assert_not_called()
    with caplog.at_level(logging.WARNING, logger="anonymizer"):
        result = sdk.execute(strict, observation=observed, session=session)
    assert [call.args[0].source.row_id for call in proposer.call_args_list] == [2, 2]
    assert not result.released and not session.size
    held = result.field(1, "title")
    assert held.reason == "withheld" and held.outcome.withheld_by == (data.datum(1, "body"),)
    assert result.field(1, "body").reason == "identity_required"
    failed = result.field(2, "title")
    assert failed.reason == "missing_output" and not failed.outcome.withheld_by
    assert "2 processing failures: identity-resolution=1, replace-map-generation=1." in caplog.messages
    assert "Alice" not in caplog.text


def test_strict_record_names_each_blocking_field_once_in_source_order(caplog: pytest.LogCaptureFixture) -> None:
    data = a.bind(
        [{"id": 1, "a": "Bob", "b": "Alice met Alice", "c": "Bob", "d": "OK", "key": 1}],
        fields=["a", "b", "c", "d"],
        about="key",
    ).resolve(directory={1: {"name": "Alice"}, 2: {"name": "Alice"}}, require_bound=True)
    proposer = Mock(side_effect=_propose)
    with caplog.at_level(logging.WARNING, logger="anonymizer"):
        result = a.Anonymizer().run(data=data, config=_CONFIG, detector=_detect, proposer=proposer)
    assert [f.reason for f in result.fields] == ["identity_required", "ambiguous", "identity_required", "withheld"]
    assert result.field(1, "d").outcome.withheld_by == tuple(data.datum(1, name) for name in ("a", "b", "c"))
    assert "3 processing failures: identity-resolution=3." in caplog.messages
    proposer.assert_not_called()
