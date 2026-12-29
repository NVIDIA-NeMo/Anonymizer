# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A second evaluation reports its own judges' answers, never the previous call's."""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest

from anonymizer import Anonymizer, AnonymizerConfig, Redact, Rewrite, Substitute, TextRecord, TextRecordsInput
from anonymizer.interface.results import AnonymizerResult
from tests.parity.harness import CASES, RECORDS, Script, scripted

_CASE = replace(next(c for c in CASES if c.name == "substitute"), drops={}, missed=None)
_DATA = TextRecordsInput(records=[TextRecord(id=i, text=t) for i, t in RECORDS[:2]])
_MISSING = "could_not_assess"
_SUBSTITUTE_CHECKS = {"coverage", "type-fidelity", "relational-consistency", "attribute-fidelity"}


def _coverage(result: AnonymizerResult, position: int = 0) -> str:
    return next(a.status for a in result.outcome(position).advisories if a.check == "coverage")


@dataclass
class _Session:
    sdk: Anonymizer
    script: Script
    run: AnonymizerResult
    rewrite: bool

    @property
    def step(self) -> str:
        return "entity-coverage-judge" if self.rewrite else "replace-judges"

    def answer(self, kind: str) -> None:
        """Script the next coverage answer for the first record: pass, miss or omitted."""
        if kind == "pass":
            self.script.case = _CASE
        elif kind == "miss":
            self.script.case = replace(_CASE, missed="Alice works")
        else:
            self.script.case = replace(_CASE, drops={self.step: "Alice works"})


_CONFIGS = {
    "redact": lambda: AnonymizerConfig(replace=Redact(), emit_telemetry=False),
    "substitute": lambda: AnonymizerConfig(replace=Substitute(), emit_telemetry=False),
    "rewrite": lambda: AnonymizerConfig(rewrite=Rewrite(), emit_telemetry=False),
}


@pytest.fixture(params=list(_CONFIGS))
def session(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[_Session]:
    cfg = _CONFIGS[request.param]()
    with scripted(_CASE) as (script, _):
        sdk = Anonymizer(artifact_path=str(tmp_path))
        yield _Session(sdk, script, sdk.run(config=cfg, data=_DATA), cfg.rewrite is not None)


def _chained_and_fresh(session: _Session, previous: str, current: str) -> tuple[AnonymizerResult, AnonymizerResult]:
    session.answer(previous)
    first = session.sdk.evaluate(session.run)
    session.answer(current)
    return session.sdk.evaluate(first), session.sdk.evaluate(session.run)


def _assert_agree(chained: AnonymizerResult, fresh: AnonymizerResult) -> None:
    for position in (0, 1):
        assert _coverage(chained, position) == _coverage(fresh, position)
        assert [(a.check, a.status) for a in chained.outcome(position).advisories] == [
            (a.check, a.status) for a in fresh.outcome(position).advisories
        ]
    assert chained.failed_records == fresh.failed_records
    cols = [c for c in ("entity_coverage",) if c in fresh.dataframe.columns]
    pd.testing.assert_frame_equal(chained.dataframe[cols], fresh.dataframe[cols])


@pytest.mark.parametrize(
    ("previous", "current", "expected"),
    [
        ("pass", "miss", "failed"),
        ("miss", "pass", "passed"),
        ("pass", "omitted", _MISSING),
        ("omitted", "pass", "passed"),
    ],
)
def test_chained_evaluation_reports_current_answer(
    session: _Session, previous: str, current: str, expected: str
) -> None:
    chained, fresh = _chained_and_fresh(session, previous, current)
    assert _coverage(fresh) == expected
    assert _coverage(chained, 1) == "passed"
    _assert_agree(chained, fresh)


def test_chained_evaluation_reports_failed_judge(session: _Session) -> None:
    session.answer("pass")
    first = session.sdk.evaluate(session.run)
    with patch.object(session.script, "run_workflow", side_effect=RuntimeError("judge unavailable")):
        chained = session.sdk.evaluate(first)
        fresh = session.sdk.evaluate(session.run)
    assert _coverage(fresh) == _MISSING
    assert _coverage(chained) == _MISSING


def test_one_failing_judge_beside_passing_siblings(tmp_path: Path) -> None:
    with scripted(_CASE) as (script, _):
        sdk = Anonymizer(artifact_path=str(tmp_path))
        run = sdk.run(config=_CONFIGS["substitute"](), data=_DATA)
        first = sdk.evaluate(run)
        normal = script.run_workflow

        def coverage_drop(*args: Any, **kwargs: Any) -> Any:
            name = kwargs["columns"][0].name
            script.case = (
                replace(_CASE, drops={"replace-judges": "Alice works"}) if name == "_entity_coverage_judge" else _CASE
            )
            return normal(*args, **kwargs)

        with patch.object(script, "run_workflow", side_effect=coverage_drop):
            chained = sdk.evaluate(first)
            fresh = sdk.evaluate(run)
    for result in (chained, fresh):
        assert len(result.failed_records) == 1
        states = {a.check: a.status for a in result.outcome(0).advisories if a.check in _SUBSTITUTE_CHECKS}
        assert states == {**dict.fromkeys(_SUBSTITUTE_CHECKS, "passed"), "coverage": _MISSING}
    _assert_agree(chained, fresh)


def test_reevaluation_leaves_input_result_unchanged(session: _Session) -> None:
    session.answer("pass")
    first = session.sdk.evaluate(session.run)
    trace, frame = deepcopy(first.trace_dataframe), deepcopy(first.dataframe)
    advisories = [first.outcome(p).advisories for p in (0, 1)]
    session.answer("miss")
    session.sdk.evaluate(first)
    pd.testing.assert_frame_equal(first.trace_dataframe, trace)
    pd.testing.assert_frame_equal(first.dataframe, frame)
    assert [first.outcome(p).advisories for p in (0, 1)] == advisories


# Rewrite's own judges: the final judge and the detection-validity judge.

_REWRITE_CASE = replace(next(c for c in CASES if c.name == "rewrite_staged"), drops={}, repairs=None, missed=None)
_REWRITE_DATA = TextRecordsInput(records=[TextRecord(id=i, text=t) for i, t in RECORDS[:3]])
_INVALID_ALICE = [{"value": "Alice", "label": "first_name", "reasoning": "r"}]


def _rewrite_answers(good: bool) -> dict[str, Any]:
    """Raw judge answers by column: every check passes, or each one finds a problem in the records it judges."""
    score = 5 if good else 1
    final = {name: {"score": score, "reasoning": "r"} for name in ("privacy", "quality", "style")}
    detection = (
        {"all_valid": True, "invalid_entities": []}
        if good
        else {"all_valid": False, "invalid_entities": _INVALID_ALICE}
    )
    miss = {"candidate_entities": [{"value": "works", "label": "occupation", "reasoning": "r"}]}
    return {
        "judge_evaluation": lambda text: final,
        "_detection_judge": lambda text: detection,
        "_entity_coverage_judge": lambda text: miss if not good and "Alice" in text else {"candidate_entities": []},
    }


@pytest.fixture
def rewrite_answers(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Raw answers that replace the scripted adapter's canned judge outputs for the columns they name."""
    answers: dict[str, Any] = {}
    canned = Script._canned

    def answered(self: Script, workflow: str, rows: list[dict[str, Any]]) -> dict[str, list[Any]]:
        out = canned(self, workflow, rows)
        texts = [self._text(row) for row in rows]
        for column, answer in answers.items():
            if column in out or (workflow == "rewrite-final-judge" and column == "judge_evaluation"):
                out[column] = [answer(text) for text in texts]
        return out

    monkeypatch.setattr(Script, "_canned", answered)
    return answers


def _rewrite_snapshot(result: AnonymizerResult) -> dict[str, list[Any]]:
    frame = result.dataframe
    return {
        "judge_evaluation": [repr(v) for v in frame["judge_evaluation"]],
        "detection_valid": frame["detection_valid"].tolist(),
        "needs_human_review": frame["needs_human_review"].tolist(),
        "advisories": [[(a.check, a.status) for a in result.outcome(p).advisories] for p in range(len(frame))],
    }


def _rewrite_chained_and_fresh(
    rewrite_answers: dict[str, Any], tmp_path: Path, previous: bool, current: bool
) -> tuple[AnonymizerResult, AnonymizerResult, AnonymizerResult]:
    from anonymizer.config.anonymizer_config import EvaluateConfig

    config = EvaluateConfig(compute_detection_validity=True)
    with scripted(_REWRITE_CASE):
        sdk = Anonymizer(artifact_path=str(tmp_path))
        run = sdk.run(config=_CONFIGS["rewrite"](), data=_REWRITE_DATA)
        rewrite_answers.update(_rewrite_answers(previous))
        first = sdk.evaluate(run, config=config)
        rewrite_answers.update(_rewrite_answers(current))
        return first, sdk.evaluate(first, config=config), sdk.evaluate(run, config=config)


@pytest.mark.parametrize(("previous", "current"), [(True, False), (False, True)], ids=["pass-to-fail", "fail-to-pass"])
def test_rewrite_chained_evaluation_reports_current_judges(
    rewrite_answers: dict[str, Any], tmp_path: Path, previous: bool, current: bool
) -> None:
    first, chained, fresh = _rewrite_chained_and_fresh(rewrite_answers, tmp_path, previous, current)
    assert _rewrite_snapshot(first) != _rewrite_snapshot(fresh)
    assert _rewrite_snapshot(chained) == _rewrite_snapshot(fresh)


def test_rewrite_same_failing_detection_answer_keeps_its_fraction(
    rewrite_answers: dict[str, Any], tmp_path: Path
) -> None:
    first, chained, fresh = _rewrite_chained_and_fresh(rewrite_answers, tmp_path, False, False)
    assert first.dataframe["detection_valid"].iloc[0] == 0.5
    assert chained.dataframe["detection_valid"].iloc[0] == 0.5
    statuses = {a.check: a.status for a in chained.outcome(0).advisories}
    assert statuses["detection-validity"] == "failed"
    assert _rewrite_snapshot(chained) == _rewrite_snapshot(fresh)


def test_rewrite_review_flag_follows_current_coverage(rewrite_answers: dict[str, Any], tmp_path: Path) -> None:
    first, chained, fresh = _rewrite_chained_and_fresh(rewrite_answers, tmp_path, False, True)
    assert first.dataframe["needs_human_review"].iloc[0]
    assert not fresh.dataframe["needs_human_review"].iloc[0]
    assert chained.dataframe["needs_human_review"].tolist() == fresh.dataframe["needs_human_review"].tolist()


def _detection_columns(result: AnonymizerResult) -> set[str]:
    names = {"_detection_judge", "detection_valid", "detection_invalid_entities"}
    names |= {"_entities_for_detection_judge", "_entity_examples_for_detection_judge"}
    return names & (set(result.trace_dataframe.columns) | set(result.dataframe.columns))


def test_judge_inactive_in_this_call_leaves_nothing_behind(session: _Session) -> None:
    from anonymizer.config.anonymizer_config import EvaluateConfig

    first = session.sdk.evaluate(session.run, config=EvaluateConfig(compute_detection_validity=True))
    assert _detection_columns(first)
    trace, frame = deepcopy(first.trace_dataframe), deepcopy(first.dataframe)
    advisories = [first.outcome(p).advisories for p in (0, 1)]
    chained = session.sdk.evaluate(first)
    fresh = session.sdk.evaluate(session.run)
    assert not _detection_columns(chained)
    assert set(chained.trace_dataframe.columns) == set(fresh.trace_dataframe.columns)
    assert set(chained.dataframe.columns) == set(fresh.dataframe.columns)
    _assert_agree(chained, fresh)
    pd.testing.assert_frame_equal(first.trace_dataframe, trace)
    pd.testing.assert_frame_equal(first.dataframe, frame)
    assert [first.outcome(p).advisories for p in (0, 1)] == advisories
