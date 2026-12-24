# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local validator identity persists across a public workflow and observation reuse."""

from __future__ import annotations

import gc
import weakref
from pathlib import Path

import pytest
from pydantic import PrivateAttr

import anonymizer as a


class _Local(a.EntityValidator):
    _seen: list[str] = PrivateAttr(default_factory=list)

    def validate_candidates(self, text: str, candidates: tuple[a.ValidationCandidate, ...]) -> list[a.EntityDecision]:
        self._seen.extend(c.value for c in candidates)
        return [a.EntityDecision(id=c.id, decision="keep") for c in candidates]


def _policy(validator: a.EntityValidator, *, direct: bool = False) -> a.Detect:
    return a.Detect(
        validator=validator,
        entity_labels=["ticket_id"],
        builtin_regexes=False,
        regex_rules=[
            a.RegexRule(
                label="ticket_id",
                pattern=r"TK-[0-9]+",
                validate_matches_with_llm=not direct,
                detect_additional_matches=False,
            )
        ],
    )


@pytest.mark.parametrize("direct", [False, True])
def test_replay_preserves_caller_identity_and_direct_matches_skip_validation(tmp_path: Path, direct: bool) -> None:
    data = a.bind([{"id": 1, "body": "See TK-178."}], fields=["body"])
    client = a.Anonymizer(artifact_path=tmp_path, data_designer_run_config=a.RunConfig(otel_metrics_port=None))
    validator = _Local()
    detect = _policy(validator, direct=direct)
    observed = client.execute(data.detect(detect))
    assert validator._seen == ([] if direct else ["TK-178"])
    result = client.execute(data.detect(detect).replace(a.Redact()), observation=observed)
    assert "TK-178" not in result.released[1]["body"]
    assert validator._seen == ([] if direct else ["TK-178"])

    other = _Local()
    other._seen.extend(validator._seen)
    assert other == validator and other is not validator
    with pytest.raises(a.InvalidConfigError):
        client.execute(data.detect(_policy(other, direct=direct)).replace(a.Redact()), observation=observed)
    assert other._seen == validator._seen


def test_rewrite_comparison_needs_the_same_live_caller_validator(tmp_path: Path) -> None:
    data = a.bind([{"id": 1, "body": "No ticket here."}], fields=["body"])
    client = a.Anonymizer(artifact_path=tmp_path, data_designer_run_config=a.RunConfig(otel_metrics_port=None))

    def empty(view: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        return ()

    def run(validator: a.EntityValidator) -> a.BoundResult:
        return client.execute(data.detect(_policy(validator), detector=empty).rewrite(a.Rewrite()))

    first, other = _Local(), _Local()
    assert first == other and first is not other
    one, two, three = run(first), run(other), run(first)
    assert a.compare_rewrites(data, [one, three], minimum_characters=1).index == 0
    with pytest.raises(a.InvalidInputError):
        a.compare_rewrites(data, [one, two], minimum_characters=1)

    reference = weakref.ref(first)
    del first
    gc.collect()
    assert reference() is None
    with pytest.raises(a.InvalidInputError):
        a.compare_rewrites(data, [one, three], minimum_characters=1)
