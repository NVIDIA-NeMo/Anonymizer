# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source and producer checks shared by observation inspection and replay."""

from __future__ import annotations

from dataclasses import replace

import pytest

import anonymizer as a
from anonymizer import graph as g
from anonymizer.interface.observation import inspect_observation

_POLICY = a.Detect(entity_labels=["first_name"], builtin_regexes=False)


@pytest.mark.parametrize("row", [True, 1.0])
def test_equivalent_reverse_key_must_still_be_validated(row: int) -> None:
    data = a.bind([{"id": 1, "body": "Dana"}], fields=["body"])
    sdk = a.Anonymizer()
    calls = []

    def detector(field: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        calls.append(field.source)
        return ()

    original = data.detect(_POLICY, detector=detector)
    observed = sdk.execute(original)
    target = data.datum(1, "body")
    valid = replace(data, _targets={a.FieldSource(1, "body"): target})
    inspect_observation(observed, valid.detect(_POLICY, detector=detector).replace(a.Redact()))
    invalid = replace(data, _targets={a.FieldSource(row, "body"): target})
    plan = invalid.detect(_POLICY, detector=detector).replace(a.Redact())
    with pytest.raises(a.InvalidConfigError):
        inspect_observation(observed, plan)
    with pytest.raises(a.InvalidConfigError):
        sdk.execute(plan)
    assert calls == [a.FieldSource(1, "body")]


def test_inspect_checks_declared_detector_without_reinvoking_it() -> None:
    sdk = a.Anonymizer()
    data = a.bind([{"id": 1, "body": "Dana"}], fields=["body"])
    seen: list[str] = []

    def detector(field: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
        seen.append(field.text)
        return ()

    plan = data.detect(_POLICY, detector=detector)
    observed = sdk.execute(plan)
    inspect_observation(observed, plan.replace(a.Redact()))
    with pytest.raises(a.InvalidConfigError, match="same detector"):
        inspect_observation(observed, data.detect(_POLICY).replace(a.Redact()))
    with pytest.raises(a.InvalidConfigError, match="same detector"):
        inspect_observation(observed, data.detect(_POLICY, detector=lambda field: detector(field)).replace(a.Redact()))
    assert seen == ["Dana"]


def test_accepted_associations_test_only_declarations_for_their_target(monkeypatch: pytest.MonkeyPatch) -> None:
    data = a.bind([{"id": i, "body": "Dana"} for i in range(8)], fields=["body"])
    identities = tuple(g.Identity(d, g.Span(0, 4), g.SubjectKey("same")) for d in data.graph.targets)
    data = data.resolve(declarations=identities[:2], accepted=identities[2:][::-1])
    covers = g.Identity.covers

    def local(identity: g.Identity, mention: g.Mention) -> bool:
        assert identity.target == mention.datum
        return covers(identity, mention)

    monkeypatch.setattr(g.Identity, "covers", local)
    seen = data.detect(_POLICY, detector=lambda f: (a.DetectedSpan(0, 4, "first_name", f.text),))
    plan = seen.replace(a.Substitute(), proposer=lambda p: {e.alias: "Maya" for e in p.entries})
    result = a.Anonymizer().execute(plan)
    assert [f.associations[0].basis for f in result.fields] == ["declared"] * 2 + ["accepted"] * 6
