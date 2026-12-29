# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The public task and composition APIs share binding, verification and release."""

from __future__ import annotations

import re

import pytest

import anonymizer as a

_FIELDS = ("subject", "body")
_ROWS = [
    {"id": "t", "subject": "Alice", "body": "Alice called Alice", "customer": 42},
    {"id": "u", "subject": "Bob", "body": "OK", "customer": 43},
]
_NAMES = a.Detect(entity_labels=["first_name"], builtin_regexes=False)


def _spans(view: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
    assert not hasattr(view, "customer")
    return tuple(
        a.DetectedSpan(m.start(), m.end(), "first_name", m.group()) for m in re.finditer("Alice|Bob", view.text)
    )


@pytest.mark.parametrize("method", [a.Redact(), a.Hash(key="sample-key")])
def test_local_methods_keep_exact_patches_and_source_order(method: a.Redact | a.Hash) -> None:
    data = a.bind(_ROWS, fields=_FIELDS)
    sdk = a.Anonymizer()
    report = sdk.execute(data.detect(_NAMES, detector=_spans).replace(method))
    field = report.field("t", "body")
    assert field.outcome.protected
    assert [(e.span.start, e.span.end) for e in field.edits] == [(0, 5), (13, 18)]
    first, last = field.edits
    assert report.released["t"]["body"] == f"{first.replacement} called {last.replacement}"


def test_invalid_detector_rejected_before_call() -> None:
    called = []
    from typing import Any

    invalid: Any = lambda first, second: called.append(first)
    data = a.bind(_ROWS, fields=_FIELDS)
    with pytest.raises(a.InvalidConfigError):
        a.Anonymizer().execute(data.detect(_NAMES, detector=invalid).replace(a.Redact()))
    assert not called
