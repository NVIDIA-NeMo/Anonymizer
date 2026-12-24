# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A physical response belongs to the attempt and branch that issued it."""

from __future__ import annotations

from dataclasses import replace

import pytest

from anonymizer.engine.replace.packing import pack
from tests.engine.test_replace_packing import _replies, _request, _whole


@pytest.mark.parametrize("reuse_request", [False, True])
@pytest.mark.parametrize("attempt", [0, 1])
def test_repeated_logical_ids_cannot_join_answers_across_branches(reuse_request: bool, attempt: int) -> None:
    original = replace(_request("replay"), attempt=attempt)
    other = original if reuse_request else replace(_request("replay"), attempt=attempt)
    left = pack([original], _whole(original), lambda part: len(part.aliases) <= 2)
    right = pack([other], _whole(other), lambda part: len(part.aliases) <= 2)
    first, second = _replies(left)
    alien, _ = _replies(right)
    assert first[0] == alien[0]
    assert left.parts[0].aliases == right.parts[0].aliases
    assert left.parts[0].request.request_id == first[1]["request_id"]
    (joined,) = left.gather([second, alien])
    assert tuple(joined.answers) == left.parts[1].aliases
    assert joined.problems == (("stale", ""),)
    assert not joined.missing_parts
    (own,) = left.gather([second, first])
    assert tuple(own.answers) == tuple(original.entries) and not own.problems
