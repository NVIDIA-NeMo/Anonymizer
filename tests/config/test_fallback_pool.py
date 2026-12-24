# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from copy import deepcopy
from pickle import dumps, loads

import pytest
from pydantic import ValidationError

from anonymizer import Substitute


def test_default_has_no_candidates_or_new_serialized_field() -> None:
    assert Substitute().fallback_pool == {}
    assert "fallback_pool" not in Substitute(consistency="session").model_dump()
    with pytest.raises(ValidationError, match="session consistency"):
        Substitute(fallback_pool={"first_name": ("Vera",)})


def test_frozen_pool_round_trip_preserves_order_and_hides_values_in_repr() -> None:
    inputs = {"first_name": ["Vera", "Lena"], "other": []}
    method = Substitute.model_validate({"consistency": "session", "fallback_pool": inputs})
    inputs["first_name"].clear()
    assert "Vera" not in repr(method)
    assert method.fallback_pool["first_name"] == ("Vera", "Lena")
    assert method.fallback_pool["other"] == ()
    assert not hasattr(method.fallback_pool, "__setitem__")
    restored = Substitute.model_validate_json(method.model_dump_json())
    assert restored == deepcopy(method) == loads(dumps(method)) == method
    assert hash(restored) == hash(method)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {"": ["Vera"]},
        {" first_name": ["Vera"]},
        {"first_name": "Vera"},
        {"first_name": {"Vera"}},
        {"first_name": [b"Vera"]},
        {"first_name": ["Vera", " "]},
        {"first_name": ["Vera", "VERA "]},
        {"first_name": ["Vera\n"]},
        {"first_name": ["[SUBSTITUTE_FIRST_NAME_1]"]},
    ],
)
def test_invalid_pool_does_not_echo_candidates(bad: object) -> None:
    with pytest.raises(ValidationError) as caught:
        Substitute.model_validate({"consistency": "session", "fallback_pool": bad})
    assert "Vera" not in caught.value.json()
