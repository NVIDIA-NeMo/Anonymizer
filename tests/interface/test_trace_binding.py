# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

from anonymizer.interface.errors import InvalidConfigError
from anonymizer.interface.trace_records import TraceInput, bind


def test_last_missing_field_after_reordering_identical_text() -> None:
    trace = {"calls": [{"input": "Alice", "result": "Alice"}]}
    binding = bind(TraceInput([trace, trace]))
    first, second, third, _ = binding.records
    result = binding.release([(third.id, "C"), (second.id, "B"), (first.id, "A")])
    assert result.traces == [{"calls": [{"input": "A", "result": "B"}]}, None]
    assert result.withheld == {1: {("calls", 0, "result"): "missing"}}
    assert trace["calls"][0]["input"] == "Alice"


def test_selection_fails_closed_and_duplicate_cannot_release() -> None:
    with pytest.raises(InvalidConfigError):
        bind(TraceInput([["Alice"]], {(0, (1,)): "preserve"}))
    bound = bind(TraceInput([["Alice"], ["Alice"]]))
    first, second = bound.records
    result = bound.release([(first.id, "A"), (first.id, "B"), (second.id, "C")])
    assert result.traces == [None, ["C"]]
    assert "Alice" not in repr(result)


def test_sensitive_paths_and_values_are_absent_from_representations() -> None:
    data = TraceInput([{"private key": "private value"}], {(0, ("private key",)): "process"})
    binding = bind(data)
    result = binding.release(())
    assert result.withheld == {0: {("private key",): "missing"}}
    for item in data, binding, result, *result.inventory:
        assert "private" not in repr(item)


def test_binding_snapshots_values_and_dispositions_before_dispatch() -> None:
    trace = {"role": "user", "values": ["", "Alice"]}
    data = TraceInput([trace], {(0, ("role",)): "preserve"})
    binding = bind(data)
    trace["role"] = "changed"
    data.dispositions.clear()
    assert [record.id for record in binding.records] == ["1"]
    assert binding.release([("1", "A")]).traces == [{"role": "user", "values": ["", "A"]}]
