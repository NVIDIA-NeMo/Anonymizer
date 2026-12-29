# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The replace route's ready mask stays linear in the call's Records: the target's set is built once."""

from __future__ import annotations

import time

from anonymizer.engine.graph_core.authoring import GraphScope
from anonymizer.engine.replace import route


def test_the_ready_mask_of_twenty_thousand_records_is_built_in_linear_time() -> None:
    scope = GraphScope()
    owners = [scope.datum(f"record {i}") for i in range(20_000)]
    target = tuple(owners[::2])
    started = time.perf_counter()
    mask = route._ready_mask(owners, target)
    elapsed = time.perf_counter() - started
    assert mask == [i % 2 == 0 for i in range(20_000)]
    # Built once it takes milliseconds; a set per Record took 52 s at this size.
    assert elapsed < 2.0
