# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The package's text folds, one definition each. This module imports nothing from ``anonymizer``, so any layer,
including ``engine.graph_core``, may use it; an ad hoc ``.casefold()`` outside the modules that define the folds fails
``tests/test_match_sites.py``."""

from __future__ import annotations


def value_key(value: str) -> str:
    """The identity of a value (``casefold-whitespace-v1``): casefolded, each run of whitespace one space, none at the
    edges. Session slots and the Hash digest use it; ``MatchMode.CASELESS`` searches under the same fold (the coverage
    judge's literal filter). Changing it changes every Hash token."""
    return " ".join(value.casefold().split())


def label_key(label: str) -> str:
    """The identity of an entity label or a config field name: stripped and casefolded."""
    return label.strip().casefold()
