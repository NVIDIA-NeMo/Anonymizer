# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The package's text folds, one definition each. This module imports nothing from ``anonymizer``, so any layer,
including ``engine.graph_core``, may use it; an ad hoc ``.casefold()`` outside the modules that define the folds fails
``tests/test_match_sites.py``."""

from __future__ import annotations


def value_key(value: str) -> str:
    """The identity of a value (``casefold-dotless-i-whitespace-v2``): casefolded, the dotless ı (U+0131) as "i", each
    run of whitespace one space, none at the edges. Session slots and the Hash digest use it.

    ``str.casefold`` keeps "ı" apart from "i" although both have the upper case "I", so without that step a value and
    its upper case could be two values ("Işık" and "IŞIK"). It is the only character whose upper case folds to
    another key (``tests/test_folds.py`` scans for a second), so a value and any re-casing of it share one key. Values
    that differ only by "ı" and "i" are one value. ``MatchMode.CASELESS`` (the coverage judge's literal filter)
    searches under the same fold except for that step. Changing this changes Hash tokens and the Session snapshots
    that load (``session.NORMALIZATIONS``)."""
    return " ".join(value.casefold().replace("\u0131", "i").split())


def label_key(label: str) -> str:
    """The identity of an entity label or a config field name: stripped and casefolded."""
    return label.strip().casefold()
