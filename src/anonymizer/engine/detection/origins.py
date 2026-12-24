# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read provenance for coalesced observations, keyed by the observation references from admission."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import pandas as pd

from anonymizer.engine.cells import normalize_payload
from anonymizer.engine.constants import (
    COL_AUGMENTATION_ATTEMPTS,
    COL_AUGMENTATION_DETECTION_RESULT,
    COL_DETECTOR_VIEW_ATTEMPTS,
    COL_SEED_DETECTION_RESULT,
)
from anonymizer.engine.detection.views import ViewRange
from anonymizer.engine.schemas.detection import ObservationRef


@dataclass(frozen=True)
class Origin:
    """A supporting read or a reference without view metadata, for example a regex observation."""

    observation: ObservationRef
    stage: str = ""
    component: int | None = None
    view: ViewRange | None = None
    attempt: int | None = None


ReadIndex = dict[ObservationRef, list[Origin]]


def _support(index: ReadIndex, result: Any, attempts: Any, stage: str, component: int) -> None:
    reads = normalize_payload(attempts)
    if not reads:
        return
    observations = normalize_payload(result)["observations"]
    for read in reads:
        if not read["answered"]:
            continue
        view = ViewRange(read["index"], read["read_start"], read["read_end"], read["own_start"], read["own_end"])
        for position in read["support"]:
            item = observations[position]
            ref = ObservationRef(detection_result_id=item["detection_result_id"], observation_id=item["observation_id"])
            index.setdefault(ref, []).append(Origin(ref, stage, component, view, read["attempt"]))


def read_origins(frame: pd.DataFrame) -> Iterator[ReadIndex]:
    """Only answered reads with recorded support count. A view that could see a mention may have missed it."""
    columns = [
        c for c in frame if isinstance(c, str) and c.startswith(COL_DETECTOR_VIEW_ATTEMPTS) and c.endswith("__reads")
    ]
    for i in range(len(frame)):
        index: ReadIndex = {}
        if COL_SEED_DETECTION_RESULT in frame:
            for column in columns:
                suffix = column.removeprefix(COL_DETECTOR_VIEW_ATTEMPTS).removesuffix("__reads")
                component = int(suffix.removeprefix("__")) if suffix else 0
                _support(index, frame[COL_SEED_DETECTION_RESULT].iat[i], frame[column].iat[i], "detector", component)
        if COL_AUGMENTATION_ATTEMPTS in frame and COL_AUGMENTATION_DETECTION_RESULT in frame:
            _support(
                index,
                frame[COL_AUGMENTATION_DETECTION_RESULT].iat[i],
                frame[COL_AUGMENTATION_ATTEMPTS].iat[i],
                "augmenter",
                0,
            )
        yield index
