# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from enum import StrEnum, auto
from typing import Literal

from data_designer.config.column_configs import LLMTextColumnConfig


class JudgeKind(StrEnum):
    DETECTION = auto()
    TYPE_FIDELITY = auto()
    ATTRIBUTE_FIDELITY = auto()
    RELATIONAL_CONSISTENCY = auto()


class JudgeColumnConfig(LLMTextColumnConfig):
    column_type: Literal["anonymizer-evaluation-judge"] = "anonymizer-evaluation-judge"  # ty: ignore[incompatible-attribute-override]
    judge_kind: JudgeKind

    @staticmethod
    def get_column_emoji() -> str:
        return "A"
