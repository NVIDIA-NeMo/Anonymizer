# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read a detector reply, or raise so the call can be made again.

A reply that is not a JSON object with an ``entities`` list (an empty or truncated body, an error document, another
schema) is never read as "no entities": the detector column asks again once and then fails the Record.
"""

from __future__ import annotations

import json
from typing import Any

DETECTOR_REPLY_RETRIES = 1
"""How many times the detector is asked again after a reply that does not parse, before the Record fails."""


class DetectorReplyError(ValueError):
    """A detector reply could not be read. The message names no Record text and no reply text."""


def validate_detector_reply(raw_output: object) -> list[dict[str, Any]]:
    """Raise ``DetectorReplyError`` unless the reply is a JSON object with an ``entities`` list.

    Items in the list are not checked here; the backend reads them as before and skips non-dict items.
    """
    try:
        payload = json.loads(raw_output) if isinstance(raw_output, str) else raw_output
    except (ValueError, RecursionError):
        raise DetectorReplyError("detector reply is not JSON") from None
    if not isinstance(payload, dict) or not isinstance(payload.get("entities"), list):
        raise DetectorReplyError("detector reply is not an object with an entities list")
    return [item for item in payload["entities"] if isinstance(item, dict)]
