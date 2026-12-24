# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Redact email and IP addresses locally in synthetic tickets.

Set NEMO_TELEMETRY_ENABLED=false before launching Python to disable telemetry.
This narrow policy leaves other identifiers untouched.
"""

from __future__ import annotations

import anonymizer as a


def main() -> None:
    labels = ["email", "ipv4", "ipv6"]
    policy = a.Detect(
        entity_labels=labels,
        regex_rules=[
            a.BuiltinRegex(label=label, validate_matches_with_llm=False, detect_additional_matches=False)
            for label in labels
        ],
    )
    tickets = [
        {"id": 1, "note": "Reply to help@example.test or copy help@example.test."},
        {"id": 2, "note": "Connect from 192.0.2.35 via 2001:db8::12."},
    ]
    sdk = a.Anonymizer(data_designer_run_config=a.RunConfig(otel_metrics_port=None))
    detection = a.bind(tickets, fields=["note"]).detect(policy)
    observed = sdk.execute(detection)
    result = sdk.execute(detection.replace(a.Redact()), observation=observed)
    for key in (1, 2):
        if key in result.released:
            print(key, result.released[key])
        else:
            print(key, "withheld")


if __name__ == "__main__":
    main()
