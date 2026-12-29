# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Require account links before stable substitution in two synthetic exports.

Use NEMO_TELEMETRY_ENABLED=false before launching Python. The example recognizes
only a leading Nadia. Its trusted account links and substitute names are invented.
"""

from __future__ import annotations

import anonymizer as a
from anonymizer import graph as g


def read(field: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
    if field.text.startswith("Nadia "):
        return (a.DetectedSpan(0, 5, "first_name", "Nadia"),)
    return ()


def main() -> None:
    sdk = a.Anonymizer(data_designer_run_config=a.RunConfig(otel_metrics_port=None))
    policy = a.Detect(entity_labels=["first_name"], builtin_regexes=False)
    stable = a.Substitute(consistency="session")
    aliases = {"north": "Leona", "south": "Tessa"}
    exports = (
        (("a", "north", "Nadia requested help"), ("b", "south", "Nadia reported a delay")),
        (("c", "south", "Nadia confirmed delivery"), ("d", "north", "Nadia followed up")),
    )
    accounts: dict[str | int, str] = {key: account for batch in exports for key, account, _ in batch}
    proposed = 0

    def propose(request: a.Proposal) -> dict[str, str]:
        nonlocal proposed
        proposed += len(request.entries)
        name = aliases[accounts[request.source.row_id]]
        return {entry.alias: name for entry in request.entries}

    for complete in (False, True):
        session = g.Session(stable_replacements=True)
        proposed = 0
        for batch in exports:
            data = a.bind([{"id": key, "subject": text} for key, _, text in batch], fields=["subject"])
            links = tuple(
                g.Identity(data.datum(key, "subject"), g.Span(0, 5), g.SubjectKey(account)) for key, account, _ in batch
            )
            plan = data.detect(policy, detector=read).resolve(
                declarations=links if complete else links[:1], require_bound=True
            )
            result = sdk.execute(plan.replace(stable, proposer=propose), session=session)
            for key, account, _ in batch:
                if key in result.released:
                    assert result.released[key]["subject"].split()[0] == aliases[account]
                else:
                    assert result.field(key, "subject").reason == "identity_required"
            print("Released", sorted(result.released), "total proposals", proposed)
            session = g.Session.restore(g.SessionSnapshot.from_bytes(session.snapshot().to_bytes()))


if __name__ == "__main__":
    main()
