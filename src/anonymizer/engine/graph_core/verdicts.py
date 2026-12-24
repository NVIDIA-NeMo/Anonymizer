# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verifier assessments and the receipts issued for each call."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from anonymizer.engine.graph_core.kernel import KNode, KPlan
from anonymizer.engine.graph_core.values import Datum

if TYPE_CHECKING:
    from anonymizer.engine.graph_core.admission import PreparedProtection


@dataclass(frozen=True)
class Assessment:
    """Evidence returned by a verifier: ``satisfied`` True/False, or None when it could not assess.

    Build it with the ``assess`` a verifier call receives. ``target`` attributes the finding; evidence attributed to
    another target destroys attribution and makes the whole invocation inconsistent. A verdict counts only if it was
    made by the ``assess`` the call received; one built directly never counts.
    """

    satisfied: bool | None
    target: Datum | None = None
    reason: str = ""
    _assessor: Assessor | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True, init=False)
class Assessor:
    """The ``assess`` input of one verifier call: ``assess(satisfied, reason="")`` returns that call's Assessment.

    It holds a reference to its target and a receipt for the run and verifier, never the target's text, so it can be
    pickled to a worker process. A verdict it makes counts only in the call it was issued for. Outside a run,
    ``Assessor(target)`` builds one for testing a verifier function; its verdicts have no ``target`` until a run
    attributes them, and never count in a run. ``satisfied`` must be exactly ``True``, ``False`` or ``None``; any
    other value, ``numpy.bool_`` and ``1`` included, raises ``TypeError``.
    """

    _target: tuple[str, str] = field(repr=False)
    _receipt: tuple[str, int, int] | None = field(repr=False)

    def __init__(self, target: Datum) -> None:
        object.__setattr__(self, "_target", (target._scope, target._id))
        object.__setattr__(self, "_receipt", None)

    def __call__(self, satisfied: bool | None, reason: str = "") -> Assessment:
        # Reconciliation passes only ``satisfied is True``, so a truthy non-bool (np.bool_, 1, "yes") would fail
        # silently; raising makes the verifier call fail with this message instead.
        if not (satisfied is None or type(satisfied) is bool):
            kind = type(satisfied)
            name = kind.__qualname__ if kind.__module__ == "builtins" else f"{kind.__module__}.{kind.__qualname__}"
            raise TypeError(f"assess: satisfied must be True, False or None; got {name} {satisfied!r}")
        return Assessment(satisfied, None, reason, self)

    def _issued(self, run: str, node: int, iteration: int = 0) -> Assessor:
        issued = copy.copy(self)
        object.__setattr__(issued, "_receipt", (run, node, iteration))
        return issued


def _assessing(p: PreparedProtection, run: str) -> KPlan:
    """The plan with each verifier handed the ``assess`` issued for this run and node, and its verdicts attributed.

    An issued ``Assessor`` carries a receipt ``(run, node, iteration)`` and a reference to its target, never the target's text.
    A verdict it made comes back with no ``target``; the graph datum it references is filled in here, so a verdict
    returned for another target keeps that target and breaks attribution.
    """
    datums = {(d._scope, d._id): d for d in p.graph.targets}

    def attributed(a: Any) -> Any:
        if isinstance(a, Assessment) and a.target is None and a._assessor is not None:
            return replace(a, target=datums.get(a._assessor._target))
        return a

    def issuing(node: KNode, index: int) -> KNode:
        phase = node.scope == "phase_scoped"

        def call(**inputs: Any) -> Any:
            seed = inputs["assess"]
            it = p._nodes[index].iteration
            inputs["assess"] = tuple(a._issued(run, index, it) for a in seed) if phase else seed._issued(run, index, it)
            raw = node.impl(**inputs)
            if phase and isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
                return [attributed(a) for a in raw]
            return attributed(raw)

        return replace(node, impl=call)

    return replace(
        p.plan, nodes=tuple(issuing(n, i) if "assess" in n.inputs else n for i, n in enumerate(p.plan.nodes))
    )


def _fresh(a: Assessment, target: Datum, run: str, node: int, iteration: int = 0) -> bool:
    """Whether ``a`` was made by the ``assess`` issued to verifier ``node`` at ``iteration`` for ``target`` in run
    ``run``; a verdict from another visit of the same logical verifier is not."""
    issued = a._assessor
    receipt = (run, node, iteration)
    return issued is not None and issued._receipt == receipt and issued._target == (target._scope, target._id)
