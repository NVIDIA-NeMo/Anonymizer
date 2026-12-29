# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Workflow operations, seed declarations and limits."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple, cast

from anonymizer.engine.graph_core.ports import (
    ARM,
    ASSESS,
    ASSESSMENT,
    CONTEXT,
    IDENTITIES,
    MENTIONS,
    RECORD,
    SESSION,
    SOURCE,
    TARGET,
    TEXT,
    OperationIO,
    Ports,
    _names,
    _ports,
)
from anonymizer.engine.graph_core.public_kernel import GraphRejection
from anonymizer.engine.graph_core.signatures import check_signature
from anonymizer.engine.graph_core.values import _reject_bare_string


class _Seed(NamedTuple):
    io: OperationIO[Any]
    about_source: bool
    reserved: bool


_SEED_TABLE = (
    _Seed(TEXT, True, False),
    _Seed(SOURCE, True, False),
    _Seed(MENTIONS, True, False),
    _Seed(CONTEXT, False, False),
    _Seed(TARGET, True, False),
    _Seed(SESSION, False, True),
    _Seed(IDENTITIES, False, True),
    _Seed(RECORD, False, True),
    _Seed(ASSESS, False, True),
)
_RESERVED_SEED_OUTPUTS = tuple(s.io.name for s in _SEED_TABLE if s.reserved)


RequestBound = Literal["none", "exact", "upper", "unknown", "opaque"]


@dataclass(frozen=True)
class Requests:
    """Declared external requests per activation: exact, known upper bound, unknown, or opaque.

    ``opaque`` declares requests the implementation can neither make visible nor control before dispatch.
    """

    bound: RequestBound = "none"
    count: int | None = 0

    def __post_init__(self) -> None:
        if self.count is not None and (type(self.count) is not int or self.count < 0):
            raise GraphRejection("invalid_request_count")

    @classmethod
    def none(cls) -> Requests:
        return cls("none", 0)

    @classmethod
    def exact(cls, n: int) -> Requests:
        return cls("exact", n) if n else cls.none()

    @classmethod
    def at_most(cls, n: int) -> Requests:
        return cls("upper", n) if n else cls.none()

    @classmethod
    def unknown(cls) -> Requests:
        return cls("unknown", None)

    @classmethod
    def opaque(cls, n: int | None = None) -> Requests:
        return cls("opaque", n)


@dataclass(frozen=True)
class Operation:
    """A caller-supplied local operation with typed inputs and outputs and declared requests.

    Inputs bind by handle name to the latest earlier output or the target's seeds. The function receives
    those names as keyword arguments. A verifier answers the named checks about its subject inputs.
    Use ``verifier`` to supply its assessor and declare its single assessment output automatically.
    """

    name: str
    fn: Callable[..., Any] = field(repr=False, compare=False)
    inputs: Ports = (TEXT,)
    outputs: Ports = (TEXT,)
    requests: Requests = Requests()
    scope: Literal["target", "phase_scoped"] = "target"
    checks: tuple[str, ...] = ()
    subject: Ports = ()

    def __post_init__(self) -> None:
        _reject_bare_string("checks", self.checks, "check names")
        _reject_bare_string("subject", self.subject, "input handles")
        object.__setattr__(self, "checks", tuple(self.checks))
        if self.scope not in ("target", "phase_scoped"):
            raise GraphRejection("invalid_scope", self.name)
        object.__setattr__(self, "inputs", _ports(self.inputs, "inputs"))
        object.__setattr__(self, "outputs", _ports(self.outputs, "outputs"))
        object.__setattr__(self, "subject", _ports(self.subject, "subject"))
        if any(p.name == "assessment" or p.kind == ASSESSMENT.kind for p in self.outputs) and not self.is_verifier:
            raise GraphRejection("verifier_io", f"{self.name}: expected only assessment, got {_names(self.outputs)}")
        if reserved := [p for p in _RESERVED_SEED_OUTPUTS if p in _names(self.outputs)]:
            raise GraphRejection("seed_output_reserved", f"{self.name}: {', '.join(reserved)}")
        if self.is_verifier and ASSESS not in self.inputs:
            raise GraphRejection("verifier_io", f"{self.name}: verifier must read assess")
        if not self.is_verifier and "assess" in _names(self.inputs):
            raise GraphRejection("verifier_io", f"{self.name}: only a verifier reads assess")
        check_signature(self.name, self.fn, self.inputs, phase=self.scope == "phase_scoped")

    @classmethod
    def verifier(
        cls,
        name: str,
        fn: Callable[..., Any],
        inputs: Ports = (TEXT,),
        requests: Requests = Requests(),
        checks: tuple[str, ...] = (),
        subject: Ports = (),
        *,
        scope: Literal["target", "phase_scoped"] = "target",
    ) -> Operation:
        ports = _ports(inputs, "inputs")
        return cls(name, fn, (*ports, ASSESS), (ASSESSMENT,), requests, scope=scope, checks=checks, subject=subject)

    @classmethod
    def phase_scoped(
        cls,
        name: str,
        fn: Callable[..., Any],
        inputs: Ports = (TEXT,),
        outputs: Ports = (TEXT,),
        requests: Requests = Requests(),
    ) -> Operation:
        """Call once over every ready target with a tuple of per-target values for each input.

        Return one entry per target in that order, either an output value, ``None`` for no output
        or an ``Exception`` instance for a failed target. Count requests once per invocation.
        """
        return cls(name, fn, inputs, outputs, requests, "phase_scoped")

    @property
    def is_verifier(self) -> bool:
        return self.outputs == (ASSESSMENT,)


@dataclass(frozen=True)
class Workflow:
    """Sequence composition; a nested ``Workflow`` is a declared, inspectable subgraph.

    ``release`` selects the result contract: ``protected`` output, or ``annotation`` output that retains source
    text and is never Protected. ``requires`` names the checks a target must pass to qualify; with none, no
    target is assessed.
    """

    name: str
    steps: tuple[Operation | Workflow | Branch | Repair, ...]
    release: Literal["protected", "annotation"] = "protected"
    requires: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _reject_bare_string("requires", self.requires, "check names")
        object.__setattr__(self, "steps", tuple(self.steps))
        object.__setattr__(self, "requires", tuple(self.requires))

    def flatten(self, prefix: str = "") -> tuple[tuple[str, Operation], ...]:
        out: list[tuple[str, Operation]] = []
        for step in self.steps:
            if isinstance(step, Workflow):
                out.extend(step.flatten(f"{prefix}{step.name}/"))
            elif isinstance(step, (Branch, Repair)):
                out.extend(step.flatten(prefix))
            else:
                out.append((f"{prefix}{step.name}", step))
        return tuple(out)


@dataclass(frozen=True)
class Branch:
    """A choice between arms, made per target by ``select``.

    ``select`` is an operation with one output of kind ``arm`` (``(ARM,)``); it returns the key of the arm
    the target takes, and any other value fails the target as ``no_eligible_path``. The other arms do not run for
    that target; their operations are ``skipped``. Each arm reads what was bound before the branch. What an arm
    produces stays inside it, except the outputs named in ``outputs``: after the branch they read the selected arm's
    latest value, or the value from before the branch when that arm does not produce one (an empty arm keeps it).
    Operation names are ``<branch>/<select>`` and ``<branch>/<arm key>/<operation>``. ``arms`` is a mapping, or a
    tuple of ``(key, workflow)`` pairs; keys are non-empty, distinct and contain no ``/`` (``invalid_branch``).
    """

    name: str
    select: Operation
    arms: Mapping[str, Workflow] | tuple[tuple[str, Workflow], ...]
    outputs: Ports = (TEXT,)

    def __post_init__(self) -> None:
        _reject_bare_string("outputs", self.outputs, "output names")
        arms = tuple(self.arms.items()) if isinstance(self.arms, Mapping) else tuple(self.arms)
        if not arms or not all(isinstance(k, str) and k and "/" not in k and isinstance(w, Workflow) for k, w in arms):
            raise GraphRejection(
                "invalid_branch", f"{self.name}: arms must map non-empty keys without '/' to workflows"
            )
        if len({k for k, _ in arms}) != len(arms):
            raise GraphRejection("invalid_branch", f"{self.name}: duplicate arm key")
        if self.select.outputs != (ARM,):
            raise GraphRejection("invalid_branch", f"{self.name}: select outputs must be (ARM,)")
        object.__setattr__(self, "arms", arms)
        object.__setattr__(self, "outputs", _ports(self.outputs, "outputs"))

    def flatten(self, prefix: str = "") -> tuple[tuple[str, Operation], ...]:
        out: list[tuple[str, Operation]] = [(f"{prefix}{self.name}/{self.select.name}", self.select)]
        for key, arm in cast(tuple[tuple[str, Workflow], ...], self.arms):
            out.extend(arm.flatten(f"{prefix}{self.name}/{key}/"))
        return tuple(out)


@dataclass(frozen=True)
class Repair:
    """A bounded evaluate, decide and repair loop, run per target.

    ``evaluate`` (an operation, or a workflow) reads the current candidate and may produce the output ``findings``.
    ``decide`` is an operation with outputs ``(ARM,)`` that returns ``"pass"`` or ``"repair"``; any other
    value fails the target as ``no_eligible_path``. On ``"repair"``, ``body`` runs on the prior candidate
    (``text``), the ``findings`` about it and ``remaining`` (the repairs left after this one, kind ``count``), and
    its new candidate is evaluated again. ``evaluate`` runs at most ``max_iterations + 1`` times (once at a limit of
    0), ``body`` and ``decide`` at most ``max_iterations`` times: after the last evaluation no decision is asked.

    With no findings handle, ``decide`` can read ``text`` directly and only ``text`` leaves the loop.
    Otherwise, ``text`` and ``findings`` are the last evaluated candidate's, and what else an iteration produces
    stays inside it. A verifier counts only for the candidate it read, so the last candidate qualifies on its own
    iteration's evidence only. Reaching the bound is not a reason to withhold anything.

    The loop is expanded once per iteration before anything runs, so admission counts the worst case: operation
    names are ``<repair>/<iteration>/<operation>``. Body operations can declare ``REMAINING`` to read the
    number of repairs left after the current round.
    """

    name: str
    body: Workflow
    evaluate: Operation | Workflow
    decide: Operation
    max_iterations: int
    findings: OperationIO[Any] | None = None

    def __post_init__(self) -> None:
        if type(self.max_iterations) is not int or self.max_iterations < 0:
            raise GraphRejection("invalid_repair", f"{self.name}: max_iterations must be an int >= 0")
        if not isinstance(self.body, Workflow) or not isinstance(self.evaluate, (Operation, Workflow)):
            raise GraphRejection(
                "invalid_repair", f"{self.name}: body must be a Workflow, evaluate an Operation or Workflow"
            )
        if self.decide.outputs != (ARM,):
            raise GraphRejection("invalid_repair", f"{self.name}: decide outputs must be (ARM,)")
        if self.findings is not None and not isinstance(self.findings, OperationIO):
            raise GraphRejection("invalid_repair", f"{self.name}: findings must name an output")
        # Without a new candidate every round would evaluate the same one, and earlier verdicts would count for it.
        if not any(TEXT in op.outputs for _, op in self.body.flatten()):
            raise GraphRejection("invalid_repair", f"{self.name}: body must output 'text'")

    def flatten(self, prefix: str = "") -> tuple[tuple[str, Operation], ...]:
        out: list[tuple[str, Operation]] = []
        for i in range(self.max_iterations + 1):
            at = f"{prefix}{self.name}/{i}/"
            if i:
                out.extend(self.body.flatten(at))
            if isinstance(self.evaluate, Workflow):
                out.extend(self.evaluate.flatten(at))
            else:
                out.append((f"{at}{self.evaluate.name}", self.evaluate))
            if i < self.max_iterations:
                out.append((f"{at}{self.decide.name}", self.decide))
        return tuple(out)


@dataclass(frozen=True)
class Limits:
    """One limits record. Count limits have defaults (provisional values); byte ceilings default to none and are
    enforced only when supplied."""

    max_operations: int = 32
    max_targets: int = 1_000
    max_mentions: int = 10_000
    max_context_items: int = 256
    max_text_bytes: int | None = None
    max_context_bytes: int | None = None
