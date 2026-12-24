# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, NamedTuple, cast

from anonymizer.engine.graph_core.public_kernel import GraphRejection, register_kind
from anonymizer.engine.graph_core.session import SESSION_VIEW
from anonymizer.engine.graph_core.values import TEXT, Datum, Identity, Record, _reject_bare_string
from anonymizer.engine.graph_core.verdicts import Assessment, Assessor

MENTIONS = register_kind("mentions", lambda v: isinstance(v, tuple))

CONTEXT = register_kind("context", lambda v: isinstance(v, tuple))

DATUM = register_kind("datum", lambda v: isinstance(v, Datum))

ASSESSMENT = register_kind("assessment", lambda v: isinstance(v, Assessment))

ASSESSOR = register_kind("assessor", lambda v: isinstance(v, Assessor))

ARM = register_kind("arm", lambda v: isinstance(v, str))

COUNT = register_kind("count", lambda v: type(v) is int)

IDENTITIES = register_kind("identities", lambda v: isinstance(v, tuple) and all(isinstance(i, Identity) for i in v))

RECORD = register_kind("record", lambda v: isinstance(v, Record))


class _Seed(NamedTuple):
    """A value every target starts with, readable by name: its kind; whether evidence about it is about the source
    text (a candidate version), or about no candidate; whether an operation may not shadow it with an output."""

    name: str
    kind: str
    about_source: bool
    reserved: bool


_SEED_TABLE = (
    _Seed("text", TEXT, True, False),
    _Seed("source", TEXT, True, False),
    _Seed("mentions", MENTIONS, True, False),
    _Seed("context", CONTEXT, False, False),
    _Seed("target", DATUM, True, False),
    _Seed("session", SESSION_VIEW, False, True),
    _Seed("identities", IDENTITIES, False, True),
    _Seed("record", RECORD, False, True),
    _Seed("assess", ASSESSOR, False, True),
)
# Seeds an operation may not shadow with an output.

_RESERVED_SEED_OUTPUTS = tuple(s.name for s in _SEED_TABLE if s.reserved)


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

    Inputs bind by name to the latest earlier output, else to the per-target seeds ``text`` (current candidate),
    ``source`` (original text), ``mentions``, ``context``, ``target``, ``session`` (a read-only Session view),
    ``identities`` (the target's declarations, by start and end), ``record`` (the target's Record) and ``assess`` (a
    verifier's :class:`Assessor`). An operation whose output kind is ``assessment`` is a verifier; ``checks`` names
    the workflow requirements its assessment answers and ``subject`` names the inputs the assessment is about
    (required with ``checks``; there is no default). A verifier's outputs are exactly
    ``{"assessment": "assessment"}`` and its inputs include ``{"assess": "assessor"}``; any other layout with an
    ``assessment`` kind or output name, or an ``assess`` input on any other operation, is rejected with
    ``GraphRejection("verifier_io")``.
    """

    name: str
    fn: Callable[..., Any] = field(repr=False, compare=False)
    inputs: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({"text": TEXT}))
    outputs: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({"text": TEXT}))
    requests: Requests = Requests()
    scope: Literal["target", "phase_scoped"] = "target"
    checks: tuple[str, ...] = ()
    subject: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _reject_bare_string("checks", self.checks, "check names")
        _reject_bare_string("subject", self.subject, "input names")
        object.__setattr__(self, "subject", tuple(self.subject))
        object.__setattr__(self, "checks", tuple(self.checks))
        if self.scope == "invocation":  # older spelling of "phase_scoped"
            object.__setattr__(self, "scope", "phase_scoped")
        # The caller keeps its own mappings; the admitted inputs and outputs cannot change after preparation.
        object.__setattr__(self, "inputs", MappingProxyType(dict(self.inputs)))
        object.__setattr__(self, "outputs", MappingProxyType(dict(self.outputs)))
        # Reconciliation reads the output named "assessment" as an Assessment, so a verifier declares only that output.
        standard = {"assessment": ASSESSMENT}
        if (ASSESSMENT in self.outputs.values() or "assessment" in self.outputs) and self.outputs != standard:
            raise GraphRejection("verifier_io", f"{self.name}: outputs must be {standard}; got {dict(self.outputs)}")
        # These seeds carry caller declarations, Session state and the verifier's ``assess``; an output of the same
        # name would replace them.
        if reserved := [p for p in _RESERVED_SEED_OUTPUTS if p in self.outputs]:
            raise GraphRejection("seed_output_reserved", f"{self.name}: {', '.join(reserved)}")
        # A verdict counts only if the verifier's own ``assess`` made it, so every verifier reads that seed, and
        # nothing else does.
        if self.is_verifier and self.inputs.get("assess") != ASSESSOR:
            raise GraphRejection("verifier_io", f"{self.name}: inputs must include 'assess': {ASSESSOR!r}")
        if not self.is_verifier and "assess" in self.inputs:
            raise GraphRejection("verifier_io", f"{self.name}: only a verifier reads 'assess'")

    @classmethod
    def verifier(
        cls,
        name: str,
        fn: Callable[..., Any],
        inputs: Mapping[str, str] | None = None,
        requests: Requests = Requests(),
        checks: tuple[str, ...] = (),
        subject: tuple[str, ...] = (),
    ) -> Operation:
        inputs = MappingProxyType(dict(inputs or {"text": TEXT, "assess": ASSESSOR}))
        _reject_bare_string("checks", checks, "check names")
        return cls(name, fn, inputs, {"assessment": ASSESSMENT}, requests, checks=tuple(checks), subject=subject)

    @classmethod
    def phase_scoped(
        cls,
        name: str,
        fn: Callable[..., Any],
        inputs: Mapping[str, str] | None = None,
        outputs: Mapping[str, str] | None = None,
        requests: Requests = Requests(),
    ) -> Operation:
        """An operation called once over every ready target; each input is a tuple of per-target values.

        ``fn`` returns one entry per target in that order: an output value, ``None`` (no output) or an
        ``Exception`` instance (that target failed). Its declared requests count once per invocation.
        """
        return cls(
            name,
            fn,
            MappingProxyType(dict(inputs or {"text": TEXT})),
            MappingProxyType(dict(outputs or {"text": TEXT})),
            requests,
            "phase_scoped",
        )

    per_invocation = phase_scoped  # older name

    @property
    def is_verifier(self) -> bool:
        return ASSESSMENT in self.outputs.values()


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

    ``select`` is an operation with one output of kind ``arm`` (``{"arm": "arm"}``); it returns the key of the arm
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
    outputs: tuple[str, ...] = ("text",)

    def __post_init__(self) -> None:
        _reject_bare_string("outputs", self.outputs, "output names")
        arms = tuple(self.arms.items()) if isinstance(self.arms, Mapping) else tuple(self.arms)
        if not arms or not all(isinstance(k, str) and k and "/" not in k and isinstance(w, Workflow) for k, w in arms):
            raise GraphRejection(
                "invalid_branch", f"{self.name}: arms must map non-empty keys without '/' to workflows"
            )
        if len({k for k, _ in arms}) != len(arms):
            raise GraphRejection("invalid_branch", f"{self.name}: duplicate arm key")
        if dict(self.select.outputs) != {"arm": ARM}:
            raise GraphRejection("invalid_branch", f"{self.name}: select outputs must be {{'arm': {ARM!r}}}")
        object.__setattr__(self, "arms", arms)
        object.__setattr__(self, "outputs", tuple(self.outputs))

    def flatten(self, prefix: str = "") -> tuple[tuple[str, Operation], ...]:
        out: list[tuple[str, Operation]] = [(f"{prefix}{self.name}/{self.select.name}", self.select)]
        for key, arm in cast(tuple[tuple[str, Workflow], ...], self.arms):
            out.extend(arm.flatten(f"{prefix}{self.name}/{key}/"))
        return tuple(out)


@dataclass(frozen=True)
class Repair:
    """A bounded evaluate, decide and repair loop, run per target.

    ``evaluate`` (an operation, or a workflow) reads the current candidate and produces the output ``findings``.
    ``decide`` is an operation with outputs ``{"arm": "arm"}`` that returns ``"pass"`` or ``"repair"``; any other
    value fails the target as ``no_eligible_path``. On ``"repair"``, ``body`` runs on the prior candidate
    (``text``), the ``findings`` about it and ``remaining`` (the repairs left after this one, kind ``count``), and
    its new candidate is evaluated again. ``evaluate`` runs at most ``max_iterations + 1`` times (once at a limit of
    0), ``body`` and ``decide`` at most ``max_iterations`` times: after the last evaluation no decision is asked.

    After the loop, ``text`` and ``findings`` are the last evaluated candidate's; what else an iteration produces
    stays inside it. A verifier counts only for the candidate it read, so the last candidate qualifies on its own
    iteration's evidence only. Reaching the bound is not a reason to withhold anything.

    The loop is expanded once per iteration before anything runs, so admission counts the worst case: operation
    names are ``<repair>/<iteration>/<operation>``, with ``<repair>/<i>/bound`` the node that supplies ``remaining``.
    """

    name: str
    body: Workflow
    evaluate: Operation | Workflow
    decide: Operation
    max_iterations: int
    findings: str = "findings"

    def __post_init__(self) -> None:
        if type(self.max_iterations) is not int or self.max_iterations < 0:
            raise GraphRejection("invalid_repair", f"{self.name}: max_iterations must be an int >= 0")
        if not isinstance(self.body, Workflow) or not isinstance(self.evaluate, (Operation, Workflow)):
            raise GraphRejection(
                "invalid_repair", f"{self.name}: body must be a Workflow, evaluate an Operation or Workflow"
            )
        if dict(self.decide.outputs) != {"arm": ARM}:
            raise GraphRejection("invalid_repair", f"{self.name}: decide outputs must be {{'arm': {ARM!r}}}")
        if not isinstance(self.findings, str) or not self.findings:
            raise GraphRejection("invalid_repair", f"{self.name}: findings must name an output")
        # Without a new candidate every round would evaluate the same one, and earlier verdicts would count for it.
        if not any("text" in op.outputs for _, op in self.body.flatten()):
            raise GraphRejection("invalid_repair", f"{self.name}: body must output 'text'")

    def bound(self, iteration: int) -> Operation:
        """The node of ``iteration`` that supplies ``remaining``."""
        left = self.max_iterations - iteration
        return Operation("bound", lambda: left, inputs={}, outputs={"remaining": COUNT})

    def flatten(self, prefix: str = "") -> tuple[tuple[str, Operation], ...]:
        out: list[tuple[str, Operation]] = []
        for i in range(self.max_iterations + 1):
            at = f"{prefix}{self.name}/{i}/"
            if i:
                out.append((f"{at}bound", self.bound(i)))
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
