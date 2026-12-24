# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A target that entered a repair round of any Repair contributes no decisions to the Session."""

from __future__ import annotations

from typing import Any

import anonymizer.graph as sdk
from anonymizer.engine.graph_core.authoring import Branch, GraphScope, Operation, ProtectionGraph, Repair, Workflow
from anonymizer.engine.graph_core.execution import prepare, protect
from anonymizer.engine.graph_core.public_kernel import register_kind
from anonymizer.engine.graph_core.session import Decision, Session, SubjectKey

SLOT = (SubjectKey("subject-alice"), "first_name", "alice")
OTHER = (SubjectKey("subject-bob"), "first_name", "bob")
FINDINGS = sdk.OperationIO("findings", register_kind("repair-session-test-findings", tuple))
BAD = ("Alice", "Bob")  # "Bob" is a substitute the evaluator rejects


def sub(name: str, old: str, new: str, decide: bool = True) -> Operation:
    def fn(text: str) -> dict[str, Any]:
        return {"text": text.replace(old, new), "decisions": (Decision(SLOT, new),) if decide else ()}

    return Operation(name, fn, (sdk.TEXT,), (sdk.TEXT, sdk.DECISIONS))


find = Operation("find", lambda text: tuple(n for n in BAD if n in text), outputs=(FINDINGS,))
clean = Operation.verifier(
    "clean",
    lambda text, assess: assess(not any(n in text for n in BAD)),
    (sdk.TEXT,),
    checks=("clean",),
    subject=(sdk.TEXT,),
)
decide = Operation("decide", lambda findings: "repair" if findings else "pass", inputs=(FINDINGS,), outputs=(sdk.ARM,))
tidy = Operation("tidy", lambda text: text.strip())
keep = Operation("keep", lambda text: text, (sdk.TEXT,), (sdk.OperationIO("src", sdk.TEXT.kind),))


def src_plan(name: str) -> Operation:
    """A decision-only step reading a pre-loop copy of the text."""
    return Operation(
        name,
        lambda src: (Decision(SLOT, "Bob" if "Bob" in src else "Carol"),),
        (sdk.OperationIO("src", sdk.TEXT.kind),),
        (sdk.DECISIONS,),
    )


def evaluate() -> Workflow:
    return Workflow("ev", (find, clean))


def run(steps: tuple, session: Session, text: str = "Alice wrote this.") -> Any:
    scope = GraphScope()
    t = scope.datum(text)
    w = Workflow("w", steps, requires=("clean",))
    return protect(prepare(ProtectionGraph(scope, (t,)), w, session=session), session=session)


def assert_redecided(s: Session) -> None:
    """The slot is empty and a later call is free to decide a new substitute."""
    assert s._view().lookup(SLOT) is None
    assert run((sub("fresh", "Alice", "Fresh"), clean), s).content()[0][1] == "Fresh wrote this."
    assert s._view().lookup(SLOT) == "Fresh"


def test_a_pre_loop_decision_on_a_repaired_target_is_not_kept() -> None:  # A
    s = Session(stable_replacements=True)
    rep = Repair("fix", Workflow("body", (sub("resub", "Bob", "Carol"),)), evaluate(), decide, 1, findings=FINDINGS)
    r = run((sub("pre", "Alice", "Bob"), rep), s)
    assert list(r.protected.values()) == ["Carol wrote this."]
    assert_redecided(s)


def test_a_plan_applied_then_tidied_in_a_repaired_round_is_not_kept() -> None:  # A2
    plan = Operation(
        "plan",
        lambda text: (Decision(SLOT, "Carol" if "Bob" in text else "Bob"),),
        (sdk.TEXT,),
        (sdk.DECISIONS,),
    )

    def apply_fn(text: str, decisions: tuple) -> str:
        return text.replace("Alice", decisions[0].value).replace("Bob", decisions[0].value)

    apply = Operation("apply", apply_fn, (sdk.TEXT, sdk.DECISIONS))
    s = Session(stable_replacements=True)
    r = run((Repair("fix", Workflow("body", (plan, apply, tidy)), evaluate(), decide, 2, findings=FINDINGS),), s)
    assert list(r.protected.values()) == ["Carol wrote this."]
    assert_redecided(s)


def test_a_decision_only_step_on_the_repaired_source_text_is_not_kept() -> None:  # B
    note = Operation("note", lambda text: (Decision(SLOT, "Bob"),), (sdk.TEXT,), (sdk.DECISIONS,))
    s = Session(stable_replacements=True)
    rep = Repair(
        "fix",
        Workflow("body", (sub("resub", "Alice", "Carol", decide=False),)),
        evaluate(),
        decide,
        1,
        findings=FINDINGS,
    )
    r = run((note, rep), s)
    assert list(r.protected.values()) == ["Carol wrote this."]
    assert_redecided(s)


def test_a_round_whose_evaluate_reads_no_text_is_not_kept() -> None:  # D
    look = Operation("look", lambda source: ("Alice",) if "Alice" in source else (), (sdk.SOURCE,), (FINDINGS,))
    s = Session(stable_replacements=True)
    rep = Repair(
        "fix", Workflow("body", (sub("resub", "Bob", "Carol", decide=False),)), look, decide, 1, findings=FINDINGS
    )
    r = run((sub("pre", "Alice", "Bob"), rep, clean), s)
    assert list(r.protected.values()) == ["Carol wrote this."]
    assert_redecided(s)


def test_a_pre_loop_decision_tidied_before_a_repaired_round_is_not_kept() -> None:  # H
    s = Session(stable_replacements=True)
    rep = Repair(
        "fix", Workflow("body", (sub("resub", "Bob", "Carol", decide=False),)), evaluate(), decide, 1, findings=FINDINGS
    )
    r = run((sub("pre", "Alice", "Bob"), tidy, rep), s)
    assert list(r.protected.values()) == ["Carol wrote this."]
    assert_redecided(s)


def test_a_post_loop_step_reading_a_pre_loop_copy_is_not_kept() -> None:
    s = Session(stable_replacements=True)
    rep = Repair(
        "fix", Workflow("body", (sub("r", "Bob", "Carol", decide=False),)), evaluate(), decide, 1, findings=FINDINGS
    )
    r = run((sub("pre", "Alice", "Bob", decide=False), keep, rep, src_plan("post")), s)
    assert list(r.protected.values()) == ["Carol wrote this."]
    assert_redecided(s)


def test_a_final_round_body_step_reading_a_pre_loop_copy_is_not_kept() -> None:
    s = Session(stable_replacements=True)
    body = Workflow("body", (sub("r", "Bob", "Carol", decide=False), src_plan("plan")))
    r = run(
        (sub("pre", "Alice", "Bob", decide=False), keep, Repair("fix", body, evaluate(), decide, 1, findings=FINDINGS)),
        s,
    )
    assert list(r.protected.values()) == ["Carol wrote this."]
    assert_redecided(s)


def test_a_final_round_decision_of_a_repaired_target_is_not_kept() -> None:
    """Even the decision the released text was built from is not kept; a later call decides it again."""
    s = Session(stable_replacements=True)
    rep = Repair("fix", Workflow("body", (sub("resub", "Bob", "Carol"),)), evaluate(), decide, 1, findings=FINDINGS)
    r = run((sub("pre", "Alice", "Bob", decide=False), rep), s)
    assert list(r.protected.values()) == ["Carol wrote this."]
    assert_redecided(s)


def test_a_target_passed_at_round_zero_keeps_every_decision() -> None:
    s = Session(stable_replacements=True)
    rep = Repair("fix", Workflow("body", (sub("resub", "Dana", "Carol"),)), evaluate(), decide, 2, findings=FINDINGS)
    r = run((sub("pre", "Alice", "Dana"), tidy, rep), s)
    assert list(r.protected.values()) == ["Dana wrote this."]
    assert s._view().lookup(SLOT) == "Dana"


def test_a_workflow_without_a_repair_keeps_every_decision() -> None:
    s = Session(stable_replacements=True)
    r = run((sub("pre", "Alice", "Dana"), tidy, clean), s)
    assert list(r.protected.values()) == ["Dana wrote this."]
    assert s._view().lookup(SLOT) == "Dana"


def test_a_withheld_target_that_entered_no_round_keeps_its_decisions() -> None:
    """Limit 0: evaluated once, withheld, never repaired; its decisions are kept in operation order."""

    def both(text: str) -> dict[str, Any]:
        return {"text": text.replace("Alice", "Bob"), "decisions": (Decision(SLOT, "Bob"), Decision(OTHER, "Eve"))}

    pre = Operation("pre", both, (sdk.TEXT,), (sdk.TEXT, sdk.DECISIONS))
    s = Session(stable_replacements=True)
    rep = Repair("fix", Workflow("body", (sub("resub", "Bob", "Carol"),)), evaluate(), decide, 0, findings=FINDINGS)
    r = run((pre, rep), s)
    assert r.protected == {}
    assert s._view().lookup(SLOT) == "Bob"
    assert s._view().lookup(OTHER) == "Eve"


def test_two_repairs_one_entered_contributes_nothing() -> None:
    s = Session(stable_replacements=True)
    first = Repair("first", Workflow("body", (sub("r1", "Dana", "Carol"),)), evaluate(), decide, 1, findings=FINDINGS)
    second = Repair("second", Workflow("body", (sub("r2", "Bob", "Carol"),)), evaluate(), decide, 1, findings=FINDINGS)
    r = run((sub("pre", "Alice", "Dana"), first, sub("mid", "Dana", "Bob"), second), s)
    assert list(r.protected.values()) == ["Carol wrote this."]
    assert r.iterations(next(iter(r.protected))) == {"first": 0, "second": 1}
    assert_redecided(s)


def test_a_repair_in_an_untaken_branch_arm_leaves_decisions_kept() -> None:
    rep = Repair("fix", Workflow("body", (sub("resub", "Bob", "Carol"),)), evaluate(), decide, 1, findings=FINDINGS)
    pick = Operation("pick", lambda text: "skip" if "Dana" in text else "fix", outputs=(sdk.ARM,))
    br = Branch("b", pick, {"skip": Workflow("s", ()), "fix": Workflow("f", (rep,))})
    s = Session(stable_replacements=True)
    r = run((sub("pre", "Alice", "Dana"), br, clean), s)
    assert list(r.protected.values()) == ["Dana wrote this."]
    assert r.iterations(next(iter(r.protected))) == {}
    assert s._view().lookup(SLOT) == "Dana"
