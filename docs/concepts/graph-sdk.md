<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Graph SDK

Use the graph SDK to add release checks to a built-in strategy or define a workflow from
Python functions. This guide shows how to run a small local workflow and interpret its results.

!!! warning "For advanced use"

    Choose this interface for custom steps and release rules. If you are new to Anonymizer,
    start with [Get Started](../index.md#get-started) and
    [Choosing a strategy](choosing-a-strategy.md) instead.

Upgrading an earlier workflow? See [Migrate graph workflows to v1](#migrate-graph-workflows-to-v1).

## What the graph SDK is for

The `Anonymizer` class supports Substitute, Redact, Annotate, Hash and Rewrite. The graph SDK, in the module
`anonymizer.graph`, lets you build your own strategy from Python functions and run it locally:

- Write each step as an ordinary function: a regular expression, a call to your own model, a lookup.
- Add a separate check that decides whether the output is good enough to release.
- Get back, for each text, whether the steps ran, whether the check passed, and whether the output may be
  released, as three separate answers.

For built-in strategies with a custom detector, Substitute proposer or Rewrite evaluator,
use [bound workflows](bound-workflows.md). They also support selecting fields, grouping related rows
and inspecting detections before deciding whether to transform the input.

To keep a built-in strategy and add a required check, [extend the built-in workflow](graph-sdk/guide-verify-and-require-checks.md#require-an-extra-check-on-a-built-in-workflow).
The configured detectors and generators can still call external providers.

To define every step yourself, build a `g.Workflow` and run it with `g.prepare` and `g.protect`.
This local path runs your functions synchronously on the calling thread. Every external
call happens inside a function you wrote.

## A first program

This program protects two short texts. The first, "Alice uses alice@example.test", contains the name Alice. The
second, "Bob uses bob@example.test", contains the name Bob. There are two names to protect, but the only step
replaces Alice and knows nothing about Bob. A separate check then looks for both names in each text. The first text
no longer contains either name, so it passes and is released. The second still contains Bob, so it fails the check
and is withheld.

```python
from anonymizer import graph as g

NAMES = ("Alice", "Bob")


def redact_alice(text: str) -> str:
    """A step that knows only one of the two names."""
    return text.replace("Alice", "[NAME]")


def check_names(text: str, assess: g.Assessor) -> g.Assessment:
    """A check that is separate from the step and looks at the step's output."""
    return assess(not any(name in text for name in NAMES))


# 1. Declare the texts to protect.
scope = g.GraphScope()
alice = scope.datum("Alice uses alice@example.test")
bob = scope.datum("Bob uses bob@example.test")
graph = g.ProtectionGraph(scope, (alice, bob))

# 2. Compose the steps into a workflow.
inputs = (g.TEXT,)
verifier = g.Operation.verifier("check-names", check_names, inputs, checks=("names_removed",), subject=(g.TEXT,))
steps = (g.Operation("redact-alice", redact_alice), verifier)
workflow = g.Workflow("redact-names", steps, requires=("names_removed",))

# 3. Prepare (validate) the workflow, then run it.
prepared = g.prepare(graph, workflow, limits=g.Limits(max_targets=2))
print(prepared.summary().render())
result = g.protect(prepared)

# 4. Read the outcomes.
for name, datum in (("alice", alice), ("bob", bob)):
    outcome = result.outcome(datum)
    print(f"{name}: terminal={outcome.terminal} qualification={outcome.qualification} protected={outcome.protected}")
print(result.protected[alice])
print(result.outcome(bob).reasons)
print(result.summary().render())
```

It prints:

```text
workflow: 2 operations [redact-alice, check-names]; targets: 2
planned external requests: exact 0
terminals: none (not executed)
alice: terminal=success qualification=met protected=True
bob: terminal=success qualification=not_met protected=False
[NAME] uses alice@example.test
(Reason(code='failed', check='names_removed', verifier='check-names', cause=''),)
workflow: 2 operations [redact-alice, check-names]; targets: 2
planned external requests: exact 0
terminals: success=2; qualification: met=1, not_met=1
reasons: failed=1; protected: 1; consistent: True
observed: binding=exact 0, correction=exact 0, retry=exact 0, total=exact 0, requests=exact 0; budget: within
```

The repository ships the same program, with `assert` statements on its result, as
[`examples/graph_sdk/local_workflows.py`](https://github.com/NVIDIA-NeMo/Anonymizer/blob/main/examples/graph_sdk/local_workflows.py).
It needs no model and no network.

## What each part does

**Declare.** A `GraphScope` makes `Datum` values. A datum is one text plus an identity. Each datum you pass to
`ProtectionGraph` is a **target**: a text the workflow protects and may release. Here there are two targets and no
relations between them.

**Compose.** An `Operation` wraps one of your functions. `Operation("redact-alice", redact_alice)` reads the current
text and returns new text. `Operation.verifier(...)` wraps a function that returns an `Assessment`, a verdict about
one target, made with the `assess` it receives. The verifier says which **check** its verdict answers (`checks=("names_removed",)`) and which input it
judged (`subject=(g.TEXT,)`). The `Workflow` lists the steps in order and names the checks a target must pass
(`requires=("names_removed",)`).

Each function receives its inputs as keyword arguments. The handle `g.TEXT` supplies `text`, the current
candidate. `Operation.verifier` adds `assess`, the function that creates the verdict for this call. A verdict
counts only if the same call created it.

**Prepare.** `prepare` checks the whole workflow before any of your functions runs: that every input can be
supplied, that every required check is answered by a verifier of the final text, and that the workflow fits the
limits you set. It returns a `PreparedProtection` or raises `GraphRejection`. The first summary shows the plan: two
operations, two targets, no external requests declared.

**Protect.** `protect` runs the prepared workflow: it calls `redact_alice` for each target, then `check_names` for
each target.

**Read.** Each target has a `TargetOutcome` with three separate facts:

| Fact | Question it answers | Alice | Bob |
|---|---|---|---|
| `terminal` | Did every step run? | `success` | `success` |
| `qualification` | Did every required check pass on the final text? | `met` | `not_met` |
| `protected` | Was the output released? | `True` | `False` |

Bob's text ran without error but still contains "Bob", so the check failed and the output was withheld. A step that
succeeds is not enough for release. Alice's text was released because Alice passed the declared check: a
case-sensitive search for the names "Alice" and "Bob". `result.protected` maps released targets to their text, so
it holds Alice's text only. `reasons` says why Bob was not released.

The released text shows the scope of that check: it still contains the email address `alice@example.test`. `met`
means the declared checks passed, nothing more. The checks you write define what "protected" means for your
workflow.

## Migrate graph workflows to v1

The public names exported by `anonymizer.graph` are part of the v1 API.
If you used the earlier graph SDK, update declarations and result reads together.

| Earlier declaration or read | Use in v1 |
|---|---|
| Input and output mappings, or a tuple of subject names | Tuples of handles such as `inputs=(g.TEXT,)` and `subject=(g.TEXT,)`. A branch selector outputs `(g.ARM,)`. |
| `register_kind("score", ...)` without a class | Register the class with `kind = g.register_kind("score", int)`, then declare `score = g.OperationIO("score", kind)`. |
| `result.value(target, "score")` | Pass the handle in `result.value(target, score)` and `result.producer(target, score)`. |
| `Operation.per_invocation` or `scope="invocation"` | `Operation.phase_scoped` or `scope="phase_scoped"`. Each input arrives as a tuple in ready-target order. |
| Separate `start` and `end` on `Mention`, `Identity` or `ContextView` | Pass `g.Span(start, end)` and read `.span.start` and `.span.end`. |
| `record.members` inside a callback | Use the text-free `g.RecordRef` as a grouping key. Declare `g.TEXT` to read the current candidates. |
| `PreparedProtection.final_text` | Read `result.producer(target, g.TEXT)` after execution. Export only entries in `result.protected`. |
| `Repair.bound(iteration)` and synthetic `/bound` operations | Declare `g.REMAINING` in the repair body. Remove the old operation names from capability lists. |

Callbacks receive keywords named by the handles. A verifier also receives `assess`.
An incompatible signature raises `g.GraphRejection` when the operation is built.
If a loop needs separate findings, pass its output handle as `findings=`.
Otherwise the decision can read the candidate directly.

This local example removes one occurrence per round. With two repairs allowed,
the first call has one more repair available and the second has none. The final
check still runs and must pass before release.

```python
from anonymizer import graph as g


def repair_one_at_a_time() -> None:
    """Mask one occurrence per round and require a fresh check of the final text."""
    scope = g.GraphScope()
    target = scope.datum("Ada called Ada")
    graph = g.ProtectionGraph(scope, (target,))
    budget: list[int] = []

    def redact(text: str, remaining: int) -> str:
        budget.append(remaining)
        return text.replace("Ada", "[NAME]", 1)

    def verify(text: str, assess: g.Assessor) -> g.Assessment:
        return assess("Ada" not in text)

    def decide(text: str) -> str:
        return "repair" if "Ada" in text else "pass"

    body = g.Operation("mask", redact, inputs=(g.TEXT, g.REMAINING))
    loop = g.Repair(
        "fix",
        body=g.Workflow("body", (body,)),
        evaluate=g.Operation.verifier("check", verify, checks=("clean",), subject=(g.TEXT,)),
        decide=g.Operation("choose", decide, outputs=(g.ARM,)),
        max_iterations=2,
    )
    workflow = g.Workflow("remove-name", (loop,), requires=("clean",))
    result = g.protect(g.prepare(graph, workflow))
    assert budget == [1, 0]
    assert result.producer(target, g.TEXT) == "fix/2/mask"
    assert result.protected[target] == "[NAME] called [NAME]"


repair_one_at_a_time()
```

Check compatibility before upgrading a workflow that depends on an old
Session snapshot. A snapshot made with an incompatible format or normalization
policy raises `snapshot_incompatible`. Starting a new Session can change assignments.

## Where to go next

- [Concepts](graph-sdk/concepts.md): the model behind the four stages, and why the check is separate from the steps.
- [Glossary](graph-sdk/glossary.md): every term used in these pages, defined once.
- Task guides:
  - [Write an operation](graph-sdk/guide-write-an-operation.md)
  - [Add a verifier and require a check](graph-sdk/guide-verify-and-require-checks.md)
  - [Process all targets in one call](graph-sdk/guide-batch-targets.md)
  - [Give an operation context](graph-sdk/guide-give-an-operation-context.md)
  - [Write your own detector](graph-sdk/guide-custom-detector.md)
  - [Release related texts together](graph-sdk/guide-release-together.md)
  - [Set limits, budget requests and cancel](graph-sdk/guide-limits-budgets-cancel.md)
  - [Rebuild a document from protected parts](graph-sdk/guide-rebuild-documents.md)
  - [Find out why a target was withheld](graph-sdk/guide-read-outcomes.md)
- [Ideas](graph-sdk/ideas.md): workflows the SDK makes possible beyond the built-in strategies.
- [Reference](graph-sdk/reference.md): every public name, field, limit and error code.

## If you only use the `Anonymizer` class

You do not need this SDK to read a verdict. `run()` and `preview()` results carry one `TargetOutcome` per output
row, the same type described here: `result.outcome(row)`. A row stays in the output frame even when it is not
released, so read its outcome before you use the row. What `not_met` means depends on the mode:

- [Replace](replace.md#reading-each-rows-outcome): the row's replacements did not all land.
- [Rewrite](rewrite.md#reading-each-rows-outcome): a final check on the rewritten text failed or could not be assessed.
- [Evaluation](evaluation.md#outcomes-after-evaluate): what the judges of `evaluate()` add to each row's outcome.
