<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Graph SDK reference

This page lists every public name in `anonymizer.graph`, the fields of the values you receive, the limits, and every
rejection code. Use it to look things up; the [guides](../graph-sdk.md#where-to-go-next) explain how to use them.

Import the module as `from anonymizer import graph as g`. The public names below are part of the v1 API.

## Public names

| Name | What it is |
|---|---|
| `GraphScope` | Namespace for datums and records. `datum(text)`, `record(members)`. |
| `Datum` | One text with an identity. Field `text`. Made only by `GraphScope.datum`. |
| `Mention` | A labelled span of a target's original text. |
| `ContextScope` | The context one target may read. |
| `ContextView` | A span of a datum delivered as context. |
| `ContextSource` | A named provider of context items, with item and byte bounds, called once per run. |
| `Dependency` | Withhold `dependent` when `on` is withheld. |
| `OutputGroup` | Release `members` together or not at all. |
| `RecordRef` | A hashable grouping key. The `record` input supplies `record.ref`, which has no member data. |
| `Record` | A group of targets that belong together. Made only by `GraphScope.record`. Released all together or not at all; `prepare(..., partial_release=True)` releases each member on its own checks. |
| `ProtectionGraph` | The targets of one run and their relations. |
| `Span` | A half-open character range shared by mentions, identities and context views. |
| `OperationIO` | A named handle for a value of a registered kind. |
| `TEXT` | The current candidate. A new text output replaces it. |
| `SOURCE` | The original target text. |
| `TARGET` | The target datum. |
| `MENTIONS` | The target's tuple of mentions. |
| `IDENTITIES` | The target's tuple of subject declarations. |
| `RECORD` | The target's text-free grouping key. |
| `CONTEXT` | Text context for this target. |
| `context_of` | Construct a context handle for a registered item kind. |
| `ContextItem` | One item delivered through a context handle. |
| `SESSION` | Read-only assignment state for an operation. |
| `DECISIONS` | Assignment decisions proposed by an operation. |
| `ARM` | The selector or repair decision. |
| `REMAINING` | The number of repairs still available after the current one. |
| `Attempt` | A target's execution evidence for one operation. |
| `Operation` | One step. Also `Operation.verifier` and `Operation.phase_scoped`. |
| `Workflow` | An ordered sequence of operations, nested workflows and branches. |
| `StockWorkflow` | A built-in bound workflow with optional additional required verifiers. |
| `StockInspection` | A description of that workflow before execution. |
| `StockStep` | One step in the description, including its declared inputs, outputs and checks. |
| `Branch` | A per-target choice between workflows, made by a selector operation. |
| `Repair` | A bounded evaluate, decide and repair loop, expanded once per iteration. |
| `Requests` | A step's declared external requests per call. |
| `Assessment` | A verifier's verdict for one target. |
| `Assessor` | The `assess` input a verifier call receives; it makes that call's `Assessment`. |
| `Limits` | Bounds on one run. |
| `prepare` | Validate a graph and workflow; returns `PreparedProtection`. |
| `PreparedProtection` | A validated workflow, accepted only by `protect`. |
| `protect` | Run a prepared workflow; returns `ProtectionResult`. |
| `CancelToken` | Stops a run between calls. |
| `ProtectionResult` | The result of one run. |
| `TargetOutcome` | The outcome of one target. |
| `Reason` | One cause of not qualifying or not being released. |
| `Advisory` | The verdict on a check the workflow does not require. |
| `InspectionDiagnostic` | A declaration-level warning about a possible stale Session decision. |
| `InspectionSummary` | Content-free counts and diagnostics for a plan or a run. |
| `GraphRejection` | The error raised for invalid declarations and workflows. |
| `Kind` | Registered value name and runtime type. |
| `register_kind` | Register a value kind for operation inputs and outputs. |
| `Session` | Caller-held state that keeps assignments across runs. |
| `SessionMode` | The mode of a `Session`. |
| `SessionView` | The read-only view of a `Session` an operation receives. |
| `SessionSnapshot` | A Session's state as bytes, for moving it between processes. |
| `SubjectKey` | The subject part of a Session slot. |
| `Decision` | An assignment an operation returns for the Session to accept. |
| `Identity` | A span of a target declared to belong to one subject. |

## Declaring the graph

**`GraphScope()`**

- `datum(text: str) -> Datum`. A non-string raises `GraphRejection("datum_not_text")`, which is also a `TypeError`.
- `record(members: tuple[Datum, ...]) -> Record`. Members are kept in the given order. Not a tuple of datums:
  `invalid_record`; empty: `empty_record`. A record of one member is allowed. Each target is in exactly one record:
  a target in no declared record is its own one-member record.

**`Datum`**: field `text`. Equality and hashing use identity only; two datums with the same text are not equal. Its
`repr` hides the text. A graph accepts copies with the original text. A changed copy raises
`datum_text_conflict` at declaration, even if the graph never sees the original. Result lookups use identity
and read the text held by the graph.

`Span` (**`Span(start, end)`**) holds a half-open character range with integer bounds. Negative or inverted bounds raise
`ValueError`. Boolean bounds raise `TypeError`. Read the offsets as `span.start` and `span.end`.

**`Mention(datum, Span(start, end), label, text=None)`**: `[start, end)` is a character range of `datum.text`. `label`
must not be empty (`mention_unlabelled`). When `text` is given it must equal that slice.

**`ContextView(target, over, Span(start, end))`**: the span `[start, end)` of datum `over`, delivered as context to
`target`.

**`ContextSource(name, provider, max_items, max_bytes=None, kind=TEXT.kind)`**: `provider()` returns an iterable of
items of kind `kind`. More than `max_items` items closes the retrieval as `overflow`; never truncated. `max_bytes`
is an optional UTF-8 ceiling on this source's items. One name is one source across the graph.

**`ContextScope(target, items)`**: `items` is a sequence of `Datum`, `ContextView` and `ContextSource`, in the order
delivered.

**`Dependency(dependent, on)`**, **`OutputGroup(members)`**: see
[Release related texts together](guide-release-together.md).

**`ProtectionGraph(scope, targets, mentions=(), context=(), dependencies=(), groups=(), *, records=(), identities=())`**

- Sequences are copied into tuples, so changing your lists later has no effect. The same holds for the sequences
  passed to the relation types, to `Operation` and to `Workflow`. Constructing any of these values has no effect:
  no callback or provider runs.
- `record_of(target) -> Record`: the declared record holding `target`, else its own one-member record.
- `all_records -> tuple[Record, ...]`: every target's record once, ordered by each record's earliest target.
- Construction raises `GraphRejection` for the codes listed under [Rejection codes](#rejection-codes).

## Composing the workflow

Declare a tuple of `OperationIO` handles for each operation's inputs, outputs and verifier subject.
Built-in handles include `TEXT`, `SOURCE`, `MENTIONS`, `CONTEXT`, `TARGET`, `SESSION`, `IDENTITIES`,
`RECORD`, `DECISIONS`, `ARM` and `REMAINING`. Use `context_of` with a registered item kind to receive
a tuple of `ContextItem` values. A verifier receives its assessor automatically.

**`Operation(name, fn, inputs=(TEXT,), outputs=(TEXT,), requests=Requests(), scope="target", checks=(), subject=())`**

- `fn` is called with one keyword argument per input.
- With one output, `fn` returns the value; with several, a mapping with exactly those output names.
- `scope` is `"target"` (once per target) or `"phase_scoped"` (once for all ready targets).
- `checks`: the checks a verifier's assessment answers. `subject`: the inputs it is about. Both are tuples.
- `is_verifier`: `True` when an output has kind `"assessment"`.
- An output named `session`, `identities`, `record` or `assess` raises `seed_output_reserved`. An `assessment` output
  alongside other outputs or under another output name, an output named `assessment` of another kind, a verifier
  without the assessor input, or another operation with an `assess` input, raises
  `GraphRejection("verifier_io")`.

**`Branch(name, select, arms, outputs=(TEXT,))`**: a step of a `Workflow` that sends each target down one arm.

- `select` is an operation with outputs `(ARM,)`. It returns the key of the arm the target takes; a value that
  is not one of the keys, including one that is not a string, fails the target as `no_eligible_path`.
- `arms` maps each key to a `Workflow` (it may be empty); a tuple of `(key, workflow)` pairs is accepted too. Keys
  are non-empty, distinct and contain no `/`. The other arms' operations are `skipped` for that target.
- An arm reads what was bound before the branch. What it produces stays inside it, except those named in `outputs`:
  after the branch they read the selected arm's latest value, or the value from before the branch when the arm does
  not produce one.
- Operation names are `<branch>/<select>` and `<branch>/<key>/<operation>`. A target becomes ready for an operation
  once the operations on its own path before it have settled. `protect` still dispatches in declared operation order
  (each operation over every target ready for it), so a target does not run ahead of the others; a target-major
  schedule is not offered yet. A phase-scoped operation is called once over every target that reaches it.
- A verifier counts for a target only when each of its `subject` inputs, read on the arms that target took, derives
  from that target's final candidate.
- Each requirement must be answerable on every path's final candidate (`required_check_not_final`). The planned
  request count adds every arm and becomes an upper bound.
- `invalid_branch`: no arms; an arm that is not a `Workflow`; an empty, repeated or `/`-containing key; or `select`
  outputs other than `(ARM,)`.
  `branch_output_unbound`: a name in `outputs` that some arm leaves unbound.

**`Repair(name, body, evaluate, decide, max_iterations, findings=None)`**: a step of a `Workflow` that evaluates
each target's candidate and repairs it until `decide` passes it or the bound is reached.

- `evaluate` is an operation or a `Workflow` over the candidate. Pass a `findings` handle to expose its
  findings to `decide`, the next repair and later operations. Without that handle, `decide` can read `TEXT`
  directly and only `TEXT` leaves the loop.
- `decide` has outputs `(ARM,)` and returns `"pass"` or `"repair"`; any other value fails the target as
  `no_eligible_path`. Replacing `decide` changes routing without touching `evaluate`, and the reverse.
- On `"repair"`, `body` (a `Workflow`) reads the prior candidate `text`, any declared findings and `REMAINING`
  if requested. With two repairs allowed, `remaining` is 1 then 0. A grouped body receives one integer
  per ready target. The new `text` is then evaluated again.
- `evaluate` runs at most `max_iterations + 1` times (once at a limit of 0); `body` and `decide` at most
  `max_iterations` times. No decision is asked after the last evaluation.
- After the loop, `text` and any declared findings are the last evaluated candidate's, and nothing else any round produces is
  bound (a later reader of another `evaluate` output is `unbound_input`). A verifier counts only for the candidate
  it read, so that candidate qualifies on its own iteration's evidence; a verdict returned from another iteration is
  `stale_assessment`. Reaching the bound never withholds anything by itself: release comes from the required checks.
- Expanded names follow `<repair>/<i>/<operation>`. The limit counts one initial evaluation, then a decision,
  body and evaluation per allowed repair. Supplying `REMAINING` adds no operation. A grouped body runs once
  per iteration over the targets that reach it, in target order.
- Operation names must be unique within a round. List each expanded name in `capabilities` if supplied.
- `invalid_repair`: `max_iterations` not an `int` of at least 0, `body` not a `Workflow` or without an operation that outputs `text` (one inside a nested `Branch` arm counts, so a
  body whose selected arm produces no new text still passes this check; the check is conservative and only catches a
  body that can never produce one), `evaluate` neither an
  operation nor a `Workflow`, `decide` without outputs `(ARM,)`, or a `findings` value other than a handle or `None`.

**`Operation.verifier(name, fn, inputs=(TEXT,), requests=Requests(), checks=(), subject=(), *, scope="target")`**
adds an `assess` input and a single `assessment` output. Declare the inputs that the verifier checks.

**`Operation.phase_scoped(name, fn, inputs=(TEXT,), outputs=(TEXT,), requests=Requests())`**: `fn` receives each input as a
tuple of per-target values in target order and returns a sequence of one entry per target: a value, `None`
(`missing_output`) or an `Exception` instance (`raised`). If `fn` raises, every target it was given fails with
`raised`. If it returns something that is not a sequence of one entry per target, every target it was given fails
with `invalid_output`, and the error is kept on each outcome's `error`. Targets that failed an earlier step are not
passed in and stay blocked. Declared requests count once per run.
Use `scope="target"` for individual calls or `scope="phase_scoped"` for grouped calls. Other scopes raise `invalid_scope`.

**`Workflow(name, steps, release="protected", requires=())`**

- `steps`: operations and nested workflows, in order.
- `release`: `"protected"` or `"annotation"`. An annotation workflow is for content that keeps the source text,
  such as labels or measurements; it never releases output. A protected workflow may not contain a workflow with
  any other `release`, at any depth (`annotation_in_protected`).
- `requires`: the checks a target must pass to qualify. A nested workflow's `requires` apply to the whole run.
- `flatten() -> tuple[tuple[str, Operation], ...]`: steps with their path names, such as `inner/step`.

**`Requests`** (fields `bound`, `count`)

| Constructor | `bound` | Plan effect |
|---|---|---|
| `Requests.none()` (default) | `none` | adds 0 |
| `Requests.exact(n)` | `exact` | adds `n` |
| `Requests.at_most(n)` | `upper` | adds `n`; the plan becomes an upper bound |
| `Requests.unknown()` | `unknown` | the plan becomes unknown |
| `Requests.opaque(n=None)` | `opaque` | the plan becomes unknown |

`exact(0)` and `at_most(0)` return `Requests.none()`. A negative or non-integer count raises
`invalid_request_count`.

**`Assessment(satisfied, target=None, reason="")`**: `satisfied` is `True`, `False` or `None` (could not decide);
`target` is the target the verdict is about. A verifier makes it with `assess(satisfied, reason)`, and the run sets
`target`. A verdict counts only if the `assess` of the same call made it: one kept from an earlier run, made by
another verifier or for another check, or built directly with `Assessment(...)` does not count. A required check
then reports `stale_assessment` and an advisory check `could_not_assess`. A verdict made by the call's `assess`
still counts after a copy, a pickle round trip or a trip through a worker process. Two `Assessment` values are equal
when their `satisfied`, `target` and `reason` are.

**`Assessor`**, the `assess` input: `assess(satisfied, reason="") -> Assessment`. Each verifier call receives its own,
issued for the run, the verifier and the target; it holds a reference to the target, not the target's text, so it
can be pickled to a worker process. A phase-scoped verifier receives a tuple and returns `assess[i](...)` for target
`i`; a verdict returned at another target's position names that target and makes the run inconsistent.
`Assessor(target)` builds one for calling a verifier function outside a run; its verdicts have no `target`, and in a
run they do not count.

**`register_kind(name, type_, check=None, measure=None, copy=None) -> Kind`** registers a runtime class and
optional value check, byte measure and copy function. Reusing the same name requires the same class and
callables. A conflicting registration raises `kind_conflict`. Byte ceilings require a measure.

### Built-in kinds and seeds

The built-in kinds are `text`, `mentions`, `context[text]`, `datum`, `assessment`, `assessor`, `session-view`, `decisions`,
`identities`, `record`, `arm` and `count`.

| Seed | Kind | Value |
|---|---|---|
| `text` | `text` | The current candidate (the original text before any step outputs `text`) |
| `source` | `text` | The original text |
| `mentions` | `mentions` | Mentions declared on the graph for the target, by start offset |
| `context` | `context[text]` for text, otherwise `context[item_kind]` | Tuple of context items |
| `target` | `datum` | The target |
| `session` | `session-view` | A read-only view of the run's Session (see [Session](#session)) |
| `identities` | `identities` | The target's identity declarations |
| `record` | `record` | The target's `RecordRef` |
| `assess` | `assessor` | The `Assessor` for this verifier call; verifiers only |

An input binds to the latest earlier output of the same name, else to the seed of that name.

### What a verifier's subject traces to (provisional)

`prepare` decides whether a verifier checked the final candidate from declared inputs and outputs only. The
seeds `text`, `source`, `mentions` and `target` trace to the original text; `context`, `session`, `identities`, `record` and `assess` trace to no text. Each step with
a `text` output makes a new candidate, and every output of that step traces to that candidate; this rule, that
evidence returned beside a text is about that text, is marked interim in the code. Any other step's outputs trace
to everything its inputs trace to. A verifier counts for required checks only when every subject input traces to the
final candidate.

A verifier with neither `checks` nor `subject` is allowed and answers no check. A verifier of earlier text is a
diagnostic: its assessment is readable with `value(target, verifier.outputs[0], producer=name)` but answers no required
check. `prepare` checks the declaration, not what the callback reads: a verifier that declares `text` as its subject
but bases its verdict on an earlier value is still accepted. To stop a target early, raise from an operation.

## Limits (default values provisional)

**`Limits(max_operations=32, max_targets=1000, max_mentions=10000, max_context_items=256, max_text_bytes=None, max_context_bytes=None)`**

| Field | Bounds | Rejection |
|---|---|---|
| `max_operations` | Steps after flattening | `over_limit` |
| `max_targets` | Targets | `over_limit` |
| `max_mentions` | Declared mentions; during the run, also mentions detectors return | `over_limit` (at run time, a target reason) |
| `max_context_items` | Static context items plus the sum of sources' `max_items` | `over_limit` |
| `max_text_bytes` | UTF-8 size of each target | `over_byte_ceiling` |
| `max_context_bytes` | UTF-8 size of all context | `over_byte_ceiling` (at run time, a retrieval status) |

## Preparing and running

**`prepare(graph, workflow, *, limits=None, capabilities=None, request_budget=None, session=None, partial_release=False) -> PreparedProtection`**

- Runs no callback and no context provider.
- `limits`: defaults to `Limits()`.
- `capabilities`: a tuple of flattened operation names allowed to run, as in `PreparedProtection.names` (such as
  `inner/step`); default, all operations of the workflow. An operation
  not listed raises `capability_not_admitted`.
- `request_budget`: refuses a plan above it (`over_request_budget`) or one that is unknown
  (`hard_budget_without_visibility`). Not enforced during the run.
- `partial_release`: release each member of a declared record on its own checks instead of the whole record
  (`invalid_partial_release` if not a bool).

**`PreparedProtection`**: fields `limits`, `names` (flattened operation names), `planned_requests`, `capabilities`;
`summary() -> InspectionSummary`. It cannot be pickled or copied (`TypeError`), and `protect` refuses a value with
any field replaced after `prepare` (`not_prepared`).

**`protect(prepared, *, cancel=None, session=None) -> ProtectionResult`**: runs on the calling thread. Rechecks limits and
capabilities first. A callback's `Exception` fails its target; `protect` does not raise it. `BaseException`, such
as `KeyboardInterrupt`, propagates. Every `Assessment` a verifier returns must be about the target it was produced
for; one without a target, or naming another target, makes the whole run inconsistent, so no target qualifies,
while the assessments stay readable on the result. A verdict made by the call's `assess` is about its target. An `Anonymizer.run()`, `preview()` or `evaluate()` called from
a callback, whose steps the cancellation stops, raises `AnonymizerWorkflowError` instead of returning partial
output.

**`CancelToken()`**: `cancel()`, settable from any thread; `cancelled` property. Checked before each call.

## Session

A `Session` keeps assignments across calls to `protect`. Snapshot compatibility depends on the format,
normalization policy and version. Pass the same object to `prepare(..., session=s)` and `protect(prepared, session=s)`.

- `Session()` retains nothing; `Session(stable_replacements=True)` keeps each assignment an operation decides, so a
  later call can reuse it. An invalid mode raises `session_mode_invalid`. `SessionMode` is the mode of a Session.
- Operations read a `SessionView` from the `session` seed with `lookup(slot)`, where a slot is
  `(SubjectKey, label, normalized value)` (otherwise `invalid_slot`; a value that is not a `str`: `invalid_value`);
  `assigned_elsewhere(value, slot)` and `is_original(value)` ask whether a value, normalized, is another slot's
  assignment or any slot's source value, `assigned_to_other_value(value, slot)` whether it is the assignment of a
  slot for another subject or normalized source value (a fallback entry always counts), and the view offers no
  listing.
- `SubjectKey` takes a non-empty string (`invalid_subject_key`) and rejects the names the SDK reserves for itself,
  `by-value` and `substitute-fallback` (`reserved_subject_key`). A `substitute-fallback` entry is bookkeeping, not
  an assignment: Substitute writes one for a substitute it used in one record in place of a value's assignment, no
  lookup for a value returns it, it only keeps that substitute from going to another value in a later call, and it
  counts in `session_changes.accepted` and again in `session_changes.fallbacks`.
- `s.size` is the number of assignments the Session holds and `s.label_counts()` the same by label; both leave out
  fallback entries. An empty Session is still truthy, so test `s is None` rather than `s`.
- Operations change the Session only by returning a tuple of `Decision(slot, value, supersedes=False)` values on an
  output of kind `decisions` (`invalid_decision` otherwise). `protect` finds decisions by kind: it accepts every
  output of kind `decisions`, whatever its name, and ignores an output named `decisions` of another kind. It
  accepts them once, when it returns, in target order, from every target whose output is available: the first
  decision fixes a new slot, a different later one is ignored unless it sets `supersedes=True`, and
  `result.session_changes` counts what happened. A cancelled or inconsistent run accepts nothing, and a target with
  no available output contributes no decisions. The graph author is responsible for emitting decisions that
  describe assignments used by the returned text. An operation whose target depends on a decision another target
  emitted must emit the same decision for that target too, as built-in Substitute does. Equal decisions in one run
  are read once. A withheld target whose output is still available keeps its decisions in a direct `g.protect` call.
  Bound Substitute applies a stricter rule at delivery. Only assignments used by released Records
  update the Session, including when an added verifier or dependency withholds another Record.
  A withheld field's edits can still show a proposed replacement. For example, if a sibling fails
  verification, you might see Maya in those edits and later see Maya assigned to someone else.
  Export from `released`. Treat field edits as private diagnostics.
- With stable replacements, check `prepared.summary().diagnostics` before execution.
  `session_decisions_may_be_stale` names a decision producer and a possible different writer at the
  `text` exit on a path without repair. A later operation can overwrite the text. A branch can also
  keep an edit private while its decisions survive. The final writer can then be an earlier operation,
  or `None` when the workflow can release the source text. The warning uses declarations, so equal text
  can trigger it. It does not change acceptance. A later empty decision tuple adds no
  decisions, and earlier emissions remain eligible. Have the final writer or a reporter after it emit the
  surviving decisions. For an opaque producer, move the transform before it if the workflow permits, or run
  without stable replacements.
- A target that needed a repair does not update the Session; its substitutes are decided again on a later call. A
  target that entered a repair round of any `Repair` contributes no decisions, from any step before, inside or after
  the loop; a `Repair` in a `Branch` arm the target did not take does not count. A target withheld without entering a
  round keeps its decisions, in operation order. No built-in mode builds a `Repair`: built-in Replace, Rewrite and
  evaluate use a Session without a graph `Repair`, so they are unaffected.
- `prepare` rejects a stable Session whose workflow has no `decisions` output (`session_without_resolution`) and
  `identity_matching=True` (`session_mode_unsupported`); `protect` rejects a Session of another mode
  (`session_mismatch`) and one that another execution is using (`session_busy`). A `session=` that is not a
  `Session` raises `not_a_session`. Without `session=`, `protect` runs with a fresh Session that retains nothing.
- A Session cannot be pickled; `s.snapshot().to_bytes()` and `Session.restore(SessionSnapshot.from_bytes(data))`
  move it between processes (`snapshot_incompatible` otherwise), and the bytes hold original values in plain text.
- `ProtectionGraph(..., identities=(Identity(target, Span(start, end), subject_key), ...))` declares that mentions inside a
  span of a target are that subject's; operations read a target's declarations from the `identities` seed, and spans
  of different subjects on one target may not overlap (`identity_conflict`). `identities` is not copied: it must be
  a tuple of `Identity` values whose subject is a `SubjectKey` (`invalid_identity`), each span inside its target
  (`identity_out_of_range`).

## Results

**`ProtectionResult`**

| Member | Returns |
|---|---|
| `targets` | The graph's targets, in order |
| `outcomes` | One `TargetOutcome` per target, in target order |
| `outcome(target)` | The target's `TargetOutcome`; a foreign target raises `unknown_reference` |
| `consistent` | `False` when a verifier returned an assessment for another target or none |
| `protected` | `dict[Datum, str]` of released targets to final candidates; the original text when no step outputs `text` |
| `content()` | `((target, final candidate or None), ...)`; `None` when the last step on the target's path that outputs `text` produced nothing for the target, and an earlier candidate is never substituted; a released target with no step that outputs `text` gives its source text; no protection claim |
| `value(target, io=TEXT, producer=None)` | The latest value of `io`, or the value from the step named `producer`; `None` if never produced or when no step is named `producer`. A raw read: an `assessment` read this way may be one that did not count, and without `producer` the latest `text` can differ from the final candidate `producer()` names (for example a branch that does not pass `text` on) |
| `compose(parts)` | Final candidates of `parts` joined in the given order |
| `reconstruct(parts, source)` | Final candidates joined in the order of the positions `source` maps them to |
| `assemble_regions(source, regions)` | `source` with each `(start, end, target)` range replaced by that target's final candidate |
| `ledger(iterations=False)` | `((target, operation, status), ...)` for every target and step, with the step's `Repair` iteration as a fourth item when `iterations=True`; `skipped` for an arm its branch did not select |
| `producer(target, io=TEXT)` | The name of the step whose `io` output the target ends with, following its selected arms; `None` for a seed value or an unselected path |
| `iterations(target)` | `dict` of each `Repair` the target entered to the last iteration it reached (0: evaluated once); a `Repair` on an arm it did not take is left out |
| `exhausted(target)` | The `Repair` names whose every allowed repair the target used; a path fact, never a reason |
| `selections(target)` | `dict` of each branch selector's name to the arm key it chose for the target |
| `attempts` | One `Attempt` per target for each step call that happened; a phase-scoped call records one per target it received |
| `retrievals` | One `Retrieval` per context source |
| `summary()` | `InspectionSummary` |
| `session_changes` | What the run's decisions did to its Session (see [Session](#session)) |

The read methods (`content`, `value`, `compose`, `reconstruct`, `assemble_regions`, `ledger`) read the saved
result and never run a callback again. `assemble_regions` keeps the text outside the listed ranges, and ranges
always refer to positions in the original `source`, whatever the replacement lengths. A listed target without an
available candidate is refused (`unavailable_input`); it is never filled with source text.

**`TargetOutcome`**: `terminal` (`success`, `failed`, `cancelled`, `blocked`); `qualification` (`met`, `not_met`,
`not_assessed`); `available` (has a final candidate, or is released with its source text as final); `protected`; `reasons`; `reason` (last code or `""`);
`withheld_by`; `advisories`; `error` (never rendered).

**`Reason(code, check="", verifier="", cause="")`**: `check` and `verifier` name the check a code concerns; `cause`
is the verifier's stated reason for `failed` and `could_not_assess`, and empty otherwise. The codes:

| Code | Cause |
|---|---|
| `failed` | A required check returned `False`. |
| `could_not_assess` | A required check returned `None`. |
| `missing` | A required check has no assessment from a verifier of the final candidate for this target. |
| `stale_assessment` | A required check's assessment was not made by the `assess` the call that returned it received (kept from an earlier run, made by another verifier or for another check, or built directly). |
| `raised` | A step raised, or a phase-scoped step returned an exception for this target. |
| `missing_output` | A phase-scoped step returned `None` for this target. |
| `no_eligible_path` | A branch selector returned a value that names none of its arms (or is not a string). |
| `invalid_output` | A step returned a value of the wrong kind or output names, or a detector returned an entry that is not a `Mention`. |
| `mention_not_on_target`, `mention_out_of_range`, `mention_slice_mismatch`, `mention_unlabelled`, `overlapping_output_ownership` | Mentions a step returned broke a mention rule. |
| `over_limit` | Mentions returned in one call passed `Limits.max_mentions`. |
| `unspanned_value` | Replace with a custom detector: a value the detector reported occurs in the text outside every kept span. |
| `dropped_output` | A custom detector's result neither answered nor failed this input record. |
| `unplaced_output` | A custom runner's `run()` returned no row that can be placed for this input record (no id, an unknown id or a repeated id). |
| `disposition_unavailable`, `rewrite_unavailable`, `repair_unavailable` | Rewrite: the record is kept without text because that step had no usable model response after its retries. |
| `binding_failed` | A context source this target reads did not return usable items. |
| `cancelled` | The run was cancelled before this target finished. |
| `blocked` | The target did not finish and no step of it failed, for example because it was never dispatched. |
| `inconsistent_invocation` | A verifier in the run returned an assessment naming another target or none. |
| `withheld` | The target is `met`, but a dependency, a member of its output group or a member of its record was withheld. |
| `annotation` | The target is `met`, but the workflow is an annotation workflow, which never releases. |

[Find out why a target was withheld](guide-read-outcomes.md#the-fields-of-a-targetoutcome) shows them in a program.

**`Advisory(check, verifier, status, cause="")`**: `status` is `passed`, `failed` or `could_not_assess`; `cause`
is the assessment's `reason` for `failed` and `could_not_assess`, or `stale_assessment` for a stale assessment.
Results of `Anonymizer.evaluate()` also use the statuses `scored` and `not_applicable` for their judges; see [Evaluation](../evaluation.md#outcomes-after-evaluate).

**`InspectionSummary`**: `operations`, `targets`, `planned_requests`, `terminals`, `qualifications`, `reasons`,
`observed`, `protected`, `consistent`, `budget`, `iterations` (targets per `"<repair>=<iteration reached>"`),
`exhausted` (targets per `Repair` that used every repair), `diagnostics` (a tuple of `InspectionDiagnostic`);
`render() -> str`. Before a run only `operations`, `targets`, `planned_requests` and any `diagnostics` are set.
Each diagnostic gives its `code`, `producer`, `writer` and `exit`.
`reasons` counts each target's `reason`, the code of its last `Reason`; the summary holds no text content. In
`observed`, `requests` is the sum of the requests steps reported: exact when every step that could make requests
reported (a step that declares no requests counts as reported), a lower bound when only some did, and unknown when
none did. `total` adds the context retrievals (`binding`) to that sum with the same exactness. Reported counts are
used as reported, whatever the step declared. `budget` compares the observed requests with the planned count:
`exceeded` when the requests reported so far already pass a known plan, `within` when every step that could make
requests reported and their sum stays within it, and `unknown` otherwise.

The rows of `observed`, in the order `render()` prints them:

| Row | Counts | Reads |
|---|---|---|
| `binding` | Context sources retrieved | Always exact |
| `correction` | Corrections the SDK made to a step's output | `exact 0` when every step that ran declares no requests, else `unknown` |
| `retry` | Calls the SDK repeated | `exact 0` when every step that ran declares no requests, else `unknown` |
| `total` | `binding` plus `requests` | As exact as `requests` |
| `requests` | The external requests steps reported | Exact, a lower bound, or unknown, as above |

The SDK itself never corrects an output or repeats a call, so `correction` and `retry` never count anything. A
repair or retry your own function makes inside one call is part of that call: it is invisible to these rows and
counts only through the requests the step reports. The two rows read `unknown`, not `exact 0`, once a step that can
make requests has run, because such a step may retry internally.

### Returned values

Read these fields on SDK results. Import `Attempt` and `ContextItem` from `anonymizer.graph` for annotations.

| Value | Where | Fields |
|---|---|---|
| Context item | Elements of the `context` input | `source` (source name, `"datum"` or `"view"`), `index`, `text` (a value of kind `kind`), `kind` |
| Retrieval | `ProtectionResult.retrievals` | `source`, `status` (`ok`, `failed`, `overflow`, `over_byte_ceiling`, `invalid_item`, `not_started`), `declared_max_items`, `observed_items`, `observed_bytes` |
| Attempt | `ProtectionResult.attempts`, `BoundResult.attempts` | `target`, `operation`, `status` (`succeeded` or `failed`; the type also names `running`, `blocked` and `cancelled`, which a finished result does not contain), `reason`, `ref` (a random identifier for the entry), `iteration` (the `Repair` iteration, 0 outside one) |
| Count | `planned_requests`, `observed` | `value` (`int` or `None`), `bound` (`exact`, `upper`, `lower`, `unknown`); prints as `exact 3` or `unknown` |

## Built-in workflows

Use `sdk.stock(plan)` on a bound Replace or Rewrite plan to get a `StockWorkflow`.
This requires the built-in runner and a protection plan for bound fields. It excludes traces,
detection alone, assessment and Annotate.
See [the executable verifier example](guide-verify-and-require-checks.md#require-an-extra-check-on-a-built-in-workflow).

- `workflow.verify(operation)` returns a new workflow requiring all of the supplied verifier's
  checks in addition to the built-in requirements. Use a target-scoped `Operation.verifier`
  with a fresh operation name, one or more fresh check names and `subject=(g.TEXT,)`.
  Include `g.TEXT` in its inputs. Optional inputs are `g.SOURCE`, `g.TARGET` and `g.MENTIONS`.
  The SDK supplies the assessor. The verifier checks the final candidate after any repairs.
- `workflow.depend(*dependencies)` returns a new workflow with additional release dependencies.
  Create each `Dependency(dependent, on)` from the original bound input's `datum(row_id, name)` values.
- `workflow.inspect(session=None, observation=None)` returns a `StockInspection` with `name`, `steps`, `requires`,
  `release`, `limits`, `dependencies`, `records`, `session_mode` and a planned request count
  (`planned`). Each `StockStep` describes a step's `name`, `inputs`, `outputs`, `checks`,
  `subject`, `scope` and `requests`. Use `after` for ordering, `sources` for input producers
  (`None` means a seed) and `covers_final` to identify verifiers of the final candidate.
- `sdk.execute(workflow)` returns the bound result. Pass `session=` to both inspection and
  execution for a Session plan. Both accept a compatible `observation=` for Replace.
  Read `released` for export and `field(row_id, name)` for diagnostics.

For Replace, pass the same observation to both calls. Inspection checks the source fields,
detection policy and detector choice, including custom callback identity. Execution also checks
the consuming client. A true `reuses_observation` means the detect step will place existing
evidence. The declared request count can still be unknown.

For bound Substitute, `inspection.require_bound` reports whether the workflow requires
a subject for every detected mention. The flag describes the policy. Read the field
associations after execution to check which identities resolved.

With `require_bound=True`, an unresolved field reports its own reason, such as
`identity_required` or `ambiguous`. Other fields skipped
because they share its Record report `withheld`. Their `outcome.withheld_by` lists the
blocking fields in Record order. The log counts one `identity-resolution` failure per
blocking field, even when several mentions lack a subject in that field. The graph
attempt still reports `missing_output` because no map was produced. Use the field
reason and blocking references to decide which identities need review.

After execution, read `result.attempts` for each graph dispatch. Match its `target` to
`data.datum(row_id, name)`. For the reverse lookup, `data.sources[attempt.target]`
returns the original `FieldSource` with its typed `row_id` and field `name`.
Use the same mapping for each datum in `outcome.withheld_by` to locate a blocking
field, which can belong to a different row. A dispatch can reuse evidence or share a batch, so count provider
requests at the provider boundary. A verifier can run successfully and deny release.
Read the field checks for the verdict and `released` for exportable text. A denial reports
`failed`. A verifier exception reports `raised` with its type, such as `TimeoutError`, as the cause.

## In the `Anonymizer` class

`run()` and `preview()` results of the `Anonymizer` class carry one `TargetOutcome` per output row:
`result.outcome(row)`. What `not_met` and the advisories mean there depends on the mode: see
[Replace](../replace.md#reading-each-rows-outcome), [Rewrite](../rewrite.md#reading-each-rows-outcome), and, for the
judges that `evaluate()` appends, [Evaluation](../evaluation.md#outcomes-after-evaluate).
In Replace and Rewrite modes, detection runs as the first phase-scoped step of the same call that replaces or
rewrites.
Anonymizer's own detection step may also put an internal refusal entry in place of a target's mentions, which
fails that target with the refusal's reason (`unspanned_value`); it is not part of the public API.

## Rejection codes

`GraphRejection` is a `ValueError` with `code` and `detail`. For `datum_not_text` and `names_not_tuple` it is also a
`TypeError`. Catch `GraphRejection` and read `code`.

**When building values**

| Code | Raised by | Cause |
|---|---|---|
| `datum_not_text` | `GraphScope.datum` | Text is not a `str`. |
| `invalid_record` | `GraphScope.record`, `ProtectionGraph` | Members are not a tuple of datums, or `records` is not a tuple of `Record`. |
| `empty_record` | `GraphScope.record`, `ProtectionGraph` | A record has no members. |
| `invalid_request_count` | `Requests` | Count is negative or not an integer. |
| `names_not_tuple` | `Operation`, `Workflow`, `prepare` | `checks`, `subject`, `requires` or `capabilities` given as a string. |
| `io_not_handle` | Operation declarations and reads | Supply typed input or output handles. |
| `duplicate_io` | Operation declarations | Each tuple must have distinct names. |
| `kind_conflict` | `register_kind` | The name already has a different definition. |
| `invalid_kind` | `register_kind` | Provide a nonempty name, a runtime type and callable hooks. |
| `invalid_scope` | `Operation` | Use `target` or `phase_scoped`. |
| `invalid_stock_dependency` | `StockWorkflow.depend` | Supply one `Dependency` per argument. |
| `invalid_stock_verifier` | `StockWorkflow` | An added verifier has an unsupported shape or reuses an operation or check name. |
| `signature_mismatch` | `Operation` | A declared keyword or required parameter cannot bind, or a resolved input annotation rejects its runtime class. Grouped inputs receive tuples. |
| `not_callable` | Detail of `signature_mismatch` | Supply a callable operation. |
| `input_not_a_parameter`, `parameter_not_an_input` | Details of `signature_mismatch` | An input has no matching keyword or a required parameter has no input. |
| `phase_param_not_tuple`, `input_type_mismatch` | Details of `signature_mismatch` | A grouped input cannot receive a tuple or an input cannot receive its declared value class. |
| `verifier_io` | `Operation` | An `assessment` output alongside other outputs or under another name, an output named `assessment` of another kind, a verifier without `assess` among its inputs, or another operation with an `assess` input. |
| `seed_output_reserved` | `Operation` | An output named `session`, `identities`, `record` or `assess`. |
| `invalid_subject_key`, `reserved_subject_key` | `SubjectKey` | An empty key, or `by-value` or `substitute-fallback`. |
| `invalid_slot`, `invalid_value` | `SessionView` | A slot that is not `(SubjectKey, str, str)`, or a value that is not a `str`. |
| `invalid_slot`, `invalid_decision` | `Decision` | A slot that is not `(SubjectKey, str, str)`; a value that is not a `str`, or `supersedes` that is not a `bool`. |
| `session_mode_invalid` | `Session` | An invalid mode. |
| `snapshot_incompatible` | `Session.restore`, `SessionSnapshot.from_bytes` | Not a snapshot, or bytes this version cannot read. |

**When building the graph** (`ProtectionGraph`)

| Code | Cause |
|---|---|
| `datum_text_conflict` | A declared datum carries different text from the one its scope issued. Create a new datum for changed text. |
| `duplicate_target` | A datum listed twice as a target. |
| `foreign_datum` | A datum or record member from another scope. `detail` says where. |
| `unknown_reference` | A relation names a datum that is not a target. Also raised by `outcome` for any datum that is not a target, and by `record_of` for a datum of this scope that is not a target (another scope's datum: `foreign_datum`). |
| `view_out_of_range` | A context view outside its datum. |
| `duplicate_context_source` | Two different sources with one name. |
| `mention_not_on_target` | A declared mention on a context datum. |
| `mention_out_of_range`, `mention_slice_mismatch`, `mention_unlabelled`, `overlapping_output_ownership` | A declared mention breaks a mention rule. Declared mentions must be `Mention` values. |
| `dependency_cycle` | Dependencies form a cycle. |
| `group_overlap` | A target in two output groups. |
| `foreign_record` | A record from another scope. |
| `record_overlap` | A target in two records, or twice in one. |
| `invalid_identity` | `identities` is not a tuple of `Identity` values whose subject is a `SubjectKey`. |
| `identity_out_of_range` | An identity span outside its target. |
| `identity_conflict` | Spans of different subjects overlap on one target. |

**At `prepare`** (limit and capability codes are checked again by `protect`)

| Code | Cause |
|---|---|
| `annotation_in_protected` | A protected workflow contains an annotation workflow. |
| `duplicate_operation_name` | Two steps share a flattened name. `detail` names it. |
| `over_limit` | A count limit is passed. `detail` names the field. |
| `over_byte_ceiling` | A byte ceiling is passed by targets or static context. |
| `unsupported_context_kind` | Mixed context kinds, or a source kind with no byte measure under a byte ceiling. |
| `unknown_kind` | An input, output or source names a kind never registered. |
| `capability_not_admitted` | The workflow is empty, or a step is not in `capabilities`. |
| `hard_budget_without_visibility` | `request_budget` given but the plan is unknown. |
| `over_request_budget` | The plan is above `request_budget`. |
| `unbound_input` | An input has no earlier output or seed of its name. |
| `io_kind_conflict` | Two declarations use the same name for different kinds, including seeds, unused outputs and skipped arms. |
| `input_kind_mismatch` | Internal binding validation found a mismatch between a producer and consumer. |
| `verifier_subject_invalid` | A verifier with `checks` but no `subject`; a subject name that is not an input or traces to no text; or `subject` on a non-verifier. |
| `required_check_not_final` | A required check with no verifier of the final candidate on some path. `detail` names it. |
| `invalid_repair` | A `Repair` with a bad `max_iterations`, `body`, `evaluate`, `decide` or `findings`. |
| `invalid_branch` | A `Branch` with no arms, an arm that is not a `Workflow`, an empty, repeated or `/`-containing arm key, or a selector without outputs `(ARM,)`. |
| `branch_output_unbound` | A name in `Branch.outputs` that some arm leaves unbound. |
| `not_a_session` | `session=` is not a `Session` (also at `protect`). |
| `session_without_resolution` | A stable Session with no `decisions` output in the workflow. |
| `invalid_partial_release` | `partial_release` is not a bool. |
| `session_mode_unsupported` | A Session with `identity_matching=True`. |
| `session_mismatch` | At `protect`: a Session of another mode than the one prepared. |
| `session_busy` | At `protect` or `snapshot`: another execution is using the Session. At `Anonymizer.run` or `preview`: another call on the same Session is in progress. |

**At `protect`**

| Code | Cause |
|---|---|
| `not_prepared` | The argument is not an unaltered value returned by `prepare`. |

**When joining results**

| Code | Raised by | Cause |
|---|---|---|
| `unavailable_input` | `compose`, `reconstruct`, `assemble_regions` | A listed target did not succeed or has no final candidate. `detail` is its reason. |
| `not_in_source` | `reconstruct` | A part missing from `source`. |
| `conflicting_position` | `reconstruct` | Two parts at one position. |
| `missing_source_part` | `reconstruct` | A position in `source` with no part. |
| `region_out_of_bounds` | `assemble_regions` | A range outside `source`, or a bound that is not an integer (`bool` included). |
| `overlapping_region` | `assemble_regions` | Two ranges overlap, or an empty range lies strictly inside another. Empty ranges at one point apply in the order given. |
