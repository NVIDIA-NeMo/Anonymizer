<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Bound workflows

To export a ticket only when both its subject and body pass your checks, bind the two fields together.
Anonymizer makes one release decision per ticket. You can still inspect each field by its
original row ID, even when a detector drops a field or returns results out of order.

**Choose where working files go before processing real data.** The SDK and CLI can leave original values
in Parquet files under `.anonymizer-artifacts` in the working directory, even with telemetry off.
Use `artifact_path` in Python or `--artifact-path` on the CLI to select a directory with the same
access and retention controls as the input. Check who can read it and whether it is shared, synced
or backed up. Remove working files when you no longer need them. If you supply a DataDesigner
instance, configure storage on that instance.

These examples use a configured `Anonymizer` instance named `sdk`. Stock detection and generation can send
selected text to your configured providers. Use synthetic inputs first and choose the labels, models and
release policy for your data before using real records. The narrow name policy below leaves other identifiers
in place. Bound protection supports Redact, Hash, Substitute and Rewrite. Use an observation to inspect and reuse
detections, or run an assessment to apply a check without protecting the text.

The code below shares its setup across sections. For individual functions showing both the task and
composition forms, see `examples/graph_sdk/bound_workflows.py` in the source checkout.
For typed callbacks and graph declarations, see `examples/graph_sdk/typed_workflows.py`.

## Choose a workflow

| Input and task | Supported combinations | What to read |
| --- | --- | --- |
| Bound fields or chunks, detection only | Configured detection workflow or `detector=` callback | `Observation` for inspection and compatible reuse |
| Bound assessment | Fresh detection or `observation=`, then a check. Takes no Session. | Each field's `assessment` and `coverage`. Nothing is released. |
| Bound Redact, Hash or Substitute | Fresh detection or `observation=`. Only Substitute accepts `proposer=` or identity resolution. | `released` for complete Records |
| Bound Rewrite | Fresh detection, optionally with a detector callback. Both staged and combined workflows accept a local evaluator and repair function. A stable Session is unsupported. | `released` for complete Records and `field(...).rounds` for private review |
| Selected trace leaves | Configured detection workflow, then Substitute or Redact. Redact takes no Session here. Compatible observations can be reused. | `traces` for reconstructed results |
| Direct file or text records | Use `run` or `preview`. Bind the fields first for detection reuse, assessment or per-field callbacks. | Table results and failures |

Use `sdk.stock(plan)` to add required checks or release dependencies to a bound protection plan.
This requires the built-in runner. You can still supply the callbacks above.
Custom runner interfaces may change in a later release. A custom runner that
overrides execution cannot supply the same release guarantees. Trace plans accept no per-field
callbacks. Annotate belongs on the table path and can retain original identifiers.

## Protect a ticket

Pass a sequence of dictionaries or a DataFrame. Give each row a unique integer or nonblank string ID.
Set `id_column` if the key has another name. Only the selected fields enter the transformation.
Each row is one **Record** by default. Repeated values in its fields share a Substitute assignment,
and both fields share a release decision.

```python
import anonymizer as a

tickets = [
    {"id": "t", "subject": "Alice", "body": "Alice called Alice at a@example.test."},
    {"id": "u", "subject": "Bob", "body": "OK"},
]
data = a.bind(tickets, fields=["subject", "body"])
names = a.Detect(entity_labels=["first_name"], builtin_regexes=False)
config = a.AnonymizerConfig(detect=names, replace=a.Substitute())
preview = sdk.preview(config=config, data=data, num_records=1)
```

Preview validates the input and selects whole Records. Inspect the preview before running the full batch.
For a single task, pass the config to `run`.

```python
result = sdk.run(config=config, data=data)
```

Alternatively, compose the same steps. Declaring a plan makes no model calls. Choose one form for the
full run. Executing both runs the work twice and can produce different model answers.

```python
plan = data.detect(names).replace(a.Substitute())
result = sdk.execute(plan)
```

Export from `released`. If the body fails, even a successful subject stays out of that mapping.
A different ticket can still be released. Row IDs are unchanged, so choose opaque keys suitable for the destination.

```python
export_rows = result.released
body = result.field("t", "body")
if "t" not in export_rows:
    for field in ("subject", "body"):
        item = result.field("t", field)
        print(field, item.reason, [(c.check, c.status) for c in item.checks])
```

Use `body.coverage` to distinguish a complete read with no findings from missing evidence.
Inspect `body.mentions`, `body.origins(mention)`, `body.candidate` and `body.outcome` in a trusted environment.
A candidate may exist even when the Record is withheld. Use `body.associations` for identity decisions,
`body.edits` for replacement changes and `body.rounds` for Rewrite history. Keep inspection data out of exports and logs.
Unselected columns remain outside the transformation. Adding them back can expose identifiers.

### Require a check on every final field

Release means the required checks passed for the Record. A complete detector read can miss
every occurrence of a name. Without independent reference evidence, detection recall is unknown.
A successful edit tells you what changed at that site. It cannot tell you what remains elsewhere.

From the source checkout, add a required verifier to the composed ticket plan above.
For ticket t, reject Alice or the email address anywhere in either final field. For ticket u,
reject Bob. The check runs even on fields with no detections.

```python
from examples.graph_sdk.bound_workflows import exclude_declared_values

policy = exclude_declared_values(data, {"t": ("Alice", "a@example.test"), "u": ("Bob",)})
checked = sdk.stock(plan).verify(policy)
assert "declared_values_absent" in checked.inspect().requires
result = sdk.execute(checked)
export_rows = result.released
```

A missing policy withholds the ticket. An empty tuple explicitly declares no forbidden values.
This example matches case-insensitive substrings, so it can flag longer words and miss
reformatted addresses. Add another required verifier with `checked.verify(...)` for an
independent assessment. Field edits on withheld tickets can show provisional replacements
that the Session never commits. Never use them as an identity map.

### Preserve external row IDs

`bind` accepts built-in integers and strings containing at least one non-whitespace character.
It preserves surrounding spaces and distinguishes `7` from `"7"`. Missing keys, nulls, booleans,
floats, `""` and `" "` fail validation. Row IDs must be unique across the binding. Group and
order keys follow the same type and nonblank rules. Within a group, order keys must be unique
and all of one type.

Decide what a blank ID means **before** binding. If it means missing or invalid, reject the
input or quarantine it according to your policy. If your source defines blank strings as valid,
distinct opaque IDs, give **every** row a fresh internal key. Validate external IDs first so
renumbering cannot hide duplicates. This standalone example accepts blank strings only by
explicit choice. Set `NEMO_TELEMETRY_ENABLED=false` before starting Python. The local rule
covers email addresses only.

```python
import anonymizer as a


def bind_notes(rows, *, allow_blank_ids=False):
    original = {}
    seen = set()
    notes = []
    for key, row in enumerate(rows):
        value = row.get("id")
        if type(value) not in (int, str) or (type(value) is str and not allow_blank_ids and not value.strip()):
            raise ValueError("Invalid external ID")
        if value in seen:
            raise ValueError("Duplicate external ID")
        seen.add(value)
        original[key] = value
        notes.append({"id": key, "note": row["note"]})
    return a.bind(notes, fields=["note"]), original


def review_rows(result, original):
    return [{"id": original[key], "note": fields["note"]} for key, fields in result.released.items()]


rows = [{"id": key, "note": "help@example.test"} for key in (7, "7", "", " ")]
notes, original = bind_notes(rows, allow_blank_ids=True)
local = a.Anonymizer(data_designer_run_config=a.RunConfig(otel_metrics_port=None))
email = a.BuiltinRegex(label="email", validate_matches_with_llm=False, detect_additional_matches=False)
policy = a.Detect(entity_labels=["email"], regex_rules=[email])
masked = local.execute(notes.detect(policy).replace(a.Redact()))
review = review_rows(masked, original)
assert {row["id"] for row in review} == {7, "7", "", " "}
assert all(row["note"] == "[REDACTED_EMAIL]" for row in review)
```

Use the same private map for this binding's diagnostics and review. Join by internal key
even if a row is withheld. Keep IDs as typed values in rows.
JSON object keys would turn both forms of `7` into strings. Never strip or stringify opaque IDs.
Review whether the original IDs may leave the system. These temporary keys apply to this batch
only and carry no subject identity.

## Redact a name or hash an email

Choose the field and label together. The first function masks detected first names in biographies.
The second hashes detected email addresses in contact text. Pass the secret key from your credential store.
Reusing the key and settings allows matches across outputs.

```python
def redact_bios(sdk, rows):
    bios = a.bind(rows, fields=["bio"])
    return sdk.execute(bios.detect(names).replace(a.Redact())).released


def hash_contacts(sdk, rows, key):
    contacts = a.bind(rows, fields=["contact"])
    emails = a.Detect(entity_labels=["email"], builtin_regexes=False)
    return sdk.execute(contacts.detect(emails).replace(a.Hash(key=key))).released
```

## Control Substitute across calls

For consistency across calls, use a stable Session. This makes the outputs linkable. Reuse it only
within the intended scope. A preview with the same Session can change it too.

```python
from anonymizer import graph as g

history = g.Session(stable_replacements=True)
stable = a.Substitute(consistency="session")
first = sdk.execute(data.detect(names).replace(stable), session=history)
saved = history.snapshot().to_bytes()
restored = g.Session.restore(g.SessionSnapshot.from_bytes(saved))
```

Keep snapshot bytes private. They contain original values. Pass `session=restored` to continue later.
The Session retains assignments used by released Records. Each new call checks whether a held assignment
is still eligible. A collision can require a different local value.

Suppose the proposer offers Maya for Alice. One Record says “Alice met Maya” with Maya
left in the text. Another says “Alice left”. If the proposal passes the other checks,
the first Record uses a local mask and the second can use Maya, in either input order.
Only delivery of the second Record establishes Maya as the primary assignment.
If only the first is delivered, a later call can ask for Alice again. When no Record
can use the proposal, the usual pool and placeholder rules apply.

### Continue on a new batch

From a source checkout with Anonymizer installed, run this example with a local detector and
proposer, the built-in Substitute workflow and a verifier that rejects an order prefix.
The example needs no model endpoint. Protection through `execute()` can still send telemetry,
so this command opts out before starting Python.

```bash
NEMO_TELEMETRY_ENABLED=false python examples/graph_sdk/restore_workflows.py
```

The first batch proposes names for Ava and Leo. Leo's note also contains `OR-19`, so the verifier
withholds it. Only Ava's assignment reaches the snapshot. After restore, a new note mentions both
names. The SDK checks Ava's assignment again and requests a fresh proposal only for Leo.
The example prints these counts in addition to the SDK's logs.

```text
Released in batch one 1
Assignments saved 1
Released in batch two 1
Assignments reused 1
Assignments added 1
```

Each batch shares its observation between assessment and protection. A new binding needs fresh
detection, even for identical text. A snapshot carries Session state only. Recreate the detection
policy, callbacks and checks for each batch. Restoring a snapshot produces an independent Session.
Limit access to the bytes, which contain original values and can link people across batches.
Incompatible snapshots raise `g.GraphRejection` with code `snapshot_incompatible`.
Restore snapshots only from trusted private storage. Structural checks cannot establish a snapshot's
origin or detect every change that leaves its contents valid.

The example recognizes just two names. Complete detection coverage means the detector answered.
It can still miss identifiers. Review your detection policy and required checks before export.

### Supply known identities

The same spelling can refer to different people. Use a source field and half-open character offsets to
declare who each occurrence names. In this example the two names in the body refer to different people.

```python
one = a.bind(tickets[:1], fields=["subject", "body"])
subject = one.datum("t", "subject")
source = one.datum("t", "body")
links = (
    g.Identity(subject, g.Span(0, 5), g.SubjectKey("caller")),
    g.Identity(source, g.Span(0, 5), g.SubjectKey("caller")),
    g.Identity(source, g.Span(13, 18), g.SubjectKey("recipient")),
)
analysis = one.detect(names).resolve(declarations=links)
linked = sdk.execute(analysis.replace(stable), session=g.Session(stable_replacements=True))
```

Build links from this binding's source handles. Use `one.record("t", "body")` to inspect Record membership.
A later binding with the same row ID has its own handles. Use `resolve(accepted=links)` for associations
already accepted by an external resolver. For a directory lookup, include a customer ID column,
bind with `about="customer"` and pass a mapping such as `directory={42: {"email": "a@example.test"}}`
to `resolve`. Use either a directory or explicit links. A ticket owner need not be the person mentioned.
An ambiguous match or one that points to a different owner withholds the Record. Native cross-record identity inference is unsupported.

Directory keys and `about` values accept nonblank strings and integers. Integers become decimal
strings, so `42`, `"42"` and `g.SubjectKey("42")` identify the same subject, including after a
Session restore. The string `"042"` identifies a different subject. A directory containing both
`42` and `"42"` is invalid, as are Boolean, floating-point and empty keys. Row IDs keep their type,
so the rows with IDs `42` and `"42"` remain distinct.

### Require an identity for each detected mention

Suppose two people called Nadia each open a ticket. In the next export their
tickets appear in reverse order. Linking only the first row of each batch now
identifies a different person. The remaining name can reuse a value-based
replacement from another account. Both outputs can pass a text verifier.

For bound Substitute workflows, require an identity before accepting assignments.
Use the same links as above to build the plan.

```python
strict = one.detect(names).resolve(declarations=links, require_bound=True)
session = g.Session(stable_replacements=True)
result = sdk.execute(strict.replace(stable), session=session)
```

The option stays active if you call `resolve` again on this plan. It applies
to **every detected mention** in the selected fields, including
labels other than names. Without the option, unbound mentions remain eligible for
value-based substitution. With it, a missing link withholds the affected Record.
Inspect the field's `associations` and look for `identity_required`. Other independent
Records can still release and commit their own assignments.

Run the local example to compare partial and complete declarations across a restore.

```bash
NEMO_TELEMETRY_ENABLED=false python examples/graph_sdk/account_links.py
```

With only the first ticket linked, the example releases a and then c. Neither
account has a released pair across exports. With complete links, a matches d and
b matches c. The restored Session needs no new proposals for the second batch.
Keep snapshots private. They can link people across exports.

A bound identity can still be wrong. Verify the subject against a trusted source.
Use the verified account key for joins. A replacement can be a placeholder or
change when a previous alias conflicts with a new source.
The option cannot recover missed detections.

### Choose an extension point

With `import anonymizer as a`, annotate a bound detection plan as `a.DetectionPlan[a.BoundInput]`
and a protection or assessment plan as `a.Plan[a.BoundInput]`. Declaring a plan runs no callbacks.

| Task | Callback | Input and return value |
| --- | --- | --- |
| Find mentions | `a.Detector` | Read one `a.DetectorInput` and return a sequence of `a.DetectedSpan` values. An empty sequence means nothing was found. Strings, binary data, mappings, sets and iterators raise `InvalidDetectorResultError`. |
| Propose substitutes | `a.Proposer` | Read one `a.Proposal` and map each entry's alias to a string. |
| Inspect detection | `a.Check` | Read an `a.AssessmentInput` and return a report. Assessment releases nothing. |
| Evaluate a rewrite | `a.RewriteEvaluator` | Return a finding issued by the current `a.RewriteReview`. |
| Repair a rewrite | `a.RewriteRepair` | Receive candidate text, its finding and the remaining attempts. Return revised text. |

To require another condition on the final candidate, [add a verifier to the built-in workflow](graph-sdk/guide-verify-and-require-checks.md#require-an-extra-check-on-a-built-in-workflow).
A verifier can withhold a result. Use a Rewrite evaluator to request a change during repair.

### Replace just the detector or proposer

A detector returns exact source ranges and their text. Include each occurrence, since a missed
repeat can fail a Replace field with `unspanned_value`. A missed case variant can survive release.
See [the two outcomes side by side](../troubleshooting.md#a-name-survives-redact-despite-a-passed-check).
A proposer answers by request alias.
These toy callbacks recognize only Alice and propose a single name. Use them only on the
one-name fixture below. You can supply either callback alone to keep the other built-in step.

```python
import re


def detect_alice(field: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
    return tuple(
        a.DetectedSpan(m.start(), m.end(), "first_name", m.group())
        for m in re.finditer(r"\bAlice\b", field.text)
    )


def propose_maya(request: a.Proposal) -> dict[str, str]:
    return {entry.alias: "Maya" for entry in request.entries}


one = a.bind(tickets[:1], fields=["subject", "body"])
custom = one.detect(names, detector=detect_alice).replace(a.Substitute(), proposer=propose_maya)
example = sdk.execute(custom)
```

The proposer sees only unresolved entries. Each `a.ProposalEntry` has a value, labels and
`spans` for the occurrences in this request. Even for an excerpt, the half-open character
ranges refer to the original field. Other occurrences can share the answer without appearing
in these ranges. Fully covered eligible assignments skip generation.
Custom answers still undergo collision and edit checks. These checks allow some values, including
a single-word first name that also appears in another Record. Keep aliases local to each request.

### Supply alternatives when proposals collide

Use `fallback_pool` with `consistency="session"` to give the SDK an ordered list of synthetic
alternatives for each exact label. The normal proposer still runs for fresh assignments. If a
proposal fails a collision check, the SDK tries alternatives locally before creating a placeholder.
For an assignment covering several labels in the call, only candidates listed under every label
qualify. The SDK tries them in the first label's order without making another proposal request.

This standalone example uses local callbacks on three synthetic first names. The proposer deliberately
offers Maya for every person. Only one other name is available.

```python
import anonymizer as a
from anonymizer import graph as g

client = a.Anonymizer()
people = a.bind(
    [{"id": 1, "name": "Alice"}, {"id": 2, "name": "Bob"}, {"id": 3, "name": "Carol"}],
    fields=["name"],
)
names = a.Detect(entity_labels=["first_name"], builtin_regexes=False)
strategy = a.Substitute(consistency="session", fallback_pool={"first_name": ("Lena",)})
proposal_sizes: list[int] = []


def read_name(field: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
    return (a.DetectedSpan(0, len(field.text), "first_name", field.text),)


def repeat_name(request: a.Proposal) -> dict[str, str]:
    proposal_sizes.append(len(request.entries))
    return {entry.alias: "Maya" for entry in request.entries}


plan = people.detect(names, detector=read_name).replace(strategy, proposer=repeat_name)
history = g.Session(stable_replacements=True)
first = client.execute(plan, session=history)
assert first.released[1]["name"] == "Maya"
assert first.released[2]["name"] == "Lena"
assert first.field(2, "name").substitutions[0].basis == "pool"
assert first.field(3, "name").substitutions[0].basis == "placeholder"
assert sum(proposal_sizes) == 3

saved = history.snapshot().to_bytes()
restored = g.Session.restore(g.SessionSnapshot.from_bytes(saved))
proposal_sizes.clear()
again = client.execute(plan, session=restored)
assert again.released == first.released
assert not proposal_sizes
```

Maya is taken when the SDK processes Bob, so Bob gets Lena. Carol gets a placeholder because both
names are taken. Other checks still apply, including checks for identifiers formed across adjacent
edits. If a proposal stays missing after retry, the SDK withholds the Record even when an alternative
is available.

Inspect `field.substitutions` on available, verified Substitute outputs. Each entry links a
`mention` to the choice made **in this call**. Check `basis` to see how the SDK chose the value.

| Basis | Meaning |
| --- | --- |
| `proposal` or `pool` | A fresh proposal or a supplied alternative |
| `held` or `by_value` | A Session assignment reused by identity or by value |
| `fallback` or `pool_fallback` | A local proposal or pool alternative for a conflicting assignment |
| `placeholder` | A placeholder created in this call |

The entry's `scope` distinguishes a primary Session assignment (`primary`) from a local exception
(`local`) or a mask needed because adjacent text forms an identifier (`composed`). Record mode uses
`record`. Even a primary choice can belong to a withheld Record. Only released uses update the Session.
Export only from `released`.

The restored Session reuses all three assignments here, including the placeholder. Detection still
runs. Reuse does not tell you how an assignment was originally chosen. The `placeholder_in_text`
advisory can pass for a reused placeholder or a proposal that looks like one. Review the actual edits.

Choose distinct synthetic values that fit the label. Exclude known source names from both the
proposer and the pool. An ordinary proposal can match another Record's first name, and future
inputs can introduce new conflicts. Supply identity links to distinguish people who share a name.
Keep snapshots private. Pool values can appear in saved configuration and outputs, so exclude real
identifiers and secrets.

## Choose a long-text input shape

| Input | Binding | What gets released |
| --- | --- | --- |
| A single book | One row containing the full source | One complete text with offsets in the original book |
| Ordered parts | A row per part, grouped by book | All rows for an eligible book, each with its own ID and local offsets |

```python
def protect_book(sdk, text):
    book = a.bind([{"id": "book", "text": text}], fields=["text"])
    detect = a.Detect(entity_labels=["first_name"], builtin_regexes=False, detector_view_chars=1000)
    return sdk.execute(book.detect(detect).replace(a.Substitute()))


def protect_parts(sdk, rows):
    parts = a.bind(rows, fields=["text"], group_by="book", order_by="seq")
    return sdk.execute(parts.detect(names).replace(a.Substitute()))
```

For a full text, `detector_view_chars` controls the detector's view in characters. The minimum is 1,000.
An occurrence detected in overlapping views can have multiple origins and still receive one edit.
Use `field.origins(mention)` to see the supporting reads. When an origin includes a `view`,
its `read_start` and `read_end` give the range read from the original source. A view that simply
contains the text may have missed the mention. A custom detector may provide no view information.

Substitute can request a [whole replacement map](replace.md#long-replacement-maps) even
when detection took many reads. Pass a mapping from model aliases to
[deployment budgets](models.md#size-requests-for-a-deployment), including the replacement
model alias. The counter and provider may see the full text. The example returns `None` if
the book was withheld. Keep partial results out of exports.

```python
def release_book(sdk, text, budgets):
    with a.deployment_budgets(budgets):
        result = protect_book(sdk, text)
    return result.released.get("book")
```

For supplied parts, give each row a distinct ID and each part a unique `seq` within its book.
The SDK orders the parts and shares the Record across them. It does not infer overlap, concatenate
the parts or locate a name split across a boundary. Use the same type of order key throughout a book.
Supply the full source when those boundaries matter.

## Redact selected trace leaves

Select paths as tuples of keys. A selected subtree can include lists. Drop sensitive subtrees you do
not need. A missing result for one required leaf withholds the trace.

```python
events = [
    {
        "id": "x",
        "tool": {"name": "lookup", "inputs": ["Alice", ""], "result": "Alice"},
        "reasoning": "omit",
    }
]
traces = a.bind_traces(events, select=[("tool", "inputs"), ("tool", "result")], drop=[("reasoning",)])
trace_evidence = sdk.execute(traces.detect(names))
leaf = trace_evidence.leaf(0, ("tool", "inputs", 0))
result = sdk.execute(traces.detect(names).replace(a.Redact()), observation=trace_evidence)
output = result.traces
```

The detection-only plan uses the configured workflow. Inspect selected strings by trace index and
original path with `leaf`. Preserved and dropped paths have no detection entry. Reuse requires the
same trace content, traversal order and path dispositions. Trace plans do not take per-field callbacks.

Use `result.traces` for reconstructed traces. Here the empty input stays empty and `reasoning` disappears.
The tool name passes through unchanged. Check every retained path, including IDs and structural strings,
before sharing traces.

### Protect values inside serialized tool arguments

Some tools store their arguments as a JSON string. Use `TraceInput.structured` when a trusted schema
tells you which string contains a JSON object or array. Here we label the whole order ID and supply
the exact range of a first name inside a longer note. Both declarations apply only to trace 0.

```python
import json

import anonymizer as a

arguments = ("tool", "arguments")
order = (*arguments, "order_id")
note = (*arguments, "note")
payload = r'{"order_id":"A-741","note":"Call Al\u0069ce today","retry":false}'
events = [{"tool": {"name": "lookup", "arguments": payload}}]
selected = a.bind_traces(events, select=[arguments])
tool_calls = selected.structured(
    position=0,
    json_paths=[arguments],
    labels={order: "order_id"},
    spans={note: [a.DetectedSpan(5, 10, "first_name", "Alice")]},
)
policy = a.Detect(entity_labels=["first_name"], builtin_regexes=False)
mask = a.AnonymizerConfig(detect=policy, replace=a.Redact())
sample = sdk.preview(data=tool_calls, config=mask, num_records=1)
```

Review `sample.traces` and `sample.withheld` before continuing. Preview runs its own detection.
The configured detector sees every selected nonblank string, even those with declarations. Your
labels are independent of the detection policy. Here the order ID stays in scope even though the
detector searches only for first names. Reuse the observation on the same structured input.

```python
evidence = sdk.observe(data=tool_calls, detect=policy)
name_field = evidence.leaf(0, note)
result = sdk.run(data=tool_calls, config=mask, observation=evidence)
released = result.traces[0]
protected_args = None
if isinstance(released, dict):
    protected_args = json.loads(released["tool"]["arguments"])
```

With these two findings, `protected_args` contains the ID `[REDACTED_ORDER_ID]`, the note
`Call [REDACTED_FIRST_NAME] today` and the original Boolean `retry`. A missing detector answer still
withholds the entire trace. Its entry in `result.traces` is `None`.

If a trusted caller knows the name but has no offsets, it can mark every exact
occurrence in the decoded note. Start from the original selection and observe again.

```python
by_value = selected.structured(
    position=0,
    json_paths=[arguments],
    labels={order: "order_id"},
    values={note: {"Alice": "first_name"}},
)
```

The literal matches `Alice` even when JSON escapes the letter `i`. Matching is
case-sensitive and includes adjacent repetitions and substrings inside longer
words. Use spans to mark only one occurrence or distinguish people with the
same name. Check the path carefully. A matching literal in the wrong field can
pass validation. Missing literals and overlapping matches raise errors.

To review the decision, compare `name_field.declared` with `name_field.detected`. For a retained
mention matching a declaration, `name_field.origins(mention)` includes an origin with
`stage="structured"`. Inspect evidence and `result.withheld` privately. Paths can contain sensitive keys.

- `structured` returns a copy. Chain calls for different trace positions. Paths start at the trace
  root and use original indices. Include each serialized object or array along the path in `json_paths`.
  Omit `json_paths` for ordinary string fields. Malformed JSON and duplicate keys in marked JSON fail
  validation.
- For each string you want to mark, supply one kind of evidence per field, choosing
  a whole-value label, exact literals or disjoint spans. Count
  characters in the **decoded** string. Here `"Call Alice today"[5:10]` is `"Alice"`, even with an
  escape in the JSON. Observe again after changing the input or declarations.
- Object keys and non-string values pass through unchanged in marked JSON.
  Without `json_paths`, the detector sees the entire serialized string. It can edit keys or
  miss an escaped address. Drop sensitive subtrees or remove
  sensitive keys before binding. Only use evidence from a trusted source.

## Assess without transforming

To count detections without generating candidates, run a local check on the detected fields.
Read coverage alongside the assessment. Detection itself may use models.

```python
def count_names(field):
    return len(field.mentions)


report = sdk.assess(data=data, detect=names, check=count_names)
item = report.field("t", "body")
print(item.coverage, item.assessment)
```

The equivalent plan is `sdk.execute(data.detect(names).assess(count_names))`. Assessment generates no
replacement text, changes no Session and releases nothing. A zero count does not establish that a
field contains no identifiers.

## Detect once and reuse the results

Use an `Observation` to review detections and then protect the **same bound input**.
Call `sdk.observe(data=..., detect=...)` or execute a detection plan with `sdk.execute(data.detect(names))`.
Both return detection evidence without releasing text. Pass it as `observation=` to skip detection on a later call.
An observation can contain sensitive source data. Keep it in the same trusted process and out of exports and logs.

This standalone example uses local callbacks on a synthetic ticket. The detector only recognizes a field
whose entire text is Alice. The counter shows that assessment, redaction and substitution reuse the two
original field reads.

```python
import anonymizer as a

client = a.Anonymizer()
ticket = a.bind([{"id": "t", "subject": "Alice", "body": "OK"}], fields=["subject", "body"])
policy = a.Detect(entity_labels=["first_name"], builtin_regexes=False)
calls: list[str] = []


def find_name(field: a.DetectorInput) -> tuple[a.DetectedSpan, ...]:
    calls.append(field.source.name)
    if field.text == "Alice":
        return (a.DetectedSpan(0, 5, "first_name", field.text),)
    return ()


observed = client.observe(data=ticket, detect=policy, detector=find_name)
assert observed.producer == "callback"
subject = observed.field("t", "subject")
assert not isinstance(subject.source, tuple)
assert (subject.source.row_id, subject.source.name) == ("t", "subject")
assert subject.coverage == "complete" and len(subject.mentions) == 1
assert observed.field("t", "body").status == "answered_empty"


def count_checked(field: a.AssessmentInput) -> int | None:
    if field.observation.coverage != "complete":
        return None
    return len(field.mentions)


report = client.assess(
    data=ticket,
    detect=policy,
    detector=find_name,
    observation=observed,
    check=count_checked,
)
assert report.field("t", "subject").assessment == 1 and not report.released

mask = a.AnonymizerConfig(detect=policy, replace=a.Redact())
masked = client.run(config=mask, data=ticket, detector=find_name, observation=observed)

plan = ticket.detect(policy, detector=find_name).replace(
    a.Substitute(), proposer=lambda request: {entry.alias: "Maya" for entry in request.entries}
)
renamed = client.execute(plan, observation=observed)
assert masked.released["t"]["subject"] == "[REDACTED_FIRST_NAME]"
assert renamed.released["t"]["subject"] == "Maya"
reviewed: a.FieldResult = renamed.field("t", "subject")
assert reviewed.observation.status == "answered"
(occurrence,) = reviewed.occurrences
assert occurrence.mention.span == a.graph.Span(0, 5)
assert occurrence.detected == subject.detected and len(occurrence.detected) == 1
assert occurrence.substitution is not None and occurrence.edit is not None
assert sorted(calls) == ["body", "subject"]
```

In an assessment, `field.text` gives the original field and `field.observation` gives
its detection evidence. A bound result also exposes this evidence on each `a.FieldResult`.
Use `field.occurrences` to follow one mention through detection, association, substitution
and editing. Each `a.FieldOccurrence` groups the mention with its origins and matching
detector spans. Its `association`, `substitution` and `edit` can each be absent.
Inspect `field.observation.detected` for detector spans before the SDK resolves overlaps.
This can include a span that has no corresponding edit.
Keep these diagnostics private, including when the enclosing Record is withheld.

Inspect `observed.fields` in source order. Each `ObservedField` identifies its source by row ID and
field name or by a trace's `(position, path)`. Inspect `mentions` for occurrences with spans and
`reported` for values and labels without an accepted span. Use `subject.origins(mention)` for supporting
reads when available. A callback returning only spans supplies no origin details.

| Coverage | Status | Meaning |
| --- | --- | --- |
| `complete` | `answered` or `answered_empty` | The detector answered. An empty answer can still miss identifiers. |
| `incomplete` | `incomplete` | The detector proposed a value it could not locate in the source. |
| `missing` | `omitted` or `failed` | Inspect `failure` and `reason`. Reuse does not retry detection. |
| `blank` | `blank` | A selected blank trace string required no detector call. |

Check `observed.producer` before reuse.

- For `"workflow"`, keep the same workflow object and all model configurations. The built-in workflow
  also requires the same detection model. A custom workflow can consult any model selector in
  `RunContext.models`, so all selections must match.
- For `"callback"`, pass the **same callback object** each time, including when building a plan.
  Model selection does not affect a field detector supplied this way.

In both cases, reuse the same detection settings and any custom regex validator functions. Keep the
same ordered fields and Record groups. You can add identity links with `resolve` on the existing
binding. Binding the same rows again creates new source identities and makes the observation stale.
Incompatible observations raise `a.InvalidConfigError`. The SDK cannot track changes to external state
used by callbacks or custom workflows. Observe again whenever that state, the inputs, the settings or
the detector behavior changes.

Reuse skips only detection. A proposer can still run, checks still apply and a failed field can withhold
its whole Record. For bound fields, export only from `released`. A Session stores assignments separately.
A detection-only plan takes neither a Session nor a prior observation. Use `observation=` with bound
assessments or the stock Replace runner on bound fields and selected trace leaves. Preview, Rewrite
and ordinary file or table submissions do not accept reused detections. Bind a DataFrame first to use
this feature.

## Preserve a specific email during Rewrite

Suppose an authorized internal workflow must retain the contact address exactly while rewriting names.
Keeping the address makes the output identifying. The following rule assumes one simple
`@example.test` address per affected field. It cannot validate arbitrary email formats.

```python
def check_email(view: a.RewriteReview) -> a.RewriteFinding:
    if len(view.preserved) != 1:
        return view.finding(None, reason="ambiguous_source")
    expected = view.preserved[0]
    address = view.source[expected.start : expected.end]
    matches = list(re.finditer(r"[A-Za-z]+@example\.test", view.candidate))
    if len(matches) != 1:
        return view.finding(None, reason="missing_or_ambiguous_address", source_span=expected)
    match = matches[0]
    ok = match.group() == address
    return view.finding(
        ok,
        reason="" if ok else "changed_email",
        repair=not ok,
        source_span=expected,
        candidate_span=g.Span(match.start(), match.end()),
    )


def restore_email(candidate: str, finding: a.RewriteFinding, remaining: int) -> str:
    span = finding.candidate_span
    original = finding.original
    if span is None or original is None:
        raise ValueError("No authorized edit")
    return candidate[: span.start] + original + candidate[span.end :]


rewrite = a.Rewrite(
    preserve=("email",),
    evaluator=check_email,
    repair=restore_email,
    max_repair_iterations=1,
)
result = sdk.execute(one.detect(names).rewrite(rewrite))
ticket = result.released.get("t")
```

The stock detector also looks for the preserve-only email label. A detected address supplies a source
range for review and stays out of the name transformation. The rule runs on fields with preserved
spans. A missed address gives the rule no evidence, so validate detection coverage separately.
The rule issues a finding for the current revision. Use `view.finding(None, reason="unavailable")`
when the comparison is unavailable. Only a failed verdict can request repair.

Omit `repair` to let the stock repairer handle the request. A local repair gets the authorized
source slice and the number of attempts **after** this one, here zero. The changed candidate must
pass fresh stock and local checks. A stale finding, unavailable check or exhausted repair can withhold
both fields. The same rule works with `use_combined_graph=True`. Rewrite rejects a stable Session.

These Python callbacks cannot be serialized into a CLI config. The CLI's `--preserve` and
`PrivacyGoal.preserve` describe the user's goal in prose. They do not install this check.

### Inspect Rewrite rounds

For a bound field, inspect the history inside your trusted environment. This summary leaves
out candidate text and email addresses.

```python
body = result.field("t", "body")
history = [
    (item.revision, item.attempts_left, item.finding_status, dict(item.checks))
    for item in body.rounds
]
```

If the address changes and the local edit restores it, the first two entries start with
`(0, 1, "fail")` and `(1, 0, "pass")`. Each entry records the repairs left at evaluation
time. The callback receives the number left after consuming its attempt. A local status of
`None` means no local verdict applied. A stock check value of `None` means the check could
not reach a verdict.

Each round's `privacy` entries distinguish a question retry from a new candidate revision.
Conflicting answers remain visible. A retry that resolves the conflict can supply the score
without spending a repair attempt. If the final answer remains ambiguous, the privacy check
cannot qualify the candidate. An earlier pass or a successful subject field cannot authorize
export of a withheld body. Export from `result.released` only.

### Compare released Rewrite alternatives

Compare two or more completed Rewrite runs on the **same binding**. Keep the
results, client and callbacks alive in the same process. Pass the original
objects without editing them or rebuilding the binding. Complete any required
human review first. Generating each alternative has its own cost. Comparison
makes no model calls and spends no repair attempts.

Use the same detection policy, detector, privacy goal, risk tolerance,
preservation labels, entity protection setting, evaluator, verifiers and
release dependencies. Use the same client for stock detection. Keep the
original callback objects alive. A callback that cannot be weakly referenced
can prevent comparison. For example, comparing
a run with `check_source_names` to a run without that check raises
`InvalidInputError`. Generation instructions and `targeted_repair` can differ. Check the model
settings and the suitability of each run yourself.

Suppose your team needs an export at least as long as an accepted
reference. Measure that reference over the same selected fields. Set the
floor before examining the alternatives. Use a positive integer for the sum
of the field lengths in Python characters. Exclude unselected columns.

```python
import anonymizer as a


def choose_export(data, alternatives, minimum_characters):
    comparison = a.compare_rewrites(
        data, alternatives, minimum_characters=minimum_characters
    )
    if comparison.index is None:
        return None
    if comparison.candidates[comparison.index].needs_human_review is not False:
        return None
    return alternatives[comparison.index].released
```

To inspect the ranking, read `comparison.candidates` before returning.
A score's `needs_human_review` reports whether any field was flagged.
A flag does not affect ranking. This example holds the result for review
when the flag is set or unavailable.
The scores follow input order. Each includes `status`. For complete exports,
`characters` is the total length and `revisions` lists the final revision of
each field, with `None` for a field without a review history. A withheld
field rules out that entire export and leaves its counts unset. A complete
export below the floor is `below_floor`. Among eligible exports, the
comparison prefers fewer missing words, then fewer added words. Ties keep input order. It returns one index
for the whole binding. It never combines fields from different runs or promotes
a draft from `field.rounds`.

Repeated words count separately within each field. The comparison
counts runs of letters and numbers after NFC normalization and case folding.
It omits words from known mention text and independent source-name cues
from both `missing_words` and `added_words`. An omitted number can matter more
than a missing sentence. A paraphrase can count as a loss. A missed name
can survive a privacy check. Review the selected export for facts and remaining identifiers.
If no alternative qualifies, keep the export on hold.
