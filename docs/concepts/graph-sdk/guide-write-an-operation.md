<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Write an operation

After reading this page you can wrap any Python function as a step, give it the inputs it needs, return more than
one value from it, and handle a step that fails.

## The function, its inputs and its outputs

An operation calls your function with keyword arguments, one per input, so the parameter names must match the
input names. The defaults are one input and one output, both named `text`, so a function from string to string
with a parameter named `text` needs nothing else:

```python
from anonymizer import graph as g


def strip(text: str) -> str:
    return text.strip()


step = g.Operation("strip", strip)
print({h.name: h.kind.name for h in step.inputs}, {h.name: h.kind.name for h in step.outputs})

scope = g.GraphScope()
target = scope.datum("  Hello World  ")
result = g.protect(g.prepare(g.ProtectionGraph(scope, (target,)), g.Workflow("w", (step,))))
print(result.outcome(target).terminal, repr(result.value(target)))
```

```text
{'text': 'text'} {'text': 'text'}
success 'Hello World'
```

The operation checks its function signature at construction. Each input must bind to a keyword parameter
or to `**kwargs`. Extra required parameters and incompatible resolved input classes raise `signature_mismatch`.
For instance, wrap `str.strip` as `lambda text: text.strip()` to accept the keyword `text`.
A grouped operation receives a tuple for each input. Annotate a batch of text as `tuple[str, ...]`.
The constructor checks callable objects and partial functions too. An unresolved annotation skips
the class check for that input. The other inputs are still checked. If Python cannot inspect a
callable's signature, test it directly with the declared keywords before using it.

To read other values, declare a tuple of handles such as `inputs=(g.TEXT, g.TARGET)`. Any input that no earlier step
outputs is filled from a seed: `text` (current candidate), `source` (original text), `mentions`, `context`,
`target`, `session` (a read-only Session view), `identities` and `record`. The [concepts page](concepts.md#compose-operations-inputs-outputs-and-workflows) lists their kinds.

## Return several values

With one output, return the value itself. With several, return a mapping with exactly those output names. A
later step reads an output by declaring an input of the same name and kind.

This workflow masks phone numbers, returns how many it masked as a second output, and a later step reads that count
together with the original text:

```python
import re

from anonymizer import graph as g

COUNT = g.register_kind("nonnegative-count", int, lambda v: v >= 0)
PHONES_MASKED = g.OperationIO("phones_masked", COUNT)
PHONE = re.compile(r"\b\d{3}-\d{4}\b")


def mask_phones(text: str) -> dict:
    masked, n = PHONE.subn("[PHONE]", text)
    return {"text": masked, "phones_masked": n}


def log_change(text: str, source: str, phones_masked: int) -> str:
    print(f"masked {phones_masked} phone number(s); length {len(source)} -> {len(text)}")
    return text


scope = g.GraphScope()
note = scope.datum("Call Dana at 555-0100 or 555-0199.")
graph = g.ProtectionGraph(scope, (note,))

workflow = g.Workflow(
    "mask-phones",
    (
        g.Operation("mask", mask_phones, outputs=(g.TEXT, PHONES_MASKED)),
        g.Operation("log", log_change, inputs=(g.TEXT, g.SOURCE, PHONES_MASKED)),
    ),
)
result = g.protect(g.prepare(graph, workflow))
outcome = result.outcome(note)
print(outcome.terminal, outcome.qualification, outcome.protected)
print(result.value(note, g.TEXT))
print(result.value(note, PHONES_MASKED))
```

```text
masked 2 phone number(s); length 34 -> 32
success not_assessed False
Call Dana at [PHONE] or [PHONE].
2
```

Three things to notice:

- `"nonnegative-count"` is a new kind registered with `register_kind(name, int, check)`. The check
  receives each value the step returns; a value that fails it fails the target with `invalid_output`. Kinds are
  registered for the whole process. Reusing a name with a different definition raises `kind_conflict`.
- `result.value(target, io)` reads the latest value of any operation output for a target.
- The target is not released: the workflow requires no checks, so qualification is `not_assessed` and nothing is
  protected. To release output, add a verifier ([next guide](guide-verify-and-require-checks.md)). To read the text
  anyway, use `result.value` or `result.content()`, which make no protection claim.

## When a step fails

If your function raises an `Exception`, that target fails and the remaining steps skip it. `protect` does not
raise; the exception is kept on the outcome.

```python
from anonymizer import graph as g


def flaky(text: str) -> str:
    raise TimeoutError("service did not answer")


scope = g.GraphScope()
note = scope.datum("Call Dana.")
result = g.protect(g.prepare(g.ProtectionGraph(scope, (note,)), g.Workflow("w", (g.Operation("flaky", flaky),))))
outcome = result.outcome(note)
print(outcome.terminal, outcome.reason, type(outcome.error).__name__)
print(result.content()[0][1])
```

```text
failed raised TimeoutError
None
```

The failed target has no final candidate: `content()` gives `None`, never the original text. Use `outcome.error` to
log or re-raise the exception; it is never printed in summaries.

A step that returns the wrong kind of value, or a mapping with the wrong output names, fails its target with
`invalid_output`.

## Mistakes `prepare` catches

Wiring errors are found before anything runs:

```python
from anonymizer import graph as g

scope = g.GraphScope()
graph = g.ProtectionGraph(scope, (scope.datum("Call Dana."),))

for step in (
    g.Operation("needs-summary", lambda summary: summary, inputs=(g.OperationIO('summary', g.TEXT.kind),)),
    g.Operation("wrong-kind", lambda target: "x", inputs=(g.OperationIO('target', g.TEXT.kind),)),
):
    try:
        g.prepare(graph, g.Workflow("w", (step,)))
    except g.GraphRejection as exc:
        print(exc.code, "|", exc.detail)
```

```text
unbound_input | needs-summary.summary
io_kind_conflict | wrong-kind.target: datum != text
```

`unbound_input` means no earlier step outputs that input and no seed has its name. `io_kind_conflict` means the
same name has two kinds, including in unread outputs or seeds.

Outputs named `session`, `identities`, `record` or `assess` raise `seed_output_reserved`.
Declare checks by name and subjects by handle, for example `checks=("clean",)` and `subject=(g.TEXT,)`.
