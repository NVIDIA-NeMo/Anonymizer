# Changelog

## v1.0.0 (unreleased)

Lists what changes for users between v0.6.0 (`6c5eb897`) and v1.0.0, and is updated until the release. Changes
that shipped in v0.6.0 are not listed.

v1.0.0 may break compatibility with v0.6.0. Each entry says what changed, where it changed, and what to do.

## Breaking and behaviour changes since v0.6.0

### Graph SDK

**The graph SDK's public names are part of the v1 API.** The exports of `anonymizer.graph` remain
available. For earlier graph declarations, see the [migration guide](docs/concepts/graph-sdk.md#migrate-graph-workflows-to-v1).
The default limits and the precise rules for tracing verifier evidence can still change.

**Custom runner interfaces may change.** This applies to the `replace_runner`, `rewrite_runner` and
`combined_rewrite_runner` overrides on `Anonymizer`. For an additional required check on a built-in
bound workflow, use `sdk.stock(plan).verify(operation)`.

**Graph declarations reject altered datum copies.** Create a new datum for changed text. An altered copy
now raises `datum_text_conflict` when declaring a graph. Identity comparisons and result lookups are unchanged.

**Repair findings are optional.** Pass a typed output handle to `Repair(findings=...)` to expose findings to
the decision and repair steps. Omit `findings` to expose only `TEXT` after the loop.

**The loop supplies the remaining count.** Replace `Repair.bound(iteration)` with a `REMAINING` input
on the body step. It counts later repairs. Remove synthetic `/bound` names from capability lists.
The expanded operation count drops by one for each allowed repair.

**One handle name has one kind throughout a workflow.** `prepare` reports `io_kind_conflict` for conflicts,
including those previously reported as `final_text_not_text`.

**The plan no longer has `PreparedProtection.final_text`.** Use `result.producer(target)` after execution
to find the operation that produced the selected text.

**Operation callbacks are checked at construction.** `signature_mismatch` means the callback is not callable,
a declared input cannot bind to a keyword, a required parameter has no input, or a resolved annotation rejects
the declared input class. Each input is checked independently, including on callable objects and partial functions.

**Graph inputs and outputs require handles.** String maps and name-only reads now raise `io_not_handle`.
Declare inputs, outputs, verifier subjects and branch outputs with
tuples such as `(g.TEXT,)`. Use `(g.ARM,)` for a selector. Omit `assess` from verifier inputs.
Pass the same handle to `value` and `producer`. For a custom output, declare `g.OperationIO("name", kind)`.
Supply a registered kind to `ContextSource` and read it with `g.context_of(kind)`.

**Operation scopes are checked at construction.** Replace `Operation.per_invocation` with `Operation.phase_scoped`
and `scope="invocation"` with `scope="phase_scoped"`. Only `target` and `phase_scoped` are valid.

**Graph ranges use `Span`.** Pass `Span(start, end)` to `Mention`, `Identity` and `ContextView` in place of
the two offsets. Read offsets with `.span.start` and `.span.end`. Invalid detector offsets still fail the affected
row with `mention_out_of_range`.

**The record input supplies a `RecordRef`.** Use it as a grouping key. To read each target's text in a
phase-scoped call, declare the text input. The authored `Record` retains its members and exposes the key as `.ref`.

**Register a runtime class with each kind.** Call `register_kind(name, type_, check=None, measure=None, copy=None)`
to get a `Kind`. Reuse the same definition or choose a new name. Conflicting registrations now raise `kind_conflict`.

### Configuration

**Config models are immutable.** `AnonymizerConfig`, `Detect`, `Rewrite`, `PrivacyGoal`, `Substitute`, `Redact`,
`Annotate`, `Hash`, `RegexLimits`, `BuiltinRegex` and `RegexRule` are frozen: assigning a field raises a
`ValidationError` that holds no input (see "Validation errors hold no input"). v0.6.0 accepted the assignment. The
models still pickle.
- What to do: build a new model, or use `model_copy(update={...})`.
- Changed in: #407, #474.

**Unknown config keys are rejected.** `AnonymizerConfig` and every model inside it, `AnonymizerInput`,
`TextRecordsInput` and `EvaluateConfig` raise a `ValidationError` that names a misspelled or removed key. v0.6.0
ignored it everywhere except in `RegexLimits`, `BuiltinRegex` and `RegexRule`. `TextRecord` still ignores extra keys, so records can carry other fields.
- What to do: remove or correct the key the error names.
- Changed in: #407, #474.

**Reserved labels are rejected when `Detect` is built.** A label such as `nagroup_g1` in `entity_labels`,
`entity_label_examples` or a regex rule raises a `ValidationError` at construction. v0.6.0 raised during the run.
- What to do: rename the label.
- Changed in: #407, #474.

**A placeholder inside a format spec is refused.** A Redact, Annotate or Hash `format_template` that takes a width or
precision from a replaced value, such as `{label:>{digest}}`, `{label:{text}}` or `<{text}, {label:>{text}}>`, raises a
validation error when the strategy is built. Before, such a template was accepted (Redact checked only its fixed
renders), and the value placed inside the spec was read as format instructions: an invalid spec failed at replacement,
and an excessive width, such as a numeric span or a digest of digits, could exhaust memory. Fixed widths and
precisions, such as `{label:>12}` or `{digest:.8}`, are unchanged.
- What to do: use a fixed width or precision.
- Changed in: #518.

**An empty Redact template is rejected.** `Redact(format_template="")`, or a template that renders empty, raises a
validation error when the strategy is built. v0.6.0 accepted it and left the original detected value in the output.
- What to do: give a template that renders to at least one character.
- Changed in: #319.

**`Hash` requires a secret key.** The digest is HMAC-SHA256 of the entity text with `Hash.key`, after casefolding
(with the dotless ı as i) and collapsing runs of whitespace (the fold Substitute uses to match variants of a value).
v0.6.0 hashed the exact text with an unkeyed digest, which could be reversed for low-entropy values, such as dates of
birth or ZIP codes, by hashing candidates. `Hash()` without a key raises a validation error that says how to pass
one. `algorithm` accepts only `sha256`; v0.6.0 also accepted `sha1` and `md5`. `Hash.algorithm` is typed `Literal["sha256"]`, so type checkers flag
the other values. The CLI reads the key from `ANONYMIZER_HASH_KEY`. There is no `--key` flag, so the key stays out of
argv and shell history. Results keep the strategy without its key, and a config built from one is refused. JSON dumps of
a config mask the key, so a saved JSON config does not load until you pass the key again; a pickled config keeps it.
Validation errors from `Hash` and `AnonymizerConfig`, including their `errors()` and `json()`, do not carry the key.
- What to do: pass `Hash(key=...)`, for example from `os.environ["ANONYMIZER_HASH_KEY"]`, and set that variable for
  `run hash`. Drop `algorithm="sha1"` or `"md5"`. Every token changes, and case and spacing variants of a value
  now share one token. Keep the key to get the same tokens in later runs, and pass it again when you load a saved
  config, including a dump from v0.6.0 or earlier that holds `Hash`.
- Changed in: #381, #453.

**An input column named like an internal column is rejected.** `run()`, `preview()` and `export_detection_config()`
raise `InvalidInputError`, naming each such column, when the input has a column that the pipeline uses as its own, such
as `_rewritten_text` or `_anonymizer_record_id`. v0.6.0 rejected only the internal text column, and read any other
such column as pipeline data: in Rewrite mode an input `_rewritten_text` was released as the rewritten text. A column
named `_anonymizer_record_id` is rejected even when it is the `id_column`. Your own text column is unaffected. Result
columns are renamed with an `__input` suffix when an input column carries their name: v0.6.0 did this for the output
columns `<text>_replaced`, `<text>_with_spans` and `<text>_rewritten` and for `final_entities`, `utility_score`,
`leakage_mass`, `weighted_leakage_rate`, `any_high_leaked` and `needs_human_review`, and it now also covers the
evaluation columns, such as `judge_evaluation`, `entity_coverage`, `missed_entities` and `detection_valid`, so an input
value is no longer read as the pipeline's own result.
- What to do: rename or drop the column before running.
- Changed in: #440.

**The mode is a subcommand.** `anonymizer run --replace <strategy>` becomes `anonymizer run <strategy>`
(`redact`, `hash`, `annotate`, `substitute`), and `anonymizer run --rewrite` becomes `anonymizer run rewrite`. The
same holds for `preview` and `validate`.
- What to do: move the strategy name, or `rewrite`, right after the command, and drop `--replace` and `--rewrite`.
- Changed in: #453.

**A flag of another mode or strategy is an unknown option.** For example `run redact --digest-length 8` and
`run rewrite --format-template ...` exit with `Unknown option`. They used to be dropped, most without a warning.
`--instructions` belongs to `substitute` and `rewrite`.
- What to do: remove the flag, or use the subcommand it belongs to (`run substitute --help` lists its flags).
- Changed in: #453.

**New flags from the models.** The CLI is generated from the config models, so a config field is a flag under the
field's own name. `substitute` gains `--consistency`; `rewrite` gains `--use-combined-graph` and
`--strict-entity-protection`. `--protect` and `--preserve` keep their names and their defaults now come from
`PrivacyGoal`. Help text is each field's description. Help panels read Input and output (with `--source` and
`--output`), then the mode, Detect and Run; `run hash --help` says the key is read from `ANONYMIZER_HASH_KEY`.
`--entity-labels` and `--regex-rules` take one value per flag; repeat the flag for more. `--regex-rules` also takes a
JSON list of rules.
- Changed in: #453.

**`id_column` sets the record ids.** `AnonymizerInput(id_column=...)` and `--id-column` now name the records: the
column's values, as written (`001` and `1` are two ids, and a CSV id such as `NA` or `null` is an id, not a missing
value), name them in failures, outcomes and a custom detector's input. A missing column, an empty or whitespace-only id,
or a duplicate id raises `InvalidInputError`. The id column is kept in `result.dataframe` and in the written output, and
`result.id_column` names it. The option used to be accepted and never read: file records got generated ids, the output
did not keep the id column, and `result.id_column` was `None`.
- What to do: make the id column's values present and unique, or leave `id_column` unset.
- Changed in: #453.

**CLI errors are one line, and exit 2 for usage errors.** An error prints as one `Error: <message>` line. A
value a flag's model refuses names the flag the user typed (`--protect`, not `privacy_goal.protect`) and does not
print the value given: `Error: --protect: String should have at least 10 characters`. Other errors may name no flag,
and print the path, column name or output suffix they are about: `Error: --source: Input path is not a file: ...`,
`Error: Input text column 'body2' not found.`, `Error: Unsupported output format: '.xyz'. ...`. A missing key prints
one line naming the variable. Words left over after a flag, most often an unquoted value with spaces, are counted
and not printed: `Error: 4 unexpected arguments after --instructions; quote values that contain spaces`.
An unknown command is not printed either. Exit codes:
- 2: a usage or config error, such as an unknown flag, a value a model refuses, an unsupported `--output` format, a
  missing `--source`, or a source path that does not exist or is not a file. It used to be 1. A missing hash key, new
  with the keyed `Hash`, also exits 2.
- 1: an input or I/O error, such as a source file that cannot be read, a missing text or id column, or blank or
  duplicate ids.
- Any other error is a runtime fault: it prints a traceback and exits 1.
- What to do: scripts that test for exit code 1 on a usage error should accept 2.
- Changed in: #453.

**`--config FILE`.** Every `run`, `preview` and `validate` subcommand reads an optional YAML or JSON file in the
`AnonymizerConfig` shape (`detect`, `replace` or `rewrite`, `emit_telemetry`) plus an optional `input` section
(`source`, `text_column`, `id_column`, `data_summary`). Flags given on the command line replace the file's values:
nested settings merge field by field, while a list or mapping given by a flag replaces the file's whole value; a flag
left out keeps the file's value. A relative `input.source` is read from the working directory, and an error for a
missing or non-file source names the path it resolved (`Input path does not exist: data.csv (resolved from the working
directory: /abs/data.csv)`). Telemetry is off if either the file or `--no-emit-telemetry` turns it off. A file whose
mode differs from the subcommand, a hash key in the file (the key is read from `ANONYMIZER_HASH_KEY` only; a dump's
`null` or masked key is ignored), an unknown key at any level, a value that is not a mapping where the config takes one
(a `privacy_goal` written as a string), or a bad value is refused with one line naming the file and the field, exit 2. A
dump of an SDK config works as a file; its `null` sections are ignored. `--source` is no longer marked required in help:
it may come from the file, and is required when neither gives it.
- Changed in: #453.

**SDK-only.** A `RegexRule.validator` given as a Python callable, the `Anonymizer` arguments that take live objects
(`data_designer`, `detection_workflow`, the runners) and in-memory `TextRecordsInput` have no CLI form. A test keeps
every other config field reachable as a flag.
- Changed in: #453.

**Other config changes.**
- `RegexLimits.max_matches_per_rule` accepts a string of digits, such as `"5"`. Floats and bools are still refused.
  `--regex-limits.max-matches-per-rule` used to reject every value.
- `Detect.entity_label_examples` also accepts a JSON object as text, and `Detect.regex_rules` a JSON list or one JSON
  rule per item. On the CLI, `--entity-label-examples '{"first_name": ["Alice"]}'` and a repeatable
  `--regex-rules '{"label": "ticket_id", "pattern": "TKT-[0-9]+"}'`; both flags used to fail for every value. A rule's
  `validator` from the CLI is a registered validator name; a Python callable is SDK-only.
- `PrivacyGoal` gives `protect` and `preserve` the default texts, so `PrivacyGoal(protect=...)` alone is valid. Both
  used to be required.
- `RegexRule` and `BuiltinRegex` errors no longer print the pattern or the label, in the message or as `input_value`:
  `Invalid regex pattern: missing ) at position 19.` A pattern can hold the text the rule is meant to find, and errors
  are printed and logged.
  - What to do: code that matched the pattern text in these messages should read `ValidationError.errors()`, whose
    `input` still holds it.
- Changed in: #453.

**`Substitute.instructions` is sent as written.** Template syntax in it, such as `{{ x }}` or `{% ... %}`, used to be
rendered by the prompt template, so it was dropped, changed, or failed the run. It now reaches the model verbatim.
- What to do: nothing.
- Changed in: #454.

**`data_summary` is sent as written.** Template syntax in it, such as `{{ x }}` or `{% ... %}`, used to be rendered by
the detection, rewrite and evaluation prompt templates, so it was dropped, changed, or failed the run. It now reaches
every model verbatim.
- What to do: nothing.
- Changed in: #454.

**The privacy goal is sent as written.** Template syntax in `PrivacyGoal.protect` or `.preserve`, such as `{{ x }}`
or `{% ... %}`, used to be rendered by the rewrite, disposition, latent-detection and final-judge prompt templates, so
it was dropped, changed, or failed the run. It now reaches each model verbatim. Prompts built from a goal with no `{`
are unchanged.
- What to do: nothing.
- Changed in: #454.

**Custom label names are sent as written.** Template syntax in a custom entity label, such as `{{ x }}`, used to be
rendered by the augmentation, validation, latent-detection and entity-coverage prompt templates. It now reaches each
model verbatim. Prompts built from the default labels, or labels with no `{`, are unchanged.
- What to do: nothing.
- Changed in: #454.

**`str()` of `RiskTolerance` and `Finding` members gives the value.** Both are now `StrEnum`s, so
`str(RiskTolerance.low)` and `f"{RiskTolerance.low}"` give `"low"` instead of `"RiskTolerance.low"`. Values,
comparisons, `repr()` and serialized output are unchanged.
- What to do: nothing, unless your code parses the `ClassName.member` form; use the value or `.name` instead.
- Changed in: #455.

**Updated dependency.** `cyclopts` moves from `>=3` to `>=5.1,<6`.
- What to do: nothing, unless you pin this package yourself.
- Changed in: #453.

**The validator settings move to `Detect.validator`.** `Detect.validation_max_entities_per_call` and
`Detect.validation_excerpt_window_chars` are removed. `Detect.validator` takes an `LLMValidator`, selected by its
`kind` tag (`llm`, the only kind, and the default), with `max_entities_per_call` (default `100`) and
`excerpt_window_chars` (default `500`). Passing either old name, in Python, in a YAML or JSON config or in a
`--config` file, raises an error that names `validator=LLMValidator(...)`. `DetectionOptions` has `validator` in place
of the two fields, for custom detection workflows. Run metadata keeps its flat `validation_max_entities_per_call` and
`validation_excerpt_window_chars` keys. A `--config` file whose `detect.validator.kind` is not `llm` is refused,
with or without a `--validator.*` flag; a flag never replaces the file's `kind`.
- What to do: write `Detect(validator=LLMValidator(max_entities_per_call=50))`; in YAML,
  `detect: {validator: {max_entities_per_call: 50}}` (`kind` may be omitted); on the CLI,
  `--validator.max-entities-per-call 50` and `--validator.excerpt-window-chars 200`. A custom workflow reads
  `options.validator.max_entities_per_call`.

### Detection

**The augmenter asks for schema-constrained output.** On OpenAI-compatible providers, augmenter requests send the
response JSON schema as `response_format`. If the provider rejects the field, the request is retried once without it.
A malformed augmenter response is retried under the run's restart and correction limits instead of dropping the record.
The prompt still asks for a fenced reply; without that line, gemma-4-31B looped until `max_tokens` under the schema.
- What to do: nothing for most providers. To turn the schema off for one model, for example one that loops or mangles
  its output under it, set `response_format: {type: text}` in that model's `extra_body`.
- Changed in: #319, #422, #472.

**A runaway augmenter reply fails its record sooner.** An augmenter reply longer than 8 characters per token of the
model's `max_tokens` (131,072 characters when `max_tokens` is unset), or one holding a run of more than 4,096 spaces,
counts as unparseable and is not parsed. When two conversations in a row end unparseable at `max_tokens`, the
augmenter stops restarting and fails the record with the max_tokens reason, instead of spending every restart in
`RunConfig.max_conversation_restarts` on the same request.
- What to do: nothing. A record that failed this way may also fail with a higher `max_tokens`; the reply that hit the
  limit was degenerate output, such as repeated closing brackets or whitespace.
- Changed in: #466.

**A built-in repeat that straddles a kept span is protected as their union.** The built-in detector spans each missed
repeat of a value it reported. An occurrence that straddled a kept span (as "the Convention" straddles "Convention for
the Protection of Human Rights" in "of the Convention for the Protection of Human Rights") was released unreplaced in
v0.6.0. Now one span covers the occurrence and every span it straddles, labelled with the label of its longest part,
so the same parts give the same label wherever they repeat, and the occurrence is replaced. In Substitute the union is an
ordinary detected value with its own replacement; in Rewrite the rewriter receives it as a span, and the parts' values
stay in the replacement view.
- What to do: nothing. A custom detector's straddling repeat still fails the record with `unspanned_value`.
- Changed in: #493.

**Detector spans are checked against the text.** A custom detector's spans must be half-open, inside the text,
non-empty, labelled, and equal to the text they cover. v0.6.0 Replace skipped a span that broke these rules, or that
overlapped an earlier span, and left any of its text that no earlier span covered in the output. Now:
- Spans with identical bounds collapse into the first labelled one, keeping its label, and a span inside a labelled
  span gives way to the outer span. Later steps and `final_entities` see the collapsed spans.
- Any other break fails the record at step `detect`. The reason is a fixed code, with no offsets and no text:
  `overlapping_output_ownership` (a partial overlap), `mention_out_of_range` (past the end of the text, negative or
  zero-width), `mention_slice_mismatch` (the text differs from `value`) or `mention_unlabelled` (no label, and no
  labelled span covers it).
- In Rewrite, a built-in detector's `final_entities` payload that does not parse fails the record at `detect` with
  `invalid_output`; Replace fails it at step `replace`, as in v0.6.0. A custom detector returns typed spans in a
  `DetectorResult` instead, and a malformed one raises `InvalidDetectorResultError` (see "Detection contract").
- A custom detector no longer returns `_entities_by_value`; the engine builds it. For a row with spans, it is built
  from the kept spans plus every value the detector listed, and the value of every collapsed span, that still occurs
  in the text outside the kept spans. A value occurs as a whole word, ignoring case and accents (a value of up to three
  uppercase characters matches with its case, and a value of two or more characters in Han, Thai or a similar script
  matches anywhere); a one-character value in an unspaced script, such as 王, counts wherever it appears. A row
  without spans keeps the detector's view.
- The built-in detector does not produce such spans.
- What to do: a custom detector must report non-overlapping code-point offsets into the text it was given, and a
  label for every span. These checks run on every custom detector's result: it names its input rows by record id and
  carries no text of its own (see "Detection contract").
- Changed in: #423, #319, #432.

**The regex time budget is measured in CPU time.** Each rule's budget counts CPU seconds of its scanning thread, with
a wall-clock ceiling of 20 times the budget. A record whose scan exceeds the CPU budget and one whose scan was starved
of time fail with different reasons. In v0.6.0 the budget in `RegexLimits` was wall-clock time.
- What to do: review `RegexLimits` budgets tuned for wall-clock time, and update code that matches regex failure
  reasons.
- Changed in: #319.

**A validator response that copies the prompt's worked example no longer decides real candidates.** The worked
example now uses ids `ex1`–`ex6`, which no request uses, and the prompt says after it that its ids and decisions are not
part of the answer. Before, the example used `c1`–`c6`, the same ids as real candidates, so a model that copied the
example answer had its decisions applied to real candidates. Ids outside the request are still ignored with a warning
that counts them: a response that only copies the example leaves its candidates to the exact-span fallback protection,
and a response that adds the example to a real answer has its real answer applied.
- What to do: nothing.
- Changed in: #467.

**A missed repeat inside another missed repeat is spanned.** When the built-in detector spans the repeats it
missed, a repeat that lies inside an earlier added repeat span (`Lee` inside a repeated `Ana Lee`) gets its own span,
as one that contains a kept span already did. The outer span still protects the text, so the built-in Replace and
Rewrite routes release the same output. A runner that overrides `run()` sees a different detection frame. A Replace
override sees the inner span. A Rewrite override gets a rebuilt by-value view for a row that gained an inner span: a
listed pair loses the labels it has only for values inside kept spans, and labels can change order (`Bo` with
`['city', 'first_name']` becomes `['first_name']`). That view is the one the built-in Rewrite route already reads.
- What to do: nothing.

**Spellings of a value share a repeat label by its case-folded key.** When the built-in detector spans a missed repeat,
it labels the repeat like the first detected span, by position, of any spelling with the same key. That key now folds
case (with `casefold`) and collapses whitespace, and folds nothing else. So spellings that differ only by case now
share a label: with "ALICE" detected as `last_name` first and "Alice" as `first_name`, a repeat of "Alice" is labelled
`last_name`, and "STRAUSS" and "Strauß" share one the same way. Two spellings share a label exactly when their
`value_key` is equal. Some spellings that shared one before no longer do, such as an accent ("José" and "Jose") or a
compatibility form (fullwidth "Ａlice" and "Alice"): with "José" detected as `last_name` first and "Jose" as
`first_name`, a repeat of "Jose" is now labelled `first_name`, where before it took `last_name`. Spellings that
`casefold` makes equal still share one, such as the ligature "ﬂora" and "flora", or "İpek" in NFC and in NFD. Thai
tone marks kept spellings apart before and still do ("บ้าน" and "บาน"). Spellings that differ only by whitespace ("Mary Jane" and "Mary Jane" split across two
lines) shared a label before and still do. Which occurrences get a repeat span is unchanged: each spelling is still
matched exactly.
- What to do: nothing. Expect a different label on a repeat only in a row that detected two such spellings of one
  value under different labels.
- Changed in: #512.

**An upper-case copy of a detected name that the validator dropped is spanned as a repeat.** When the built-in detector
spans the repeats it missed, a value labelled `first_name` or `last_name`, detected in title case and at least three
letters long ("Dana", "O'Brien", "Smith-Jones"), also gets a span at an all-upper-case copy ("DANA", "O'BRIEN",
"SMITH-JONES") with the detected value's label, but only where the detector proposed a span at exactly that copy and the
validator dropped it (the augmenter's suggestions are not validated, so they never count). Substitute reuses the same
replacement without asking the model for the copy. It writes "CAROL" for "Carol" when the upper-case form keeps the
same value identity and passes the call-wide identifier and text checks. A placeholder keeps its casing. Before, the copy kept
its text and the advisory `undetected_value_kept` failed for the row. A copy nobody proposed still keeps its text and
the advisory still flags it, and so does a copy of a name shorter than three letters
("AL" for "Al"); letters are counted without accents, apostrophes or hyphens. Where the detection trace does not record
what was proposed and dropped, no copy is spanned. A custom detector has no validator, so it gets no upper-case copies.
Nothing else is case-folded: no other label, no other case, and a value detected in upper case gives no span to a copy
in another case. Title case and upper case are Python's `str.istitle` and `str.upper`, without a locale, so a name in a
script without case (Han, Arabic, Hebrew) gets no copy, a copy spelled otherwise ("ΝΙΚΟΣ" without the accent of "Νίκος",
"STRAUẞ" for "Strauß") gets no span, and a name with an inner capital ("McDonald") is not title case. A name that is
also an ordinary word (Will, May, Hope) is still replaced in all-caps text where it was proposed and dropped: with
"Will" kept, a proposed and dropped "WILL" in "THE WILL OF THE PEOPLE" is spanned and replaced. A copy of a name with a
dotless ı ("IŞIK" for "Işık") gets the same replacement too. The two spellings are one value (see "The
dotless ı is a case variant of i" under Replace).
- What to do: nothing. Expect more spans (`"source": "repeat"`) in `final_entities` for records that repeat a name in
  upper case where the validator dropped the copy.
- Changed in: #514.

**A validator decision can carry a score.** A validator response may give each decision a `score` between 0 and 1,
which is recorded on that observation's admission result, in the `_admission_results` trace column only. No candidate,
entity or output carries it, and nothing reads it. The prompt does not ask for it: the response schema is unchanged. A
score that is not a finite number in [0, 1] is recorded as none rather than failing the decision.
- What to do: nothing.

### Detection contract

**A custom `detection_workflow` is called with `options`, `context` and `latent_goal`.** `run(dataframe, *,
options, context, latent_goal=None)` replaces the keyword list: `options` is the call's `DetectionOptions` from
`Detect.resolve()`, `context` is a `RunContext` with the model configs and selections, the data summary and the
preview record count, and `latent_goal` is the Rewrite privacy goal or `None`. A workflow written for the keyword list
fails with `TypeError` at its first call. `Anonymizer` no longer inspects the workflow's signature, so the workflow
must apply `options.builtin_regexes`, `options.regex_rules` and `options.regex_limits` itself or raise. The export
methods take `options` and `context` the same way.
- What to do: change the workflow's `run` (and `build_detection_config` / `build_detection_builder_for_seed` if it
  exports) to the new signature; the types are in `anonymizer.interface.workflows`.
- Changed in: #407, #474.

**A custom `detection_workflow` returns a `DetectorResult`.** This replaces the frame with `final_entities` and
`_entities_by_value` columns. Every detector returns one, the built-in `EntityDetectionWorkflow` included, so a
subclass of it that inherits `run` works, and one that overrides `run` returns a `DetectorResult` like any other
detector.
- A `DetectorResult` holds one `DetectorRow(record_id, spans, extra_values, latent)` per answered input record, named
  by its `_anonymizer_record_id`, and the records the detector failed. `DetectedSpan`, `DetectorRow`,
  `DetectorResult`, `FailedRecord` (for `DetectorResult.failed`), `InvalidDetectorResultError` and `TEXT_COLUMN` (the
  name of the text column a detector receives) are exported from `anonymizer`.
- A result that cannot be placed against the input raises `InvalidDetectorResultError` before any model call: any
  other return type, a malformed span, extra value or failure, an id that is not an input id, or an id answered or
  failed twice. Before, each case went differently: v0.6.0 worked over a returned frame as it was, without these
  checks; a return value that is not a frame, such as a dict, raised
  `AttributeError`; and a span with a null label failed its record at `replace`.
- A record the result neither answers nor fails fails at `detect` with `dropped_output`. This applies to built-in
  detection too: a row the built-in detector drops without recording a `FailedRecord` now fails with
  `detect/dropped_output`; before, it vanished silently.
- The engine renders `final_entities`, `_entities_by_value`, `tagged_text` and `_latent_entities` from the result. A
  detector-supplied text column, `tagged_text` or `source_positions` is no longer read. Each `final_entities` entry
  carries an `id` (`"{label}_{start}_{end}"`), and `_entities_by_value` is sorted by value with sorted labels, as for
  built-in detection.
- Failures from a custom `detection_workflow` are named by the input record's id (the `TextRecord` id, or a
  generated id for file input), not by the returned row's index.
- What to do: build one `DetectorRow` per input row from `dataframe["_anonymizer_record_id"]`, move each span from
  the `final_entities` dict into `DetectedSpan(start, end, label, value)`, and move any value listed only in
  `_entities_by_value` into `extra_values`. See "Custom detection workflows".
- Changed in: #445, #476.

**A custom runner's `run()` must keep `_anonymizer_record_id` on every row it returns.** This applies to a
`replace_runner` or `rewrite_runner` that overrides `run()`.
- A returned row with no record id, an id that is not an input id, or an id returned twice is not released, and each
  input record that no released row answers fails at that runner's step with `unplaced_output`. Such rows were
  released before.
- What to do: keep the `_anonymizer_record_id` column of the frame the runner receives, unchanged, on every row it
  returns, and return at most one row per record.
- Changed in: #445.

**Other detection and Replace changes.**
- The "Detection complete — N entities found" log line counts the final (kept) entities for every detector, the
  built-in one included. Before, it counted the built-in detector's validated entities before label filtering, and 0
  for a custom detector.
- Built-in detection now spans a missed repeat: where a detected value occurs again, spelled the same, without a span,
  a span with the first detected span's label is added (`"source": "repeat"` in `final_entities`, with an `id` like any
  other span), and in the Replace modes the occurrence is replaced like the others. It was released unreplaced before.
  The built-in detector adds the span itself before it returns, so it applies in Replace and Rewrite and on every
  runner path, including a `replace_runner` that overrides `run()`. The added span covers the whole
  matched word, so `order #W3916020` becomes `order [REDACTED_ORDER_ID]`. A case or accent variant gets no span and
  keeps its text, so a detected name that is also a common word leaves the word alone: with `May` detected, "May said
  she may come back in May." keeps "may". Such a row stays met, and a new advisory `undetected_value_kept` (Redact,
  Hash, Substitute; not Annotate) fails when the replaced text keeps a detected value that the source also holds outside
  the detected spans, counted with case and accents folded; `result.leftovers(row)` shows the count. The exact match
  keeps whitespace and compatibility forms as spelled, with no Unicode normalization: "Mary Jane" gets no span on "Mary
  Jane" split across two lines, "Alice" none on fullwidth "Ａlice", and "Le" none on a decomposed "Lê". A repeat that
  crosses a kept span's edge is protected as their union (see "A built-in repeat that straddles a kept span is
  protected as their union"). `{text}_with_spans` tags the repeat. In Rewrite the rewriter receives the repeat span
  like any other span, and `record_metrics` count it, in Rewrite only (Replace already counted repeat spans): for a row
  with one repeat, `final_entity_count` and its `final_entity_label_counts` entry go from 1 to 2, and in a combined-graph
  Rewrite `replacement_missing_final_entity_count` and its label count go from 1 to 2 when the rewrite keeps the value.
  Known limit: an occurrence spelled exactly like the detected value is still replaced when it is a different word or
  entity, such as the month in "May said she may come back in May." or the country in
  "Jordan flew to Jordan." with the name detected, because each repeat is not yet judged in its context.
- A `replace_runner` that overrides `run_with_detection` is called without a detector-kind keyword again, as before
  #445 (plus `session` for a stable Session). With a custom detector such an override raised `TypeError` on an
  `unspanned_check` keyword before.
- Substitute rows gain a `placeholder_in_text` column, `True` when the replaced text keeps a placeholder substitute
  (`[SUBSTITUTE_<LABEL>_<n>]`) of the row's own replacement map. The row is not failed and stays `met`, as in Rewrite,
  where the same situation flags the row for review.
- What to do: update log parsers that read the entity count, and drop `detector` from a `run_with_detection`
  override. Expect more replaced text, and some failed records, with built-in detection in the Replace modes.
- Changed in: #445, #451, #476.

**Five places that rebuild a text from replacement spans now follow one rule**: local replacement, tagged text for
prompts, the `verify-patches` check and Rewrite's baseline use `anonymizer.engine.edits`, and `assemble_regions` keeps
its own copy of the rule, since the graph package imports nothing outside itself. These inputs give a different
result:
- A tag whose range is not in the text is dropped from the tagged text a prompt sees. Before, a tag past the end was
  appended empty, a tag reaching past the end swallowed the tail, and an inverted range repeated text. Built-in
  detection never produces such a range; a custom detector's or runner override's entity can.
- A Rewrite runner that overrides `run()` now gets the spans the detect step keeps, as `run_with_detection` does: of
  nested spans the outer labelled one stays, and a record whose spans cross fails at `detect` with
  `overlapping_output_ownership` while the other records proceed. Before, it got every span as detected, and a
  replaced entity inside another one could leave the outer value's tail, or send the original text to the rewriter.
- Where replaced spans still overlap (a direct caller of the replace helpers), the outer one stands at a shared start
  (`Prefer(OUTER_FIRST)`), and a replaced entity's substitute always stands in the text the rewrite sees. Before, the
  first in input order stood, and another entity's tag was placed by a running offset and could land on the wrong
  characters.
- A Replace runner whose `run()` forwards to `super().run()` fails a record whose spans cross, or otherwise break the
  span contract, at `replace` with the detect step's reason (`overlapping_output_ownership` for a crossing pair). The
  other records are replaced.
- Rewrite keeps the values of the spans the collapse drops in its replacement view, on every path. The disposition
  can then ask to replace an inner value, and the `replacements_applied` check counts it: a record whose rewrite
  keeps such a value fails that check, so its rewritten text is withheld and it is flagged (below). The row stays
  ready when the outer span's substitute covers every occurrence of the value.
- A Rewrite record whose final `replacements_applied` check fails has its rewritten text withheld (null), as a failed
  privacy check (`high_leak`, `leakage_within_threshold`) does, on the stock runners and on a runner whose `run()`
  forwards to the built-in one. `needs_human_review` is `True`, `trace_dataframe` keeps the candidate, and
  `leftovers(row)` raises `ValueError` for the row. On the stock runners the outcome is `not_met` with
  `available=False`; a runner override's result carries no outcome. A check that could not be assessed still flags
  the record without withholding the text.
- Availability cost: the check matches whole words and ignores case, so a single-word value to replace that is also a
  common word (May, Will, Mark, Hope, Rose, Jordan) now withholds the record whenever the rewrite uses the word, even
  harmlessly ("she may come"). Values of more than one word are unaffected, and `trace_dataframe` keeps the
  candidate.
- `assemble_regions` (`anonymizer.graph`) refuses a range with a `bool` or float bound as `region_out_of_bounds`.
- What to do: nothing for built-in detection. A custom detector or runner should return in-range, non-overlapping
  entities, and graph code should pass integer ranges.
- Changed in: #455.

### Replace

**In record mode, Substitute asks for one substitute per value, by id.** `Substitute()` (`consistency="record"`, the
default) lists each value of a record once, with every label it was detected under, under an id the model answers
by. A value detected under two labels (`Jordan` as a name and a country) now gets one substitute within its record
where it got one per label. Case and whitespace variants of a value are one entry, so a later spelling no longer
takes a substitute of its own when the shared one clashes with another value (`Jordan met Taylor. JORDAN left.` with
`Casey` proposed for both values now gives `Casey met Casey. CASEY left.`). A value found only inside a longer
detected span (`May` inside `May Day`, or a part absorbed when a repeat is merged into a longer span) is no
longer requested and has no entry in the row's replacement map; it was
never applied. A substitute refused because it equals a value of the record becomes one placeholder for all of the
value's mentions, named for the label of the value's first mention. An id the model still answers more than once
after the retry, with different substitutes, takes its first answer, and the record is kept.
Stable Sessions resolve held assignments before requesting new ones.
- What to do: read `result.replacement_map(row)`: a value detected under two labels has an entry per label with the
  same substitute. Measurement's `replacement_missing_final_entity_count` counts a value found only inside a longer
  span as missing.

**A map workflow's `generate_validated_maps()` override is rejected under Substitute.** A custom replacement-map
workflow is not supported in record mode, which asks for one substitute per value, by id. A custom replace runner whose
map workflow overrides `generate_validated_maps()` now raises `InvalidConfigError` before detection without a
stable Session too, instead of being skipped. Under a stable Session it was already rejected.
- What to do: remove the override; to change the replace model, set it through `model_configs`.

**`Replacement.placeholder` reads across a value's labels.** It is true when the substitute has the shape of a
placeholder for any label among the row's entries with the same original and substitute, so every entry of a value
detected under two labels reads true for its one placeholder.
- What to do: nothing, unless you compared `placeholder` with the entry's own label.

**Variants of a value share one substitute within a record.** Case, whitespace and Unicode-space variants of a value
(for example `Paris`, `PARIS`, and a value spelled with a narrow no-break space) get one substitute, re-cased to each
mention; a placeholder is used as minted, not re-cased. A mention keeps its own substitute only where the shared one
would clash with another value of the record.
- What to do: nothing. Output differs where v0.6.0 gave variants different substitutes.
- Changed in: #319.

**The dotless ı is a case variant of i.** Value identity (Substitute's same-value rule, `Hash` tokens, Session
assignments) case-folds a value, and Python's case folding keeps the dotless ı apart from i although both have the
upper case I. So "Işık" and its upper case "IŞIK" were two values: two substitutes or two tokens in one record, and
under a stable Session a second substitute when one call saw "IŞIK" as an upper-case copy and another detected it. The
dotless ı now folds to i, so a value and any re-casing of it are one value: one substitute per value in record mode,
one per label and value across the calls of a Session, in either order, and one `Hash` token. It is the only character whose upper case
folded to another value.
- Values that differ only by ı and i ("kıl" and "kil") are now one value and share a substitute or a token, as their
  upper-case forms ("KIL") already did. A substitute that equals a value of the record but for ı and i is replaced by
  a placeholder, like any substitute that equals a value of the record. The coverage judge counts two such values it
  reports as one candidate.
- What to do: nothing for output from v0.6.0. With output from an earlier build of this version: the `Hash` token
  of a value holding a lower-case ı changes, so re-hash data that must join with it; and a Session snapshot written
  before this change is rejected by `SessionSnapshot.from_bytes` (`snapshot_incompatible`), with no migration, so
  start a new Session.
- Changed in: #514.

**Replace rows have a checked outcome.** Each Redact, Hash and Substitute row has the required check
`replacements_applied`: the replacements rebuild the text. It also has the advisory `no_detected_value_added`: the
replaced text holds a detected value more often than the source holds it outside the detected spans. Each detected value
is counted as whole-word matches, ignoring case and accents (a value of up to three uppercase characters matches with
its case, and a value of two or more characters in Han, Thai or a similar script matches anywhere), in the source (N),
inside the detected spans (D) and in the replaced text (O), and the advisory fails when O is greater than N minus D. The
count covers the whole replaced text, replacements included, except the label a Redact or Hash token or a Substitute
placeholder spells, so a substitute that brings back another detected value
fails it, and a value that the source repeats outside the detected spans may stay. A failing check states
`e<position>:N<n>,D<d>,O<o>` for each value over the bound in its `cause`: the entity's place among the detected spans
and the counts, never record text. Annotate keeps the source text and is never marked protected. Rewrite rows carry no
such advisory. A `not_met` row stays in the output frame. A second advisory, `undetected_value_kept`, counts the same
way and fails when the replaced text keeps a detected value that the source also holds outside the detected spans (a
case or accent variant such as "may" after a detected `May`); the row stays met.
- What to do: read `result.outcome(row)` before releasing a row, and `result.leftovers(row)` to see the counted values.
- Changed in: #319, #424, #426, #451., #518

**A custom detector must report a span for every occurrence of a value it reports.** With a custom detector, Redact,
Hash, Annotate and Substitute fail a row at step `detect` with `unspanned_value` when a value the detector reports, in
a span or in `extra_values`, occurs in the text outside every kept span. That includes a span's value repeated
without a span, and a value that crosses two spans. Replace changes spans only, so v0.6.0 returned such a value
unreplaced. An occurrence is a whole word spelled exactly as reported: a case or accent variant ("may" for a reported
`May`, "hạn" for `Hàn`) does not fail the row. Built-in detection protects such a repeat instead: Replace adds a span
there (see "Detection contract"), and a repeat that crosses a kept span's edge is protected as their union.
- What to do: report a span for each occurrence, or read `failed_records`.
- Changed in: #432, #451.

**`Substitute.consistency` takes `"record"` or `"session"`.** `"record"` stays the default.
`"session"` shares a substitute by normalized value. A bound mention shares by subject, label and normalized
value. Without a supplied Session each `run` or `preview` call starts a
fresh `Session(stable_replacements=True)`, and each CLI invocation starts its own. A stable Session passed with
`session=` is kept, whatever `consistency` says, and `"session"` with a Session whose `stable_replacements` is off is
refused before detection. Because a `"session"` call runs under that Session, it returns `result.session_changes` and
logs the session-changes line at INFO, as a call with a caller's stable Session does; a `"record"` call without a
stable Session still has `None` there. `--consistency` and `replace.consistency` in a `--config` file take the same
values, and a flag replaces the file's value in either direction.
- What to do: nothing. Use `consistency="session"` for one substitute per value within a call. To share substitutes
  across calls, pass your own `Session(stable_replacements=True)` to each call with `session=`.
- Changed in: #464.

**Value matching never splits a character cluster.** Every check that counts where a detected value occurs (the
`unspanned_value` failure, missed-repeat spans, `replacements_applied`, `no_detected_value_added`,
`undetected_value_kept` and `result.leftovers(row)`) no longer starts a match on, or ends one before, a combining mark
or a spacing mark (such as a Devanagari or Myanmar vowel sign): folded matching no longer finds a value inside another
word, so "स" no longer occurs in "सीता". A zero-width joiner or variation selector after a value blocks it only when it
joins an emoji or a mark, so "Alice" before a joiner is still found, and an emoji value followed by a joiner inside an
emoji sequence is not; the last member of a sequence still matches, as before. In exact matching, a variation selector
before a value no longer blocks it ("Ana" now occurs in "❤️Ana"). A zero-width non-joiner, an emoji modifier or a
Prepend character next to a value does not block it, and a Thai repeat after a tone mark is still found.
- What to do: nothing, unless you relied on those matches.
- Changed in: #457.

**Folded matching keeps the vowel signs and tone marks of non-Latin scripts.** Folded matching (Rewrite's
`replacements_applied` check, the Replace advisories `no_detected_value_added` and `undetected_value_kept`,
`result.leftovers(row)` and the measured leak count) drops the accents of Latin, Greek and Cyrillic letters, the vowel
points of Arabic and Hebrew and the Indic nukta, as before, but now keeps the remaining marks of other scripts: a
Devanagari vowel sign or virama, a Thai vowel or tone mark, a kana voicing mark. Two words that differ only by such a
mark are no longer counted as the same value, so "मरा" no longer occurs in "मेरा", and a Rewrite record whose text holds
only such a different word is no longer withheld. A value written without one of these marks (a name without its vowel
sign, such as "रमश" for "रमेश") is no longer counted where the text spells it with the mark. Value identity (`Hash`
tokens, Session slots, Substitute's same-value rule) is unchanged.
- What to do: nothing.
- Changed in: #502.

**Folded matching ignores invisible format characters.** Folded matching (Rewrite's `replacements_applied` check, the
Replace advisories `no_detected_value_added` and `undetected_value_kept`, and `result.leftovers(row)`) now drops a soft
hyphen, zero-width space, word joiner, bidi mark or isolate, or byte-order mark before matching, so a name with one
inside (an invisible soft hyphen in "Ana", common in text copied from web pages and PDFs) is counted. A zero-width space
or word joiner between two words still separates them; a soft hyphen or bidi mark inside a word joins it ("Analyn"
written with a soft hyphen after "Ana" no longer holds "Ana" in folded matching). Exact matching (`unspanned_value` and
missed-repeat spans) is unchanged.
- What to do: nothing.
- Changed in: #457.

**Replace rows report what their advisories found.** The Replace `dataframe` and `trace_dataframe` gain a column,
`review_findings`: a list of finding names per row, empty when none. Redact, Hash and Substitute results have it even
with no output rows. `detected_value_in_output` is a failed `no_detected_value_added`, `variant_kept` a failed
`undetected_value_kept` (a detected value or its variant kept outside the spans: an ordinary word, or a missed
mention of the same name), `placeholder_in_output` a failed `placeholder_in_text`, and
`could_not_assess` any of these checks' `could_not_assess`, or a row with no assessment from a check the run performed,
such as a row `evaluate()` cannot place (not the row's qualification). Substitute rows gain the advisory
`placeholder_in_text`, `failed` when a detected mention was replaced with a placeholder Substitute minted in this call;
it reads Substitute's record of the placeholders it placed, not the text. The finding `placeholder_in_output` covers only
a placeholder minted in this call: under a stable Session, a value whose first proposal in the Session was refused
keeps the placeholder it was given for the life of the Session, so in later calls the `placeholder_in_text` column stays
`True` for its rows while `review_findings` is empty for them. A placeholder minted for a value that already holds a
Session substitute stays in that record, and later calls use the value's own substitute. A placeholder the model echoes
from retry context counts as its proposal. Without that record the advisory reads `could_not_assess`. The
`placeholder_in_text` column is unchanged. Parquet keeps the list; CSV writes the names joined by `;`. Annotate runs
none of these checks, so an Annotate result has no such column; nor does a result from a custom `replace_runner`, or an
`evaluate()` of either. On those, and on a Rewrite result, `findings(row)` raises `IndexError`. Qualification and release
are unchanged. `no_detected_value_added` and `undetected_value_kept` (and `result.leftovers(row)`) no longer count a
detected value inside the label a replacement spells (a Redact or Hash token, a Substitute placeholder), so a detected
"Court" is no longer reported because the output holds `[REDACTED_COURT_NAME]`. Under Redact and Hash only the text the
`{label}` field renders is skipped, with its conversion or format spec, so `[{label:.5}]` is skipped and the literal
"court_name" in `{label}-court_name` still counts.
- What to do: drop the column if a consumer expects the earlier column set; read `result.findings(row)` for the same
  names as `ReviewFinding` members.
- Changed in: #491, #518.

**Substitute refuses a substitute that holds another record's full name or identifier.** A substitute that contains, as
a whole word and ignoring case and accents, a value detected in another record of the same call is replaced by
`[SUBSTITUTE_<LABEL>_<n>]` when that value is a name of two or more words (including a first and last name detected side
by side), an email address, phone number, ID, address or other direct identifier, a value under a name label or a label
outside the built-in list that has a space-separated part of four or more characters holding a digit (`W3916020`,
`jdoe42`), or a value of two or more words under a label outside the built-in list whose name ends in `name`
(`pet_name`, not `diagnosis`). A single-word first or last name from another record can still be used. v0.6.0 released
such a substitute with every check passing. A substitute the Session holds is kept, except in a call whose records hold
the value it matches. Two substitutes side by side, or one substitute beside unchanged text, that together spell such a
value are caught too: the later of them by position in the text becomes a placeholder at every mention in that record,
and the check repeats until none is left. Under a stable Session that placeholder stays in the record; the Session keeps
the value's substitute for later records and calls, and `result.session_changes` counts it as `placeholders_composed`
(added in this release), not `placeholders_protected`. A record where such a value is still spelled with no substitute left to replace is
`not_met` with cause `identifier_in_output` and is not released. Known limits: a later call without that value still
uses a held substitute, even after an earlier call found it as a real value; and under a stable Session, a name an
earlier call detected as a separate first and last name is not matched as a full name, so a later call can still use
that full name as a substitute.
- What to do: nothing; expect an occasional placeholder where the model reuses an identifier from elsewhere in the input.
- Changed in: #503.

**Substitute also refuses an identifier reported only inside a longer span.** When a detector reports an identifier or
a name only inside a longer kept span (an account number listed by value with an address, or as its own span nested in
the address), or as a second label of the same span, the value now counts as detected for the refusal above. Before,
the detect step dropped it from what the refusal reads, so another record's substitute equal to it was released with
every check passing. One more effect: a record's own substitute that holds its own inner value (an address replaced by
text that keeps its account number) is refused. The restriction holds for the call that sees that record and nothing
is added to the Session, so a substitute an earlier call stored is still reused after a restore. A record withheld at
the detect step (for example with `unspanned_value`) still restricts the call: its detected values count, though no
substitute is requested for it. So does a record whose entity payload is malformed, which fails at `replace`: its payload
is read entry by entry, and each value counts under its own label as for any other record or, where that label is
missing, empty or not text, when the value has two or more words or a space-separated part of four or more characters
holding a digit; before, such a record restricted nothing. On the built-in
detector, an admitted candidate discarded for overlapping a longer one (an account number nested in an address) counts
too; a candidate the validator dropped does not. The trace carries the detector's spans and by-value pairs before the
collapse, and the built-in detector's discarded candidates, in a new private column, `_detected_claims`. Known limits:
a replace runner that overrides `ReplacementWorkflow.run()` skips the detect step, so the fix does not apply there.
- What to do: nothing; expect an occasional placeholder where the model reuses an identifier from elsewhere in the input.

### Rewrite

**The review flag follows the final checks.** `needs_human_review` is set when a required check on the final text
does not pass, when the row keeps a replaced value or a placeholder as described below, or when the utility score is
missing or below the preset's floor. The checks are `high_leak`, `replacements_applied`,
`leakage_within_threshold` and `privacy_coverage`. Compared with v0.6.0:
- `replacements_applied` counts each value the sensitivity policy replaces, as the Replace advisory does (N, D and O,
  above). A row whose final text holds such a value more often than the source holds it outside the detected spans
  fails, and its `cause` gives the counts. A row whose policy is missing is flagged too;
- a row that keeps a replaced value within that bound, because the source holds it outside the detected spans (a
  homograph, or a repeat that detection missed), stays met but is flagged;
- a row whose final text holds a placeholder from its replacement map (`[SUBSTITUTE_<LABEL>_<n>]`) stays met but is
  flagged. The match is loose: any case, brackets optional, `_`, `-` or one space between words, and the separator
  before the number optional. The number is required;
- "replacement unavailable" alone no longer flags a row;
- `EvaluationCriteria.flag_on` is removed; no finding decides `needs_human_review`.
- What to do: read `result.outcome(row)` for the reason a row is flagged, and `result.leftovers(row)` for the counts.
- Changed in: #319, #426, #431.

**Rewrite keeps a record whose model response cannot be parsed.** Domain, meaning-unit, quality-question, rewrite,
repair and evaluation responses that still cannot be parsed after their retries keep the record. v0.6.0 dropped it and
listed it in `failed_records`. Each kept record logs a warning of its own, and the run ends with one warning counting
such records per step; an evaluation step counts a record whose response was missing in an earlier repair round, not
only in the last one. What the record gets:
- Domain: classified as `OTHER`.
- Meaning units or quality questions: the quality evaluation is skipped, `utility_score` is null and the row is
  flagged. The privacy evaluation runs as usual.
- Rewrite or repair: no rewritten text (null), null metrics, a flagged row and a `not_met` outcome.
- Privacy evaluation: the rewritten text is withheld (null), the row is flagged, and its outcome is `not_met` with
  `could_not_assess` reasons. Each evaluation call now retries in a second conversation, at most 8 requests where
  v0.6.0 allowed 4. A privacy answer's `reason` that is too long is shortened and an empty one gets a default; v0.6.0
  rejected the whole answer.
- Sensitivity disposition: a response with a different number of entries than supplied entities is asked again, like
  one that cannot be parsed. If none has the right count, the record has no disposition and is not rewritten: the
  text is null, the row is flagged and its outcome is `not_met`. The per-row warning names the column and the request
  count, and for a wrong entry count both counts, as in `entry_count_mismatch: 4 entries, 2 expected`.
- What to do: read the warning. A step listed for most records points at that step's model.
- Changed in: #427, #431.

**Rewritten text that fails a privacy check is withheld.** A record whose final candidate fails `high_leak` or
`leakage_within_threshold` has its rewritten text withheld (null), whether or not it was repaired: after the last
repair round, when a repair response cannot be parsed, and when no repair ran, which includes every failing record under
`max_repair_iterations=0` and a record whose high leak the `high` preset does not send to repair. The row stays flagged
and `not_met`, and its outcome has `available=False`. v0.6.0 returned the text and flagged the row. Withheld and
missing Rewrite text is `None` in the default staged mode and in the combined mode
(`Rewrite(use_combined_graph=True)`).
- What to do: treat null rewritten text as "not released". For an audit pass, run with `max_repair_iterations=0`:
  `trace_dataframe` keeps the withheld first rewrite in its internal `_full_rewrite` column.
- Changed in: #431.

**A Rewrite step whose model keeps giving no usable response stops early.** When the share of a step's last
`shutdown_error_window` rows without a usable response reaches `shutdown_error_rate` (by default 5 of 10), that step
sends no further requests and logs one warning naming the step, the rate, the window and the threshold. Rows that had
already passed the stopped step are not dropped with the rows not run: they finish and are returned. Only rows the
stopped step refused are listed in `failed_records`, each once, with the reason `stopped_early (<step>)` naming that
step by its column name, for example `stopped_early (_domain)`. The stop does not raise, even when no row finished. Each
repair round counts on its own, in the staged and the combined mode. A row that failed for another reason keeps that
reason, and an error the stop did not cause still fails the run. A dataset smaller than the window never stops. In
v0.6.0 DataDesigner's own shutdown ended the run and raised `AnonymizerWorkflowError` when no row had finished.
- What to do: check the named step's model. To run every row anyway, set `disable_early_shutdown=True` in
  `data_designer_run_config`.
- Changed in: #431, #446.

**Rows that fail detection in Rewrite are failed records.** They are absent from the output and listed in
`failed_records` with step `detect`. They used to be rewritten anyway.
- What to do: read `failed_records`.
- Changed in: #392.

**A record whose only finding is latent is rewritten and evaluated.** A latent entity is sensitive information the
text implies without naming it, such as an occupation implied by "night shifts on the cardiac ward". In v0.6.0, a
Rewrite record with latent entities and no explicit entity was returned unchanged and reported as protected, without
any model request.
- Each such record now goes through the full rewrite: about 8 model requests per record, and its text changes. The
  privacy goal decides whether each latent entity is protected, as it already did for latent entities on records with
  explicit ones. A record whose latent entities are all judged low sensitivity is still rewritten, as a record whose
  explicit entities are all low is.
- A record whose rewrite still leaks a latent entity is withheld and flagged for review, as any Rewrite record is.
- `evaluate()` now runs the rewrite judge on these records. The detection validity judge still reads explicit
  entities only, so these records keep `detection_valid` 1.0 and the judge is not asked.
- A record whose latent detection fails still fails, and is neither rewritten nor released.
- Records with neither explicit nor latent entities still pass through unchanged, with no model request.
- A custom detector's `DetectorRow(latent=())` means "no latent entity found". There is no way yet to say "latent
  entities not assessed"; that state is open.
- What to do: expect more model requests and changed text for records whose only finding is latent. A custom
  detector that does not look for latent entities should return `latent=()`.
- Changed in: #447.

**A Rewrite row whose final privacy evaluation left a question unanswered is withheld.** An omitted question or a
null answer is still scored as leaked with full confidence. The row's outcome is now `not_met` with
`could_not_assess` on the check `privacy_coverage` (cause `privacy_items_omitted`), its rewritten text is withheld
(null, `available=False`) and `needs_human_review` is `True`.
- Availability cost: in v0.6.0 such rows were released when the leak scored for the unanswered question stayed under
  the threshold. They are now withheld.
- An omission in an earlier repair round does not count against a repaired candidate that answered every question.
- The run ends with a warning counting the rows whose privacy evaluation, in any round, still left a question
  unanswered after asking again.
- What to do: treat these rows like rows whose privacy evaluation was unavailable; the warning's count shows how
  often your evaluator model leaves questions out.
- Changed in: #448.

**Contradictory answers to a Rewrite privacy question count as unanswered.** When the privacy evaluation gives one
question two or more answers that differ in `answer` or `confidence`, the question is unanswered, as for an omitted
question or a null answer: one more request asks it again, and a conflict that remains is scored as leaked with full
confidence and, in the final round, withholds the row with `privacy_coverage` (cause `privacy_items_omitted`). Before,
the first answer was kept, so the order of the answers in the response could release or withhold the same text.
A null in any copy of a question also leaves it unanswered; before, a null in a later copy was dropped and the row
could be released. Copies that agree on both fields keep the first in canonical order, sorted by `reason` and then by
`evidence` quote by quote, so the reason and evidence given to repair no longer depend on the order either.
- Cost: one more privacy request for each evaluation in which a question gets contradictory answers or a null in a later
  copy, unless that evaluation was already asking again.
- What to do: nothing; the end-of-run coverage warning also counts rows whose conflict or null remained.
- Changed in: #527.

**`Rewrite.instructions` reaches the rewrite.** It used to be accepted and never read. It is now given to the rewrite
and repair models as literal text, after the privacy goal, which takes precedence. The evaluator, the QA generator,
the disposition and domain steps and the judges do not see it. `run rewrite --instructions ...` sets it.
- What to do: nothing, unless you set it before; then expect it to change the rewritten text. A caller's runner
  or `build_graph` override with the v0.6.0 signature keeps working while `instructions` is unset; to use
  `instructions`, the override must accept it, or it raises `TypeError` for the unexpected keyword.
- Changed in: #454.

### Evaluation

**Each Replace judge runs in its own workflow.** `evaluate()` on a Replace result ran every judge as a column of one
DataDesigner workflow, and DataDesigner dropped a record when any of its columns failed, so one judge's unusable
response emptied every judge's score for that record. Now each active judge runs as its own workflow, one after
another. A judge that fails for a record leaves only its own score empty, and each record failure DataDesigner returns
for a judge adds its own entry to `failed_records`. A judge whose whole workflow raises is logged at WARNING and leaves
its scores empty for every row without adding to `failed_records`. `evaluate()` takes the sum of the judge times
instead of the longest.
- What to do: nothing. Expect one `failed_records` entry per judge and row that DataDesigner reports as failed; its
  `reason` names the judge's column when the cause was recorded. Expect a longer `evaluate()` whenever more than one
  judge is active (always for Substitute).
- Changed in: #434.

**Judges read only the columns they need, and a failed judge is logged.** Each evaluation judge sends DataDesigner only
the columns its prompt reads, then puts its verdict back on the full trace by source position, so the returned trace
keeps every column with its original values. A result whose index repeats is scored row by row. A stage that reads
nested cells from a frame loaded from parquet now seeds them as plain JSON (numpy arrays become lists, models their
fields); the seed used to hold their printed form. A judge failure that leaves its scores empty (the Replace
judges, the Rewrite final judge and the Rewrite detection validity judge) is logged at WARNING with the exception class
and the number of rows, never the message. v0.6.0 logged these at DEBUG.
- What to do: nothing. Alert on the new WARNING lines if you watch for unavailable scores.
- Changed in: #411, #420.

**Replace judges score only the replacements Replace applied.** The type fidelity, relational consistency and
attribute fidelity judges read every pair in the replacement map, including a pair whose entity is nested in another
(Replace replaces the outer span) or whose original is at no entity span. Those pairs were never applied, so the judges
scored text the output does not contain. Now each judge reads only the pairs Replace applied to the row; a row left
with none (fewer than two for relational consistency) passes without a judge call.
- What to do: nothing. Expect judge scores to change only for rows whose map holds such pairs.
- Changed in: #TBD.

**The record display highlights whole words only in its map fallback.** When a Replace row's entities do not place
the substitutes, `display_record()` finds the map's values in the texts. It matched by substring, so "Al" was
highlighted inside "Also" and "Tom" inside "Tomorrow". Now originals are found as whole words with case and accents
folded, and substitutes as whole words spelled as inserted, by the package's matching rule.
- What to do: nothing. Display only; results and scores do not change.
- Changed in: #TBD.

**The coverage judge counts only whole-word literals.** Entity coverage drops a judge-reported value that is not
literally in the original text. It tested a case- and whitespace-folded substring, so "Ann" in "Joanne called" was
kept and then counted as missed. Now the value must occur as a whole word, with case folded and whitespace collapsed
and nothing else normalized (a new internal matching mode, `CASELESS`). A value of at most three characters written
all in uppercase keeps its case, so "ID" is no longer a literal of "show an id" nor "CA" of "in ca now". The whole-word
rule also drops a value glued to a letter or digit, such as "12" in "a12b" or "(555) 123-4567" in "call(555)
123-4567". Values in scripts written without spaces ("田中", Thai names) still match inside a line. The check that a
literal candidate is covered by a detected entity is still token-based, so a candidate inside a longer unspaced or
underscore-joined detected value is still counted as missed.
- What to do: nothing. Expect `entity_coverage` to rise for rows where the judge reported a fragment of a word.
- Changed in: #478.

### Results

**Input columns named like combined Rewrite's round columns are refused.** An input column named after an internal
column plus `__iteration_<n>` (for example `_privacy_qa__iteration_0`) now raises `InvalidInputError`, as the internal
names themselves already did. A name such as `_privacy_qa__iteration_notes` is the caller's own column and is
returned unchanged.
- What to do: rename such a column before the run.

**Nested values in result frames follow one rule.** In `dataframe` and `trace_dataframe`, every nested column the
library produces holds plain JSON types (dict, list, str, int, float, bool, None), keyed by names, never by data.
A missing value and an empty object are both `None`, never NaN, `pd.NA` or `{}`. Nested columns that came back
as pyarrow structs, lists or maps (dtype `struct<...>[pyarrow]` and similar) now hold these Python values, with dtype
`object`; scalar pyarrow columns keep their dtype. A library column with no value in any row, which pyarrow types as
`null`, holds `None` with dtype `object`: for example `_full_rewrite` when no rewrite response was usable. The user columns this affects are
`final_entities`, `judge_evaluation`, `missed_entities`, `detection_invalid_entities`,
`type_fidelity_invalid_replacements`, `relational_consistency_invalid_relations` and
`attribute_fidelity_invalid_entities`. In `trace_dataframe`, the internal columns follow the same rule, and two
values keyed by data become lists of records. `_entity_classification` becomes a list of `{label, classification}`.
`skipped_span_label_counts` in `_replacement_application` becomes a list of `{label, count}` (it was JSON text such as
`"{}"`, and a dict before that), or `None` when no span was skipped. Every frame writes to Parquet and reads back
with the same values; a missing number in a numeric column reads back as NaN, as pandas reads any null double.
`Anonymizer.evaluate()` accepts a result in this shape.
- What to do: `== {}` no longer matches; `is None` and `pd.isna` both work. Read label counts as
  `{r["label"]: r["count"] for r in counts or []}` instead of `json.loads(counts)`, and the entity classification
  the same way with `"classification"`.
- Changed in: #429, #479, and this release.

**Trace frame columns changed.** Internal columns of `trace_dataframe`, whose names start with `_`, were added,
removed, renamed and reordered. For example, `_augmentation_response_format` is new. In `evaluate()` traces, the
judge columns come in a different order. The public columns of each mode, and their order, are unchanged.
- What to do: read trace columns by name, and do not depend on underscore columns.
- Changed in: #319, #422.

**Detection failures have their own step.** A record that fails detection is listed in `failed_records` with step
`detect` and a reason of its own.
- What to do: match on the step. Import `FailedRecord` from `anonymizer.interface.results` or `anonymizer`; its
  defining module moved.
- Changed in: #392, #319, #445.

**Custom-runner `run()` and `preview()` results have no outcomes.** A `replace_runner` or `rewrite_runner` whose class
overrides `run()` keeps the older detect-then-run path. Its `run()` and `preview()` results carry no outcomes, and
`result.outcome(row)` raises `IndexError`. An `evaluate()` result carries one outcome per row, as the next entry
says.
- What to do: use the built-in runners to get outcomes from `run()` and `preview()`.
- Changed in: #319.

**`evaluate()` results report outcomes.** `result.outcome(row)` on an `evaluate()` result no longer raises
`IndexError`. It returns the row's outcome from the evaluated `run()` or `preview()` result, with one advisory per judge
appended. The advisory's `check` and `verifier` name the judge (`coverage`, `rewrite-judge`, `detection-validity`,
`type-fidelity`, `relational-consistency` or `attribute-fidelity`), and its `status` is `passed`, `failed`,
`could_not_assess`, `scored` (the rewrite judge, which has no pass threshold, returned scores) or `not_applicable` (the
rewrite judge skips a row with neither explicit nor latent entities). A judge never changes qualification or release,
so `qualification` and `protected` still say what the run decided. The evaluate frame does not change.
- Matching: judge rows and the run's outcomes are matched to records only by a non-null `_anonymizer_record_id` that
  occurs once in the evaluated result, once among the judge's rows and once among the run's own outcomes. Row order
  and text are never used. A row without an id, or whose id does not occur exactly once in the evaluated result and
  among the judge's rows, cannot be placed: it is `not_assessed` and unprotected, and each judge reads
  `could_not_assess` with cause `unplaced`. A placed row whose id does not occur exactly once among the run's outcomes
  is `not_assessed` and unprotected, but keeps its judges' actual advisories.
  Outcomes are looked up by id, so reordering or filtering the result's rows before `evaluate()` keeps each row's own
  outcome. A result with no outcomes, such as one from a custom runner or one saved before outcomes were kept, gives
  `not_assessed` and unprotected rows with their judges' advisories.
- What to do: a custom `replace_runner` or `rewrite_runner` must keep each row's `_anonymizer_record_id` in the
  trace it returns and in its `evaluate()` output. Every built-in runner does. A row a custom runner gives another
  record's id is reported as that record.
- Changed in: #387.

**`display_record` reads a null metric as "not available".** A null Utility, Leakage or Weighted Leakage Rate (`None`,
NA or NaN) shows "not available". v0.6.0 omitted the metric for `None`, and showed `nan` for NaN and a blank for NA.
- What to do: nothing.
- Changed in: #431.

**Replace previews highlight each substitute where it landed.** `display_record()` places the highlights in the
replaced text from the edits Replace applied. Before, it searched the replaced text for each substitute and could
highlight an earlier occurrence of the same string: in `Kim said Bob left` with `Bob` → `Kim`, it marked the first
`Kim`. It also matched the replacement map case-insensitively, which Replace does not. When those edits do not give
the row's replaced text, such as a replaced text changed after Replace, it still falls back to searching the replaced
text for every exact occurrence of each substitute. The highlights in the original text are unchanged.
- What to do: nothing.
- Changed in: #455.

**Custom workflow results must say which input row they answer.** A result without source positions corresponds to
its input only through unique record IDs. Equal row counts or equal text are no longer enough.
- What to do: a custom detector or runner that drops or reorders rows must keep record IDs or report positions.
- Changed in: #319.

**A reused assessment does not qualify a changed candidate.** An assessment a verifier computed for an earlier
candidate, in an earlier run or earlier in the same workflow, does not mark a changed candidate `met`. A required
check answered by such a verdict reports `stale_assessment`, and the target is `not_met` and withheld; an advisory
check reports `could_not_assess` with cause `stale_assessment`. The next entry states which verdicts count.
- What to do: see the next entry; verifiers make their verdicts with `assess`.
- Changed in: #462.

**A graph SDK verifier reads `assess` and returns what it makes.** Every verifier declares the input
`"assess": "assessor"` (the default inputs of `Operation.verifier` are `{"text": "text", "assess": "assessor"}`)
and returns `assess(satisfied, reason)`. A verifier without that input is rejected when its `Operation` is built,
with `verifier_io`; so is any other operation that reads `assess`, and an output named `assess` raises
`seed_output_reserved`. The `target` seed is the graph's datum.

A verdict counts only if the `assess` of the same verifier call made it. `stale_assessment` means the verdict was
not made by that `assess`: kept from an earlier run, made by another verifier, returned for another check on the same
candidate, or built directly with `Assessment(...)`. A verdict made by the call's `assess`
counts after a copy, a pickle round trip or a trip through a process-pool worker. `assess`
holds a reference to its target, not the target's text.

In `Anonymizer.evaluate()`, the graph run decides whether each judge's verdict counts.

`assess` accepts only `True`, `False` or `None`. Any other value, such as `numpy.bool_(True)`, `1` or `"yes"`, raises
`TypeError`, so the verifier call fails with `raised` and that message.
- What to do: in each custom verifier, declare the `"assess": "assessor"` input and return `assess(ok, reason)`.
  A phase-scoped verifier receives a
  tuple and returns `[a(ok) for a, ok in zip(assess, oks)]`. To call a verifier function outside a run, pass
  `Assessor(target)`. Pass `bool(...)` to `assess` when the verdict comes from numpy or pandas.
- Changed in: #469.

**A declared Record is released whole.** In `anonymizer.graph`, when any member of a Record is withheld, the other
members are withheld too (reason `withheld`; `withheld_by` names the cause). Records with no member in common are
released independently, and an `OutputGroup` that shares a member with a Record is released together with it.
`prepare(..., partial_release=True)` releases each member on its own checks. `run()`, `preview()` and `evaluate()` are
unchanged: each row is its own Record.

- What to do: nothing, unless a graph declares Records and needs per-member release; then pass
  `partial_release=True`.
- Graph SDK additions: `prepare` takes `partial_release=`; a new rejection code `invalid_partial_release`.
- Changed in: #456.

### Caller-held Session

**`session=` on `run` and `preview`.** A `Session` from `anonymizer.graph` keeps substitutes stable across calls.
Under a stable session, `run` and `preview` reject Rewrite and a custom replace runner that overrides `run()`. The
snapshot format is versioned. An incompatible snapshot raises `snapshot_incompatible`.
- Under a stable Session, including the fresh one that `consistency="session"` starts, a value detected under two
  labels can keep one substitute; for such a value, record-mode (default) output is unchanged from v0.6.0.
- What to do: under a stable Session, to see each label's substitute, read `result.replacement_map(row)`, whose
  entries carry each label and its substitute.
- A stable Session changes when `run` or `preview` returns. It takes a new assignment or record-local fallback entry
  only when a returned record's replacement map uses it, and a call that raises leaves the Session and its snapshot
  unchanged. `protect` called directly takes decisions at its own return, from targets whose output is available; a
  target that depends on another target's decision emits it again. In `result.session_changes`, `reused` counts the
  held assignments the returned records rendered: a held assignment that a record replaced with a record-local
  fallback is no longer counted. A new value whose only record shows a `placeholders_composed` placeholder is no
  longer stored or counted in `added`; a later call decides it again. `run` and `preview` raise `session_busy` when
  another call on the same Session is in progress.
- Without a stable session, including `Session()`, a custom replace runner's `run()` is called as before `session`
  existed, so an override with the older signature keeps working. A `run_with_detection()` override must also accept
  `detector` (or `**kwargs`); one that does not raises `InvalidConfigError` before detection (see "Detection
  contract"). An override of the map workflow's `generate_validated_maps()` is rejected in every Substitute mode (see
  "Replace").
- Under a stable session, a custom replace runner is also rejected before detection when it overrides
  `run_with_detection()` or its map workflow's `generate_validated_maps()`, even when the override forwards
  `**kwargs` or `session`, and when the stock method is bound to another object.
- Under a stable session, a value detected under two labels never gets one substitute as a record-local fallback
  under one label and as the shared substitute under the other. The second use gets a placeholder instead, in either
  row order and across calls. Replaying the same rows, when their values all take their shared substitutes, gives
  the same text and snapshot, whatever order the model returns its entries or the detector its rows in; letter case
  follows each value's earliest mention. A call whose earliest spelling of a value differs can get another letter
  case. A row that itself needs a fallback gets a new placeholder on each replay, because fallbacks are not reused.
- `result.replacement_map(row)` entries carry `placeholder`, a token-shape check tied to the entry's label: it is
  true for a substitute shaped like that label's placeholder, such as `[SUBSTITUTE_FIRST_NAME_1]` for `first_name`, in
  any letter case, whether Anonymizer minted it, the session held it, or the model proposed it.
  `result.session_changes` counts only the placeholders minted in the call.
- Changed in: #408.

**Graph SDK additions.** `prepare` and `protect` take `session=`. `PreparedProtection` and `ProtectionResult` gain one
trailing field each. Operation outputs named `session`, `identities` or `record` are rejected, and the subject keys
`by-value` and `substitute-fallback` are reserved.
- What to do: rename an operation output that uses one of these names. This affects `anonymizer.graph` users only.
- Changed in: #408.

### Runtime, logging and telemetry

**Runs are isolated by context and thread.** `run()`, `preview()` and `evaluate()` run in a copy of the caller's
`contextvars` context. Built-in steps run their work on the calling thread. Runs that share one `DataDesigner` no
longer see each other's overrides and can run at the same time.
- What to do: nothing. A context value set inside a custom runner no longer leaks back to the caller.
- Changed in: #321, #319.

**Log lines carry fewer values.** Library log lines omit entity values and record IDs, and give label-level detail
as counts without label names. The warning about duplicate validator aliases names the aliases from your
configuration. The `effective detection scope` line no longer lists label names; read `result.detection_scope`
instead. Per-record failure debug lines are gone; read `result.failed_records`. Two failure warnings, the
workflow-failure warning in the model adapter and the entity coverage judge's "scores may be unavailable" warning,
name the exception class but not its message, because the message can carry record content; backend class names are
shortened to a neutral form.
- What to do: update log parsers.
- Changed in: #319.

**The failure warning lists counts by step and reason.** The warning that counts failed records ends with
`step/reason=count` for each kind of failure, for example `detect/mention_slice_mismatch=1`. v0.6.0 gave only the
total. Only known steps and reason codes are named: any other reason counts under its step alone and any other step
under `other`. Record IDs and values stay out of the line. In the progress lines, a record rejected at `detect` counts
under detection, not under replacement or rewrite.
- What to do: update log parsers.
- Changed in: #432.

**A reply that cannot be parsed names its alias.** The failed record's reason names the column and its model alias,
for example `_augmented_entities (alias gemma-4-26b)`. When the reply stopped at max_tokens, the reason says it was cut
off and gives the alias's limit: `reply could not be parsed into the requested format because it was cut off at
max_tokens 8192; raise its max_tokens`. A reply that did not stop at max_tokens is not called cut off. Log lines still
omit the alias.
- What to do: code that matches the old text `The model output could not be parsed into the requested format` should
  match `could not be parsed into the requested format`.
- Changed in: #463.

**Every record failing on an unparsed reply is no longer a workflow error, in a small batch.** When every record of
a workflow batch fails because its model reply could not be parsed into the requested format, for example a reply cut
off at max_tokens, each record is listed in `failed_records` with the same reason a partly failed batch gives, and one
warning says that all of them failed this way. This applies to a batch small enough that DataDesigner does not shut it
down early; a larger all-failed batch still raises `AnonymizerWorkflowError`. DataDesigner's default early shutdown
stops a run once ten tasks have finished and at least half of the last ten failed. It counts tasks, not records, so
the size depends on the workflow: for entity detection at default settings it is up to four records. With
`disable_early_shutdown=True` there is no limit. A single-record batch whose reply is cut off no longer raises. Any
other failure of every record, such as an invalid API key, an unknown model or an unreachable endpoint, still raises;
so does a mix of causes, except the mix the next entry describes.
- What to do: read `failed_records` instead of catching `AnonymizerWorkflowError` for this case.
- Changed in: #465.

**DataDesigner's early shutdown of a larger all-failed batch still raises.** The two entries around this one give a
failed record per row only for a batch small enough that DataDesigner does not shut it down early. When it does shut a
larger batch down, the run still raises `AnonymizerWorkflowError`: the records the shutdown never reached have no
outcome of their own, and Anonymizer does not invent one. This is unchanged, and now documented in the troubleshooting
guide.
- What to do: to get a failed record per row, set `disable_early_shutdown=True` in `data_designer_run_config`, or run
  fewer records per call.
- Changed in: #TBD.

**Every record failing on an input over the model's context width is no longer a workflow error, in a small
batch.** When the model refuses every record's request because its input exceeds the context width, each record is
listed in `failed_records` with the reason a partly failed batch gives ("The input data exceeds the model's supported
context width"), and one warning says that all of them failed this way. A run of one long Record whose augmenter
request does not fit the model therefore returns a failed record and no longer raises. The early-shutdown limit of
the entry above applies. When some records fail this way and the rest because their replies could not be parsed,
or could not be read for a view of a long record, each is listed with its own reason and the warning names the
causes. An invalid API key, an unknown model, an unreachable endpoint, or any of these causes mixed with one of
those, still raises.
- What to do: read `failed_records` instead of catching `AnonymizerWorkflowError` for this case.
- Changed in: #520.

**A Record too long for one Substitute map request is a failed record, and the request is not sent.** The replacement
map request holds the Record's whole tagged text, and DataDesigner's default (secure) rendering engine refuses to
render a prompt longer than 512,000 characters. Under that engine, each map request now measures every Record's prompt
first, prepared as `keep_template_scalar_strings` says. A Record over the limit is not sent and is listed in
`failed_records` at `replace-map-generation`, with a reason giving the Record's size and the prompt's size in
characters ("Replacement map request too long: … the record is too long for one map request", or "retry request"
when the larger retry request is the one over). Before, such a Record failed with "generation failed", and a call
holding only that Record raised `AnonymizerWorkflowError`. The other Records of the call are sent and released as
before. This holds for Substitute under `"record"` and `"session"` consistency and for Rewrite's replacement map. A
run whose `data_designer_run_config` selects the native rendering engine, which has no length limit, is not measured
and sends the request as before.
- What to do: read `failed_records` instead of catching `AnonymizerWorkflowError` for this case.
- Changed in: #TBD.

**Substitute refuses a substitute that the record's own text already holds outside every detected entity.** When
the model proposes, for one entity, a value that occurs elsewhere in the same record undetected (for example a
surname the detector missed), the entity gets a `[SUBSTITUTE_<LABEL>_<n>]` placeholder instead, and the row stays
`met`. The match is the one the `undetected_value_kept` advisory counts with: case, accents and whitespace folded,
whole words only, with no minimum length; an occurrence inside a detected entity does not count. Under
`consistency="session"` the entity first falls back to the model's own proposal for that record. The placeholders
count under `placeholders_protected`. Before, such a substitute was used, linking the replaced entity to a person or
value the detector missed.
- What to do: nothing; expect a few more placeholders on records where detection missed a value.
- Changed in: #TBD.

**Substitute refuses a substitute that the text of a record missing from detection holds.** When detection fails a
record in a call (for example a long record with a view whose reply could not be read), that record restricts
nothing through its detected values, so another record could be given one of its real identifiers. Its input text
now refuses such a substitute for every other record of the call, by the same folded whole-word match, with nothing
excluded; the entity gets a placeholder and the row stays `met`. A record counts as missing whenever detection did not
return it, whether or not a failure names it; a record that detection returned, or that a preview did not reach, adds
no such refusal. The placeholders count under `placeholders_protected`. A custom `replace_runner` whose `run()`
override receives the detection frame gets the own-text rule but not this one (known limit): that frame holds only
the records detection returned, so the missing records' text does not reach it.
- What to do: nothing.
- Changed in: #TBD.

**Substitute asks once more for a refused substitute before it uses a placeholder, in `"record"` consistency.** When
a record's substitute is refused (it equals a value of the record, holds another record's identifier, alone or beside
another substitute, or occurs in the record's or a missing record's text), the model is asked once more for those
entities, in one request per record that names the refused substitutes as values not to use. The request carries no
refusal reason and no other record's text; its list of values not to use holds only the model's own refused answers. A passing answer is used; otherwise the entity gets the placeholder as before. This request passes the
same prompt-size check; when it is too long, refused, or unreadable, the entities get placeholders and the record is
not failed. So `"record"` runs make at most one more map request per record with a refusal. Under
`consistency="session"` there is no such request (known limit): the fallback to the record's own proposal, then the
placeholder, is unchanged. With measurement on, the `LlmReplaceWorkflow.fold` stage record adds count-only fields:
refused entities by first cause (`substitute_refusals_claims`, `_own_text`, `_missing_row`, `_other`, and
`_overlap`), and `substitute_redraw_requests`, `substitute_redraw_recovered`, `substitute_placeholders_after_redraw`,
`substitute_redraw_skipped_over_limit` and `substitute_redraw_failed`. `substitute_redraw_recovered` counts the
slots whose redraw answer passed; `substitute_placeholders_after_redraw` counts the slots that hold a placeholder in
the end, and is not the refused count minus the recovered one: when the adjacent-identifier rule then moves a
placeholder onto another slot of the same name, it can stay equal to the refused count. The unit differs by mode:
`"record"` counts per slot (one value of the record, with all its spellings and labels); a stable Session counts per
key of its fold (label and folded value), so one value under two labels counts twice there. Under a stable Session,
the placeholders minted after the fold for a substitute that spells another record's identifier beside a neighbour
(cause `composed`) are in no cause field and not in `substitute_placeholders_after_redraw`. So the cause fields add up
to the refused total within each mode, not across modes.
- What to do: expect fewer placeholders in `"record"` mode, and one more model request for each record with a refused
  substitute.
- Changed in: #TBD.

**Measurement records gain graph stages.** With a measurement session active, each run also records the stages
`graph_prepare`, `graph_protect` and `graph_reconcile`, and the Replace stages `ReplacementWorkflow.run` and
`LlmReplaceWorkflow.fold`. These records carry counts and timings only.
- What to do: measurement tooling that expects a fixed set of stages must accept the new ones.
- Changed in: #319, #397.

**The measured leak count uses the package's matching rule.** The `original_value_leak_*` fields of a measurement
record counted an original value found by exact substring with no letter or digit at either edge. They now use the
matcher's folded rule (`MatchMode.FOLDED`), as `AnonymizerResult.leftovers()` does. A case, accent or invisible-format
variant of the value now counts ("acme" for `Acme`), and so does a common word that folds to a detected name ("may"
for `May`). A value followed by a combining mark that continues the word no longer counts ("राम" inside "रामायण").
- What to do: expect different leak counts in measurement records; compare runs from before and after this change
  with care.
- Changed in: #TBD.

**The CLI shows a traceback for a graph rejection.** A `GraphRejection` raised during a CLI command is not turned into
an `Error: ...` line. It ends the command with its traceback, as a wiring fault.
- What to do: scripts that parse CLI errors should also expect a traceback for this error type.
- Changed in: #319.

**`NativeRuntimeSession` is renamed `NativeRuntime`.** `native_runtime()` yields a `NativeRuntime`, exported from `anonymizer`; its `endpoint` field and `create_anonymizer()` are unchanged. v0.6.0 exported it as `NativeRuntimeSession`, and that name is removed.
- What to do: replace `NativeRuntimeSession` with `NativeRuntime` in imports and type annotations.
- Changed in: #489.

### Internal changes

These change no public name and no behaviour for supported input.

- **Unused private code is removed.** The private structured-column subclass in the detection workflow, the adapter
  branch that converted it, and `_resolve_model_providers` in `anonymizer.interface.anonymizer`, which only forwarded
  to `parse_model_providers`. Nothing created the subclass after #305 (#433).
- **Nested cells have one reader.** Six parse functions in `anonymizer.engine.rewrite.parsers` and four hand-written
  replacement-map parsers read cells through `read_cell` and `EntityReplacementMapSchema.from_raw`. The sensitivity
  disposition parser's error message uses the wording of the other parsers (#412).
- **Stages run through one helper.** `run_columns` in `anonymizer.engine.ndd.workflow_utils` derives the seed columns,
  seeds the frame and runs the columns for the Rewrite, evaluation and Replace stages (#411).
- **Character ranges have one type.** Detection, replacement and the leftover checks carry character ranges as `Span`
  and `Spans` (`anonymizer.engine.spans`) instead of raw offset pairs. No behaviour changes for any reachable input
  (#430).
- **The detect step publishes detection evidence.** Beside each target's `mentions`, the detect step publishes an
  internal `evidence` output: the values the detector reported without an accepted span, its latent entries and
  whether it answered with anything. Bound fields expose coverage and supporting reads for kept mentions.

### New public names

These are additions and break nothing.

- `bind` snapshots selected fields from a table or mapping rows. Use `group_by` and `order_by` for ordered
  chunks. Preview selects whole Records. `BoundResult.released` contains only complete protected groups.
  Field diagnostics can contain source text and withheld candidates.
- `bind_traces` selects source paths for Redact or Substitute. Check `TraceResult.withheld` before export.
  Unselected strings remain visible unless explicitly dropped.
- `Anonymizer.execute` runs a composed plan. `Anonymizer.assess` checks detections without generating text.
  Python field callbacks receive `DetectorInput`, `Proposal` or `AssessmentInput`. Substitute requests only
  unresolved values and keeps stock collision and patch verification.
- Use `BoundInput.resolve` for declared subjects, accepted external associations or exact directory matches.
  Integer subject keys use their decimal spelling. Ambiguous matches withhold the Record.
- Python `Rewrite` accepts `evaluator`, `preserve` and `repair`. `RewriteReview` and `RewriteFinding` bind each
  local verdict to one candidate revision. Stock privacy checks still apply. The CLI `--preserve` flag continues
  to describe the privacy goal.
- `result.outcome(row)`, `result.detection_scope` and `result.effective_entity_labels` on `run()` and `preview()`
  results (#319, #385).
- `Substitute(consistency="record" | "session")`. `"record"` is the default and matches v0.6.0. `"session"` keeps one
  substitute per value across the call through a fresh stable Session, and two values never share one (#319, #394,
  #403, #464).
- `DetectedSpan`, `DetectorRow`, `DetectorResult`, `FailedRecord`, `InvalidDetectorResultError` and `TEXT_COLUMN`,
  exported from `anonymizer` for custom detectors (#445).
- `session=` on `run()` and `preview()`, with `Session` from `anonymizer.graph` (#408).
- `anonymizer.graph`, the graph SDK (#319). `prepare` rejects two
  operations with the same flattened name (`duplicate_operation_name`), an operation input that no earlier output or
  seed fills (`unbound_input`), and an input whose kind differs from the value it would receive
  (`input_kind_mismatch`). `Operation` rejects an operation whose inputs or outputs break the verifier rules
  (`verifier_io`). `ProtectionResult.value(target, io)` reads an operation output by handle.
- `result.leftovers(row)` on `run()` and `preview()` results. It returns the counted values of a row as `Leftover`
  records, in the order of the check's `cause`, for auditing; it holds record text. It raises `ValueError` for an
  Annotate result, and for a Rewrite row whose rewritten text is null, which has no output to count. `outcome(row)`
  keeps that row's reasons (#426, #431).
- `result.findings(row)` on `run()` and `preview()` results, and `ReviewFinding`, the `StrEnum` it returns, exported
  from `anonymizer`. A member has a name only. It raises `IndexError` where `outcome(row)` does, and on an Annotate or
  Rewrite result, whose run performs no advisory check (#491).
- `Assessor` in `anonymizer.graph`, the type of a verifier's `assess` input (#469).
- `Leftover`, the type `result.leftovers(row)` returns, and `MatchKey`, the type of its new `key` field, both exported
  from `anonymizer`. `key` is the value's identity under the match mode that produced the `Leftover`, and values with
  the same key are counted as one. It keeps case: in the folded mode `leftovers()` uses, "Alice" and "alice" are
  separate entries, while "José" and "Jose", or " Alice " and "Alice", share a key. Its text depends on the mode and
  is not stable across modes or releases. `Leftover` is new since v0.6.0 and only the library constructs it, by
  keyword, so the field's position (third, after `value`) breaks no caller (#478).
- `LLMValidator`, the config of `Detect.validator`, exported from `anonymizer`.
- `EntityValidator`, `ValidationCandidate` and `EntityDecision`, exported from `anonymizer`, for a caller's own
  validator. With `Detect(validator=MyValidator())`, your `EntityValidator` subclass judges detector and augmenter
  candidates together. It is available only in Python. Config files, the CLI and exported workflows refuse it.
  An omitted or foreign answer keeps the candidate protected; duplicate answers, an exception or a wrong return type
  fail the record. Run metadata gains `detect.validator_kind` (`llm` or `custom`). See "Your own validator" in the
  detection docs (#528).
- `Detect.resolve()`, which returns the `DetectionOptions` detection reads for one call, and
  `anonymizer.interface.workflows` with `DetectionWorkflow`, `DetectionOptions`, `RunContext`, `DetectorResult`,
  `DetectorRow` and `DetectedSpan`, for custom detection workflows (#407, #474).
- `Branch` in `anonymizer.graph`: a per-target choice between workflows made by a selector operation, and
  `ProtectionResult.producer(target, io)` and `ProtectionResult.selections(target)`. A target becomes ready once the
  operations on its own path have settled, but `protect` still dispatches in declared operation order. An arm a target
  did not take is `skipped` in its ledger, and its final candidate and the verifiers that count for it come from the
  path it took. A workflow without a `Branch` runs as before (#477).
- `Repair` in `anonymizer.graph`: a bounded evaluate, decide and repair loop with a replaceable evaluator (an
  operation or a workflow) and a separate `decide` rule. It is expanded once per iteration before anything runs, so
  `prepare` counts the worst case against limits and `request_budget`. The last evaluated candidate qualifies on its
  own iteration's evidence only; reaching the bound never withholds by itself. New `ProtectionResult.iterations()`
  and `exhausted()`, `Attempt.iteration`, `ledger(iterations=True)`, and `InspectionSummary.iterations` and
  `exhausted`, all defaulting to the previous values outside a Repair (#477).

## Pending changes

**Rewrite repair shows the source text when replacement was not ready.** When replacement was not ready for a
record, the repair prompt gave the model the text `nan` as the original instead of the source text. It now gives the
source text, as intended.
- What to do: nothing.
- Changed in: #527.

**Evaluating an evaluation result reports this evaluation's judges.** Calling `evaluate()` on a result that had
already been evaluated could keep earlier judge answers. A stale pass could hide a new miss, a skipped record or a
failed judge, and a stale miss could hide a new pass. For Replace this affected coverage and the Substitute judge
advisories. For Rewrite it affected `judge_evaluation`, `detection_valid` and the `detection-validity` advisory, and
`needs_human_review` stayed set after an earlier coverage miss. Each active judge's answer now comes from the current
call only, and a record a judge did not answer reads as could not assess. `needs_human_review` now follows the current
evaluation's misses while keeping the run's own review flags. A re-evaluation shows only its own
judges: a judge that is not active in the later call, such as detection validity, leaves no earlier advisory or
columns.
- What to do: nothing; evaluating an evaluated result now matches evaluating the original result. A result evaluated
  by an earlier release keeps the review flags that evaluation set; evaluate the original run result again to clear them.
- Changed in: this release.

**The local GLiNER2 server recovers from running out of memory.** A request that ran out of device memory left the
server holding that memory, and later requests could fail until a restart. The server now releases the memory and
answers 503 with a message that says it ran out of memory; only requests batched with it are affected. Other
detection failures answer 500 naming only the error class; invalid input still answers 422.
- What to do: nothing; retry the request, or lower `batch_size`.
- Changed in: #501.

**The local GLiNER2 server keeps each batch within the device's free memory.** It groups text windows by length in model
tokens so each batch fits the memory free when it starts, and splits a window of more than 1024 model tokens of text
into overlapping parts. Text with many model tokens per word (long URLs, identifiers, encoded data) is much less likely
to run out of memory. `batch_size` is now an upper bound. Prose windows stay under the limit and give the same entities,
with scores equal to within rounding. Entities in split windows can differ: on synthetic machine text (hashes,
identifiers, long URLs, with names and emails mixed in) about the same names and every email were found, but about 25%
more low-confidence entities came back on the machine strings themselves, some under different labels, and scores
changed by up to 0.6. `ANONYMIZER_LOCAL_GLINER2_MEMORY_LIMIT` caps the memory the server plans for.
The local server now requires disentangled-flash 1.1.2 or later, so cached server environments rebuild (#441).
- What to do: nothing; on a shared device, set the variable to leave room for other processes.
- Changed in: #505.

**The local GLiNER2 server starts again on a fresh install.** A server environment built after torch 2.16 was
released resolved torch 2.16, which removed `torch.jit.script`. The DeBERTa-v2 model in transformers 4.57 still uses it
when imported, so the server exited during startup with `Unable to start the local GLiNER2 runtime`. The server
environment now requires torch below 2.16. The changed requirements give a new cache key, so cached server environments
rebuild, including broken ones.
- What to do: nothing; start the runtime again. The previous cached environment is no longer used and can be deleted.
- Changed in: #529.

**Substitute no longer withholds a record whose value the model writes with different white space or case.** A
detected value that contains a line break, tab or run of spaces (common in hard-wrapped text), or that the model
wrote with different letter case, came back from the replacement model with one space or another case, did not count
as answering the requested value, and after one retry the record failed at `replace-map-generation` with "Replacement
map incomplete after one retry". The model's original now answers a requested value when the two are the same under
the fold that already gives case and white-space variants of a value one substitute; the map keeps the requested
spelling, so the span is still found. One entry answers every requested spelling of that value. Rewrite's replacement
map matches the same way under the same label.
- What to do: nothing; rerun records withheld this way.

**Results keep the input's index.** `run()` and `preview()` kept the input's index only for Redact, Annotate or Hash
with a custom detector that returned it; every other path, including the built-in detector, returned 0..n-1 with no
name. `dataframe` and `trace_dataframe` now keep the input's index labels and name,
through `evaluate()`. A failed record's label is absent, so a default-index input whose second row fails returns
`[0, 2]`. `outcome(row)`, `replacement_map(row)`, `leftovers(row)` and `display_record(index)` still take a row
position, not an index label.
- What to do: drop any `reset_index` or `set_axis` you added to realign results with the input. Join on the index
  only when its labels are unique; with repeated labels, set `AnonymizerInput.id_column` and join on that column,
  which `dataframe` keeps (in-memory records keep their `id` column).

**The augmenter proposes values; Anonymizer finds them, and the validator judges them.** The augmenter now returns
a value and a label per entity, with the text right before and after one occurrence of the value
(`{"entities": [{"value": ..., "context_before": ..., "context_after": ..., "label": ...}]}`), each distinct pair once;
the reason field and the correction request for an ungrounded suggestion are gone, and the context no longer chooses
occurrences. Anonymizer finds every occurrence of a value: as written, as a whole word; else as the start of a slightly longer word, taken whole
("Ann" in "Anna"); else up to Unicode normalization form and kind of space. Case and accents are never folded. A value
found as a whole word is also found where a particle of one to three characters, shorter than the value, is attached
("Aysenin", "ודני"), with the span over the value only. A value none of these finds is not located and costs no
request. The augmenter now runs before validation, and its
occurrences are validated in the same pass as the detector's; an occurrence at the same span and label as a detector
or regex candidate takes that candidate's decision. Items with an empty value, or a label that is reserved, excluded,
regex-only, (with `entity_labels` set) unlisted, or not configured and not made of letters, digits and underscores, are
dropped instead of failing the response. An item with an empty, whitespace-only or missing label makes the whole
response malformed: it is retried under the run's restart and correction limits (restarts stop early after two
conversations in a row are cut off at `max_tokens`), and then the record fails at entity detection.
- The LLM validator defaults to `"protect"`. Set `Detect(augmenter_values="validate")` to let it decide every
  augmenter value.
- Changed in: #486.

**A person-name label from the augmenter is mapped to a name class.** An augmenter label outside your labels such
as `full_name`, `person_name`, `personal_name`, `person`, `korean_name`, `given_name` or `forename` is read as
`first_name`, and `family_name` or `surname` as `last_name`, before validation. A label you configure, allow or
exclude, or a regex-only label, is kept as written, and a label is mapped only to a name class in your labels. A whole
name such as a Korean name written without a space goes to `first_name` because it cannot be split reliably. These
labels now count as a known class: under `"protect"`, such a value found exactly as
written and context-verified is protected, so a validator drop no longer releases it; with `"validate"` the validator
still decides, seeing `first_name` or `last_name`. This applies to every script: a two-word Latin name labelled
`full_name` becomes one `first_name` span, and Redact, Annotate and Hash write its label as `first_name`
(Redact's default token is `[REDACTED_FIRST_NAME]`).
- What to do: if you read the label of a full-name span, expect `first_name` rather than `full_name`; to keep a
  `full_name` label, add it to `entity_labels`, and to drop such values, add the label to `excluded_entity_labels`.
- Changed in: #486.

**`Detect.augmenter_values` chooses what a validator drop does to an augmenter value.** `augmenter_values` is unset by
default. It resolves to `"protect"` with the LLM validator and `"validate"` with your own `EntityValidator` (#528).
`"protect"` keeps a value found exactly as written with one of the effective labels, under the augmenter's label, when the
validator drops it, provided the context of one of its items is exactly the text right before and after one of its
occurrences (both contexts empty verify only a value that is the whole text); a relabel still applies, and a relabel
to an out-of-scope label keeps the augmenter's label. `"validate"` lets the validator decide every augmenter value.
Values found only as part of a longer word or by normalization, occurrences with a particle attached, values whose
context matches none of their occurrences (a lowercase "will" written with the context of a name "Will"), and labels
the augmenter made up, are validated under both; a context that does not match is not asked for again. The
setting is reported in `result.detection_scope` and is `--augmenter-values` on the CLI. Any other value is rejected
when `Detect` is built.
- Set `augmenter_values` explicitly to override either default.
- Changed in: #486.

**An augmenter value that cannot be found in the text is reported, not dropped silently.** A row from the built-in
detector whose augmenter proposed a value that no locating rule found (and that is not a detector value) keeps its
outcome and gains the advisory `augmenter_unlocated` (Replace, every strategy) or `needs_human_review=True` with the
same advisory (Rewrite, passthrough rows included). The cause gives the count and the configured labels, counting a
label the model made up as "other" without naming it, and never the values. A custom `rewrite_runner` that overrides
`run()` gets only the review flag, no advisory.
- What to do: review flagged rows; the value may remain in the output.
- Changed in: #486.

**Augmenter trace columns removed.** `_augmentation_attempts`, `_augmentation_admission_results` and
`_augmented_candidates` are gone from `result.trace_dataframe`. `_augmented_entities` now lists each proposed pair
with its placement (`located`, `known`, `unlocated`), locating rule and occurrence count, whether the context of a
value found as written matched (`context_verified`), and counts dropped items.
- What to do: read `_augmented_entities` and `_admission_results` instead.
- Changed in: #486.

**Rewrite no longer releases a replaced value followed by an accent and a joiner.** A value marked for replacement
that the response kept with a combining accent and then a zero-width joiner after it (for example `Jose`, U+0301,
U+200D) was not counted as left in the text, so the record was released as protected. It is now counted, and the
record fails `replacements_applied` like any other value left in place. Replace's advisory leftover count uses the
same rule.
- What to do: nothing; records that were released this way now fail and are withheld.

**`assemble_regions` reads an iterator of regions once.** `ProtectionResult.assemble_regions` given a generator or an
iterator (such as `DataFrame.itertuples()`) returned the source text unchanged, as if protected, and did not reject a
failed target. It now assembles and rejects as it does for a list.
- What to do: nothing; check any output assembled from an iterator before this fix.

**A released graph target whose final text is its source text can be composed.** When no operation on a target's
path outputs `text` (a verifier-only workflow, or an empty `Branch` arm), `protected` released the source text but
`available` was false, so `compose`, `reconstruct` and `assemble_regions` refused the target as `unavailable_input`
and `content()` gave `None`. Such a target is now available, and every read returns its source text, once it is
released. A target that is not released stays unavailable, so its source text is never returned (#477).
- What to do: nothing; reads that raised `unavailable_input` for these released targets now succeed.

**Composing a copy of a graph target returns the graph's own text.** When no operation on a target's path outputs
`text`, `compose`, `reconstruct` and `assemble_regions` given a copy of the target with changed text (for example
`dataclasses.replace(target, text=...)`) returned the copy's text, which no verifier checked. They now return the
text the graph was built with (#506).
- What to do: nothing; pass the target the graph was built with.

**A graph target that needed a repair does not update the Session.** A target that entered a repair round of any
`Repair` contributes no decisions to the Session, from any step before, inside or after the loop; its substitutes are
decided again on a later call. A target that passed without a repair round, a workflow without a `Repair`, and a
target withheld without entering a round (it keeps its decisions, in operation order) are unchanged. No built-in mode
builds a `Repair`: built-in Replace, Rewrite and evaluate use a Session without a graph `Repair`, so they are
unaffected (#477).
- What to do: nothing; a later call decides these substitutes again.

**Rejected detector results and record inputs no longer print record text.** `InvalidDetectorResultError` names a
malformed span by its position, field and type (for example `span 0: score is float32`) instead of printing the span,
and names an unknown record id by its type. Validation errors from `TextRecord`, `TextRecordsInput` and a latent entity
hold no input (see "Validation errors hold no input"), and the error for a malformed local GLiNER entity no longer
includes the input value.
- What to do: find the rejected span by its position in the row; scores must still be `int` or `float`.

**Validation errors hold no input.** A `ValidationError` from `AnonymizerConfig`, `Detect`, `Rewrite`, `PrivacyGoal`,
`Substitute`, `Redact`, `Annotate`, `Hash`, `RegexLimits`, `BuiltinRegex`, `RegexRule`, `AnonymizerInput`, `TextRecord`,
`TextRecordsInput`, `EvaluateConfig`, `NativeGliner`, `GlinerEndpoint` or a latent entity holds no input, whether raised
on construction, `model_validate`, `model_validate_json`, `model_validate_strings`, assignment to a frozen field, or
validation as a field of another model. Its `input` is None in `errors()` and `json()`, and its text, `repr`, `args` and
pickled form hold none of the values given. Before, `str()` hid the input but `errors()`, `json()` and a pickled error
kept it, and assigning a frozen field kept the assigned value, a Hash key included; `NativeGliner` and `GlinerEndpoint`
printed the input in `str()` too, and an endpoint URL can hold credentials, so `GlinerEndpoint`'s `repr` and `str` no
longer show its `url`. The error still names fields, list positions and mapping keys, an unknown field's name among
them; a message may name an entity label, a template placeholder, or the input path or URL scheme. A Redact template
that does not render no longer quotes the template in its message. JSON that does not parse is covered for these
classes' own `model_validate_json`, not when given to a `TypeAdapter` or another model (#494).
- What to do: code that read `input` from these errors should use the value it passed.

**DataDesigner warnings no longer print the rejected model reply.** A DataDesigner warning about a reply that failed
validation, shown on the library's stderr handler, quoted pydantic's `input_value=...`, which holds entity values and
labels from the reply. The warning is still shown once per failure, with that input replaced by `input_value=<omitted>`;
the same applies to a traceback logged with it.
- What to do: nothing; read the record's reason in `failed_records`.

**Model config errors no longer print the entry or the line.** A `model_configs` YAML string that YAML could not
read raised PyYAML's error, which quotes the offending line (for example an `api_key` line); a `model_configs` file
raised DataDesigner's `InvalidFileFormatError`, which quotes a tag or alias token from the file; and an entry that did
not validate raised pydantic's `ValidationError`, which quotes the entry's values. All now raise a `ValueError` (an
`InvalidConfigError` from `Anonymizer()`) that gives the file name for a file, the line and column where the problem
starts and the YAML error class, or each field path and its problem: pydantic's message, or a validator's own message
when it holds none of the values in the entries (otherwise its error type, such as `value_error`), for example
`Invalid model config: inference_parameters: temperature defined in model config must be between 0.0 and 2.0` or
`Invalid model config: model: Field required; api_key: Extra inputs are not permitted`. None of these errors carries
the original as its cause or context. `model_providers`, as a YAML string or file, follows the same rules: a YAML
error gives the position and error class, and an invalid provider entry raises `Invalid model provider: ...` with
field paths only. A `model_providers` string that is not a file path is now read as YAML, including a one-line flow
mapping; every such string raised an `AttributeError` before. An empty `model_configs` or `model_providers` file
raises a `ValueError` (an `InvalidConfigError` from `Anonymizer()`) instead of DataDesigner's `InvalidConfigError`,
which `Anonymizer()` did not wrap. A `model_providers` path that does not exist raises
`FileNotFoundError("Config file not found: ...")` instead of DataDesigner's `InvalidFilePathError`.
- What to do: code that caught `yaml.YAMLError`, or DataDesigner's `InvalidFileFormatError`, `InvalidConfigError` or
  `InvalidFilePathError`, or pydantic's `ValidationError` from these calls should catch `ValueError` or
  `FileNotFoundError` (or `InvalidConfigError` from `Anonymizer()`).

**`InvalidDetectorResultError` names a row by position, not by record id.** A malformed row was named as
`record '<id>'`, and an id answered or failed twice was quoted, although a detector may put record text in the id.
The error now names `DetectorResult.rows[i]` or `DetectorResult.failed[i]`, for example
`DetectorResult.rows[0] has a malformed span 0: start is float`, and an id answered or failed twice is reported at the
later entry's position.
- What to do: find the row or failure by its position in the result.

**A YAML error in a `--config` file no longer prints the offending token.** A value that YAML reads as a tag or an
alias (one starting with `!`, `!!` or `*`, such as a hash key placed in the file) was quoted in the error. The error
now names the file, line and column and a fixed description of the problem, and prints nothing from the file.
- What to do: nothing; open the file at the line and column given.

**A custom detector, map workflow or runner can no longer move results between records.** `run()` and `preview()`
pass a `detection_workflow`, a caller's map workflow and a caller's Replace or Rewrite
runner `run()` a copy of their input frame, and place
what they return by record id against the frame as it was before the call. A workflow that sorted, dropped or
overwrote rows of the frame in place could put one record's spans or replacement map on another record, or lose a
record without a failure. A record the workflow does not answer now fails with `dropped_output` at its step
(`detect` or `substitute-map`; a preview checks only the records it asks a map for), a record answered by more than
one map row fails the same way, and a record a runner leaves out fails with `unplaced_output` at `replace` or
`rewrite`.
- What to do: return results named by record id; do not rely on changes made to the input frame. The copy costs one
  extra copy of the input frame's columns per call.

**A mention on a copy of a target is checked against the target's text.** `ProtectionGraph` and an operation's returned
mentions checked a mention's span against the text of the datum it named. A copy of a target (for example from
`dataclasses.replace`) equals the target but may carry other text, so a span that did not match the target's text
passed. Spans are now checked against the graph's own target, and accepted mentions name that target.
- What to do: nothing; mentions that were accepted on a copy with different text now fail with `mention_slice_mismatch`.

**A CSV file with a NUL byte is refused.** pandas' CSV reader ends a field at a NUL byte, so an id could read as
another row's id and a text cell was silently cut short. `run()`, `preview()` and the CLI now raise
`InvalidInputError` naming the column and the 1-based row (not the value) when a local CSV file holds a NUL byte.
Checking a file without one reads it once more as bytes: about 25 ms on a 187 MB clean file, against about 1,070 ms
to parse it. Remote CSV sources are not checked.
- What to do: remove the NUL bytes from the file, or supply the data as Parquet.

**A mis-cased Hash key field no longer reaches the validation error.** `Hash` given its key under another spelling
(`Key`, `KEY`, `key ` with a space) raised a model-level `ValidationError` whose `errors()`, `json()` and pickled form
held the key. The error is now raised on the `key` field without the input, and says the field is spelled `key`.
- What to do: name the field `key`; code that read the missing-key error at the model level finds it on `key`.

**Rows with a repeated index label and the same text keep their own record ids.** Without an `id_column`, the
generated record id hashed each row with its index label, so two equal rows under one label (for example a Parquet
file saved with a repeated index) shared an id, and a custom replacement runner's result dropped both as
`unplaced_output`. The id now hashes the row's position; ids on a default `RangeIndex` are unchanged.
- What to do: nothing; set `id_column` to name records yourself.

**A text column named like an internal column is renamed.** A CSV or Parquet text column named like a column the
pipeline uses internally, such as `_replacement_application`, made `run()` and `preview()` fail with an
`AttributeError`. The text column is now renamed with the `__input` suffix, like a column that carries an output
column's name, and the output columns are named after the renamed column.
- What to do: read the output columns under `<name>__input`, or rename the text column.

**A Session stays loadable when accepting decisions is interrupted.** A `protect()` call interrupted while the Session
accepted its decisions (for example by Ctrl-C) left slots newer than the Session's revision, and
`SessionSnapshot.from_bytes` then rejected every later snapshot with `snapshot_incompatible`. The Session now takes
the whole call's decisions or none.
- What to do: nothing; a snapshot saved after such an interrupt can be dropped and taken again.

**The augmenter's response limit follows `max_tokens` set in `extra_body`.** DataDesigner sends a `max_tokens` given
in the provider's or the model's `extra_body` in place of `inference_parameters.max_tokens`, but detection sized its
response limit, and named the limit in a cut-off failure, from `inference_parameters.max_tokens` alone. A valid
response longer than that smaller limit failed as unparseable. Both now use the value the request carries.
- What to do: nothing.

**Entity validation stops sending a row's queued requests after one fails.** When one validation request for a row
failed (for example with an invalid API key), the row's other queued requests were still sent before the row was
dropped. Requests already in flight finish; queued ones are no longer sent.
- What to do: nothing; a failing provider now receives fewer requests.

**Fewer augmenter requests when a value repeats.** The JSON schema sent to the augmentation model now requires
`context_before` and `context_after` (empty strings allowed). A model held to the schema left them out, and a value
that occurs more than once in the text cannot be placed without them, so each such response was sent back for
correction. Output unchanged on the models measured.
- What to do: nothing.

**An unanswered Rewrite privacy question is asked again.** When the privacy evaluation omits a question or answers it
with null, one more request asks only those questions before the row is scored. Only a question still unanswered is
scored as leaked and, in the final round, withholds the row. The second request does not count toward the early stop,
and a stopped step does not refuse it.
- Cost: one more privacy request, with its retries, for each evaluation that leaves a question unanswered.
- What to do: nothing; fewer rows are withheld for an unanswered question.

**A kept Rewrite row without text names its failed step.** The outcome's reason is `disposition_unavailable`,
`rewrite_unavailable` or `repair_unavailable` instead of `raised`. An exception your own step returns still gives
`raised`.
- What to do: code that matched `raised` for these rows matches the three codes instead.

**The detector reads a long record in views.** A record longer than `Detect.detector_view_chars` (new, default 8000
characters, at least 1000, or `None`) is read by the entity detector in views of at most that size, one detector call
each, instead of one call over the whole text. Neighbouring views overlap by a tenth of the view size, rounded up, so a
value shorter than a fifth of the view size is read whole by at least one view; the spans are moved back to record
offsets and merged into one detector result before validation. With several views, a reply that is not valid detector
output is asked again once, and the record fails at the detector step if it is invalid again, also when every record
in the run fails this way; the failed record holds no record text. Model errors (timeouts, rate limits, authentication) are handled as for any detector call, and a retry after one
calls every view of the record again. A record at
or under the view size makes one detector call, as before, and its failures are handled as before.
- What to do: nothing. A record of N characters now costs about N / (0.8 x `detector_view_chars`) detector calls.
  Raise `detector_view_chars` for a detector that reads longer text well, or set it to `None` to send every record
  whole, in which case the detector's own input limits apply.
- Changed in: #520.
