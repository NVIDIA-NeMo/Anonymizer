# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only outcome links use the bound producer publication, even when its targets later fail."""

from __future__ import annotations

import gc
import logging
import weakref
from collections.abc import Iterator, MutableMapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

import pytest

from anonymizer import graph
from anonymizer.engine.graph_core.authoring import ASSESSOR, DATUM, MENTIONS, TEXT, Refusal
from anonymizer.engine.graph_core.execution import protect_with_outcome_errors
from anonymizer.engine.graph_core.outcomes import (
    OutcomeCoverage,
    OutcomeNeed,
    OutcomePort,
    OutcomeProjection,
    OutcomeRuntimeError,
    ProducedOutcome,
    ProducerOutcomes,
    consume_outcomes,
    produce_outcomes,
)
from anonymizer.engine.graph_core.public_kernel import register_kind

RETURNED = OutcomeCoverage.RETURNED
FINDINGS = register_kind("outcome-link-findings", lambda v: isinstance(v, tuple))


def _data(*texts: str) -> graph.ProtectionGraph:
    scope = graph.GraphScope()
    targets = tuple(scope.datum(text) for text in texts)
    return graph.ProtectionGraph(scope, targets, records=tuple(scope.record((target,)) for target in targets))


def test_phase_and_target_consumers_share_a_frozen_projection_of_failed_targets() -> None:
    data = _data("refused", "raised", "first survivor", "second survivor", "omitted", "failed directly")
    refused, raised, first, second, omitted, failed_directly = data.targets
    port: OutcomePort[str] = OutcomePort("claims", RETURNED)
    reduced: list[tuple[graph.Datum, ...]] = []
    count_reads: list[int] = []
    delivered: list[frozenset[str]] = []

    def detect(target: tuple[graph.Datum, ...]) -> list[ProducedOutcome[str] | BaseException | None]:
        returned = {
            refused: ProducedOutcome((Refusal("withheld"),), "claim on refused target"),
            omitted: None,
            failed_directly: ValueError("no admitted facts"),
        }
        return [returned.get(datum, ProducedOutcome((), f"claim on {datum.text}")) for datum in target]

    def gate(text: str) -> str:
        if text == "raised":
            raise ValueError("intervening failure")
        return text

    def reduce(outcomes: ProducerOutcomes[str]) -> frozenset[str]:
        reduced.append(tuple(outcomes))
        with pytest.raises(TypeError):
            cast(MutableMapping[graph.Datum, str], outcomes)[refused] = "changed"
        return frozenset(outcomes.values())

    def candidate(text: tuple[str, ...], restricted: frozenset[str], raw: ProducerOutcomes[str]) -> tuple[str, ...]:
        delivered.append(restricted)
        assert text == (first.text, second.text)
        assert raw[refused] == "claim on refused target"
        assert raw[raised] == "claim on raised"
        assert omitted not in raw and failed_directly not in raw
        return ("replacement",) * len(text)

    def count(raw: ProducerOutcomes[str]) -> int:
        count_reads.append(len(raw))
        return len(raw)

    def verify(text: str, assess: graph.Assessor, restricted: frozenset[str], outcome_count: int) -> graph.Assessment:
        delivered.append(restricted)
        assert {"claim on refused target", "claim on raised"} <= restricted
        assert outcome_count == 4
        return assess(text not in restricted)

    producer = produce_outcomes(
        graph.Operation.phase_scoped("detect", detect, {"target": DATUM}, {"mentions": MENTIONS}), port
    )
    projection = OutcomeProjection(port, reduce)
    need = OutcomeNeed(projection, RETURNED)
    generate = consume_outcomes(
        graph.Operation.phase_scoped("candidate", candidate), restricted=need, raw=OutcomeNeed(port, RETURNED)
    )
    verifier = consume_outcomes(
        graph.Operation.verifier(
            "verify", verify, {"text": TEXT, "assess": ASSESSOR}, checks=("restricted",), subject=("text",)
        ),
        restricted=need,
        outcome_count=OutcomeNeed(OutcomeProjection(port, count), RETURNED),
    )
    workflow = graph.Workflow(
        "w", (producer, graph.Operation("gate", gate), generate, verifier), requires=("restricted",)
    )
    prepared = graph.prepare(data, workflow)
    assert reduced == delivered == count_reads == []
    for _ in range(2):
        result = graph.protect(prepared)
        assert result.protected == {first: "replacement", second: "replacement"}
        assert result.outcome(refused).reason == "withheld"
        assert result.outcome(raised).reason == "raised"
        assert result.outcome(omitted).reason == "missing_output"
        assert result.outcome(failed_directly).reason == "raised"
        assert result.value(refused, "mentions", "detect") is None
        for datum in data.targets:
            assert result.value(datum, "restricted") is None
            assert result.value(datum, "raw") is None
    assert reduced == [(refused, raised, first, second)] * 2
    assert count_reads == [4, 4]
    assert len(delivered) == 6
    assert delivered[0] is delivered[1] is delivered[2]
    assert delivered[3] is delivered[4] is delivered[5]
    assert delivered[0] is not delivered[3]


def _producer(
    name: str, port: OutcomePort[str], claim: str = "claim", calls: list[str] | None = None
) -> graph.Operation:
    def run(text: tuple[str, ...]) -> tuple[ProducedOutcome[str], ...]:
        if calls is not None:
            calls.append(name)
        return tuple(ProducedOutcome(name, claim) for _ in text)

    return produce_outcomes(graph.Operation.phase_scoped(name, run, outputs={"marker": TEXT}), port)


def test_same_name_ports_and_ordinary_writes_cannot_shadow_the_bound_port() -> None:
    data = _data("a")
    (target,) = data.targets
    first: OutcomePort[str] = OutcomePort("claims", RETURNED)
    later: OutcomePort[str] = OutcomePort("claims", RETURNED)

    def consume(marker: str, raw: ProducerOutcomes[str]) -> str:
        return f"{marker} {raw[target]}"

    reader = consume_outcomes(graph.Operation("consumer", consume, {"marker": TEXT}), raw=OutcomeNeed(first, RETURNED))
    steps = (_producer("first", first, "from first"), _producer("later", later, "from later"), reader)
    result = graph.protect(graph.prepare(data, graph.Workflow("w", steps)))
    assert result.value(target) == "later from first"
    assert result.value(target, "raw") is None


@pytest.mark.parametrize(
    ("case", "code"),
    [
        ("missing", "outcome_producer_missing"),
        ("same_name", "outcome_producer_missing"),
        ("ambiguous", "outcome_producer_ambiguous"),
        ("after", "outcome_producer_order"),
        ("collision", "outcome_argument_collision"),
        ("scope", "outcome_producer_scope"),
        ("signature", "outcome_callback_signature"),
        ("arm", "outcome_topology_unsupported"),
    ],
)
def test_outcome_metadata_is_checked_before_any_effect(case: str, code: str) -> None:
    data = _data("a")
    calls: list[str] = []

    def retrieve() -> tuple[str, ...]:
        calls.append("retrieve")
        return ()

    (target,) = data.targets
    context = graph.ContextScope(target, (graph.ContextSource("retrieval", retrieve, max_items=1),))
    data = graph.ProtectionGraph(data.scope, data.targets, context=(context,))
    port: OutcomePort[str] = OutcomePort("claims", RETURNED)

    def produce(text: tuple[str, ...]) -> tuple[ProducedOutcome[str], ...]:
        calls.append("produce")
        return tuple(ProducedOutcome(s, "claim") for s in text)

    def consume(text: str, **_: Any) -> str:
        calls.append("consume")
        return text

    producer = produce_outcomes(graph.Operation.phase_scoped("producer", produce), port)
    reader = consume_outcomes(
        graph.Operation("reader", consume), **{"text" if case == "collision" else "raw": OutcomeNeed(port, RETURNED)}
    )
    steps: tuple[graph.Operation | graph.Workflow | graph.Branch, ...] = (producer, reader)
    match case:
        case "missing":
            steps = (reader,)
        case "same_name":
            steps = (_producer("imposter", OutcomePort("claims", RETURNED)), reader)
        case "ambiguous":
            steps = (producer, _producer("duplicate", port), reader)
        case "after":
            steps = (reader, producer)
        case "scope":
            steps = (produce_outcomes(graph.Operation("producer", consume), port), reader)
        case "signature":

            def wrong_argument(text: str) -> str:
                return text

            steps = (
                producer,
                consume_outcomes(graph.Operation("reader", wrong_argument), raw=OutcomeNeed(port, RETURNED)),
            )
        case "arm":
            selector = graph.Operation("pick", lambda **_: "take", outputs={"arm": "arm"})
            branch = graph.Branch("branch", selector, {"take": graph.Workflow("arm", (producer, reader))})
            steps = (branch,)
    with pytest.raises(graph.GraphRejection) as rejected:
        graph.prepare(data, graph.Workflow("w", steps))
    assert rejected.value.code == code
    assert calls == []


@pytest.mark.parametrize("wrapped", [False, True])
def test_bad_publication_blocks_every_consumer_instead_of_omitting_claims(wrapped: bool) -> None:
    data = _data("a", "b")
    port: OutcomePort[str] = OutcomePort("claims", RETURNED, check=lambda value: isinstance(value, str))
    calls: list[str] = []

    def produce(text: tuple[str, ...]) -> tuple[ProducedOutcome[str], ProducedOutcome[int] | str]:
        return ProducedOutcome(text[0], "claim"), ProducedOutcome(text[1], 123) if wrapped else text[1]

    def consume(text: str, raw: ProducerOutcomes[str]) -> str:
        calls.append(text)
        return raw[data.targets[0]]

    producer = produce_outcomes(graph.Operation.phase_scoped("producer", produce), port)
    reader = consume_outcomes(graph.Operation("reader", consume), raw=OutcomeNeed(port, RETURNED))
    errors: list[tuple[int, int, Exception]] = []
    prepared = graph.prepare(data, graph.Workflow("w", (producer, reader)))
    observed = protect_with_outcome_errors(prepared, on_error=lambda n, u, error: errors.append((n, u, error)))
    assert calls == []
    assert [row.reason for row in observed.outcomes] == ["invalid_output", "invalid_output"]
    assert [(n, u) for n, u, _ in errors] == [(0, 0), (0, 1)]
    assert all(isinstance(error, OutcomeRuntimeError) and error.__traceback__ is None for _, _, error in errors)


def test_unread_port_unwraps_outputs_without_freezing() -> None:
    data = _data("a")
    calls = []

    def freeze(value: str) -> str:
        calls.append(value)
        return value

    port = OutcomePort("claims", RETURNED, freeze=freeze)
    result = graph.protect(graph.prepare(data, graph.Workflow("w", (_producer("producer", port),))))
    assert result.value(data.targets[0], "marker") == "producer"
    assert calls == []


def test_cancellation_prevents_projection_and_next_invocation_gets_fresh_values() -> None:
    data = _data("a")
    port: OutcomePort[str] = OutcomePort("claims", RETURNED)
    token = graph.CancelToken()
    reductions = []

    def gate(text: str) -> str:
        token.cancel()
        return text

    def reduce(values: ProducerOutcomes[str]) -> str:
        reductions.append(values[data.targets[0]])
        return reductions[-1]

    def read(text: str, value: str) -> str:
        return f"{text} {value}"

    gate_operation = graph.Operation("gate", gate)
    reader = consume_outcomes(
        graph.Operation("reader", read), value=OutcomeNeed(OutcomeProjection(port, reduce), RETURNED)
    )
    prepared = graph.prepare(data, graph.Workflow("w", (_producer("producer", port), gate_operation, reader)))
    assert graph.protect(prepared, cancel=token).outcome(data.targets[0]).terminal == "cancelled"
    assert reductions == []
    assert graph.protect(prepared).value(data.targets[0]) == "a claim"
    assert reductions == ["claim"]


@dataclass(frozen=True)
class _Claim:
    value: str


def test_linked_callback_failure_does_not_retain_host_values_in_the_result() -> None:
    data = _data("a")
    port: OutcomePort[_Claim] = OutcomePort("claims", RETURNED)
    payload_refs: list[weakref.ReferenceType[_Claim]] = []

    def produce(text: tuple[str, ...]) -> tuple[ProducedOutcome[_Claim], ...]:
        claim = _Claim("private facts")
        payload_refs.append(weakref.ref(claim))
        return tuple(ProducedOutcome(s, claim) for s in text)

    def consume(text: str, rows: ProducerOutcomes[_Claim]) -> str:
        raise ValueError(text, rows[data.targets[0]])

    producer = produce_outcomes(graph.Operation.phase_scoped("producer", produce), port)
    reader = consume_outcomes(graph.Operation("reader", consume), rows=OutcomeNeed(port, RETURNED))
    result = graph.protect(graph.prepare(data, graph.Workflow("w", (producer, reader))))
    gc.collect()
    assert result.outcome(data.targets[0]).reason == "raised"
    assert result.state.history[-1].error is None
    assert payload_refs[0]() is None


def test_freezer_snapshots_payload_before_later_mutation() -> None:
    data = _data("a")
    (target,) = data.targets
    port: OutcomePort[Sequence[str]] = OutcomePort("claims", RETURNED, freeze=tuple)
    source = ["original"]

    def produce(text: tuple[str, ...]) -> tuple[ProducedOutcome[Sequence[str]], ...]:
        return tuple(ProducedOutcome(s, source) for s in text)

    def mutate(text: str) -> str:
        source.append("later")
        return text

    def consume(text: str, raw: ProducerOutcomes[Sequence[str]]) -> str:
        assert raw[target] == ("original",)
        return text

    producer = produce_outcomes(graph.Operation.phase_scoped("producer", produce), port)
    reader = consume_outcomes(graph.Operation("reader", consume), raw=OutcomeNeed(port, RETURNED))
    result = graph.protect(
        graph.prepare(data, graph.Workflow("w", (producer, graph.Operation("mutate", mutate), reader)))
    )
    assert result.value(target) == "a"
    assert source == ["original", "later"]


def test_failed_projection_runs_once_and_facade_hook_receives_sanitized_errors() -> None:
    data = _data("a", "b")
    port: OutcomePort[str] = OutcomePort("claims", RETURNED)
    calls = []

    def bad_reduce(values: ProducerOutcomes[str]) -> int:
        calls.append("reduce")
        raise ValueError(values)

    def consume(text: str, value: int) -> str:
        calls.append("consume")
        return str(value)

    projection = OutcomeProjection(port, bad_reduce)
    reader = consume_outcomes(graph.Operation("reader", consume), value=OutcomeNeed(projection, RETURNED))
    prepared = graph.prepare(data, graph.Workflow("w", (_producer("producer", port), reader)))
    errors: list[tuple[int, int, Exception]] = []
    result = protect_with_outcome_errors(prepared, on_error=lambda n, u, error: errors.append((n, u, error)))
    assert calls == ["reduce"]
    assert [outcome.reason for outcome in result.outcomes] == ["raised", "raised"]
    assert [(n, u) for n, u, _ in errors] == [(1, 0), (1, 1)]
    assert all(isinstance(error, OutcomeRuntimeError) and error.__traceback__ is None for _, _, error in errors)
    assert all(entry.error is None for entry in result.state.entries)


def test_facade_hook_preserves_exact_linked_callback_error() -> None:
    data = _data("a", "b")
    port: OutcomePort[str] = OutcomePort("claims", RETURNED)
    first_error = ValueError("original")
    second_error = TypeError("retained exactly")

    def produce(text: tuple[str, ...]) -> tuple[Exception, ProducedOutcome[str]]:
        return first_error, ProducedOutcome(text[1], "claim")

    def consume(text: str, raw: ProducerOutcomes[str]) -> str:
        assert tuple(raw.values()) == ("claim",)
        raise second_error

    producer = produce_outcomes(graph.Operation.phase_scoped("producer", produce), port)
    reader = consume_outcomes(graph.Operation("reader", consume), raw=OutcomeNeed(port, RETURNED))
    prepared = graph.prepare(data, graph.Workflow("w", (producer, reader)))
    errors: list[tuple[int, int, Exception]] = []
    result = protect_with_outcome_errors(prepared, on_error=lambda n, u, error: errors.append((n, u, error)))
    assert len(errors) == 2
    assert errors == [(0, 0, first_error), (1, 1, second_error)]
    assert errors[0][2] is first_error and errors[1][2] is second_error
    assert all(entry.error is None for entry in result.state.entries)


def test_all_refused_capture_is_discarded_without_a_projection_or_consumer() -> None:
    data = _data("a", "b")
    calls = []

    def freeze(value: str) -> str:
        calls.append("capture")
        return value

    def reduce(values: ProducerOutcomes[str]) -> tuple[str, ...]:
        calls.append("reduce")
        return tuple(values.values())

    def produce(target: tuple[graph.Datum, ...]) -> tuple[ProducedOutcome[str], ...]:
        return tuple(ProducedOutcome((Refusal("withheld"),), d.text) for d in target)

    def consume(text: str, restricted: tuple[str, ...]) -> str:
        calls.append("consumer")
        return text

    port: OutcomePort[str] = OutcomePort("claims", RETURNED, freeze=freeze)
    producer = produce_outcomes(
        graph.Operation.phase_scoped("producer", produce, {"target": DATUM}, {"mentions": MENTIONS}), port
    )
    reader = consume_outcomes(
        graph.Operation("consumer", consume), restricted=OutcomeNeed(OutcomeProjection(port, reduce), RETURNED)
    )
    prepared = graph.prepare(data, graph.Workflow("w", (producer, reader)))
    result = graph.protect(prepared)
    assert calls == ["capture", "capture"]
    assert [outcome.reason for outcome in result.outcomes] == ["withheld", "withheld"]
    assert not result.protected
    assert all(result.value(target, "restricted") is None for target in data.targets)


@pytest.mark.parametrize("phase", [False, True])
def test_invalid_linked_output_does_not_retain_private_arguments(phase: bool) -> None:
    data = _data("a")
    port: OutcomePort[_Claim] = OutcomePort("claims", RETURNED)
    refs: list[weakref.ReferenceType[_Claim]] = []

    def produce(text: tuple[str, ...]) -> tuple[ProducedOutcome[_Claim], ...]:
        claim = _Claim("private facts")
        refs.append(weakref.ref(claim))
        return tuple(ProducedOutcome(s, claim) for s in text)

    def consume(text: str | tuple[str, ...], rows: ProducerOutcomes[_Claim]) -> int | tuple[int, ...]:
        assert len(rows) == 1
        return (123,) if isinstance(text, tuple) else 123

    producer = produce_outcomes(graph.Operation.phase_scoped("producer", produce), port)
    operation = (graph.Operation.phase_scoped if phase else graph.Operation)("consumer", consume)
    reader = consume_outcomes(operation, rows=OutcomeNeed(port, RETURNED))
    prepared = graph.prepare(data, graph.Workflow("w", (producer, reader)))
    result = graph.protect(prepared)
    gc.collect()
    assert result.outcome(data.targets[0]).reason == "invalid_output"
    assert refs[0]() is None
    assert result.state.history[-1].error is None


def test_intervening_unlinked_error_retains_its_exception_without_private_arguments() -> None:
    data = _data("a", "b")
    port: OutcomePort[_Claim] = OutcomePort("claims", RETURNED)
    refs: list[weakref.ReferenceType[_Claim]] = []
    original = ValueError("intervening failure")

    def produce(text: tuple[str, ...]) -> tuple[ProducedOutcome[_Claim], ...]:
        issued = tuple(_Claim(s) for s in text)
        refs.extend(weakref.ref(claim) for claim in issued)
        return tuple(ProducedOutcome(s, claim) for s, claim in zip(text, issued))

    def intervene(text: str) -> str:
        if text == "a":
            raise original
        return text

    def consume(text: str, rows: ProducerOutcomes[_Claim]) -> str:
        assert len(rows) == 2
        return text

    producer = produce_outcomes(graph.Operation.phase_scoped("producer", produce), port)
    reader = consume_outcomes(graph.Operation("consumer", consume), rows=OutcomeNeed(port, RETURNED))
    prepared = graph.prepare(data, graph.Workflow("w", (producer, graph.Operation("intervene", intervene), reader)))
    result = graph.protect(prepared)
    gc.collect()
    assert result.outcome(data.targets[0]).error is original
    assert result.value(data.targets[1]) == "b"
    assert [ref() for ref in refs] == [None, None]


@pytest.mark.parametrize("phase", [False, True])
def test_linked_output_kind_check_passes_exact_error_to_facade(phase: bool) -> None:
    data = _data("a")
    port: OutcomePort[str] = OutcomePort("claims", RETURNED)
    original = RuntimeError("kind check failed")

    def check(value: object) -> bool:
        raise original

    def consume(text: str | tuple[str, ...], rows: ProducerOutcomes[str]) -> str | tuple[str, ...]:
        assert len(rows) == 1
        return text

    kind = graph.register_kind(f"outcome_test_failure_{phase}", check)
    operation = (graph.Operation.phase_scoped if phase else graph.Operation)(
        "consumer", consume, outputs={"value": kind}
    )
    reader = consume_outcomes(operation, rows=OutcomeNeed(port, RETURNED))
    prepared = graph.prepare(data, graph.Workflow("w", (_producer("producer", port), reader)))
    errors: list[tuple[int, int, Exception]] = []
    result = protect_with_outcome_errors(prepared, on_error=lambda n, u, error: errors.append((n, u, error)))
    assert errors == [(1, 0, original)]
    assert result.outcome(data.targets[0]).reason == "invalid_output"
    assert result.state.history[-1].error is None


@pytest.mark.parametrize("broken_sequence", [False, True])
def test_linked_outer_reply_failure_reaches_facade_for_every_target(broken_sequence: bool) -> None:
    data = _data("a", "b")
    port: OutcomePort[str] = OutcomePort("claims", RETURNED)
    original = RuntimeError("could not read the phase reply")

    class BrokenReply(tuple[str, ...]):
        def __iter__(self) -> Iterator[str]:
            raise original

    def consume(text: tuple[str, ...], rows: ProducerOutcomes[str]) -> tuple[str, ...]:
        assert len(rows) == 2
        return BrokenReply(text) if broken_sequence else text[:1]

    reader = consume_outcomes(graph.Operation.phase_scoped("consumer", consume), rows=OutcomeNeed(port, RETURNED))
    prepared = graph.prepare(data, graph.Workflow("w", (_producer("producer", port), reader)))
    errors: list[tuple[int, int, Exception]] = []
    result = protect_with_outcome_errors(prepared, on_error=lambda n, u, error: errors.append((n, u, error)))
    assert [(n, u) for n, u, _ in errors] == [(1, 0), (1, 1)]
    assert errors[0][2] is errors[1][2]
    if broken_sequence:
        assert errors[0][2] is original
    else:
        assert isinstance(errors[0][2], TypeError)
        assert "expected 2 entries" in str(errors[0][2])
    assert [outcome.reason for outcome in result.outcomes] == ["invalid_output", "invalid_output"]
    assert all(entry.error is None for entry in result.state.entries)


def test_only_returned_coverage_is_declared() -> None:
    # A coverage with no reader would promise a population the graph does not deliver.
    assert [coverage.value for coverage in OutcomeCoverage] == ["returned"]


def test_failed_projection_keeps_its_cause_type_name_only() -> None:
    data = _data("a")
    port: OutcomePort[str] = OutcomePort("claims", RETURNED)

    def bad_reduce(values: ProducerOutcomes[str]) -> int:
        raise LookupError("secret value")

    reader = consume_outcomes(
        graph.Operation("reader", lambda text, value: text),
        value=OutcomeNeed(OutcomeProjection(port, bad_reduce), RETURNED),
    )
    prepared = graph.prepare(data, graph.Workflow("w", (_producer("producer", port), reader)))
    errors: list[Exception] = []
    protect_with_outcome_errors(prepared, on_error=lambda n, u, error: errors.append(error))
    (error,) = errors
    assert str(error) == "outcome projection failed: LookupError"
    assert "secret" not in repr(error)


def test_facade_logs_a_linked_verifier_error_by_type_name_only(caplog: pytest.LogCaptureFixture) -> None:
    from anonymizer.engine.graph_core.authoring import Limits
    from anonymizer.engine.ndd.backend import run_invocation

    data = _data("a")
    port: OutcomePort[str] = OutcomePort("claims", RETURNED)

    def verify(text: str, assess: Any, raw: ProducerOutcomes[str]) -> Any:
        raise ValueError("secret value a")

    verifier = consume_outcomes(
        graph.Operation.verifier("check", verify, checks=("c",), subject=("text",)), raw=OutcomeNeed(port, RETURNED)
    )
    limits = Limits(max_operations=4, max_targets=4, max_mentions=0, max_context_items=0)
    with caplog.at_level("WARNING"):
        result = run_invocation(data, graph.Workflow("w", (_producer("producer", port), verifier)), limits)
    assert result.outcomes[0].reason == "raised"
    messages = [record.getMessage() for record in caplog.records]
    assert any("check" in message and "ValueError" in message for message in messages), messages
    assert not any("secret" in message for message in messages)
    standard = set(vars(logging.makeLogRecord({}))) | {"message", "asctime"}
    for record in caplog.records:
        assert record.exc_info is None and record.exc_text is None
        extra = {key: value for key, value in vars(record).items() if key not in standard}
        assert not any("secret" in str(value) for value in extra.values()), extra


def test_facade_logs_a_linked_verifier_error_even_when_a_later_entry_raises(caplog: pytest.LogCaptureFixture) -> None:
    from anonymizer.engine.graph_core.authoring import Limits
    from anonymizer.engine.ndd.backend import run_invocation

    data = _data("a", "b")
    port: OutcomePort[str] = OutcomePort("claims", RETURNED)
    need = OutcomeNeed(port, RETURNED)

    def verify(text: str, assess: Any, raw: ProducerOutcomes[str]) -> Any:
        raise ValueError("verifier")

    def read(text: str, raw: ProducerOutcomes[str]) -> str:
        if text == "b":
            raise KeyError("reader")
        return text

    reader = consume_outcomes(graph.Operation("reader", read), raw=need)
    verifier = consume_outcomes(graph.Operation.verifier("check", verify, checks=("c",), subject=("text",)), raw=need)
    limits = Limits(max_operations=4, max_targets=4, max_mentions=0, max_context_items=0)
    with caplog.at_level("WARNING"), pytest.raises(KeyError):
        run_invocation(data, graph.Workflow("w", (_producer("producer", port), reader, verifier)), limits)
    messages = [record.getMessage() for record in caplog.records]
    assert any("check" in message and "ValueError" in message for message in messages), messages


def test_a_second_port_or_argument_is_refused_at_construction() -> None:
    port: OutcomePort[str] = OutcomePort("claims", RETURNED)
    producer = _producer("producer", port)
    with pytest.raises(graph.GraphRejection) as declared:
        produce_outcomes(producer, OutcomePort("other", RETURNED))
    assert declared.value.code == "outcome_producer_already_declared"
    reader = consume_outcomes(graph.Operation("reader", lambda text, raw: text), raw=OutcomeNeed(port, RETURNED))
    with pytest.raises(graph.GraphRejection) as collided:
        consume_outcomes(reader, raw=OutcomeNeed(port, RETURNED))
    assert collided.value.code == "outcome_argument_collision"


class _CallableReader:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def __call__(self, text: str, raw: ProducerOutcomes[str]) -> str:
        self.calls.append("reader")
        return text


def _rejection(steps: tuple[Any, ...]) -> graph.GraphRejection:
    with pytest.raises(graph.GraphRejection) as rejected:
        graph.prepare(_data("a"), graph.Workflow("w", steps))
    return rejected.value


def test_every_other_link_shape_is_refused_at_prepare() -> None:
    port: OutcomePort[str] = OutcomePort("claims", RETURNED)
    need = OutcomeNeed(port, RETURNED)
    calls: list[str] = []
    producer = _producer("producer", port, calls=calls)

    def verify(text: tuple[str, ...], assess: Any) -> Any:
        calls.append("check")
        return tuple(ProducedOutcome(assess(True), "claim") for _ in text)

    verifier = graph.Operation.verifier("check", verify, checks=("c",), subject=("text",))
    verifier_producer = produce_outcomes(replace(verifier, scope="phase_scoped"), port)
    assert _rejection((verifier_producer,)).code == "outcome_producer_scope"
    assert _rejection(
        (producer, consume_outcomes(graph.Operation("reader", _CallableReader(calls)), raw=need))
    ).code == ("outcome_callback_signature")
    linked_selector = consume_outcomes(
        graph.Operation("pick", lambda text, raw: calls.append("pick") or "take", outputs={"arm": "arm"}), raw=need
    )
    branch = graph.Branch(
        "branch", linked_selector, {"take": graph.Workflow("arm", (graph.Operation("noop", lambda text: text),))}
    )
    assert _rejection((producer, branch)).code == "outcome_topology_unsupported"
    linked_body = consume_outcomes(graph.Operation("fix", lambda text, raw: calls.append("fix") or text), raw=need)
    decide = graph.Operation("decide", lambda findings: "pass", inputs={"findings": FINDINGS}, outputs={"arm": "arm"})
    find = graph.Operation("find", lambda text: (), outputs={"findings": FINDINGS})
    repair = graph.Repair("repair", graph.Workflow("body", (linked_body,)), find, decide, 1)
    refused = _rejection((producer, repair))
    assert refused.code == "outcome_topology_unsupported"
    assert "fix" in str(refused), str(refused)
    assert calls == []
