# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import gc
import random
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any
from weakref import ref

import pytest

from anonymizer import BuiltinRegex, RegexCandidate, RegexRule, RegexValidationResult
from anonymizer.engine.detection import regex_detection
from anonymizer.engine.detection.regex_detection import (
    ResolvedRegexRule,
    detect_regex_entities,
    resolve_regex_rules,
    validate_exportable_regex_rules,
)
from anonymizer.engine.workflow_columns.detection.config import RegexDetectionConfig


@dataclass
class _FakeDistribution:
    name: str


@pytest.mark.parametrize(
    "prefix",
    ["ordinary prose " * 22000, "漢字仮名交じり文" * 1000, "x@ " * 20000, "@" * 35000, "x@." * 20000, "@x." * 20000],
)
@pytest.mark.parametrize("validate_with_llm", [False, True])
def test_builtin_email_search_handles_long_records(prefix: str, validate_with_llm: bool) -> None:
    text = prefix + "\nContact: support@example.org"
    rules = resolve_regex_rules(
        labels=["email"],
        builtin_regexes=True,
        rules=[BuiltinRegex(label="email", validate_matches_with_llm=validate_with_llm)],
    )
    result = detect_regex_entities(text, rules=rules)
    entities = result.llm_entities if validate_with_llm else result.accepted_entities
    assert [(entity.value, entity.start_position, entity.end_position) for entity in entities] == [
        ("support@example.org", len(prefix) + 10, len(text))
    ]


def test_builtin_email_anchored_search_matches_full_scan_spans() -> None:
    rule = resolve_regex_rules(labels=["email"], builtin_regexes=True, rules=[])[0]
    full_scan = rule.model_copy(update={"source": "regex_user"})
    rng = random.Random(42)
    fragments = [
        "a@example.org",
        "用户@example.公司",
        "x@उदाहरण.भारत",
        "x@e\u0301xample.com",
        "a" * 64 + "@example.org",
        "a" * 65 + "@example.org",
        "漢" * 70 + "@example.org",
        "..a@example.org",
        "a..b@example.org",
        "x@" + "a." * 160 + "org",
        "@",
        "x@a",
        "x@a@用户@example.公司@x@y",
        "a@b.c@d.e@f.g",
        "x@.x@x.com @x.用户@example.公司",
        "a@b@example.org",
        "plain text",
        "漢" * 70 + "@example.orgx@उदाहरण.भारत; x@उदाहरण.भारत",
    ]
    texts = fragments + [
        "".join(rng.choice(fragments) + rng.choice([" ", "\n", ";", "", "，"]) for _ in range(8)) for _ in range(100)
    ]
    for text in texts:
        expected = detect_regex_entities(text, rules=[full_scan], timeout_seconds=1)
        actual = detect_regex_entities(text, rules=[rule], timeout_seconds=1)
        assert [(e.value, e.start_position, e.end_position) for e in actual.llm_entities] == [
            (e.value, e.start_position, e.end_position) for e in expected.llm_entities
        ], text


def test_builtin_email_search_shares_timeout_across_addresses(monkeypatch: pytest.MonkeyPatch) -> None:
    times = iter([0.0, 0.001, 0.002, 0.003, 0.004, 0.06])
    monkeypatch.setattr(regex_detection, "_rule_cpu_time", lambda: next(times, 0.06))
    rules = resolve_regex_rules(labels=["email"], builtin_regexes=True, rules=[])
    with pytest.raises(RuntimeError, match="timed out after 0.05 CPU seconds"):
        detect_regex_entities("a@example.org b@example.org", rules=rules, timeout_seconds=0.05)


@dataclass
class _FakeEntryPoint:
    name: str
    value: str
    loaded: Any
    distribution_name: str

    @property
    def dist(self) -> _FakeDistribution:
        return _FakeDistribution(self.distribution_name)

    def load(self) -> Any:
        return self.loaded


def test_runtime_rejects_zero_width_match_that_bypasses_config_validation() -> None:
    rule = ResolvedRegexRule(
        rule_id="test:zero-width",
        label="case_id",
        pattern=r"CASE-[0-9]+|(?=Z{20})",
        source="regex_user",
    )

    with pytest.raises(RuntimeError, match="produced a zero-width match"):
        detect_regex_entities("Z" * 20, rules=[rule])


def test_matching_finishes_before_local_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    finished = False

    def validator(candidate: RegexCandidate) -> bool:
        assert finished, "Local validation ran while the timed match iterator was still active"
        return True

    rules = resolve_regex_rules(
        labels=["ticket"],
        builtin_regexes=False,
        rules=[RegexRule(label="ticket", pattern=r"TKT-\d+", validator=validator)],
    )
    compiled = regex_detection._compile_pattern(rules[0].pattern)

    class Pattern:
        def finditer(
            self, text: str, *, pos: int = 0, timeout: float, concurrent: bool | None = None, overlapped: bool = False
        ) -> Iterator[Any]:
            nonlocal finished
            assert overlapped is False
            yield from compiled.finditer(text, pos=pos, timeout=timeout, concurrent=concurrent, overlapped=overlapped)
            finished = True

    monkeypatch.setattr(regex_detection, "_compile_pattern", lambda _pattern: Pattern())
    assert len(detect_regex_entities("TKT-123 TKT-456", rules=rules).llm_entities) == 2


def test_match_collection_is_bounded_and_keeps_scan_nonconcurrent(monkeypatch: pytest.MonkeyPatch) -> None:
    rules = resolve_regex_rules(
        labels=["ticket"], builtin_regexes=False, rules=[RegexRule(label="ticket", pattern=r"TKT-\d+")]
    )
    compiled = regex_detection._compile_pattern(rules[0].pattern)
    visited = 0

    class Pattern:
        def finditer(
            self, text: str, *, pos: int = 0, timeout: float, concurrent: bool | None = None, overlapped: bool = False
        ) -> Iterator[Any]:
            nonlocal visited
            assert concurrent is False
            assert overlapped is False
            for match in compiled.finditer(
                text, pos=pos, timeout=timeout, concurrent=concurrent, overlapped=overlapped
            ):
                visited += 1
                assert visited <= 4, "Collected beyond the overflow-detection match"
                yield match

    monkeypatch.setattr(regex_detection, "_compile_pattern", lambda _pattern: Pattern())
    with pytest.raises(RuntimeError, match="exceeded the maximum of 3 locally validated matches"):
        detect_regex_entities(" ".join(["TKT-123"] * 20), rules=rules, max_matches_per_rule=3)
    assert visited == 4


@pytest.mark.parametrize("busy_threads", [0, 8])
def test_pathological_regex_still_times_out(busy_threads: int) -> None:
    """The CPU budget interrupts a runaway scan within bounded wall time, also while pure-Python threads run."""
    rules = resolve_regex_rules(
        labels=["ticket"], builtin_regexes=False, rules=[RegexRule(label="ticket", pattern=r"(a+)+$")]
    )
    stop = threading.Event()

    def spin() -> None:
        while not stop.is_set():
            sum(range(1000))

    threads = [threading.Thread(target=spin) for _ in range(busy_threads)]
    for thread in threads:
        thread.start()
    try:
        started = time.perf_counter()
        with pytest.raises(RuntimeError, match="timed out after 0.005 CPU seconds"):
            detect_regex_entities("a" * 20000 + "!", rules=rules, timeout_seconds=0.005)
        elapsed = time.perf_counter() - started
    finally:
        stop.set()
        for thread in threads:
            thread.join()
    assert elapsed < 2


@pytest.mark.parametrize("workers", [32, 64])
def test_builtin_scans_under_parallel_row_load(workers: int) -> None:
    labels = ["email", "ipv6", "url"]
    rules = resolve_regex_rules(labels=labels, builtin_regexes=True, rules=[])
    text = "tool output: completed normally; " * 300 + " user@example.org 2001:db8::1 https://example.org/path"
    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(lambda _: detect_regex_entities(text, rules=rules), range(100)))
    assert all({entity.label for entity in result.llm_entities} == set(labels) for result in results)


@pytest.mark.parametrize(
    ("label", "text", "expected"),
    [
        ("credit_debit_card", "Card 4111 1111 1111 1111.", "4111 1111 1111 1111"),
        ("email", "联系：用户@example.公司，处理", "用户@example.公司"),
        ("ipv4", "Address 192.168.1.10.", "192.168.1.10"),
        ("ipv6", "地址：2001:db8::1。", "2001:db8::1"),
        ("mac_address", "MAC 00:1A:2B:3C:4D:5E", "00:1A:2B:3C:4D:5E"),
        ("url", "请访问https://例子.公司/路径?值=一。", "https://例子.公司/路径?值=一"),
    ],
)
def test_builtin_regexes_detect_valid_values(label: str, text: str, expected: str) -> None:
    rules = resolve_regex_rules(
        labels=[label],
        builtin_regexes=True,
        rules=[],
    )

    result = detect_regex_entities(text, rules=rules)

    assert [entity.value for entity in result.llm_entities] == [expected]
    assert result.accepted_entities == []


@pytest.mark.parametrize("validate_matches", [False, True])
@pytest.mark.parametrize(
    ("label", "value", "valid"),
    [
        ("credit_debit_card", "4111 1111 1111 1111", True),
        ("credit_debit_card", "4111 1111 1111 1112", False),
        ("email", "synthetic@example.org", True),
        ("email", "a" * 65 + "@example.org", False),
        ("ipv4", "192.0.2.10", True),
        ("ipv4", "256.0.2.10", False),
        ("ipv6", "2001:db8::1", True),
        ("ipv6", "2001::db8::1", False),
        ("mac_address", "00:1A:2B:3C:4D:5E", True),
        ("mac_address", "00:1A-2B:3C:4D:5E", False),
        ("url", "https://example.org/private", True),
        ("url", "https://example.org:65536/private", False),
    ],
)
def test_builtin_local_validation_is_independent_of_llm_routing(
    label: str, value: str, valid: bool, validate_matches: bool
) -> None:
    text = f"Synthetic [{value}] end"
    rules = resolve_regex_rules(
        labels=[label],
        builtin_regexes=True,
        rules=[BuiltinRegex(label=label, validate_matches_with_llm=validate_matches, detect_additional_matches=False)],
    )
    result = detect_regex_entities(text, rules=rules)

    # Each invalid fixture matches the builtin pattern: rejection must come from
    # its structural validator, even when contextual LLM validation is disabled.
    assert len(result.validation_trace) == 1
    assert result.validation_trace[0].valid is valid
    expected = [(value, label, text.index(value), text.index(value) + len(value))] if valid else []
    routed = result.llm_entities if validate_matches else result.accepted_entities
    assert [(e.value, e.label, e.start_position, e.end_position) for e in routed] == expected
    assert (result.accepted_entities if validate_matches else result.llm_entities) == []


@pytest.mark.parametrize("validate_matches", [False, True])
@pytest.mark.parametrize("prefix", ["url:", "URL:", "UrL:", "(url:", "url: ", "(", "[", ""])
@pytest.mark.parametrize("locator", ["http://", "https://", "ftp://", "ftps://", "sftp://", "ws://", "wss://", "www."])
def test_builtin_url_after_field_prefix_keeps_exact_offsets(prefix: str, locator: str, validate_matches: bool) -> None:
    value = f"{locator}example.org/private/alice"
    text = f"{prefix}{value})."
    rules = resolve_regex_rules(
        labels=["url"],
        builtin_regexes=True,
        rules=[BuiltinRegex(label="url", validate_matches_with_llm=validate_matches, detect_additional_matches=False)],
    )
    result = detect_regex_entities(text, rules=rules)
    entities = result.llm_entities if validate_matches else result.accepted_entities
    assert [(e.value, e.start_position, e.end_position) for e in entities] == [
        (value, len(prefix), len(prefix) + len(value))
    ]


@pytest.mark.parametrize("validate_matches", [False, True])
@pytest.mark.parametrize(
    "text",
    [
        "myurl:https://example.org/private",
        "myURL:www.example.org/private",
        "_url:https://example.org/private",
        "not-url:https://example.org/private",
        "éurl:https://example.org/private",
        "custom:url:https://example.org/private",
        "Visit:https://example.org/private",
        "custom:https://example.org/private",
        "git+https://example.org/private",
        "s3://www.example.org/private",
        "url:git+https://example.org/private",
        "url:s3://www.example.org/private",
    ],
)
def test_builtin_url_field_prefix_does_not_relax_other_boundaries(text: str, validate_matches: bool) -> None:
    rules = resolve_regex_rules(
        labels=["url"],
        builtin_regexes=True,
        rules=[BuiltinRegex(label="url", validate_matches_with_llm=validate_matches, detect_additional_matches=False)],
    )
    result = detect_regex_entities(text, rules=rules)
    assert result.llm_entities == result.accepted_entities == []


def test_builtin_rule_and_validator_ids_use_product_namespace() -> None:
    rules = resolve_regex_rules(
        labels=["credit_debit_card", "email", "ipv4", "ipv6", "mac_address", "url"],
        builtin_regexes=True,
        rules=[],
    )

    assert all(rule.rule_id.startswith("nemo-anonymizer.") for rule in rules)
    assert all(rule.validator_id is not None and rule.validator_id.startswith("nemo-anonymizer.") for rule in rules)


@pytest.mark.parametrize(
    "address",
    [
        "x@उदाहरण.भारत",
        "x@e\u0301xample.com",
    ],
)
def test_email_regex_supports_international_domains(address: str) -> None:
    text = f"Email {address} now"
    rules = resolve_regex_rules(labels=["email"], builtin_regexes=True, rules=[])

    result = detect_regex_entities(text, rules=rules)

    assert [(entity.value, text[entity.start_position : entity.end_position]) for entity in result.llm_entities] == [
        (address, address)
    ]


def test_ipv6_regex_consumes_an_embedded_ipv4_tail() -> None:
    address = "::ffff:192.0.2.128"
    text = f"Mapped address {address} is reserved"
    rules = resolve_regex_rules(labels=["ipv6", "ipv4"], builtin_regexes=True, rules=[])

    result = detect_regex_entities(text, rules=rules)

    ipv6 = next(entity for entity in result.llm_entities if entity.label == "ipv6")
    assert (ipv6.value, ipv6.start_position, ipv6.end_position) == (
        address,
        len("Mapped address "),
        len("Mapped address ") + len(address),
    )
    assert text[ipv6.start_position : ipv6.end_position] == address
    assert [(entity.value, entity.label) for entity in result.llm_entities] == [
        (address, "ipv6"),
        ("192.0.2.128", "ipv4"),
    ]


@pytest.mark.parametrize(
    ("text", "address", "start"),
    [
        ("IP:2001:db8::1", "2001:db8::1", 3),
        ("IP:::1", "::1", 3),
    ],
)
def test_ipv6_regex_excludes_a_prose_colon_from_the_match(text: str, address: str, start: int) -> None:
    rules = resolve_regex_rules(labels=["ipv6"], builtin_regexes=True, rules=[])

    result = detect_regex_entities(text, rules=rules)

    assert [(entity.value, entity.start_position, entity.end_position) for entity in result.llm_entities] == [
        (address, start, start + len(address))
    ]
    assert text[start : start + len(address)] == address


def test_ipv6_regex_does_not_extract_a_suffix_from_an_overlong_hex_group() -> None:
    rules = resolve_regex_rules(labels=["ipv6"], builtin_regexes=True, rules=[])

    result = detect_regex_entities("12345:2001:db8::1", rules=rules)

    assert result.llm_entities == []


@pytest.mark.parametrize("validate_matches", [False, True])
@pytest.mark.parametrize(
    "text",
    [
        "std::vector<int>",
        "std::deque<int>",
        "prefix2001:db8::1",
        "_2001:db8::1",
        "2001:db8::1suffix",
        "2001:db8::1_",
        "pré2001:db8::1",
        "2001:db8::1終",
    ],
)
def test_builtin_ipv6_rejects_address_fragments_inside_identifiers(text: str, validate_matches: bool) -> None:
    rules = resolve_regex_rules(
        labels=["ipv6"],
        builtin_regexes=True,
        rules=[BuiltinRegex(label="ipv6", validate_matches_with_llm=validate_matches)],
    )

    result = detect_regex_entities(text, rules=rules)

    assert result.llm_entities == []
    assert result.accepted_entities == []


@pytest.mark.parametrize("validate_matches", [False, True])
@pytest.mark.parametrize("locator", ["http://", "https://", "ftp://", "ftps://", "sftp://", "ws://", "wss://", "www."])
@pytest.mark.parametrize("suffix", ["", "/private?x=1#part"])
def test_builtin_url_excludes_markdown_backticks(locator: str, suffix: str, validate_matches: bool) -> None:
    value = f"{locator}example.org{suffix}"
    text = f"Visit `{value}` now"
    rules = resolve_regex_rules(
        labels=["url"],
        builtin_regexes=True,
        rules=[BuiltinRegex(label="url", validate_matches_with_llm=validate_matches)],
    )

    result = detect_regex_entities(text, rules=rules)

    entities = result.llm_entities if validate_matches else result.accepted_entities
    assert [(entity.value, entity.start_position, entity.end_position) for entity in entities] == [
        (value, len("Visit `"), len("Visit `") + len(value))
    ]


@pytest.mark.parametrize("validate_matches", [False, True])
@pytest.mark.parametrize("locator", ["http://", "https://", "ftp://", "ftps://", "sftp://", "ws://", "wss://", "www."])
@pytest.mark.parametrize("suffix", ["", "/path?x=1#part"])
def test_builtin_url_stops_before_a_literal_backslash(locator: str, suffix: str, validate_matches: bool) -> None:
    value = f"{locator}example.org{suffix}"
    text = f"Visit {value}" + r"\marker"
    rules = resolve_regex_rules(
        labels=["url"],
        builtin_regexes=True,
        rules=[BuiltinRegex(label="url", validate_matches_with_llm=validate_matches)],
    )

    result = detect_regex_entities(text, rules=rules)

    entities = result.llm_entities if validate_matches else result.accepted_entities
    assert [(entity.value, entity.start_position, entity.end_position) for entity in entities] == [
        (value, 6, 6 + len(value))
    ]


def test_url_validator_accepts_uppercase_www_prefix() -> None:
    address = "WWW.example.com/path"
    text = f"Visit {address} now"
    rules = resolve_regex_rules(labels=["url"], builtin_regexes=True, rules=[])

    result = detect_regex_entities(text, rules=rules)

    assert [entity.value for entity in result.llm_entities] == [address]


@pytest.mark.parametrize(
    "address",
    [
        "http://-bad.com/path",
        "http://bad-.com/path",
        "http://bad_host.com/path",
        "http://999.999.999.999/path",
        "http://example..com/path",
        "http://example.com../path",
        "ftp://bad_host/path",
        "sftp://999.999.999.999/path",
        "wss://[2001:db8:::1]/path",
        "https://12345/path",
        "https://example.org:65536/path",
    ],
)
def test_url_validator_rejects_malformed_hosts_without_llm_validation(address: str) -> None:
    rules = resolve_regex_rules(
        labels=["url"],
        builtin_regexes=True,
        rules=[BuiltinRegex(label="url", validate_matches_with_llm=False)],
    )

    result = detect_regex_entities(address, rules=rules)

    assert result.llm_entities == []
    assert result.accepted_entities == []


@pytest.mark.parametrize(
    "address",
    [
        "https://example.com/path",
        "https://example.com/path%5Csegment?x=%5c",
        "https://example.com./path",
        "https://例子.公司/路径",
        "http://192.0.2.1/path",
        "http://[2001:db8::1]/docs",
        "ftp://user:password@example.org:21/private/report.csv",
        "FTPS://example.org./private/report.csv",
        "sftp://buildbox:2222/private/report.csv",
        "ws://localhost:8080/private?user=alice#session",
        "wss://[2001:db8::1]:443/private",
        "http://localhost/path",
        "https://buildbox/private",
        "ftp://例子.公司/路径?用户=甲#片段",
    ],
)
def test_url_validator_accepts_valid_hosts_without_llm_validation(address: str) -> None:
    rules = resolve_regex_rules(
        labels=["url"],
        builtin_regexes=True,
        rules=[BuiltinRegex(label="url", validate_matches_with_llm=False)],
    )

    result = detect_regex_entities(address, rules=rules)

    assert result.llm_entities == []
    assert [
        (entity.value, entity.start_position, entity.end_position, address[entity.start_position : entity.end_position])
        for entity in result.accepted_entities
    ] == [(address, 0, len(address), address)]


@pytest.mark.parametrize("scheme", ["http", "https", "ftp", "ftps", "sftp", "ws", "wss"])
def test_network_url_schemes_preserve_prose_boundaries(scheme: str) -> None:
    address = f"{scheme}://example.org/private_(report)?user=alice#section"
    text = f"See ({address}). Next sentence."
    rules = resolve_regex_rules(labels=["url"], builtin_regexes=True, rules=[])

    result = detect_regex_entities(text, rules=rules)

    assert [(entity.value, entity.start_position, entity.end_position) for entity in result.llm_entities] == [
        (address, text.index(address), text.index(address) + len(address))
    ]


@pytest.mark.parametrize(
    "text",
    [
        "example.org/private",
        "//example.org/private",
        "file:///private/report.csv",
        "s3://example.org/private",
        "gs://example.org/private",
        "git+https://example.org/private",
        "s3://www.example.org/private",
        r"https:\/\/example.org/private",
    ],
)
def test_builtin_url_does_not_salvage_unsupported_locator_forms(text: str) -> None:
    rules = resolve_regex_rules(labels=["url"], builtin_regexes=True, rules=[])

    result = detect_regex_entities(text, rules=rules)

    assert result.llm_entities == []
    assert result.accepted_entities == []


def test_custom_url_rule_preserves_its_explicit_match_boundary() -> None:
    address = "https://example.com/reset?token=abc!"
    text = f"Reset at {address}"
    rules = resolve_regex_rules(
        labels=["url"],
        builtin_regexes=False,
        rules=[
            RegexRule(
                label="url",
                pattern=r"https://example\.com/reset\?token=abc!",
                validate_matches_with_llm=False,
            )
        ],
    )

    result = detect_regex_entities(text, rules=rules)

    assert result.llm_entities == []
    assert [
        (entity.value, entity.start_position, entity.end_position, text[entity.start_position : entity.end_position])
        for entity in result.accepted_entities
    ] == [(address, len("Reset at "), len(text), address)]


@pytest.mark.parametrize(
    ("label", "text"),
    [
        ("credit_debit_card", "Card 4111 1111 1111 1112."),
        ("ipv4", "Address 999.168.1.10."),
        ("url", "Visit http:///path."),
    ],
)
def test_builtin_validators_reject_invalid_values(label: str, text: str) -> None:
    rules = resolve_regex_rules(
        labels=[label],
        builtin_regexes=True,
        rules=[],
    )

    result = detect_regex_entities(text, rules=rules)

    assert result.llm_entities == []
    assert result.accepted_entities == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("See https://en.wikipedia.org/wiki/Foo_(bar).", "https://en.wikipedia.org/wiki/Foo_(bar)"),
        ("See https://example.com/Foo_(bar)).", "https://example.com/Foo_(bar)"),
        ("See https://example.com/a_(b_(c)).", "https://example.com/a_(b_(c))"),
        ("请访问https://例子.公司/路径（内部）。", "https://例子.公司/路径（内部）"),
        ("请访问https://例子.公司/路径【内部】】。", "https://例子.公司/路径【内部】"),
        ("See http://[2001:db8::1]/docs.", "http://[2001:db8::1]/docs"),
    ],
)
def test_url_trimming_preserves_balanced_delimiters(text: str, expected: str) -> None:
    rules = resolve_regex_rules(labels=["url"], builtin_regexes=True, rules=[])

    result = detect_regex_entities(text, rules=rules)

    assert [(entity.value, text[entity.start_position : entity.end_position]) for entity in result.llm_entities] == [
        (expected, expected)
    ]


def test_builtin_rules_only_activate_for_requested_labels() -> None:
    rules = resolve_regex_rules(
        labels=["email"],
        builtin_regexes=True,
        rules=[],
    )

    assert [rule.label for rule in rules] == ["email"]


def test_custom_rules_only_activate_for_requested_labels() -> None:
    rules = resolve_regex_rules(
        labels=["email"],
        builtin_regexes=False,
        rules=[
            RegexRule(
                label="support_case",
                pattern=r"CASE-[0-9]+",
                validator="not-installed",
            )
        ],
    )

    assert rules == []


@pytest.mark.parametrize("reverse_rule_order", [False, True])
def test_equivalent_unicode_labels_activate_every_custom_pattern(reverse_rule_order: bool) -> None:
    configured_rules: list[BuiltinRegex | RegexRule] = [
        RegexRule(label="straße", pattern=r"ABC"),
        RegexRule(label="STRASSE", pattern=r"DEF"),
    ]
    if reverse_rule_order:
        configured_rules.reverse()

    rules = resolve_regex_rules(
        labels=["Straße"],
        builtin_regexes=False,
        rules=configured_rules,
    )
    result = detect_regex_entities("ABC DEF", rules=rules)

    assert {rule.pattern for rule in rules} == {"ABC", "DEF"}
    assert [(entity.value, entity.label) for entity in result.llm_entities] == [
        ("ABC", "strasse"),
        ("DEF", "strasse"),
    ]


def test_equivalent_unicode_exclusion_deactivates_every_custom_pattern() -> None:
    rules = resolve_regex_rules(
        labels=[],
        builtin_regexes=False,
        rules=[
            RegexRule(label="straße", pattern=r"ABC"),
            RegexRule(label="STRASSE", pattern=r"DEF"),
        ],
    )

    assert rules == []


def test_named_validator_is_resolved_only_when_detection_runs() -> None:
    rules = resolve_regex_rules(
        labels=["support_case"],
        builtin_regexes=False,
        rules=[
            RegexRule(
                label="support_case",
                pattern=r"CASE-[0-9]+",
                validator="uninstalled.support-case.v1",
            )
        ],
    )

    assert rules[0].validator_id == "uninstalled.support-case.v1"
    with pytest.raises(ValueError, match="Unknown regex validator"):
        detect_regex_entities("CASE-42", rules=rules)


def test_entry_point_validator_is_loaded_on_execution_host(monkeypatch: pytest.MonkeyPatch) -> None:
    validator_id = "test.support-case.v1"

    def validate(candidate: RegexCandidate) -> bool:
        return candidate.value == "CASE-42"

    entry_point = _FakeEntryPoint(
        name=validator_id,
        value="test_validators:validate",
        loaded=validate,
        distribution_name="test-validator-package",
    )
    monkeypatch.setattr(regex_detection, "entry_points", lambda **kwargs: [entry_point])
    regex_detection._ENTRY_POINT_VALIDATORS.pop(validator_id, None)
    rules = resolve_regex_rules(
        labels=["support_case"],
        builtin_regexes=False,
        rules=[RegexRule(label="support_case", pattern=r"CASE-[0-9]+", validator=validator_id)],
    )

    result = detect_regex_entities("CASE-41 CASE-42", rules=rules)

    assert [entity.value for entity in result.llm_entities] == ["CASE-42"]
    regex_detection._ENTRY_POINT_VALIDATORS.pop(validator_id, None)


def test_duplicate_entry_point_validator_names_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    validator_id = "duplicate.support-case.v1"
    registered_entry_points = [
        _FakeEntryPoint(validator_id, "first:validate", lambda candidate: True, "first-package"),
        _FakeEntryPoint(validator_id, "second:validate", lambda candidate: True, "second-package"),
    ]
    monkeypatch.setattr(regex_detection, "entry_points", lambda **kwargs: registered_entry_points)
    regex_detection._ENTRY_POINT_VALIDATORS.pop(validator_id, None)
    rules = resolve_regex_rules(
        labels=["support_case"],
        builtin_regexes=False,
        rules=[RegexRule(label="support_case", pattern=r"CASE-[0-9]+", validator=validator_id)],
    )

    with pytest.raises(ValueError, match=r"first-package.*second-package.*must be unique"):
        detect_regex_entities("CASE-42", rules=rules)


def test_async_entry_point_validator_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    validator_id = "async.support-case.v1"

    async def validate(candidate: RegexCandidate) -> bool:
        return bool(candidate.value)

    entry_point = _FakeEntryPoint(validator_id, "async_validators:validate", validate, "async-package")
    monkeypatch.setattr(regex_detection, "entry_points", lambda **kwargs: [entry_point])
    regex_detection._ENTRY_POINT_VALIDATORS.pop(validator_id, None)
    rules = resolve_regex_rules(
        labels=["support_case"],
        builtin_regexes=False,
        rules=[RegexRule(label="support_case", pattern=r"CASE-[0-9]+", validator=validator_id)],
    )

    with pytest.raises(TypeError, match="is asynchronous"):
        detect_regex_entities("CASE-42", rules=rules)


def test_sync_validator_returning_awaitable_is_rejected() -> None:
    async def result() -> bool:
        return True

    def validate(candidate: RegexCandidate) -> Any:
        return result()

    rules = resolve_regex_rules(
        labels=["support_case"],
        builtin_regexes=False,
        rules=[RegexRule(label="support_case", pattern=r"CASE-[0-9]+", validator=validate)],
    )

    with pytest.raises(TypeError, match="returned an awaitable"):
        detect_regex_entities("CASE-42", rules=rules)


def test_builtin_regexes_can_be_disabled() -> None:
    rules = resolve_regex_rules(
        labels=["email"],
        builtin_regexes=False,
        rules=[],
    )

    assert rules == []


def test_one_builtin_can_be_disabled_without_disabling_the_registry() -> None:
    rules = resolve_regex_rules(
        labels=["email", "ipv4"],
        builtin_regexes=True,
        rules=[BuiltinRegex(label="email", enabled=False)],
    )

    assert [rule.label for rule in rules] == ["ipv4"]


def test_disabled_builtin_can_be_replaced_by_custom_rule_with_same_label() -> None:
    rules = resolve_regex_rules(
        labels=["email"],
        builtin_regexes=True,
        rules=[
            BuiltinRegex(label="email", enabled=False),
            RegexRule(label="email", pattern=r"internal:[a-z]+"),
        ],
    )

    result = detect_regex_entities("internal:alice alice@example.com", rules=rules)

    assert [(entity.value, entity.source.split(":", 1)[0]) for entity in result.llm_entities] == [
        ("internal:alice", "regex_user")
    ]


def test_llm_validation_can_be_disabled_per_builtin() -> None:
    rules = resolve_regex_rules(
        labels=["email"],
        builtin_regexes=True,
        rules=[BuiltinRegex(label="email", validate_matches_with_llm=False)],
    )

    result = detect_regex_entities("Email alice@example.com", rules=rules)

    assert result.llm_entities == []
    assert [entity.value for entity in result.accepted_entities] == ["alice@example.com"]


def test_custom_rule_uses_callable_validator_and_defaults_to_llm_validation() -> None:
    def is_valid(candidate: RegexCandidate) -> RegexValidationResult:
        number = candidate.groups["number"]
        return RegexValidationResult(
            valid=number == "42",
            reason="recognized support case" if number == "42" else "unsupported case number",
        )

    rules = resolve_regex_rules(
        labels=["support_case"],
        builtin_regexes=True,
        rules=[
            RegexRule(
                label="support_case",
                pattern=r"CASE-(?P<number>\d+)",
                validator=is_valid,
            )
        ],
    )

    result = detect_regex_entities("CASE-41 then CASE-42", rules=rules)

    assert [entity.value for entity in result.llm_entities] == ["CASE-42"]
    assert result.accepted_entities == []
    assert [entry.as_dict() for entry in result.validation_trace] == [
        {
            "rule_id": rules[0].rule_id,
            "validator_id": rules[0].validator_id,
            "label": "support_case",
            "start": 0,
            "end": 7,
            "valid": False,
            "reason": "unsupported case number",
        },
        {
            "rule_id": rules[0].rule_id,
            "validator_id": rules[0].validator_id,
            "label": "support_case",
            "start": 13,
            "end": 20,
            "valid": True,
            "reason": "recognized support case",
        },
    ]
    assert all("value" not in entry.as_dict() for entry in result.validation_trace)


def test_distinct_validator_closures_from_same_factory_do_not_collide() -> None:
    def validator_for(expected: str) -> Callable[[RegexCandidate], bool]:
        def validate(candidate: RegexCandidate) -> bool:
            return candidate.value == expected

        return validate

    case_validator = validator_for("CASE-42")
    ticket_validator = validator_for("TKT-7")
    rules = resolve_regex_rules(
        labels=["case_id", "ticket_id"],
        builtin_regexes=False,
        rules=[
            RegexRule(label="case_id", pattern=r"CASE-[0-9]+", validator=case_validator),
            RegexRule(label="ticket_id", pattern=r"TKT-[0-9]+", validator=ticket_validator),
        ],
    )

    assert rules[0].validator_id != rules[1].validator_id
    result = detect_regex_entities("CASE-41 CASE-42 TKT-7 TKT-8", rules=rules)
    assert [(entity.value, entity.label) for entity in result.llm_entities] == [
        ("CASE-42", "case_id"),
        ("TKT-7", "ticket_id"),
    ]


def test_reusing_same_validator_callable_reuses_local_identity() -> None:
    def validate(candidate: RegexCandidate) -> bool:
        return bool(candidate.value)

    rules = resolve_regex_rules(
        labels=["case_id", "ticket_id"],
        builtin_regexes=False,
        rules=[
            RegexRule(label="case_id", pattern=r"CASE-[0-9]+", validator=validate),
            RegexRule(label="ticket_id", pattern=r"TKT-[0-9]+", validator=validate),
        ],
    )

    assert rules[0].validator_id == rules[1].validator_id


def test_non_weak_referenceable_callable_is_owned_by_resolved_rule() -> None:
    class Validator:
        __slots__ = ()

        def __call__(self, candidate: RegexCandidate) -> bool:
            return candidate.value == "CASE-42"

    rules = resolve_regex_rules(
        labels=["case_id"],
        builtin_regexes=False,
        rules=[RegexRule(label="case_id", pattern=r"CASE-[0-9]+", validator=Validator())],
    )

    result = detect_regex_entities("CASE-41 CASE-42", rules=rules)
    assert [entity.value for entity in result.llm_entities] == ["CASE-42"]


def test_resolved_rule_owns_validator_until_deferred_execution_finishes() -> None:
    class CapturedState:
        expected = "CASE-42"

    def resolve_temporary_validator() -> tuple[
        ref[CapturedState],
        ref[Callable[..., bool]],
        str,
        list[ResolvedRegexRule],
    ]:
        state = CapturedState()

        def validate(candidate: RegexCandidate) -> bool:
            return candidate.value == state.expected

        rules = resolve_regex_rules(
            labels=["case_id"],
            builtin_regexes=False,
            rules=[RegexRule(label="case_id", pattern=r"CASE-[0-9]+", validator=validate)],
        )
        validator_id = rules[0].validator_id
        assert validator_id is not None
        assert validator_id in regex_detection._LOCAL_VALIDATORS
        return ref(state), ref(validate), validator_id, rules

    state_ref, validator_ref, validator_id, rules = resolve_temporary_validator()
    gc.collect()

    assert state_ref() is not None
    assert validator_ref() is not None
    assert validator_id in regex_detection._LOCAL_VALIDATORS
    assert "local_validator" not in rules[0].model_dump(mode="json")
    result = detect_regex_entities("CASE-42", rules=rules)
    assert [entity.value for entity in result.llm_entities] == ["CASE-42"]

    del rules
    gc.collect()

    assert state_ref() is None
    assert validator_ref() is None
    assert validator_id not in regex_detection._LOCAL_VALIDATORS


def test_repeated_temporary_validator_closures_do_not_grow_local_registry() -> None:
    gc.collect()
    initial_validator_ids = set(regex_detection._LOCAL_VALIDATORS)

    for expected in range(50):

        def validate(candidate: RegexCandidate, expected: int = expected) -> bool:
            return candidate.value == str(expected)

        resolve_regex_rules(
            labels=["number"],
            builtin_regexes=False,
            rules=[RegexRule(label="number", pattern=r"[0-9]+", validator=validate)],
        )

    del validate
    gc.collect()

    assert set(regex_detection._LOCAL_VALIDATORS) == initial_validator_ids


def test_custom_rule_can_accept_matches_without_llm_validation() -> None:
    rules = resolve_regex_rules(
        labels=["ticket"],
        builtin_regexes=False,
        rules=[RegexRule(label="ticket", pattern=r"TKT-\d+", validate_matches_with_llm=False)],
    )

    result = detect_regex_entities("TKT-123", rules=rules)

    assert result.llm_entities == []
    assert [entity.value for entity in result.accepted_entities] == ["TKT-123"]


@pytest.mark.parametrize(
    "rules",
    [
        [
            RegexRule(
                label="ticket",
                pattern=r"TKT-\d+",
                validate_matches_with_llm=False,
                detect_additional_matches=False,
            )
        ],
        [BuiltinRegex(label="email", validate_matches_with_llm=False, detect_additional_matches=False)],
    ],
)
def test_rule_can_disable_both_llm_validation_and_additional_detection(
    rules: list[BuiltinRegex | RegexRule],
) -> None:
    label = rules[0].label
    text = "TKT-123" if label == "ticket" else "alice@example.com"
    resolved = resolve_regex_rules(labels=[label], builtin_regexes=True, rules=rules)

    result = detect_regex_entities(text, rules=resolved)

    assert result.llm_entities == []
    assert [entity.value for entity in result.accepted_entities] == [text]


def test_custom_rule_ids_and_results_are_stable_when_rules_are_reordered() -> None:
    first = RegexRule(label="ticket", pattern=r"TKT-\d+")
    second = RegexRule(label="case", pattern=r"CASE-\d+")

    forward_rules = resolve_regex_rules(
        labels=["ticket", "case"],
        builtin_regexes=False,
        rules=[first, second],
    )
    reverse_rules = resolve_regex_rules(
        labels=["ticket", "case"],
        builtin_regexes=False,
        rules=[second, first],
    )

    forward_ids = {rule.label: rule.rule_id for rule in forward_rules}
    reverse_ids = {rule.label: rule.rule_id for rule in reverse_rules}
    assert forward_ids == reverse_ids

    text = "CASE-20 TKT-10"
    forward = detect_regex_entities(text, rules=forward_rules)
    reverse = detect_regex_entities(text, rules=reverse_rules)
    assert [entity.as_dict() for entity in forward.llm_entities] == [
        entity.as_dict() for entity in reverse.llm_entities
    ]


def test_same_span_label_conflict_survives_until_contextual_validation() -> None:
    rules = resolve_regex_rules(
        labels=["email", "company_contact"],
        builtin_regexes=True,
        rules=[RegexRule(label="company_contact", pattern=r"alice@example\.com")],
    )

    result = detect_regex_entities("alice@example.com", rules=rules)

    assert [(entity.value, entity.label) for entity in result.llm_entities] == [
        ("alice@example.com", "company_contact"),
        ("alice@example.com", "email"),
    ]


def test_match_cap_fails_without_including_matched_values_in_error() -> None:
    rules = resolve_regex_rules(
        labels=["token"],
        builtin_regexes=False,
        rules=[RegexRule(label="token", pattern=r"secret\d")],
    )

    with pytest.raises(RuntimeError, match="exceeded the maximum") as exc_info:
        detect_regex_entities("secret1 secret2", rules=rules, max_matches_per_rule=1)

    assert "secret1" not in str(exc_info.value)


def test_regex_entities_are_not_propagated_to_unvalidated_occurrences() -> None:
    rules = resolve_regex_rules(
        labels=["token"],
        builtin_regexes=False,
        rules=[RegexRule(label="token", pattern=r"(?<=allow:)ABC", validate_matches_with_llm=False)],
    )
    result = detect_regex_entities("allow:ABC deny:ABC", rules=rules)

    assert [(entity.start_position, entity.end_position) for entity in result.accepted_entities] == [(6, 9)]


def test_export_requires_registered_name_instead_of_direct_callable() -> None:
    def validator(candidate: RegexCandidate) -> bool:
        return bool(candidate.value)

    with pytest.raises(ValueError, match="registered validator names"):
        validate_exportable_regex_rules([RegexRule(label="ticket", pattern=r"TKT-\d+", validator=validator)])

    validate_exportable_regex_rules([RegexRule(label="ticket", pattern=r"TKT-\d+", validator="installed.ticket.v1")])


def test_export_ignores_callable_validator_on_disabled_custom_rule() -> None:
    def validator(candidate: RegexCandidate) -> bool:
        return bool(candidate.value)

    validate_exportable_regex_rules([RegexRule(label="ticket", pattern=r"TKT-\d+", validator=validator, enabled=False)])


def test_builtin_card_keeps_overlapping_candidates_after_long_unicode_prefix() -> None:
    prefix = "📝 No update. " * 5000 + "１２"
    # Non-ASCII digits are boundaries. The first candidate fails Luhn, but
    # the second starts inside it and must reach validation at its own offset.
    text = prefix + "1001 4111 1111 1111 1111٤"
    rules = resolve_regex_rules(labels=["credit_debit_card"], builtin_regexes=True, rules=[])
    result = detect_regex_entities(text, rules=rules)
    start = len(prefix)
    assert [(v.start, v.end, v.valid) for v in result.validation_trace] == [
        (start, start + 19, False),
        (start + 5, start + 24, True),
    ]
    assert [entity.value for entity in result.llm_entities] == ["4111 1111 1111 1111"]


@pytest.mark.parametrize("llm_validation", [False, True])
@pytest.mark.parametrize(
    ("value", "suffix"),
    [
        ("4111 1111 1111 1111", " 123"),
        ("4111-1111-1111-1111", "-123"),
        ("4111111111111111", " 123"),
        ("4111 1111 1111 1111", " 1234"),
        ("4222 2222 2222 2", " 123"),
        ("4000 0000 0000 0000006", ""),
    ],
)
def test_builtin_card_keeps_valid_group_boundary_before_numeric_code(
    value: str, suffix: str, llm_validation: bool
) -> None:
    text = f"Card {value}{suffix}."
    rules = resolve_regex_rules(
        labels=["credit_debit_card"],
        builtin_regexes=True,
        rules=[
            BuiltinRegex(
                label="credit_debit_card", validate_matches_with_llm=llm_validation, detect_additional_matches=False
            )
        ],
    )
    result = detect_regex_entities(text, rules=rules)
    entities = result.llm_entities if llm_validation else result.accepted_entities
    assert [(entity.value, entity.start_position, entity.end_position) for entity in entities] == [
        (value, 5, 5 + len(value))
    ]
    assert text[entities[0].start_position : entities[0].end_position] == value


@pytest.mark.parametrize(
    "value", ["4111111111111111123", "41111111111111111234", "4111 1111 1111 1112 123", "0000 0000 0000 0000 000"]
)
def test_builtin_card_does_not_recover_inside_digit_run_or_accept_invalid_card(value: str) -> None:
    result = detect_regex_entities(
        value, rules=resolve_regex_rules(labels=["credit_debit_card"], builtin_regexes=True, rules=[])
    )
    assert result.llm_entities == result.accepted_entities == []


def test_custom_card_pattern_retains_its_explicit_span() -> None:
    value = "4111 1111 1111 1111 123"
    rules = resolve_regex_rules(
        labels=["credit_debit_card"],
        builtin_regexes=False,
        rules=[RegexRule(label="credit_debit_card", pattern=value, validate_matches_with_llm=False)],
    )
    assert [entity.value for entity in detect_regex_entities(value, rules=rules).accepted_entities] == [value]


@pytest.mark.parametrize("validate_matches", [False, True])
@pytest.mark.parametrize(
    "value",
    [
        "4111 1111 1111 1111",
        "4111-1111-1111-1111",
        "4111111111111111",
        "3782 822463 10005",
        "3056-930902-5904",
    ],
)
def test_builtin_card_recovers_after_a_leading_identifier(value: str, validate_matches: bool) -> None:
    text = f"1001 {value} 12/25 CVV 123"
    rules = resolve_regex_rules(
        labels=["credit_debit_card"],
        builtin_regexes=True,
        rules=[BuiltinRegex(label="credit_debit_card", validate_matches_with_llm=validate_matches)],
    )

    result = detect_regex_entities(text, rules=rules)

    entities = result.llm_entities if validate_matches else result.accepted_entities
    assert [(entity.value, entity.start_position, entity.end_position) for entity in entities] == [
        (value, 5, 5 + len(value))
    ]


@pytest.mark.parametrize(
    "value", ["4111-1111 1111-1111", "411 11111 1111 1111", "4 111 1111 1111 1111", "4000 0000 0000 0000 006"]
)
def test_builtin_card_rejects_mixed_or_unsupported_group_layouts(value: str) -> None:
    result = detect_regex_entities(
        value, rules=resolve_regex_rules(labels=["credit_debit_card"], builtin_regexes=True, rules=[])
    )

    assert result.llm_entities == result.accepted_entities == []


@pytest.mark.parametrize("validate_matches", [False, True])
def test_builtin_card_never_extends_to_a_checksum_valid_adjacent_code(validate_matches: bool) -> None:
    # Both the 16-digit card and the 19-digit concatenation pass Luhn.
    value = "4111 1111 1111 1111"
    text = value + " 102"
    rules = resolve_regex_rules(
        labels=["credit_debit_card"],
        builtin_regexes=True,
        rules=[BuiltinRegex(label="credit_debit_card", validate_matches_with_llm=validate_matches)],
    )

    result = detect_regex_entities(text, rules=rules)

    entities = result.llm_entities if validate_matches else result.accepted_entities
    assert [(entity.value, entity.start_position, entity.end_position) for entity in entities] == [
        (value, 0, len(value))
    ]


@pytest.mark.parametrize("validate_matches", [False, True])
@pytest.mark.parametrize("separator", ["", " ", "-"])
@pytest.mark.parametrize(
    "digits",
    [
        "4000000000006",
        "40000000000002",
        "400000000000006",
        "4000000000000002",
        "40000000000000006",
        "400000000000000002",
        "4000000000000000006",
    ],
)
def test_builtin_card_supported_lengths_and_layouts(digits: str, separator: str, validate_matches: bool) -> None:
    value = separator.join([digits[:4], digits[4:8], digits[8:12], digits[12:]])
    text = f"Card: {value}; expiry 12/25"
    rules = resolve_regex_rules(
        labels=["credit_debit_card"],
        builtin_regexes=True,
        rules=[BuiltinRegex(label="credit_debit_card", validate_matches_with_llm=validate_matches)],
    )

    result = detect_regex_entities(text, rules=rules)

    entities = result.llm_entities if validate_matches else result.accepted_entities
    assert [(entity.value, entity.start_position, entity.end_position) for entity in entities] == [
        (value, 6, 6 + len(value))
    ]


def test_custom_card_matching_remains_non_overlapping() -> None:
    rules = resolve_regex_rules(
        labels=["credit_debit_card"],
        builtin_regexes=False,
        rules=[RegexRule(label="credit_debit_card", pattern=r"[0-9]{4}", validate_matches_with_llm=False)],
    )

    result = detect_regex_entities("11111111", rules=rules)

    assert [(entity.start_position, entity.end_position) for entity in result.accepted_entities] == [(0, 4), (4, 8)]


def test_url_trimming_does_not_rescan_each_suffix() -> None:
    class NoRescanUrl(str):
        def rstrip(self, chars: str | None = None) -> str:
            return NoRescanUrl(super().rstrip(chars))

        def count(self, *args: Any, **kwargs: Any) -> int:
            raise AssertionError("URL trimming must not repeatedly scan suffixes")

    value = NoRescanUrl("https://example.com/(balanced)" + ")." * 10000)
    assert regex_detection._trim_url_trailing_punctuation(value) == "https://example.com/(balanced)"


@pytest.mark.parametrize("closing", [")", "]", "}", "）", "】", "》", "」", "』"])
def test_url_trimming_handles_long_unbalanced_delimiters(closing: str) -> None:
    value = "https://example.com/path" + closing * 20000 + "."
    assert regex_detection._trim_url_trailing_punctuation(value) == "https://example.com/path"


@pytest.mark.parametrize("malformed", [{"valid": "false"}, {"valid": True, "reason": 123}])
def test_malformed_local_validation_result_fails_without_echoing_values(
    malformed: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    def validator(candidate: RegexCandidate) -> RegexValidationResult:
        return RegexValidationResult(**malformed)

    rules = resolve_regex_rules(
        labels=["token"],
        builtin_regexes=False,
        rules=[RegexRule(label="token", pattern="private-token", validator=validator, validate_matches_with_llm=False)],
    )
    with pytest.raises(RuntimeError, match="with TypeError") as exc:
        detect_regex_entities("private-token", rules=rules)
    assert "private-token" not in str(exc.value)
    assert "private-token" not in caplog.text


@pytest.mark.parametrize(
    ("label", "first", "second"),
    [
        ("ipv6", "abcd::1", "::ffff:192.0.2.1"),
        ("mac_address", "aAbB.1122.33cc", "aa-bb-11-22-33-cc"),
        ("mac_address", "aa:bb:11:22:33:cc", "aAbB.1122.33cc"),
        ("url", "WwW.example.org", "https://example.com"),
        ("url", "HTTPS://example.com", "Www.example.org"),
    ],
)
def test_builtin_literal_search_preserves_leftmost_candidate_and_unicode_offsets(
    label: str, first: str, second: str
) -> None:
    prefix = "📝 read. " * 30
    text = f"{prefix}{first} {second}"
    rules = resolve_regex_rules(labels=[label], builtin_regexes=True, rules=[])
    result = detect_regex_entities(text, rules=rules)
    assert [(v.start, v.end) for v in result.validation_trace] == [
        (len(prefix), len(prefix) + len(first)),
        (len(text) - len(second), len(text)),
    ]
    assert [item.value for item in result.llm_entities] == [first, second]


def test_mac_beyond_dense_punctuation_still_matches() -> None:
    text = ".x" * 5000 + " abcd.0123.4567"
    rules = resolve_regex_rules(labels=["mac_address"], builtin_regexes=True, rules=[])
    result = detect_regex_entities(text, rules=rules)
    assert [item.value for item in result.llm_entities] == ["abcd.0123.4567"]


@pytest.mark.parametrize("label", ["ipv6", "mac_address", "url"])
def test_literal_requirements_do_not_follow_a_label_or_rule_id(label: str) -> None:
    custom, stock = resolve_regex_rules(
        labels=[label], builtin_regexes=True, rules=[RegexRule(label=label, pattern="ticket")]
    )
    changed = stock.model_copy(update={"pattern": "ticket", "validator_id": None})
    for rule in (custom, changed):
        result = detect_regex_entities("ticket", rules=[rule])
        assert [item.value for item in result.llm_entities] == ["ticket"]


def test_only_stock_rules_can_stop_after_an_underfull_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    custom, stock = resolve_regex_rules(
        labels=["ipv4"], builtin_regexes=True, rules=[RegexRule(label="ipv4", pattern="192")]
    )
    scan = regex_detection._scan_batch
    positions: list[int] = []

    def record(*args: Any, **kwargs: Any) -> list[Any]:
        positions.append(args[3])
        return scan(*args, **kwargs)

    monkeypatch.setattr(regex_detection, "_scan_batch", record)
    text = "192.0.2.1" + " tail" * 100
    assert len(detect_regex_entities(text, rules=[stock]).llm_entities) == 1
    assert positions == [0]
    positions.clear()
    assert len(detect_regex_entities(text, rules=[custom]).llm_entities) == 1
    assert positions == [0, 3]


def test_email_literal_filter_needs_current_pattern_and_plain_text() -> None:
    class Wrapped(str):
        def rfind(self, *args: Any, **kwargs: Any) -> int:
            raise AssertionError("Unexpected use of the domain shortcut")

    (rule,) = resolve_regex_rules(labels=["email"], builtin_regexes=True, rules=[])
    drifted = rule.model_copy(update={"pattern": "staff@office", "validator_id": None})
    for text, pattern in (("staff@office", drifted), (Wrapped("staff@example.org"), rule)):
        result = detect_regex_entities(text, rules=[pattern])
        assert [item.value for item in result.llm_entities] == [text]


def test_regex_detection_config_json_schema_omits_local_validator() -> None:
    schema = RegexDetectionConfig.model_json_schema(mode="validation")

    assert "local_validator" not in schema["$defs"]["ResolvedRegexRule"]["properties"]
