# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source witnesses for retained mailboxes and domains in opt-in Rewrite review."""

from __future__ import annotations

import unicodedata
from collections.abc import Iterator

import regex

from anonymizer.config.regex import BuiltinRegex
from anonymizer.engine.detection.regex_detection import detect_regex_entities, resolve_regex_rules
from anonymizer.engine.graph_core.span import Span

# Scan maximal dotted tokens so a suffix of a longer host cannot trigger an edit.
_HOST = regex.compile(r"(?<![\p{L}\p{M}\p{N}_.-])[\p{L}\p{M}\p{N}_-]++(?:\.[\p{L}\p{M}\p{N}_-]++)++")


def _key(value: str) -> str:
    return unicodedata.normalize("NFC", value).lower()


def addresses(text: str) -> Iterator[tuple[str, Span]]:
    """Use the existing local email grammar, validation, match cap and timeout."""
    if "@" not in text:
        return
    direct = BuiltinRegex(label="email", validate_matches_with_llm=False, detect_additional_matches=False)
    rules = resolve_regex_rules(labels=["email"], builtin_regexes=True, rules=[direct])
    result = detect_regex_entities(text, rules=rules)
    for entity in result.accepted_entities:
        yield entity.value, Span(entity.start_position, entity.end_position)


def retained_email_parts(source: tuple[tuple[str, Span], ...], candidate: str) -> Iterator[tuple[Span, Span]]:
    """Match a local part only in an address. A complete domain can also stand alone."""
    if not source:
        return
    whole: dict[str, Span] = {}
    mailboxes: dict[str, Span] = {}
    domains: dict[str, Span] = {}
    for address, span in source:
        local, domain = address.split("@")
        at = span.start + len(local)
        whole.setdefault(_key(address), span)
        mailboxes.setdefault(_key(local), Span(span.start, at))
        domains.setdefault(_key(domain), Span(at + 1, span.end))

    covered = set()
    for address, span in addresses(candidate):
        local, _ = address.split("@")
        at = span.start + len(local)
        if original := whole.get(_key(address)):
            yield span, original
            covered.add(at + 1)
        elif mailbox := mailboxes.get(_key(local)):
            yield Span(span.start, at), mailbox
    for match in _HOST.finditer(candidate):
        if match.start() not in covered and (domain := domains.get(_key(match[0]))):
            yield Span(*match.span()), domain
