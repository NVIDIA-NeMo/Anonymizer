# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Question sets for the System One decision API.

Two question sets:

* ``typed``: one keep question for the proposed label's family, plus per-label rules.
  When the label answer moves the span to another family, a second keep-only
  "recheck" call asks that family's question.
* ``typed_all``: all four family questions in one call (plus a span-boundary rule); the
  answer for the final label's family is used, so no recheck call is needed.

The rules come from the LLM validation prompt this replaced, split by label family. The wording was tuned on
pplx-decider-v1.2 (see ``anonymizer.config.decision`` for the calibrated models)."""

from __future__ import annotations

LABEL_QUESTION = "Which entity class best describes the marked span in this excerpt?"


TYPED_KEEP: dict[str, str] = {
    "value": "The span marked [[like this]] was flagged by a detector as '{label}'. Is it an actual concrete "
    "value written in the text (a specific date, time, URL, number, code, credential, address, amount, "
    "etc.)? Answer yes for any concrete value, even if it looks impersonal or belongs to an "
    "organization, report or schedule: these are always anonymized. Answer no if it is a placeholder "
    "or label name (e.g. 'name', 'email', 'date'); syntax or metadata in a structured format (a field "
    "name, column header, form label, keyword, or a speaker label in a transcript such as 'Doctor:'); "
    "or only part of a larger token (letters, digits or underscore directly touch the span, e.g. 'dem' "
    "inside 'demeanor'); or a generic time reference that is not a specific date or time ('today', "
    "'now', 'soon').",
    "name": "The span marked [[like this]] was flagged by a detector as '{label}'. Is it the actual name of a "
    "specific person or organization in this text? Answer yes for private individuals, companies, "
    "organizations, schools, courts and facilities. Answer no if it is a universally famous entity "
    "(e.g. 'Barack Obama'); a placeholder or label name (e.g. 'name', 'email', 'date'); syntax or "
    "metadata in a structured format (a field name, column header, form label, keyword, or a speaker "
    "label in a transcript such as 'Doctor:'); or only part of a larger token (letters, digits or "
    "underscore directly touch the span, e.g. 'dem' inside 'demeanor'); a kinship or family-role term "
    "('mother', 'uncle'); or a single initial letter (e.g. 'A.') tagged as a first name with no last "
    "name following.",
    "location": "The span marked [[like this]] was flagged by a detector as '{label}'. Is it an actual location "
    "(country, state, region, city, county, neighbourhood, named place or landmark) mentioned in "
    "this text? Answer yes even for well-known cities and countries: locations are "
    "quasi-identifiers. Answer no only if it is a placeholder or label name (e.g. 'name', 'email', "
    "'date'); syntax or metadata in a structured format (a field name, column header, form label, "
    "keyword, or a speaker label in a transcript such as 'Doctor:'); or only part of a larger token "
    "(letters, digits or underscore directly touch the span, e.g. 'dem' inside 'demeanor').",
    "attribute": "The span marked [[like this]] was flagged by a detector as '{label}'. Is it a value of a "
    "personal attribute (age, gender, sexuality, race or ethnicity, religion, political view, "
    "nationality, language, occupation, employment status, education, degree, field of study, "
    "blood type) stated in this text, including a value filled into a profile, form or table "
    "field? Answer no if it is a placeholder or label name (e.g. 'name', 'email', 'date'); syntax "
    "or metadata in a structured format (a field name, column header, form label, keyword, or a "
    "speaker label in a transcript such as 'Doctor:'); or only part of a larger token (letters, "
    "digits or underscore directly touch the span, e.g. 'dem' inside 'demeanor'); or a kinship or "
    "family-role term.",
}

LABEL_RULES: dict[str, str] = {
    "age": " Age rule: answer yes only when the number clearly refers to a person's age ('35 years old', 'aged "
    "35', 'John, 35'). Durations ('X years/months/days' of something), counts, prices, measurements, "
    "codes and dates are not ages. Numbers preceded by '$' are monetary values. If unclear, answer no.",
    "sexuality": " The word 'straight' rarely means sexuality; answer no unless the context absolutely implies "
    "sexuality.",
    "occupation": " 'Occupation' means a specific paid job title or profession (e.g. 'registered nurse', "
    "'software engineer', 'teacher', 'bartender'). Answer no for generic roles, activities or "
    "vague work-related nouns (e.g. 'volunteer', 'mentor', 'guide', 'partner', 'supplier', "
    "'helper').",
    "account_number": " Numbers preceded by '$' are monetary values, not account numbers.",
}

FAMILY_KEEP: dict[str, str] = {
    "value": "Is the marked span an actual concrete value written in the text (a specific date, time, URL, "
    "number, code, ID, credential, address, amount, etc.)? Answer yes for any concrete value, even if "
    "it looks impersonal or belongs to an organization, report or schedule. Answer no if it is a "
    "placeholder or label name (e.g. 'name', 'email', 'date'); syntax or metadata in a structured "
    "format (a field name, column header, form label, keyword, or a speaker label in a transcript such "
    "as 'Doctor:'); or only part of a larger token (letters, digits or underscore directly touch the "
    "span, e.g. 'dem' inside 'demeanor'); a generic time reference that is not a specific date or time "
    "('today', 'now', 'soon'); or the marked span runs past the value into extra words or grammatical "
    "particles (e.g. 'alice@example.com으로', '2020年に更新されます', 'HR team이'). Numbers preceded by '$' are "
    "monetary amounts, not account numbers.",
    "name": "Is the marked span the actual name of a specific person or organization (company, institution, "
    "school, publication, court, facility, department) in this text? Answer yes for private individuals "
    "and organizations. Answer no if it is a universally famous entity (e.g. 'Barack Obama'); a "
    "placeholder or label name (e.g. 'name', 'email', 'date'); syntax or metadata in a structured "
    "format (a field name, column header, form label, keyword, or a speaker label in a transcript such "
    "as 'Doctor:'); or only part of a larger token (letters, digits or underscore directly touch the "
    "span, e.g. 'dem' inside 'demeanor'); a kinship or family-role term ('mother', 'uncle'); a single "
    "initial letter (e.g. 'A.') with no last name following; or the marked span runs past the value "
    "into extra words or grammatical particles (e.g. 'alice@example.com으로', '2020年に更新されます', 'HR "
    "team이').",
    "location": "Is the marked span an actual location (country, state, region, city, county, neighbourhood, "
    "named place or landmark) mentioned in this text? Answer yes even for well-known cities and "
    "countries: locations are quasi-identifiers. Answer no if it is a placeholder or label name "
    "(e.g. 'name', 'email', 'date'); syntax or metadata in a structured format (a field name, "
    "column header, form label, keyword, or a speaker label in a transcript such as 'Doctor:'); or "
    "only part of a larger token (letters, digits or underscore directly touch the span, e.g. 'dem' "
    "inside 'demeanor'); or the marked span runs past the value into extra words or grammatical "
    "particles (e.g. 'alice@example.com으로', '2020年に更新されます', 'HR team이').",
    "attribute": "Is the marked span a value of a personal attribute (age, gender, sexuality, race or "
    "ethnicity, religion, political view, nationality, language, occupation, employment status, "
    "education, degree, field of study, blood type) stated in this text, including a value filled "
    "into a profile, form or table field? Answer no if it is a placeholder or label name (e.g. "
    "'name', 'email', 'date'); syntax or metadata in a structured format (a field name, column "
    "header, form label, keyword, or a speaker label in a transcript such as 'Doctor:'); or only "
    "part of a larger token (letters, digits or underscore directly touch the span, e.g. 'dem' "
    "inside 'demeanor'); a kinship or family-role term; or the marked span runs past the value "
    "into extra words or grammatical particles (e.g. 'alice@example.com으로', '2020年に更新されます', 'HR "
    "team이'). If it is an age: yes only when the number clearly refers to a person's age ('35 "
    "years old', 'aged 35', 'John, 35'); durations, counts, prices, measurements, codes and dates "
    "are not ages; if unclear, no. If it is an occupation: it must be a specific paid job title or "
    "profession ('registered nurse', 'teacher'), not a generic role or vague work noun "
    "('volunteer', 'mentor', 'partner', 'helper'). The word 'straight' is sexuality only if the "
    "context absolutely implies it.",
}
