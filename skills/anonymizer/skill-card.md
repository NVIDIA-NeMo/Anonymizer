## Description: <br>
Produces a runnable Python script that calls the NeMo Anonymizer detection and replacement or rewriting pipeline to anonymize text datasets, redact PII, and remove sensitive or inferable identifying information. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache-2.0 <br>
## Use Case: <br>
Developers and data engineers use this skill to build reusable Python scripts for text-dataset anonymization with NeMo Anonymizer. The interactive workflow asks users to choose the mode and privacy requirements, previews results and inspects failures before a user-approved full run, and supports opt-in quality evaluation. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Yes] <br>
**Credential Type(s):** [API key] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Interactive workflow](references/interactive.md) <br>
- [Choosing a strategy](../../docs/concepts/choosing-a-strategy.md) <br>
- [Troubleshooting](../../docs/troubleshooting.md) <br>
- [Detection](../../docs/concepts/detection.md) <br>
- [Evaluation](../../docs/concepts/evaluation.md) <br>
- [Model configuration](../../docs/concepts/models.md) <br>
- [Self-hosting GLiNER](../../docs/concepts/self-hosting-gliner.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Code, Files] <br>
**Output Format:** [A single runnable Python script] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Named after the dataset and designed for reuse; previews five rows by default, supports an explicit full-run option and opt-in LLM-as-judge evaluation, and inspects failed records. Anonymization is best-effort and does not provide privacy guarantees; outputs may require human review.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
6 evaluation tasks (4 positive, 2 negative) <br>

## Evaluation Metrics Used: <br>
### Benchmark dimensions

- **Security:** Checks whether the skill is safe to use; scored entirely from `security`.
- **Correctness:** Checks final-answer correctness; scored entirely from `accuracy`.
- **Discoverability:** Checks whether the right skill was loaded when needed; scored entirely from `skill_execution`. This dimension is not applicable to the no-skill baseline because there is no installed skill to discover.
- **Effectiveness:** Checks whether the skill helped complete the task; the equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Checks avoidance of wasted tool calls and token usage; combines tool-call productivity, using the legacy `skill_efficiency` wire identifier (50%), with `token_efficiency` (50%). Positive-case routing belongs to Discoverability. A negative case without a routing target is N/A; unavailable sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

### Underlying evaluation signals

- **`security` (Security):** Checks unsafe operations, secret leakage, and unauthorized access.
- **`accuracy` (Accuracy):** Checks final-answer correctness against the reference answer.
- **`skill_execution` (Skill Execution):** Checks expected skill selection, avoidance of decoys, and workflow execution.
- **`goal_accuracy` (Goal Accuracy):** Checks whether the user's goal was achieved.
- **`behavior_check` (Behavior Check):** Checks adherence to expected workflow behavior.
- **`skill_efficiency` (Tool Productivity):** Measures tool-call productivity; routing is scored under Discoverability rather than this signal.
- **`token_efficiency` (Token Efficiency):** Uses actual uncached prompt plus completion token usage and supplies 50% of Efficiency.

### Scoring and usage interpretation

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The overall verdict is PASS only when every configured dimension passes for at least one supported agent; lift is diagnostic and does not override this gate. The 50% per-attempt pass threshold is a separate task-level gate.

Baseline means the same task attempted without the target skill. Uplift is calculated from displayed scores in percentage points. Shared-source comparisons use the same signals and weights in both conditions without replacing full dimension scores or changing the publication verdict. The Efficiency shared-source comparison includes only Token Efficiency.

Token-usage totals are prompt plus completion tokens, with cached reads already included in prompt tokens. Efficiency uses `(prompt - cached) + completion`. Usage delta is with-skill minus without-skill tokens; percentage change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed attempts and is never estimated. <br>


## Evaluation Results: <br>
> **Publication permitted**

> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 78.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 91.7% → 83.3% (-8.4 points) |
| Correctness | 76.7% → 86.7% (+10.0 points) |
| Discoverability | 92.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 56.0% → 61.7% (+5.7 points) |
| Efficiency | 68.8% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 88.3% → 87.6% (-0.7 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
Not determined (no version metadata found) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
