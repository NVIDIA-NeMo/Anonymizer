## Description: <br>
Produces a runnable Python script using the NeMo Anonymizer detection-and-replacement or rewrite pipeline to anonymize text datasets, redact PII, and remove sensitive or inferable identifying information. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 <br>
## Use Case: <br>
Developers and data engineers use this skill to build reusable Python anonymization scripts for text datasets, with user-selected privacy settings, mandatory previews, failure inspection, optional quality evaluation, and full runs only after user approval. Anonymization is best-effort and does not provide privacy guarantees; outputs may require human review. <br>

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
**Output Format:** [A single runnable Python script named after the dataset] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Builds AnonymizerConfig and defaults to a five-row preview; saves preview data as Parquet and diagnostic traces as pickle. Supports full-dataset execution after approval and opt-in, separate LLM-as-judge evaluation. Failed records must not be treated as successfully anonymized; secrets must not be embedded in the script.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
6 evaluation tasks (4 positive, 2 negative) <br>

## Evaluation Metrics Used: <br>
### Reported benchmark dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Whether the skill is safe to use. | `security` (100%) |
| Correctness | Whether the answer is correct. | `accuracy` (100%) |
| Discoverability | Whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Whether the skill helped complete the task, combining goal completion and expected workflow adherence equally. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Whether the run avoided wasted tool calls and token usage. | `skill_efficiency` (50%) + `token_efficiency` (50%) |
| Overall | Overall score displayed in Results at a Glance; the benchmark does not specify its numeric aggregation formula. The overall verdict passes only when every configured dimension passes for at least one supported agent. | Configured dimension pass gate; lift is diagnostic and does not override this gate. |

### Underlying signals

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is a legacy wire ID, and routing is scored under Discoverability.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): uses actual uncached prompt plus completion usage, contributing 50% of Efficiency.

### Scoring and comparison rules

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% attempt pass threshold is a separate per-task gate. N/A sources are omitted, remaining weights are renormalized, and affected dimensions are marked partial. Positive-case skill routing is measured under Discoverability; a negative case without a routing target is N/A.

Baseline means the same task attempted without the target skill. Uplift is the difference between displayed scores in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or alter the publication verdict.

Token usage totals are prompt plus completion tokens; prompt includes cached reads, so cached tokens are not added twice. Efficiency instead uses `(prompt - cached) + completion`. Token delta is with-skill minus without-skill usage; percentage change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed attempts rather than estimates. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 79.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 91.7% → 91.7% (±0.0 points) |
| Correctness | 76.7% → 86.7% (+10.0 points) |
| Discoverability | 91.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 56.0% → 60.3% (+4.3 points) |
| Efficiency | 68.0% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 86.9% → 86.0% (-0.9 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
