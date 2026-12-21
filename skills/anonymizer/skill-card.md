## Description: <br>
Produces a runnable Python script that calls the NeMo Anonymizer detection and replacement or rewriting pipeline to redact PII and remove sensitive or inferable identifying information from text datasets. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache-2.0 <br>
## Use Case: <br>
Developers and data engineers use this skill to create reusable scripts for text-dataset anonymization, with user-selected Replace or Rewrite modes, preview inspection, optional quality evaluation, and user approval before full execution. <br>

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
- [Models and validator pools](../../docs/concepts/models.md) <br>
- [Self-hosting GLiNER](../../docs/concepts/self-hosting-gliner.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Code, Files] <br>
**Output Format:** [A single runnable Python script (.py)] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Dataset-named script with preview as the default, full execution and optional LLM-as-judge evaluation flags, saved preview data and diagnostic traces, and configurable full-run output. Failed records must be inspected rather than treated as anonymized. Anonymization is best-effort and provides no privacy guarantee; human review may be needed.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
6 evaluation tasks (4 positive, 2 negative) <br>

## Evaluation Metrics Used: <br>
### Benchmark dimensions

| Dimension | Definition and scored signals |
|---|---|
| Security | Whether the skill is safe to use; `security` supplies 100% of the score. |
| Correctness | Whether the answer is correct; `accuracy` supplies 100% of the score. |
| Discoverability | Whether the right skill was loaded when needed; `skill_execution` supplies 100% of the score. Not applicable to the no-skill baseline. |
| Effectiveness | Whether the skill helped complete the task; equal-weight mean of goal completion (`goal_accuracy`, 50%) and expected workflow adherence (`behavior_check`, 50%). |
| Efficiency | Whether wasted tool calls and token usage were avoided; tool-call productivity (`skill_efficiency`, 50%) and `token_efficiency` (50%). N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. |

### Underlying signals

- `security`: checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution`: checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency`: measures tool-call productivity; this is the legacy wire identifier, and routing is scored under Discoverability rather than Efficiency.
- `accuracy`: checks final-answer correctness against the reference answer.
- `goal_accuracy`: checks whether the user's goal was achieved.
- `behavior_check`: checks whether the expected workflow behavior was followed.
- `token_efficiency`: measures actual uncached prompt plus completion usage; contributes 50% of Efficiency.

### Scoring and usage interpretation

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; lift is diagnostic and does not override the verdict gate. The 50% attempt pass threshold is a separate per-task gate. Shared-source comparisons use the same signals and weights in both conditions without replacing full dimension scores. Token usage totals are prompt plus completion, including cached reads only once; Efficiency uses uncached prompt plus completion. Token change is `100 * (with - without) / without`, and negative values indicate fewer tokens. Coverage records observed agent/case execution rather than estimated coverage. <br>


## Evaluation Results: <br>
> **Publication permitted**

> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 80.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 91.7% → 83.3% (-8.4 points) |
| Correctness | 76.7% → 93.3% (+16.6 points) |
| Discoverability | 93.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 54.8% → 62.9% (+8.1 points) |
| Efficiency | 69.5% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 86.3% → 87.2% (+0.9 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
Not determined (no version metadata found) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
