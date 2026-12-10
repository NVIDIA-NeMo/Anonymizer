## Description: <br>
Produces a runnable Python script that uses the NeMo Anonymizer detection and replacement or rewriting pipeline to anonymize text datasets and remove sensitive or inferable identifying information. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 <br>
## Use Case: <br>
Developers and data engineers use this skill to create reusable Python scripts for text-dataset anonymization, PII redaction, and free-text de-identification. The workflow requires user-selected privacy settings, preview and failure inspection before an approved full run, and offers optional diagnostic evaluation without promising privacy guarantees. <br>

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
**Output Format:** [A single runnable Python script named after the dataset] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Builds an AnonymizerConfig; defaults to a five-row preview; supports approved full-dataset execution and opt-in LLM-as-judge evaluation. The supplied template saves preview data as Parquet and a trace as pickle, and supports full-run output in Parquet, CSV, or JSONL. Failed records must be inspected rather than treated as anonymized; output provides no privacy guarantee.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
6 evaluation tasks (4 positive, 2 negative) <br>

## Evaluation Metrics Used: <br>
### Benchmark dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Whether the skill is safe to use. | `security` (100%) |
| Correctness | Whether the answer is correct. | `accuracy` (100%) |
| Discoverability | Whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Whether the skill helped complete the task, equally weighting goal completion and expected workflow adherence. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Whether the run avoided wasted tool calls and token usage, equally weighting tool-call productivity and token efficiency. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Underlying signals

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is the legacy wire id, and routing is scored under Discoverability.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): measures actual uncached prompt plus completion usage, contributing 50% of Efficiency.

### Scoring and usage definitions

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is PASS at +5 points or more and FAIL at -10 points or less, with intermediate values NEUTRAL; lift is diagnostic and does not override the verdict gate. The 50% attempt pass threshold is a separate per-task gate. A negative case without a routing target is N/A; unavailable sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

Baseline means the same task attempted without the target skill. Uplift is the difference between displayed scores in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.

Token Usage reports actual Tier 3 usage for each observed agent/case pair and both conditions. Total tokens are prompt + completion, with cached reads already included in prompt and not added twice. Efficiency uses (prompt - cached) + completion. Delta is with-skill minus without-skill usage; Change is 100 * (with - without) / without, so negative values mean fewer tokens. Coverage records observed attempts and is never estimated.

Tier 1 checks static validation, Tier 2 checks semantic deduplication, and Tier 3 checks live agent evaluation. Tier 1 model scans were nondeterministic with provider defaults; temperature, seed, and reasoning effort were not set or forwarded. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 79.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 91.7% → 83.3% (-8.4 points) |
| Correctness | 76.7% → 86.7% (+10.0 points) |
| Discoverability | 93.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 53.6% → 62.9% (+9.3 points) |
| Efficiency | 71.2% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 88.0% → 88.2% (+0.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
