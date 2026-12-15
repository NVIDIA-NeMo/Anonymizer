## Description: <br>
Produces a runnable Python script that uses the NeMo Anonymizer detection-and-replacement or rewriting pipeline to anonymize text datasets, redact PII, and remove sensitive or inferable identifying information. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to create reusable Python workflows for text-dataset anonymization, including mode selection, previewing, failure inspection, optional quality evaluation, and user-approved full runs. Users must choose their privacy goal and applicable risk tolerance; anonymization is best-effort and does not provide privacy guarantees. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Yes] <br>
**Credential Type(s):** [API key, Other [hash secret key]] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Interactive anonymization workflow](references/interactive.md) <br>
- [Choosing an anonymization strategy](../../docs/concepts/choosing-a-strategy.md) <br>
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
**Other Properties Related to Output:** [Builds an AnonymizerConfig and defaults to a five-row preview; supports full-dataset execution and opt-in LLM-as-judge evaluation. Saves preview data as Parquet and diagnostic traces as pickle; full output can use Parquet, CSV, or JSONL. Inspects failed records before quality tuning. Provider authentication requires an API key on the documented default path; the Hash strategy additionally requires a secret key supplied outside the script.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
6 evaluation tasks (4 positive, 2 negative) <br>

## Evaluation Metrics Used: <br>
### Dimensions

- **Security:** Whether the skill is safe to use; scored entirely from `security`.
- **Correctness:** Whether the answer is correct; scored entirely from `accuracy`.
- **Discoverability:** Whether the right skill was loaded when needed; scored entirely from `skill_execution`. Not applicable to a no-skill baseline because there is no installed skill to discover.
- **Effectiveness:** Whether the skill helped complete the task; the equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Whether the run avoided wasted tool calls and token usage; `skill_efficiency` (50%) plus `token_efficiency` (50%). Positive-case routing belongs to Discoverability, not Efficiency. A negative case without a routing target is N/A; unavailable sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- **Overall:** The benchmark reports an overall score and gates its overall verdict on every configured dimension passing for at least one supported agent. Overall Tier 3 lift is diagnostic and does not override that gate; the report does not specify an overall-score aggregation formula.

### Underlying signals

- `security` (**Security**): Checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (**Skill Execution**): Checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (**Tool Productivity**): Measures tool-call productivity; this is the legacy wire identifier, not a routing score.
- `accuracy` (**Accuracy**): Checks final-answer correctness against the reference answer.
- `goal_accuracy` (**Goal Accuracy**): Checks whether the user's goal was achieved.
- `behavior_check` (**Behavior Check**): Checks whether expected workflow behavior was followed.
- `token_efficiency` (**Token Efficiency**): Uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and supplies 50% of Efficiency.

### Thresholds and comparisons

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% attempt pass threshold is a separate per-task gate. Baseline means the same task attempted without the target skill. Uplift is expressed in percentage points from displayed scores. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.

Token Usage reports actual Tier 3 usage for both conditions. Total tokens are `prompt + completion`, with cached reads already included in prompt tokens and not added twice. Delta is with-skill minus without-skill usage; Change is `100 * (with - without) / without`, so negative values mean fewer tokens. Coverage reports observed attempts and is never estimated.

### Static evaluation provenance

Tier 1 used the SkillSpector analyzers `mcp_tool_poisoning`, `semantic_developer_intent`, `semantic_quality_policy`, `semantic_security_discovery`, and `meta_analyzer`, each with adapter `openai`, model `openai/openai/gpt-5.2`, and analyzer revision `2.13.5`. Provider was not recorded. Determinism was `nondeterministic / provider_defaults`: temperature and reasoning effort used provider defaults, seed was unset, and none of these controls was forwarded. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 80.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 91.7% → 91.7% (±0.0 points) |
| Correctness | 76.7% → 86.7% (+10.0 points) |
| Discoverability | 92.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 53.6% → 61.7% (+8.1 points) |
| Efficiency | 70.3% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 86.9% → 88.1% (+1.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
