<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Models

Anonymizer uses LLMs for entity detection, replacement, and rewriting. Models are configured via YAML and mapped to workflow roles.

---

## Defaults

Plain `Anonymizer()` uses Anonymizer's bundled provider and model configs — not DataDesigner's machine-local defaults from `~/.data-designer/model_providers.yaml`. Bundled providers live at [`providers.yaml`](https://github.com/NVIDIA-NeMo/Anonymizer/blob/main/src/anonymizer/config/default_model_configs/providers.yaml); bundled models at [`models.yaml`](https://github.com/NVIDIA-NeMo/Anonymizer/blob/main/src/anonymizer/config/default_model_configs/models.yaml).

The bundled GLiNER2 detector points to a loopback endpoint. Start a compatible local server before
calling `Anonymizer.run()`, or construct a client with `create_anonymizer()` and either `NativeGliner`
or `GlinerEndpoint`. See [Self-hosting GLiNER2](self-hosting-gliner.md). Set your API key for the
remaining models hosted on [OpenRouter](https://openrouter.ai):

```bash
export OPENROUTER_API_KEY="your-openrouter-api-key"
```

!!! note "Provider data handling"

    Anonymizer sends prompts and text snippets to your configured model provider. If data must stay in your trusted environment, use a trusted/local provider endpoint.

| Alias | Model | Used by |
|-------|-------|---------|
| `gliner-pii-detector` | [`fastino/gliner2-privacy-filter-PII-multi`](https://huggingface.co/fastino/gliner2-privacy-filter-PII-multi) | Entity detection (NER), via a compatible local endpoint |
| `gpt-oss-120b` | [`openai/gpt-oss-120b`](https://openrouter.ai/openai/gpt-oss-120b) | Detection validation & augmentation, replacement, replace evaluation, rewriting |
| `nemotron-30b-thinking` | [`nvidia/nemotron-3-nano-30b-a3b`](https://openrouter.ai/nvidia/nemotron-3-nano-30b-a3b) | Latent detection, rewrite evaluation, final judge |
| `nemotron-super` | [`nvidia/nemotron-3-super-120b-a12b`](https://openrouter.ai/nvidia/nemotron-3-super-120b-a12b) | Entity coverage evaluation |

Each pipeline stage has a **role** mapped to one of these aliases. See the full role list in the bundled configs: [`detection.yaml`](https://github.com/NVIDIA-NeMo/Anonymizer/blob/main/src/anonymizer/config/default_model_configs/detection.yaml), [`replace.yaml`](https://github.com/NVIDIA-NeMo/Anonymizer/blob/main/src/anonymizer/config/default_model_configs/replace.yaml), [`rewrite.yaml`](https://github.com/NVIDIA-NeMo/Anonymizer/blob/main/src/anonymizer/config/default_model_configs/rewrite.yaml).

---

## Custom providers

Pass `model_providers` when you need non-default endpoints—for example OpenAI, NVIDIA Build, a managed
GLiNER2 service, or an internal inference deployment. Plain `Anonymizer()` uses the bundled loopback
detector and [OpenRouter](https://openrouter.ai) LLM settings; override when your models point
at different provider names or URLs.

For managed local GLiNER2 and vLLM generation endpoints, see
[Deploy local models](inference-services.md). That guide covers host and GPU
container deployment, immutable plans, launch receipts, cleanup, and
provider configuration.

Set your API keys first:

```bash
export NVIDIA_API_KEY="your-nvidia-api-key"  # Used by the nvidia provider (build.nvidia.com)
export OPENAI_API_KEY="your-openai-api-key"
export OPENROUTER_API_KEY="your-openrouter-api-key"

```

=== "YAML"

    Define providers in a YAML file and pass the path to `Anonymizer`.

    ```yaml
    providers:
      - name: nvidia
        endpoint: https://integrate.api.nvidia.com/v1
      - name: openai
        endpoint: https://api.openai.com/v1
      - name: openrouter
        endpoint: https://openrouter.ai/api/v1
    ```

    ```python
    from anonymizer import Anonymizer

    anonymizer = Anonymizer(model_providers="my_providers.yaml")
    ```

=== "Python"

    Construct `ModelProvider` objects directly in code.

    ```python
    import os
    from anonymizer import Anonymizer, ModelProvider

    providers = [
        ModelProvider(
            name="nvidia",
            endpoint="https://integrate.api.nvidia.com/v1",
            api_key=os.environ["NVIDIA_API_KEY"],
        ),
        ModelProvider(
            name="openai",
            endpoint="https://api.openai.com/v1",
            api_key=os.environ["OPENAI_API_KEY"],
        ),
        ModelProvider(
            name="openrouter",
            endpoint="https://openrouter.ai/api/v1",
            api_key=os.environ["OPENROUTER_API_KEY"],
        ),
    ]

    anonymizer = Anonymizer(model_providers=providers)
    ```

The bundled model configs reference `provider: openrouter`, so keep the `openrouter` provider in your list (or pass matching `model_configs=`) — `Anonymizer` validates that every model config's `provider` name resolves to a configured provider. After defining providers, reference them from your model configs as described below.

---

## Custom models

Override specific roles by passing a unified YAML path to `Anonymizer(model_configs=...)`. The `provider` field references a provider by name from the custom providers defined above.

```yaml
# my_models.yaml
selected_models:
  detection:
    entity_detector: gliner-pii-detector
    entity_validator: gpt5
    entity_augmenter: gpt5
    latent_detector: claude-sonnet
  replace:
    replacement_generator: gpt5

model_configs:
  - alias: gliner-pii-detector
    model: fastino/gliner2-privacy-filter-PII-multi
    provider: local-gliner2
    inference_parameters:
      max_parallel_requests: 16
      timeout: 120
  - alias: gpt5
    model: gpt-5
    provider: openai
    inference_parameters:
      max_tokens: 16384
      temperature: 0.3
      timeout: 300
  - alias: claude-sonnet
    model: anthropic/claude-sonnet-4
    provider: openrouter
    inference_parameters:
      max_tokens: 8192
      temperature: 0.3
      timeout: 300
```

```python
anonymizer = Anonymizer(
    model_configs="my_models.yaml",
    model_providers=providers,  # or "my_providers.yaml"
)
```

You can pass `model_configs` as either a YAML file path or a YAML string.

Reasoning models need a larger `max_tokens` than non-reasoning ones because hidden reasoning spends the budget before the answer is written; the bundled configs use 8192-16384. Raise `inference_parameters.max_tokens` for an alias when dropped rows' `failed_records` reason names `max_tokens`. A larger budget also takes longer to generate: the bundled configs pair it with `timeout: 300` (seconds). Without `inference_parameters.timeout`, a request times out after 60 seconds, and dropped rows' reason says the request `timed out`.

Schema-constrained output has not been measured on reasoning models with thinking enabled. Anonymizer sends the augmenter's constraint the same way; the `_augmentation_response_format` trace column records, per row, whether the constraint was sent, fell back, or appears to have been ignored. See [Detection](detection.md#how-it-works).

To turn the augmenter's schema off for one model, set `response_format: {type: text}` in that alias's `inference_parameters.extra_body`. The augmenter then sends that setting instead of the schema and asks for a fenced JSON reply, for that model alone; other aliases keep the schema. Use it when a model loops until `max_tokens` or mangles its output under the constrained format: for example, when the augmenter's `failed_records` reasons name `max_tokens`, or its responses are malformed, and the same model does not fail that way without the schema.

```yaml
  - alias: my-model
    model: my-org/my-model
    provider: my-provider
    inference_parameters:
      max_tokens: 16384
      extra_body:
        response_format: {type: text}
```

Roles you don't override keep their default alias selections, but those aliases must still exist in your `model_configs` pool.

The rewrite role `entity_classifier` is an exception: when omitted, it uses your effective
`disposition_analyzer` selection. It classifies custom explicit entity labels as direct or
quasi-identifiers; records containing only default labels skip this LLM call. To select a
separate classifier, add both aliases to your model pool and configure:

```yaml
selected_models:
  rewrite:
    disposition_analyzer: my-rewrite-model
    entity_classifier: my-classification-model
```

!!! tip "Validate your config"

    Use [`anonymizer.validate_config(config)`](../reference/anonymizer/interface/anonymizer.md) (or [`anonymizer validate`](../reference/anonymizer/interface/cli/main.md) from the CLI) after changing model configs to catch alias mismatches before processing data.


### Validator pools

`entity_validator` accepts either a single alias (shown above) or a list of aliases. A list forms a **validator pool** with two jobs:

1. **Load spreading.** [Chunked validation](detection.md#chunked-validation) dispatches each chunk to the next alias in round-robin order, aggregating quota across equivalent endpoints when a single alias would hit the provider's rate limits (tokens-per-minute or requests-per-minute quotas).
2. **Failover.** If a chunk's assigned alias can't complete the call (an unrecoverable rate limit, a 5xx that didn't clear on retry, a malformed response), the same chunk is automatically retried against the other aliases in your pool before the row is given up on. A row is only dropped when *every* alias in the pool has failed for the same chunk. Single-alias pools have nothing to fall back to, so they behave the same as not using a pool.

```yaml
selected_models:
  detection:
    entity_detector: gliner-pii-detector
    entity_validator:
      - gpt5-primary
      - gpt5-secondary
    entity_augmenter: gpt5-primary
    latent_detector: claude-sonnet
```

Every alias in the pool must also appear in `model_configs`; `anonymizer validate` flags unknown aliases by index. A scalar value remains valid and is equivalent to a one-element list.

!!! warning "`max_parallel_requests` is enforced per alias"

    A pool with N aliases effectively allows up to `sum(max_parallel_requests for alias in pool)` concurrent validator calls per row when chunks exist. Budget your provider rate limits accordingly — the whole point of pooling is to multiply in-flight requests, but the multiplication is real.

    Pool aliases should target **equivalent models** (same model family, similar quality). Mixing heterogeneous models produces inconsistent validation across chunks in the same row and is almost always a misconfiguration.


### Choosing custom models

For Anonymizer, the best overall leaderboard model is not always the best default for every role.
Some roles are simple classification or constrained JSON generation tasks, while others require deeper
reasoning about privacy risk, long-context rewriting, and leakage repair (see [Risk tolerance](rewrite.md#risk-tolerance)).

Use benchmarks as signals for role fit, not as a single global ranking.

#### Most useful benchmark signals

| Benchmark | What it predicts well in Anonymizer |
|--------------------|-------------------------------------|
| `IFBench` | Following detailed instructions, producing constrained outputs, and obeying prompt rules. |
| `AA-Omniscience Accuracy` | Recovering the right facts without dropping important information. |
| `AA-Omniscience Non-Hallucination` | Avoiding invented entities, facts, or unsupported claims. |
| `AA-LCR` | Handling long prompts with tagged text, domain guidance, replacement maps, and evaluation context. |
| `Humanity's Last Exam` / `GPQA Diamond` | General reasoning depth for privacy-sensitive planning and rewriting. |

Also consider operational constraints like latency, output speed, and verbosity, since they drive cost and practical throughput.

#### Practical guidance

- Use your strongest models for `latent_detector`, `disposition_analyzer`, `rewriter`, and `repairer`.
- Use mid-tier models for `entity_augmenter`, `meaning_extractor`, and `replacement_generator`.
- Use smaller or faster models for `entity_validator`, `domain_classifier`, `qa_generator`, and `evaluator`.
- Do not optimize every role for peak leaderboard rank. Optimize the hard-to-recover privacy and rewrite steps for quality. Optimize bounded steps for reliability per token.

## Size requests for a deployment

A model alias can point to deployments with different templates and context windows. For each
alias you want to check, supply the active window and a counter for that exact deployment.
Wrap the SDK operation in `deployment_budgets`. The example assumes your configured model alias
is `local-chat`. Replace the example window and revision with your deployment's values.

```python
import anonymizer as a


def run_sized(sdk, config, data, count_local_prompt):
    sizes: list[a.RequestSize] = []
    deployment = a.DeploymentBudget(
        window=32768,
        revision="local-chat-v1",
        count_payload=count_local_prompt,
        observe=sizes.append,
    )
    with a.deployment_budgets({"local-chat": deployment}):
        result = sdk.run(config=config, data=data)
    return result, sizes
```

The counter receives a copy of the translated provider body. It can contain private source text,
schemas, tool definitions and previous answers. Keep it local. Use a pure, thread-safe counter that
applies the deployed template, including the generation prompt. Return the exact prompt token count
or `None` when the template or inputs are unsupported. A failed counter raises an error.
Speculative reads and candidate partitions can invoke the counter without sending anything.

The SDK compares the prompt plus the effective reply cap and any additional reasoning allowance
with the window. Supply `reply_tokens` only for a known deployment default when the adapter omits
the cap. Set `additional_reasoning_tokens` only for reasoning outside the cap. Neither option changes
the request. Missing facts give `fits=None` and leave the decision to the provider. Unconfigured aliases
continue to use their existing behavior. Specify every possible alias in a pool to cover the whole pool.

The observer receives count-only facts for each checked dispatch decision, including a local refusal.
Inspect `alias`, `revision`, `api`, `prompt_tokens`, `reply_tokens`, `reply_basis`, `fits` and `reason`.
A correction with new conversation history needs its own check. A provider's transport retries can
send the same body more than once. Use provider usage records to measure actual traffic.
Token fit does not guarantee a complete reply or a releasable result. Graph operation limits, detector
read sizes and template character ceilings still apply independently.
