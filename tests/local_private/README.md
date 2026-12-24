# Local Rewrite caller experiment

This synthetic, offline example uses the existing public `Rewrite` evaluator and
repair callbacks. A caller explicitly supplies approved facts and one sensitive
literal. The test exercises staged and combined workflows, with zero, two and three
repair iterations, scripted model responses, and a name missed by the detector.
Each repair consumes the existing budget and gets a fresh model privacy evaluation.
Run with `PYTHONPATH=$PWD/src:$PWD DATA_DESIGNER_DISABLE_TELEMETRY=1 ../../final/.venv/bin/python -m pytest -q tests/local_private/test_rewrite_safe_facts.py`.

The caller must verify the fact is safe to disclose, including in combination with
other facts. Exact matching uses word bounds and withholds a conflicting number in the same exact declared wording. It cannot identify contradictions with changed wording, formats or units, and multiple explicitly declared matching contexts are treated as authorized. Literal matching misses variants, paraphrases and unknown identifiers;
name review can miss names or flag ordinary words. A qualifying model verdict is
not a privacy guarantee. Restoration can itself create inference risk; retain the
existing privacy checks and human review. This example does not establish numeric
retention for arbitrary content, handle long context or change defaults. It is
private local evidence, not a general product recipe or a reason to lift holds.
