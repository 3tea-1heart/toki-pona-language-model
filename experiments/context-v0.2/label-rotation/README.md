# Can relabeling explain Qwen's abstention?

Follow-up to the v0.2 public diagnostic. The same 24 held-out-to-v0.1 items are reused here, so this is an exploratory analysis, **not a new blind test or a benchmark gain**.

In v0.2 the two specific answers were always A and B, and “cannot determine” was always U. Qwen picked U for all items. We now display the three semantic choices as A, B, C, and run **all six permutations per item**. “Cannot determine” goes equally often in each display slot. Each displayed letter is bound to the same screen position; this design separates semantic choice from the combined letter/position preference, not letter identity from screen position.

For each presentation, record the next-token scores of A, B, and C, then take the largest to obtain the raw forced choice. Separately, align scores by semantic option and average across the six permutations before taking the largest. This cancels a constant additive preference for a display label, not all prompt/order effects. Repeat without the context. With no context, items within a triad have identical inputs, so a deterministic score cannot distinguish the three answers. Cache those identical prompts only; every actual model evaluation resets its context.

Same official [Qwen3-0.6B Q8_0 weights](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) as v0.1/v0.2, SHA-256 `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`. node-llama-cpp 3.22.4, Node 24, CPU with 6 threads, no training or external inference. We constrain scoring to A/B/C candidate token logits; there is no free-form generation in this diagnostic.

- `results.jsonl`: one row per scenario; each run gives the semantic ordering of the three display slots, followed by three logits with context and three without, both by display order.
- `summary.json`: score, all-three-correct per triad, recall of unknown cases, false abstention, raw label/semantic distributions, plus a diagnostic in which the evaluator tells the scoring rule the answer exists and compares only the two named options. That last metric is **not** usable as a normal deployment score.
- `test_analysis.py`: synthetic checks that distinguish a model reading the relationship, a model always choosing displayed A, and a model always choosing “cannot determine.”

```sh
npm install
node run.mjs /path/to/Qwen3-0.6B-Q8_0.gguf ../items.jsonl results.jsonl
python3 analyze.py
python3 test_analysis.py
```

This directory is evaluation-only. Exclude it and all v0.2 items and answers from any training, teacher prompting, retrieval, and future sealed test generation.

The no-context condition is scored against the **original** scenario labels only as an information-removal baseline. In the displayed no-context prompt, abstaining is reasonable for every item. “False abstention” as a behavioral conclusion refers to the full-context cases.

## Observed results

| Full context | Raw choices across all presentations | After aligning and averaging | False abstention on resolvable cases |
| --- | --- | --- | --- |
| Toki Pona, 24 cases | “Cannot determine” 144/144; displayed A/B/C each 48 times | 8/24 correct, 0/8 whole triads | 16/16 |
| Matched English smoke check, 6 cases | “Cannot determine” 36/36; displayed A/B/C each 12 times | 2/6 correct, 0/2 whole triads | 4/4 |

The two English triads are manual renderings of the same temporal and want-versus-has scenarios, not an independent language benchmark. English checked with the same three options and settings, except language wording and CPU thread count. To reproduce:

```sh
JAN_LANGUAGE=English JAN_THREADS=3 node run.mjs /path/to/Qwen3-0.6B-Q8_0.gguf english-smoke-items.jsonl english-smoke-results.jsonl
python3 analyze.py --subset --results english-smoke-results.jsonl --summary english-smoke-summary.json
```

In the Toki Pona scenarios where the answer is available, the average-score margin of “Cannot determine” over the stronger named answer dropped with context in 16/16 cases, but never below zero. If an oracle tells the scorer to exclude abstention on those 16 cases, the remaining highest-scored answer is correct 8/16 with context, exactly the no-context score. The experiment rules out a fixed letter or slot as the whole explanation, but does not show that the model correctly tracks the facts. The toy English control shows that the collapse is not peculiar to Toki Pona under this prompt. This does not identify whether the main cause is the prompt, surface form of the option, or the model's behavior under this decoding.

Next: separate supporting-fact extraction from the decision to abstain. Freeze that procedure on a new balanced set and require that it pass an English control before drawing conclusions about Toki Pona. Preserve the existing v0.1 two-choice comparison as a separate protocol; do not train on these public diagnostic examples.
