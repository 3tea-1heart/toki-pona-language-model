# v0.2: held-out relations and underdetermined answers

24 new examples, eight triads sharing a question and two named choices. One world supports A, one supports B, and one lacks enough evidence for either. New constructions include current vs previous state, desire vs possession, explicit negation, and what a particular speaker said. The third choice U means cannot determine. These are still short, hand-written, controlled cases; they are not a representative Toki Pona corpus.

With the same official Qwen3-0.6B Q8_0 weights and CPU runtime as v0.1, the model's highest raw score was **U in all 24 items**, with and without context. It was correct on the 8 underdetermined items but falsely abstained on all 16 resolvable ones. Swapping A/B and averaging the scores by semantic option did not change those predictions. This swap only neutralizes the A/B positions: it does not correct for a preference specific to U. v0.1's gain under option swap therefore did not carry into this three-way setup. Do not compare raw percentages as if the number of choices or difficulty were unchanged.

Next useful diagnostic: rotate all three choices across the letter labels or evaluate direct answers and a separate confidence decision. Freeze that procedure on a new set before training. Keep answer keys out of model input and any training or retrieval set.

```sh
npm install
node run.mjs /path/to/Qwen3-0.6B-Q8_0.gguf items.jsonl results.jsonl
python3 score.py
```

`results.jsonl` records the scores for each displayed label and the predictions; `summary.json` is derived from it. No model weights are included.

These public diagnostics must be excluded from training, teacher prompts and future sealed evaluations. The repository's independently trained 3M model uses a different protocol; the scores are not a head-to-head comparison.


## Follow-up: rotate all labels

[Read the label-rotation diagnosis](label-rotation/README.md). The model still chose the semantic “cannot determine” under all six permutations in every Toki Pona case, and in all six matched English control cases.
