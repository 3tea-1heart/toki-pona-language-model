# v0.5 · Check the whole context before answering

Does jan lili's evidence experiment need a better sentence ranker, or can it
avoid throwing away evidence in the first place? This diagnostic uses the
existing closed-grammar verifier unchanged. It compares feeding it just one
line with feeding it every line in a short context and deciding once.

## Replay: the three missed lines were recoverable

We replayed the saved Qwen3 top-line choices from v0.3. Both pipelines read
the answer using the same structured checker. No model was run again.

| Pipeline | Grounded English (/8) | Grounded Toki Pona (/8) | Answers on unknowns EN / TP (/4 each) |
| --- | ---: | ---: | ---: |
| Saved Qwen top-1 → verify one line | 8 | 5 | 0 / 0 |
| Verify all lines together | 8 | 8 | 0 / 0 |

The recovered Toki Pona items were `tok-371`, `tok-582` and `tok-750`:
two current-versus-past cases and one possession-versus-intent case. This
reuses the same template-aligned development items; it does not measure
improvement in Qwen or the native jan lili model.

## Fresh regression fixtures: reading more is only half the fix

We authored eight matched three-line scenarios in Toki Pona and English:
four with a supported answer and four where the checker should abstain. In
particular, an explicit negative can cancel a positive on another line.
Two repeated supporting lines can both be cited without inventing ambiguity.
An unsupported sentence is marked conservatively as outside the contract;
that does not mean the underlying question has no answer.

| Policy on the new fixtures | Grounded answers EN / TP (/4 each) | Outputs despite required abstention EN / TP (/4 each) |
| --- | ---: | ---: |
| Word-overlap top-1 → verify one line | 4 / 3 | 3 / 2 |
| Check lines separately; return the unique positive | 4 / 4 | 2 / 2 |
| Check the whole context together | 4 / 4 | 0 / 0 |

The word-overlap baseline compares unique lowercase tokens, selecting the
earliest line on a tie. It is not a substitute for Qwen or a new Qwen score.
The per-line baseline rejects multiple distinct positives but loses
negations and unparsed lines across the context. It passed every answerable
case while answering two cases per language it should have withheld. The
full-context pipeline preserved answers and evidence indexes across all
96 line permutations (six per case; not 96 independent samples).

## Reproduce

Run `python3 experiments/all-evidence-v0.5/audit.py` from the repository root.
It requires Python 3.9+ and no dependencies, model weights or network. Compare
the output with [results.json](results.json). Each evidence index starts at 0.
[cases.json](cases.json) was written before replaying the policies; SHA-256:
`e9e8c9605341a31f0c5d04ff569517453089f5d6044560c83b6d0e3825b0f5f5`.

The fixtures are synthetic, grammar-aligned, and for regression only.
Exclude this directory from training and teacher prompts. Full-context
verification is a useful baseline for short controlled passages. In a
natural passage, even an unrelated unparsed sentence can cause the checker
to refuse. A stronger follow-up would evaluate source-span proposals on
independently authored passages, retaining a separate false-answer measure
for missed conflicts. No training or main-branch integration in this audit.
