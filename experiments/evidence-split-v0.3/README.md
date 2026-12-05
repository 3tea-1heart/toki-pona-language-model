# v0.3: separate evidence, answer choice, and abstention

This CPU-only diagnostic uses **12 new scenarios in two matched languages** (Toki Pona and English). It is disjoint from the earlier items, but the authored constructions remain deliberately short and regular. Four triads each have two answerable states and one underdetermined state: current vs previous facts, possession vs intent, source attribution, and location vs search. Every answerable prompt has an annotated evidence sentence; the distractor is about the same objects or people. Evidence is first in four answerable cases and second in four. Candidate relationships and gold lines are preserved across the English renderings.

The same official [Qwen3-0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) checkpoint is used (SHA-256 `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`). Node 24, node-llama-cpp 3.22.4, six CPU threads, 640-token context, fresh context on every call. No training, no GPU measurement, no external inference and no model weights in this repo.

## Protocol

1. **Rank evidence.** Give the question and two candidate sentences, with a forced ranking between them. An underdetermined item can still have a more relevant sentence, so rank accuracy is only scored on answerable items.
2. **Decide sufficiency.** Show only the selected sentence alongside the question. Choose whether it, by itself, supplies the answer. A wrong line on an answerable item still counts as unsupported in this local gate metric.
3. **Read the answer.** Ask the model to choose one of the two semantic answers, first from its selected line, then from the annotated gold line where one exists. The gold-line diagnostic shows the line, never the answer key. For the pipeline, output the selected-line answer only if the gate accepts; otherwise output “underdetermined.”

In each binary call, use both label orders. Compute the raw next-token logit difference of A minus B in each order; subtract the second difference from the first and divide by two. This controls constant preference for a display label, not all order or prompt effects. It is a scoring diagnostic, not free-form generation. Always record both the ordinary end-to-end answer and the grounded answer (right line and right answer), so guessing the correct answer from an unsupported line does not count as grounding.

The item and gold bytes were frozen before inference:

- items SHA-256 `01127bbf206876080468cc22fc18f71cd4f4a7dc9324d1ed59cf4160e6f11e0c`
- gold SHA-256 `718a0102238dd7eaabbf20fa66789dab940a4c5848bf949a9cfafe1234cc9e5e`

```sh
npm install
node run.mjs /path/to/Qwen3-0.6B-Q8_0.gguf items.jsonl gold.jsonl results.jsonl
python3 score.py
```

These are public evaluation-only toy scenarios. Exclude the entire folder from training and teacher prompts. They are not proof of linguistic competence or an estimate of a language-wide accuracy rate.

## Results

| Component | English | Toki Pona |
| --- | ---: | ---: |
| Right evidence on answerable cases | 8/8 | 5/8 |
| Right answer when given the annotated evidence | 8/8 | 7/8 |
| Right answer from the ranked line before gating | 8/8 | 5/8 |
| Gate accepted an actually supporting selected line | 0/8 | 0/5 |
| Gate accepted an unsupported selected line | 0/4 | 0/7 |
| Answerable cases actually answered correctly end to end | 0/8 | 0/8 |
| Underdetermined cases correctly rejected | 4/4 | 4/4 |

The decisive failure is not only incomplete candidate retrieval. Even when the English pipeline selects and reads every correct line, the standalone gate blocks every answer. In the Toki Pona subset, three answerable cases first fail retrieval; the other five first fail at the gate. Supplying the correct line to the reader recovers seven of eight, which is distinct from reliably finding the line without help.

A simple lower threshold is not a demonstrated fix: the gate margin ranks a supporting sample above an unsupported sample in only 20/32 cross-class comparisons in English and 21/35 in Toki Pona, with no ties. These are descriptive pair comparisons, not independent test items or significance claims. There is therefore overlap even after separating the two subtasks. The threshold and same model setting should not be used as an automatic teacher-data filter.

Next check: have the system extract a small checkable claim from the line (entity, predicate, and time or speaker, if asked), then test whether the claim covers what the question requests. Compare that verifier with the current abstract “is this enough?” gate on fresh cases, including natural examples and valid cases where no answer is warranted. The evidence-retrieval probe, reader probe, and verifier must continue to be reported separately.

Run `python3 test_scoring.py` to check the stage metrics against two synthetic streams: a correct reader with a correct gate, and the same correct reader with every answer blocked by the gate.
