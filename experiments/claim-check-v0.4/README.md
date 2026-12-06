# v0.4: check the fact, not the confidence

**Question:** Can an explicit evidence contract improve on the v0.3 “does this
sentence answer?” gate without changing which sentence Qwen ranks first or
which answer the existing reader picks?

## Experiment

Use the same 24 authored v0.3 items and the recorded ranker and reader outputs.
Compare their original abstract gate, a new concrete matching prompt (same
model, A/B labels, order reversal, and selected sentence), and a dependency-free
structured gate. The latter extracts an attribution source, subject, relation,
object, time, polarity and mode from the quoted sentence. It separately parses
the question. It only admits a positive fact with the requested relation,
source, time and arguments. An in-scope answer is returned with its exact quote,
not an interpretation reconstructed from the options. The structured gate has
no model or gold access at decision time.

Replaying all v0.3 cases is a **template-aligned development diagnostic**:
the parser was built against these four question shapes. The fresh cases in
`fresh.jsonl` are 20 hand-written regression fixtures, not an independent
natural-language benchmark or a training corpus. All fixtures are original
synthetic examples; exclude this directory from teacher, training and scoring
sets intended to measure generalization. They cover new names and
objects, wrong speakers, desire vs possession, then vs now, negation, competing
claims, and unsupported wording. Both line orders pass (40 assertions).

| Gate | Grounded correct EN (/8) | Grounded correct TP (/8) | False answers on unknowns EN / TP | Wrong evidence EN / TP |
| --- | ---: | ---: | ---: | ---: |
| Original abstract gate | 0 | 0 | 0 / 0 | 0 / 0 |
| Concrete matching prompt | 8 | 5 | 4 / 4 | 0 / 3 |
| Structured facts | 8 | 5 | 0 / 0 | 0 / 0 |
| Gold evidence gate (ceiling with frozen ranker and reader) | 8 | 5 | 0 / 0 | 0 / 0 |

The wording change flipped from rejecting every selected line to admitting
every selected line. For example, on `en-1129`, “used to be in the workshop”
does not answer who is there right now, but the model gate admitted it; the
structured gate kept it unknown.

Three answerable Toki Pona items never reach the correct evidence with the
original ranker. The proposed gate deliberately does not recover these by
looking at the runner-up. The offline evaluation also lets the structured
checker answer directly as an ablation, yielding the same scores here.

Why not adjust the original logit threshold? Replaying its saved raw logits
shows that any shared threshold admitting the first grounded TP answer admits
all four unanswerable EN cases. Even hindsight thresholds fitted separately by
language, allowing no unsupported outputs, give just 2/8 grounded correct in
each. Leaving a whole triad out for calibration gives 3/8 EN and 2/8 TP, but
admits a false answer on an unknown in each language, and one wrong-evidence
answer in TP. See the attached audit and the script that regenerates it.

## Run

From this directory, using Python 3.9+:

```sh
python claims.py tok 'jan Kalu li toki e ni: jan seme li jo e poki laso?' \
  'jan Leka li toki e ni: jan Tawi li jo e poki laso.' \
  'jan Kalu li toki e ni: jan Meli li jo e poki laso.'
python evaluate.py ../evidence-split-v0.3 concrete.jsonl
python audit.py ../evidence-split-v0.3
```

The first command returns `jan Meli`, cites line 2 and records Kalu as the
speaker. Replace `li jo` by `li wile jo` on that line and the answer becomes
unknown: wishing to have the cup is not having it, and Leka is not Kalu.

To reproduce the prompt logits, use Node with `npm install`, then:

```sh
node concrete.mjs /path/to/Qwen3-0.6B-Q8_0.gguf \
  ../evidence-split-v0.3/items.jsonl ../evidence-split-v0.3/results.jsonl rerun.jsonl
```

Tested on Linux CPU with Python 3.12.16, Node 24.22.3, and node-llama-cpp 3.22.4.
Same CPU Qwen3-0.6B Q8_0 GGUF as v0.3 (SHA-256
`9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`). No weights,
new training, native jan lili integration, or GPU memory measurement.

## Scope and failure behavior

This is an exact-match checker for a small controlled grammar, not a Toki Pona
parser or truth checker. It does not resolve pronouns, accept paraphrases
generally, distinguish real-world truth from someone saying something, or
infer whether a plain statement is current. Name strings are opaque IDs with
a restricted spelling pattern. Multiple positive candidates, or a positive
claim alongside its explicit negation, cause abstention. In the demo's
multi-line mode, any unparsed line blocks the answer because it could change
the result. That conservative rule can also reject good evidence when an
unparsed line is irrelevant. Next useful test: can a small model propose
source spans and typed roles on independently authored text, with these same
polarity and source checks held fixed?
