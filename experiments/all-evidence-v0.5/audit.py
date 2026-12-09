"""Replay frozen model rankings, without model inference, and check context policies."""
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path
import json
import re
import sys

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT / "claim-check-v0.4"))
from claims import verify


def index(stem):
    f = PARENT / "evidence-split-v0.3" / (stem + ".jsonl")
    rows = [json.loads(s) for s in f.read_text(encoding="utf-8").splitlines()]
    keyed = {r["id"]: r for r in rows}
    if len(keyed) != len(rows):
        raise ValueError("Duplicate id in " + stem)
    return keyed


def one(lang, question, lines, pos):
    reason, answer, evidence = verify(lang, question, [lines[pos]])
    return reason, answer, [pos for _ in evidence]


def ignore_cross_line(lang, question, lines):
    """Intentionally weaker comparison: refuse competing positives only."""
    candidates = defaultdict(list)
    for pos in range(len(lines)):
        _, answer, evidence = one(lang, question, lines, pos)
        if answer is not None:
            candidates[answer].extend(evidence)
    if len(candidates) != 1:
        return "no_unique_positive", None, []
    a, e = next(iter(candidates.items()))
    return "unique_positive", a, e


def lexical_one(lang, question, lines):
    def words(s):
        return set(re.findall(r"[a-z]+", s.lower()))
    target = words(question)
    pos = max(range(len(lines)), key=lambda i: len(target & words(lines[i])))
    return one(lang, question, lines, pos)


def outcome(pred, answer, support):
    _, a, e = pred
    if answer is None:
        return "correct_abstention" if a is None else "answer_outside_contract"
    if a is None:
        return "miss"
    return "grounded" if a == answer and e and set(e) <= set(support) else "wrong_or_ungrounded"


def run():
    items, gold, old = [index(s) for s in ("items", "gold", "results")]
    assert items.keys() == gold.keys() == old.keys()
    replay = defaultdict(lambda: defaultdict(Counter))
    replay_cases = []
    for k, item in items.items():
        lang, q, lines = [item[f] for f in ("lang", "question", "lines")]
        k_gold = gold[k]
        a = item["choices"][k_gold["answer"]] if k_gold["answer"] is not None else None
        e = [] if k_gold["evidence"] is None else [k_gold["evidence"]]
        selections = {"qwen_top1_then_verify": one(lang, q, lines, old[k]["rank"]["choice"]),
                      "full_context": verify(lang, q, lines)}
        outcomes = {p: outcome(o, a, e) for p, o in selections.items()}
        for p, o in outcomes.items():
            replay[lang][p][o] += 1
        if len(set(outcomes.values())) > 1:
            replay_cases.append({"id": k, "gold_line": e, "predictions": selections})
    fresh = defaultdict(lambda: defaultdict(Counter))
    fresh_examples = []
    traversals = 0
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    for case in cases:
        lang, q, lines, a, e = [case[f] for f in ("lang", "question", "lines", "answer", "evidence")]
        options = {"lexical_top1_then_verify": lexical_one, "any_unique_positive": ignore_cross_line,
                   "full_context": verify}
        for name, fn in options.items():
            pred = fn(lang, q, lines)
            fresh[lang][name][outcome(pred, a, e)] += 1
            if name != "full_context" and a is None and pred[1] is not None:
                fresh_examples.append({"id":case["id"], "policy":name, "prediction":pred})
        for order in permutations(range(len(lines))):
            got = verify(lang, q, [lines[i] for i in order])
            assert got[1] == a and sorted(order[i] for i in got[2]) == e, (case["id"], order, got)
            traversals += 1
    return {"replay":replay, "recovered":replay_cases,
            "fresh":fresh, "fresh_unsupported_outputs":fresh_examples,
            "fresh_patterns":len(cases), "full_context_order_checks":traversals}


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
