"""Replay frozen v0.3 rankings/answers, score the new gate, test fresh fixtures."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from claims import verify

HERE = Path(__file__).resolve().parent
def read(source):
    return [json.loads(line) for line in Path(source).read_text().splitlines()]


def index(rows):
    result = {r["id"]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate ID")
    return result


def run(old_path, concrete_path=None):
    items, gold, old = (index(read(old_path / f"{stem}.jsonl")) for stem in ("items", "gold", "results"))
    concrete = index(read(concrete_path)) if concrete_path else None
    assert items.keys() == gold.keys() == old.keys()
    if concrete is not None:
        assert concrete.keys() == items.keys()
    total = defaultdict(Counter)
    details = []
    for ident, item in items.items():
        lang, q, lines = (item[k] for k in ("lang", "question", "lines"))
        g, prior = gold[ident], old[ident]
        rank = prior["rank"]["choice"]
        result = verify(lang, q, [lines[rank]])
        supported = g["evidence"] == rank
        ground_gold = g["answer"] is not None
        previous_reader = prior["chosen"]["choice"]
        if ground_gold:
            total[lang]["answerable"] += 1
        configs = {"abstract": prior["gate"]["choice"] == 0,
                   "claims_gate": result[1] is not None,
                   "oracle_gate": supported}
        if concrete is not None:
            configs["concrete_prompt"] = concrete[ident]["choice"] == 0
        for label, allow in configs.items():
            key = ("false_on_unknown" if not ground_gold else "wrong_evidence" if not supported
                   else "grounded_correct" if g["answer"] == previous_reader else "wrong_reader")
            total[lang][label + "_" + (key if allow else "abstain")] += 1
        answer = result[1]
        if answer is not None:
            key = ("false_on_unknown" if not ground_gold else "wrong_evidence" if not supported
                   else "grounded_correct" if item["choices"][g["answer"]] == answer else "wrong_answer")
            total[lang]["claims_as_reader_" + key] += 1
        details.append({"id":ident, "lang":lang, "rank":rank, "structured_reason":result[0],
                        "structured_answer":answer,"gates_admitting":configs})
    fresh = read(HERE / "fresh.jsonl")
    fixtures = Counter()
    for case in fresh:
        ident, lang, q, lines = (case[k] for k in ("id", "lang", "question", "lines"))
        expected = case["reason"], case["answer"], case["evidence"]
        assert verify(lang, q, lines) == expected, ident
        reversed_expected = (*expected[:2], sorted(len(lines)-1-i for i in expected[2]))
        assert verify(lang, q, list(reversed(lines))) == reversed_expected, ident
        fixtures[lang + ("_answer" if expected[1] else "_abstain")] += 1
    return dict(replay=dict(total), fresh=dict(fixtures), fresh_original_and_reversed=len(fresh)*2, rows=details)


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None), ensure_ascii=False, indent=2))
