"""Combine all six native runs and nine evaluations into an auditable small artifact."""
import argparse
import json
from pathlib import Path
import re


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    reports = []
    reference = None
    for seed in (41, 42, 43):
        for arm in ("char", "bound"):
            root = args.runs/f"{arm}-{seed}"
            training = load(root/"report-0-100.json")
            assert training["seed"] == seed and training["names"] == arm
            assert training["train_examples"] == 130 and training["fixed_train_shape"]
            normal = load(root/"bench.json")
            rows = normal["rows"]
            gold = [(r["prompt"], r["answer"]) for r in rows]
            assert len(gold) == len(set(gold)) == 16
            if reference is None:
                reference = gold
            assert reference == gold
            measures = {}
            for label, subset in (("static", rows[:8]), ("transfer", rows[8:])):
                assert all((" li pana e " in r["prompt"]) == (label == "transfer") for r in subset)
                measures[label] = sum(r["correct"] for r in subset)
            measures["names_in_choices"] = sum(r["text"].strip() in r["choices"] for r in rows)
            reports.append(dict(training=training, benchmark=normal, measures=measures))
            if arm == "bound":
                reversed_run = load(root/"reverse.json")
                assert gold == [(r["prompt"], r["answer"]) for r in reversed_run["rows"]]
                measures["unchanged_when_slots_reversed"] = sum(a["text"] == b["text"] for
                    a,b in zip(rows, reversed_run["rows"]))
                reports[-1]["reversed"] = reversed_run
            print(seed, arm, normal["correct"], measures)
    second_character = sum("jan "+re.findall(r"jan ([A-Z][a-z]+)", prompt)[1]+"." == answer
                           for prompt, answer in reference)
    result = {"always_second_introduced":second_character, "runs":reports}
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
