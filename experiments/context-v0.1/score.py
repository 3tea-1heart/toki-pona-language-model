"""Evaluate fixed toy-world contexts; Python 3.8+, standard library only."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
def read(name):
    return [json.loads(line) for line in (ROOT / name).read_text(encoding="utf-8").splitlines()]

def index(rows):
    result = {}
    for r in rows:
        if r["id"] in result:
            raise ValueError("Duplicate item ID: " + r["id"])
        result[r["id"]] = r
    return result

def solve_exact_template(row):
    """Sanity check only: reads context and choices; does not read the gold file."""
    question = row["question"].rstrip("?")
    sentences = row["context"].rstrip(".").split(". ")
    matches = []
    for letter in ("A", "B"):
        choice = row[letter]
        for cue in ("jan seme", "seme"):
            if cue in question:
                stated = question.replace(cue, choice, 1)
                if stated in sentences:
                    matches.append(letter)
        # A choice is accepted only by an exact sentence match.
    unique = set(matches)
    return next(iter(unique)) if len(unique) == 1 else ""

def report(predict, gold):
    groups = defaultdict(list)
    pairs = defaultdict(list)
    invalid = 0
    correct = 0
    for i, g in gold.items():
        p = predict.get(i, "").strip().upper()
        invalid += p not in ("A", "B")
        hit = p == g["answer"]
        correct += hit
        groups[g["family"]].append(hit)
        pairs[g["pair_id"]].append(hit)
    return {"accuracy": [correct, len(gold)],
            "both_in_pair_correct": [sum(all(v) for v in pairs.values()), len(pairs)],
            "missing_or_invalid": invalid,
            "by_family": {f: [sum(v), len(v)] for f, v in sorted(groups.items())}}

def integrity(items, gold):
    assert set(items) == set(gold)
    pairs = defaultdict(list)
    for i, g in gold.items():
        pairs[g["pair_id"]].append((items[i],g["answer"]))
    assert Counter(g["answer"] for g in gold.values()) == {"A":16, "B":16}
    assert len(pairs) == 16
    for pair in pairs.values():
        assert len(pair) == 2
        (x,a),(y,b) = pair
        assert a != b and x["context"] != y["context"]
        assert all(x[k] == y[k] for k in ["question","A","B"])
        assert Counter(re.findall(r"[A-Za-z]+", x["context"])) == Counter(re.findall(r"[A-Za-z]+", y["context"]))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--predictions", type=Path, help="UTF-8 CSV, exactly id,answer")
    args = ap.parse_args()
    items, gold = index(read("items.jsonl")), index(read("gold.jsonl"))
    integrity(items, gold)
    if args.demo:
        fixed = report({i:"A" for i in items}, gold)
        exact = report({i:solve_exact_template(row) for i,row in items.items()},gold)
        assert fixed["accuracy"] == [16,32] and fixed["both_in_pair_correct"]==[0,16]
        assert exact["accuracy"] == [32,32] and exact["both_in_pair_correct"]==[16,16]
        print(json.dumps({"always_A":fixed,"exact_template_sanity_check":exact}, indent=2))
    elif args.predictions:
        with args.predictions.open(encoding="utf-8-sig",newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != ["id","answer"]: ap.error("CSV columns must be id,answer")
            try: rows = index(reader)
            except ValueError as exc: ap.error(str(exc))
            unknown = set(rows) - set(items)
            if unknown: ap.error("Unknown item ID(s): " + ", ".join(sorted(unknown)))
            print(json.dumps(report({i:(r["answer"] or "") for i,r in rows.items()},gold),indent=2))
    else: ap.error("use --demo or --predictions scores.csv")

if __name__ == "__main__":
    main()
