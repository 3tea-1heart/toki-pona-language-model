"""Audit the paired A2/A3 generation records and print a CSV, without loading weights."""
import csv
from collections import Counter
import json
from pathlib import Path
import sys

from role_probe import LEGACY, UNSEEN, evaluate_roles


ROOT = Path(__file__).resolve().parent / "experiments"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def replay(record, mode, variant):
    """Re-score the actual responses, checking both prompt order and aggregate counts."""
    answers = {}

    def remember(lines, response):
        raw = {key: response[key] for key in ("text", "tokens", "stop")}
        if answers.setdefault(lines, raw) != raw:
            raise ValueError(f"inconsistent greedy answers to {lines}")

    for row in record["stories"]:
        fact = row["fact"]
        remember((fact,), row["first"])
        for q, empty in zip(row["questions"], record["no_history"]):
            question = q["question"]
            remember((question,), empty)
            remember((fact, "pona.", question), q["fixed"])
            if q["live"]["stop"] != "invalid_history":
                remember((fact, row["first"]["text"].strip(), question), q["live"])
    scored = evaluate_roles(lambda lines: answers[tuple(lines)], mode, variant)
    if any(scored[key] != record[key] for key in scored):
        raise ValueError(f"cannot reproduce scores for {mode}/{variant}")
    return scored


def summarize(mode, seed):
    name = f"{mode}-{seed}.json"
    original = ROOT / ("roles-v1" if mode == "direct" else "wording-v1")
    base = read(original / name)
    legacy = read(original / "reword" / name)
    unseen = read(ROOT / "wording-v1" / "unseen" / name)
    for group in (base, legacy, unseen):
        if (group["mode"], group["seed"], group["size"], group["step"], group["sha256"]) != (
                mode, seed, "3M", 896, base["sha256"]):
            raise ValueError(f"checkpoint mismatch for {name}")
    conditions = {"original": base, **{k: unseen[k] for k in UNSEEN}, **{k: legacy[k] for k in LEGACY}}
    for variant, record in conditions.items():
        result = replay(record, mode, variant)
        stops = Counter(q["live"]["stop"] for s in result["stories"] for q in s["questions"])
        yield dict(mode=mode, seed=seed, variant=variant, histories=len(result["stories"]),
                   **result["stats"], **{"live_"+key: stops[key] for key in
                       ("eos", "loop", "context", "length", "invalid_history")})


if __name__ == "__main__":
    rows = [row for mode in ("direct", "varied") for seed in (41, 42, 43)
            for row in summarize(mode, seed)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
