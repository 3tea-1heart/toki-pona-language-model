"""Audit the paired A2-A5 generation records and print a CSV, without loading weights."""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path
import sys

from role_probe import LEGACY, TRANSFER, UNSEEN, evaluate_roles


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


def metrics(mode, seed, variant, result):
    stops = Counter(q["live"]["stop"] for s in result["stories"] for q in s["questions"])
    return dict(mode=mode, seed=seed, variant=variant, histories=len(result["stories"]),
                **result["stats"], **{"live_"+key: stops[key] for key in
                    ("eos", "loop", "context", "length", "invalid_history")})


def complete(row):
    return row["ack_ok"] and all(q["live"]["correct"] for q in row["questions"])


def summarize(mode, seed, guided=False, pointer=False):
    name = f"{mode}-{seed}.json"
    original = ROOT / {"direct":"roles-v1", "varied":"wording-v1", "guided":"guided-v1"}[mode]
    base = read(original / name)
    legacy = read(original / "reword" / name)
    unseen = read((ROOT / "wording-v1" if mode == "direct" else original) / "unseen" / name)
    groups = [base, legacy, unseen]
    conditions = {"original": base, **{k: unseen[k] for k in UNSEEN}, **{k: legacy[k] for k in LEGACY}}
    if guided:
        transfer = read(ROOT / "guided-v1" / "transfer" / name)
        groups.append(transfer)
        conditions.update({k: transfer[k] for k in TRANSFER})
    if pointer:
        plain = read(ROOT / "pointer-v1" / "plain" / name)
        copied = read(ROOT / "pointer-v1" / "copy" / name)
        if plain["pointer"] or not copied["pointer"]:
            raise ValueError("expected ordinary and pointer outputs")
        groups.extend([plain, copied])
        conditions["internal"] = plain["internal"]
    for group in groups:
        if (group["mode"], group["seed"], group["size"], group["step"], group["sha256"]) != (
                mode, seed, "3M", 896, base["sha256"]):
            raise ValueError(f"checkpoint mismatch for {name}")
    for variant, record in conditions.items():
        result = replay(record, mode, variant)
        baseline = metrics(mode, seed, variant, result)
        if not pointer:
            yield baseline
            continue
        updated = replay(copied[variant], mode, variant)
        transitions = Counter((complete(before), complete(after))
                              for before, after in zip(result["stories"], updated["stories"]))
        yield dict(**baseline, pointer=0, gained="", lost="")
        yield dict(**metrics(mode, seed, variant, updated), pointer=1,
                   gained=transitions[False, True], lost=transitions[True, False])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--guided", action="store_true", help="compare A3 and A4, including new prefixes")
    group.add_argument("--pointer", action="store_true", help="compare ordinary and pointer generation in A5")
    args = parser.parse_args()
    modes = ("varied", "guided") if args.guided else ("direct", "varied")
    if args.pointer:
        modes = ("guided",)
    rows = [row for mode in modes for seed in (41, 42, 43)
            for row in summarize(mode, seed, args.guided or args.pointer, args.pointer)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
