"""Audit whether adjusting the v0.3 gate threshold alone fixes abstention."""
import json
from collections import Counter
from pathlib import Path
import sys
from evaluate import read, index


def audit(root):
    gold, results = (index(read(root / name)) for name in ("gold.jsonl", "results.jsonl"))
    if gold.keys() != results.keys():
        raise ValueError("Unmatched row IDs")
    rows = []
    for ident, label in gold.items():
        run = results[ident]
        forward, reverse = run["gate"]["margins"]
        supported = label["evidence"] == run["rank"]["choice"]
        outcome = ("false_on_unknown" if label["answer"] is None else "wrong_evidence" if not supported
                   else "grounded_correct" if label["answer"] == run["chosen"]["choice"] else "wrong_reader")
        rows.append((label["lang"], label["triad"], (forward-reverse)/2, supported, outcome))
    report = {}
    for lang in ("en", "tok"):
        target = [r for r in rows if r[0] == lang]
        cutoff = max(r[2] for r in target if not r[3])
        best = max(r[2] for r in target if r[4] == "grounded_correct")
        held_out = Counter()
        for family in sorted(set(r[1] for r in target)):
            fit = max(r[2] for r in target if r[1] != family and not r[3])
            held_out.update(r[4] for r in target if r[1] == family and r[2] > fit)
        report[lang] = {
            "strict_cutoff_no_unsupported_outputs": cutoff,
            "retrospective": dict(Counter(r[4] for r in target if r[2] > cutoff)),
            "leave_one_triad_out": dict(held_out),
            "best_grounded_margin": best,
            "other_language_unknowns_with_higher_margin": sum(
                r[0] != lang and r[2] > best and r[4] == "false_on_unknown" for r in rows),
        }
    return report


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
