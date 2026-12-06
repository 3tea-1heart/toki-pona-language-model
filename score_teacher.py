"""Recount the frozen teacher diagnostic and optionally prepare a shuffled reader sheet."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import re

from teacher_probe import make_cases, parse_fields

ROOT = Path(__file__).resolve().parent
BASE = ROOT/"experiments"/"teacher-v1"
ARMS = {"zero": BASE, "one": BASE.with_name("teacher-v1-one-example")}
REVIEWED = {"zero":"fdd4b4e00e2a512e22b25fdc09968fbab080b4fc2b3c5a7601cc975818d5763e",
            "one":"70c0904007587eb5951c8078af78c6e87dd04e39ba05003b180203f62918d3b8"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blind-dir", type=Path, help="create a new local directory with a reader sheet and a separate key")
    args = ap.parse_args()
    with (BASE/"paired-review.tsv").open(encoding="utf-8", newline="") as f:
        reviews = {r["id"]:r for r in csv.DictReader(f, delimiter="\t")}
    cases = make_cases()
    assert len(cases) == len(reviews) == 32
    blind = []
    key = {}
    for arm, directory in ARMS.items():
        counter = Counter()
        rows = [json.loads(s) for s in (directory/"outputs.jsonl").read_text(encoding="utf-8").splitlines()]
        if hashlib.sha256("\n".join(r["raw"] for r in rows).encode()).hexdigest() != REVIEWED[arm]:
            raise ValueError("changed output requires fresh linguistic annotations")
        assert len(rows) == len(cases)
        for row, case in zip(rows, cases):
            assert row["id"] == case["id"] and row["world"] == case["world"]
            fields = parse_fields(row["raw"])
            assert (fields is not None) == row["fields_valid"]
            counter["four_fields"] += fields is not None
            # Restrict the surface indicator to the narrative, even when its JSON is malformed.
            match = re.search(r'"text"\s*:\s*"([^"]*)"', row["raw"])
            story = match.group(1) if match else ""
            signal = re.search(r'\bli jo e\b|\bpana e\b', story) is not None
            counter["surface_pattern"] += signal
            counter["story_faithful"] += int(reviews[case["id"]][arm+"_story"])
            counter["packet_semantic_pass"] += int(arm == "one" and reviews[case["id"]]["one_packet"] == "1")
            if arm == "zero" and signal:
                raise ValueError("baseline language assessment needs updating")
            counter["output_tokens"] += row["usage"]["completion_tokens"]
            counter[row["stop"]] += 1
            blind_id = hashlib.sha256((arm+"/"+case["id"]).encode()).hexdigest()[:12]
            blind.append({"id":blind_id,"original_output":row["raw"],"naturalness_1_to_5":"",
                          "interpreted_events":"","comments":""})
            key[blind_id] = [arm, case["id"]]
        print(arm, dict(counter))
    if args.blind_dir:
        args.blind_dir.mkdir(parents=True, exist_ok=False)
        random.Random(9217).shuffle(blind)
        with (args.blind_dir/"reader.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=blind[0].keys())
            writer.writeheader()
            writer.writerows(blind)
        (args.blind_dir/"key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
