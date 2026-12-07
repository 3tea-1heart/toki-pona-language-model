"""Verify the matched branches and collect public diagnostics without checkpoint files."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from transfer_pairs import lessons


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    frozen = Path("experiments/transfer-v2")
    previous = load(frozen/"runs.json")
    cases = load(frozen/"cases.json")
    registry = {(r["arm"],r["seed"]):r for r in previous}
    summary, generations, margins = [], [], []
    for seed in (41,42,43):
        for arm in ("control","lesson","full","qa-answer"):
            old = arm in ("control","lesson")
            run = Path("runs/objective-v3")/f"{arm}-{seed}"
            probe = load(Path("runs/v3-baseline")/f"{arm}-{seed}.json" if old else run/"margins.json")
            if old:
                record = registry[arm,seed]
                assert probe["sha256"] == record["checkpoint_sha256"]
                train, small, counts = record["training"], record["old"], record["counts"]
            else:
                train, small, bench = (load(run/f) for f in ("report-100-300.json","old16.json","dev64.json"))
                counts = bench["counts"]
                assert train["start_step"] == 100 and probe["step"] == 300
                assert train["seed"] == seed and train["objective"] == arm
                assert probe["sha256"] == hashlib.sha256((run/"last.pt").read_bytes()).hexdigest()
                for case,row in zip(cases, bench["rows"]):
                    assert case["prompt"] == row["prompt"] and case["answer"] == row["answer"]
                assert len(bench["rows"]) == 64 and counts["correct"] == sum(
                    r["text"].strip() == r["answer"] for r in bench["rows"])
                generations.append(dict(arm=arm,seed=seed,old16=small,dev64=[
                    {k:r[k] for k in ("pair","direction","text","tokens","stop","correct")} for r in bench["rows"]]))
            metrics = {}
            for split in ("lesson36","dev64"):
                texts = lessons() if split == "lesson36" else [c["prompt"]+c["answer"] for c in cases]
                for binding in ("normal","reverse"):
                    result = probe[split][binding]
                    assert len(result["rows"]) == len(texts)
                    metrics[split+"_"+binding] = {k:v for k,v in result.items() if k!="rows"}
                    for index,(row,text) in enumerate(zip(result["rows"],texts)):
                        answer = text.rsplit("\n",1)[1]
                        expected = f"jan {row['names'][0]}." == answer
                        assert row["correct"] == (row["gap"] * (1 if expected else -1) > 0)
                        margins.append(dict(arm=arm,seed=seed,split=split,binding=binding,index=index,
                                            name0=row["names"][0],name1=row["names"][1],
                                            logp0=row["logp"][0],logp1=row["logp"][1],gap=row["gap"]))
            summary.append(dict(arm=arm,seed=seed,sha256=probe["sha256"], step=probe["step"],
                parent=registry["lesson",seed]["checkpoint_sha256"] if not old else None,
                train=train,old16=small["correct"],dev64=counts,metrics=metrics))
    for name,data in (("summary",summary),("generations",generations)):
        (args.out/(name+".json")).write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n",encoding="utf-8")
    with (args.out/"margins.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=margins[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(margins)
    print(f"{len(summary)} checkpoints, {len(margins)} candidate comparisons")


if __name__ == "__main__":
    main()
