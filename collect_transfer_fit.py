"""Replay the transfer curricula on their training prompts and the frozen development set."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from model import Model
from train import datasets, generate


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/objective-v3"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cases = load(Path("experiments/transfer-v2/cases.json"))
    reports = []
    for seed in (41, 42, 43):
        for mode in ("pair-fit", "transfer-only", "both-questions"):
            directory = args.root / f"{mode}-{seed}"
            if mode == "pair-fit" and seed == 41 and not directory.exists():
                directory = args.root / "pair-fit"
            checkpoint = directory / "last.pt"
            state = torch.load(checkpoint, map_location=args.device)
            net = Model().to(args.device).eval()
            net.load_state_dict(state["net"])
            report = load(directory / "report-0-400.json")
            assert state["step"] == 400 and report["seed"] == seed and report["mode"] == mode
            training = []
            for doc in datasets(mode)[0]:
                before, answer = doc.rsplit("\n", 1)
                reply = generate(net, before + "\n", args.device, 24, names="bound")
                training.append(dict(prompt=before+"\n", answer=answer, **reply,
                                     correct=reply["text"].strip() == answer))
            dev = load(directory / "dev64.json")
            assert len(cases) == len(dev["rows"]) == 64
            agreement = [0, 0]
            rows = []
            different_owners = {}
            for case, row in zip(cases, dev["rows"]):
                assert (case["prompt"], case["answer"]) == (row["prompt"], row["answer"])
                for i, (_, _, recipient) in enumerate(case["events"]):
                    agreement[i] += row["text"].strip() == f"jan {recipient}."
                rows.append({k:row[k] for k in ("pair","direction","text","tokens","stop","correct")})
                if case["events"][0][2] != case["events"][1][2]:
                    story = case["prompt"].rsplit("jan seme li jo e ", 1)[0]
                    by_item = different_owners.setdefault(story, {})
                    assert case["item"] not in by_item
                    by_item[case["item"]] = row["correct"]
            assert len(different_owners) == 16 and all(len(items)==2 for items in different_owners.values())
            record = dict(mode=mode, seed=seed, sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                          training_report=report, training_cases=training, dev_cases=rows,
                          training_correct=sum(r["correct"] for r in training),
                          training_pairs=sum(a["correct"] and b["correct"]
                                             for a,b in zip(training[::2],training[1::2])),
                          dev=dev["counts"], recipient_agreement=agreement,
                          dev_question_pairs_correct=sum(all(items.values()) for items in different_owners.values()))
            if mode == "both-questions":
                # Deduplicate repeated stories and exclude questions with the same correct answer.
                differing = {}
                for left, right in zip(training[::2], training[1::2]):
                    if left["answer"] != right["answer"]:
                        story = left["prompt"].rsplit("jan seme li jo e ", 1)[0]
                        differing[story] = left["correct"] and right["correct"]
                record["unique_train_question_pairs"] = len(differing)
                record["unique_train_question_pairs_correct"] = sum(differing.values())
            reports.append(record)
            print(mode, seed, record["training_correct"], record["dev"]["pair_correct"],
                  record["dev_question_pairs_correct"], agreement)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(reports, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
