"""Compare trusted local checkpoints on v2 worlds and retain every free response."""
import argparse
from collections import Counter
import json
from pathlib import Path
import torch
from model import Model
from train import generate
from transfer_pairs import pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    state = torch.load(args.checkpoint, map_location=args.device)
    net = Model().to(args.device).eval()
    net.load_state_dict(state["net"])
    counts = Counter()
    rows = []
    for group in pairs(["Meli","Telo"], ["len","poki"]):
        both = []
        for r in group:
            reply = generate(net, r["prompt"], args.device, 24, names=state.get("names","char"))
            good = reply["text"].strip() == r["answer"]
            counts["correct"] += good
            counts["asks_event_"+str(r["query"]+1)] += good
            counts["valid_name"] += reply["text"].strip() in [f"jan {n}." for n in r["people"]]
            counts["stop_"+reply["stop"]] += 1
            for baseline, chosen in (("first_person",r["people"][0]), ("second_person",r["people"][1]),
                    ("last_name",r["speaker"]), ("last_recipient",r["events"][-1][2])):
                counts["baseline_"+baseline] += r["answer"] == f"jan {chosen}."
            both.append(good)
            rows.append(dict(**r, **reply, correct=good))
        counts["pair_correct"] += all(both)
    report = dict(version="transfer-v2", n=len(rows), pairs=len(rows)//2, counts=dict(counts), rows=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(report["counts"])


if __name__ == "__main__":
    main()
