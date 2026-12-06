"""Public diagnostic set; run once per frozen checkpoint. Pair scores use greedy exact answer."""
import argparse
import itertools
import json
from pathlib import Path
import time
import torch
from train import Model, generate
from worlds import worlds


def measure(net, device, names="char", reverse_slots=False):
    cases = list(itertools.chain.from_iterable(
        worlds(["Meli", "Telo"], ["lipu", "kili"], swap=transfer) for transfer in (False, True)))
    rows = []
    for case in cases:
        start = time.perf_counter()
        reply = generate(net, case["prompt"], device, limit=24, names=names, reverse_slots=reverse_slots)
        elapsed = time.perf_counter() - start
        rows.append(dict(**case, **reply, seconds=elapsed,
                         correct=reply["text"].strip() == case["answer"]))
    paired = {}
    for row in rows:
        # Canonical names let the inverted pair share one key while preserving fact order.
        inverted = row["prompt"].replace("Meli", "@").replace("Telo", "Meli").replace("@", "Telo")
        key = min(row["prompt"], inverted)
        paired.setdefault(key, []).append(row["correct"])
    return {"n": len(rows), "correct": sum(r["correct"] for r in rows),
            "all_renamed_pair_correct": sum(all(p) for p in paired.values()), "pairs": len(paired),
            "eos": sum(r["stop"] == "eos" for r in rows),
            "loop": sum(r["stop"] == "loop" for r in rows),
            "completion_tokens_per_s": sum(r["tokens"] for r in rows)/sum(r["seconds"] for r in rows),
            "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--device", default="cpu", choices=["cpu","cuda"])
    ap.add_argument("--out", type=Path, default=Path("runs/benchmark.json"))
    ap.add_argument("--reverse-slots", action="store_true", help="reverse local entity IDs without changing the story")
    args = ap.parse_args()
    torch.set_num_threads(4)
    net = Model().to(args.device).eval()
    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    net.load_state_dict(checkpoint["net"])
    names = checkpoint.get("names", "char")
    if args.reverse_slots and names != "bound":
        ap.error("slot reversal requires a bound-name checkpoint")
    generate(net, "toki", args.device, 2)
    report = measure(net, args.device, names, args.reverse_slots)
    report.update(names=names, reverse_slots=args.reverse_slots)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print({k:v for k,v in report.items() if k != "rows"})


if __name__ == "__main__":
    main()
