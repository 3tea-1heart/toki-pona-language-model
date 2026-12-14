"""Teacher-forced item accuracy on training rows. No evaluation prompts or updates."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from dialogue import ITEMS, pair_curriculum
from gpu_meter import GPUMeter
from model import Model
from tokenizer import PAD, TO_ID
from train import copy_links, example, prediction_targets


@torch.no_grad()
def measure(net, rows, device, alignment=False):
    names = {TO_ID[x]: x for x in ITEMS}
    predictions = Counter()
    right = count = nll = aligned = 0
    # One supervised item per follow-up. Exclude confirmations and all user words.
    questions = [example(row) for row in rows if row.count("\n") == 3]
    lookup = torch.zeros(net.emb.num_embeddings, dtype=torch.bool, device=device)
    lookup[list(names)] = True
    for offset in range(0, len(questions), 32):
        chunk = questions[offset:offset+32]
        batch = pad_sequence(chunk, batch_first=True, padding_value=PAD).to(device)
        targets = prediction_targets(batch, "qa-answer")
        mask = lookup[targets]
        if not (mask.sum(1) == 1).all():
            raise ValueError("expected exactly one item in each final answer")
        labels = targets[mask]
        if alignment:
            links = torch.tensor(copy_links(chunk), device=device)
            output, scores = net(batch[:, :-1], links[:, :2])
            aligned += int((scores.argmax(-1) == links[:, 2]).sum())
        else:
            output = net(batch[:, :-1])
        logits = output[mask]
        guessed = logits.argmax(-1)
        predictions.update(names.get(i, "other") for i in guessed.tolist())
        right += int((guessed == labels).sum())
        count += len(labels)
        nll += F.cross_entropy(logits, labels, reduction="sum").item()
    result = dict(correct=right, total=count, item_nll=nll/count, guesses=dict(predictions))
    if alignment:
        result["head_top1_source"] = aligned
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="+")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--alignment", action="store_true", help="also measure layer 6, head 1 on 3M")
    args = parser.parse_args()
    torch.set_num_threads(4)
    meter = GPUMeter()
    if args.device == "cuda":
        meter.start()
    records = []
    for path in args.checkpoint:
        state = torch.load(path, map_location="cpu")
        if state["mode"] not in ("direct", "varied", "guided"):
            parser.error("expected a direct-answer checkpoint")
        net = Model(state["size"]).to(args.device).eval()
        net.load_state_dict(state["net"])
        rows = pair_curriculum(state["mode"])
        result = measure(net, rows, args.device, args.alignment)
        records.append(dict(mode=state["mode"], seed=state["seed"], step=state["step"],
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest(), **result))
        print(state["mode"], state["seed"], result)
        del net
    summary = dict(device=args.device, records=records)
    if args.device == "cuda":
        summary.update(allocated_peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                       reserved_peak_MiB=torch.cuda.max_memory_reserved()/2**20, **meter.stop())
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
