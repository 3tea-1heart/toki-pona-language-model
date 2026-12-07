"""Score both complete answers to each frozen paired prompt, including EOS."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import torch
from torch.nn import functional as F
from model import Model
from tokenizer import BOS, EOS, encode, person_names
from transfer_pairs import lessons, pairs


@torch.inference_mode()
def scores(net, prompt, reverse):
    people = person_names(prompt)
    table = people[::-1] if reverse else people
    prefix = [BOS] + encode(prompt, table)
    answers = [encode(f"jan {p}.", table) + [EOS] for p in people]
    device = next(net.parameters()).device
    ids = torch.tensor([prefix + ans for ans in answers], device=device)
    logits = net(ids[:, :-1])[:, len(prefix)-1:]
    terms = F.log_softmax(logits, -1).gather(-1, ids[:, len(prefix):, None]).squeeze(-1)
    return [float(x) for x in terms.double().sum(dim=1)]


def evaluate(net, docs, reverse):
    rows, gaps, paired_changes = [], [], []
    for prompt, answer in docs:
        names = person_names(prompt)
        logps = scores(net, prompt, reverse)
        gap = logps[0] - logps[1]
        gold_sign = 1 if answer == f"jan {names[0]}." else -1
        assert answer == f"jan {names[(1-gold_sign)//2]}."
        rows.append(dict(names=names, logp=logps, gap=gap, correct=gap*gold_sign > 0))
        gaps.append(gap)
        if len(rows) % 2 == 0:
            assert docs[len(rows)-2][1] != answer and rows[-2]["names"] == names
            paired_changes.append(gold_sign * (gap - gaps[-2]))
    return dict(rows=rows, correct=sum(r["correct"] for r in rows),
                pairs_correct=sum(a["correct"] and b["correct"] for a,b in zip(rows[::2],rows[1::2])),
                sign_flips=sum(a*b < 0 for a,b in zip(gaps[::2],gaps[1::2])),
                median_abs_gap=median(map(abs,gaps)),
                median_abs_pair_change=median(map(abs,paired_changes)),
                mean_aligned_pair_change=mean(paired_changes),
                pairs_shift_toward_gold=sum(x>0 for x in paired_changes))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(4)
    state = torch.load(args.checkpoint, map_location="cpu")
    if state.get("names") != "bound":
        ap.error("requires a bound-name checkpoint")
    net = Model().to(args.device).eval()
    net.load_state_dict(state["net"])
    report = dict(sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(), step=state["step"])
    training = [(p+"\n",a) for p,a in (t.rsplit("\n",1) for t in lessons())]
    dev = [(r["prompt"],r["answer"]) for group in pairs(["Meli","Telo"],["len","poki"]) for r in group]
    for label, docs in (("lesson36",training), ("dev64",dev)):
        report[label] = {}
        for reverse in (False,True):
            mode = "reverse" if reverse else "normal"
            result = evaluate(net, docs, reverse)
            report[label][mode] = result
            print(label, mode, {k:v for k,v in result.items() if k!="rows"})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
