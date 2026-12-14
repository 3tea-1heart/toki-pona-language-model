"""Time paired, uncached CPU generation for a trusted local guided checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import time

import torch

from dialogue import ACK, HELD, QUESTIONS, prompt, scene
from model import Model
from train import generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    state = torch.load(args.checkpoint, map_location="cpu")
    if state["mode"] != "guided":
        parser.error("expected guided weights")
    net = Model(state["size"]).eval()
    net.load_state_dict(state["net"])
    questions = [prompt([scene(a, b, "reverse" if i % 2 else "forward"), ACK, q])
                 for i, (a, b) in enumerate(HELD) for q in QUESTIONS]
    runs = {"ordinary": [], "pointer": []}
    for pointer in (False, True):
        generate(net, questions[0], "cpu", 56, pointer=pointer)
    for i, question in enumerate(questions):
        for pointer in ((False, True) if i % 4 in (0, 3) else (True, False)):
            start = time.perf_counter()
            response = generate(net, question, "cpu", 56, pointer=pointer)
            elapsed = time.perf_counter() - start
            runs["pointer" if pointer else "ordinary"].append(
                dict(seconds=elapsed, prompt=question, **response))
    summary = {}
    for method, rows in runs.items():
        seconds = sum(r["seconds"] for r in rows)
        summary[method] = dict(tokens_s=sum(r["tokens"] for r in rows)/seconds,
                               words_s=sum(len(r["text"].split()) for r in rows)/seconds,
                               median_reply_ms=median(r["seconds"] for r in rows)*1000)
    report = dict(seed=state["seed"], step=state["step"], threads=torch.get_num_threads(),
                  torch=torch.__version__, sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  summary=summary, runs=runs)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
