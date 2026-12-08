"""Measure a trusted 3M checkpoint on its curriculum and matched object substitutions."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from model import Model
from tokenizer import encode, person_names
from train import datasets, generate
from transfer_pairs import pairs
from graph_lessons import MODES as GRAPH_MODES


PROBES = (("len", "poki"), ("ilo", "len"), ("ilo", "poki"),
          ("kiwen", "len"), ("kiwen", "poki"), ("ilo", "kiwen"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def encoded(prompt):
    return tuple(encode(prompt, person_names(prompt)))


def different_owner_scores(rows):
    stories = {}
    for prompt, answer, correct in rows:
        story, question = prompt.rsplit("jan seme li jo e ", 1)
        questions = stories.setdefault(story, {})
        if question in questions:
            assert questions[question] == (answer, correct)
        questions[question] = (answer, correct)
    count, solved = 0, 0
    for questions in stories.values():
        assert len(questions) == 2
        if len({answer for answer, _ in questions.values()}) == 2:
            count += 1
            solved += all(correct for _, correct in questions.values())
    return {"both_correct": solved, "stories": count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="directory with last.pt and its training report")
    parser.add_argument("--step", type=int, choices=(400, 720, 800), default=400)
    parser.add_argument("--parent-result", type=Path, help="400-step probe JSON for a locally retrained parent")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    start = 400 if args.step == 800 else 0
    report = read(args.run / f"report-{start}-{args.step}.json")
    mode, seed = report["mode"], report["seed"]
    graph = mode in GRAPH_MODES
    assert graph == (args.step == 720)
    assert graph or mode in {"both-questions", "crossed-items"}
    cp = args.run / "last.pt"
    digest = hashlib.sha256(cp.read_bytes()).hexdigest()
    original_control = mode == "both-questions" and start == 0
    if start == 400:
        parent = read(args.parent_result or Path("experiments/items-v4") / f"{mode}-{seed}.json")
        assert parent["mode"] == mode and parent["seed"] == seed
        assert parent["checkpoint_sha256"] == report["parent_sha256"]
    if graph:
        assert (report["parameters"], report["train_examples"], report["run_supervised_targets"],
                report["cumulative_target_tokens"]) == (2982720, 144, 28800, 460800)
        assert report["fixed_train_shape"] and report["names"] == "bound" and report["objective"] == "qa-answer"
    else:
        previous = next(r for r in read(Path("experiments/objective-v3/fit.json"))
                        if r["mode"] == "both-questions" and r["seed"] == seed)
        for key in ("parameters", "train_examples", "names", "objective", "fixed_train_shape",
                    "run_supervised_targets"):
            assert report[key] == previous["training_report"][key], key
        assert report["cumulative_target_tokens"] == previous["training_report"]["cumulative_target_tokens"] * (args.step // 400)
    assert report["start_step"] == start
    state = torch.load(cp, map_location=args.device)
    assert state["names"] == "bound" and state["step"] == args.step and state["objective"] == "qa-answer"
    net = Model().to(args.device).eval()
    net.load_state_dict(state["net"])

    def answer(prompt, gold):
        reply = generate(net, prompt, args.device, 24, names="bound")
        return dict(**reply, correct=reply["text"].strip() == gold)

    training = []
    for doc in datasets(mode)[0]:
        prefix, gold = doc.rsplit("\n", 1)
        prompt = prefix + "\n"
        training.append(dict(prompt=prompt, gold=gold, **answer(prompt, gold)))
    train_prompts = {encoded(r["prompt"]) for r in training}
    seen = different_owner_scores((r["prompt"], r["gold"], r["correct"]) for r in training)
    result = dict(mode=mode, seed=seed, checkpoint_sha256=digest, training_report=report,
                  train_correct=sum(r["correct"] for r in training), train_questions=seen,
                  training=training, probes={})
    if original_control and digest == previous["sha256"]:
        assert (seen["both_correct"], seen["stories"]) == (
            previous["unique_train_question_pairs_correct"], previous["unique_train_question_pairs"])
    for items in ((PROBES[0], PROBES[-1]) if graph else PROBES):
        rows, scoring = [], []
        first_agree = last_agree = duplicates = 0
        for group in pairs(["Meli", "Telo"], items):
            for case in group:
                prompt, gold = case["prompt"], case["answer"]
                reply = answer(prompt, gold)
                rows.append(reply)
                scoring.append((prompt, gold, reply["correct"]))
                text = reply["text"].strip()
                first_agree += text == f"jan {case['events'][0][2]}."
                last_agree += text == f"jan {case['events'][1][2]}."
                duplicates += encoded(prompt) in train_prompts
        stats = dict(correct=sum(r["correct"] for r in rows),
                     direction_pairs=sum(a["correct"] and b["correct"] for a,b in zip(rows[::2], rows[1::2])),
                     questions=different_owner_scores(scoring), first_agree=first_agree, last_agree=last_agree,
                     encoded_prompts_seen=duplicates, rows=rows)
        assert len(rows) == 64 and stats["questions"]["stories"] == 16
        if graph:
            assert duplicates == 0
        if items == PROBES[0]:
            frozen = read(Path("experiments/transfer-v2/cases.json"))
            assert [(p, a) for p,a,_ in scoring] == [(r["prompt"],r["answer"]) for r in frozen]
            if original_control and digest == previous["sha256"]:
                assert rows == [{k:r[k] for k in ("text","tokens","stop","correct")}
                                for r in previous["dev_cases"]]
        result["probes"]["+".join(items)] = stats
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    primary = result["probes"]["len+poki"]
    print(mode, seed, seen, primary["correct"], primary["direction_pairs"], primary["questions"])


if __name__ == "__main__":
    main()
