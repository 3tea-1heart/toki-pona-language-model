"""Local alternating turns and the v0.3 dialogue pilot."""
import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import torch

from dialogue import ACK, HELD, PAIR_MODES, QUESTIONS, curriculum, prompt, reply, scene
from model import Model
from train import generate


def evaluate(say):
    result = {}
    seen = {d.rsplit("\n", 1)[0] for d in curriculum()}
    for mode in ("fixed", "live", "no_history", "change"):
        rows = []
        for a, b in HELD:
            for x, y in ((a,b), (b,a)):
                for kind in (("change",) if mode == "change" else ("forward", "reverse")):
                    fact = scene(x, y, kind)
                    assert fact not in seen
                    first = say([fact]) if mode == "live" else None
                    history = [fact, first["text"] if first else ACK]
                    if mode == "no_history":
                        history = []
                    for who, item in enumerate((y,) if mode == "change" else (x,y)):
                        lines = history + [QUESTIONS[who]]
                        gold = reply(who, item)
                        if first and (not first["text"].strip() or "\n" in first["text"] or "\r" in first["text"]):
                            response = dict(text="", stop="invalid_history", tokens=0)
                        else:
                            response = say(lines)
                        rows.append(dict(lines=lines, first=first, gold=gold, **response,
                                         correct=response["text"].strip() == gold))
        stats = {"correct":sum(r["correct"] for r in rows), "total":len(rows)}
        if mode != "change":
            stats["both"] = sum(a["correct"] and b["correct"] for a,b in zip(rows[::2],rows[1::2]))
        result[mode] = dict(stats=stats, rows=rows)
    probes = [["toki!"], ["mi pilin ike."], ["mi pilin ike mute."], ["sina jan seme?"],
              ["mi wile e kili.", ACK, QUESTIONS[1]],
              ["jan pona mi li wile e kala.", ACK, QUESTIONS[0]],
              ["mi wile e kili. jan pona mi li wile e kala.", ACK, "seme li pona tawa mi?"],
              ["jan pona mi li wile e kala. mi wile e kili.", ACK, "jan pona mi li wile e seme a?"]]
    result["samples"] = [dict(lines=p, seen="\n".join(p) in seen, **say(p)) for p in probes]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cpu", choices=["cpu","cuda"])
    parser.add_argument("--eval-out", type=Path)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--paraphrase", action="store_true", help="run the two legacy 8-story tests")
    variants.add_argument("--unseen", action="store_true", help="run the 32-story wording tests")
    variants.add_argument("--transfer", action="store_true", help="run the two new A4 wording tests")
    variants.add_argument("--internal", action="store_true", help="insert ijo inside the questions")
    variants.add_argument("--panel", action="store_true", help="all paired A3-A5 probes")
    parser.add_argument("--pointer", action="store_true", help="enable experimental item copying on guided weights")
    parser.add_argument("--say", action="append")
    args = parser.parse_args()
    torch.set_num_threads(4)
    state = torch.load(args.checkpoint, map_location="cpu")
    if state.get("mode") not in ("dialogue", "recall", *PAIR_MODES):
        parser.error("use a local chat checkpoint")
    if args.pointer and state["mode"] != "guided":
        parser.error("--pointer needs a guided checkpoint")
    if (args.paraphrase or args.unseen or args.transfer or args.panel or args.internal) and (
            not args.eval_out or state["mode"] not in PAIR_MODES):
        parser.error("wording probes require --eval-out and a two-person checkpoint")
    net = Model(state["size"]).to(args.device).eval()
    net.load_state_dict(state["net"])

    @lru_cache(maxsize=512 if args.eval_out else 0)
    def respond(text):
        return generate(net, text, args.device, 56 if state["mode"] in PAIR_MODES else 32,
                        pointer=args.pointer)

    def say(lines):
        return respond(prompt(lines))

    if args.eval_out:
        if state["mode"] in PAIR_MODES:
            from role_probe import LEGACY, TRANSFER, UNSEEN, evaluate_roles
            if args.paraphrase or args.unseen or args.transfer or args.panel or args.internal:
                if args.panel:
                    keys = ("original", *LEGACY, *UNSEEN, *TRANSFER, "internal")
                elif args.internal:
                    keys = ("internal",)
                else:
                    keys = LEGACY if args.paraphrase else TRANSFER if args.transfer else UNSEEN
                result = {key:evaluate_roles(say, state["mode"], key) for key in keys}
                print({key:r["stats"]["complete_pairs"] for key,r in result.items()})
            else:
                result = evaluate_roles(say, state["mode"])
                print(result["stats"])
            result.update(mode=state["mode"], seed=state["seed"])
            if args.pointer or args.internal or args.panel:
                result["pointer"] = args.pointer
        elif state["mode"] == "recall":
            from recall_probe import evaluate_recall
            result = evaluate_recall(say)
            result.update(mode=state["mode"], item_weight=state["item_weight"], seed=state["seed"])
            print({k:v["live"] for k,v in result["summary"].items()})
        else:
            result = evaluate(say)
            print({k:v["stats"] for k,v in result.items() if k!="samples"})
        result.update(size=state["size"], step=state["step"],
                      sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
        args.eval_out.parent.mkdir(exist_ok=True, parents=True)
        args.eval_out.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        return
    history = []
    inputs = iter(args.say) if args.say else iter(lambda: input("sina > "), "")
    for line in inputs:
        if not line.strip():
            break
        try:
            answer = say(history + [line])
        except ValueError as error:
            parser.error(str(error))
        print("jan lili >", answer["text"])
        if answer["stop"] != "eos" or not answer["text"].strip() or len(answer["text"].splitlines()) != 1:
            print("stop:", answer["stop"])
            break
        history.extend([line, answer["text"].strip()])


if __name__ == "__main__":
    main()
