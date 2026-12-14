import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from model import Model, CONFIGS
from tokenizer import BOS, EOS, PAD, encode, decode, WORD_BASE, WORDS, BYTE_BASE, END_NAME, ENTITY_BASE, person_names, TO_ID, VOCAB
from worlds import worlds
from gpu_meter import GPUMeter
from graph_lessons import MODES as GRAPH_MODES, graph_lessons, batch_indices
from dialogue import PAIR_MODES, pair_curriculum

ROOT = Path(__file__).resolve().parent
CONTEXT = 128
CHAT_MODES = ("dialogue", "recall", *PAIR_MODES)


def datasets(mode):
    source = json.loads((ROOT / "data/cc0.json").read_text(encoding="utf-8"))
    valid = [r["text"] for r in source if r["author"] == "hecko"]
    human = [r["text"] for r in source if r["author"] != "hecko"]
    if mode in PAIR_MODES:
        return pair_curriculum(mode), valid
    if mode == "recall":
        from dialogue import recall_curriculum
        return recall_curriculum(), valid
    if mode == "dialogue":
        from dialogue import curriculum
        return curriculum(), valid
    if mode in GRAPH_MODES:
        return graph_lessons(mode), valid
    if mode == "crossed-items":
        from transfer_pairs import crossed_item_lessons
        return crossed_item_lessons(), valid
    if mode == "both-questions":
        from transfer_pairs import question_lessons
        return question_lessons(), valid
    if mode in ("pair-fit", "transfer-only"):
        from transfer_pairs import lessons
        transfer = lessons()
        return (transfer[:2] if mode == "pair-fit" else transfer), valid
    tasks = list(worlds(["Seli", "Pona", "Kili"], ["ilo", "len", "poki"]))
    if mode == "fit":
        human, tasks = human[:4], tasks[:4]
    if mode == "transfer":
        from transfer_pairs import lessons
        # Whole pairs of static questions selected independently of the evaluation.
        kept = [t for i,t in enumerate(tasks) if i//2 % 2 == 0]
        return human + [t["prompt"] + t["answer"] for t in kept] + lessons(), valid
    return human + [t["prompt"] + t["answer"] for t in tasks], valid


def example(text, names="char"):
    prompt, separator, _ = text.partition("\n")
    entities = person_names(prompt) if separator and names == "bound" else None
    return torch.tensor([BOS] + encode(text, entities) + [EOS], dtype=torch.long)


def prediction_targets(seq, objective):
    targets = seq[:, 1:]
    if objective == "full":
        return targets
    # QA examples use a newline between question and answer; standalone prose has none.
    newline = seq[:, :-1] == BYTE_BASE + ord("\n")
    before_answer = newline.cumsum(dim=1) < newline.sum(dim=1, keepdim=True)
    return targets.masked_fill(before_answer, PAD)


def answer_weights(item_weight, device):
    from dialogue import ITEMS
    weights = torch.ones(VOCAB, device=device)
    weights[[TO_ID[item] for item in ITEMS]] = item_weight
    return weights


def copy_links(rows):
    """Training-only (batch, query, key) labels from unambiguous paired stories."""
    from dialogue import ITEMS
    items = {TO_ID[word] for word in ITEMS}
    links = []
    for row, sequence in enumerate(rows):
        ids = sequence.tolist()
        breaks = [i for i,t in enumerate(ids) if t == BYTE_BASE + ord("\n")]
        if len(breaks) == 1:
            continue
        if len(breaks) != 3:
            raise ValueError("expected confirmation or two-turn training row")
        answer = [i for i in range(breaks[-1]+1, len(ids)) if ids[i] in items]
        if len(answer) != 1:
            raise ValueError("expected one item in final answer")
        sources = [i for i in range(breaks[0]) if ids[i] == ids[answer[0]]]
        if len(sources) != 1:
            raise ValueError("expected unique item in first statement")
        links.append((row, answer[0]-1, sources[0]))
    return links


def loss(net, rows, device, fixed_shape=False, objective="full", weights=None, links=None):
    seq = pad_sequence(rows, batch_first=True, padding_value=PAD).to(device)
    if fixed_shape:
        seq = F.pad(seq, (0, CONTEXT+1-seq.shape[1]), value=PAD)
    targets = prediction_targets(seq, objective)
    if links:
        indices = torch.tensor(links, device=device)
        logits, scores = net(seq[:, :-1], indices[:, :2])
        answer = F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=PAD, reduction="sum")
        alignment = F.cross_entropy(scores, indices[:, 2], reduction="sum")
        return (answer + alignment) / (targets != PAD).sum()
    return F.cross_entropy(net(seq[:, :-1]).transpose(1, 2), targets,
                           weight=weights, ignore_index=PAD)


@torch.no_grad()
def evaluate(net, rows, device):
    total, count = 0., 0
    for i in range(0, len(rows), 4):
        chunk = rows[i:i+4]
        n = sum(len(x)-1 for x in chunk)
        total += loss(net, chunk, device).item()*n
        count += n
    return total/count


def pointer_logits(logits, context, scores, item_ids):
    """Route only the item vocabulary's mass through the learned attention head."""
    attention = scores.softmax(-1)
    mass = torch.zeros_like(logits).scatter_add_(0, context, attention)[item_ids]
    prior = logits[item_ids]
    # Attention to non-items retains the original relative item probabilities.
    mixed = mass + (1 - mass.sum()).clamp_min(0) * prior.softmax(-1)
    output = logits.clone()
    output[item_ids] = mixed.log() + prior.logsumexp(0)
    return output


@torch.no_grad()
def generate(net, prompt, device, limit=32, names="char", reverse_slots=False, pointer=False):
    entities = person_names(prompt) if names == "bound" else []
    if reverse_slots:
        entities.reverse()
    ids = [BOS] + encode(prompt, entities)
    if len(ids) > CONTEXT:
        raise ValueError("prompt exceeds smoke context")
    output = []
    stop = "length"
    if pointer:
        from dialogue import ITEMS
        item_ids = torch.tensor([TO_ID[x] for x in ITEMS], device=device)
    for _ in range(limit):
        if len(ids) > CONTEXT:
            stop = "context"
            break
        context = torch.tensor([ids], device=device)
        if pointer:
            query = torch.tensor([[0, len(ids)-1]], device=device)
            output_logits, scores = net(context, query)
            logits = pointer_logits(output_logits[0, -1], context[0], scores[0], item_ids)
        else:
            logits = net(context)[0, -1]
        logits[[PAD, BOS] + list(range(END_NAME + 1, ENTITY_BASE))] = -torch.inf
        logits[ENTITY_BASE+len(entities):BYTE_BASE] = -torch.inf
        logits[WORD_BASE+len(WORDS):] = -torch.inf
        t = int(logits.argmax())
        if t == EOS:
            stop = "eos"
            break
        ids.append(t)
        output.append(t)
        if len(output) >= 18 and output[-6:] == output[-12:-6] == output[-18:-12]:
            stop = "loop"
            break
    return {"text": decode(output, entities, errors="replace"), "tokens": len(output), "stop": stop}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["fit", "mix", "transfer", "pair-fit", "transfer-only", "both-questions", "crossed-items", *CHAT_MODES, *GRAPH_MODES], default="fit")
    parser.add_argument("--item-weight", type=int, choices=[1, 8], default=1,
                        help="relative weight of answer nouns in the recall experiment")
    parser.add_argument("--size", choices=["3M", "10M"], default="3M")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--steps", type=int, default=100, help="total optimizer steps, including restored steps")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--out", type=Path, default=Path("runs/fit"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume", action="store_true")
    source.add_argument("--branch-from", type=Path, help="continue a trusted checkpoint in a new output, optionally changing its objective")
    parser.add_argument("--objective", choices=["full", "qa-answer"], default="full")
    parser.add_argument("--names", choices=["char", "bound"], default="char")
    parser.add_argument("--fixed-train-shape", action="store_true",
                        help="pad both experiment arms to 128 positions per example")
    args = parser.parse_args()
    chat_steps = 896 if args.mode in PAIR_MODES else 400
    if args.mode in CHAT_MODES and (args.objective != "qa-answer" or args.names != "char" or args.steps > chat_steps):
        parser.error(f"chat modes require --objective qa-answer, char, and at most {chat_steps} steps")
    if args.item_weight != 1 and args.mode != "recall":
        parser.error("--item-weight is only available for recall")
    if args.size != "3M" and args.mode != "dialogue":
        parser.error("10M is enabled for dialogue")
    if not 1 <= args.steps <= 1000:
        parser.error("smoke steps must be within 1..1000")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    meter = GPUMeter()
    if device.type == "cuda":
        meter.start()
    train, val = datasets(args.mode)
    if args.names == "bound":
        # Both comparison arms must retain the same source examples.
        train = [t for t in train if len(example(t))-1 <= CONTEXT]
    train = [example(t, args.names) for t in train]
    val = [example(t) for t in val]
    train = [x for x in train if len(x)-1 <= CONTEXT]
    if args.mode in GRAPH_MODES and len(train) != 144:
        raise ValueError("graph modes require all 144 rows to fit the context")
    val = [x for x in val if len(x)-1 <= CONTEXT]
    if args.mode in CHAT_MODES and len(train) != chat_steps * 8:
        raise ValueError("dialogue curriculum truncated")
    identity = hashlib.sha256(repr((WORDS,CONFIGS[args.size],[x.tolist() for x in train],args.seed,args.mode)).encode()).hexdigest()
    if args.fixed_train_shape or args.names != "char":
        identity = hashlib.sha256(repr((identity,args.fixed_train_shape,args.names)).encode()).hexdigest()
    if args.mode == "recall":
        identity = hashlib.sha256(f"{identity}:{args.item_weight}".encode()).hexdigest()
    weights = answer_weights(args.item_weight, device) if args.item_weight != 1 else None
    net = Model(args.size).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, betas=(0.9,0.95))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "last.pt"
    start, seen = 0, 0
    if path.exists() and not args.resume:
        raise FileExistsError("use a fresh output directory or --resume")
    if args.resume or args.branch_from:
        state = torch.load(path if args.resume else args.branch_from, map_location=device)
        if state["identity"] != identity:
            raise ValueError("checkpoint corpus/config mismatch")
        if args.resume and state.get("objective", "full") != args.objective:
            raise ValueError("resume requires the same objective; use --branch-from in a new directory")
        net.load_state_dict(state["net"])
        optimizer.load_state_dict(state["optimizer"])
        start, seen = state["step"], state["seen"]
    if args.steps <= start:
        parser.error("total steps must exceed checkpoint step")
    started = time.perf_counter()
    seen_at_start = seen
    supervised = 0
    link_count = 0
    target_counts = [int((prediction_targets(t[None], args.objective) != PAD).sum()) for t in train]
    logs = []
    for step in range(start, args.steps + 1):
        if step == start or step % 25 == 0 or step == args.steps:
            logs.append({"step": step, "train_nll": evaluate(net, train[:64] if args.mode in CHAT_MODES else train, device),
                         "held_author_nll": evaluate(net, val, device)})
        if step != start and (step % 25 == 0 or step == args.steps):
            tmp = path.with_suffix(".tmp")
            torch.save(dict(net=net.state_dict(), optimizer=optimizer.state_dict(), identity=identity, names=args.names, objective=args.objective, size=args.size, mode=args.mode,
                            step=step, seen=seen, item_weight=args.item_weight, seed=args.seed), tmp)
            os.replace(tmp, path)
        if step == args.steps:
            break
        rng = random.Random(args.seed + step)
        indices = batch_indices(step, args.seed) if args.mode in GRAPH_MODES else rng.choices(range(len(train)), k=8)
        if args.mode in CHAT_MODES:
            indices = range(step * 8, step * 8 + 8)
        batch = [train[i] for i in indices]
        lr = 0.001 * min(1, (step+1)/5) / math.sqrt(max(1, (step+1)/50))
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        links = copy_links(batch) if args.mode == "guided" else None
        value = loss(net, batch, device, args.fixed_train_shape, args.objective, weights, links)
        if links:
            link_count += len(links)
        value.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if meter.peak is not None and meter.peak * 2**20 > 3_000_000_000:
            raise RuntimeError("sampled GPU allocation exceeded the 3 GB experiment budget")
        seen += sum(len(t)-1 for t in batch)
        supervised += sum(target_counts[i] for i in indices)
    elapsed = time.perf_counter() - started
    samples = [{"prompt": p, **generate(net, p, device, names=args.names)} for p in
               ["akesi li", "toki!", "jan Seli li jo e ilo. jan Pona li jo e len. jan seme li jo e ilo?\n"]]
    report = dict(mode=args.mode, seed=args.seed, device=str(device), torch=torch.__version__,
                  parameters=sum(p.numel() for p in net.parameters()), train_examples=len(train),
                  validation_examples=len(val), cumulative_target_tokens=seen,
                  run_seconds=elapsed, run_target_tokens_s=(seen-seen_at_start)/elapsed,
                  start_step=start, lr=lr, grad_norm=float(grad), logs=logs, samples=samples)
    report.update(names=args.names, size=args.size, fixed_train_shape=args.fixed_train_shape, objective=args.objective,
                  run_supervised_targets=supervised)
    if args.mode in CHAT_MODES:
        report.update(item_weight=args.item_weight, identity=identity, distinct_examples=len({tuple(t.tolist()) for t in train}))
    if args.mode == "guided":
        report.update(alignment_layer=len(net.blocks)-2, alignment_head=0, run_alignment_targets=link_count)
    if args.branch_from:
        report["parent_sha256"] = hashlib.sha256(args.branch_from.read_bytes()).hexdigest()
    if device.type == "cuda":
        report.update(allocated_peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                      reserved_peak_MiB=torch.cuda.max_memory_reserved()/2**20)
        report.update(meter.stop())
    report_path = args.out / f"report-{start}-{args.steps}.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
