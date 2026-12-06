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
from tokenizer import BOS, EOS, PAD, encode, decode, WORD_BASE, WORDS, BYTE_BASE, END_NAME, ENTITY_BASE, person_names
from worlds import worlds
from gpu_meter import GPUMeter

ROOT = Path(__file__).resolve().parent
CONTEXT = 128


def datasets(mode):
    source = json.loads((ROOT / "data/cc0.json").read_text(encoding="utf-8"))
    valid = [r["text"] for r in source if r["author"] == "hecko"]
    human = [r["text"] for r in source if r["author"] != "hecko"]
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


def loss(net, rows, device, fixed_shape=False):
    seq = pad_sequence(rows, batch_first=True, padding_value=PAD).to(device)
    if fixed_shape:
        seq = F.pad(seq, (0, CONTEXT+1-seq.shape[1]), value=PAD)
    return F.cross_entropy(net(seq[:, :-1]).transpose(1, 2), seq[:, 1:], ignore_index=PAD)


@torch.no_grad()
def evaluate(net, rows, device):
    total, count = 0., 0
    for i in range(0, len(rows), 4):
        chunk = rows[i:i+4]
        n = sum(len(x)-1 for x in chunk)
        total += loss(net, chunk, device).item()*n
        count += n
    return total/count


@torch.no_grad()
def generate(net, prompt, device, limit=32, names="char", reverse_slots=False):
    entities = person_names(prompt) if names == "bound" else []
    if reverse_slots:
        entities.reverse()
    ids = [BOS] + encode(prompt, entities)
    if len(ids) > CONTEXT:
        raise ValueError("prompt exceeds smoke context")
    output = []
    stop = "length"
    for _ in range(limit):
        if len(ids) > CONTEXT:
            stop = "context"
            break
        logits = net(torch.tensor([ids], device=device))[0, -1]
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
    parser.add_argument("--mode", choices=["fit", "mix", "transfer"], default="fit")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--steps", type=int, default=100, help="total optimizer steps, including restored steps")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--out", type=Path, default=Path("runs/fit"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--names", choices=["char", "bound"], default="char")
    parser.add_argument("--fixed-train-shape", action="store_true",
                        help="pad both experiment arms to 128 positions per example")
    args = parser.parse_args()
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
    val = [x for x in val if len(x)-1 <= CONTEXT]
    identity = hashlib.sha256(repr((WORDS,CONFIGS["3M"],[x.tolist() for x in train],args.seed,args.mode)).encode()).hexdigest()
    if args.fixed_train_shape or args.names != "char":
        identity = hashlib.sha256(repr((identity,args.fixed_train_shape,args.names)).encode()).hexdigest()
    net = Model().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, betas=(0.9,0.95))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "last.pt"
    start, seen = 0, 0
    if args.resume:
        state = torch.load(path, map_location=device)
        if state["identity"] != identity:
            raise ValueError("checkpoint corpus/config mismatch")
        net.load_state_dict(state["net"])
        optimizer.load_state_dict(state["optimizer"])
        start, seen = state["step"], state["seen"]
    elif path.exists():
        raise FileExistsError("use a fresh output directory or --resume")
    if args.steps <= start:
        parser.error("total steps must exceed checkpoint step")
    started = time.perf_counter()
    seen_at_start = seen
    logs = []
    for step in range(start, args.steps + 1):
        if step == start or step % 25 == 0 or step == args.steps:
            logs.append({"step": step, "train_nll": evaluate(net, train, device),
                         "held_author_nll": evaluate(net, val, device)})
        if step != start and (step % 25 == 0 or step == args.steps):
            tmp = path.with_suffix(".tmp")
            torch.save(dict(net=net.state_dict(), optimizer=optimizer.state_dict(), identity=identity, names=args.names,
                            step=step, seen=seen), tmp)
            os.replace(tmp, path)
        if step == args.steps:
            break
        rng = random.Random(args.seed + step)
        batch = rng.choices(train, k=8)
        lr = 0.001 * min(1, (step+1)/5) / math.sqrt(max(1, (step+1)/50))
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        value = loss(net, batch, device, args.fixed_train_shape)
        value.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if meter.peak is not None and meter.peak * 2**20 > 3_000_000_000:
            raise RuntimeError("sampled GPU allocation exceeded the 3 GB experiment budget")
        seen += sum(len(t)-1 for t in batch)
    elapsed = time.perf_counter() - started
    samples = [{"prompt": p, **generate(net, p, device, names=args.names)} for p in
               ["akesi li", "toki!", "jan Seli li jo e ilo. jan Pona li jo e len. jan seme li jo e ilo?\n"]]
    report = dict(mode=args.mode, seed=args.seed, device=str(device), torch=torch.__version__,
                  parameters=sum(p.numel() for p in net.parameters()), train_examples=len(train),
                  validation_examples=len(val), cumulative_target_tokens=seen,
                  run_seconds=elapsed, run_target_tokens_s=(seen-seen_at_start)/elapsed,
                  start_step=start, lr=lr, grad_norm=float(grad), logs=logs, samples=samples)
    report.update(names=args.names, fixed_train_shape=args.fixed_train_shape)
    if device.type == "cuda":
        report.update(allocated_peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                      reserved_peak_MiB=torch.cuda.max_memory_reserved()/2**20)
        report.update(meter.stop())
    report_path = args.out / f"report-{start}-{args.steps}.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
