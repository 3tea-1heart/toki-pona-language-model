"""Run one exchange against the pinned community ONNX model on CPU."""
import argparse
import json
from pathlib import Path
import re
from urllib.request import urlopen
import numpy as np
import onnxruntime as ort
import torch
from train import Model, generate

BASE = ("https://huggingface.co/sup-computer/pona-nanogpt-1/resolve/"
        "2062be628c40c353e0ab951d6aeef49e65a19a74/pona-nanogpt-1")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--prompt", default="toki!")
    args = parser.parse_args()
    local = Path(".local")
    local.mkdir(exist_ok=True)
    for ext in (".vocab.json", ".onnx"):
        path = local / ("peer" + ext)
        if not path.exists():
            with urlopen(BASE + ext, timeout=45) as r:
                raw = r.read()
            path.write_bytes(raw)
    vocab = json.loads((local / "peer.vocab.json").read_text(encoding="utf-8"))
    session = ort.InferenceSession(str(local / "peer.onnx"), providers=["CPUExecutionProvider"])
    torch.set_num_threads(2)
    net = Model().eval()
    net.load_state_dict(torch.load(args.checkpoint, map_location="cpu")["net"])
    first = generate(net, args.prompt, "cpu")
    stoi = vocab["stoi"]
    itos = {i:t for t,i in stoi.items()}
    ids = [stoi.get(t, stoi["<name>"] if t[0].isupper() else 0)
           for t in re.findall(r"[A-Za-z]+|[^\w\s]", first["text"])] + [stoi["\n"]]
    rng = np.random.default_rng(41)
    words = []
    for _ in range(24):
        logits = session.run(None, {"tokens": np.array([ids[-128:]], dtype=np.int64)})[0][0]
        probs = np.exp((logits - logits.max()) / 0.8)
        t = int(rng.choice(len(probs), p=probs / probs.sum()))
        if itos[t] == "\n":
            break
        words.append(itos[t])
        ids.append(t)
        if words[-1] in (".","!","?"):
            break
    reply = re.sub(r"\s+([.!?,])", r"\1", " ".join(words))
    return {"seed_prompt": args.prompt, "jan_lili": first, "community_model": reply,
            "jan_lili_continuation": generate(net, reply, "cpu")}


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=True))
