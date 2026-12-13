"""Try a trusted local smoke checkpoint with your own Latin-script prompt."""
import argparse
import json
import torch
from model import Model
from train import generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("prompt")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--limit", type=int, default=32, choices=range(1, 129), metavar="1..128")
    args = parser.parse_args()
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    model = Model(checkpoint.get("size", "3M")).to(args.device).eval()
    model.load_state_dict(checkpoint["net"])
    try:
        result = generate(model, args.prompt, args.device, limit=args.limit, names=checkpoint.get("names", "char"))
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
