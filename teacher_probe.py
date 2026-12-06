"""Offline Qwen teacher diagnostic. Only input files are the model and llama-server."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import socket
import subprocess
import tempfile
import time
from urllib.error import URLError
from urllib.request import build_opener, ProxyHandler, Request

MODEL_REV = "9217f5db79a29953eb74d5343926648285ec7e67"
MODEL_SHA = "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e"
PROMPT_VERSION = "jan-sona-transfer-1"
SEED = 4107
LIMIT = 224
SYSTEM = ("You write teaching material in Toki Pona. The JSON facts are the source of truth. "
          "Keep the names and objects exactly as given. Write one natural short scene in Toki Pona, "
          "then a question about who has the object now, a short answer, and one sentence of evidence. "
          "When the recipient is unknown, preserve the uncertainty and ask for clarification. "
          "Return one JSON object with four string fields: text, question, answer, evidence. "
          "Write their values only in Toki Pona. Do not explain the task.")
FAMILIES = ("give", "keep", "relay", "unclear")
DEMO = [
    {"role":"user", "content":'{"initial_owner":"Pisu","object":"kili","events_in_order":[{"action":"give","from":"Pisu","to":"Neli","object":"kili"}],"known_final_owner":"Neli","clarification_needed":false}'},
    {"role":"assistant", "content":'{"text":"jan Pisu li jo e kili. jan Pisu li pana e kili tawa jan Neli.","question":"tenpo ni la jan seme li jo e kili?","answer":"jan Neli li jo e kili.","evidence":"jan Pisu li pana e kili tawa jan Neli."}'},
]


def make_cases():
    rng = random.Random(SEED)
    names = ["Alo", "Ema", "Ilo", "Kano", "Lenu", "Mako", "Nopa", "Osi",
             "Palu", "Saku", "Teni", "Walo"]
    cases = []
    for family in FAMILIES:
        for i in range(8):
            a, b, c = rng.sample(names, 3)
            item = ("lipu", "ilo", "len", "poki")[i % 4]
            action = {"give":"give", "keep":"did_not_give", "relay":"give",
                      "unclear":"give_to_one_of_two"}[family]
            recipient = [b,c] if family == "unclear" else b
            events = [{"action":action, "from":a, "to":recipient, "object":item}]
            holder = a
            for event in events:
                if event["action"] == "give":
                    holder = event["to"]
                elif event["action"] == "give_to_one_of_two":
                    holder = None
            if family == "relay":
                events.append({"action":"give", "from":holder, "to":c, "object":item})
                holder = c
            world = {"initial_owner":a, "object":item, "events_in_order":events,
                     "known_final_owner":holder, "clarification_needed":holder is None}
            cases.append({"id":f"{family}-{i+1:02}", "family":family, "world":world})
    return cases


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def parse_fields(text):
    try:
        obj = json.loads(text)
    except (TypeError, ValueError):
        return None
    needed = ("text", "question", "answer", "evidence")
    if isinstance(obj, dict) and all(isinstance(obj.get(k), str) and obj[k].strip() for k in needed):
        return {k:obj[k] for k in needed}
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="new directory for this run")
    ap.add_argument("--one-example", action="store_true", help="insert one fixed demonstration before each case")
    args = ap.parse_args()
    if sha256(args.model) != MODEL_SHA:
        raise ValueError("wrong model or damaged download")
    version = subprocess.check_output([args.server, "--version"], stderr=subprocess.STDOUT,
                                      text=True).strip()
    args.out.mkdir(parents=True, exist_ok=False)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    options = ["--n-gpu-layers", "0", "--threads", "6", "--ctx-size", "2048", "--parallel", "1"]
    params = {"temperature":0.0, "seed":SEED, "max_tokens":LIMIT, "stream":False,
              "model":"jan-sona-q8"}
    meta = dict(model="Qwen/Qwen2.5-0.5B-Instruct-GGUF", revision=MODEL_REV,
                sha256=MODEL_SHA, runtime=version, server_options=options, decoding=params,
                system=SYSTEM, prompt_version=PROMPT_VERSION, case_seed=SEED)
    if args.one_example:
        meta.update(prompt_version=PROMPT_VERSION+"-one-example", demonstration=DEMO)
    (args.out/"run.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    opener = build_opener(ProxyHandler({}))
    url = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen([args.server, "-m", args.model, "--host", "127.0.0.1",
                                    "--port", str(port), "--alias", "jan-sona-q8", *options],
                                   stdout=log, stderr=log)
        try:
            deadline = time.monotonic()+60
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(log.read()[-2500:].decode(errors="replace"))
                try:
                    with opener.open(url+"/health", timeout=2) as res:
                        if json.load(res).get("status") == "ok":
                            break
                except (URLError, TimeoutError):
                    time.sleep(.25)
            else:
                raise TimeoutError("model startup")
            totals = Counter()
            with (args.out/"outputs.jsonl").open("x", encoding="utf-8", newline="\n") as out:
                for case in make_cases():
                    user = json.dumps(case["world"], ensure_ascii=False, separators=(",", ":"))
                    messages = [{"role":"system","content":SYSTEM}]
                    if args.one_example:
                        messages.extend(DEMO)
                    payload = dict(params, messages=messages+[{"role":"user","content":user}])
                    req = Request(url+"/v1/chat/completions", data=json.dumps(payload).encode(),
                                  headers={"Content-Type":"application/json"})
                    start = time.perf_counter()
                    with opener.open(req, timeout=90) as res:
                        answer = json.load(res)
                    choice = answer["choices"][0]
                    raw = choice["message"]["content"]
                    row = dict(**case, user=user, raw=raw, usage=answer["usage"],
                               stop=choice["finish_reason"], seconds=round(time.perf_counter()-start, 4),
                               fields_valid=parse_fields(raw) is not None)
                    out.write(json.dumps(row, ensure_ascii=False)+"\n")
                    out.flush()
                    totals["rows"] += 1
                    totals["fields_valid"] += row["fields_valid"]
                    totals["output_tokens"] += row["usage"]["completion_tokens"]
                    if totals["rows"] % 8 == 0:
                        print(dict(totals), flush=True)
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    main()
