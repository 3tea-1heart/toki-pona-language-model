"""Fetch only public source snapshots; keep full upstream exports under .local."""
import bz2
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / ".local"
DATA = ROOT / "data"
LINKU_REV = "b1c75625c086757e79445c6b8d050eca05edd90b"
LINKU = f"https://raw.githubusercontent.com/lipu-linku/sona/{LINKU_REV}/api/src/raw/v2/words.json"
TATOEBA = "https://downloads.tatoeba.org/exports/per_language/tok/"


def fetch(url):
    path = LOCAL / url.rsplit("/", 1)[1]
    if not path.exists():
        with urlopen(url, timeout=40) as response:
            raw = response.read()
        path.write_bytes(raw)
    raw = path.read_bytes()
    meta = {"url": url, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    manifest = DATA / "sources.json"
    if manifest.exists():
        for item in json.loads(manifest.read_text(encoding="utf-8")).values():
            if isinstance(item, dict) and item.get("url") == url and item["sha256"] != meta["sha256"]:
                raise ValueError("upstream snapshot changed; review a new data version in a separate checkout: " + url)
    return raw, meta


def save(name, obj):
    (DATA / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    LOCAL.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    raw, lex = fetch(LINKU)
    entries = json.loads(raw)
    words = sorted({row["word"] for row in entries.values()})
    save("words.json", words)
    save("linku-index.json", [{"id": k, "word": v["word"], "book": v["book"],
         "usage_category": v["usage_category"], "usage": v["usage"]} for k, v in sorted(entries.items())])
    raw, meta = fetch(TATOEBA + "tok_sentences_CC0.tsv.bz2")
    authors, detail = fetch(TATOEBA + "tok_sentences_detailed.tsv.bz2")
    details = {c[0]: c[3] for c in (l.split("\t") for l in bz2.decompress(authors).decode().splitlines()) if len(c) >= 4}
    records, seen = [], set()
    lines = bz2.decompress(raw).decode().splitlines()
    for line in lines:
        sid, lang, sentence, *rest = line.split("\t")
        key = " ".join(sentence.casefold().split())
        if lang == "tok" and key and key not in seen:
            records.append({"id": sid, "text": sentence, "author": details.get(sid) or None,
                            "url": "https://tatoeba.org/en/sentences/show/" + sid,
                            "origin": "community_submission_unverified", "license": "CC0-1.0"})
            seen.add(key)
    save("cc0.json", records)
    save("sources.json", {"linku": lex, "tatoeba_cc0": meta, "tatoeba_author_lookup": detail,
                          "upstream_rows": len(lines), "unique_sentences": len(records)})
    print(len(words), "unique spellings;", len(records), "unique CC0 sentences")


if __name__ == "__main__":
    main()
