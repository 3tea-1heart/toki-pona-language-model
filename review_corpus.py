"""Build a private, blinded intake batch. No training or test directories are inputs."""
import bz2
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import re
from urllib.parse import quote
import zipfile

import yaml

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".local"
OUT = CACHE / "review-v1"
REV = "066bff0ecc5906485046fa98d0ed86f651f160d2"
ARCHIVE_HASH = "cf554bb05a306313229adb21c44b19f9b61f3c5502d66ff13e1e298baea472d2"
FIELDS = re.compile(r"^---[ \t]*\n(.*?)\n---[ \t]*(?:\n|$)", re.S)


def digest(value):
    return hashlib.sha256(value.encode("utf8")).hexdigest()


def words(text):
    return tuple(re.findall(r"[^\W_]+", text.casefold()))


def fingerprint(ts):
    width = min(5, len(ts))
    return set(zip(*(ts[i:] for i in range(width))))


def near_rows(a, b):
    if min(len(a[0]), len(b[0])) <= 6:
        short, long = sorted((a[0], b[0]), key=len)
        return short == long or (len(short) >= 3 and len(long) == len(short)+1 and
            any(long[:i]+long[i+1:] == short for i in range(len(long))))
    return len(a[1] & b[1])/len(a[1] | b[1]) >= 0.60


def signature(text):
    ts = words(text)
    return ts, fingerprint(ts)


def rows_from_poki(z, audit):
    for path in sorted(z.namelist()):
        if "/plaintext/" not in path or not path.endswith(".md"):
            continue
        audit["poki_files"] += 1
        record = z.read(path).decode("utf-8-sig").replace("\r\n", "\n")
        match = FIELDS.match(record)
        try:
            meta = yaml.safe_load(match[1]) if match else None
        except yaml.YAMLError:
            meta = None
        if not isinstance(meta, dict):
            audit["poki_invalid_metadata"] += 1
            continue
        text = record[match.end():]
        literal = str(meta.get("license") or "")
        license_id = re.sub(r"[-\s]+", "-", literal.strip().upper())
        if license_id not in {"CC-BY-4.0", "CC-BY-3.0", "CC-BY-SA-4.0", "CC-BY-SA-3.0", "CC0-1.0"}:
            audit["poki_license_outside_batch"] += 1
            continue
        authors = [str(a) for a in (meta.get("authors") or []) if a]
        tags = meta.get("tags") or []
        sources = [s for s in (meta.get("sources") or []) if isinstance(s,str) and s.startswith(("https://","http://"))]
        if not authors or not sources or meta.get("original") or "translation" in tags or not text.strip():
            audit["poki_missing_provenance_or_derivative"] += 1
            continue
        relative = path.split("/", 1)[1]
        yield dict(source="poki", key=relative, title=meta.get("title"), authors=authors,
                   license=license_id, license_raw=literal, tags=tags, upstream=sources,
                   url=f"https://github.com/kulupu-lapo/poki/blob/{REV}/"+quote(relative),
                   origin="tagged_original" if "original" in tags else "unverified",
                   text=text)


def write_lines(name, rows):
    path = OUT / name
    path.write_bytes("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows).encode())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    audit = Counter()
    previous = json.loads((ROOT / "data/cc0.json").read_text(encoding="utf-8"))
    old_authors = {r["author"].casefold() for r in previous if r["author"]}
    signatures = [signature(r["text"]) for r in previous]
    manifest = json.loads((ROOT / "data/sources.json").read_text(encoding="utf-8"))
    raw = (CACHE/"tok_sentences_detailed.tsv.bz2").read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["tatoeba_author_lookup"]["sha256"]:
        raise ValueError("Tatoeba snapshot mismatch")
    candidates = []
    for line in bz2.decompress(raw).decode().splitlines():
        sid, language, text, author, *_ = line.split("\t")
        audit["tatoeba_rows"] += 1
        if language == "tok" and author and author.casefold() not in old_authors and 2 <= len(words(text)) <= 60:
            candidates.append(dict(source="tatoeba", key=sid, title=None, authors=[author],
                license="CC-BY-2.0-FR", license_raw="Tatoeba general export", tags=["sentence"],
                upstream=["https://tatoeba.org/en/sentences/show/"+sid],
                url="https://tatoeba.org/en/sentences/show/"+sid, origin="unverified", text=text))
    archive = CACHE/f"poki-{REV}.zip"
    archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
    if archive_hash != ARCHIVE_HASH:
        raise ValueError("poki archive mismatch; review the new snapshot separately")
    with zipfile.ZipFile(archive) as z:
        candidates.extend(rows_from_poki(z, audit))
    candidates.sort(key=lambda r: digest("jan-lili-review-v1/"+r["source"]+"/"+r["key"]))
    counts, authors_seen, used_sources = Counter(), Counter(), set()
    selected = []
    for row in candidates:
        src = row["source"]
        authors = {a.casefold().strip() for a in row["authors"]}
        if counts[src] >= 50 or any(authors_seen[a] >= 4 or a in old_authors for a in authors):
            continue
        if used_sources.intersection(row["upstream"]):
            continue
        sig = signature(row["text"])
        if not sig[0] or any(near_rows(sig, other) for other in signatures):
            audit["similarity_skips"] += 1
            continue
        row["text_sha256"] = digest(row["text"])
        row["review_id"] = digest("blind-v1/"+row["key"]+"/"+src)[:16]
        row["review_status"] = "pending"
        selected.append(row)
        counts[src] += 1
        used_sources.update(row["upstream"])
        authors_seen.update(authors)
        signatures.append(sig)
        if len(selected) == 100:
            break
    if counts != {"poki":50,"tatoeba":50}:
        raise ValueError(f"incomplete strata: {counts}")
    OUT.mkdir(exist_ok=True)
    reserve = Counter()
    for row in selected:
        exclusive = all(authors_seen[a.casefold().strip()] == 1 for a in row["authors"])
        row["partition"] = "development_candidate"
        if exclusive and reserve[row["source"]] < 4:
            row["partition"] = "holdout_candidate"
            reserve[row["source"]] += 1
    # Keep reviewer edits independent from these reproducible input files.
    key_hash = write_lines("source-key.jsonl", ({k:v for k,v in r.items() if k!="text"} for r in selected))
    blind_hash = {}
    for partition in ("development_candidate", "holdout_candidate"):
        blind_hash[partition] = write_lines(partition+".jsonl",
            ({"id":r["review_id"], "text":r["text"]} for r in selected if r["partition"] == partition))
    summary = dict(audit=dict(audit), sources=dict(counts), authors=len(authors_seen),
        licenses=dict(Counter(r["license"] for r in selected)),
        tags=dict(Counter(itertools.chain.from_iterable(r["tags"] for r in selected))),
        questions=sum("?" in r["text"] for r in selected),
        poki_revision=REV, archive_sha256=archive_hash,
        key_sha256=key_hash, reader_sha256=blind_hash, holdout_candidates=dict(reserve))
    print(json.dumps(summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
