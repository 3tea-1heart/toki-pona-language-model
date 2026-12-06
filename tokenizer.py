"""v1: stable byte IDs, immutable word order, local entity table per document."""
import json
import re
from pathlib import Path

WORDS = json.loads((Path(__file__).parent / "data/words.json").read_text(encoding="utf-8"))
WORD_BASE = 288
TO_ID = {word: WORD_BASE + i for i, word in enumerate(WORDS)}
PAD, BOS, EOS, NAME, END_NAME = range(5)
ENTITY_BASE, BYTE_BASE, VOCAB = 8, 32, 512
assert WORD_BASE + len(WORDS) <= VOCAB
PIECES = re.compile(r"[A-Za-z]+|[^A-Za-z]+")


def person_names(prompt):
    """Stable slots for up to 16 people explicitly introduced by 'jan Name'."""
    names = dict.fromkeys(re.findall(r"\bjan\s+([A-Z][a-z]*)\b", prompt))
    return sorted(list(names)[:16])


def encode(text, entities=None):
    if not isinstance(text, str):
        raise TypeError("expected Unicode text")
    ids = []
    for part in PIECES.findall(text):
        if part in TO_ID:
            ids.append(TO_ID[part])
        elif entities is not None and part in entities:
            i = entities.index(part)
            if i >= 16:
                raise ValueError("entity slot outside 0..15")
            ids.append(ENTITY_BASE + i)
        else:
            named = part.isascii() and part.isalpha() and part[0].isupper()
            if named:
                ids.append(NAME)
            ids.extend(BYTE_BASE + b for b in part.encode("utf-8"))
            if named:
                ids.append(END_NAME)
    return ids


def decode(ids, entities=None, errors="strict"):
    buf = bytearray()
    for i in ids:
        if i in (PAD, BOS, EOS, NAME, END_NAME):
            continue
        if BYTE_BASE <= i < WORD_BASE:
            buf.append(i - BYTE_BASE)
        elif WORD_BASE <= i < WORD_BASE + len(WORDS):
            buf.extend(WORDS[i - WORD_BASE].encode())
        elif ENTITY_BASE <= i < ENTITY_BASE + 16 and entities is not None and i - ENTITY_BASE < len(entities):
            buf.extend(entities[i - ENTITY_BASE].encode())
        else:
            raise ValueError(f"unbound or reserved token {i}")
    return buf.decode("utf-8", errors=errors)


def warnings(text, mode="normal"):
    if mode not in ("strict", "normal", "creative", "fragment"):
        raise ValueError("unknown register")
    if mode in ("creative", "fragment"):
        return []
    issues = []
    for match in re.finditer(r"(?:^|[.!?]\s+)(mi|sina)\s+li\b", text):
        issues.append({"rule": "bare-pronoun-li", "offset": match.start(1), "mode": mode})
    if mode == "strict" and text.strip().endswith(" e"):
        issues.append({"rule": "unfinished-object", "mode": mode})
    return issues
