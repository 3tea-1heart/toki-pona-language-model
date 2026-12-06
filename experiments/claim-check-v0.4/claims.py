"""Closed-grammar evidence verifier. No external packages, model or network."""
from __future__ import annotations
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Claim:
    source: str | None
    subject: str
    relation: str
    object: str
    time: str
    polarity: bool
    mode: str = "fact"


@dataclass(frozen=True)
class Query:
    source: str | None
    subject: str | None
    relation: str
    object: str | None
    time: str


NAME = r"[A-Z][a-z]+"
WORDS = r"[a-z]+(?: [a-z]+)*"
# Small controlled fragment: do not absorb control particles into a free-form NP.
TOK_WORD = r"(?!(?:li|e|la|ala|anu|en|seme|o|kin|taso|a)\b)[a-z]+"
TOK_WORDS = rf"{TOK_WORD}(?: {TOK_WORD})*"


def parse_line(lang, text):
    """Full match only; otherwise return None (not a proven irrelevant line)."""
    source = None
    if lang == "tok":
        quoted = re.fullmatch(rf"jan ({NAME}) li toki e ni: (.+)", text)
        if quoted:
            source, text = quoted.groups()
        m = re.fullmatch(rf"jan ({NAME}) li (wile )?(jo|moku)( ala)? e ({TOK_WORDS})\.", text)
        if m:
            s, want, rel, neg, obj = m.groups()
            return Claim(source, "jan " + s, rel, obj, "plain", not neg, "wish" if want else "fact")
        m = re.fullmatch(rf"tenpo (ni|pini) la, jan ({NAME}) li lon( ala)? ({TOK_WORDS})\.", text)
        if m:
            time, s, neg, obj = m.groups()
            return Claim(source, "jan " + s, "lon", obj, time, not neg)
        m = re.fullmatch(rf"({TOK_WORDS}) li lon( ala)? (sewi pi {TOK_WORDS})\.", text)
        if m:
            s, neg, obj = m.groups()
            return Claim(source, s, "lon", obj, "plain", not neg)
        for pattern in (rf"jan ({NAME}) li wile tawa ({TOK_WORDS})\.",
                        rf"jan ({NAME}) li alasa e ({TOK_WORDS})\.",
                        rf"({TOK_WORDS}) li suwi\."):
            m = re.fullmatch(pattern, text)
            if m:
                return Claim(source, m[1], "other", "", "plain", True, "other")
    elif lang == "en":
        quoted = re.fullmatch(rf"({NAME}) says (.+)", text)
        if quoted:
            source, text = quoted.groups()
        patterns = [
            (rf"({NAME}) (has|does not have|wants to have) the ({WORDS})\.", "has", "plain"),
            (rf"({NAME}) (ate|did not eat) the ({WORDS})\.", "ate", "plain"),
            (rf"({NAME}) (is|is not) in the ({WORDS}) right now\.", "in", "now"),
            (rf"({NAME}) (used to be) in the ({WORDS})\.", "in", "past"),
            (rf"The ({WORDS}) (is|is not) (on top of the {WORDS})\.", "at", "plain"),
        ]
        for pattern, rel, time in patterns:
            m = re.fullmatch(pattern, text)
            if m:
                s, verb, obj = m.groups()
                return Claim(source, s, rel, obj, time, "not" not in verb.split(),
                             "wish" if verb.startswith("wants") else "fact")
        for pattern in (rf"({NAME}) wants to go to the ({WORDS})\.",
                        rf"({NAME}) looks for the ({WORDS})\.",
                        rf"the ({WORDS}) is sweet\."):
            m = re.fullmatch(pattern, text)
            if m:
                return Claim(source, m[1], "other", "", "plain", True, "other")
    return None


def parse_question(lang, text):
    source = None
    if lang == "tok":
        quoted = re.fullmatch(rf"jan ({NAME}) li toki e ni: (.+)", text)
        if quoted:
            source, text = quoted.groups()
        m = re.fullmatch(rf"jan seme li (jo|moku) e ({TOK_WORDS})\?", text)
        if m:
            return Query(source, None, m[1], m[2], "plain")
        m = re.fullmatch(rf"tenpo ni la, jan seme li lon ({TOK_WORDS})\?", text)
        if m:
            return Query(source, None, "lon", m[1], "ni")
        m = re.fullmatch(rf"({TOK_WORDS}) li lon seme\?", text)
        if m:
            return Query(source, m[1], "lon", None, "plain")
    elif lang == "en":
        quoted = re.fullmatch(rf"According to ({NAME}), (.+)", text)
        if quoted:
            source, text = quoted.groups()
            text = text[:1].upper() + text[1:]
        patterns = [
            (rf"Who has the ({WORDS})\?", "has", "plain"),
            (rf"Who ate the ({WORDS})\?", "ate", "plain"),
            (rf"Who is in the ({WORDS}) right now\?", "in", "now"),
        ]
        for pattern, rel, time in patterns:
            m = re.fullmatch(pattern, text)
            if m:
                return Query(source, None, rel, m[1], time)
        m = re.fullmatch(rf"Where is the ({WORDS})\?", text)
        if m:
            return Query(source, m[1], "at", None, "plain")
    return None


def verify(lang, question, lines):
    """Return a reason, answer (if unique), and 0-based supporting line IDs."""
    query = parse_question(lang, question)
    if query is None:
        return "unsupported_question", None, []
    parsed = [parse_line(lang, line) for line in lines]
    if any(claim is None for claim in parsed):
        # An undecoded line might contradict an otherwise usable answer.
        return "unsupported_syntax", None, []
    positive, negative = {}, set()
    for i, c in enumerate(parsed):
        if (c.source, c.relation, c.time, c.mode) != (query.source, query.relation, query.time, "fact"):
            continue
        if query.subject is not None and query.subject != c.subject:
            continue
        if query.object is not None and query.object != c.object:
            continue
        value = c.subject if query.subject is None else c.object
        if c.polarity:
            positive.setdefault(value, []).append(i)
        else:
            negative.add(value)
    if len(positive) > 1 or (positive.keys() & negative):
        return "non_unique_or_conflicting", None, []
    if not positive:
        return "no_matching_fact", None, []
    answer, evidence = next(iter(positive.items()))
    return "supported", answer, evidence


if __name__ == "__main__":
    import argparse
    import json
    from dataclasses import asdict

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=["en", "tok"])
    parser.add_argument("question")
    parser.add_argument("lines", nargs="+")
    args = parser.parse_args()
    reason, answer, support = verify(args.lang, args.question, args.lines)
    evidence = [{"line": i + 1, "quote": args.lines[i],
                 "fact": asdict(parse_line(args.lang, args.lines[i]))} for i in support]
    print(json.dumps({"reason": reason, "answer": answer, "evidence": evidence},
                     ensure_ascii=False, indent=2))
