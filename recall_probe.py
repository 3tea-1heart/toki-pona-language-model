"""Free generation on single-speaker minimal pairs and controlled distractors."""
from collections import Counter
import re

from dialogue import ACK, ITEMS, QUESTIONS, prompt, recall_curriculum, reply


def forms(x, y):
    return {
        "plain": f"mi wile e {x}.",
        "now": f"tenpo ni la mi wile e {x}.",
        "greeting": f"toki! mi wile e {x}.",
        "emphasis": f"mi wile e {x} a.",
        "before": f"mi lukin e {y}. mi wile e {x}.",
        "after": f"mi wile e {x}. mi lukin e {y}.",
    }


def nouns(text):
    return [word for word in re.findall(r"[A-Za-z]+", text) if word in ITEMS]


def score(response, item):
    words = nouns(response["text"])
    guess = words[0] if len(words) == 1 else None
    return dict(**response, predicted=guess, item_correct=guess == item,
                correct=response["stop"] == "eos" and response["text"].strip() == reply(0, item))


def follow_up(say, statement, response):
    text = response["text"].strip()
    if response["stop"] != "eos" or not text or len(text.splitlines()) != 1:
        return dict(text="", tokens=0, stop="invalid_history")
    return say([statement, text, QUESTIONS[0]])


def evaluate_recall(say):
    no_history = say([QUESTIONS[0]])
    rows = {}
    known = set(recall_curriculum())
    for index, item in enumerate(ITEMS):
        other = ITEMS[(index+3) % len(ITEMS)]
        for family, statement in forms(item, other).items():
            turns = [statement, ACK, QUESTIONS[0]]
            gold = reply(0, item)
            assert (prompt(turns) + gold in known) == (family in ("plain", "now"))
            first = say([statement])
            fixed = say(turns)
            live = fixed if first["stop"] == "eos" and first["text"].strip() == ACK else follow_up(say, statement, first)
            rows.setdefault(family, []).append(dict(
                statement=statement, item=item, gold=gold, first=first,
                last_noun=nouns(statement)[-1], fixed=score(fixed, item), live=score(live, item)))
    summary = {}
    for family, cases in rows.items():
        summary[family] = dict(
            first_ack=sum(c["first"]["text"].strip() == ACK and c["first"]["stop"] == "eos" for c in cases),
            fixed=sum(c["fixed"]["correct"] for c in cases),
            live=sum(c["live"]["correct"] for c in cases),
            item_correct=sum(c["live"]["item_correct"] for c in cases),
            last_noun=sum(c["last_noun"] == c["item"] for c in cases),
            last_noun_errors=sum(c["live"]["predicted"] == c["last_noun"] != c["item"] for c in cases),
            guesses=dict(Counter(c["live"]["predicted"] or "other" for c in cases)),
            stops=dict(Counter(c["live"]["stop"] for c in cases)))
    return dict(summary=summary, rows=rows, question=QUESTIONS[0], no_history=no_history,
                no_history_correct=sum(score(no_history, item)["correct"] for item in ITEMS))
