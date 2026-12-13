"""Original synthetic mini-dialogues. Each line alternates user and assistant."""
import itertools

ITEMS = ("kili", "kala", "pan", "telo", "soweli", "kasi", "akesi", "waso",
         "sike", "supa", "tomo", "lipu", "mun", "suno", "luka", "nena")
HELD = list(zip(ITEMS[::2], ITEMS[1::2]))
QUESTIONS = ("mi wile e seme?", "jan pona mi li wile e seme?")
ACK = "pona."
SMALL_TALK = (
    ("toki!", "toki! sina pilin seme?"),
    ("toki.", "toki! sina pilin seme?"),
    ("sina pilin seme?", "mi pilin pona. sina pilin seme?"),
    ("mi pilin ike.", "a. seme li lon?"),
    ("mi pilin pona.", "pona a! seme li pona tawa sina?"),
    ("mi wile lape.", "o lape pona!"),
    ("mi wile moku.", "sina wile moku e seme?"),
    ("mi wile toki.", "sina wile toki e seme?"),
    ("sina jan seme?", "mi jan lili."),
    ("nimi sina li seme?", "nimi mi li jan lili."),
    ("mi tawa.", "tawa pona!"),
    ("pona tawa sina.", "pona tawa sina kin!"),
    ("toki!", "toki! sina pilin seme?", "mi pilin ike.", "a. seme li lon?"),
    ("toki!", "toki! sina pilin seme?", "mi pilin pona.", "pona a! seme li pona tawa sina?"),
)


def prompt(lines):
    if len(lines) % 2 != 1 or any(not x.strip() or "\n" in x or "\r" in x for x in lines):
        raise ValueError("expected alternating nonempty single lines ending in a user turn")
    return "\n".join(lines) + "\n"


def scene(x, y, kind):
    mine = f"mi wile e {x}."
    friend = f"jan pona mi li wile e {y}."
    if kind == "forward":
        return mine + " " + friend
    if kind == "reverse":
        return friend + " " + mine
    if kind == "change":
        return f"tenpo pini la mi wile e {x}. tenpo ni la mi wile e {y}."
    raise ValueError(kind)


def reply(who, item):
    owner = ("sina", "jan pona sina")[who]
    return f"{owner} li wile e {item}." if who else f"sina wile e {item}."


def materials():
    groups = {"social": ["\n".join(t) for t in SMALL_TALK], "ack": [],
              "recall": [], "change": [], "unknown": []}
    for x, y in itertools.permutations(ITEMS, 2):
        if (x, y) in HELD or (y, x) in HELD:
            continue
        for kind in ("forward", "reverse", "change"):
            fact = scene(x, y, kind)
            groups["ack"].append(fact + "\n" + ACK)
            if kind == "change":
                groups["change"].append(prompt([fact, ACK, QUESTIONS[0]]) + reply(0, y))
            else:
                for who, item in enumerate((x, y)):
                    groups["recall"].append(prompt([fact, ACK, QUESTIONS[who]]) + reply(who, item))
    for item in ITEMS:
        for who, fact in enumerate((f"jan pona mi li wile e {item}.", f"mi wile e {item}.")):
            groups["ack"].append(fact + "\n" + ACK)
            ask = ("sina wile e seme?", "jan pona sina li wile e seme?")[who]
            groups["unknown"].append(prompt([fact, ACK, QUESTIONS[who]]) + "mi sona ala. " + ask)
    return groups


def curriculum():
    # Keep different tasks in each batch, so short acknowledgements cannot dominate.
    import random
    rng = random.Random(731)
    groups = materials()
    schedule = ("social", "ack", "recall", "recall", "recall", "recall", "change", "unknown")
    return [rng.choice(groups[key]) for _ in range(400) for key in schedule]
