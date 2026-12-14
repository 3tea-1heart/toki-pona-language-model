"""Original synthetic mini-dialogues. Each line alternates user and assistant."""
import itertools
import random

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
    rng = random.Random(731)
    groups = materials()
    schedule = ("social", "ack", "recall", "recall", "recall", "recall", "change", "unknown")
    return [rng.choice(groups[key]) for _ in range(400) for key in schedule]


def recall_curriculum():
    """Exactly 25 acknowledgement and 75 recall exposures per form and noun."""
    rng = random.Random(731)
    statements = [f"{prefix}mi wile e {item}."
                  for prefix in ("", "tenpo ni la ") for item in ITEMS]
    acknowledgements = [text + "\n" + ACK for text in statements]
    recalls = [prompt([text, ACK, QUESTIONS[0]]) + reply(0, item)
               for text, item in zip(statements, ITEMS * 2)]
    rows = []
    for _ in range(25):
        rng.shuffle(acknowledgements)
        # Shuffle three full passes separately, avoiding systematic item order.
        answers = []
        for _ in range(3):
            rng.shuffle(recalls)
            answers.extend(recalls)
        for i in range(16):
            rows.extend(acknowledgements[2*i:2*i+2])
            rows.extend(answers[6*i:6*i+6])
    return rows


PAIR_MODES = ("direct", "quote", "varied", "guided")
STATEMENT_PREFIXES = ("", "o kute. ", "mi toki e ni: ", "o kute pona. ")
QUESTION_PREFIXES = ("", "o toki. ", "mi wile sona e ni: ", "o pana e sona. ",
                     "sina ken toki tawa mi. ", "o weka ala e sona ni. ")


def varied_curriculum(rows):
    """Change only user wording. Each pair has the same context and question cue."""
    rng = random.Random(732)
    schedules = {}
    extras = []
    varied = []
    for row in rows:
        lines = row.splitlines()
        fact = lines[0]
        if fact not in schedules:
            # Every story gets four different confirmations and six question
            # pairs. Distribute two extra prefixes per story without replacement
            # across consecutive stories, so each prefix is equally frequent.
            acks = rng.sample(STATEMENT_PREFIXES, 4)
            if not extras:
                extras = rng.sample(STATEMENT_PREFIXES, 4)
            statements = rng.sample(STATEMENT_PREFIXES, 4) + [extras.pop(), extras.pop()]
            rng.shuffle(statements)
            schedules[fact] = acks, statements, rng.sample(QUESTION_PREFIXES, 6)
        acks, statements, questions = schedules[fact]
        if len(lines) == 2:
            lines[0] = acks.pop() + fact
        else:
            lines[0] = statements[-1] + fact
            second = lines[2] == QUESTIONS[1]
            lines[2] = questions[-1] + lines[2]
            if second:
                statements.pop()
                questions.pop()
        varied.append("\n".join(lines))
    return varied


def evidence(who, item):
    speaker = ("mi", "jan pona mi li")[who]
    return f"{speaker} wile e {item}."


def pair_curriculum(mode):
    """Two passes of balanced confirmations and paired questions, in the same order."""
    if mode not in PAIR_MODES:
        raise ValueError(mode)
    if mode in ("varied", "guided"):
        return varied_curriculum(pair_curriculum("direct"))
    stories = []
    for x, y in itertools.permutations(ITEMS, 2):
        if (x, y) in HELD or (y, x) in HELD:
            continue
        for kind in ("forward", "reverse"):
            stories.append((scene(x, y, kind), (x, y)))
    rng = random.Random(731)
    rows = []
    for _ in range(2):
        acknowledgements = [s for _ in range(2) for s in rng.sample(stories, len(stories))]
        pairs = [s for _ in range(3) for s in rng.sample(stories, len(stories))]
        for i in range(len(stories)):
            for fact, _ in acknowledgements[2*i:2*i+2]:
                rows.append(fact + "\n" + ACK)
            for fact, items in pairs[3*i:3*i+3]:
                for who, item in enumerate(items):
                    answer = reply(who, item)
                    if mode == "quote":
                        answer = f'sina toki e ni: "{evidence(who, item)}" ' + answer
                    rows.append(prompt([fact, ACK, QUESTIONS[who]]) + answer)
    return rows
