"""Matched object pairings and contrastive batches built only from training stories."""
import itertools
import random
import re

from transfer_pairs import lesson_rows, question_lessons


MODES = ("two-classes", "triangle")
ITEM = re.compile(r"(?<=e )(ilo|len|poki)\b")
PERSON = re.compile(r"(?<=jan )[A-Z][a-z]+\b")


def edges(mode):
    if mode not in MODES:
        raise ValueError(mode)
    base = itertools.product(("ilo", "kiwen", "lipu"), ("len", "poki", "supa"))
    swaps = {("ilo", "supa"): ("ilo", "lipu"), ("lipu", "poki"): ("supa", "poki")}
    return [swaps.get(pair, pair) if mode == "triangle" else pair for pair in base]


def graph_lessons(mode):
    docs, worlds, result = question_lessons(), lesson_rows(), []
    pairings = edges(mode)
    for group in range(18):
        world = worlds[2 * group]
        original = [item for _, item, _ in world["events"]]
        objects = pairings[group % 9]
        if group >= 9:
            objects = objects[::-1]
        replacements = dict(zip(original, objects))
        people = world["people"]
        reverse = dict(zip(people, reversed(people)))
        for doc in docs[4*group:4*group+4]:
            replaced = ITEM.sub(lambda m: replacements[m[0]], doc)
            result.extend((replaced, PERSON.sub(lambda m: reverse[m[0]], replaced)))
    return result


def batch_indices(step, seed):
    epoch, offset = divmod(step, 18)
    order = list(range(18))
    random.Random(seed + epoch).shuffle(order)
    start = 8 * order[offset]
    return list(range(start, start + 8))
