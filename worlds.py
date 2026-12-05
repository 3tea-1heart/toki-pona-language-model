"""Two named people and two objects. Answers follow from the last transfer."""
import itertools


def worlds(names, items, swap=False):
    for (a, b), (first, second) in itertools.product(itertools.permutations(names, 2),
                                                       itertools.permutations(items, 2)):
        facts = {first: a, second: b}
        text = f"jan {a} li jo e {first}. jan {b} li jo e {second}."
        if swap:
            text += f" jan {a} li pana e {first} tawa jan {b}."
            facts[first] = b
        for item in (first, second):
            yield {"prompt": text + f" jan seme li jo e {item}?\n", "answer": "jan " + facts[item] + ".",
                   "choices": sorted(["jan " + a + ".", "jan " + b + "."]), "item": item}
