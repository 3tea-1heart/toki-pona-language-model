"""Paired procedural worlds for transfer-v2. No external corpora are read."""
import itertools
import random


def pairs(names, objects):
    """For each pair, reverse just the queried transfer; keep all other words fixed."""
    for index, (people, items, query, other_direction, speaker) in enumerate(itertools.product(
            itertools.permutations(names, 2), itertools.permutations(objects, 2),
            range(2), range(2), range(2))):
        pair = []
        for direction in (0, 1):
            events = []
            for i, obj in enumerate(items):
                sender = direction if i == query else other_direction
                events.append((people[sender], obj, people[1-sender]))
            # Each sender initially owns the distinct object they transfer.
            owners = {item: giver for giver, item, _ in events}
            parts = [f"jan {people[0]} en jan {people[1]} li lon."]
            for giver, item, recipient in events:
                assert owners[item] == giver
                owners[item] = recipient
                parts.append(f"jan {giver} li pana e {item} tawa jan {recipient}.")
            parts.append(f"jan {people[speaker]} li toki.")
            asked = items[query]
            parts.append(f"jan seme li jo e {asked}?")
            pair.append(dict(pair=index, direction=direction, people=people, events=events,
                             query=query, speaker=people[speaker], item=asked,
                             prompt=" ".join(parts)+"\n", answer=f"jan {owners[asked]}."))
        yield pair


def lessons():
    groups = []
    for other in ("len", "poki"):
        groups.extend(pairs(["Seli", "Pona", "Kili"], ["ilo", other]))
    chosen = random.Random(731).sample(groups, 18)
    return [r["prompt"]+r["answer"] for group in chosen for r in group]
