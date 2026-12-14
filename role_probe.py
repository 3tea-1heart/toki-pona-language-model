"""Compare generated replies for two people, with and without a verbatim quote."""
import itertools
import re

from dialogue import ACK, HELD, QUESTIONS, evidence, pair_curriculum, reply, scene
from recall_probe import nouns


# (statement prefix, question prefix). Only the two legacy stress tests
# subsample histories. All other conditions use the same 32 crossed cases.
LEGACY = {"greeting": ("toki! ", ""), "question": ("", "tenpo ni la ")}
UNSEEN = {"listen": ("o kute e ni: ", ""), "know": ("", "sina sona ala sona? "),
          "combined": ("o kute e ni: ", "sina sona ala sona? ")}
TRANSFER = {"my_words": ("o kute e toki mi. ", ""),
            "can_tell": ("", "sina ken ala ken pana e sona? ")}
INTERNAL = tuple(q.replace("e seme?", "e ijo seme?") for q in QUESTIONS)


def score_answer(response, who, item, fact, quoted):
    text = response["text"].strip()
    match = re.fullmatch(r'sina toki e ni: "([^"]+)" (.+)', text) if quoted else None
    final = match[2] if match else text
    guess = nouns(final)
    result = dict(**response, final=final, item_correct=guess == [item],
                  correct=response["stop"] == "eos" and final == reply(who, item))
    if quoted:
        clauses = [clause.rstrip(".") + "." for clause in fact.split(". ")]
        quote = match[1] if match else None
        result.update(quote=quote, from_history=quote in clauses,
                      relevant=quote == evidence(who, item) and quote in clauses)
    return result


def evaluate_roles(say, mode, variant="original"):
    quoted = mode == "quote"
    trained = {doc.splitlines()[0] for doc in pair_curriculum(mode)}
    results = []
    statement_prefix, question_prefix = {"original": ("", ""), "internal": ("", ""),
                                         **LEGACY, **UNSEEN, **TRANSFER}[variant]
    questions_for_test = INTERNAL if variant == "internal" else tuple(question_prefix + q for q in QUESTIONS)
    no_history = [say([question]) for question in questions_for_test]
    cases = itertools.product(HELD, (False, True), ("forward", "reverse"))
    if variant in LEGACY:
        cases = ((pair, bool(i % 2), ("forward", "reverse")[(i // 2) % 2])
                 for i, pair in enumerate(HELD))
    for (a, b), reverse_items, order in cases:
        x, y = (b, a) if reverse_items else (a, b)
        fact = scene(x, y, order)
        statement = statement_prefix + fact
        assert fact not in trained and statement not in trained
        first = say([statement])
        ack = first["text"].strip()
        ack_ok = first["stop"] == "eos" and ack == ACK
        questions = []
        for who, item in enumerate((x, y)):
            question = questions_for_test[who]
            fixed = say([statement, ACK, question])
            if ack_ok:
                live = fixed
            elif first["stop"] != "eos" or not ack or len(ack.splitlines()) != 1:
                live = dict(text="", tokens=0, stop="invalid_history")
            else:
                live = say([statement, ack, question])
            questions.append(dict(
                question=question, gold=reply(who, item), item=item,
                last_noun_correct=nouns(fact)[-1] == item,
                live=score_answer(live, who, item, fact, quoted),
                fixed=score_answer(fixed, who, item, fact, quoted),
                no_history_correct=score_answer(no_history[who], who, item, fact, quoted)["correct"]))
        results.append(dict(fact=statement, order=order, first=first, ack_ok=ack_ok, questions=questions))

    flat = [q for story in results for q in story["questions"]]
    stats = dict(ack=sum(s["ack_ok"] for s in results),
                 no_history=sum(q["no_history_correct"] for q in flat),
                 last_noun=sum(q["last_noun_correct"] for q in flat))
    for condition in ("live", "fixed"):
        stats[condition] = sum(q[condition]["correct"] for q in flat)
        stats[condition+"_pairs"] = sum(all(q[condition]["correct"] for q in s["questions"])
                                        for s in results)
    stats["complete_pairs"] = sum(s["ack_ok"] and all(q["live"]["correct"] for q in s["questions"])
                                   for s in results)
    stats["live_item"] = sum(q["live"]["item_correct"] for q in flat)
    for order in ("forward", "reverse"):
        stats[order] = sum(q["live"]["correct"] for s in results if s["order"] == order
                           for q in s["questions"])
    if quoted:
        stats["quote_in_history"] = sum(q["live"]["from_history"] for q in flat)
        stats["quote_relevant"] = sum(q["live"]["relevant"] for q in flat)
        stats["quote_and_answer"] = sum(q["live"]["relevant"] and q["live"]["correct"] for q in flat)
    return dict(stats=stats, stories=results, no_history=no_history)
