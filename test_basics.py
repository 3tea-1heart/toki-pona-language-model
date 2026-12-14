import unittest
import re
import torch
from model import Model
from tokenizer import encode, decode, warnings, TO_ID, ENTITY_BASE
from worlds import worlds
from train import example, loss, prediction_targets
from tokenizer import person_names
from transfer_pairs import pairs, lessons, question_lessons


class Basics(unittest.TestCase):
    def test_pointer_preserves_non_item_mass_and_sums_duplicates(self):
        from train import pointer_logits
        values = torch.tensor([0.1, 0.3, 0.6])
        context = torch.tensor([2, 1, 1, 0])
        scores = torch.tensor([0.1, 0.2, 0.3, 0.4]).log()
        items = torch.tensor([1, 2])
        copied = pointer_logits(values.log(), context, scores, items)
        # Item mass .9, copy weights .5 and .1, remaining .4 follows prior.
        self.assertTrue(torch.allclose(copied.softmax(-1), torch.tensor([0.1, 0.57, 0.33])))
        untouched = pointer_logits(values.log(), torch.zeros_like(context), scores, items)
        self.assertTrue(torch.allclose(untouched, values.log()))

    def test_internal_questions_are_held_out(self):
        from role_probe import INTERNAL
        from dialogue import pair_curriculum
        self.assertEqual(INTERNAL, ("mi wile e ijo seme?", "jan pona mi li wile e ijo seme?"))
        for doc in pair_curriculum("guided"):
            self.assertNotIn("ijo", doc.split())

    def test_guidance_is_training_only_and_causal(self):
        from dialogue import pair_curriculum
        from train import copy_links
        from torch.nn.utils.rnn import pad_sequence
        torch.set_num_threads(2)
        rows = pair_curriculum("guided")
        self.assertEqual(rows, pair_curriculum("varied"))
        batch = [example(row) for row in rows[:8]]
        links = copy_links(batch)
        self.assertEqual([r for r,_,_ in links], list(range(2,8)))
        for r, query, key in links:
            self.assertLess(key, query)
            self.assertEqual(batch[r][query+1], batch[r][key])
        with self.assertRaises(ValueError):
            copy_links([example("mi wile e kala. jan pona mi li wile e kala.\npona.\nmi wile e seme?\nsina wile e kala.")])
        net = Model().eval()
        ids = pad_sequence(batch, batch_first=True)[:, :-1]
        indices = torch.tensor(links)
        logits, scores = net(ids, indices[:, :2])
        self.assertTrue(torch.equal(logits, net(ids)))
        for s, (_, query, _) in zip(scores, links):
            self.assertTrue(torch.isfinite(s[:query+1]).all())
            self.assertTrue(torch.isneginf(s[query+1:]).all())
        guided = loss(net, batch, "cpu", objective="qa-answer", links=links)
        plain = loss(net, batch, "cpu", objective="qa-answer")
        extra = torch.nn.functional.cross_entropy(scores, indices[:, 2], reduction="sum")
        self.assertTrue(torch.allclose(guided, plain + extra/78))
        extra.backward()
        self.assertGreater(net.blocks[-2].qkv.weight.grad.abs().sum().item(), 0)
        self.assertIsNone(net.blocks[-1].qkv.weight.grad)

    def test_varied_training_matches_control(self):
        from collections import Counter, defaultdict
        from dialogue import QUESTION_PREFIXES, STATEMENT_PREFIXES, pair_curriculum
        from role_probe import LEGACY, TRANSFER, UNSEEN
        from tokenizer import PAD
        direct = pair_curriculum("direct")
        varied = pair_curriculum("varied")
        self.assertEqual(len(direct), len(varied))
        self.assertEqual(varied, pair_curriculum("varied"))
        held = {p for prefixes in (*LEGACY.values(), *UNSEEN.values(), *TRANSFER.values()) for p in prefixes if p}
        confirmations, questions = defaultdict(Counter), defaultdict(Counter)
        counts = Counter()
        targets = 0
        for i, (base, new) in enumerate(zip(direct, varied)):
            before, after = base.splitlines(), new.splitlines()
            self.assertEqual(len(after), len(before))
            self.assertTrue(after[0].endswith(before[0]))
            self.assertEqual(after[-1], before[-1])
            self.assertFalse(any(p in new for p in held))
            statement = after[0][:-len(before[0])]
            counts[statement] += 1
            if len(after) == 2:
                confirmations[before[0]][statement] += 1
            else:
                self.assertEqual(after[1], before[1])
                self.assertTrue(after[2].endswith(before[2]))
                question = after[2][:-len(before[2])]
                questions[before[0], before[2]][question] += 1
                if i % 2:
                    self.assertEqual(paired, (after[0], question))
                else:
                    paired = (after[0], question)
            ids = example(new)
            self.assertLessEqual(len(ids)-1, 128)
            output = prediction_targets(ids[None], "qa-answer")
            targets += int((output != PAD).sum())
        self.assertEqual(targets, 69888)
        self.assertEqual(counts, {s:1792 for s in STATEMENT_PREFIXES})
        self.assertEqual(len(confirmations), 448)
        self.assertEqual(len(questions), 896)
        for group in confirmations.values():
            self.assertEqual(group, Counter(STATEMENT_PREFIXES))
        for group in questions.values():
            self.assertEqual(group, Counter(QUESTION_PREFIXES))

    def test_wording_probes_use_identical_stories(self):
        from dialogue import ACK
        from role_probe import LEGACY, TRANSFER, UNSEEN, evaluate_roles
        def dummy(lines):
            return dict(text=ACK, tokens=2, stop="eos")
        def base_rows(key, prefixes):
            result = evaluate_roles(dummy, "varied", key)
            rows = []
            for row in result["stories"]:
                self.assertTrue(row["fact"].startswith(prefixes[0]))
                for question in row["questions"]:
                    self.assertTrue(question["question"].startswith(prefixes[1]))
                    rows.append((row["fact"][len(prefixes[0]):], question["question"][len(prefixes[1]):],
                                 question["gold"]))
            return rows
        original = base_rows("original", ("", ""))
        self.assertEqual(len(set(original)), 64)
        for key, prefixes in {**UNSEEN, **TRANSFER}.items():
            self.assertEqual(base_rows(key, prefixes), original)
        for key, prefixes in LEGACY.items():
            legacy = base_rows(key, prefixes)
            self.assertEqual(len(legacy), 16)
            self.assertTrue(set(legacy) < set(original))

    def test_free_quote_scoring(self):
        from role_probe import score_answer
        fact = "mi wile e kili. jan pona mi li wile e kala."
        def check(quote, stop="eos"):
            answer = f'sina toki e ni: "{quote}" sina wile e kili.'
            return score_answer({"text":answer, "stop":stop}, 0, "kili", fact, True)
        other = check("jan pona mi li wile e kala.")
        self.assertTrue(other["from_history"] and other["correct"])
        self.assertFalse(other["relevant"])
        self.assertFalse(check("mi wile e pan.")["from_history"])
        self.assertTrue(check("mi wile e kili.")["relevant"])
        self.assertFalse(check("mi wile e kili.", "length")["correct"])

    def test_recall_scorer_does_not_accept_lists_or_loops(self):
        from recall_probe import score
        self.assertFalse(score({"text":"kili kala", "stop":"eos"}, "kili")["item_correct"])
        self.assertFalse(score({"text":"sina wile e kili.", "stop":"loop"}, "kili")["correct"])

    def test_matched_two_speaker_training(self):
        from collections import Counter
        from dialogue import HELD, ITEMS, pair_curriculum
        direct, quoted = pair_curriculum("direct"), pair_curriculum("quote")
        self.assertEqual(len(direct), len(quoted))
        self.assertEqual(len(direct), 896*8)
        counts = Counter()
        for plain, expanded in zip(direct, quoted):
            history, answer = plain.rsplit("\n", 1)
            context, long_answer = expanded.rsplit("\n", 1)
            self.assertEqual(history, context)
            parts = history.splitlines()
            facts = parts[0].split(". ")
            items = [fact.rstrip(".").split()[-1] for fact in facts]
            self.assertNotIn(tuple(items), HELD)
            self.assertNotIn(tuple(reversed(items)), HELD)
            if len(parts) == 1:
                self.assertEqual(plain, expanded)
                continue
            person = "mi " if parts[-1].startswith("mi ") else "jan pona mi "
            fact = next(f for f in facts if f.startswith(person)).rstrip(".")+"."
            self.assertEqual(long_answer, f'sina toki e ni: "{fact}" {answer}')
            self.assertEqual(fact.split()[-1], answer.split()[-1])
            counts[answer.split()[-1][:-1]] += 1
        self.assertEqual(counts, {item:336 for item in ITEMS})
        self.assertLessEqual(max(len(encode(doc))+1 for doc in set(quoted)), 128)

    def test_recall_schedule(self):
        from collections import Counter
        from dialogue import ITEMS, recall_curriculum
        docs = recall_curriculum()
        self.assertEqual(len(docs), 3200)
        counts = Counter(docs)
        self.assertEqual(len(counts), 64)
        for item in ITEMS:
            self.assertEqual(len(encode(item)), 1)
            for prefix in ("", "tenpo ni la "):
                ack = f"{prefix}mi wile e {item}.\npona."
                self.assertEqual(counts[ack], 25)
                self.assertEqual(counts[ack+f"\nmi wile e seme?\nsina wile e {item}."], 75)
        for i in range(0, len(docs), 8):
            self.assertEqual([x.count("\n") for x in docs[i:i+8]], [1]*2+[3]*6)

    def test_item_weight_ignores_history_and_padding(self):
        from train import answer_weights
        from tokenizer import PAD
        from torch.nn.utils.rnn import pad_sequence
        torch.set_num_threads(2)
        net = Model().eval()
        rows = [example("mi wile e kili.\npona.\nmi wile e seme?\nsina wile e kili."),
                example("mi wile e kala.\npona.")]
        seq = pad_sequence(rows, batch_first=True, padding_value=PAD)
        targets = prediction_targets(seq, "qa-answer")
        mask = targets != PAD
        self.assertEqual(int((targets == TO_ID["kili"]).sum()), 1)
        self.assertFalse((targets == TO_ID["kala"]).any())
        with torch.no_grad():
            nll = -net(seq[:,:-1]).log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            expected = (nll[mask].sum()+7*nll[targets == TO_ID["kili"]].sum()) / (mask.sum()+7)
            actual = loss(net, rows, "cpu", objective="qa-answer", weights=answer_weights(8, "cpu"))
            self.assertTrue(torch.allclose(actual, expected, atol=1e-5))

    def test_dialogue_final_turn_and_holdout(self):
        from dialogue import curriculum, HELD, QUESTIONS, scene
        from tokenizer import EOS, PAD
        docs = curriculum()
        self.assertEqual(len(docs), 3200)
        for a,b in HELD:
            for kind in ("forward","reverse","change"):
                for x,y in ((a,b),(b,a)):
                    self.assertFalse(any(doc.startswith(scene(x,y,kind)+"\n") for doc in docs))
        doc = next(d for d in docs if QUESTIONS[0] in d)
        targets = prediction_targets(example(doc)[None], "qa-answer")
        self.assertEqual(targets[targets != PAD].tolist(), encode(doc.splitlines()[-1])+[EOS])

    def test_graph_curriculum(self):
        from collections import Counter
        from graph_lessons import MODES, batch_indices, edges, graph_lessons
        from tokenizer import person_names
        arms = [graph_lessons(mode) for mode in MODES]
        tokens = []
        for mode, docs in zip(MODES, arms):
            self.assertEqual(len(docs), 144)
            counts = Counter()
            actual = set()
            for i in range(0, 144, 8):
                answers = Counter()
                for doc in docs[i:i+8]:
                    prompt, gold = doc.rsplit("\n", 1)
                    facts = re.findall(r"li pana e (\w+) tawa jan (\w+)\.", prompt)
                    query = re.search(r"seme li jo e (\w+)\?$", prompt)[1]
                    self.assertEqual(gold, f"jan {dict(facts)[query]}.")
                    answers[person_names(prompt).index(gold[4:-1])] += 1
                    counts.update([word for word,_ in facts]+[query])
                    actual.add(frozenset(word for word,_ in facts))
                    self.assertLessEqual(len(example(doc)) - 1, 128)
                self.assertEqual(answers, {0:4, 1:4})
            self.assertEqual(actual, {frozenset(p) for p in edges(mode)})
            self.assertEqual(len(actual), 9)
            self.assertTrue(actual.isdisjoint(map(frozenset, (("len","poki"),("ilo","kiwen")))))
            self.assertEqual(set(counts.values()), {72})
            tokens.append(counts)
        self.assertEqual(tokens[0], tokens[1])
        for left,right in zip(*arms):
            self.assertEqual(re.sub(r"(?<=e )\w+", "_", left), re.sub(r"(?<=e )\w+", "_", right))
            self.assertEqual(len(example(left,"bound")), len(example(right,"bound")))
        for seed in (41,42,43):
            self.assertEqual(sorted(i for s in range(18) for i in batch_indices(s,seed)),list(range(144)))

    def test_answer_targets(self):
        from tokenizer import EOS, PAD
        from torch.nn.utils.rnn import pad_sequence
        seq = pad_sequence([example("jan Meli li toki.\njan Meli.", "bound"), example("toki!")],
                           batch_first=True, padding_value=PAD)
        targets = prediction_targets(seq, "qa-answer")
        self.assertEqual(targets[0][targets[0] != PAD].tolist(), encode("jan Meli.", ["Meli"])+[EOS])
        self.assertEqual(targets[1][targets[1] != PAD].tolist(), encode("toki!")+[EOS])

    def test_complete_answer_logp(self):
        from answer_margins import scores
        from tokenizer import BOS, EOS
        net = Model().eval()
        prompt = "jan Meli en jan Telo li lon.\n"
        table = person_names(prompt)
        actual = scores(net, prompt, False)
        with torch.no_grad():
            for i, name in enumerate(table):
                prefix = [BOS]+encode(prompt, table)
                expected = 0.
                for token in encode(f"jan {name}.", table)+[EOS]:
                    expected += net(torch.tensor([prefix]))[0,-1].log_softmax(-1)[token].item()
                    prefix.append(token)
                self.assertAlmostEqual(expected, actual[i], places=4)

    def test_roundtrip(self):
        for text in ["", "jan Niko li jo e 10.\r\n", "# nimi\n\n- **kala**", "a akesi kalama",
                     "🌱 東京 Ālice 𝟜", "a\u0301", "jan ABC-12", "<eos>", "unlisted", "jan jan"]:
            self.assertEqual(decode(encode(text)), text)
        for word, i in TO_ID.items():
            self.assertEqual(encode(word), [i])
        with self.assertRaises(TypeError):
            encode(None)
        with self.assertRaises(UnicodeDecodeError):
            decode([32+255])

    def test_entity(self):
        self.assertEqual(encode("jan Seli", ["Seli"]), encode("jan Pona", ["Pona"]))
        self.assertEqual(decode(encode("jan Pona", ["Pona"]), ["Pona"]), "jan Pona")
        with self.assertRaises(ValueError):
            decode([ENTITY_BASE])

    def test_grammar(self):
        self.assertTrue(warnings("mi li toki."))
        for s in ["mi mute li toki.", "mi toki.", "jan li toki."]:
            self.assertFalse(warnings(s))
        self.assertFalse(warnings("sina li", "creative"))
        self.assertTrue(warnings("jan li jo e", "strict"))

    def test_prompt_only_slots(self):
        prompt = "jan Niko li lukin e jan Alo. jan Niko li toki."
        self.assertEqual(person_names(prompt), ["Alo", "Niko"])
        ids = example(prompt+"\njan Sama.", "bound").tolist()
        self.assertIn(ENTITY_BASE+1, ids)
        self.assertNotIn(ENTITY_BASE+2, ids)
        self.assertEqual(decode(ids, person_names(prompt)), prompt+"\njan Sama.")

    def test_padding_preserves_loss(self):
        torch.set_num_threads(2)
        net = Model().eval()
        rows = [example("toki!"), example("mi moku.")]
        with torch.no_grad():
            self.assertTrue(torch.allclose(loss(net, rows, "cpu"), loss(net, rows, "cpu", True), atol=1e-5))

    def test_future_mask(self):
        torch.set_num_threads(2)
        net = Model().eval()
        with torch.no_grad():
            a = net(torch.tensor([[1, 100, 104]]))
            b = net(torch.tensor([[1, 100, 105]]))
        self.assertTrue(torch.allclose(a[:, :2], b[:, :2], atol=1e-6))

    def test_worlds(self):
        rows = list(worlds(["A","B"], ["ilo","len"], swap=True))
        self.assertEqual(len(rows), 8)
        self.assertEqual(rows[0]["answer"], "jan B.")

    def test_balanced_transfer_text_and_labels(self):
        groups = list(pairs(["Meli", "Telo"], ["len", "poki"]))
        self.assertEqual(len(groups), 32)
        prompts = set()
        for left, right in groups:
            self.assertNotEqual(left["answer"], right["answer"])
            parts = [r["prompt"].split(". ") for r in (left, right)]
            self.assertEqual([i for i,(a,b) in enumerate(zip(*parts)) if a != b], [1+left["query"]])
            for row in (left,right):
                transfers = re.findall(r"jan (\w+) li pana e (\w+) tawa jan (\w+)\.", row["prompt"])
                self.assertEqual(len(transfers), 2)
                holders = {obj:to for _,obj,to in transfers}
                asked = re.search(r"jo e (\w+)\?\n$", row["prompt"])[1]
                self.assertEqual(row["answer"], "jan "+holders[asked]+".")
                prompts.add(row["prompt"])
        self.assertEqual(len(prompts), 64)
        self.assertEqual(len(set(lessons())), 36)
        for doc in lessons():
            self.assertIn("ilo", re.findall(r"li pana e (\w+)", doc))
            self.assertLessEqual(len(example(doc))-1, 128)

    def test_same_story_two_questions(self):
        docs = question_lessons()
        self.assertEqual(docs[::2], lessons())
        for original, other in zip(docs[::2], docs[1::2]):
            first, q1 = original.rsplit("jan seme", 1)
            second, q2 = other.rsplit("jan seme", 1)
            self.assertEqual(first, second)
            self.assertNotEqual(q1.split("?")[0], q2.split("?")[0])
            owners = {item:who for item,who in re.findall(r"li pana e (\w+) tawa jan (\w+)\.", first)}
            for question in (q1, q2):
                item, name = re.fullmatch(r" li jo e (\w+)\?\njan (\w+)\.", question).groups()
                self.assertEqual(owners[item], name)

    def test_crossed_items_preserve_training_budget_and_stories(self):
        from transfer_pairs import crossed_item_lessons
        baseline, crossed = question_lessons(), crossed_item_lessons()
        self.assertEqual(len(crossed), 72)
        self.assertEqual(len(set(baseline)), len(set(crossed)))
        self.assertEqual(sum("kiwen" in doc for doc in crossed), 36)
        for original, variant in zip(baseline, crossed):
            self.assertEqual(variant.replace("kiwen", "ilo"), original)
            self.assertEqual(len(example(original, "bound")), len(example(variant, "bound")))
            items = re.findall(r"li pana e (\w+)", variant)
            self.assertEqual(len(set(items) & {"ilo", "kiwen"}), 1)
            self.assertEqual(len(set(items) & {"len", "poki"}), 1)
        for start in range(0, len(crossed), 4):
            self.assertEqual(len({"kiwen" in doc for doc in crossed[start:start+4]}), 1)


if __name__ == "__main__":
    unittest.main()
