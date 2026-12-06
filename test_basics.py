import unittest
import re
import torch
from model import Model
from tokenizer import encode, decode, warnings, TO_ID, ENTITY_BASE
from worlds import worlds
from train import example, loss
from tokenizer import person_names
from transfer_pairs import pairs, lessons


class Basics(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
