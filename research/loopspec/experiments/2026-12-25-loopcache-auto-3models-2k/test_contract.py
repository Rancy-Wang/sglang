import unittest
from collections import Counter

from gate import stats
from protocol3 import CARDS, m, matrix


class Contract(unittest.TestCase):
    def test_first_token_eos(self):
        rows = [{"rid": "r", "output_ids": [128001]}]
        text = "LoopCache rid=r method=1 steps=0 emitted=0 accepted=0 verified=0 graph_steps=0 peak_batch=0 m1_steps=0 m3_steps=0 m2_steps=0"
        self.assertEqual(stats(rows, text, "auto", 32), (0, 0, 0))
        self.assertIsNone(rows[0]["loopcache"]["gamma_per_tick"])
        with self.assertRaises(ValueError):
            stats(rows, text.replace("emitted=0", "emitted=1"), "auto", 32)

    def test_scope(self):
        jobs = list(matrix().values())
        self.assertEqual(CARDS, {"a12": range(8), "a13": range(1, 8)})
        self.assertEqual(
            Counter(j["model"] for j in jobs),
            {x: 14 for x in (m.HUG, m.RAVEN, m.DORY_NAME)},
        )
        self.assertTrue(
            all(j["mode"] == "greedy" and j["dataset"] != "BBH" for j in jobs)
        )
        tails = [j["segments"]["tail"] for j in jobs if "tail" in j["segments"]]
        self.assertEqual(len(tails), 12)
        self.assertTrue(all(n - i == b == 4 for i, n, b in tails))

    def test_history_budget(self):
        self.assertEqual(m.budget(m.HUG, "MT-Bench", 1, 3000), 1080)
        self.assertEqual(m.budget(m.HUG, "MT-Bench", 1, 4095), 1)
        self.assertEqual(m.budget(m.RAVEN, "MT-Bench", 1, 3000), 2048)


if __name__ == "__main__":
    unittest.main()
