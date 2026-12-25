import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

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

    def test_routing(self):
        from campaign3 import choose, dataset_jobs

        jobs = dataset_jobs("3models")
        card = {"host": "a13", "index": 5, "uuid": "GPU-A"}
        other = {"host": "a12", "index": 5, "uuid": "GPU-B"}
        key = choose(jobs, {}, set(), card)
        self.assertEqual(choose(jobs, {key: card}, set(), card), key)
        self.assertNotEqual(choose(jobs, {key: other}, set(), card), key)
        self.assertIsNone(choose(jobs, {key: other}, jobs.keys() - {key}, card))
        self.assertIsNone(choose(jobs, {}, set(jobs), card))

    def test_paired_reduction(self):
        from campaign3 import export, run_point
        from protocol3 import BENCH, TRACK

        job = next(
            j.copy()
            for j in matrix().values()
            if j["model"] == m.RAVEN and j["dataset"] == "AIME25"
        )
        job["segments"] = {"full": [0, 2, 1]}
        key = job["key"]
        source = [{"input_ids": [i + 7]} for i in range(2)]
        data = {"jobs": {key: job}, "runtime_sha": "test"}
        stops = set(m.STOPS[job["model"]])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            m.once(root / "manifest.json", data)
            binding = {
                **job,
                "host": "a12",
                "index": 1,
                "uuid": "GPU-test",
                "runtime_sha": "test",
                "manifest_sha256": m.sha(root / "manifest.json"),
            }
            m.once(root / "bindings" / (key + ".json"), binding)
            points = {}
            for method in ("ar", "loopcache"):
                service = root / "service" / method
                m.once(service / "preflight.json", {**binding, "revision": "test"})
                m.once(service / "command.json", [method])
                m.once(service / "options.json", {"draft_sha256": None})
                for i in (0, 1):
                    tokens = ([22] if i else []) + [min(stops)]
                    events = [[0.1, 1]] + ([[0.2, 2]] if i else [])
                    raw = {
                        "rid": str(i),
                        "sent": 0,
                        "output_ids": tokens,
                        "events": events,
                        "meta": {
                            "prompt_tokens": 1,
                            "forward_entry_time": 1.0,
                            "prefill_finished_time": 1.09,
                            "completion_tokens": len(tokens),
                            "finish_reason": {"type": "stop"},
                            "num_retractions": 0,
                        },
                    }
                    steps = i if method == "ar" else 2 * i
                    if method != "ar":
                        raw["loopcache"] = {
                            "steps": steps,
                            "graph_steps": steps,
                            "method": 1,
                            "m1_steps": steps,
                            "m2_steps": 0,
                            "m3_steps": 0,
                            "emitted": i,
                            "verified": 0,
                            "accepted": 0,
                            "peak_batch": i,
                        }
                    r = BENCH.http_metrics([raw], 1, method, (steps, 0, 0), stops)
                    r.update(
                        input_ids=[source[i]["input_ids"]],
                        input_hash=m.digest(source[i : i + 1]),
                        sampling_params=BENCH.params(False, 2048, stops),
                        num_retractions=0,
                        service=str(service),
                        position=i,
                        turn=0,
                        actual_batch=1,
                        method=method,
                        draft_sha256=None,
                        binding=binding,
                        segment="full",
                    )
                    BENCH.validate(r, r["input_ids"], stops, 2048)
                    m.once(
                        root
                        / "jobs"
                        / key
                        / "full"
                        / method
                        / "raw"
                        / TRACK.name(i, 0),
                        r,
                    )
                point = run_point(root, binding, source, "full", method)
                name = f"{key}.full.{method}"
                path = root / "points" / (name + ".json")
                m.once(path, point)
                points[name] = m.sha(path)
            self.assertEqual(
                (
                    point["gamma_per_tick"],
                    point["depth_equivalent_gamma"],
                    point["prefill_only"],
                ),
                (0.5, 16, 1),
            )
            m.once(
                root / "settled" / (key + ".json"),
                {"binding": binding, "points": points},
            )
            self.assertEqual(export(root, data)["settled"], 1)
            point["uuid"] = "GPU-not-paired"
            m.save(path, point)
            with self.assertRaises(ValueError):
                export(root, data)

    def test_history_budget(self):
        self.assertEqual(m.budget(m.HUG, "MT-Bench", 1, 3000), 1080)
        self.assertEqual(m.budget(m.HUG, "MT-Bench", 1, 4095), 1)
        self.assertEqual(m.budget(m.RAVEN, "MT-Bench", 1, 3000), 2048)


if __name__ == "__main__":
    unittest.main()
