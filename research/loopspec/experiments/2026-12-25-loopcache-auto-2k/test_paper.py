"""Offline acceptance tests. These never open an SSH session or load a model."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import control_auto as control
import paper

m = paper.m
CARD = {"host": "a10", "index": 1, "uuid": "GPU-test1"}


class PairTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "loopcache-auto-rev"
        self.jobs = paper.matrix()
        self.case = "ouro26-greedy-MATH-500-b8"
        proof = self.root / "admission.json"
        m.once(proof, {"runtime_sha": "rev"})
        m.once(
            self.root / "manifest.json",
            {
                "jobs": self.jobs,
                "runtime_sha": "rev",
                "parent_manifest_sha256": paper.d.BASE_HASH,
                "max_new_tokens": 2048,
                "gate_sha256": m.sha(proof),
                "methods": list(paper.METHODS),
                "loopcache_method": "auto",
            },
        )
        mock = patch.object(
            paper, "path_for", lambda sha: self.root.parent / ("loopcache-auto-" + sha)
        )
        mock.start()
        self.addCleanup(mock.stop)

    def test_allowlist(self):
        self.assertEqual(len(self.jobs), 28)
        self.assertEqual(
            {j["dataset"] for j in self.jobs.values()}, set(paper.DATASETS)
        )
        self.assertEqual({j["mode"] for j in self.jobs.values()}, {"greedy"})
        self.assertEqual(sum("tail" in j["segments"] for j in self.jobs.values()), 8)
        self.assertEqual(
            {
                j["segments"]["tail"][2]
                for j in self.jobs.values()
                if "tail" in j["segments"]
            },
            {4},
        )
        allowed = dict(CARD, host="a12")
        banned = {"retired": {"dataset": "BBH"}}
        self.assertIsNone(control.choose(banned, {"retired": allowed}, set(), allowed))
        self.assertIsNone(control.choose(banned, {}, set(), allowed))
        for host in ("a10", "a11", "a12", "a13"):
            for i in range(8):
                card = dict(CARD, host=host, index=i)
                ok = host == "a12" or (host == "a13" and i > 0)
                self.assertEqual(
                    control.choose(self.jobs, {}, set(), card) is not None, ok
                )
                if not ok:
                    with (
                        patch.object(control, "HOST", host),
                        patch.object(m.devices, "inventory") as query,
                    ):
                        self.assertIsNone(control.observe(i))
                        with self.assertRaises(ValueError):
                            control.worker(self.root, i, card["uuid"])
                        query.assert_not_called()
        self.assertIsNone(
            control.choose(self.jobs, {}, set(), dict(allowed, uuid=m.RESERVED_UUID))
        )
        only = {self.case: self.jobs[self.case]}
        claimed = {self.case: allowed}
        self.assertIsNone(
            control.choose(only, claimed, set(), dict(allowed, uuid="GPU-different"))
        )
        self.assertEqual(control.choose(only, claimed, set(), allowed), self.case)
        self.assertIsNone(control.choose(only, claimed, {self.case}, allowed))
        self.assertIsNone(control.choose(only, {self.case: CARD}, set(), CARD))

    def test_gate_and_binding_hash(self):
        job = paper.binding(self.root, self.jobs[self.case], CARD)
        dst = self.root / "bindings" / (self.case + ".json")
        self.assertTrue(m.claim(dst, job))
        self.assertFalse(m.claim(dst, dict(job, index=3)))
        self.assertEqual(control.bindings(self.root, self.jobs)[self.case], job)
        m.save(self.root / "admission.json", {"runtime_sha": "other"})
        with self.assertRaises(ValueError):
            paper.manifest(self.root)
        m.save(dst, dict(job, runtime_sha="other"))
        with self.assertRaises(ValueError):
            control.bindings(self.root, self.jobs)

    def test_refuse_unsafe_or_wrong_service(self):
        paths = [
            self.root / "server" / "preflight.json",
            self.root / "server" / "exit.json",
            self.root / "complete.json",
        ]
        m.once(paths[0], dict(CARD, revision="rev"))
        m.once(paths[1], {"rc": 0, "contested": None})
        m.once(paths[2], dict(CARD, sha="rev"))
        self.assertEqual(paper.certify.trial(self.root, "rev"), ("a10", 1, "GPU-test1"))
        with self.assertRaises(ValueError):
            paper.certify.trial(self.root, "stale")
        m.save(paths[1], {"rc": 0, "contested": {"pid": 42}})
        with self.assertRaises(ValueError):
            paper.certify.trial(self.root, "rev")

    def test_speed_retry_requires_complete_comparators(self):
        gate = paper.certify
        original = self.root / "r4-speed26"
        retry = self.root / "r4-speed26-retry"

        def done(folder, name):
            m.once(folder / "ouro26" / name / "complete.json", {"done": True})

        with patch.object(gate, "LOG", self.root):
            done(original, "opt-1")
            done(self.root / "r3-speed26", "official")
            done(retry, "opt-3")
            with self.assertRaises(ValueError):
                gate.speed_pair("r4", "26", m.O26)
            done(retry, "opt-1")
            with self.assertRaises(ValueError):
                gate.speed_pair("r4", "26", m.O26)
            done(retry, "official")
            self.assertEqual(gate.speed_pair("r4", "26", m.O26), (retry, retry))
            done(original, "opt-3")
            with self.assertRaises(ValueError):
                gate.speed_pair("r4", "26", m.O26)

    def test_tick_split(self):
        tally = {
            "method": "loopcache",
            "active_row_cycles": 8,
            "accepted_draft_tokens": 2,
            "verified_draft_tokens": 3,
            "requests": 1,
            "decode_tokens": 4,
            "actual_batch": 1,
        }
        stats = {
            "method": "3",
            "steps": 8,
            "m1_steps": 4,
            "m3_steps": 4,
            "graph_steps": 8,
            "accepted": 2,
            "verified": 3,
            "emitted": 4,
            "peak_batch": 1,
        }
        records = [{"raw": [{"output_ids": [2] * 5, "loopcache": stats}]}]
        result = paper.annotate(tally, records)
        self.assertEqual(
            (
                result["loopcache_method"],
                result["promoted_requests"],
                result["gamma_per_tick"],
                result["depth_equivalent_gamma"],
            ),
            ("1+3", 1, 0.5, 2),
        )
        for key in ("graph_steps", "m1_steps", "emitted", "verified"):
            stats[key] -= 1
            with self.assertRaises(ValueError):
                paper.annotate(tally, records)
            stats[key] += 1

    def test_seal_then_reject_corrupt_point(self):
        self.assertEqual(control.export(self.root)["units"], 28)
        job = paper.binding(self.root, self.jobs[self.case], CARD)
        m.once(self.root / "bindings" / (self.case + ".json"), job)
        stamps = {}
        for seg, (_, _, b) in job["segments"].items():
            for alg in paper.METHODS:
                name = f"{self.case}.{seg}.{alg}"
                f = self.root / "points" / (name + ".json")
                x = {k: v for k, v in job.items() if k != "segments"}
                x.update(
                    segment=seg,
                    actual_batch=b,
                    method=alg,
                    status="complete",
                    num_retractions=0,
                    input_hash=seg,
                    whole_decode_tok_s=2.0,
                    ar_whole_decode_tok_s=2.0,
                    same_gpu_speedup=1.0,
                    first_diffs=0,
                    stop_diffs=0,
                    steps=8,
                    graph_steps=8,
                    m1_steps=0,
                    m3_steps=8,
                    loopcache_method="3",
                    gamma_per_tick=0.5,
                    depth_equivalent_gamma=2.0,
                )
                m.once(f, x)
                stamps[name] = m.sha(f)
        m.once(
            self.root / "settled" / (self.case + ".json"),
            {"binding": job, "points": stamps},
        )
        status = control.export(self.root)
        self.assertEqual(
            (status["settled"], status["paired_segments"], status["bad"]), (1, 2, 0)
        )
        with (self.root / "main-summary.csv").open() as fd:
            self.assertEqual(len(list(csv.DictReader(fd))), 4)
        m.save(f, dict(x, uuid="GPU-other"))
        with self.assertRaises(ValueError):
            control.export(self.root)
        m.save(f, dict(x, input_hash="cross"))
        with self.assertRaises(ValueError):
            control.export(self.root)


if __name__ == "__main__":
    unittest.main()
