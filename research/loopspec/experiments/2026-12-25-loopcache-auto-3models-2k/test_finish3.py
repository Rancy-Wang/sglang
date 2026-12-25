import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import finish3 as f
from campaign3 import export
from protocol3 import m, matrix


def fixture():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        m.once(root / "gates.json", {})
        manifest = {
            "runtime_sha": f.REV,
            "jobs": matrix(),
            "gates_sha256": m.sha(root / "gates.json"),
        }
        m.once(root / "manifest.json", manifest)
        for k, j in manifest["jobs"].items():
            card = {
                **j,
                "host": "a12",
                "index": 3,
                "uuid": "GPU-fake",
                "runtime_sha": f.REV,
                "manifest_sha256": m.sha(root / "manifest.json"),
            }
            m.once(root / "bindings" / f"{k}.json", card)
            stamps = {}
            for seg, (lo, hi, b) in j["segments"].items():
                req = (hi - lo) * (2 if j["dataset"] == "MT-Bench" else 1)
                for method in f.METHODS:
                    x = {
                        field: value
                        for field, value in card.items()
                        if field != "segments"
                    }
                    x.update(
                        method=method, segment=seg, start=lo, end=hi, actual_batch=b
                    )
                    if b == 16 and j["model"] == m.HUG:
                        x["status"] = "capacity" if method == "ar" else "blocked_ar"
                    else:
                        x.update(
                            status="complete",
                            requests=req,
                            max_new_tokens=2048,
                            clock="http-stream",
                            num_retractions=0,
                            decode_tokens=req,
                            output_tokens=2 * req,
                            whole_decode_tokens=req,
                            whole_decode_tok_s=req / 2,
                            e2e_s=3,
                            decode_s=2,
                            first_diffs=0,
                            stop_diffs=0,
                            raw_hash="a" * 64,
                            input_hash="b" * 64,
                            ar_whole_decode_tok_s=req / 2,
                            same_gpu_speedup=1,
                        )
                        if method == "loopcache":
                            i = 1
                            x.update(
                                steps=req,
                                graph_steps=req,
                                active_row_cycles=req,
                                m1_steps=req,
                                m2_steps=0,
                                m3_steps=0,
                                loopcache_method=str(i),
                                emitted=req,
                                accepted=0,
                                accepted_draft_tokens=0,
                                verified=0,
                                verified_draft_tokens=0,
                                gamma_per_tick=1,
                                depth_equivalent_gamma=4
                                if j["model"] == m.DORY_NAME
                                else 32,
                            )
                    name = f"{k}.{seg}.{method}"
                    path = root / "points" / (name + ".json")
                    m.once(path, x)
                    stamps[name] = m.sha(path)
            m.once(
                root / "settled" / (k + ".json"), {"binding": card, "points": stamps}
            )
        export(root, manifest)
        return {
            str(p.relative_to(root)): p.read_bytes()
            for p in root.rglob("*")
            if p.is_file()
        }


class Finish(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fixture()

    def setUp(self):
        p = patch.object(f, "MANIFEST", f.sha(self.data["manifest.json"]))
        p.start()
        self.addCleanup(p.stop)

    def test_capacity(self):
        result = f.validate(self.data)
        self.assertEqual(
            (result["capacity"], result["blocked_ar"], result["method_segments"]),
            (2, 2, 108),
        )
        self.assertEqual(result["paired_requests"], 3 * 5329 - 496 - 160)

    def test_no_incomplete_publish(self):
        status = json.loads(self.data["status.json"])
        status.update(settled=41)
        with self.assertRaisesRegex(ValueError, "not sealed"):
            f.validate({**self.data, "status.json": json.dumps(status).encode()})

    def test_tampering(self):
        name = next(
            k
            for k in self.data
            if k.startswith("points/") and k.endswith(".loopcache.json")
        )
        for k in ("manifest.json", "gates.json", "matrix-status.csv", name):
            with self.subTest(k=k), self.assertRaises(ValueError):
                f.validate({**self.data, k: self.data[k] + b" "})
        for field, value in (
            ("uuid", "GPU-B"),
            ("input_hash", "d" * 64),
            ("graph_steps", 0),
            ("loopcache_method", "2"),
            ("m2_steps", 1),
        ):
            x = json.loads(self.data[name])
            x[field] = value
            with self.assertRaises(ValueError):
                f.validate({**self.data, name: json.dumps(x).encode()})


if __name__ == "__main__":
    unittest.main()
