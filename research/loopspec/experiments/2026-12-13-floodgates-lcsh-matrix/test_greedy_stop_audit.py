import unittest

from greedy_stop_audit import first_step


class StopAuditTest(unittest.TestCase):
    def setUp(self):
        self.x = [3, 4, 6]
        self.y = [3, 2]
        step = {
            "winner": 4,
            "ids": [4, 2, 3, 1, 5, 6, 7, 8],
            "values": [16.0, 15.9375, 11, 10, 8, 6, 4, 2],
        }
        stream = {"rid": "replay", "output_ids": self.x}
        self.data = {
            "raw": [stream],
            "output_ids": [self.x],
            "ar_original": [dict(stream, steps=[{"winner": 3}, step, {"winner": 6}])],
        }

    def test_conditional_gap(self):
        self.assertEqual(
            first_step(self.data, self.x, self.y, 1)["replay_gap_ulp"], 0.5
        )
        for ar, other in (([1, 4], [1, 2]), ([3, 5], [3, 2]), ([3, 4], [3, 9])):
            self.assertNotIn("replay_gap_ulp", first_step(self.data, ar, other, 1))

    def test_invalid_position_or_trace(self):
        with self.assertRaises(ValueError):
            first_step(self.data, self.x, self.y, 0)
        self.data["ar_original"][0]["rid"] = "another"
        with self.assertRaises(ValueError):
            first_step(self.data, self.x, self.y, 1)
