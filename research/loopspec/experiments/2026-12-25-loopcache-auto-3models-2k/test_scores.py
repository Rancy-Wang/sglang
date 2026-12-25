import unittest

from score_first import scores


class TestScores(unittest.TestCase):
    def test_gaps(self):
        event = {"first": 1, "ar": [3], "observed": [7]}
        top = {"winner": 3, "ids": [3, 7], "values": [12.0, 11.9375]}
        replay = {"output_ids": [1, 3], "steps": [{}, top]}
        gap = scores(event, [1, 3], replay)
        self.assertEqual(gap["status"], "scored")
        self.assertEqual(gap["gap_bf16_ulp"], 1)
        top["values"][1] = 12.0
        self.assertEqual(scores(event, [1, 3], replay)["status"], "tie")
        event["observed"] = [9]
        self.assertEqual(scores(event, [1, 3], replay)["status"], "outside_top8")

    def test_missing_or_different(self):
        event = {"first": 1, "ar": [3], "observed": [7]}
        replay = {"output_ids": [1, 2], "steps": [{}, {"winner": 2}]}
        for ids, status in (
            ([2, 3], "prefix_not_reproduced"),
            ([1, 3], "ar_not_reproduced"),
        ):
            result = scores(event, ids, replay)
            self.assertEqual(result["status"], status)
            self.assertNotIn("gap", result)
        event["observed"] = []
        self.assertEqual(scores(event, [1, 3], {})["status"], "length_only")


if __name__ == "__main__":
    unittest.main()
