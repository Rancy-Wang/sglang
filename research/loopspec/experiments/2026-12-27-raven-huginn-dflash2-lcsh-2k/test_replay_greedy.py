import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_greedy import select


class ReplayTest(unittest.TestCase):
    def test_strata_and_exclusions(self):
        def event(at):
            return {"first": at, "ar": [5], "observed": [6]}

        same = {i: event(1) for i in (3, 6, 9)}
        pure = {
            **same,
            0: event(0),
            1: event(128),
            2: event(3),
            4: event(4),
            5: event(2),
            8: event(7),
            10: event(21),
        }
        hybrid = {**same, 2: event(2), 4: event(5), 7: event(127), 12: event(8)}
        self.assertEqual(
            select(pure, hybrid),
            [
                (3, "same"),
                (6, "same"),
                (2, "different"),
                (4, "different"),
                (5, "pure_only"),
                (8, "pure_only"),
                (7, "hybrid_only"),
                (12, "hybrid_only"),
            ],
        )
        hybrid[7]["ar"] = []
        with self.assertRaises(ValueError):
            select(pure, hybrid)


if __name__ == "__main__":
    unittest.main()
