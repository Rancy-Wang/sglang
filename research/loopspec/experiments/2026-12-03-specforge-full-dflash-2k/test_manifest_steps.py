"""CPU contracts for the final-evaluation training-step gate."""
import unittest

from manifest_steps import completed_training_step


class ManifestStepTests(unittest.TestCase):
    def test_current_and_historical_exports(self):
        for manifest, fields in [
            ({'global_step': 10000}, ['global_step']),
            ({'metadata': {'global_step': 10000}}, ['metadata.global_step']),
            ({'global_step': 251046}, ['global_step']),
            ({'global_step': 10000, 'metadata': {'global_step': 10000}},
             ['global_step', 'metadata.global_step']),
        ]:
            with self.subTest(manifest=manifest):
                step, actual_fields = completed_training_step(manifest)
                self.assertGreaterEqual(step, 10000)
                self.assertEqual(actual_fields, fields)

    def test_invalid_or_incomplete_exports_are_rejected(self):
        invalid = [None, [], {}, {'metadata': None},
                   {'global_step': 10000, 'metadata': {'global_step': 9999}}]
        for value in [None, True, False, '10000', 10000.0, -1, 0, 9999]:
            invalid += [{'global_step': value}, {'metadata': {'global_step': value}}]
        for manifest in invalid:
            with self.subTest(manifest=manifest), self.assertRaises(ValueError):
                completed_training_step(manifest)


if __name__ == '__main__':
    unittest.main()
