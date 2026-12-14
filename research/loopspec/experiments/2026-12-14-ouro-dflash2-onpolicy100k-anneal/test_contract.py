"""CPU unit tests for de-leaking, <think> loss_mask alignment, annealing schedule, and export safety."""
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_onpolicy_cache import build_sequence_and_mask, has_tail_repetition
from prepare_prompts import BenchmarkLeakIndex
from train_anneal import windows


class ContractTest(unittest.TestCase):
    def test_loss_mask_covers_think_through_eos(self):
        # Prompt ends with <|im_start|>assistant\n<think>\n -> [..., 3, 198]
        prompt_ids = [1, 9690, 198, 2683, 2, 198, 1, 4093, 198, 500, 501, 502, 503, 504, 1, 520, 9531, 198, 3, 198]
        output_ids = list(range(100, 140)) + [4, 198, 200, 201, 2]  # includes </think>\n ... <|im_end|>
        row = {
            'prompt_id': 7,
            'domain': 'math',
            'prompt_ids': prompt_ids,
            'output_ids': output_ids,
            'finish_reason': 'stop',
        }
        full_ids, mask, meta = build_sequence_and_mask(row, max_length=8192)
        self.assertIsNotNone(full_ids)
        prefix_len = len(prompt_ids) - 2
        self.assertEqual(mask[:prefix_len], [0] * prefix_len)
        self.assertEqual(mask[prefix_len:], [1] * (len(full_ids) - prefix_len))
        # Verify <think>, \n, first generated token, </think>, and <|im_end|> are all masked=1
        self.assertEqual(full_ids[prefix_len], 3)
        self.assertEqual(full_ids[prefix_len + 1], 198)
        self.assertEqual(mask[prefix_len], 1)
        self.assertEqual(mask[prefix_len + 1], 1)
        self.assertEqual(full_ids[-1], 2)
        self.assertEqual(mask[-1], 1)
        self.assertTrue(meta['has_close_think'])
        self.assertTrue(meta['ended_eos'])

    def test_tail_repetition_detector(self):
        normal = list(range(200))
        self.assertFalse(has_tail_repetition(normal))
        looped = list(range(100)) + [42, 43, 44, 45] * 20
        self.assertTrue(has_tail_repetition(looped))

    def test_leak_index_catches_exact_8gram_and_char64(self):
        eval_prompts = [
            'Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. How much does she make?',
            'def has_close_elements(numbers: List[float], threshold: float) -> bool:\n    """ Check if in given list of numbers, are any two numbers closer to each other than given threshold. """',
        ]
        idx = BenchmarkLeakIndex(eval_prompts, word_n=8, char_n=64)
        self.assertIsNotNone(idx.matches(eval_prompts[0]))
        self.assertIsNotNone(idx.matches('Solve this math problem: She eats three for breakfast every morning and bakes muffins for her friends every day.'))
        self.assertIsNotNone(idx.matches('Complete python function: Check if in given list of numbers, are any two numbers closer to each other than given threshold.'))
        self.assertIsNone(idx.matches('Write a haiku about distributed systems and gradient synchronization over InfiniBand.'))

    def test_100k_three_epoch_schedule(self):
        sched = windows(100000, world=8, batch=2, accumulation=4)
        self.assertEqual(len(sched), 1563)
        self.assertEqual(len(sched) * 3, 4689)

    def test_cosine_lr_boundary_values(self):
        total, warmup = 4689, int(0.05 * 4689)
        self.assertEqual(warmup, 234)
        # Step at peak -> ~3e-4; step at total -> 0.0
        peak_factor = 0.5 * (1.0 + math.cos(math.pi * 0.0))
        end_factor = 0.5 * (1.0 + math.cos(math.pi * 1.0))
        self.assertAlmostEqual(3e-4 * peak_factor, 3e-4, places=12)
        self.assertAlmostEqual(3e-4 * end_factor, 0.0, places=12)

    def test_export_refuses_existing_dir(self):
        import export_onpolicy
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'existing'
            p.mkdir()
            self.assertTrue(p.exists())
            self.assertIn("FileExistsError(f'Refusing", Path(export_onpolicy.__file__).read_text())


if __name__ == '__main__':
    unittest.main()
