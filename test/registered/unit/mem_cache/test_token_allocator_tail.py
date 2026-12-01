"""Returning an immutable allocation tail must never reclaim intervening owners.

The no-copy path is valid only for adjacent views of the same free-list storage;
ordinary and deferred frees must keep owning copies of mutable caller tensors.
"""
import unittest

import torch

from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestTokenAllocatorTail(CustomTestCase):
    def make_allocator(self, need_sort=False):
        return TokenToKVPoolAllocator(32, torch.bfloat16, "cpu", None, need_sort)

    def test_adjacent_tail_reuses_storage_without_reclaiming_prefix(self):
        allocator = self.make_allocator()
        storage = allocator.free_pages.untyped_storage().data_ptr()
        allocated = allocator.alloc(12)
        allocator.free_unmodified(allocated[7:])
        self.assertEqual(allocator.free_pages.untyped_storage().data_ptr(), storage)
        self.assertEqual(allocator.available_size(), 25)
        self.assertEqual(allocator.alloc(25).tolist(), list(range(8, 33)))
        self.assertIsNone(allocator.alloc(1))
        self.assertEqual(allocated[:7].tolist(), list(range(1, 8)))

    def test_intervening_allocation_and_unrelated_storage_cannot_be_rolled_back(self):
        for cloned in (False, True):
            with self.subTest(cloned=cloned):
                allocator = self.make_allocator()
                first = allocator.alloc(12)
                second = allocator.alloc(5)
                suffix = first[7:].clone() if cloned else first[7:]
                allocator.free_unmodified(suffix)
                available = allocator.alloc(allocator.available_size()).tolist()
                self.assertEqual(len(set(available)), len(available))
                self.assertEqual(set(available), set(range(8, 13)) | set(range(18, 33)))
                self.assertTrue(set(second.tolist()).isdisjoint(available))
                self.assertIsNone(allocator.alloc(1))

    def test_ordinary_and_grouped_frees_own_mutable_indices(self):
        for grouped in (False, True):
            with self.subTest(grouped=grouped):
                allocator = self.make_allocator()
                allocated = allocator.alloc(12)
                if grouped:
                    allocator.free_group_begin()
                    allocator.free_unmodified(allocated[7:])
                    self.assertEqual(allocator.available_size(), 20)
                else:
                    allocator.free(allocated[7:])
                allocated[7:].fill_(-1)
                if grouped:
                    allocator.free_group_end()
                available = allocator.alloc(allocator.available_size()).tolist()
                self.assertEqual(sorted(available), list(range(8, 33)))

    def test_sorted_allocator_retains_deferred_release_policy(self):
        allocator = self.make_allocator(need_sort=True)
        allocated = allocator.alloc(12)
        allocator.free_unmodified(allocated[7:])
        self.assertEqual(len(allocator.free_pages), 20)
        self.assertEqual(allocator.available_size(), 25)
        self.assertEqual(allocator.alloc(25).tolist(), list(range(8, 33)))
        self.assertIsNone(allocator.alloc(1))


if __name__ == "__main__":
    unittest.main()
