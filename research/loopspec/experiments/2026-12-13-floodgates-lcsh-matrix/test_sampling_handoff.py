import unittest
from sampling_handoff import identities, pending


class Handoff(unittest.TestCase):
    def test_identity(self):
        expected = (10, 11, 1000, 20, 11, 2000)
        parent = ("T", 10, 11, 1000)
        child = ("Z", 20, 11, 2000)
        self.assertTrue(identities(parent, child, expected))
        self.assertFalse(identities(parent, ("R", *child[1:]), expected))
        for bad in (("S", 10, 11, 1000), ("T", 20, 11, 1000), ("T", 10, 11, 1020)):
            self.assertRaises(RuntimeError, identities, bad, child, expected)
        for bad in (("Z", 21, 11, 2000), ("Z", 20, 11, 2001), ("Z", 20, 13, 2000)):
            self.assertRaises(RuntimeError, identities, parent, bad, expected)

    def test_interrupt(self):
        fields = "SigCgt: 2\nSigBlk: 0\nSigPnd: 0\nShdPnd: 0"
        self.assertFalse(pending(fields))
        self.assertTrue(pending(fields.replace("ShdPnd: 0", "ShdPnd: 2")))
        for bad in (
            fields.replace("Cgt: 2", "Cgt: 0"),
            fields.replace("Blk: 0", "Blk: 2"),
        ):
            self.assertRaises(RuntimeError, pending, bad)
