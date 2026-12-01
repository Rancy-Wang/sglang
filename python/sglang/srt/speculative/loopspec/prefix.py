"""An immutable prefix length with a shared committed base and bounded tail.

Only pending() participates in decode bookkeeping. Iteration is deliberately
available for diagnostic oracles, never required by the serving hot path.
"""

from dataclasses import dataclass
from itertools import islice


@dataclass(frozen=True)
class SlotPrefix:
    committed: list[int]
    start: int
    tail: tuple[int, ...] = ()

    def __len__(self):
        return self.start + len(self.tail)

    def pending(self, committed_length):
        if not self.start <= committed_length <= len(self):
            raise RuntimeError("LoopSpec prefix does not extend the committed base")
        return self.tail[committed_length - self.start:]

    def __add__(self, slots):
        start = len(self.committed)
        return SlotPrefix(self.committed, start, self.pending(start) + tuple(slots))

    def __iter__(self):
        yield from islice(self.committed, self.start)
        yield from self.tail
