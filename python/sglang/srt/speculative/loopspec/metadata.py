"""Persistent request mappings, updated by one bounded control packet per step.

A request leases width rows until finish/retraction. All rows receive each
committed slot, including temporarily inactive rows. Active lanes overwrite
only their uncommitted suffix. No row ever reads another row being modified,
so fork, prune, packing changes and asynchronous commits need no prefix copy.
The prefill-only copy is the sole operation proportional to context length.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _update_mapping(Control, Mapping, Values, Lengths,
                    STRIDE: tl.constexpr, CAPACITY: tl.constexpr,
                    PACKET: tl.constexpr, TAIL: tl.constexpr,
                    COUNT: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < COUNT
    ptr = Control + i * PACKET
    output = tl.load(ptr, valid, -1)
    bank = tl.load(ptr + 1, valid, 0)
    token = tl.load(ptr + 2, valid, 0)
    position = tl.load(ptr + 3, valid, 0)
    slot = tl.load(ptr + 4, valid, 0)
    depth = tl.load(ptr + 5, valid, 0)
    commit_pos = tl.load(ptr + 6, valid, -1)
    commit_slot = tl.load(ptr + 7, valid, 0)
    base = tl.load(ptr + 8, valid, 0)
    active = valid & (output >= 0)
    tl.store(Mapping + bank * STRIDE + commit_pos, commit_slot,
             valid & (commit_pos >= 0))
    for k in tl.static_range(TAIL):
        value = tl.load(ptr + 9 + k, active & (base + k <= position), 0)
        tl.store(Mapping + bank * STRIDE + base + k, value,
                 active & (base + k <= position))
    tl.store(Values + output, token, active)
    tl.store(Values + CAPACITY + output, bank, active)
    tl.store(Values + 2 * CAPACITY + output, slot, active)
    tl.store(Values + 3 * CAPACITY + output, position, active)
    tl.store(Values + 4 * CAPACITY + output, depth, active)
    tl.store(Lengths + output, position + 1, active)


class MappingBank:
    def __init__(self, mapping, width, total):
        self.mapping, self.width = mapping, width
        self.capacity = mapping.shape[0] - 1
        self.tail = total + 1
        self.packet = 9 + self.tail
        self.free = list(range(1, self.capacity - width + 2, width))[::-1]
        self.host = torch.empty((self.capacity, self.packet), dtype=torch.int64,
                                pin_memory=True)
        self.host_array = self.host.numpy()
        self.control = torch.empty_like(self.host, device=mapping.device)
        self.values = torch.empty((5, self.capacity), dtype=torch.int64,
                                  device=mapping.device)
        self.lengths = torch.empty(self.capacity, dtype=torch.int32,
                                   device=mapping.device)
        self.copied = torch.cuda.Event()
        self.copy_pending = False

    def acquire(self, source, length):
        if not self.free:
            raise RuntimeError("LoopSpec mapping bank exhausted")
        base = self.free.pop()
        self.mapping[base:base + self.width, :length].copy_(
            source[:length].expand(self.width, -1))
        return base

    def release(self, base):
        if base in self.free:
            raise RuntimeError("LoopSpec mapping bank double release")
        self.free.append(base)

    def prepare(self, rows):
        # The prior endpoint D2H normally completed this copy already. Explicit
        # event protection also makes calls with no endpoints safe: never mutate
        # pinned storage while an earlier asynchronous H2D still reads it.
        if self.copy_pending:
            self.copied.synchronize()
        groups = {}
        for output, (context, lane) in enumerate(rows):
            groups.setdefault(context, []).append((output, lane))
        packet = []
        length_sum = 0
        for context, lanes in groups.items():
            if len(lanes) > self.width:
                raise RuntimeError("LoopSpec per-request mapping capacity exceeded")
            commit_pos, commit_slot = context.pending_mapping_commit or (-1, 0)
            for offset in range(self.width):
                bank = context.mapping_base + offset
                if offset < len(lanes):
                    output, lane = lanes[offset]
                    suffix = lane.prefix.pending(context.committed_length)
                    if any(context.materialized[s] <= lane.depth for s in suffix):
                        raise RuntimeError("LoopSpec read an unmaterialized prefix depth")
                    suffix = suffix + (lane.slot,)
                    if len(suffix) > self.tail:
                        raise RuntimeError("LoopSpec branch tail exceeds recurrence bound")
                    position = len(lane.prefix)
                    length_sum += position + 1
                    packet.append((output, bank, lane.token, position, lane.slot,
                                   lane.depth, commit_pos, commit_slot,
                                   context.committed_length, *suffix,
                                   *([0] * (self.tail - len(suffix)))))
                else:
                    packet.append((-1, bank, 0, 0, 0, 0, commit_pos,
                                   commit_slot, 0, *([0] * self.tail)))
            context.pending_mapping_commit = None
        count = len(packet)
        self.host_array[:count] = packet
        self.control[:count].copy_(self.host[:count], non_blocking=True)
        self.copied.record()
        self.copy_pending = True
        self.update(count)
        return self.values[:, :len(rows)], self.lengths[:len(rows)], length_sum

    def update(self, count):
        # Fixed-address buffers and bounded launch; this entry point is also
        # directly capturable/replayable in the CUDA graph lifecycle oracle.
        _update_mapping[(triton.cdiv(count, 128),)](
            self.control, self.mapping, self.values, self.lengths,
            self.mapping.stride(0), self.capacity, self.packet, self.tail,
            count, 128)
