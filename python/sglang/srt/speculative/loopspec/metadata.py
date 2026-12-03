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
def _update_mapping(Control, Mapping, Values, Lengths, StateRows, Fresh,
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
        value = tl.load(ptr + 11 + k, active & (base + k <= position), 0)
        tl.store(Mapping + bank * STRIDE + base + k, value,
                 active & (base + k <= position))
    tl.store(Values + output, token, active)
    tl.store(Values + CAPACITY + output, bank, active)
    tl.store(Values + 2 * CAPACITY + output, slot, active)
    tl.store(Values + 3 * CAPACITY + output, position, active)
    tl.store(Values + 4 * CAPACITY + output, depth, active)
    tl.store(Lengths + output, position + 1, active)
    tl.store(StateRows + output, tl.load(ptr + 9, valid, 0), active)
    tl.store(Fresh + output, tl.load(ptr + 10, valid, 0), active)


class MappingBank:
    def __init__(self, mapping, width, total):
        self.mapping, self.width = mapping, width
        self.capacity = mapping.shape[0] - 1
        self.tail = total + 1
        self.packet = 11 + self.tail
        self.free = list(range(1, self.capacity - width + 2, width))[::-1]
        self.host = torch.empty((self.capacity, self.packet), dtype=torch.int64,
                                pin_memory=True)
        self.host_array = self.host.numpy()
        self.control = torch.empty_like(self.host, device=mapping.device)
        self.values = torch.zeros((5, self.capacity), dtype=torch.int64,
                                  device=mapping.device)
        self.lengths = torch.ones(self.capacity, dtype=torch.int32,
                                   device=mapping.device)
        self.state_rows = torch.zeros(self.capacity, dtype=torch.int64, device=mapping.device)
        self.fresh = torch.zeros(self.capacity, dtype=torch.bool, device=mapping.device)
        self.hidden_bank = None
        self.injected_bank = None
        self.prepare_embedding = None
        self.prepare_graph = None
        self.prepared_hidden = None
        self.prepared_injected = None
        self.host_array[:] = 0
        self.host_array[:, 0] = -1
        self.host_array[:, 6] = -1
        self.control.copy_(self.host)
        self.copied = torch.cuda.Event()
        self.copy_pending = False
        self.value_views = [self.values[:, :n] for n in range(self.capacity + 1)]
        self.length_views = [self.lengths[:n] for n in range(self.capacity + 1)]
        columns = self.values.unbind(0)
        self.column_views = [tuple(column[:n] for column in columns)
                             for n in range(self.capacity + 1)]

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
                    state_row = 0
                    if self.hidden_bank is not None:
                        if lane.state_row is None:
                            if not context.state_free:
                                raise RuntimeError("LoopSpec hidden bank exhausted")
                            lane.state_row = context.state_free.pop()
                            context.state_live[lane.uid] = lane.state_row
                        state_row = lane.state_row
                    position = len(lane.prefix)
                    length_sum += position + 1
                    packet.append((output, bank, lane.token, position, lane.slot,
                                   lane.depth, commit_pos, commit_slot,
                                   context.committed_length, state_row, lane.depth == 0, *suffix,
                                   *([0] * (self.tail - len(suffix)))))
                else:
                    packet.append((-1, bank, 0, 0, 0, 0, commit_pos,
                                   commit_slot, 0, 0, 0, *([0] * self.tail)))
            context.pending_mapping_commit = None
        count = len(packet)
        self.host_array[:count] = packet
        self.host_array[count:, 0] = -1
        self.host_array[count:, 6] = -1
        if self.hidden_bank is None or self.prepare_embedding is None:
            self.control.copy_(self.host, non_blocking=True)
            self.update(count)
        elif self.prepare_graph is None:
            self.run_preparation()
        else:
            self.prepare_graph.replay()
        # A replay reads the pinned packet asynchronously. Protect its source
        # through graph completion, including calls without a decision readback.
        self.copied.record()
        self.copy_pending = True
        return self.value_views[len(rows)], self.length_views[len(rows)], length_sum

    def update(self, count):
        # Fixed-address buffers and bounded launch; this entry point is also
        # directly capturable/replayable in the CUDA graph lifecycle oracle.
        _update_mapping[(triton.cdiv(count, 128),)](
            self.control, self.mapping, self.values, self.lengths, self.state_rows, self.fresh,
            self.mapping.stride(0), self.capacity, self.packet, self.tail,
            count, 128)

    def bind_prepare(self, prepare, hidden_size, dtype):
        """Bind the embedding-only Ouro prelude. Other model preludes must opt in
        only after proving they do not write KV for the inactive/padded rows.
        """
        self.prepare_embedding = prepare
        self.hidden_bank = torch.zeros((self.capacity + 1, hidden_size),
                                       dtype=dtype, device=self.mapping.device)
        self.prepared_hidden = torch.empty((self.capacity, hidden_size),
                                          dtype=dtype, device=self.mapping.device)
        self.hidden_views = [self.prepared_hidden[:n] for n in range(self.capacity + 1)]

    def bind_injection(self, hidden_size, dtype):
        """Allocate persistent hidden and prelude-injection banks for Raven/Huginn."""
        self.prepare_embedding = None
        self.hidden_bank = torch.zeros((self.capacity + 1, hidden_size),
                                       dtype=dtype, device=self.mapping.device)
        self.injected_bank = torch.zeros_like(self.hidden_bank)
        self.prepared_hidden = torch.empty((self.capacity, hidden_size),
                                           dtype=dtype, device=self.mapping.device)
        self.prepared_injected = torch.empty_like(self.prepared_hidden)
        self.hidden_views = [self.prepared_hidden[:n] for n in range(self.capacity + 1)]
        self.injected_views = [self.prepared_injected[:n] for n in range(self.capacity + 1)]

    def save_prepared(self, indices, hidden, injected):
        destinations = self.state_rows[indices]
        self.hidden_bank.index_copy_(0, destinations, hidden)
        self.injected_bank.index_copy_(0, destinations, injected)

    def gather_state(self, count):
        rows = self.state_rows[:count]
        torch.index_select(self.hidden_bank, 0, rows, out=self.prepared_hidden[:count])
        torch.index_select(self.injected_bank, 0, rows, out=self.prepared_injected[:count])
        return self.prepared_hidden[:count], self.prepared_injected[:count]

    def run_preparation(self):
        self.control.copy_(self.host, non_blocking=True)
        self.update(self.capacity)
        embedding = self.prepare_embedding()
        torch.where(self.fresh[:, None], embedding, self.hidden_bank[self.state_rows],
                    out=self.prepared_hidden)

    def capture_prepare(self, communication=None):
        from contextlib import nullcontext
        stream = torch.cuda.Stream(device=self.mapping.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.run_preparation()
        stream.synchronize()
        self.prepare_graph = torch.cuda.CUDAGraph()
        context = communication(stream=stream) if communication else nullcontext()
        with context:
            # Separate pool: core/post graphs must not overwrite this output.
            with torch.cuda.graph(self.prepare_graph, stream=stream):
                self.run_preparation()
        torch.cuda.current_stream().wait_stream(stream)

    def save_hidden(self, hidden):
        rows, width = hidden.shape
        _scatter_hidden[(rows, triton.cdiv(width, 256))](
            hidden, self.hidden_bank, self.state_rows, hidden.stride(0), width, 256)


@triton.jit
def _scatter_hidden(Source, Bank, Rows, STRIDE: tl.constexpr,
                    WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    destination = tl.load(Rows + row)
    value = tl.load(Source + row * STRIDE + col, col < WIDTH, 0)
    tl.store(Bank + destination * WIDTH + col, value, col < WIDTH)
