# SPDX-License-Identifier: Apache-2.0
# Adapted from Floodgates for SGLang inference. See NOTICE for revision and changes.
"""Split-KV ragged attention over the SGLang recurrent page table.

One CTA per query head, prefix split and request. The draft reads the final
committed plane and a bidirectional tail, without writing any KV. The verifier
uses the current plane and causal tail, storing only to allocator reservations.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _combine_kernel(
    OP,
    MP,
    LP,
    O,
    soph,
    sops,
    sopt,
    smh,
    sms,
    soh,
    sot,
    NS: tl.constexpr,
    NSP: tl.constexpr,
    HD: tl.constexpr,
    D: tl.constexpr,
):
    h = tl.program_id(0)
    t = tl.program_id(1)
    rs = tl.arange(0, NSP)
    sm = rs < NS
    m = tl.load(MP + h * smh + rs * sms + t, mask=sm, other=float("-inf"))
    l = tl.load(LP + h * smh + rs * sms + t, mask=sm, other=0.0)
    mx = tl.max(m, 0)
    w = tl.exp(m - mx)
    den = tl.sum(w * l, 0)
    rd = tl.arange(0, D)
    o = tl.load(
        OP + h * soph + rs[:, None] * sops + t * sopt + rd[None, :],
        mask=sm[:, None],
        other=0.0,
    )
    out = tl.sum(o * w[:, None], 0) / den
    tl.store(O + h * soh + t * sot + rd, out.to(tl.bfloat16), mask=rd < HD)


@triton.jit
def _bsplit_kernel(
    Q,
    KN,
    VN,
    KC,
    VC,
    TABLE,
    OWNERS,
    PLANE,
    SLOTS,
    LEN,
    QS,
    QC,
    OP,
    MP,
    LP,
    sqh,
    sqt,
    skh,
    skt,
    svh,
    svt,
    table_stride,
    sch,
    sct,
    slot_stride,
    svch,
    svct,
    soph,
    sops,
    sopt,
    smh,
    sms,
    sm_scale,
    NQP: tl.constexpr,
    D: tl.constexpr,
    CH: tl.constexpr,
    BT: tl.constexpr,
    FULL: tl.constexpr,
    GROUP: tl.constexpr,
    HD: tl.constexpr,
):
    h = tl.program_id(0)
    s = tl.program_id(1)
    b = tl.program_id(2)
    L = tl.load(LEN + b).to(tl.int32)
    q0 = tl.load(QS + b).to(tl.int32)
    nq = tl.load(QC + b).to(tl.int32)
    rq = tl.arange(0, NQP)
    rd = tl.arange(0, D)
    qm = rq < nq
    q = tl.load(
        Q + h * sqh + (q0 + rq)[:, None] * sqt + rd[None, :],
        mask=qm[:, None] & (rd[None, :] < HD),
        other=0.0,
    )
    m_i = tl.full([NQP], float("-inf"), tl.float32)
    l_i = tl.zeros([NQP], tl.float32)
    acc = tl.zeros([NQP, D], tl.float32)
    head = h // GROUP
    kb = KC + head * sch
    vb = VC + head * svch
    owner = tl.load(OWNERS + b).to(tl.int64)
    table = TABLE + owner * table_stride
    chunk = tl.cdiv(tl.cdiv(L, BT), CH) * BT
    start = s * chunk
    end = tl.minimum(start + chunk, L)
    for n0 in range(start, end, BT):
        rn = n0 + tl.arange(0, BT)
        km = rn < end
        logical = tl.load(table + rn, mask=km & (owner != 0), other=0)
        loc = tl.load(PLANE + logical).to(tl.int64)
        mask = km[:, None] & (rd[None, :] < HD) & (owner != 0)
        k = tl.load(kb + loc[:, None] * sct + rd[None, :], mask=mask, other=0.0)
        v = tl.load(vb + loc[:, None] * svct + rd[None, :], mask=mask, other=0.0)
        qk = tl.dot(q, tl.trans(k)) * sm_scale
        qk = tl.where(km[None, :], qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    if s == 0:
        rn = tl.arange(0, NQP)
        nm = rn < nq
        k = tl.load(
            KN + head * skh + (q0 + rn)[:, None] * skt + rd[None, :],
            mask=nm[:, None] & (rd[None, :] < HD),
            other=0.0,
        )
        v = tl.load(
            VN + head * svh + (q0 + rn)[:, None] * svt + rd[None, :],
            mask=nm[:, None] & (rd[None, :] < HD),
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k)) * sm_scale
        if FULL:
            allowed = nm[None, :] & (rq[:, None] >= 0)
        else:
            allowed = (rn[None, :] <= rq[:, None]) | (
                ~qm[:, None]
            )  # padded query rows: anything valid (discarded)
            allowed = allowed & nm[None, :]
        qk = tl.where(allowed, qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
        if not FULL:
            logical = tl.load(SLOTS + b * slot_stride + rn, mask=nm, other=0)
            loc = tl.load(PLANE + logical).to(tl.int64)
            # Only one writer per KV head. Slot 0 is reserved for capture/padding.
            store = (nm & (logical != 0) & (h % GROUP == 0))[:, None] & (
                rd[None, :] < HD
            )
            tl.store(kb + loc[:, None] * sct + rd[None, :], k, mask=store)
            tl.store(vb + loc[:, None] * svct + rd[None, :], v, mask=store)
    tl.store(
        OP + h * soph + s * sops + (q0 + rq)[:, None] * sopt + rd[None, :],
        acc,
        mask=qm[:, None],
    )
    tl.store(MP + h * smh + s * sms + q0 + rq, m_i, mask=qm)
    tl.store(LP + h * smh + s * sms + q0 + rq, l_i, mask=qm)


class PagedBlock:
    """Tap the same attention callbacks used by native recurrent LCS."""

    def __init__(self, runner, table, owners, lengths, slots, starts, counts, n, draft):
        self.pool = runner.token_to_kv_pool
        self.table, self.owners, self.lengths = table, owners, lengths
        self.slots, self.starts, self.counts = slots, starts, counts
        self.draft = draft
        config = runner.model.config
        self.heads, self.kv, self.dim = (
            config.num_attention_heads,
            self.pool.head_num,
            self.pool.head_dim,
        )
        self.n, self.splits = n, 8 if len(owners) <= 4 else 4
        self.pad = triton.next_power_of_2(self.dim)
        shape = (self.heads, self.splits, n)
        self.op = torch.empty(
            (*shape, self.pad), device=table.device, dtype=torch.float32
        )
        self.mp = torch.empty(shape, device=table.device, dtype=torch.float32)
        self.lp = torch.empty_like(self.mp)

    def plane(self, role, depth):
        planes = self.pool.timeline.maps[role]
        self.mapping = planes[0 if len(planes) == 1 else depth]

    def __call__(self, q, k, v, layer):
        layer_id = layer if isinstance(layer, int) else layer.layer_id
        kc = self.pool.get_key_buffer(layer_id)
        vc = self.pool.get_value_buffer(layer_id)
        q = q.view(self.n, self.heads, self.dim)
        k, v = (x.view(self.n, self.kv, self.dim) for x in (k, v))
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        _bsplit_kernel[(self.heads, self.splits, len(self.owners))](
            q,
            k,
            v,
            kc,
            vc,
            self.table,
            self.owners,
            self.mapping,
            self.slots,
            self.lengths,
            self.starts,
            self.counts,
            self.op,
            self.mp,
            self.lp,
            q.stride(1),
            q.stride(0),
            k.stride(1),
            k.stride(0),
            v.stride(1),
            v.stride(0),
            self.table.stride(0),
            kc.stride(1),
            kc.stride(0),
            self.slots.stride(0),
            vc.stride(1),
            vc.stride(0),
            *self.op.stride()[:3],
            *self.mp.stride()[:2],
            self.dim**-0.5,
            NQP=16,
            D=self.pad,
            CH=self.splits,
            BT=64,
            FULL=self.draft,
            GROUP=self.heads // self.kv,
            HD=self.dim,
            num_warps=4,
            num_stages=2,
        )
        _combine_kernel[(self.heads, self.n)](
            self.op,
            self.mp,
            self.lp,
            out,
            *self.op.stride()[:3],
            *self.mp.stride()[:2],
            out.stride(1),
            out.stride(0),
            NS=self.splits,
            NSP=self.splits,
            HD=self.dim,
            D=self.pad,
            num_warps=2,
        )
        return out.flatten(1)


@triton.jit
def _publish(
    Table,
    Owners,
    Lengths,
    Slots,
    Counts,
    Ends,
    Free,
    STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    owner = tl.load(Owners + row).to(tl.int64)
    count = tl.load(Counts + row)
    end = tl.load(Ends + row)
    pos = tl.load(Lengths + row)
    col = tl.arange(0, 16)
    slot = tl.load(Slots + row * WIDTH + col, col < WIDTH, 0)
    tl.store(Table + owner * STRIDE + pos + col, slot, (owner != 0) & (col < count))
    tl.store(Free + row * WIDTH + col - end, slot, (col >= count) & (col < WIDTH))


def publish(table, owners, lengths, slots, counts, free):
    """Publish materialized slots in place and compact only uncommitted IDs."""
    _publish[(len(owners),)](
        table,
        owners,
        lengths,
        slots,
        counts,
        counts.cumsum(0),
        free,
        table.stride(0),
        slots.shape[1],
    )
