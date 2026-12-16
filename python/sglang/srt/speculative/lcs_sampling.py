"""Sampling-only publication from request-owned LCS draft slots."""

import triton
import triton.language as tl


@triton.jit
def _publish_chain(
    chain,
    proposals,
    owners,
    widths,
    active,
    V: tl.constexpr,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.program_id(1) + 1
    if tl.load(active + row) and slot < tl.load(widths + row):
        owner = tl.load(owners + row).to(tl.int64)
        voc = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
        src = (owner * W + slot) * V + voc
        dst = (owner * (W - 1) + slot - 1) * V + voc
        tl.store(proposals + dst, tl.load(chain + src, voc < V, 0.0), voc < V)


def publish_chain(chain, proposals, owners, widths, active, stages):
    """Copy only retained q edges, never an archive or a dummy request."""
    _, width, vocab = chain.shape
    _publish_chain[(len(owners), stages - 1, triton.cdiv(vocab, 1024))](
        chain, proposals, owners, widths, active, vocab, width, 1024
    )
