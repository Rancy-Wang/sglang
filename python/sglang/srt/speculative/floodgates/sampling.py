"""Device-only packed rejection sampling. The schedule is independent of draws."""

import torch


def nucleus(logits, top_p=0.7):
    """Official draft q, retaining every token tied at the cutoff."""
    probs = logits.float().softmax(-1)
    if top_p == 1:
        return probs
    ordered = probs.sort(dim=-1, descending=True).values
    rank = ((ordered.cumsum(-1) - ordered) < top_p).sum(-1, keepdim=True)
    cutoff = ordered.gather(-1, rank - 1)
    kept = probs.masked_fill(probs < cutoff, 0)
    return kept / kept.sum(-1, keepdim=True)


def target_nucleus(logits, top_p=0.7):
    """Match the SGLang PyTorch AR backend, including ties and equality.

    Its sorted-prefix support may cut through a group of equally likely
    tokens. Keeping all the ties here would change p, even with perfect q.
    """
    probs = logits.float().softmax(-1)
    if top_p == 1:
        return probs
    ordered, ids = probs.sort(dim=-1, descending=True)
    ordered.masked_fill_(ordered.cumsum(-1) - ordered > top_p, 0)
    ordered.div_(ordered.sum(-1, keepdim=True))
    return torch.zeros_like(probs).scatter_(-1, ids, ordered)


def draw(probs):
    # Independent exponential races. CUDA Graph replay advances Philox offsets.
    return (probs / torch.empty_like(probs).exponential_().clamp_min_(1e-30)).argmax(-1)


def allocation(gains, active, budget):
    """Counts of drafts to verify, excluding the one mandatory anchor per row."""
    batch, width = gains.shape
    if budget == 0 or budget == gains.numel():
        return torch.full(
            (batch,), budget // batch, dtype=torch.long, device=gains.device
        )
    # Each row is a nonincreasing prefix-survival curve. Ties can be broken
    # arbitrarily: the *count* is used to select a prefix, never the raw indices.
    scores = gains.masked_fill(~active[:, None], -1)
    offsets = scores.flatten().topk(budget, sorted=False).indices
    selected = torch.zeros_like(gains, dtype=torch.long).flatten()
    selected.scatter_(0, offsets, 1)
    return selected.view(batch, width).sum(1)


def pack(anchor, drafts, lengths, widths, n):
    """Pack without dynamic indexing. Invalid suffixes only hit the sink n."""
    batch, width = drafts.shape
    counts = widths + 1
    starts = counts.cumsum(0) - counts
    col = torch.arange(width + 1, device=drafts.device)
    row = torch.arange(batch, device=drafts.device)
    offsets = starts[:, None] + col
    dest = torch.where(col < counts[:, None], offsets, n).flatten()

    def compact(x):
        buf = drafts.new_zeros(n + 1)
        return buf.scatter_(0, dest, x.flatten())[:n]

    ids = compact(torch.cat((anchor[:, None], drafts), 1))
    positions = compact(lengths[:, None] + col)
    owners = compact(row[:, None].expand(-1, width + 1))
    return (ids, positions, owners, starts, counts), offsets.clamp_max(n - 1)


def verify(
    logits, indices, widths, drafts, proposals=None, uniforms=None, *, audit=None
):
    """Return accepted prefix lengths and the single replacement or bonus.

    logits has sum(widths+1) rows, with no padding. Never replicate a
    [B,K,V] target tensor for variable widths. Only B residuals are sampled.
    """
    batch, k = drafts.shape
    valid = torch.arange(k, device=drafts.device) < widths[:, None]
    if proposals is None:
        pred = logits.argmax(-1)[indices]
        accept = pred[:, :-1].eq(drafts) & valid
        n = accept.long().cumprod(1).sum(1)
        return n, pred.gather(1, n[:, None]).squeeze(1)

    p = target_nucleus(logits)
    if audit is not None:
        audit[: len(p)].copy_(p)
    pd = p[indices[:, :-1], drafts]
    qd = proposals.gather(-1, drafts.unsqueeze(-1)).squeeze(-1)
    if uniforms is None:
        uniforms = torch.rand_like(pd)
    accept = valid & (qd > 0) & (uniforms * qd < pd)
    n = accept.long().cumprod(1).sum(1)
    row = torch.arange(batch, device=p.device)
    target = p[indices[row, n]]
    q = proposals[row, n.clamp_max(k - 1)]
    # On all-accepted rows this is the independent target bonus. The
    # zero-mass case p=q cannot reject in exact arithmetic.
    residual = (target - q).clamp_min(0)
    reject = (n < widths) & (residual.sum(1) > 0)
    return n, draw(torch.where(reject[:, None], residual, target))


def publication(drafts, accepted, last, remaining, stops):
    """Raw acceptance is measured before stop/budget truncation.

    The first new KV is the old anchor. The final emitted token is not yet
    materialized, including when an accepted EOS precedes a correction.
    """
    output = torch.cat((drafts, last[:, None]), 1)
    output.scatter_(1, accepted[:, None], last[:, None])
    width = output.shape[1]
    columns = torch.arange(width, device=output.device)
    stop = (output[:, :, None] == stops[:, None, :]).any(-1)
    limit = torch.where(stop, columns + 1, width).amin(1)
    counts = torch.minimum(torch.minimum(accepted + 1, remaining), limit)
    anchor = output.gather(1, (counts - 1).clamp_min(0)[:, None]).squeeze(1)
    return output, counts, anchor
