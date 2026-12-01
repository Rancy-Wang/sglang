"""Device-only proposal transforms and exact block rejection sampling.

Every stored proposal is the actual normalized law used to draw that token.
A refinement redraw MUST replace q even when its token equals the previous draw.
Residual distributions are never temperature-scaled or top-p filtered again.
"""
import torch


def probabilities(logits, temperature, top_p):
    # Parameters have trailing singleton vocab axis and may vary by request.
    greedy = temperature == 0
    p = torch.softmax(logits.float() / temperature.clamp_min(1.e-20), -1)
    ordered, indices = torch.sort(p, descending=True, dim=-1)
    keep = (ordered.cumsum(-1) - ordered) <= top_p
    ordered = ordered * keep
    ordered = ordered / ordered.sum(-1, keepdim=True).clamp_min(1.e-30)
    p = torch.zeros_like(p).scatter(-1, indices, ordered)
    onehot = torch.zeros_like(p).scatter(-1, logits.argmax(-1, keepdim=True), 1.)
    return torch.where(greedy, onehot, p)


def draw(p, uniform):
    # Random numbers are supplied by the caller, so TP ranks share decisions.
    # Clamp the final cdf for rounding at 1 and avoid zero-mass leading bins.
    cdf = p.double().cumsum(-1)
    total = cdf[..., -1]
    threshold = torch.minimum(uniform.double() * total, torch.nextafter(total, torch.zeros_like(total)))
    return (cdf <= threshold.unsqueeze(-1)).sum(-1).clamp_max(p.shape[-1] - 1)


def reject_sample(p, q, token, acceptance_uniform, residual_uniform):
    p, q = p.double(), q.double()
    p = p / p.sum(-1, keepdim=True)
    q = q / q.sum(-1, keepdim=True).clamp_min(1.e-300)
    pt = p.gather(-1, token.unsqueeze(-1)).squeeze(-1)
    qt = q.gather(-1, token.unsqueeze(-1)).squeeze(-1)
    accepted = (qt > 0) & (acceptance_uniform * qt < pt)
    residual = (p - q).clamp_min(0)
    mass = residual.sum(-1, keepdim=True)
    # Zero mass implies p=q in exact arithmetic, so rejection is unreachable.
    law = torch.where(mass > 0, residual / mass.clamp_min(1.e-30), p)
    replacement = draw(law, residual_uniform)
    return accepted, torch.where(accepted, token, replacement)


def verify_block(target, proposals, tokens, width, uniforms):
    """Verify [anchor,d1,d2,d3], emit accepted drafts plus one correction.

    target/proposals: [B,4,V]/[B,3,V]; tokens: [B,4]. width includes
    the already emitted anchor. Returns emitted tokens, materialized count and
    first rejected edge (-1 for all accepted). Padding never affects the result.
    """
    batch = tokens.shape[0]
    count = torch.ones_like(width)
    rejected = torch.full_like(width, -1)
    active = torch.ones_like(width, dtype=torch.bool)
    correction = draw(target[:, 0], uniforms[:, 0, 1])
    output = torch.zeros_like(tokens)
    for j in range(3):
        valid = active & (j + 1 < width)
        ok, result = reject_sample(target[:, j], proposals[:, j], tokens[:, j + 1],
                                   uniforms[:, j, 0], uniforms[:, j, 1])
        output[:, j] = torch.where(valid, result, correction)
        rejected = torch.where(valid & ~ok, j, rejected)
        correction = torch.where(valid, result, correction)
        count = count + (valid & ok).to(count.dtype)
        active = valid & ok
        correction = torch.where(active, draw(target[:, j + 1], uniforms[:, j + 1, 1]), correction)
    output[:, 3] = correction
    # Place the correction at the first unaccepted position; later output is masked.
    output.scatter_(1, (count - 1).unsqueeze(1), correction.unsqueeze(1))
    return output, count, rejected
