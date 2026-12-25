"""Method 1 state transitions from LoopCache batching/dynamic.py (MIT)."""

from dataclasses import dataclass, fields

import torch


@dataclass
class DynamicState:
    tokens: torch.Tensor
    valid: torch.Tensor
    depths: torch.Tensor
    candidates: torch.Tensor
    streaks: torch.Tensor
    hidden: torch.Tensor
    injected: torch.Tensor | None = None
    anchor: torch.Tensor | None = None

    @classmethod
    def stack(cls, states):
        return cls(
            *(
                torch.stack([getattr(state, field.name) for state in states])
                if getattr(states[0], field.name) is not None
                else None
                for field in fields(cls)
            )
        )

    def at(self, index):
        return type(self)(
            *(x[index].clone() if x is not None else None for x in vars(self).values())
        )


def readout_indices(recurrent, anchor, due, next_depth, have_child, depth, options):
    """Upstream selective readout. First, terminal and childless lanes are mandatory."""
    mandatory = due & (
        (next_depth == options["draft_depth"]) | (next_depth == depth) | ~have_child
    )
    delta = (recurrent.float() - anchor.float()).square().sum(-1)
    motion = delta / anchor.float().square().sum(-1).clamp_min(1e-12)
    scores = torch.where(mandatory, torch.inf, torch.where(due, motion, -torch.inf))
    return (
        scores.topk(options["readout_width"], dim=-1, sorted=False)
        .indices.sort(-1)
        .values
    )


def update_dynamic(
    state,
    recurrent,
    logits,
    lanes,
    remaining,
    widths,
    depth,
    options,
    *,
    indices=None,
):
    valid = state.valid
    next_depth = state.depths + valid.long()
    child = state.tokens.roll(-1, 1)
    have_child = valid.roll(-1, 1) & (lanes < widths[:, None] - 1)
    observed = valid & (next_depth >= options["draft_depth"])
    targets = child if indices is None else child.gather(1, indices)
    proposal = logits.argmax(-1)
    advantage = (
        logits.gather(-1, proposal[..., None]).squeeze(-1).float()
        - logits.gather(-1, targets[..., None]).squeeze(-1).float()
    )
    if indices is not None:
        observed = torch.zeros_like(valid).scatter_(
            1, indices, observed.gather(1, indices)
        )
        advantage = torch.zeros_like(child, dtype=torch.float).scatter_(
            1, indices, advantage
        )
        proposal = child.scatter(1, indices, proposal)
    proposals = torch.where(observed, proposal, child)
    gains = torch.where(observed, advantage, 0.0)
    streaks = torch.where(
        observed,
        torch.where(state.candidates == proposals, state.streaks + 1, 1),
        state.streaks,
    )
    policy = options["policy"]
    if policy == "always":
        permit = valid
    elif policy == "patience":
        permit = (streaks >= options["patience"]) & (gains >= options["margin"])
    elif policy == "cost":
        work = next_depth * valid
        spent = work.flip(1).cumsum(1).flip(1) - work
        permit = gains >= options["margin"] + options["work_penalty"] * spent
    else:
        permit = gains >= options["margin"]

    final = valid[:, 0] & (next_depth[:, 0] == depth)
    event = observed & (
        ~have_child | ((child != proposals) & (permit | (next_depth == depth)))
    )
    event &= (lanes < widths[:, None] - 1) & (lanes < remaining[:, None])
    width = lanes.numel()
    cut = torch.where(event, lanes, width).min(1).values
    create = (lanes == cut[:, None] + 1) & (cut[:, None] < width)
    keep = valid & (lanes <= cut[:, None])
    token = proposals.gather(1, cut.clamp(max=width - 1)[:, None])

    def advance(value, *, mask=False):
        shifted = value.roll(-1, 1)
        if mask:
            shifted &= lanes < widths[:, None] - 1
        commit = final[:, None, None] if value.ndim == 3 else final[:, None]
        return torch.where(commit, shifted, value)

    # The prelude and the last observed readout move with their lane.
    injected, anchor = state.injected, state.anchor
    if injected is not None:
        injected = advance(torch.where(create[..., None], 0, injected))
    if indices is not None:
        anchor = torch.where(observed[..., None], recurrent, anchor)
        anchor = advance(torch.where(create[..., None], 0, anchor))
    return (
        DynamicState(
            advance(torch.where(create, token, state.tokens)),
            advance(keep | create, mask=True),
            advance(torch.where(create, 0, next_depth)),
            advance(
                torch.where(
                    create, -1, torch.where(observed, proposals, state.candidates)
                )
            ),
            advance(torch.where(create, 0, streaks)),
            advance(torch.where(create[..., None], 0, recurrent)),
            injected,
            anchor,
        ),
        proposals[:, 0],
        final,
    )
