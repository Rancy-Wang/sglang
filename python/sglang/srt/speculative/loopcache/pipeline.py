"""Batched cyclic transitions adapted from LoopCache batching/decoder.py (MIT)."""

from dataclasses import dataclass, fields

import torch


class ReferenceProjections(torch.overrides.TorchFunctionMode):
    """Reproduce AR's M dimension for strict reference checks only.

    cuBLAS can change the BF16 reduction tree between M=B and M=5B/10B.
    Partition only the local packed projections. No extra rows, model hooks,
    global precision overrides or changes to prefill and optimized execution.
    """

    def __init__(self, batch):
        self.batch = batch

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if (
            func in (torch.nn.functional.linear, torch.mm, torch.matmul)
            and len(args) >= 2
            and "out" not in kwargs
            and args[0].ndim == args[1].ndim == 2
            and args[0].shape[0] in (self.batch * 5, self.batch * 10)
        ):
            return torch.cat(
                [func(x, *args[1:], **kwargs) for x in args[0].split(self.batch)], dim=0
            )
        return func(*args, **kwargs)


@dataclass
class CyclicState:
    tokens: torch.Tensor
    valid: torch.Tensor
    fresh: torch.Tensor
    spec_depth: torch.Tensor
    trusted_active: torch.Tensor
    merged: torch.Tensor
    trusted_hidden: torch.Tensor
    spec_hidden: torch.Tensor

    @classmethod
    def stack(cls, states):
        return cls(
            *(
                torch.stack([getattr(state, field.name) for state in states])
                for field in fields(cls)
            )
        )

    def at(self, index):
        return type(self)(
            *(getattr(self, field.name)[index].clone() for field in fields(self))
        )


@dataclass
class CyclicPlan:
    positions: torch.Tensor
    trusted: torch.Tensor
    spec: torch.Tensor
    merged: torch.Tensor
    ends: torch.Tensor
    mask: torch.Tensor
    count: torch.Tensor


def plan_cyclic(state, base, lanes, phase, depth):
    valid = state.valid
    tokens_pos = base[:, None] + lanes
    positions = torch.cat((tokens_pos, tokens_pos), 1)
    trusted = valid & (valid if phase == 0 else state.trusted_active)
    merged = valid & (state.spec_depth == 0) if phase == 0 else state.merged
    spec = valid & ~merged & (state.spec_depth < depth)
    count = trusted.long().sum(1)
    read = torch.cat((trusted, spec), 1)
    write = torch.cat((trusted, torch.zeros_like(spec)), 1)
    ends = torch.where(
        read,
        torch.where(
            write, positions, torch.minimum(positions - 1, (base + count)[:, None] - 1)
        ),
        -1,
    )
    # The spec queries use only the spec half of the short tail. Trusted
    # ancestors are visible through the exact prefix after the current write.
    spec_ends = ends[:, lanes.numel() :]
    ancestors = (tokens_pos[:, None, :] < tokens_pos[:, :, None]) & (
        tokens_pos[:, None, :] > spec_ends[:, :, None]
    )
    mask = spec[:, :, None] & (
        (ancestors | (lanes[:, None] == lanes[None, :])) & spec[:, None, :]
    )
    return CyclicPlan(positions, trusted, spec, merged, spec_ends, mask, count)


def update_cyclic(
    state, plan, recurrent, logits, lanes, remaining, phase, depth, options
):
    """Apply official candidate replacement and exact verification to one cohort.

    The caller owns output limits and slot publication. Positions and hidden
    tensors move together when the verified prefix slides out of the window.
    """
    width = state.tokens.shape[1]
    valid = state.valid
    spec_depth = torch.where(
        plan.merged, phase + 1, state.spec_depth + plan.spec.long()
    )
    readout = (phase + 1) % options["readout_interval"] == 0 or phase + 1 == depth
    trusted_due = plan.trusted & (phase + 1 >= options["draft_depth"]) & readout
    spec_due = plan.spec & (spec_depth >= options["draft_depth"]) & readout
    child = torch.roll(state.tokens, -1, 1)
    child_valid = torch.roll(valid, -1, 1) & (lanes < width - 1)
    old = torch.cat((child, child), 1)
    if readout:
        proposal = logits.argmax(-1)
        advantage = (
            logits.gather(-1, proposal[..., None])[..., 0].float()
            - logits.gather(-1, old[..., None])[..., 0].float()
        )
    else:
        proposal = old
        advantage = torch.zeros_like(proposal, dtype=torch.float)

    trusted_prediction, spec_prediction = proposal.split(width, 1)
    trusted_advantage, spec_advantage = advantage.split(width, 1)
    have_spec = spec_due | plan.merged & trusted_due
    spec_prediction = torch.where(plan.merged, trusted_prediction, spec_prediction)
    spec_advantage = torch.where(plan.merged, trusted_advantage, spec_advantage)
    policy = options["cyclic_policy"]
    if policy == "spec":
        use_trusted = trusted_due & ~have_spec
    elif policy in ("depth", "depth_cost"):
        use_trusted = trusted_due & (~have_spec | (phase + 1 >= spec_depth))
    elif policy in ("confidence", "confidence_cost") and readout:
        top = logits.topk(2, -1).values.float()
        conf = top[..., 0] - top[..., 1]
        spec_confidence = torch.where(plan.merged, conf[:, :width], conf[:, width:])
        use_trusted = trusted_due & (~have_spec | (conf[:, :width] >= spec_confidence))
    else:
        use_trusted = trusted_due

    chosen = torch.where(use_trusted, trusted_prediction, spec_prediction)
    advantage_chosen = torch.where(use_trusted, trusted_advantage, spec_advantage)
    observed = trusted_due | have_spec
    work = plan.trusted.long() * (phase + 1) + torch.where(
        plan.merged, 0, spec_depth * valid.long()
    )
    spent = work.flip(1).cumsum(1).flip(1) - work
    permit = advantage_chosen >= options["margin"] + (
        options["work_penalty"] * spent
        if policy in ("cost", "confidence_cost", "depth_cost")
        else 0
    )
    final = plan.trusted & (phase + 1 == depth)
    chosen = torch.where(final, trusted_prediction, chosen)
    event = (
        valid
        & observed
        & (~child_valid | (chosen != child) & (permit | final))
        & (lanes < width - 1)
        & (lanes < remaining[:, None])
    )
    cut = torch.where(event, lanes, width).min(1).values
    create = (lanes == cut[:, None] + 1) & (cut[:, None] < width)
    keep = valid & (lanes <= cut[:, None])
    replacement = chosen.gather(1, cut.clamp(max=width - 1)[:, None])
    updated = CyclicState(
        tokens=torch.where(create, replacement, state.tokens),
        valid=keep | create,
        fresh=create,
        spec_depth=torch.where(create, 0, spec_depth),
        trusted_active=plan.trusted & keep,
        merged=plan.merged & keep,
        trusted_hidden=torch.where(create[..., None], 0, recurrent[:, :width]),
        spec_hidden=torch.where(create[..., None], 0, recurrent[:, width:]),
    )
    if phase + 1 != depth:
        return updated, cut, trusted_prediction, None

    bad = final & (~child_valid | (child != trusted_prediction))
    first_bad = torch.where(bad, lanes, width).min(1).values
    commits = torch.minimum(final.long().sum(1), first_bad + 1)
    return updated, cut, trusted_prediction, torch.minimum(commits, remaining)


def slide_cyclic(state, lanes, predictions, commits):
    width = lanes.numel()
    gather = (lanes + commits[:, None]).clamp(max=width - 1)
    inrange = lanes + commits[:, None] < width
    valid = state.valid.gather(1, gather) & inrange
    root = (lanes == 0) & ((commits > 0) & ~valid[:, 0])[:, None]
    bonus = predictions.gather(1, (commits - 1).clamp(min=0)[:, None])
    hidden_indices = gather[..., None].expand(-1, -1, state.spec_hidden.shape[-1])
    return CyclicState(
        tokens=torch.where(root, bonus, state.tokens.gather(1, gather)),
        valid=valid | root,
        fresh=(state.fresh.gather(1, gather) & inrange) | root,
        spec_depth=torch.where(root, 0, state.spec_depth.gather(1, gather)),
        trusted_active=torch.zeros_like(valid),
        merged=state.merged.gather(1, gather) & inrange & ~root,
        trusted_hidden=torch.where(
            root[..., None], 0, state.trusted_hidden.gather(1, hidden_indices)
        ),
        spec_hidden=torch.where(
            root[..., None], 0, state.spec_hidden.gather(1, hidden_indices)
        ),
    )
