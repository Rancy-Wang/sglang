"""M1 and M2 over SGLang's pre/core/post recurrent model contract.

Adapted from LoopCache batching/dynamic.py and decoder.py (MIT). The
scheduler owns request lifetimes and the only published KV map. A private
window of logical slots slides with the recurrent state across publications.
"""

import os
from contextlib import nullcontext
from types import SimpleNamespace

import torch
from sglang.srt.model_executor.runner_utils.capture_mode import model_capture_mode
from torch.utils._python_dispatch import TorchDispatchMode

from .dynamic import DynamicState, readout_indices, update_dynamic
from .injected_attention import Pages
from .pipeline import CyclicState, plan_cyclic, slide_cyclic, update_cyclic


def blank(worker, method, root):
    lanes = worker.policy_lanes[method]
    tokens = torch.zeros_like(lanes)
    tokens[0] = root
    valid = lanes == 0
    zeros = torch.zeros_like
    hidden = worker.model.get_input_embeddings().weight.new_zeros(
        len(lanes), worker.model.config.hidden_size
    )
    # The last two entries are injection and either readout anchor (M1)
    # or the position-keyed initial state of the entire window (M2).
    if method == 1:
        return (
            tokens,
            valid,
            zeros(tokens),
            torch.full_like(tokens, -1),
            zeros(tokens),
            hidden,
            zeros(hidden),
            zeros(hidden),
        )
    return (
        tokens,
        valid,
        valid.clone(),
        zeros(tokens),
        zeros(valid),
        zeros(valid),
        hidden,
        zeros(hidden),
        zeros(hidden),
        zeros(hidden),
    )


def gather(x, indices):
    return x.gather(1, indices[..., None].expand(-1, -1, x.size(-1)))


def prelude(model, pages, tokens, pos, fresh, offset, injected):
    # A transition creates at most one lane per request. Compute only it,
    # not an entire sparse prelude. Padding is redirected to slot zero.
    which = fresh.int().argmax(1, keepdim=True)
    active = fresh.any(1, keepdim=True)
    fb = SimpleNamespace(
        lcs_private_attention=pages.indexed("pre", offset + which, active)
    )
    initial, embedding = model.prepare_recurrent(
        tokens.gather(1, which).flatten(), pos.gather(1, which).flatten(), fb
    )
    return initial[:, None], torch.where(fresh[..., None], embedding[:, None], injected)


def apply(model, role, hidden, pos, attention, injected=None):
    fb = SimpleNamespace(lcs_private_attention=attention)
    x = hidden.flatten(0, 1)
    groups = [(0, 0, len(x), fb, None)]
    if role == "post":
        return model.readout_recurrent(x, pos.flatten(), groups).view(*pos.shape, -1)
    return model.advance_recurrent(
        x, pos.flatten(), groups, injected.flatten(0, 1)
    ).view_as(hidden)


def dynamic(worker, pages, remaining, tensors):
    model = worker.model
    options = worker.options[1]
    depth = worker.total
    lanes = worker.policy_lanes[1]
    state = DynamicState(*tensors[:-2])
    injected, anchor = tensors[-2:]
    widths = torch.full_like(remaining, len(lanes))
    count = torch.zeros_like(remaining)
    ticks = torch.zeros_like(count)
    output = torch.zeros(
        (len(count), worker.poll), device=count.device, dtype=count.dtype
    )
    tested = torch.zeros_like(output, dtype=torch.bool)
    accepted = torch.zeros_like(tested)
    for _ in range(worker.poll):
        left = remaining - count
        ticks = ticks + (left > 0)
        valid = state.valid & (left > 0)[:, None]
        state.valid = valid
        indices = count[:, None] + lanes
        pos = (pages.base[:, None] + indices).clamp_max(worker.max_position)
        fresh = valid & (state.depths == 0)
        initial, injected = prelude(
            model, pages, state.tokens, pos, fresh, count[:, None], injected
        )
        hidden = torch.where(fresh[..., None], initial, state.hidden)
        recurrent = apply(
            model,
            "core",
            hidden,
            pos,
            pages.indexed("core", indices, valid, state.depths),
            injected,
        )
        advanced = state.depths + valid.long()
        due = valid & (advanced >= options["draft_depth"])
        selected = None
        read_pos = pos
        loc = indices
        read = recurrent
        if options.get("readout_width", len(lanes)) < len(lanes):
            have_child = valid.roll(-1, 1) & (lanes < len(lanes) - 1)
            selected = readout_indices(
                recurrent, anchor, due, advanced, have_child, depth, options
            )
            due = due.gather(1, selected)
            loc = loc.gather(1, selected)
            read_pos = pos.gather(1, selected)
            read = gather(read, selected)
        logits = apply(model, "post", read, read_pos, pages.indexed("post", loc, due))
        carry = [injected, anchor]
        old = state
        state, pred, final = update_dynamic(
            state,
            recurrent,
            logits,
            lanes,
            left,
            widths,
            depth,
            options,
            indices=selected,
            carry=carry,
        )
        injected, anchor = carry
        check = final & old.valid[:, 1]
        tested.scatter_(1, count[:, None], check[:, None])
        accepted.scatter_(
            1, count[:, None], (check & (old.tokens[:, 1] == pred))[:, None]
        )
        output.scatter_(1, count[:, None], pred[:, None])
        count = count + final
    return (
        (*vars(state).values(), injected, anchor),
        output,
        count,
        tested,
        accepted,
        ticks,
    )


def periodic(worker, pages, remaining, tensors):
    model = worker.model
    options = worker.options[2]
    depth = worker.total
    lanes = worker.policy_lanes[2]
    state = CyclicState(*tensors[:-2])
    injected, initial = tensors[-2:]
    pos = (pages.base[:, None] + lanes).clamp_max(worker.max_position)
    positions = torch.cat((pos, pos), 1)
    interval = options["readout_interval"]
    for phase in range(depth):
        plan = plan_cyclic(state, pages.base, lanes, phase, depth)
        if phase % interval == 0:
            fresh = state.valid & state.fresh
            init, injected = prelude(
                model, pages, state.tokens, pos, fresh, 0, injected
            )
            initial = torch.where(fresh[..., None], init, initial)
            joint = torch.cat((injected, injected), 1)
        hidden = torch.cat(
            (
                initial if phase == 0 else state.trusted_hidden,
                torch.where(state.fresh[..., None], initial, state.spec_hidden),
            ),
            1,
        )
        recurrent = apply(
            model, "core", hidden, positions, pages.periodic("core", phase, plan), joint
        )
        final = phase + 1 == depth
        logits = None
        if (phase + 1) % interval == 0 or final:
            logits = apply(
                model,
                "post",
                recurrent,
                positions,
                pages.periodic("post", 0, plan, commit=final),
            )
        updated, _, pred, commits = update_cyclic(
            state, plan, recurrent, logits, lanes, remaining, phase, depth, options
        )
        if final:
            break
        state = updated
    tested = (
        state.valid.roll(-1, 1) & (lanes < len(lanes) - 1) & (lanes < commits[:, None])
    )
    correct = tested & (state.tokens.roll(-1, 1) == pred)
    updated = slide_cyclic(updated, lanes, pred, commits)
    indices = (lanes + commits[:, None]).clamp(max=len(lanes) - 1)
    keep = (updated.valid & ~updated.fresh)[..., None]
    injected = torch.where(keep, gather(injected, indices), 0)
    initial = torch.where(keep, gather(initial, indices), 0)
    return (
        (*vars(updated).values(), injected, initial),
        pred,
        commits,
        tested,
        correct,
        torch.full_like(commits, depth),
    )


def execute(worker, method, params, slots, tensors):
    rows, base, remaining = params.unbind(0)
    pages = Pages(worker, rows, base, slots)
    fn = dynamic if method == 1 else periodic
    return fn(worker, pages, remaining, tensors)


class ReferenceRows(TorchDispatchMode):
    """Only for strict comparisons. Keep the same GEMM row count as AR.

    SGLang may dispatch the BF16 kernel as a custom op or directly via
    aten. Keep the real backend in both cases, including its return dtype.
    """

    def __init__(self, batch):
        super().__init__()
        self.batch = batch

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.ops.aten.mm.default or func._schema.name.endswith(
            "::bf16_gemm_dispatch"
        ):
            x = args[0]
            if x.ndim == 2 and len(x) > self.batch and len(x) % self.batch == 0:
                return torch.cat(
                    [func(part, *args[1:], **kwargs) for part in x.split(self.batch)]
                )
        return func(*args, **kwargs)


class InjectedGraph:
    def __init__(self, worker, method, n, pool):
        self.params = torch.zeros((3, n), device=worker.device, dtype=torch.long)
        self.slots = self.params.new_zeros(n, worker.width)
        self.inputs = tuple(
            x.new_zeros((n, *x.shape)) for x in blank(worker, method, 0)
        )
        stream = torch.cuda.Stream(device=worker.device)
        stream.wait_stream(torch.cuda.current_stream())
        args = (worker, method, self.params, self.slots, self.inputs)
        mode = ReferenceRows(n) if worker.strict else nullcontext()
        with torch.cuda.stream(stream), model_capture_mode(), mode:
            execute(*args)
            execute(*args)
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with (
            model_capture_mode(),
            torch.cuda.graph(self.graph, stream=stream, pool=pool),
            mode,
        ):
            self.outputs = execute(*args)
        torch.cuda.current_stream().wait_stream(stream)

    def replay(self, params, slots, state):
        n = len(slots)
        self.params[:, :n].copy_(params)
        self.params[:, n:].zero_()
        for dst, src in zip((self.slots, *self.inputs), (slots, *state), strict=True):
            dst[:n].copy_(src)
            dst[n:].zero_()
        self.graph.replay()
        carry, *results = self.outputs
        return tuple(x[:n] for x in carry), *(x[:n] for x in results)


def step(worker, pairs, method, on_publish):
    contexts = [c for _, c in pairs]
    for c in contexts:
        if c.method != method:
            # Abandon uncommitted branches only. The last committed output
            # token is the next root and is re-materialized by the new policy.
            c.state = blank(worker, method, c.state[0][0])
            c.method = method
    worker._reserve_slots(contexts)
    state = tuple(
        torch.stack(field) for field in zip(*(c.state for c in contexts), strict=True)
    )
    params = (
        torch.tensor(
            [(c.row, c.length, c.remaining) for c in contexts],
            device="cpu",
            pin_memory=True,
            dtype=torch.long,
        )
        .to(worker.device, non_blocking=True)
        .t()
        .contiguous()
    )
    slots = torch.stack([c.slots for c in contexts])
    graphs = worker.injected_graphs[method]
    graph = next((g for n, g in graphs.items() if n >= len(contexts)), None)
    if graph is not None:
        result = graph.replay(params, slots, state)
    elif os.getenv("SPECVQ_REQUIRE_CUDA_GRAPH") == "1":
        raise RuntimeError("Missing LoopCache graph")
    else:
        result = execute(worker, method, params, slots, state)
    carry, pred, count, tested, correct, ticks = result
    # No tensor returned to the scheduler or kept by a request may alias a
    # graph output. In particular this includes ticks with no emitted token.
    carry = tuple(x.clone() for x in carry)
    pred = pred.clone()
    limit = worker._truncate_at_eos(pred, count, contexts)
    published = worker.lanes[: pred.shape[1]] < limit[:, None]
    counts = torch.stack(
        (limit, (published & tested).sum(1), (published & correct).sum(1), ticks), 1
    )
    out = []
    for i, ((view, c), values) in enumerate(zip(pairs, counts.tolist(), strict=True)):
        c.tick(graph is not None, len(pairs), values[-1])
        c.state = tuple(x[i] for x in carry)
        if values[0]:
            out.append(
                worker._finish_result(
                    view,
                    c,
                    pred[i],
                    values[:3],
                    graph is not None,
                    on_publish,
                    retain_slots=True,
                )
            )
    return out
