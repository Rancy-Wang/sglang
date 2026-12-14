"""One bidirectional pass over the anchor and learned mask slots."""

from contextlib import contextmanager
import torch
from torch.nn.functional import linear

from .drafter import LoopFlowDrafter


def merge_projection(layer, *adapters):
    # Released Ouro inference folds B @ A before rounding to BF16. Build
    # draft-only tensors once, without swapping any target parameter.
    update = torch.cat([a.B.float() @ a.A.float() for a in adapters])
    if update.shape != layer.weight.shape:
        raise ValueError("LoRA projection and native target layout disagree")
    return (layer.weight.float() + update).to(layer.weight.dtype)


class Proposal:
    def __init__(self, target, adapter):
        self.target, self.adapter = target, adapter
        self.ouro = isinstance(adapter, LoopFlowDrafter)
        self.k = adapter.k
        self.projections = []
        if self.ouro:
            for block, a in zip(target.model.layers, adapter.lora, strict=True):
                attention, mlp = block.self_attn, block.mlp
                self.projections.append(
                    (
                        merge_projection(
                            attention.qkv_proj, a["q_proj"], a["k_proj"], a["v_proj"]
                        ),
                        merge_projection(attention.o_proj, a["o_proj"]),
                        merge_projection(
                            mlp.gate_up_proj, a["gate_proj"], a["up_proj"]
                        ),
                        merge_projection(mlp.down_proj, a["down_proj"]),
                    )
                )
        else:
            for block, a in zip(target.layers, adapter.lora, strict=True):
                self.projections.extend(
                    (
                        (block.self_attn.qkv_proj, a["Wqkv"]),
                        (block.self_attn.o_proj, a["proj"]),
                        (block.mlp.gate_up_proj, a["fc"]),
                        (block.mlp.down_proj, a["mlp_proj"]),
                    )
                )
            self.projections.append((target.adapter, adapter.lora_adapter))

    @contextmanager
    def raven_delta(self):
        # Hooks exist only during the synchronous draft warm-up/capture.
        # Graph replay has no hooks and verification always sees the base model.
        handles = []
        try:
            for layer, delta in self.projections:

                def add(module, inputs, output, delta=delta):
                    return output[0] + delta(inputs[0]), output[1]

                handles.append(layer.register_forward_hook(add))
            yield
        finally:
            for handle in handles:
                handle.remove()

    def __call__(self, fb, attention, batch):
        ids = fb.input_ids.view(batch, self.k + 1)
        clean = torch.arange(self.k + 1, device=ids.device).expand_as(ids) == 0
        target = self.target
        depth = target.config.total_ut_steps - 1
        if self.ouro:
            hidden = self.adapter.slot_inputs(
                None, ids, clean, clean.float(), None
            ).flatten(0, 1)
            attention.plane("core", depth)
            for block, (qkv, o, gu, down) in zip(
                target.model.layers, self.projections, strict=True
            ):
                a = block.self_attn
                packed = linear(block.input_layernorm(hidden), qkv)
                q, k, v = packed.split([a.q_size, a.kv_size, a.kv_size], dim=-1)
                q, k = a.rotary_emb.decode(fb.positions, q, k, preserve_key=False)
                output = attention(q, k, v, a.attn[depth])
                hidden = hidden + block.input_layernorm_2(linear(output, o))
                gate_up = linear(block.post_attention_layernorm(hidden), gu)
                hidden = hidden + block.post_attention_layernorm_2(
                    linear(block.mlp.act_fn(gate_up), down)
                )
            hidden = target.model.norm(hidden)
        else:
            from sglang.srt.models.raven import initialize_recurrent_state

            groups = [(depth, 0, len(fb.input_ids), fb, None)]
            # The mask is already in the post-scale input space.
            x = self.adapter.slot_inputs(ids, clean).flatten(0, 1)
            with self.raven_delta():
                attention.plane("pre", 0)
                injected = target._blocks(target.pre, x, fb.positions, groups)
                init = target.config.init_values
                state = initialize_recurrent_state(
                    injected,
                    float(init["std"]),
                    float(init["embed_scale"]),
                    positions=fb.positions,
                    tokens=fb.input_ids,
                    seed=target.recurrent_seed,
                )
                attention.plane("core", depth)
                state = target.advance_recurrent(state, fb.positions, groups, injected)
                attention.plane("post", 0)
                hidden = target.post_hidden(state, fb.positions, groups)
        logits = target.logits_processor(
            fb.input_ids, hidden, target.lm_head, fb
        ).next_token_logits
        logits = logits.view(batch, self.k + 1, -1)
        return logits[:, 1:] if self.ouro else logits[:, : self.k]
