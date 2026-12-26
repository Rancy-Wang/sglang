"""Inkling2 interleaved experts with BF16 activations on Ampere.

The SM90/SM120 upstream packers use instruction-specific layouts. Keep NVFP4
in checkpoint order for W4A16 and expand MXFP8 once, without a global model
quantization override. Activation-quantized FP4/FP8 is a different execution mode.
"""

import torch
import torch.nn.functional as F
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from sglang.srt.models.inkling_common.kernels.inkling2 import expert_linear
from torch import nn


def codebook(device):
    positive = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    return torch.tensor(
        positive + tuple(-v for v in positive), dtype=torch.float32, device=device
    )


def expert_shard(name, tensor, rank, size):
    if name.endswith(("_amax", "_denominator")):
        return tensor
    dim = 1 if name.startswith("w13_") else 2
    # TP8 splits d24's 1152-wide MXFP8 down projection halfway through a
    # group. Duplicate the exponent for both halves before sharding.
    if (
        name == "w2_weight_scale"
        and tensor.dtype == torch.uint8
        and tensor.shape[2] % size
    ):
        tensor = tensor.repeat_interleave(2, dim=2)
    if tensor.ndim != 3 or tensor.shape[dim] % size:
        raise ValueError(f"Cannot shard {name} {tensor.shape} across {size} ranks")
    return tensor.chunk(size, dim=dim)[rank]


def unpack_nvfp4(weight, scales, table):
    # Low nibble represents the first feature. Multiplication precedes BF16 rounding.
    pair = torch.stack((weight & 15, weight >> 4), -1).flatten(-2)
    return (
        (table[pair.long()].unflatten(-1, (-1, 16)) * scales[..., None])
        .flatten(-2)
        .bfloat16()
    )


def decode_expert(parts, name, shape, storage, device, table):
    """Convert bounded row groups and leave only local tensors resident."""
    w = parts.pop(name)
    scale = parts.pop(name + "_scale", None)
    if w.dtype == torch.bfloat16:
        if scale is not None or tuple(w.shape) != shape:
            raise ValueError(f"Unexpected BF16 shape or scales for {name}")
        return w.to(device).contiguous(), None
    fp4 = w.dtype == torch.uint8
    block = 16 if fp4 else 32
    if (not fp4 and w.dtype != torch.float8_e4m3fn) or scale is None:
        raise ValueError(f"Unsupported Inkling2 expert {name} dtype or missing scale")
    expected = (*shape[:2], shape[2] // (2 if fp4 else 1))
    if not fp4 and shape[2] % 32 and shape[2] % 16 == 0:
        block = 16
    if tuple(w.shape) != expected or tuple(scale.shape) != (
        *shape[:2],
        shape[2] // block,
    ):
        raise ValueError(
            f"Expert metadata mismatch for {name}: {w.shape}, {scale.shape}, {shape}"
        )
    if fp4:
        amax = parts.pop(name + "_amax").to(device).float()
        denominator = parts.pop(name + "_outer_scale_denominator").to(device).float()
        if (
            amax.shape != (shape[0],)
            or denominator.numel() != 1
            or not 0 < denominator.item() < float("inf")
            or not (amax.isfinite() & (amax >= 0)).all()
            or scale.dtype != torch.float8_e4m3fn
        ):
            raise ValueError(f"Invalid NVFP4 global scales for {name}")
        factors = scale.to(device).float() * (amax / denominator)[:, None, None]
        if not factors.isfinite().all():
            raise ValueError(f"Invalid NVFP4 block scales for {name}")
        if storage == "w4a16":
            return w.to(device).contiguous(), factors.contiguous()
    elif scale.dtype != torch.uint8 or (scale == 255).any():
        raise ValueError(f"Invalid MXFP8 scale for {name}")
    out = torch.empty(shape, device=device, dtype=torch.bfloat16)
    for start in range(0, shape[0], 4):
        sl = slice(start, start + 4)
        tile = w[sl].to(device)
        if fp4:
            out[sl] = unpack_nvfp4(tile, factors[sl], table)
        else:
            exponent = scale[sl].to(device).float() - 127
            out[sl] = (
                tile.float().unflatten(-1, (-1, block)) * exponent.exp2()[..., None]
            ).flatten(-2)
    return out, None


class Inkling2MoE(nn.Module):
    def __init__(self, config, tp, storage):
        super().__init__()
        self.tp = tp
        self.storage = storage
        self.cfg = config
        self.gate = nn.Linear(config.hidden_size, config.n_routed_experts, bias=True)
        self.gate.bias.data = self.gate.bias.data.float()
        self.register_buffer("lut", codebook(self.gate.weight.device), persistent=False)
        for name in ("w13_weight", "w2_weight"):
            self.register_parameter(
                name, nn.Parameter(torch.empty(0), requires_grad=False)
            )
            self.register_buffer(name + "_scale", None, persistent=False)

    def install(self, parts):
        cfg = self.cfg
        h = cfg.hidden_size
        mid = cfg.intermediate_size // self.tp
        for name, n, k in (("w13_weight", 2 * mid, h), ("w2_weight", h, mid)):
            w, s = decode_expert(
                parts,
                name,
                (cfg.n_routed_experts, n, k),
                self.storage,
                self.lut.device,
                self.lut,
            )
            param = getattr(self, name)
            if param.numel():
                raise RuntimeError("Inkling2 expert hot reload requires a fresh runner")
            param.data = w
            setattr(self, name + "_scale", s)
        if parts:
            raise ValueError(f"Unexpected expert tensors: {list(parts)}")

    def forward(self, x):
        cfg = self.cfg
        prob = F.linear(x.float(), self.gate.weight.float()).sigmoid()
        ids = (
            (prob + self.gate.bias)
            .topk(cfg.num_experts_per_tok, sorted=False)
            .indices.sort()
            .values
        )
        scores = prob.gather(1, ids)
        scores = scores * (
            cfg.route_scale / scores.sum(-1, keepdim=True).clamp_min(1e-20)
        )
        block = 16 if x.shape[0] < 256 else 32
        aligned = moe_align_block_size(ids.int(), block, cfg.n_routed_experts)
        gu = expert_linear(
            x,
            self.w13_weight,
            self.w13_weight_scale,
            self.lut,
            aligned,
            ids.numel(),
            cfg.num_experts_per_tok,
            block,
        )
        gate, up = gu.float().unflatten(-1, (-1, 2)).unbind(-1)
        activation = gate.sigmoid()
        if cfg.mlp_gate_softcap:
            gate = cfg.mlp_gate_softcap * (gate / cfg.mlp_gate_softcap).tanh()
        if cfg.mlp_up_softcap:
            up = cfg.mlp_up_softcap * (up / cfg.mlp_up_softcap).tanh()
        act = (gate * activation * up).bfloat16()
        down = expert_linear(
            act,
            self.w2_weight,
            self.w2_weight_scale,
            self.lut,
            aligned,
            ids.numel(),
            1,
            block,
        )
        output = (down.float().view(*ids.shape, -1) * scores[..., None]).sum(1)
        if self.tp > 1:
            output = tensor_model_parallel_all_reduce(output)
        return output.bfloat16()
