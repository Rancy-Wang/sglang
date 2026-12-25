"""Attention bindings for models with an input block and target coda."""

import torch
from sglang.kernels.ops.attention.loopcache_attention import (
    IndexedView,
    exact_trusted,
    loopcache_shared_prefix,
)

from .attention import _store_trusted


class Pages:
    def __init__(self, worker, rows, base, slots):
        self.pool = worker.model_runner.token_to_kv_pool
        self.maps = self.pool.timeline.maps
        self.table = worker.request_map
        self.rows, self.base, self.slots = rows, base, slots
        self.splits = worker.decode_splits
        self.window = worker.window
        self.strict = worker.strict
        self.options = worker.options[2]

    def view(self, role, depths, end):
        return IndexedView(
            self.table,
            self.rows,
            self.base,
            self.slots,
            self.maps[role],
            depths,
            end,
            self.splits,
            self.window,
        )

    def indexed(self, role, indices, active, depths=None):
        """For M1, each lane sees the prefix through its own depth only."""
        if depths is None:
            depths = torch.zeros_like(indices)
        depths = torch.where(active, depths, 0)
        end = torch.where(active, self.base[:, None] + indices + 1, 0)
        view = self.view(role, depths, end)
        logical = self.slots.gather(1, indices)
        locations = self.maps[role][depths, torch.where(active, logical, 0)].flatten()
        pool = self.pool

        def attend(q, k, v, layer):
            d = layer.qk_head_dim
            pool.set_kv_buffer(
                layer,
                locations,
                k.view(-1, layer.tp_k_head_num, d),
                v.view(-1, layer.tp_v_head_num, d),
            )
            y = view.decode(
                q.view(-1, layer.tp_q_head_num, d),
                pool.get_key_buffer(layer.layer_id),
                pool.get_value_buffer(layer.layer_id),
                getattr(layer, "dory_window", 0),
                layer.scaling,
            )
            return y.flatten(1)

        return attend

    def periodic(self, role, phase, plan, *, commit=False):
        """Match periodic attention with no writes for draft-only coda calls."""
        write = role == "core" or commit
        batch, width = plan.trusted.shape
        plane = self.maps[role][phase]
        trusted, spec = plan.trusted, plan.spec
        pos = plan.positions[:, :width]
        if write:
            ends = torch.cat((torch.where(trusted, pos, -1), plan.ends), 1)
            mask = torch.cat((torch.zeros_like(plan.mask), plan.mask), 1)
        else:
            # Before the last loop, post may only read the verified prefix
            # and the in-register projected rows of this readout. Prefer the
            # trusted half for ancestors and the lane itself for the diagonal.
            active = torch.cat((trusted, spec), 1)
            primary = torch.cat((trusted, spec & ~trusted), 1)
            ends = torch.where(active, self.base[:, None] - 1, -1)
            earlier = plan.positions[:, None, :] < plan.positions[:, :, None]
            diagonal = torch.eye(width * 2, device=pos.device, dtype=torch.bool)
            mask = active[:, :, None] & ((earlier & primary[:, None, :]) | diagonal)
        exact = None
        if write and self.strict:
            exact = self.view(
                role, torch.full_like(pos, phase), torch.where(trusted, pos + 1, 0)
            )
        slots = self.slots[:, :width].contiguous()
        pool = self.pool

        def attend(q, k, v, layer):
            ck = pool.get_key_buffer(layer.layer_id)
            cv = pool.get_value_buffer(layer.layer_id)
            d, h, kv = layer.qk_head_dim, layer.tp_q_head_num, layer.tp_k_head_num
            window = getattr(layer, "dory_window", 0)
            if write:
                _store_trusted[(batch * width, (kv * d + 255) // 256)](
                    k,
                    v,
                    ck,
                    cv,
                    slots,
                    trusted,
                    plane,
                    k.stride(0),
                    v.stride(0),
                    kv * d,
                    width,
                    256,
                )
            query = q.view(batch, 2 * width, h, d)
            keys, values = (x.view(batch, 2 * width, kv, d) for x in (k, v))
            start = width if write else 0
            result = loopcache_shared_prefix(
                query.transpose(1, 2),
                ck,
                cv,
                ends,
                keys[:, start:].transpose(1, 2),
                values[:, start:].transpose(1, 2),
                mask,
                self.table,
                self.rows,
                self.base,
                slots,
                plane,
                window_size=window,
                split_size=self.options["split_size"],
            ).transpose(1, 2)
            if exact is not None:
                result[:, :width].copy_(
                    exact_trusted(
                        query[:, :width],
                        keys[:, :width],
                        values[:, :width],
                        ck,
                        cv,
                        self.table,
                        self.rows,
                        None,
                        None,
                        layer.scaling,
                        window,
                        indexed=exact,
                    )
                )
            return result.reshape(batch * width * 2, h * d)

        return attend
