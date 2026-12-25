"""Selective shallow KV adapted from LoopCache batching/routing.py (MIT)."""

import torch


def routed_depths(gate, phase, depth):
    """Static graph-time routing. The tag write still runs at every phase."""
    ahead, behind = gate
    return tuple(
        d
        for d in range(depth)
        if (ahead and d - phase >= ahead) or (behind and phase - d >= behind)
    )


class RoutedKV:
    def __init__(self, pool, request_rows, max_requests, width, options):
        self.width = width
        self.depth = pool.repeats
        self.request_rows = request_rows
        self.gate = options["draft_full_gate"] or (1, 1)
        self.pools = []
        for layer in range(options["draft_full_layers"]):
            sample = pool.get_key_buffer(layer)
            size = (self.depth + 1) * width
            keys = sample.new_zeros(
                (request_rows + max_requests, sample.shape[1], size, sample.shape[2])
            )
            tags = torch.full(
                (len(keys), size),
                -1,
                device=sample.device,
                dtype=torch.long,
            )
            self.pools.append((keys, torch.zeros_like(keys), tags))

    def clear(self, row):
        for _, _, tags in self.pools:
            tags[row].fill_(-1)

    def bank_rows(self, request_rows):
        # Distinct discard rows prevent index_copy races, including invalidate.
        padding = self.request_rows + torch.arange(
            len(request_rows), device=request_rows.device
        )
        return torch.where(request_rows != 0, request_rows, padding)

    def invalidate(self, rows, cut):
        rows = self.bank_rows(rows)
        for _, _, bank in self.pools:
            tags = bank[rows]
            tags.masked_fill_(tags >= cut[:, None], -1)
            bank.index_copy_(0, rows, tags)

    def apply(self, out, attention, layer, query, k, v, cache_k, cache_v):
        if layer >= len(self.pools):
            return out
        meta = attention.meta
        width = self.width
        lanes = torch.arange(width, device=query.device)
        positions = meta.base[:, None] + lanes
        rows = self.bank_rows(meta.request_rows)
        key_bank, value_bank, tag_bank = self.pools[layer]
        keys, values, tags = key_bank[rows], value_bank[rows], tag_bank[rows]
        ring = positions % width
        index = torch.where(
            meta.spec,
            meta.spec_depth * width + ring,
            self.depth * width + lanes,
        )
        shape = (len(rows), keys.shape[1], width, keys.shape[-1])
        expanded = index[:, None, :, None].expand(shape)
        sk, sv = (tensor[:, 1].transpose(1, 2) for tensor in (k, v))
        tk, tv = (tensor[:, 0].transpose(1, 2) for tensor in (k, v))
        keys.scatter_(2, expanded, sk)
        values.scatter_(2, expanded, sv)
        tags.scatter_(1, index, torch.where(meta.spec, positions, -1))
        key_bank.index_copy_(0, rows, keys)
        value_bank.index_copy_(0, rows, values)
        tag_bank.index_copy_(0, rows, tags)

        gate = self.gate if isinstance(self.gate[0], int) else self.gate[layer]
        depths = routed_depths(gate, meta.phase, self.depth)
        if not depths:
            return out
        trusted_count = meta.trusted.long().sum(1)
        trusted = positions < (meta.base + trusted_count)[:, None]
        fallback_k = torch.where(trusted[:, None, :, None], tk, sk)
        fallback_v = torch.where(trusted[:, None, :, None], tv, sv)
        common = meta.mask | (
            trusted[:, None, :] & (positions[:, None, :] < positions[:, :, None])
        )
        for depth in depths:
            selected = meta.spec & (meta.spec_depth == depth)
            indices = depth * width + ring
            available = tags.gather(1, indices) == positions
            source = indices[:, None, :, None].expand(shape)
            tail_k = torch.where(
                available[:, None, :, None], keys.gather(2, source), fallback_k
            )
            tail_v = torch.where(
                available[:, None, :, None], values.gather(2, source), fallback_v
            )
            boundary = meta.base + trusted_count if depth <= meta.phase else meta.base
            ends = torch.minimum(positions, boundary[:, None]) - 1
            mask = (
                selected[:, :, None]
                & (positions[:, None, :] > ends[:, :, None])
                & (positions[:, None, :] <= positions[:, :, None])
                & (available[:, None, :] | common)
            )
            ends = torch.where(selected, ends, -1)
            own = attention.attend_spec(
                query,
                cache_k,
                cache_v,
                ends,
                tail_k,
                tail_v,
                mask,
                attention.planes[depth],
            )
            out = torch.where(selected[:, None, :, None], own, out)
        return out
