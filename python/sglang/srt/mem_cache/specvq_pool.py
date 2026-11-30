# SPDX-License-Identifier: Apache-2.0
"""Stable logical timeline slots with shared quantized history and compact HP.

A lane's prefix is never rewritten on demotion. The decoder derives its loop
plane from Timeline ids, and selects quant/HP by absolute query position.
Only committed four-loop slots may be encoded. HP release follows the oldest
active lane, not the newest speculative lane.
"""
from weakref import WeakKeyDictionary
import torch

from sglang.kernels.ops.loopvq.encode import encode_from_hp
from sglang.srt.mem_cache.loopvq_codebook import load_loopvq_codebook
from sglang.srt.mem_cache.timeline_pool import TimelineTokenToKVPool


def quant_end(position, prefix=64, recent=256):
    return max(prefix, (position - recent) // 8 * 8)


class SpecVQPool(TimelineTokenToKVPool):
    specvq_enabled = True
    # Deliberately not loopvq_enabled: the page8 allocator/scheduler hooks must
    # never see logical branch ids as standalone LoopVQ physical page ids.
    loopvq_enabled = False

    def __init__(self, size, *, codebook_path, v_codebook_path, tp_rank, tp_size,
                 max_req_slots, hp_prefix_tokens, hp_recent_tokens,
                 residual_bits, residual_layout, **kwargs):
        if residual_bits and residual_layout != 'page-head':
            raise ValueError('Optimized SpecVQ+ requires page-head residual layout')
        self.paged_residual = 2 if residual_bits else 0
        if kwargs['recurrent_config'].total_ut_steps != 4:
            raise ValueError('SpecVQ requires R4 joint codebooks')
        self.base_layers = kwargs['recurrent_config'].num_hidden_layers
        self.quant_size = ((size + 8) // 8) * 8 if residual_bits else size + 1
        self.hp_prefix_tokens, self.hp_recent_tokens = hp_prefix_tokens, hp_recent_tokens
        # Reserve an explicit unchunked prefill workspace plus bounded lane tails.
        self.hp_size = 1 + 4096 + max_req_slots * (hp_prefix_tokens + hp_recent_tokens + 32)
        self.residual_bits = residual_bits
        self.histories = WeakKeyDictionary()
        for kind, path in (('k', codebook_path), ('v', v_codebook_path)):
            book = load_loopvq_codebook(path, layer_num=4 * self.base_layers,
                head_num=kwargs['head_num'], head_dim=kwargs['head_dim'],
                device=kwargs['device'], tp_rank=tp_rank, tp_size=tp_size)
            if residual_bits:
                book.cb16 = book.cb16.to(torch.bfloat16)
            setattr(self, kind + '_book', book)
        super().__init__(size, fixed_depth_slots=True, **kwargs)
        self.hp_map = torch.zeros(size + 1, dtype=torch.int64, device=self.device)
        self.reset_hp()

    def _create_buffers_normal(self):
        shape = (4 * self.base_layers, self.hp_size, self.head_num, 128)
        self.hp_k = torch.empty(shape, dtype=torch.bfloat16, device=self.device)
        self.hp_v = torch.empty_like(self.hp_k)
        self.hp_k[:, 0].zero_()
        self.hp_v[:, 0].zero_()
        shape = (self.base_layers, self.quant_size, self.head_num, 32)
        self.k_indices = torch.zeros(shape, dtype=torch.uint8, device=self.device)
        self.v_indices = torch.zeros_like(self.k_indices)
        if self.residual_bits:
            shape = (4 * self.base_layers, self.quant_size, self.head_num)
            self.k_residual = torch.empty((*shape, 64), dtype=torch.uint8, device=self.device)
            self.v_residual = torch.empty_like(self.k_residual)
            self.k_residual_scale = torch.empty((*shape, 4), dtype=torch.float16, device=self.device)
            self.v_residual_scale = torch.empty_like(self.k_residual_scale)
        # Generic memory bookkeeping only; no ordinary MHA kernel may read these.
        self.k_buffer, self.v_buffer = list(self.hp_k.unbind()), list(self.hp_v.unbind())

    def get_kv_size_bytes(self):
        result = []
        for kind in ('k', 'v'):
            book = getattr(self, kind + '_book')
            tensors = [getattr(self, 'hp_' + kind), getattr(self, kind + '_indices'),
                       book.cb16, book.cb16_enc]
            if self.residual_bits:
                tensors += [getattr(self, kind + '_residual'), getattr(self, kind + '_residual_scale')]
            result.append(sum(t.numel() * t.element_size() for t in tensors))
        return tuple(result)

    def reset_hp(self):
        self.hp_map.zero_()
        self.free_hp = torch.arange(1, self.hp_size, device=self.device, dtype=torch.int64)
        self.histories.clear()

    def reserve_hp(self, logical):
        n = len(logical)
        if n > len(self.free_hp):
            raise RuntimeError(f'SpecVQ HP capacity exhausted: need {n}, available {len(self.free_hp)}; '
                               'unchunked prefill exceeds the reserved workspace')
        self.hp_map[logical] = self.free_hp[:n]
        self.free_hp = self.free_hp[n:]

    def release_hp(self, logical):
        physical = self.hp_map[logical]
        physical = physical[physical != 0]
        self.free_hp = torch.cat((self.free_hp, physical))
        self.hp_map[logical] = 0

    def set_kv_buffer(self, layer, loc_info, cache_k, cache_v, *args, **kwargs):
        from sglang.kernels.ops.loopvq.specvq import write
        write(cache_k, cache_v, self, layer.layer_id, loc_info)

    def prepare_history(self, req, committed, min_position, max_position):
        """Called before graph replay, on the single execution stream.

        committed is a CPU sequence containing only complete target slots.
        Encode far enough for the newest lane, retain HP for the oldest lane.
        """
        prefix = self.hp_prefix_tokens
        encode_end = quant_end(max_position, prefix, self.hp_recent_tokens)
        release_end = quant_end(min_position, prefix, self.hp_recent_tokens)
        encoded, released = self.histories.get(req, (prefix, prefix))
        if encode_end > max(prefix, len(committed)):
            raise RuntimeError('SpecVQ attempted to encode uncommitted branch KV')
        if encode_end > encoded:
            dst = torch.tensor(committed[encoded:encode_end], dtype=torch.int64, device=self.device)
            src = self.hp_map[dst]
            if torch.any(src == 0).item():
                raise RuntimeError('SpecVQ encoded a released or unmaterialized HP slot')
            valid = torch.ones_like(dst, dtype=torch.bool)
            for kind in ('k', 'v'):
                hp, book = getattr(self, 'hp_' + kind), getattr(self, kind + '_book')
                indices = getattr(self, kind + '_indices')
                encode_from_hp(hp, book.cb16_enc, indices, src, dst, valid, paged=self.paged_residual)
                if self.residual_bits:
                    from sglang.kernels.ops.loopvq.residual_encode import encode_residual_from_hp
                    encode_residual_from_hp(hp, indices, book.cb16,
                        getattr(self, kind + '_residual'), getattr(self, kind + '_residual_scale'),
                        src, dst, valid, paged=self.paged_residual)
            encoded = encode_end
        if release_end > released:
            ids = torch.tensor(committed[released:release_end], dtype=torch.int64, device=self.device)
            self.release_hp(ids)
            released = release_end
        self.histories[req] = encoded, released
