"""TP1 Ouro capture in its own process. Hold target KV only for replay batches."""

import os
import sys
import tempfile
import traceback
from types import SimpleNamespace

import torch

from audit import TARGET
from contract import TAPS


def local_attention(q, k, v, cache, base, slot, phase, teacher=False):
    """[live rows, heads, dim]. Never duplicate the T-row prefix per block."""
    out = torch.empty_like(q)
    for p, ix in phase.items():
        prefix_k, prefix_v = cache[p]
        # Shared prefix followed by a private triangular tail, one row per live token.
        prefix = torch.arange(len(prefix_k), device=q.device)
        limit = base[ix] + (slot[ix] if teacher else 0)
        allowed = prefix[None, :] < limit[:, None]
        owner = torch.arange(len(ix), device=q.device)
        # The same anchor position can appear in two unrelated blocks.
        j = torch.arange(3, device=q.device)
        own = ix[:, None] - slot[ix, None] + j
        active = j <= slot[ix, None] if not teacher else j == slot[ix, None]
        local = torch.zeros((len(ix), len(q) + 1), dtype=torch.bool, device=q.device)
        local[owner[:, None], torch.where(active, own, len(q))] = True
        mask = torch.cat((allowed, local[:, :-1]), -1)
        keys = torch.cat((prefix_k, k), 0)
        values = torch.cat((prefix_v, v), 0)
        out[ix] = torch.nn.functional.scaled_dot_product_attention(
            q[ix].transpose(0, 1)[None],
            keys.transpose(0, 1)[None],
            values.transpose(0, 1)[None],
            attn_mask=mask,
            dropout_p=0.0,
        )[0].transpose(0, 1)
    return out


def _always_active():
    return True


def replay_layers(layers, attn_backend, pos, hidden, fb, *, invariant_linear=False):
    from sglang.srt.model_executor.forward_context import (
        ForwardContext,
        forward_context,
    )

    taps = [hidden]
    with forward_context(
        ForwardContext(attn_backend=attn_backend, use_lcs_v2_linear=invariant_linear)
    ):
        for i in range(2, 46):
            hidden = layers[i](pos, hidden, fb, 0)
            if i in TAPS:
                taps.append(hidden)
    return taps


class Features:
    def __init__(self, *, invariant_linear=False):
        from sglang.benchmark.one_batch import _init_process_global_configs, load_model
        from sglang.srt.models.ouro import OuroForCausalLM
        from sglang.srt.runtime_context import SpawnRanks, publish
        from sglang.srt.server_args import PortArgs, ServerArgs

        OuroForCausalLM.supports_recurrent_execution = False
        args = ServerArgs(
            model_path=str(TARGET),
            trust_remote_code=True,
            dtype="bfloat16",
            attention_backend="triton",
            max_running_requests=1,
            page_size=1,
            disable_overlap_schedule=True,
            disable_radix_cache=True,
            chunked_prefill_size=-1,
            disable_cuda_graph=True,
            context_length=8256,
            max_total_tokens=8256,
            mem_fraction_static=0.25,
            random_seed=42,
            ouro_fused_sandwich=True,
            ouro_decode_profile="optimized",
            enable_fp32_lm_head=True,
        )
        ports = PortArgs.init_new(args)
        publish(args, role="scheduler", ranks=SpawnRanks(world_rank=0, gpu_id=0))
        _init_process_global_configs()
        self.bench, _ = load_model(args, ports, 0, 0)
        model = self.bench.torch_runner.model
        if invariant_linear:
            from sglang.srt.speculative import lcs_utils

            lcs_utils.install(model)
            lcs_utils._active = _always_active
        self.net = model.model
        assert len(self.net.layers) == 48 and model.config.total_ut_steps == 4
        model.set_dflash_layers_to_capture(TAPS)
        self.invariant_linear = invariant_linear
        self.active = False
        self.replay = False
        self.depth0 = {}
        self.prefix = {}

        def stash(i):
            def observe(module, args, out):
                if self.active and args[-1] == 0:
                    self.depth0[i] = out.detach().clone()

            return observe

        def store(i, p):
            def observe(module, args):
                if self.active and self.replay:
                    self.prefix.setdefault(i, {})[p] = tuple(
                        x.detach().reshape(len(x), -1, module.head_dim).clone()
                        for x in args[1:3]
                    )

            return observe

        for i, layer in enumerate(self.net.layers):
            if i in TAPS:
                layer.register_forward_hook(stash(i))
            if 2 <= i <= 45:
                for p in range(1, 4):
                    layer.self_attn.attn[p].register_forward_pre_hook(store(i, p))

    def prefill(self, ids):
        from array import array

        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.sampling.sampling_params import SamplingParams

        assert 2 <= len(ids) <= 8192
        self.bench.clear()
        req = Req(
            rid="ol30",
            origin_input_text="",
            origin_input_ids=array("q", ids),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        req.full_untruncated_fill_ids = req.origin_input_ids
        req.logprob_start_len = -1
        req.extend_end = len(ids)
        self.active = True
        try:
            self.bench.extend([req])
        finally:
            self.active = False
        return torch.cat([self.net.dflash_features[i] for i in TAPS], -1)

    @torch.inference_mode()
    def __call__(self, ids, anchors, h, keep, modes):
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from specforge.algorithms.objectives.lcsh import phases

        self.depth0.clear()
        self.prefix.clear()
        assert set(modes) <= {"d0", "phase", "replay"}
        self.replay = bool({"phase", "replay"}.intersection(modes))
        full = self.prefill(ids)
        assert full.shape == (len(ids), 10240) and full.dtype == torch.bfloat16
        result = {"hidden_states": full.cpu()[None]}
        live = phases(h[0]).masked_fill(~keep[0, :, None], -1)
        row, col = torch.where(live > 0)
        valid = live > 0
        result["lcsh_valid"] = valid[None]
        base = anchors[0, row].cuda()
        slot = col.cuda()
        pos = base + slot
        phase = {
            p: idx.cuda()
            for p in range(1, 4)
            if (idx := torch.where(live[valid] == p)[0]).numel()
        }
        for mode in modes:
            values = full.new_zeros((*valid.shape, 10240))
            if len(row):
                if mode == "d0":
                    taps = [self.depth0[t][pos] for t in TAPS]
                else:
                    hidden = self.depth0[1][pos]

                    def attention(q, k, v, i, *, teacher=mode == "phase"):
                        xs = [x.reshape(len(pos), -1, 128) for x in (q, k, v)]
                        assert xs[0].shape == xs[1].shape == xs[2].shape
                        return local_attention(
                            *xs, self.prefix[i], base, slot, phase, teacher
                        ).flatten(1)

                    fb = SimpleNamespace(
                        lcs_v2_attention=attention, forward_mode=ForwardMode.EXTEND
                    )
                    taps = replay_layers(
                        self.net.layers,
                        self.bench.torch_runner.attn_backend,
                        pos,
                        hidden,
                        fb,
                        invariant_linear=self.invariant_linear,
                    )
                values[valid.cuda()] = torch.cat(taps, -1)
            result[mode] = values.cpu()[None]
        self.prefix.clear()
        self.depth0.clear()
        assert all(x.isfinite().all() for x in result.values())
        return result


def _serve(gpu, requests, replies, log, invariant_linear=False):
    import ctypes
    import signal

    libc = ctypes.CDLL(None, use_errno=True)
    assert libc.prctl(1, signal.SIGTERM, 0, 0, 0) == 0
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    for key in list(os.environ):
        if key in {
            "RANK",
            "LOCAL_RANK",
            "WORLD_SIZE",
            "LOCAL_WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
            "GROUP_RANK",
            "ROLE_RANK",
            "ROLE_WORLD_SIZE",
        } or key.startswith("TORCHELASTIC_"):
            os.environ.pop(key)
    sys.stdout = sys.stderr = log.open("x", buffering=1)
    try:
        with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="ol30-") as tmp:
            os.environ["SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE"] = (
                "file://" + tmp + "/rendezvous"
            )
            capture = Features(invariant_linear=invariant_linear)
            replies.put(True)
            while (job := requests.get()) is not None:
                replies.put(capture(*job))
    except BaseException:
        replies.put(traceback.format_exc())
        raise


class Capture:
    def __init__(self, gpu, log, *, invariant_linear=False):
        ctx = torch.multiprocessing.get_context("spawn")
        self.requests, self.replies = ctx.Queue(1), ctx.Queue(1)
        self.proc = ctx.Process(
            target=_serve,
            args=(gpu, self.requests, self.replies, log, invariant_linear),
        )
        self.proc.start()
        assert self.receive() is True

    def receive(self):
        response = self.replies.get(timeout=1200)
        if isinstance(response, str):
            raise ChildProcessError(response)
        return response

    def capture(self, b, options):
        assert b["input_ids"].shape[0] == 1
        self.requests.put(
            (
                b["input_ids"][0].tolist(),
                b["anchors"],
                b["lcsh_h"],
                b["anchor_keep"],
                options,
            ),
            timeout=60,
        )
        return self.receive()

    def close(self):
        if self.proc.is_alive():
            self.requests.put(None, timeout=60)
        self.proc.join(120)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(60)
        assert self.proc.exitcode == 0
