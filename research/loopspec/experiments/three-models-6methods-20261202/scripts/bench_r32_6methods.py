import os
import sys
import gc
import time
import json
import math
import argparse
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

OUT_ROOT = "/homes/ruoxi07/experiments/three-models-6methods-20261202"
MODELS_ROOT = "/homes/ruoxi07/models"
LOOPCACHE_REPO = "/homes/ruoxi07/repo/LoopCache-official"
LB_SCRIPTS = "/homes/ruoxi07/experiments/loopburst-20261201/scripts"
THIS_SCRIPTS = os.path.join(OUT_ROOT, "scripts")

sys.path.insert(0, LOOPCACHE_REPO)
sys.path.insert(0, LB_SCRIPTS)
sys.path.insert(0, os.path.join(LB_SCRIPTS, "r32_ref"))
sys.path.insert(0, THIS_SCRIPTS)

device = "cuda:0"
dtype = torch.bfloat16
SINK = 8
PAGE_SIZE = 16
LOCAL_WIN = 64
TOP_P = 12


@triton.jit
def _r32_dflash_merge_noncausal_gqa_kernel(
    PartOut, PartLse, Q, NoiseK, NoiseV, Out,
    stride_po_b, stride_po_q, stride_po_h, stride_po_s, stride_po_d,
    stride_pl_b, stride_pl_q, stride_pl_h, stride_pl_s,
    stride_qb, stride_qq, stride_qh, stride_qd,
    stride_nk_b, stride_nk_h, stride_nk_t, stride_nk_d,
    stride_ob, stride_oq, stride_oh, stride_od,
    Q_ROWS: tl.constexpr, H_Q: tl.constexpr, GQA: tl.constexpr, NUM_SPLITS: tl.constexpr,
    BLOCK_SZ: tl.constexpr, D_HEAD: tl.constexpr, SM_SCALE: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    qh = tl.program_id(1).to(tl.int64)
    q = qh // H_Q
    h = qh % H_Q
    hk = h // GQA
    if q >= Q_ROWS:
        return
    offs_d = tl.arange(0, D_HEAD)
    offs_s = tl.arange(0, NUM_SPLITS)
    lse_vec = tl.load(PartLse + b * stride_pl_b + q * stride_pl_q + h * stride_pl_h + offs_s * stride_pl_s)
    m_pfx = tl.max(lse_vec, axis=0)
    has_pfx = m_pfx > -1e30
    l_pfx = tl.sum(tl.where(lse_vec > -1e30, tl.exp(lse_vec - m_pfx), 0.0), axis=0)
    acc_pfx = tl.zeros([D_HEAD], dtype=tl.float32)
    if has_pfx:
        for s in tl.static_range(NUM_SPLITS):
            ws = tl.load(PartLse + b * stride_pl_b + q * stride_pl_q + h * stride_pl_h + s * stride_pl_s)
            al = tl.where(ws > -1e30, tl.exp(ws - m_pfx), 0.0)
            vo = tl.load(PartOut + b * stride_po_b + q * stride_po_q + h * stride_po_h + s * stride_po_s + offs_d * stride_po_d)
            acc_pfx += al * vo
    else:
        m_pfx = -1e38
        l_pfx = 0.0

    qv = tl.load(Q + b * stride_qb + q * stride_qq + h * stride_qh + offs_d * stride_qd).to(tl.float32) * SM_SCALE
    tn = tl.arange(0, BLOCK_SZ)
    kn = tl.load(NoiseK + b * stride_nk_b + hk * stride_nk_h + tn[:, None] * stride_nk_t + offs_d[None, :] * stride_nk_d).to(tl.float32)
    vn = tl.load(NoiseV + b * stride_nk_b + hk * stride_nk_h + tn[:, None] * stride_nk_t + offs_d[None, :] * stride_nk_d).to(tl.float32)
    scn = tl.where(tn < BLOCK_SZ, tl.sum(qv[None, :] * kn, axis=1), -1e38)
    m_n = tl.max(scn, axis=0)
    m_all = tl.maximum(m_pfx, m_n)
    al_pfx = tl.where(has_pfx, tl.exp(m_pfx - m_all), 0.0)
    pn = tl.exp(scn - m_all)
    l_all = l_pfx * al_pfx + tl.sum(pn, axis=0)
    acc_all = acc_pfx * al_pfx + tl.sum(pn[:, None] * vn, axis=0)
    tl.store(Out + b * stride_ob + q * stride_oq + h * stride_oh + offs_d * stride_od, (acc_all / tl.maximum(l_all, 1e-20)).to(tl.bfloat16))


@triton.jit
def _r32_dflash_commit_ctx_kv_kernel(
    CtxK, CtxV, DfPfxK, DfPfxV, OldLens, NAcc,
    stride_ck_l, stride_ck_b, stride_ck_h, stride_ck_t, stride_ck_d,
    stride_pk_l, stride_pk_b, stride_pk_h, stride_pk_n, stride_pk_d,
    D_HEAD: tl.constexpr,
):
    dl = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    h = tl.program_id(2).to(tl.int64)
    n_acc = tl.load(NAcc + b).to(tl.int64)
    if n_acc <= 0:
        return
    ol = tl.load(OldLens + b).to(tl.int64)
    offs_d = tl.arange(0, D_HEAD)
    ck_base = CtxK + dl * stride_ck_l + b * stride_ck_b + h * stride_ck_h
    cv_base = CtxV + dl * stride_ck_l + b * stride_ck_b + h * stride_ck_h
    pk_base = DfPfxK + dl * stride_pk_l + b * stride_pk_b + h * stride_pk_h
    pv_base = DfPfxV + dl * stride_pk_l + b * stride_pk_b + h * stride_pk_h
    for t in range(n_acc):
        kv = tl.load(ck_base + t * stride_ck_t + offs_d * stride_ck_d)
        vv = tl.load(cv_base + t * stride_ck_t + offs_d * stride_ck_d)
        tl.store(pk_base + (ol + t) * stride_pk_n + offs_d * stride_pk_d, kv)
        tl.store(pv_base + (ol + t) * stride_pk_n + offs_d * stride_pk_d, vv)


def measure_loopcache_r32(model_kind, model_path, cfgs_prompts, gen_len=128):
    """Phase A: measure LoopCache-official LoopSpec (method=1) & LoopCache (method=2) with clean 80GB VRAM."""
    from loopcache.batching import load_batch_model, generate_batch
    from loopcache.batching.dynamic import DynamicDecoder
    from loopcache.batching.decoder import CyclicDecoder
    from loopcache.config import resolve_config

    lc_name = "raven-llama-3.2" if model_kind == "raven" else "huginn-3.5b"
    out = {"LoopSpec": {}, "LoopCache": {}}
    print(f"\n=== Phase A: LoopCache-official M1 (LoopSpec) & M2 (LoopCache) on {lc_name} ===", flush=True)

    @torch.inference_mode()
    def _stats_m1(bm, p_ids):
        cfg = resolve_config(lc_name, method=1, length=max(map(len, p_ids)), profile="tuned")
        with bm.attention_context():
            prep = bm.prepare_batch(p_ids, gen_len, 1234, 512)
        dec = DynamicDecoder(bm, prep, gen_len, cfg["options"], ())
        bm._batch_engine = dec
        try:
            B = len(p_ids)
            n_ticks, spec_acc, spec_dr = 0, 0, 0
            while not bool(dec.finished.all()) and n_ticks < (gen_len + 4) * bm.total_depth:
                prev_cnt = dec.count.clone()
                prev_fin = dec.finished.clone()
                prev_have_ch = (dec.valid & ~dec.finished[:, None])[:, 1].clone()
                prev_ch = dec.tokens[:, 1].clone()
                dec.cycle()
                n_ticks += 1
                commits = dec.count - prev_cnt
                for b in range(B):
                    if commits[b] == 1 and not bool(prev_fin[b]):
                        if bool(prev_have_ch[b]):
                            spec_dr += 1
                            if dec.output[b, prev_cnt[b]] == prev_ch[b]:
                                spec_acc += 1
            decoded = int((dec.count - 1).sum().item())
            return round((bm.total_depth * decoded) / max(1, B * n_ticks), 3), round(spec_acc / max(1, spec_dr), 4)
        finally:
            bm._batch_engine = None

    @torch.inference_mode()
    def _stats_m2(bm, p_ids):
        cfg = resolve_config(lc_name, method=2, length=max(map(len, p_ids)), profile="tuned")
        with bm.attention_context():
            prep = bm.prepare_batch(p_ids, gen_len, 1234, 512)
        dec = CyclicDecoder(bm, prep, gen_len, cfg["options"], ())
        bm._batch_engine = dec
        try:
            B = len(p_ids)
            n_cycles, spec_acc, spec_dr = 0, 0, 0
            orig_tick = dec.tick
            drafted_in_cyc = [0]

            def _wrapped_tick(phase):
                if phase < dec.depth - 1:
                    old_toks = dec.tokens.clone()
                    old_val = (dec.valid & ~dec.finished[:, None]).clone()
                    orig_tick(phase)
                    new_val = dec.valid & ~dec.finished[:, None]
                    created = (new_val & ~old_val)[:, 1:].sum().item()
                    replaced = ((new_val & old_val) & (dec.tokens != old_toks))[:, 1:].sum().item()
                    drafted_in_cyc[0] += int(created + replaced)
                else:
                    prev_cnt = dec.count.clone()
                    prev_fin = dec.finished.clone()
                    old_val = (dec.valid & ~dec.finished[:, None]).clone()
                    orig_tick(phase)
                    commits = dec.count - prev_cnt
                    acc_cyc = int((commits - (~prev_fin).long()).clamp(min=0).sum().item())
                    ver_b = torch.where(commits > 0, old_val[:, 1:].long().sum(1), torch.zeros_like(commits))
                    drafted_in_cyc[0] = max(drafted_in_cyc[0], max(acc_cyc, int(ver_b.sum().item())))

            dec.tick = _wrapped_tick
            while not bool(dec.finished.all()) and n_cycles < gen_len + 4:
                prev_cnt = dec.count.clone()
                prev_fin = dec.finished.clone()
                drafted_in_cyc[0] = 0
                dec.cycle()
                n_cycles += 1
                commits = dec.count - prev_cnt
                acc_cyc = int((commits - (~prev_fin).long()).clamp(min=0).sum().item())
                spec_acc += acc_cyc
                spec_dr += max(acc_cyc, drafted_in_cyc[0])
            decoded = int((dec.count - 1).sum().item())
            return round(decoded / max(1, B * n_cycles), 3), round(spec_acc / max(1, spec_dr), 4)
        finally:
            bm._batch_engine = None

    for mth_num, mth_lbl, stats_fn in ((1, "LoopSpec", _stats_m1), (2, "LoopCache", _stats_m2)):
        oom_hit_L = set()
        for Lp, bs_list, prompts in cfgs_prompts:
            for B in bs_list:
                key = f"{Lp}_{B}"
                if Lp in oom_hit_L:
                    out[mth_lbl][key] = {"oom": True}
                    continue
                p_ids = [prompts[b % 4] for b in range(B)]
                gc.collect(); torch.cuda.empty_cache()
                try:
                    bm = load_batch_model(lc_name, model_path, devices=[device], batch_size=B, dtype=dtype)
                    _ = generate_batch(bm, p_ids, min(16, gen_len), method=mth_num, profile="tuned", prefill_chunk=512)
                    r = generate_batch(bm, p_ids, gen_len, method=mth_num, profile="tuned", prefill_chunk=512)
                    tok_s = round(float(r["decode_tokens_per_second"]), 2)
                    gamma, ar = stats_fn(bm, p_ids)
                    out[mth_lbl][key] = {"tok_s": tok_s, "gamma": gamma, "accept_rate": ar}
                    print(f"  [{mth_lbl:9s} {model_kind} L={Lp} B={B:2d}] tok/s={tok_s:7.2f} | tau={gamma:6.3f} | acc={ar*100:5.1f}%", flush=True)
                    del bm
                except torch.cuda.OutOfMemoryError:
                    oom_hit_L.add(Lp)
                    out[mth_lbl][key] = {"oom": True}
                    print(f"  [{mth_lbl:9s} {model_kind} L={Lp} B={B:2d}] OOM", flush=True)
                gc.collect(); torch.cuda.empty_cache()
    return out


class MergedFGBlock:
    def __init__(self, wqkv, wproj, wfc, wmlp_proj, norm_1, norm_2, norm_3=None, norm_4=None, qk_bias=None, chunks=None):
        self.wqkv = wqkv
        self.wproj = wproj
        self.wfc = wfc
        self.wmlp_proj = wmlp_proj
        self.norm_1 = norm_1
        self.norm_2 = norm_2
        self.norm_3 = norm_3
        self.norm_4 = norm_4
        self.qk_bias = qk_bias
        self.chunks = chunks


def load_r32_floodgate_weights(model_kind, e):
    sd = torch.load(os.path.join(OUT_ROOT, "checkpoints", f"floodgate_{model_kind}", "lora.pt"), map_location="cpu")
    scale = float(sd["alpha"]) / float(sd["rank"])
    lora = sd["lora"]

    def _merge_blks(blks, pfx):
        out = []
        for idx, blk in enumerate(blks):
            a = blk.attn
            def _m(base_w, tag):
                A = lora[f"{pfx}.{idx}.{tag}.A"].to(device).float()
                B = lora[f"{pfx}.{idx}.{tag}.B"].to(device).float()
                return (base_w.float() + scale * (B @ A)).to(dtype)

            wqkv = _m(a.Wqkv.weight.data, "qkv")
            wproj = _m(a.proj.weight.data, "proj")
            lins = [m for m in blk.mlp.modules() if isinstance(m, torch.nn.Linear)]
            wfc = _m(lins[0].weight.data, "mlp0")
            wmlp_p = _m(lins[1].weight.data, "mlp1")
            out.append(MergedFGBlock(
                wqkv, wproj, wfc, wmlp_p,
                blk.norm_1, blk.norm_2,
                getattr(blk, "norm_3", None), getattr(blk, "norm_4", None),
                getattr(a, "qk_bias", None), a.chunks,
            ))
        return out

    spe = sd["slot_pos_emb"].to(device).to(dtype)
    spe[0] = 0
    return {
        "d_draft": int(sd["d_draft"]),
        "pre": _merge_blks(e.tr.prelude, "pre"),
        "core": _merge_blks(e.tr.core_block, "core"),
        "coda": _merge_blks(e.tr.coda, "coda"),
        "mask_emb": sd["mask_emb"].to(device).to(dtype),
        "slot_pos_emb": spe,
    }


@torch.no_grad()
def run_r32_floodgate_k8_e2e(fg, e, p10_mod, p12_mod, base_kv_cpu, base_nts, states_batch, init_lens, gen_len, max_ctx, record_toks=False):
    """BF16 CUDA-Graph Floodgate K=8 E2E on Raven/Huginn."""
    B = len(init_lens)
    K = 8
    d_draft = fg["d_draft"]
    num_slots = e.P + e.R * e.L + e.C
    a0 = e.tr.core_block[0].attn
    H_q, H_kv, D_h, emb = a0.n_head, a0.n_kv_heads, a0.head_dim, e.cfg.n_embd
    GQA = H_q // H_kv
    D_PAD = 64 if D_h == 64 else 128
    max_pfx = max_ctx - SINK
    S = p10_mod.pick_splits(B, H_q, max_pfx)
    BM_V = 16
    cur_lens = list(init_lens)

    sink_k = torch.empty((num_slots, B, H_kv, SINK, D_h), device=device, dtype=dtype)
    sink_v = torch.empty((num_slots, B, H_kv, SINK, D_h), device=device, dtype=dtype)
    pfx_k = [torch.empty((B, H_kv, max_pfx, D_h), device=device, dtype=dtype) for _ in range(num_slots)]
    pfx_v = [torch.empty((B, H_kv, max_pfx, D_h), device=device, dtype=dtype) for _ in range(num_slots)]
    for i_u, (kb, vb) in enumerate(base_kv_cpu):
        kb_g = kb.to(device); vb_g = vb.to(device)
        for b in range(B):
            if b % len(base_kv_cpu) != i_u: continue
            lb = init_lens[b]; ns_b = min(SINK, lb); npfx = max(0, lb - SINK)
            sink_k[:, b, :, :ns_b].copy_(kb_g[:, :, :ns_b]); sink_v[:, b, :, :ns_b].copy_(vb_g[:, :, :ns_b])
            if npfx > 0:
                for sl in range(num_slots):
                    pfx_k[sl][b, :, :npfx].copy_(kb_g[sl, :, SINK:SINK + npfx])
                    pfx_v[sl][b, :, :npfx].copy_(vb_g[sl, :, SINK:SINK + npfx])
        del kb_g, vb_g; torch.cuda.empty_cache()

    pfx_k_ptrs = torch.tensor([t.data_ptr() for t in pfx_k], device=device, dtype=torch.int64)
    pfx_v_ptrs = torch.tensor([t.data_ptr() for t in pfx_v], device=device, dtype=torch.int64)
    pfx_lens_t = torch.tensor([max(0, l - SINK) for l in cur_lens], device=device, dtype=torch.int32)
    old_lens_gpu = torch.zeros((B,), device=device, dtype=torch.int32)
    n_acc_gpu = torch.zeros((B,), device=device, dtype=torch.int32)
    st_b = states_batch.clone(); b_ar = torch.arange(B, device=device)

    core31_base = e.P + (e.R - 1) * e.L
    coda_base = e.P + e.R * e.L

    # Draft buffers (K=8, reading P + L + C deep prefix KV slots; fg_k stores unique blk KVs)
    fg_pre_k = torch.zeros((e.P, B, H_kv, 16, D_h), device=device, dtype=dtype)
    fg_pre_v = torch.zeros((e.P, B, H_kv, 16, D_h), device=device, dtype=dtype)
    fg_core_k = torch.zeros((e.L, B, H_kv, 16, D_h), device=device, dtype=dtype)
    fg_core_v = torch.zeros((e.L, B, H_kv, 16, D_h), device=device, dtype=dtype)
    fg_coda_k = torch.zeros((e.C, B, H_kv, 16, D_h), device=device, dtype=dtype)
    fg_coda_v = torch.zeros((e.C, B, H_kv, 16, D_h), device=device, dtype=dtype)
    zero_spec_k = torch.zeros((B, H_kv, 8, D_h), device=device, dtype=dtype)
    zero_spec_v = torch.zeros((B, H_kv, 8, D_h), device=device, dtype=dtype)

    anc_tok_gpu = torch.zeros((B,), device=device, dtype=torch.long)
    pos_d = torch.zeros((B, K), device=device, dtype=torch.int32)
    tm_fg = torch.zeros((B, K, 28), device=device, dtype=torch.int8)
    tm_fg[:, :, :min(cur_lens[0], SINK)] = 1
    tm_fg[:, 0, 8] = 1
    tm_fg[:, 1:, 8:8 + K] = 1
    pod = torch.empty((B, K, H_q, S, D_h), device=device, dtype=torch.float32)
    pld = torch.empty((B, K, H_q, S), device=device, dtype=torch.float32)
    aod = torch.empty((B, K, H_q, D_PAD), device=device, dtype=dtype)
    arg_d = torch.empty((B, K - 1), device=device, dtype=torch.long)

    # Verify buffers (K=8 causal, full 32 loops)
    ver_k = torch.zeros((num_slots, B, H_kv, 16, D_h), device=device, dtype=dtype)
    ver_v = torch.zeros((num_slots, B, H_kv, 16, D_h), device=device, dtype=dtype)
    toks_v = torch.zeros((B, K), device=device, dtype=torch.long)
    pos_v = torch.zeros((B, K), device=device, dtype=torch.int32)
    tm_v = torch.zeros((B, K, 28), device=device, dtype=torch.int8)
    tm_v[:, :, :min(cur_lens[0], SINK)] = 1
    for q in range(K):
        tm_v[:, q, 8:8 + q + 1] = 1
    pov = torch.empty((B, K, H_q, S, D_h), device=device, dtype=torch.float32)
    plv = torch.empty((B, K, H_q, S), device=device, dtype=torch.float32)
    aov = torch.empty((B, K, H_q, D_PAD), device=device, dtype=dtype)
    argv = torch.empty((B, K), device=device, dtype=torch.long)

    def _fg_blk(mb: MergedFGBlock, x, freqs, sl_pfx, bk, bv):
        qkv = F.linear(mb.norm_1(x), mb.wqkv)
        q, k, v = qkv.split(mb.chunks, dim=2)
        q = q.view(B, K, H_q, D_h)
        k = k.view(B, K, H_kv, D_h)
        v = v.view(B, K, H_kv, D_h)
        if mb.qk_bias is not None:
            qb, kb = mb.qk_bias.split(1, dim=0)
            q, k = (q + qb).to(q.dtype), (k + kb).to(k.dtype)
        if e.huginn:
            q, k = e.module.apply_rotary_emb_complex_like(q, k, freqs_cis=freqs)
            q, k = q.transpose(1, 2), k.transpose(1, 2)
        else:
            q, k = q.transpose(1, 2), k.transpose(1, 2)
            q, k = e.module.apply_rotary_pos_emb(q, k, *freqs)
        v = v.transpose(1, 2)
        bk[:, :, :K].copy_(k); bv[:, :, :K].copy_(v)
        q_in = q.transpose(1, 2).contiguous()
        pk_sl, pv_sl = pfx_k[sl_pfx], pfx_v[sl_pfx]
        p10_mod._r32_mq_gqa_stage1[(B, H_q, S)](q_in, pk_sl, pv_sl, pfx_lens_t, pod, pld, *q_in.stride(), *pk_sl.stride(), *pod.stride(), *pld.stride(), K, GQA, 0, D_h ** -0.5, BM_V, 32, S, D_h, D_PAD, num_warps=4, num_stages=2)
        p12_mod._r32_merge_hybrid_s16_v2_kernel[(B, H_q * K)](
            pod, pld, q_in, sink_k[sl_pfx], sink_v[sl_pfx], bk, bv, zero_spec_k, zero_spec_v, tm_fg, aod,
            *pod.stride(), *pld.stride(), *q_in.stride(),
            sink_k.stride(1), sink_k.stride(2), sink_k.stride(3), sink_k.stride(4),
            bk.stride(0), bk.stride(1), bk.stride(2), bk.stride(3),
            *zero_spec_k.stride(), *tm_fg.stride(), *aod.stride(),
            0, K, K, H_q, GQA, S, D_h, D_PAD, D_h ** -0.5, True,
        )
        y = F.linear(aod[:, :, :, :D_h].reshape(B, K, emb), mb.wproj)
        if e.huginn:
            x = mb.norm_2(y + x)
            x1, x2 = F.linear(mb.norm_3(x), mb.wfc).chunk(2, dim=-1)
            return mb.norm_4(F.linear(F.silu(x1) * x2, mb.wmlp_proj) + x)
        x = y + x
        x1, x2 = F.linear(mb.norm_2(x), mb.wfc).chunk(2, dim=-1)
        return F.linear(F.silu(x1) * x2, mb.wmlp_proj) + x

    def _ver_blk(blk, x, freqs, sl):
        a = blk.attn
        q, k, v = a.Wqkv(blk.norm_1(x)).split(a.chunks, dim=2)
        q = q.view(B, K, H_q, D_h); k = k.view(B, K, H_kv, D_h); v = v.view(B, K, H_kv, D_h)
        if e.cfg.qk_bias:
            qb, kb = a.qk_bias.split(1, dim=0)
            q, k = (q + qb).to(q.dtype), (k + kb).to(k.dtype)
        if e.huginn:
            q, k = e.module.apply_rotary_emb_complex_like(q, k, freqs_cis=freqs)
            q, k = q.transpose(1, 2), k.transpose(1, 2)
        else:
            q, k = q.transpose(1, 2), k.transpose(1, 2)
            q, k = e.module.apply_rotary_pos_emb(q, k, *freqs)
        v = v.transpose(1, 2)
        ver_k[sl, :, :, :K].copy_(k); ver_v[sl, :, :, :K].copy_(v)
        q_in = q.transpose(1, 2).contiguous()
        pk_sl, pv_sl = pfx_k[sl], pfx_v[sl]
        p10_mod._r32_mq_gqa_stage1[(B, H_q, S)](q_in, pk_sl, pv_sl, pfx_lens_t, pov, plv, *q_in.stride(), *pk_sl.stride(), *pov.stride(), *plv.stride(), K, GQA, 0, D_h ** -0.5, BM_V, 32, S, D_h, D_PAD, num_warps=4, num_stages=2)
        p12_mod._r32_merge_hybrid_s16_v2_kernel[(B, H_q * K)](
            pov, plv, q_in, sink_k[sl], sink_v[sl], ver_k[sl], ver_v[sl], zero_spec_k, zero_spec_v, tm_v, aov,
            *pov.stride(), *plv.stride(), *q_in.stride(),
            sink_k.stride(1), sink_k.stride(2), sink_k.stride(3), sink_k.stride(4),
            ver_k.stride(1), ver_k.stride(2), ver_k.stride(3), ver_k.stride(4),
            *zero_spec_k.stride(), *tm_v.stride(), *aov.stride(),
            0, K, K, H_q, GQA, S, D_h, D_PAD, D_h ** -0.5, True,
        )
        y = a.proj(aov[:, :, :, :D_h].reshape(B, K, emb))
        if e.huginn:
            x = blk.norm_2(y + x)
            return blk.norm_4(blk.mlp(blk.norm_3(x)) + x)
        x = y + x
        return blk.mlp(blk.norm_2(x)) + x

    m_row = fg["mask_emb"].unsqueeze(0).unsqueeze(0).expand(B, K - 1, emb)
    spe = fg["slot_pos_emb"].unsqueeze(0)

    def draft_fn():
        pl_pos = pos_d.long()
        freqs = e.model.freqs_cis[0, pl_pos].contiguous() if e.huginn else e.model.rotary_emb(torch.empty((B, K, emb), device=device, dtype=dtype), pl_pos)
        anc_e = e.tr.wte(anc_tok_gpu) * e.model.emb_scale
        x = torch.cat([anc_e.unsqueeze(1), m_row], dim=1) + spe
        for i, mb in enumerate(fg["pre"]):
            x = _fg_blk(mb, x, freqs, i, fg_pre_k[i], fg_pre_v[i])
        inj = x
        h = st_b[b_ar[:, None], pl_pos]
        for _ in range(d_draft):
            h = e.tr.adapter(torch.cat((h, inj), dim=-1))
            for l, mb in enumerate(fg["core"]):
                h = _fg_blk(mb, h, freqs, core31_base + l, fg_core_k[l], fg_core_v[l])
        if e.huginn:
            h = e.tr.ln_f(h)
        for i, mb in enumerate(fg["coda"]):
            h = _fg_blk(mb, h, freqs, coda_base + i, fg_coda_k[i], fg_coda_v[i])
        lg = e.model.lm_head(e.tr.ln_f(h[:, :K - 1]))
        torch.argmax(lg, dim=-1, out=arg_d)

    def verify_fn():
        pl_pos = pos_v.long()
        freqs = e.model.freqs_cis[0, pl_pos].contiguous() if e.huginn else e.model.rotary_emb(torch.empty((B, K, emb), device=device, dtype=dtype), pl_pos)
        x = e.tr.wte(toks_v) * e.model.emb_scale
        for i, blk in enumerate(e.tr.prelude):
            x = _ver_blk(blk, x, freqs, i)
        inj = x
        h = st_b[b_ar[:, None], pl_pos]
        for r in range(e.R):
            h = e.tr.adapter(torch.cat((h, inj), dim=-1))
            for l, blk in enumerate(e.tr.core_block):
                h = _ver_blk(blk, h, freqs, e.P + r * e.L + l)
        if e.huginn:
            h = e.tr.ln_f(h)
        for i, blk in enumerate(e.tr.coda):
            h = _ver_blk(blk, h, freqs, coda_base + i)
        lg = e.model.lm_head(e.tr.ln_f(h))
        torch.argmax(lg, dim=-1, out=argv)

    pos_d.copy_(torch.tensor([[min(max_ctx - 1, cur_lens[b] + q) for q in range(K)] for b in range(B)], dtype=torch.int32))
    pos_v.copy_(pos_d)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        draft_fn(); gd = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gd): draft_fn()
        verify_fn(); gv = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gv, pool=gd.pool()): verify_fn()
    torch.cuda.current_stream().wait_stream(s)

    last_tok = [base_nts[b % len(base_nts)] for b in range(B)]
    toks_gen = [[last_tok[b]] for b in range(B)] if record_toks else None
    committed = [0] * B
    n_cycles, total_acc, total_dr = 0, 0, 0
    ed, ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    vd, vv = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    d_ms, v_ms = 0.0, 0.0

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    while (committed[0] < gen_len if B == 1 else sum(committed) < B * gen_len) and max(cur_lens) + K + 4 <= max_ctx and n_cycles < gen_len + 4:
        n_cycles += 1
        pfx_lens_t.copy_(torch.tensor([max(0, l - SINK) for l in cur_lens], dtype=torch.int32))
        anc_tok_gpu.copy_(torch.tensor(last_tok, dtype=torch.long))
        pos_d.copy_(torch.tensor([[min(max_ctx - 1, cur_lens[b] + q) for q in range(K)] for b in range(B)], dtype=torch.int32))
        pos_v.copy_(pos_d)

        ed.record(); gd.replay(); ev.record()
        dm = arg_d.tolist()
        draft_blk = [[last_tok[b]] + dm[b] for b in range(B)]
        toks_v.copy_(torch.tensor(draft_blk, dtype=torch.long))
        vd.record(); gv.replay(); vv.record()
        vp = argv.tolist()
        torch.cuda.synchronize()
        d_ms += ed.elapsed_time(ev)
        v_ms += vd.elapsed_time(vv)

        old_lens = list(cur_lens)
        n_acc_list = []
        for b in range(B):
            n_acc = 1
            corr = vp[b][0]
            for i in range(K - 1):
                total_dr += 1
                if vp[b][i] == draft_blk[b][i + 1]:
                    n_acc += 1
                    total_acc += 1
                    corr = vp[b][i + 1]
                else:
                    corr = vp[b][i]
                    break
            n_acc = min(n_acc, max(0, max_ctx - cur_lens[b]))
            n_acc_list.append(n_acc)
            cur_lens[b] += n_acc
            committed[b] += n_acc
            last_tok[b] = corr
            if record_toks and n_acc > 0:
                toks_gen[b].extend(draft_blk[b][1:n_acc] + [corr])

        old_lens_gpu.copy_(torch.tensor(old_lens, dtype=torch.int32))
        n_acc_gpu.copy_(torch.tensor(n_acc_list, dtype=torch.int32))
        p12_mod._r32_fused_commit_kv_kernel[(num_slots, B, H_kv)](
            ver_k, ver_v, pfx_k_ptrs, pfx_v_ptrs, old_lens_gpu, n_acc_gpu,
            *ver_k.stride(), *pfx_k[0].stride(), SINK, D_h, D_PAD,
        )
        torch.cuda.synchronize()

    dt = time.perf_counter() - t0
    tot = sum(committed)
    del gd, gv, ver_k, ver_v, sink_k, sink_v, pfx_k, pfx_v, fg_pre_k, fg_pre_v, fg_core_k, fg_core_v, fg_coda_k, fg_coda_v
    gc.collect(); torch.cuda.empty_cache()
    return {
        "toks": toks_gen,
        "tok_s": round(tot / dt, 2),
        "gamma": round(tot / max(1, B * n_cycles), 3),
        "accept_rate": round(total_acc / max(1, total_dr), 4),
        "draft_gpu_ms": round(d_ms / max(1, n_cycles), 3),
        "verify_gpu_ms": round(v_ms / max(1, n_cycles), 3),
    }


@torch.no_grad()
def prefill_df_context(e, df_model, input_ids, st_1seq):
    """Extract DFlash target prefix KV cache [DF_LAYERS, H_kv_d, T, D_h_d] from target prefill taps."""
    T = len(input_ids)
    CHUNK = 256
    a0 = e.tr.core_block[0].attn
    H_q, H_kv, D_h, emb = a0.n_head, a0.n_kv_heads, a0.head_dim, e.cfg.n_embd
    kc = torch.empty((H_kv, T, D_h), device=device, dtype=dtype)
    vc = torch.empty((H_kv, T, D_h), device=device, dtype=dtype)
    taps_all = torch.empty((1, T, 5 * emb), device=device, dtype=dtype)

    # Notice: taps only depend on causal forward across chunks — replicate prefill_r32 across chunks cleanly!
    # Keep per-slot temp KV across chunks for prelude + R*core
    num_slots = e.P + e.R * e.L
    slot_k = torch.empty((num_slots, H_kv, T, D_h), device=device, dtype=dtype)
    slot_v = torch.empty((num_slots, H_kv, T, D_h), device=device, dtype=dtype)

    for s0 in range(0, T, CHUNK):
        s1 = min(T, s0 + CHUNK)
        n = s1 - s0
        ids = torch.tensor([input_ids[s0:s1]], device=device, dtype=torch.long)
        pos = torch.arange(s0, s1, device=device)
        freqs = e.model.freqs_cis[:, pos] if e.huginn else e.model.rotary_emb(torch.empty((1, n, emb), device=device, dtype=dtype), pos[None])

        def blk_pf(blk, x, idx):
            a = blk.attn
            q, k, v = a.Wqkv(blk.norm_1(x)).split(a.chunks, dim=2)
            q = q.view(1, n, H_q, D_h); k = k.view(1, n, H_kv, D_h); v = v.view(1, n, H_kv, D_h)
            if e.cfg.qk_bias:
                qb, kb = a.qk_bias.split(1, dim=0)
                q, k = (q + qb).to(q.dtype), (k + kb).to(k.dtype)
            if e.huginn:
                q, k = e.module.apply_rotary_emb_complex_like(q, k, freqs_cis=freqs)
                q, k = q.transpose(1, 2), k.transpose(1, 2)
            else:
                q, k = q.transpose(1, 2), k.transpose(1, 2)
                q, k = e.module.apply_rotary_pos_emb(q, k, *freqs)
            v = v.transpose(1, 2)
            slot_k[idx, :, s0:s1].copy_(k[0]); slot_v[idx, :, s0:s1].copy_(v[0])
            kwargs = {} if e.huginn else {"enable_gqa": True}
            if s0 == 0:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True, **kwargs)
            else:
                from torch.nn.attention.bias import causal_lower_right
                ka = slot_k[idx, :, :s1].unsqueeze(0); va = slot_v[idx, :, :s1].unsqueeze(0)
                y = F.scaled_dot_product_attention(q, ka, va, attn_mask=causal_lower_right(n, s1), **kwargs)
            y = a.proj(y.transpose(1, 2).reshape(1, n, emb).contiguous())
            if e.huginn:
                x = blk.norm_2(y + x)
                return blk.norm_4(blk.mlp(blk.norm_3(x)) + x)
            x = y + x
            return blk.mlp(blk.norm_2(x)) + x

        x = e.tr.wte(ids) * e.model.emb_scale
        for i, blk in enumerate(e.tr.prelude):
            x = blk_pf(blk, x, i)
        inj = x
        taps_all[:, s0:s1, :emb].copy_(x)
        h = st_1seq[:, s0:s1].clone()
        t_idx = 1
        for r in range(e.R):
            h = e.tr.adapter(torch.cat((h, inj), dim=-1))
            for l, blk in enumerate(e.tr.core_block):
                h = blk_pf(blk, h, e.P + r * e.L + l)
            if r in (7, 15, 23, 31):
                taps_all[:, s0:s1, t_idx * emb:(t_idx + 1) * emb].copy_(h)
                t_idx += 1

    del slot_k, slot_v
    ctx_h = df_model.hidden_norm(df_model.fc(taps_all))  # [1, T, d_draft]
    pos_c = torch.arange(T, device=device).unsqueeze(0)
    cos_c = df_model.cos_tab[pos_c].unsqueeze(1).to(dtype)
    sin_c = df_model.sin_tab[pos_c].unsqueeze(1).to(dtype)
    dk = torch.empty((df_model.n_layers, df_model.n_kv_heads, T, df_model.head_dim), device=device, dtype=dtype)
    dv = torch.empty((df_model.n_layers, df_model.n_kv_heads, T, df_model.head_dim), device=device, dtype=dtype)
    for dl, ly in enumerate(df_model.layers):
        ck, cv = ly.project_ctx_kv(ctx_h, cos_c, sin_c)
        dk[dl].copy_(ck[0]); dv[dl].copy_(cv[0])
    del taps_all, ctx_h
    return dk.cpu(), dv.cpu()


@torch.no_grad()
def run_r32_lcs_dflash_hybrid_e2e(
    df_model, e, p10_mod, p12_mod, base_kv_cpu, base_nts, df_base_cpu, states_batch, init_lens,
    gen_len, max_ctx, Q_VER=8, d_depth=4, record_toks=False,
):
    """Real R=32 LCS_v2 Verify-Pipe + 5L R32DFlashModel (B2+B3b) Tail Hybrid CUDA-Graph E2E."""
    B = len(init_lens)
    Q_TOTAL = Q_VER + 1
    G = e.R // d_depth
    assert e.R % d_depth == 0
    num_slots = e.P + e.R * e.L + e.C
    draft_slots = e.P + d_depth * e.L + e.C
    a0 = e.tr.core_block[0].attn
    H_q, H_kv, D_h, emb = a0.n_head, a0.n_kv_heads, a0.head_dim, e.cfg.n_embd
    GQA = H_q // H_kv
    D_PAD = 64 if D_h == 64 else 128

    DF_L = df_model.n_layers
    DF_HQ = df_model.n_heads
    DF_HKV = df_model.n_kv_heads
    DF_DH = df_model.head_dim
    DF_GQA = DF_HQ // DF_HKV
    DF_D = df_model.d_draft

    max_pfx = max_ctx - SINK
    S = p10_mod.pick_splits(B, H_q, max_pfx)
    S_d = p10_mod.pick_splits(B, DF_HQ, max_ctx)
    BM_V = 16
    cur_lens = list(init_lens)

    sink_k = torch.empty((num_slots, B, H_kv, SINK, D_h), device=device, dtype=dtype)
    sink_v = torch.empty((num_slots, B, H_kv, SINK, D_h), device=device, dtype=dtype)
    pfx_k = [torch.empty((B, H_kv, max_pfx, D_h), device=device, dtype=dtype) for _ in range(num_slots)]
    pfx_v = [torch.empty((B, H_kv, max_pfx, D_h), device=device, dtype=dtype) for _ in range(num_slots)]
    for i_u, (kb, vb) in enumerate(base_kv_cpu):
        kb_g = kb.to(device); vb_g = vb.to(device)
        for b in range(B):
            if b % len(base_kv_cpu) != i_u: continue
            lb = init_lens[b]; ns_b = min(SINK, lb); npfx = max(0, lb - SINK)
            sink_k[:, b, :, :ns_b].copy_(kb_g[:, :, :ns_b]); sink_v[:, b, :, :ns_b].copy_(vb_g[:, :, :ns_b])
            if npfx > 0:
                for sl in range(num_slots):
                    pfx_k[sl][b, :, :npfx].copy_(kb_g[sl, :, SINK:SINK + npfx])
                    pfx_v[sl][b, :, :npfx].copy_(vb_g[sl, :, SINK:SINK + npfx])
        del kb_g, vb_g; torch.cuda.empty_cache()

    df_pfx_k = torch.empty((DF_L, B, DF_HKV, max_ctx, DF_DH), device=device, dtype=dtype)
    df_pfx_v = torch.empty((DF_L, B, DF_HKV, max_ctx, DF_DH), device=device, dtype=dtype)
    for b in range(B):
        dk, dv = df_base_cpu[b % len(df_base_cpu)]
        lb = init_lens[b]
        df_pfx_k[:, b, :, :lb].copy_(dk[:, :, :lb].to(device))
        df_pfx_v[:, b, :, :lb].copy_(dv[:, :, :lb].to(device))
    torch.cuda.empty_cache()

    pfx_k_ptrs = torch.tensor([t.data_ptr() for t in pfx_k], device=device, dtype=torch.int64)
    pfx_v_ptrs = torch.tensor([t.data_ptr() for t in pfx_v], device=device, dtype=torch.int64)
    pfx_lens_t = torch.tensor([max(0, l - SINK) for l in cur_lens], device=device, dtype=torch.int32)
    df_lens_t = torch.tensor(cur_lens, device=device, dtype=torch.int32)
    cur_lens_gpu = torch.tensor(cur_lens, device=device, dtype=torch.int32)
    old_lens_gpu = torch.zeros((B,), device=device, dtype=torch.int32)
    n_acc_gpu = torch.zeros((B,), device=device, dtype=torch.int32)
    st_b = states_batch.clone(); b_ar = torch.arange(B, device=device)

    ver_k = torch.zeros((num_slots, B, H_kv, 16, D_h), device=device, dtype=dtype)
    ver_v = torch.zeros((num_slots, B, H_kv, 16, D_h), device=device, dtype=dtype)
    spec_k = torch.zeros((draft_slots, B, H_kv, 8, D_h), device=device, dtype=dtype)
    spec_v = torch.zeros((draft_slots, B, H_kv, 8, D_h), device=device, dtype=dtype)
    zero_spec_k = torch.zeros((B, H_kv, 8, D_h), device=device, dtype=dtype)
    zero_spec_v = torch.zeros((B, H_kv, 8, D_h), device=device, dtype=dtype)

    blocks_gpu = torch.zeros((B, Q_VER), device=device, dtype=torch.long)
    ms_gpu = torch.zeros((B,), device=device, dtype=torch.int32)
    pivot_j_gpu = torch.full((B,), -1, device=device, dtype=torch.int32)
    p_lens_gpu = torch.ones((B,), device=device, dtype=torch.int32)
    sp_st_gpu = torch.zeros((B,), device=device, dtype=torch.int32)
    spec_toks_gpu = torch.zeros((B, G), device=device, dtype=torch.long)
    toks_t0 = torch.zeros((B, Q_VER), device=device, dtype=torch.long)
    pos_t0 = torch.zeros((B, Q_VER), device=device, dtype=torch.int32)
    toks_tot = torch.zeros((B, Q_TOTAL), device=device, dtype=torch.long)
    pos_tot = torch.zeros((B, Q_TOTAL), device=device, dtype=torch.int32)
    tm_u = torch.zeros((B, Q_TOTAL, 28), device=device, dtype=torch.int8)

    inj_v = torch.empty((B, Q_VER, emb), device=device, dtype=dtype)
    h_v = torch.empty((B, Q_VER, emb), device=device, dtype=dtype)
    h_tot = torch.empty((B, Q_TOTAL, emb), device=device, dtype=dtype)
    inj_tot = torch.empty((B, Q_TOTAL, emb), device=device, dtype=dtype)
    arg_v0 = torch.empty((B, Q_VER), device=device, dtype=torch.long)
    arg_tot = torch.empty((B, Q_TOTAL), device=device, dtype=torch.long)
    po_v0 = torch.empty((B, Q_VER, H_q, S, D_h), device=device, dtype=torch.float32)
    pl_v0 = torch.empty((B, Q_VER, H_q, S), device=device, dtype=torch.float32)
    ao_v0 = torch.empty((B, Q_VER, H_q, D_PAD), device=device, dtype=dtype)
    po_tot = torch.empty((B, Q_TOTAL, H_q, S, D_h), device=device, dtype=torch.float32)
    pl_tot = torch.empty((B, Q_TOTAL, H_q, S), device=device, dtype=torch.float32)
    ao_tot = torch.empty((B, Q_TOTAL, H_q, D_PAD), device=device, dtype=dtype)

    # Taps for 5 DFlash layers + DFlash tail buffers
    tap_v = torch.empty((B, Q_VER, 5 * emb), device=device, dtype=dtype)
    ctx_k_tmp = torch.empty((DF_L, B, DF_HKV, Q_VER, DF_DH), device=device, dtype=dtype)
    ctx_v_tmp = torch.empty((DF_L, B, DF_HKV, Q_VER, DF_DH), device=device, dtype=dtype)
    noise_toks = torch.zeros((B, Q_VER), device=device, dtype=torch.long)
    is_mask_gpu = torch.zeros((B, Q_VER), device=device, dtype=torch.bool)
    pos_d = torch.zeros((B, Q_VER), device=device, dtype=torch.int32)
    df_noise_k = torch.empty((DF_L, B, DF_HKV, Q_VER, DF_DH), device=device, dtype=dtype)
    df_noise_v = torch.empty((DF_L, B, DF_HKV, Q_VER, DF_DH), device=device, dtype=dtype)
    pod = torch.empty((B, Q_VER, DF_HQ, S_d, DF_DH), device=device, dtype=torch.float32)
    pld = torch.empty((B, Q_VER, DF_HQ, S_d), device=device, dtype=torch.float32)
    aod = torch.empty((B, Q_VER, DF_HQ, DF_DH), device=device, dtype=dtype)
    arg_d = torch.empty((B, Q_VER - 1), device=device, dtype=torch.long)

    def _merge(grid, po, pl, q_in, sk_p, sv_p, vk, vv, xk, xv, tm, out_buf, q_off, q_rows):
        p12_mod._r32_merge_hybrid_s16_v2_kernel[grid](
            po, pl, q_in, sk_p, sv_p, vk, vv, xk, xv, tm, out_buf,
            *po.stride(), *pl.stride(), *q_in.stride(),
            sk_p.stride(0), sk_p.stride(1), sk_p.stride(2), sk_p.stride(3),
            vk.stride(0), vk.stride(1), vk.stride(2), vk.stride(3),
            xk.stride(0), xk.stride(1), xk.stride(2), xk.stride(3),
            *tm.stride(), *out_buf.stride(), q_off, q_rows, Q_VER, H_q, GQA, S, D_h, D_PAD, D_h ** -0.5, True,
        )

    def attn_g0(blk, x, freqs, sl_pfx, vk_buf, vv_buf):
        a = blk.attn
        q, k, v = a.Wqkv(blk.norm_1(x)).split(a.chunks, dim=2)
        q = q.view(B, Q_VER, H_q, D_h); k = k.view(B, Q_VER, H_kv, D_h); v = v.view(B, Q_VER, H_kv, D_h)
        if e.cfg.qk_bias:
            qb, kb = a.qk_bias.split(1, dim=0)
            q, k = (q + qb).to(q.dtype), (k + kb).to(k.dtype)
        if e.huginn:
            q, k = e.module.apply_rotary_emb_complex_like(q, k, freqs_cis=freqs)
            q, k = q.transpose(1, 2), k.transpose(1, 2)
        else:
            q, k = q.transpose(1, 2), k.transpose(1, 2)
            q, k = e.module.apply_rotary_pos_emb(q, k, *freqs)
        v = v.transpose(1, 2)
        vk_buf[:, :, :Q_VER].copy_(k); vv_buf[:, :, :Q_VER].copy_(v)
        q_in = q.transpose(1, 2).contiguous()
        pk_sl, pv_sl = pfx_k[sl_pfx], pfx_v[sl_pfx]
        p10_mod._r32_mq_gqa_stage1[(B, H_q, S)](q_in, pk_sl, pv_sl, pfx_lens_t, po_v0, pl_v0, *q_in.stride(), *pk_sl.stride(), *po_v0.stride(), *pl_v0.stride(), Q_VER, GQA, 0, D_h ** -0.5, BM_V, 32, S, D_h, D_PAD, num_warps=4, num_stages=2)
        _merge((B, H_q * Q_VER), po_v0, pl_v0, q_in, sink_k[sl_pfx], sink_v[sl_pfx], vk_buf, vv_buf, zero_spec_k, zero_spec_v, tm_u, ao_v0, 0, Q_VER)
        y = a.proj(ao_v0[:, :, :, :D_h].reshape(B, Q_VER, emb))
        if e.huginn:
            x = blk.norm_2(y + x)
            return blk.norm_4(blk.mlp(blk.norm_3(x)) + x)
        x = y + x
        return blk.mlp(blk.norm_2(x)) + x

    tap_loop_to_idx = {7: 1, 15: 2, 23: 3, 31: 4}

    def group0_fn():
        pl_pos = pos_t0.long()
        freqs = e.model.freqs_cis[0, pl_pos].contiguous() if e.huginn else e.model.rotary_emb(torch.empty((B, Q_VER, emb), device=device, dtype=dtype), pl_pos)
        x = e.tr.wte(toks_t0) * e.model.emb_scale
        for i, blk in enumerate(e.tr.prelude):
            x = attn_g0(blk, x, freqs, i, ver_k[i], ver_v[i])
        inj_v.copy_(x)
        tap_v[:, :, :emb].copy_(x)
        hv = st_b[b_ar[:, None], pl_pos]
        for r in range(d_depth):
            hv = e.tr.adapter(torch.cat((hv, inj_v), dim=-1))
            for l, blk in enumerate(e.tr.core_block):
                sl = e.P + r * e.L + l
                hv = attn_g0(blk, hv, freqs, sl, ver_k[sl], ver_v[sl])
            if r in tap_loop_to_idx:
                ti = tap_loop_to_idx[r]
                tap_v[:, :, ti * emb:(ti + 1) * emb].copy_(hv)
        h_v.copy_(hv)
        hc = e.tr.ln_f(hv) if e.huginn else hv
        for i, blk in enumerate(e.tr.coda):
            hc = attn_g0(blk, hc, freqs, e.P + e.R * e.L + i, ver_k[e.P + e.R * e.L + i], ver_v[e.P + e.R * e.L + i])
        lg = e.model.lm_head(e.tr.ln_f(hc))
        torch.argmax(lg, dim=-1, out=arg_v0)

    def make_group_fn(g):
        r_start = g * d_depth

        def fused_tot_blk(blk, x, freqs, sl_pfx, vk_buf, vv_buf, sl_sp):
            a = blk.attn
            q, k, v = a.Wqkv(blk.norm_1(x)).split(a.chunks, dim=2)
            q = q.view(B, Q_TOTAL, H_q, D_h); k = k.view(B, Q_TOTAL, H_kv, D_h); v = v.view(B, Q_TOTAL, H_kv, D_h)
            if e.cfg.qk_bias:
                qb, kb = a.qk_bias.split(1, dim=0)
                q, k = (q + qb).to(q.dtype), (k + kb).to(k.dtype)
            if e.huginn:
                q, k = e.module.apply_rotary_emb_complex_like(q, k, freqs_cis=freqs)
                q, k = q.transpose(1, 2), k.transpose(1, 2)
            else:
                q, k = q.transpose(1, 2), k.transpose(1, 2)
                q, k = e.module.apply_rotary_pos_emb(q, k, *freqs)
            v = v.transpose(1, 2)
            p12_mod._r32_store_ver_spec_kernel[(B, H_kv)](
                k, v, vk_buf, vv_buf, spec_k[sl_sp], spec_v[sl_sp],
                *k.stride(), *vk_buf.stride(), *spec_k[sl_sp].stride(), Q_VER, D_h, D_PAD,
            )
            q_in = q.transpose(1, 2).contiguous()
            pk_sl, pv_sl = pfx_k[sl_pfx], pfx_v[sl_pfx]
            p10_mod._r32_mq_gqa_stage1[(B, H_q, S)](q_in, pk_sl, pv_sl, pfx_lens_t, po_tot, pl_tot, *q_in.stride(), *pk_sl.stride(), *po_tot.stride(), *pl_tot.stride(), Q_TOTAL, GQA, 0, D_h ** -0.5, BM_V, 32, S, D_h, D_PAD, num_warps=4, num_stages=2)
            _merge((B, H_q * Q_TOTAL), po_tot, pl_tot, q_in, sink_k[sl_pfx], sink_v[sl_pfx], vk_buf, vv_buf, spec_k[sl_sp], spec_v[sl_sp], tm_u, ao_tot, 0, Q_TOTAL)
            y = a.proj(ao_tot[:, :, :, :D_h].reshape(B, Q_TOTAL, emb))
            if e.huginn:
                x = blk.norm_2(y + x)
                return blk.norm_4(blk.mlp(blk.norm_3(x)) + x)
            x = y + x
            return blk.mlp(blk.norm_2(x)) + x

        def fn():
            pl_pos = pos_tot.long()
            freqs = e.model.freqs_cis[0, pl_pos].contiguous() if e.huginn else e.model.rotary_emb(torch.empty((B, Q_TOTAL, emb), device=device, dtype=dtype), pl_pos)
            sp_e = e.tr.wte(toks_tot[:, Q_VER:Q_TOTAL]) * e.model.emb_scale
            if g == 1:
                h_tot[:, :Q_VER].copy_(h_v)
                inj_tot[:, :Q_VER].copy_(inj_v)
            x_sp = sp_e
            for i, blk in enumerate(e.tr.prelude):
                a = blk.attn
                q, k, v = a.Wqkv(blk.norm_1(x_sp)).split(a.chunks, dim=2)
                q = q.view(B, 1, H_q, D_h); k = k.view(B, 1, H_kv, D_h); v = v.view(B, 1, H_kv, D_h)
                if e.cfg.qk_bias:
                    qb, kb = a.qk_bias.split(1, dim=0)
                    q, k = (q + qb).to(q.dtype), (k + kb).to(k.dtype)
                fr_sp = freqs[:, :, Q_VER:Q_TOTAL] if e.huginn else (freqs[0][:, Q_VER:Q_TOTAL], freqs[1][:, Q_VER:Q_TOTAL])
                if e.huginn:
                    q, k = e.module.apply_rotary_emb_complex_like(q, k, freqs_cis=fr_sp)
                    q, k = q.transpose(1, 2), k.transpose(1, 2)
                else:
                    q, k = q.transpose(1, 2), k.transpose(1, 2)
                    q, k = e.module.apply_rotary_pos_emb(q, k, *fr_sp)
                v = v.transpose(1, 2)
                p10_mod._r32_store_slot_kernel[(B, H_kv)](k[:, :, 0].contiguous(), spec_k[i], p12_mod.torch.tensor([g - 1], device=device, dtype=torch.int32) if False else sp_slot_t[g - 1], *k[:, :, 0].stride(), spec_k.stride(1), spec_k.stride(2), spec_k.stride(3), spec_k.stride(4), False, D_h, D_PAD)
                p10_mod._r32_store_slot_kernel[(B, H_kv)](v[:, :, 0].contiguous(), spec_v[i], sp_slot_t[g - 1], *v[:, :, 0].stride(), spec_v.stride(1), spec_v.stride(2), spec_v.stride(3), spec_v.stride(4), False, D_h, D_PAD)
                q_in = q.transpose(1, 2).contiguous()
                pk_sl, pv_sl = pfx_k[i], pfx_v[i]
                p10_mod._r32_mq_gqa_stage1[(B, H_q, S)](q_in, pk_sl, pv_sl, pfx_lens_t, po_tot[:, Q_VER:Q_TOTAL], pl_tot[:, Q_VER:Q_TOTAL], *q_in.stride(), *pk_sl.stride(), *po_tot.stride(), *pl_tot.stride(), 1, GQA, 0, D_h ** -0.5, BM_V, 32, S, D_h, D_PAD, num_warps=4, num_stages=2)
                _merge((B, H_q), po_tot[:, Q_VER:Q_TOTAL].contiguous(), pl_tot[:, Q_VER:Q_TOTAL].contiguous(), q_in, sink_k[i], sink_v[i], ver_k[i], ver_v[i], spec_k[i], spec_v[i], tm_u, ao_tot, Q_VER, 1)
                y = a.proj(ao_tot[:, Q_VER:Q_TOTAL, :, :D_h].reshape(B, 1, emb))
                if e.huginn:
                    x_sp = blk.norm_2(y + x_sp); x_sp = blk.norm_4(blk.mlp(blk.norm_3(x_sp)) + x_sp)
                else:
                    x_sp = y + x_sp; x_sp = blk.mlp(blk.norm_2(x_sp)) + x_sp
            inj_tot[:, Q_VER:Q_TOTAL].copy_(x_sp)
            h_tot[:, Q_VER:Q_TOTAL].copy_(st_b[b_ar[:, None], pl_pos[:, Q_VER:Q_TOTAL]])
            for rd in range(d_depth):
                r_ver = r_start + rd
                h_tot.copy_(e.tr.adapter(torch.cat((h_tot, inj_tot), dim=-1)))
                for l, blk in enumerate(e.tr.core_block):
                    sl_pfx = e.P + r_ver * e.L + l
                    sl_sp = e.P + rd * e.L + l
                    h_tot.copy_(fused_tot_blk(blk, h_tot, freqs, sl_pfx, ver_k[sl_pfx], ver_v[sl_pfx], sl_sp))
                if r_ver in tap_loop_to_idx:
                    ti = tap_loop_to_idx[r_ver]
                    tap_v[:, :, ti * emb:(ti + 1) * emb].copy_(h_tot[:, :Q_VER])
            hc = e.tr.ln_f(h_tot) if e.huginn else h_tot
            coda_base = e.P + e.R * e.L
            coda_sp_base = e.P + d_depth * e.L
            for i, blk in enumerate(e.tr.coda):
                hc = fused_tot_blk(blk, hc, freqs, coda_base + i, ver_k[coda_base + i], ver_v[coda_base + i], coda_sp_base + i)
            lg = e.model.lm_head(e.tr.ln_f(hc))
            torch.argmax(lg, dim=-1, out=arg_tot)
        return fn

    sp_slot_t = [torch.tensor([gi], device=device, dtype=torch.int32) for gi in range(G)]
    group_fns = [make_group_fn(g) for g in range(1, G)]

    def full_verify_pipe_fn():
        p12_mod._gpu_init_ver_tm_kernel[(B,)](
            blocks_gpu, ms_gpu, cur_lens_gpu, toks_t0, pos_t0, toks_tot, pos_tot, tm_u,
            pivot_j_gpu, p_lens_gpu, sp_st_gpu,
            *blocks_gpu.stride(), *toks_t0.stride(), *toks_tot.stride(), *tm_u.stride(),
            Q_VER, Q_TOTAL, max_ctx, SINK,
        )
        group0_fn()
        p12_mod._gpu_pipe_init_g0_kernel[(B,)](
            arg_v0, ms_gpu, cur_lens_gpu, spec_toks_gpu, toks_tot, pos_tot, tm_u,
            *arg_v0.stride(), *spec_toks_gpu.stride(), *toks_tot.stride(), *tm_u.stride(),
            Q_VER, max_ctx,
        )
        for g in range(1, G):
            sl = g - 1
            group_fns[sl]()
            if g < G - 1:
                p12_mod._gpu_pipe_update_g_full_kernel[(B,)](
                    arg_tot, blocks_gpu, ms_gpu, cur_lens_gpu, pivot_j_gpu, p_lens_gpu, sp_st_gpu,
                    spec_toks_gpu, toks_tot, pos_tot, tm_u,
                    *arg_tot.stride(), *blocks_gpu.stride(), *spec_toks_gpu.stride(), *toks_tot.stride(), *tm_u.stride(),
                    sl, Q_VER, max_ctx,
                )
            else:
                p12_mod._gpu_pipe_finish_last_kernel[(B,)](
                    arg_tot, sp_st_gpu, spec_toks_gpu,
                    *arg_tot.stride(), *spec_toks_gpu.stride(), G - 1, Q_VER,
                )

    def proj_ctx_fn():
        ctx_h = df_model.hidden_norm(df_model.fc(tap_v))
        p_idx = pos_t0.long()
        cos_c = df_model.cos_tab[p_idx].unsqueeze(1).to(dtype)
        sin_c = df_model.sin_tab[p_idx].unsqueeze(1).to(dtype)
        for dl, ly in enumerate(df_model.layers):
            ck, cv = ly.project_ctx_kv(ctx_h, cos_c, sin_c)
            ctx_k_tmp[dl].copy_(ck)
            ctx_v_tmp[dl].copy_(cv)

    df_m_emb = df_model.mask_emb.to(dtype).view(1, 1, DF_D).expand(B, Q_VER, DF_D)
    df_spe = df_model.slot_pos_emb.to(dtype).clone()
    df_spe[0] = 0
    df_spe_b = df_spe.unsqueeze(0)

    def draft_tail_fn():
        raw_e = e.tr.wte(noise_toks) * e.model.emb_scale
        emb_d = df_model.embed_tokens_for_draft(raw_e)
        x = torch.where(is_mask_gpu.unsqueeze(-1), df_m_emb, emb_d) + df_spe_b
        p_idx = pos_d.long()
        cos_q = df_model.cos_tab[p_idx].unsqueeze(1).to(dtype)
        sin_q = df_model.sin_tab[p_idx].unsqueeze(1).to(dtype)
        for dl, ly in enumerate(df_model.layers):
            res = x
            xn = ly.input_layernorm(x)
            q_raw = ly.q_proj(xn).view(B, Q_VER, DF_HQ, DF_DH)
            k_raw = ly.k_proj(xn).view(B, Q_VER, DF_HKV, DF_DH)
            if ly.q_norm is not None:
                q_raw = ly.q_norm(q_raw)
            if ly.k_norm is not None:
                k_raw = ly.k_norm(k_raw)
            q = q_raw.transpose(1, 2)
            k = k_raw.transpose(1, 2)
            v = ly.v_proj(xn).view(B, Q_VER, DF_HKV, DF_DH).transpose(1, 2)
            q = q * cos_q + torch.cat((-q[..., DF_DH // 2:], q[..., :DF_DH // 2]), dim=-1) * sin_q
            k = k * cos_q + torch.cat((-k[..., DF_DH // 2:], k[..., :DF_DH // 2]), dim=-1) * sin_q
            df_noise_k[dl].copy_(k); df_noise_v[dl].copy_(v)
            q_in = q.transpose(1, 2).contiguous()
            pk, pv = df_pfx_k[dl], df_pfx_v[dl]
            p10_mod._r32_mq_gqa_stage1[(B, DF_HQ, S_d)](q_in, pk, pv, df_lens_t, pod, pld, *q_in.stride(), *pk.stride(), *pod.stride(), *pld.stride(), Q_VER, DF_GQA, 0, DF_DH ** -0.5, 16, 32, S_d, DF_DH, DF_DH, num_warps=4, num_stages=2)
            _r32_dflash_merge_noncausal_gqa_kernel[(B, Q_VER * DF_HQ)](
                pod, pld, q_in, df_noise_k[dl], df_noise_v[dl], aod,
                *pod.stride(), *pld.stride(), *q_in.stride(),
                df_noise_k.stride(1), df_noise_k.stride(2), df_noise_k.stride(3), df_noise_k.stride(4),
                *aod.stride(), Q_VER, DF_HQ, DF_GQA, S_d, Q_VER, DF_DH, DF_DH ** -0.5,
            )
            x = res + ly.o_proj(aod.reshape(B, Q_VER, DF_HQ * DF_DH))
            res = x
            xn2 = ly.post_attention_layernorm(x)
            x = res + ly.down_proj(F.silu(ly.gate_proj(xn2)) * ly.up_proj(xn2))
        hn = df_model.norm(x)
        h_tail = hn[:, 1:]
        h_proj = df_model.head_out(h_tail) if df_model.head_out is not None else h_tail
        base_lg = e.model.lm_head(h_proj)
        cur_t = noise_toks[:, 0]
        for k in range(Q_VER - 1):
            lg_k = base_lg[:, k] + df_model.markov.compute_step_bias(cur_t, h_tail[:, k]).to(base_lg.dtype)
            pred_k = torch.argmax(lg_k, dim=-1)
            arg_d[:, k].copy_(pred_k)
            cur_t = torch.where(is_mask_gpu[:, k + 1], pred_k, noise_toks[:, k + 1])

    pos_t0.copy_(torch.tensor([[min(max_ctx - 1, cur_lens[b] + q) for q in range(Q_VER)] for b in range(B)], dtype=torch.int32))
    pos_tot[:, :Q_VER].copy_(pos_t0)
    pos_tot[:, Q_VER].copy_(torch.tensor([min(max_ctx - 1, cur_lens[b] + Q_VER) for b in range(B)], dtype=torch.int32))
    pos_d.copy_(pos_t0)
    tm_u[:, :, :8] = 1
    blocks_gpu.zero_(); ms_gpu.fill_(1)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        full_verify_pipe_fn(); g_verify_pipe = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_verify_pipe): full_verify_pipe_fn()
        pool = g_verify_pipe.pool()
        proj_ctx_fn(); gp = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gp, pool=pool): proj_ctx_fn()
        draft_tail_fn(); gd_tail = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gd_tail, pool=pool): draft_tail_fn()
    torch.cuda.current_stream().wait_stream(s)

    last_tok = [base_nts[b % len(base_nts)] for b in range(B)]
    toks_gen = [[last_tok[b]] for b in range(B)] if record_toks else None
    blocks = [[lt] for lt in last_tok]
    head_len_per_b = [1] * B
    committed = [0] * B
    n_cycles, total_acc, total_dr = 0, 0, 0
    head_acc, head_dr, tail_acc, tail_dr, reuse_cnt, tail_skip_cnt = 0, 0, 0, 0, 0, 0
    d_ms, v_ms = 0.0, 0.0
    ed, ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    vd, vv = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def _run_df_tail(cur_blocks, hls):
        nonlocal d_ms, tail_skip_cnt
        if min(hls) >= Q_VER:
            tail_skip_cnt += 1
            return
        nt_c = [[cur_blocks[b][q] if q < hls[b] else 0 for q in range(Q_VER)] for b in range(B)]
        im_c = [[q >= hls[b] for q in range(Q_VER)] for b in range(B)]
        noise_toks.copy_(torch.tensor(nt_c, dtype=torch.long))
        is_mask_gpu.copy_(torch.tensor(im_c, dtype=torch.bool))
        pos_d.copy_(torch.tensor([[min(max_ctx - 1, cur_lens[b] + q) for q in range(Q_VER)] for b in range(B)], dtype=torch.int32))
        df_lens_t.copy_(torch.tensor(cur_lens, dtype=torch.int32))
        ed.record(); gd_tail.replay(); ev.record()
        dm = arg_d.tolist()
        torch.cuda.synchronize()
        d_ms += ed.elapsed_time(ev)
        for b in range(B):
            if hls[b] < Q_VER:
                cur_blocks[b].extend(dm[b][hls[b] - 1 : Q_VER - 1])

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _run_df_tail(blocks, head_len_per_b)

    while (committed[0] < gen_len if B == 1 else sum(committed) < B * gen_len) and max(cur_lens) + Q_VER + 4 <= max_ctx and n_cycles < gen_len + 4:
        n_cycles += 1
        cur_lens_gpu.copy_(torch.tensor(cur_lens, dtype=torch.int32))
        pfx_lens_t.copy_(torch.tensor([max(0, l - SINK) for l in cur_lens], dtype=torch.int32))
        ms = [len(blocks[b]) for b in range(B)]
        t0_ids = [[blocks[b][q] if q < ms[b] else blocks[b][0] for q in range(Q_VER)] for b in range(B)]
        blocks_gpu.copy_(torch.tensor(t0_ids, dtype=torch.long))
        ms_gpu.copy_(torch.tensor(ms, dtype=torch.int32))

        vd.record(); g_verify_pipe.replay(); vv.record()
        preds_g = arg_tot[:, :Q_VER].tolist()
        spec_toks_all = spec_toks_gpu.tolist()
        pj_list = pivot_j_gpu.tolist()
        sp_st = sp_st_gpu.tolist()
        spec_toks = [spec_toks_all[b][:G - sp_st[b]] for b in range(B)]
        torch.cuda.synchronize()
        v_ms += vd.elapsed_time(vv)

        old_lens = list(cur_lens)
        n_acc_list = []
        next_blocks = [[] for _ in range(B)]
        next_head_lens = [1] * B
        for b in range(B):
            m = ms[b]
            hl = head_len_per_b[b]
            n_acc = 1
            corr = preds_g[b][0]
            rej = None
            for i in range(m - 1):
                is_h = (i + 1) < hl
                total_dr += 1
                if is_h: head_dr += 1
                else: tail_dr += 1
                if preds_g[b][i] == blocks[b][i + 1]:
                    n_acc += 1
                    total_acc += 1
                    if is_h: head_acc += 1
                    else: tail_acc += 1
                    corr = preds_g[b][i + 1]
                else:
                    rej = i
                    corr = preds_g[b][i]
                    break
            n_acc = min(n_acc, max(0, max_ctx - cur_lens[b]))
            n_acc_list.append(n_acc)
            cur_lens[b] += n_acc
            committed[b] += n_acc
            if record_toks and n_acc > 0:
                toks_gen[b].extend(blocks[b][1:n_acc] + [corr])

            hit = False
            if rej is None and pj_list[b] == -1 and len(spec_toks[b]) >= 1 and spec_toks[b][0] == corr:
                hit = True
            elif rej is not None and pj_list[b] == rej and len(spec_toks[b]) >= 2 and spec_toks[b][0] == corr:
                hit = True

            if hit:
                reuse_cnt += 1
                next_blocks[b] = list(spec_toks[b][:Q_VER])
                next_head_lens[b] = len(next_blocks[b])
            else:
                next_blocks[b] = [corr]

        old_lens_gpu.copy_(torch.tensor(old_lens, dtype=torch.int32))
        n_acc_gpu.copy_(torch.tensor(n_acc_list, dtype=torch.int32))
        p12_mod._r32_fused_commit_kv_kernel[(num_slots, B, H_kv)](
            ver_k, ver_v, pfx_k_ptrs, pfx_v_ptrs, old_lens_gpu, n_acc_gpu,
            *ver_k.stride(), *pfx_k[0].stride(), SINK, D_h, D_PAD,
        )
        pos_t0.copy_(torch.tensor([[min(max_ctx - 1, old_lens[b] + q) for q in range(Q_VER)] for b in range(B)], dtype=torch.int32))
        gp.replay()
        _r32_dflash_commit_ctx_kv_kernel[(DF_L, B, DF_HKV)](
            ctx_k_tmp, ctx_v_tmp, df_pfx_k, df_pfx_v, old_lens_gpu, n_acc_gpu,
            *ctx_k_tmp.stride(), *df_pfx_k.stride(), DF_DH,
        )
        torch.cuda.synchronize()

        blocks = next_blocks
        head_len_per_b = next_head_lens
        still_going = (committed[0] < gen_len if B == 1 else sum(committed) < B * gen_len) and max(cur_lens) + Q_VER + 4 <= max_ctx and n_cycles < gen_len + 4
        if still_going:
            _run_df_tail(blocks, head_len_per_b)

    dt = time.perf_counter() - t0
    tot = sum(committed)
    del g_verify_pipe, gp, gd_tail, df_pfx_k, df_pfx_v, ver_k, ver_v, spec_k, spec_v, sink_k, sink_v, pfx_k, pfx_v
    gc.collect(); torch.cuda.empty_cache()
    return {
        "toks": toks_gen,
        "tok_s": round(tot / dt, 2),
        "gamma": round(tot / max(1, B * n_cycles), 3),
        "accept_rate": round(total_acc / max(1, total_dr), 4),
        "accept_head": round(head_acc / max(1, head_dr), 4) if head_dr else None,
        "accept_tail": round(tail_acc / max(1, tail_dr), 4) if tail_dr else None,
        "reuse_rate": round(reuse_cnt / max(1, B * n_cycles), 4),
        "tail_skip_rate": round(tail_skip_cnt / max(1, n_cycles), 4),
        "draft_gpu_ms": round(d_ms / max(1, n_cycles), 3),
        "verify_gpu_ms": round(v_ms / max(1, n_cycles), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=("raven", "huginn"))
    args = ap.parse_args()

    from transformers import AutoTokenizer, AutoModelForCausalLM
    from train_r32_dflash import R32DFlashModel

    m_dir = os.path.join(MODELS_ROOT, "Raven-Llama-3.2" if args.model == "raven" else "Huginn-3.5B")
    tok = AutoTokenizer.from_pretrained(m_dir, trust_remote_code=True)

    # Build prompts cleanly on CPU before Phase A
    import p10_r32_all_methods_bf16 as p10_mod
    prompts_2k = p10_mod.build_prompts_len(tok, 2048, 4)
    prompts_4k = p10_mod.build_prompts_len(tok, 4096, 4)

    if args.model == "raven":
        grid = [(2048, [1, 4, 8, 16, 32], prompts_2k), (4096, [1, 4, 8, 16], prompts_4k)]
    else:
        grid = [(2048, [1, 2, 4, 8], prompts_2k), (4096, [1, 2, 4], prompts_4k)]

    # Phase A: LoopCache-official LoopSpec (M1) & LoopCache (M2) with clean 80GB GPU
    lc_cache_p = os.path.join(OUT_ROOT, "results", f"{args.model}_phase_a_cache.json")
    if os.path.exists(lc_cache_p):
        lc_res = json.load(open(lc_cache_p))
        print(f"\n=== Loaded cached Phase A from {lc_cache_p} ===", flush=True)
    else:
        lc_res = measure_loopcache_r32(args.model, m_dir, grid, gen_len=128)
        with open(lc_cache_p, "w") as f:
            json.dump(lc_res, f, indent=2)
    gc.collect(); torch.cuda.empty_cache()

    # Phase B: Load target Engine + p12_r32 + Floodgate LoRA + DFlash model
    import p12_hybrid_v2_r32 as p12_mod
    model = AutoModelForCausalLM.from_pretrained(m_dir, torch_dtype=dtype, trust_remote_code=True).cuda().eval()
    e = p10_mod.Engine(model)
    if e.huginn and model.freqs_cis.shape[1] < 4608:
        model.freqs_cis = e.module.precompute_freqs_cis(e.cfg.n_embd // e.cfg.num_attention_heads, 4608, e.cfg.rope_base, 1).to(device)
    torch.manual_seed(20261201); torch.cuda.manual_seed_all(20261201)
    st_pool = model.initialize_state(torch.empty((4, 4608, e.cfg.n_embd), device=device, dtype=dtype))

    fg_w = load_r32_floodgate_weights(args.model, e)
    df_ckpt = torch.load(os.path.join(OUT_ROOT, "checkpoints", f"dflash_{args.model}", "checkpoint.pt"), map_location="cpu")
    df_model = R32DFlashModel(**df_ckpt["cfg"]).to(device).to(dtype)
    df_model.load_state_dict(df_ckpt["state_dict"], strict=True)
    df_model.eval()

    prefill_cache = {}
    for Lp, _, prompts in grid:
        kv_l, df_l, nt_l = [], [], []
        for i in range(4):
            kc, vc, nt = p10_mod.prefill_r32(e, prompts[i], st_pool[i:i + 1])
            dk, dv = prefill_df_context(e, df_model, prompts[i], st_pool[i:i + 1])
            kv_l.append((kc.cpu(), vc.cpu())); df_l.append((dk, dv)); nt_l.append(nt)
        prefill_cache[Lp] = (kv_l, df_l, nt_l)
        gc.collect(); torch.cuda.empty_cache()

    # Gate Check & select best d_depth in {4, 8} for Hybrid_LCS_DFlash_K8
    print(f"\n=== Phase B: Gate Check ({args.model}) ===", flush=True)
    kv2k, df2k, nt2k = prefill_cache[2048]
    r_ar_g = p10_mod.run_r32_ar(e, kv2k[:1], nt2k[:1], st_pool[:1], [2048], 64, 2048 + 64 + 48, record_toks=True)
    ar_t = r_ar_g["toks"][0][:64]
    gate = {}

    r_fg_g = run_r32_floodgate_k8_e2e(fg_w, e, p10_mod, p12_mod, kv2k[:1], nt2k[:1], st_pool[:1], [2048], 64, 2048 + 64 + 48, record_toks=True)
    ag_fg = sum(a == b for a, b in zip(ar_t, r_fg_g["toks"][0][:64]))
    assert ag_fg == 64, f"[{args.model}] Floodgate GATE FAIL: {ag_fg}/64"
    assert r_fg_g["gamma"] > 1.3 and r_fg_g["accept_rate"] > 0.10, f"[{args.model}] Floodgate low acc: {r_fg_g}"
    gate["Floodgate"] = {"agree": "64/64", "tok_s": r_fg_g["tok_s"], "gamma": r_fg_g["gamma"], "accept_rate": r_fg_g["accept_rate"]}

    r_l_g = p12_mod.run_r32_hybrid_v2(e, kv2k[:1], nt2k[:1], st_pool[:1], [2048], 64, 2048 + 64 + 48, Q_VER=8, d_head=4, use_quest=False, adaptive_tail=False, fixed_tail=0, record_toks=True)
    assert sum(a == b for a, b in zip(ar_t, r_l_g["toks"][0][:64])) == 64
    gate["LCS_v2"] = {"agree": "64/64", "tok_s": round(r_l_g["tok_s"], 2), "gamma": round(r_l_g["gamma"], 3), "accept_rate": round(r_l_g["accept_rate"], 4)}

    # Check d_depth=4 vs d_depth=8 on L=2048 B=1 and L=4096 B=1
    kv4k, df4k, nt4k = prefill_cache[4096]
    d_scores = {}
    for dd in (4, 8):
        r2 = run_r32_lcs_dflash_hybrid_e2e(df_model, e, p10_mod, p12_mod, kv2k[:1], nt2k[:1], df2k[:1], st_pool[:1], [2048], 64, 2048 + 64 + 48, Q_VER=8, d_depth=dd, record_toks=True)
        ag2 = sum(a == b for a, b in zip(ar_t, r2["toks"][0][:64]))
        assert ag2 == 64, f"[{args.model}] Hybrid d={dd} GATE FAIL: {ag2}/64"
        r4 = run_r32_lcs_dflash_hybrid_e2e(df_model, e, p10_mod, p12_mod, kv4k[:1], nt4k[:1], df4k[:1], st_pool[:1], [4096], 64, 4096 + 64 + 48, Q_VER=8, d_depth=dd)
        gate[f"Hybrid_d{dd}_L2k"] = {"agree": "64/64", "tok_s": r2["tok_s"], "gamma": r2["gamma"], "accept_rate": r2["accept_rate"], "head": r2["accept_head"], "tail": r2["accept_tail"], "skip": r2["tail_skip_rate"]}
        gate[f"Hybrid_d{dd}_L4k"] = {"tok_s": r4["tok_s"], "gamma": r4["gamma"], "accept_rate": r4["accept_rate"], "head": r4["accept_head"], "tail": r4["accept_tail"], "skip": r4["tail_skip_rate"]}
        d_scores[dd] = r2["tok_s"] + r4["tok_s"]
    chosen_d = 4 if d_scores[4] >= d_scores[8] else 8
    gate["chosen_d_depth"] = chosen_d
    print(f"  [{args.model} GATE] chosen_d_depth={chosen_d} | {gate}", flush=True)

    # Full Matrix
    rows = []
    for Lp, bs_list, _ in grid:
        kv_l, df_l, nt_l = prefill_cache[Lp]
        for B in bs_list:
            max_ctx = Lp + 128 + 192
            init_lens = [Lp] * B
            idx_st = torch.tensor([b % 4 for b in range(B)], device=device, dtype=torch.long)
            st_b = st_pool[idx_st]
            uq = (B * Lp >= 16384)
            row = {"L": Lp, "B": B, "use_quest": uq}

            for m_key, fn in (
                ("AR", lambda: p10_mod.run_r32_ar(e, kv_l, nt_l, st_b, init_lens, 128, max_ctx)),
                ("Floodgate", lambda: run_r32_floodgate_k8_e2e(fg_w, e, p10_mod, p12_mod, kv_l, nt_l, st_b, init_lens, 128, max_ctx)),
                ("LCS_v2", lambda: p12_mod.run_r32_hybrid_v2(e, kv_l, nt_l, st_b, init_lens, 128, max_ctx, Q_VER=8, d_head=4, use_quest=uq, adaptive_tail=False, fixed_tail=0)),
                ("Hybrid_LCS_DFlash_K8", lambda: run_r32_lcs_dflash_hybrid_e2e(df_model, e, p10_mod, p12_mod, kv_l, nt_l, df_l, st_b, init_lens, 128, max_ctx, Q_VER=8, d_depth=chosen_d)),
            ):
                try:
                    gc.collect(); torch.cuda.empty_cache()
                    r_m = fn()
                    row[m_key] = {k: v for k, v in r_m.items() if k != "toks"}
                    if "tok_s" in row[m_key]:
                        row[m_key]["tok_s"] = round(float(row[m_key]["tok_s"]), 2)
                    if "gamma" in row[m_key]:
                        row[m_key]["gamma"] = round(float(row[m_key]["gamma"]), 3)
                    if "accept_rate" in row[m_key]:
                        row[m_key]["accept_rate"] = round(float(row[m_key]["accept_rate"]), 4)
                    if m_key == "AR":
                        row[m_key]["accept_rate"] = 1.0
                except torch.cuda.OutOfMemoryError:
                    row[m_key] = {"oom": True}
                gc.collect(); torch.cuda.empty_cache()

            row["LoopSpec"] = lc_res["LoopSpec"].get(f"{Lp}_{B}", {"missing": True})
            row["LoopCache"] = lc_res["LoopCache"].get(f"{Lp}_{B}", {"missing": True})
            rows.append(row)
            print(
                f"  [{args.model.upper()} L={Lp} B={B:2d}] AR={row['AR'].get('tok_s',0):6.1f} | "
                f"LS={row['LoopSpec'].get('tok_s',0):6.1f}({row['LoopSpec'].get('gamma',0):.2f}) | "
                f"LC={row['LoopCache'].get('tok_s',0):6.1f}({row['LoopCache'].get('gamma',0):.2f}) | "
                f"FG={row['Floodgate'].get('tok_s',0):6.1f}({row['Floodgate'].get('gamma',0):.2f}) | "
                f"LCS={row['LCS_v2'].get('tok_s',0):6.1f}({row['LCS_v2'].get('gamma',0):.2f}) | "
                f"HYB={row['Hybrid_LCS_DFlash_K8'].get('tok_s',0):6.1f}({row['Hybrid_LCS_DFlash_K8'].get('gamma',0):.2f})",
                flush=True,
            )

    out_p = os.path.join(OUT_ROOT, "results", f"{args.model}_6methods.json")
    with open(out_p, "w") as f:
        json.dump({"model": args.model, "chosen_d_depth": chosen_d, "gate": gate, "rows": rows}, f, indent=2)
    print("SAVED", out_p, flush=True)


if __name__ == "__main__":
    main()
