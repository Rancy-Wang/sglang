"""CPU checks for Context occurrence attention, independent of GPU libraries."""

import argparse
import ast
import importlib
import sys
from functools import partial
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from sglang.kernels.ops.attention.context_interval_attention import (
    IntervalPlan,
    context_interval_attention_ref,
)
from sglang.srt.context_system.capabilities import (
    CONTEXT_ATTENTION_MODES,
    validate_context_config,
)
from sglang.srt.layers.attention import context_backend as ctx
from test_ir import ROOT, args, cases
from test_planner import query_visibility

pytest_plugins = ("test_ir", "test_planner", "test_rules")
MODES = (
    "paged-segment",
    "cascade-segment",
    "packed-mask",
    "cascade-mask",
    "interval",
    "auto",
)


def test_cli_and_gate(monkeypatch):
    monkeypatch.setenv("SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND", "python")
    from sglang.srt.server_args import ServerArgs

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    model_args = ["--model-path", "unused"]
    assert parser.parse_args(model_args).context_attention_mode == "legacy"
    assert CONTEXT_ATTENTION_MODES == ("legacy", *MODES)
    native = NS(
        page_size=1,
        attention_backend="fa3",
        kv_cache_dtype="auto",
        prefill_attention_backend=None,
        decode_attention_backend=None,
        disaggregation_mode="null",
        pp_size=1,
        dcp_size=1,
        attn_cp_size=1,
        speculative_algorithm=None,
        dllm_algorithm=None,
        radix_cache_backend=None,
        enable_deterministic_inference=False,
        device="cpu",
    )
    qwen = NS(
        hf_config=NS(architectures=["Qwen3MoeForCausalLM"]),
        is_multimodal=False,
        dtype=torch.bfloat16,
    )
    v4 = NS(
        hf_config=NS(
            architectures=["DeepseekV4ForCausalLM"], model_type="deepseek_v41"
        ),
        is_multimodal=True,
        dtype=torch.bfloat16,
    )
    ds = NS(**{**vars(native), "page_size": 256, "attention_backend": "dsv4"})
    validate_context_config(native, qwen)
    validate_context_config(ds, v4)
    for mode in CONTEXT_ATTENTION_MODES:
        parsed = parser.parse_args(
            [
                *model_args,
                "--context-attention-mode",
                mode,
                "--context-execution-mode",
                "staged",
            ]
        )
        assert (parsed.context_attention_mode, parsed.context_execution_mode) == (
            mode,
            "staged",
        )
        native.context_attention_mode = ds.context_attention_mode = mode
        for backend in ("flashinfer", "fa3", "triton"):
            native.attention_backend = backend
            validate_context_config(native, qwen)
        if mode in ("legacy", "auto"):
            validate_context_config(ds, v4)
        else:
            with pytest.raises(ValueError, match="legacy or auto"):
                validate_context_config(ds, v4)
    with pytest.raises(SystemExit):
        parser.parse_args([*model_args, "--context-attention-mode", "invalid"])
    for opts, model in ((native, qwen), (ds, v4)):
        opts.context_attention_mode = "invalid"
        with pytest.raises(ValueError, match="attention mode"):
            validate_context_config(opts, model)
    native.context_attention_mode = "interval"
    native.page_size = 256
    with pytest.raises(ValueError, match="page_size=1"):
        validate_context_config(native, qwen)
    native.page_size = 1
    native.enable_deterministic_inference = True
    with pytest.raises(ValueError, match="batch-invariant"):
        validate_context_config(native, qwen)


def sequence(lengths, prefixes, births, count):
    prefix = np.concatenate(prefixes).astype(np.int64)
    return ctx.ContextSequence(
        count,
        tuple(lengths),
        np.cumsum([0, *map(len, prefixes)]),
        prefix,
        np.arange(sum(lengths)),
        prefix,
        np.asarray(births, dtype=np.int64),
    )


def visibility(sequences):
    """Independent per-query occurrence sets including each self triangle."""
    expected = []
    base = 0
    for seq in sequences:
        start = 0
        births = seq.birth_occurrences
        if births is None:
            births = np.arange(
                seq.occurrence_count - sum(seq.query_lengths), seq.occurrence_count
            )
        for j, n in enumerate(seq.query_lengths):
            a, b = seq.prefix_offsets[j : j + 2]
            for i in range(n):
                row = np.r_[seq.prefix_occurrences[a:b], births[start : start + i + 1]]
                expected.append((row + base).tolist())
            start += n
        base += seq.occurrence_count
    return expected


def stage_reads(stage, query_count, window=-1):
    """Unpack FlashInfer's per-request little-endian byte ranges."""
    all_rows = [[] for _ in range(query_count)]
    rows = (
        stage.query_rows.tolist()
        if stage.query_rows is not None
        else range(query_count)
    )
    for j, (n, k) in enumerate(zip(stage.q_lengths, stage.k_lengths)):
        a, x = int(stage.qo[j]), int(stage.kv[j])
        slots = stage.slots[x : x + k].tolist()
        if stage.mask is not None:
            assert len(set(slots)) == k
            left, right = stage.mask_indptr[j : j + 2].tolist()
            bits = np.unpackbits(stage.mask[left:right].numpy(), bitorder="little")
            assert len(bits) == (n * k + 7) // 8 * 8 and not bits[n * k :].any()
            mask = bits[: n * k].reshape(n, k)
        for i in range(n):
            if stage.mask is not None:
                keep = [token for token, live in zip(slots, mask[i]) if live]
            else:
                keep = slots[: k - n + i + 1] if stage.causal else slots
            all_rows[rows[a + i]] = keep if window < 0 else keep[-window - 1 :]
    return all_rows


def plan_reads(stages, count, window=-1):
    if stages.interval is not None:
        p = stages.interval
        actual = []
        for j, n in enumerate(p.qo.diff().tolist()):
            x, y = p.kv[j : j + 2].tolist()
            for i in range(n):
                live = (p.valid_from[x:y] <= i) & (i < p.valid_until[x:y])
                actual.append(p.slots[x:y][live].tolist())
        return actual
    rows = stage_reads(stages.main, count, window)
    if stages.shared:
        shared = stage_reads(stages.shared, count)
        rows = [a + b for a, b in zip(shared, rows)]
    return rows


@pytest.mark.parametrize("bs", [1, 2, 3])
@pytest.mark.parametrize("mode", ["packed-mask", "cascade-mask"])
def test_byte_boundaries(bs, mode):
    sizes = [(7, 9), (13, 17), (65, 129)][:bs]
    sequences = [ctx.ContextSequence.ordinary(k - q, q) for q, k in sizes]
    plan = ctx.ContextAttentionPlan.merge(sequences)
    stage = plan.bind(torch.arange(plan.occurrence_count), mode).mode_plan().main
    assert stage.mask.dtype == torch.uint8
    assert (
        stage.mask_indptr.tolist()
        == np.cumsum([0, *[(q * k + 7) // 8 for q, k in sizes]]).tolist()
    )
    assert stage_reads(stage, sum(n for n, k in sizes)) == visibility(sequences)


@pytest.mark.parametrize("window", [0, 1, 3, 6])
def test_swa_exact_for_gaps_and_overlap(window):
    qp = np.array([8, 9, 10, 11, 12, 13, 14])
    for positions in (qp, np.array([8, 9, 8, 11, 16, 14, 16])):
        kp = np.array([0, 2, 5, 9, 4, 9, 7, 6])
        seq = ctx.ContextSequence(
            15, (7,), np.array([0, 8]), np.arange(8), positions, kp
        )
        slots = torch.randperm(15)
        plan = ctx.ContextAttentionPlan.merge([seq])
        expected = []
        for i, pos in enumerate(positions):
            keys = np.r_[kp, positions[: i + 1]]
            expected.append(
                slots[np.flatnonzero(keys >= pos - window)[-window - 1 :]].tolist()
            )
        for mode in MODES:
            bound = plan.bind(slots, mode)
            stages = bound.mode_plan(window, slots[8:])
            assert plan_reads(stages, 7, window) == expected
            assert bound.mode_plan(window, slots[8:]) is stages


def check_layout(sequences, modes=MODES):
    plan = ctx.ContextAttentionPlan.merge(sequences)
    slots = torch.randperm(plan.occurrence_count)
    expected = [sorted(slots[ids].tolist()) for ids in visibility(sequences)]
    for mode in modes:
        meta = plan.bind(slots, mode)
        stages = meta.mode_plan()
        assert stages is meta.mode_plan()
        assert [sorted(row) for row in plan_reads(stages, meta.query_count)] == expected


def test_compiled_drop_and_cow_versions(compiler, occurrence):
    saw_versions = False
    for i, (tokens, drops, repos) in enumerate(cases()):
        layout = compiler(*args(tokens, drops, repos))
        expected, expiry = query_visibility(tokens, drops, repos)
        start = len(tokens) // 2
        w = occurrence(
            layout, expiry, layout.positions, query_start=start, query_end=len(tokens)
        )
        seq = ctx.ContextSequence.from_window(w)
        pairs = list(
            zip(w.occurrence_raw_tokens.tolist(), w.occurrence_positions.tolist())
        )
        saw_versions |= len(set(pairs)) > len(tokens)
        assert [[pairs[k] for k in row] for row in visibility([seq])] == expected[
            start:
        ]
        if i < 35 or i % 13 == 0:
            check_layout([seq, ctx.ContextSequence.ordinary(5, 2)])
    assert saw_versions


@pytest.mark.parametrize("repos", [False, True])
def test_compiled_insert(context_modules, repos):
    from test_insert_ir import program

    occ = importlib.import_module(context_modules[2].__package__ + ".occurrence")
    for width in (1, 7, 19):
        p = program(context_modules, nested=True, repos=repos, width=width)
        w = occ.compile_occurrence_window(
            p.layout,
            p.visible_until,
            p.layout.positions,
            query_start=0,
            query_end=len(p.input_ids),
        )
        check_layout(
            [ctx.ContextSequence.ordinary(7, 3), ctx.ContextSequence.from_window(w)]
        )


def test_cascade_version_identity_and_disjoint_intervals():
    # The two distinct versions 70/71 share a raw token. 72 is hidden in the
    # middle segment. Birth 73 stays live through the following segments.
    common = np.arange(70)[::-1]
    seq = sequence(
        (2, 1, 2),
        [np.r_[common, 70, 72], np.r_[common, 71, 73], np.r_[common, 71, 72, 73]],
        [73, 74, 75, 76, 77],
        78,
    )
    plain = ctx.ContextSequence.ordinary(3, 2)
    check_layout([plain, seq, plain])
    plan = ctx.ContextAttentionPlan.merge([seq])
    for mode in ("cascade-segment", "cascade-mask"):
        shared = plan.bind(torch.arange(78), mode).mode_plan().shared
        assert shared.slots.tolist() == common.tolist()
    p = plan.bind(torch.arange(78), "interval").mode_plan().interval

    def ranges(idx):
        return sorted(
            zip(
                p.valid_from[p.slots == idx].tolist(),
                p.valid_until[p.slots == idx].tolist(),
            )
        )

    assert ranges(72) == [(0, 2), (3, 5)]
    assert ranges(73) == [(0, 5)] and ranges(74) == [(1, 2)]
    assert ranges(76) == [(3, 5)] and ranges(77) == [(4, 5)]
    for n in (0, 1, 63, 64):
        seq = sequence((1, 1), [np.arange(n)] * 2, [n, n + 1], n + 2)
        plan = ctx.ContextAttentionPlan.merge([seq])
        slots = torch.arange(n + 2)
        masked = plan.bind(slots, "cascade-mask").mode_plan()
        assert (masked.shared is not None) == (n > 0)
        assert masked.main.k_lengths == (2,)
        stages = plan.bind(slots, "cascade-segment").mode_plan()
        assert (stages.shared is not None) == (n == 64)
        if n == 64:
            assert stages.main.k_lengths == (1, 1)  # empty residual prefix


def test_extrema_dead_live_boundary_and_empty_rows():
    start = np.array([0] * 8 + [8] * 8 + [0] * 16 + [9] * 16 + [1, 2, 3])
    end = np.array([2] * 8 + [10] * 8 + [10] * 16 + [10] * 16 + [5, 6, 7])
    plan = IntervalPlan.build(
        [(10, np.arange(51), start, end)], torch.arange(51), block_n=16
    )
    assert plan.extrema.tolist() == [
        [0, 8, 2, 10],
        [0, 0, 10, 10],
        [9, 9, 10, 10],
        [1, 3, 5, 7],
    ]
    for i, (min_f, max_f, min_u, max_u) in enumerate(plan.extrema.tolist()):
        for left in range(10):
            for right in range(left, 10):
                q = np.arange(left, right + 1)[:, None]
                sl = slice(i * 16, (i + 1) * 16)
                active = (q >= start[sl]) & (q < end[sl])
                dead = max_u <= left or min_f > right
                full = max_f <= left and min_u > right
                assert not dead or not active.any()
                assert not full or active.all()
                if i == 0 and (left, right) == (3, 6):
                    assert not active.any() and not dead and not full
    # A genuinely empty row, with and without a zero-valued virtual sink.
    isolated = IntervalPlan.build(
        [(4, np.array([0]), np.array([1]), np.array([2]))], torch.arange(1)
    )
    q = torch.randn(4, 4, 16)
    k = torch.randn(1, 1, 16)
    for sink in (None, torch.arange(4)):
        y, lse = context_interval_attention_ref(
            q, k, k, isolated, sinks=sink, return_lse=True
        )
        assert torch.isfinite(y).all() and not y[[0, 2, 3]].any()
        assert not lse.isnan().any()
        if sink is None:
            assert lse[0].isneginf().all()
        else:
            torch.testing.assert_close(lse[0], sink.float())


def oracle(q, k, v, rows, scale, cap, sinks):
    # Full physical pool and an independent dense SDPA additive mask.
    k = k.repeat_interleave(q.shape[1] // k.shape[1], 1)
    v = v.repeat_interleave(q.shape[1] // v.shape[1], 1)
    visible = torch.zeros(len(q), len(k), dtype=torch.bool)
    for i, ids in enumerate(rows):
        visible[i, ids] = True
    if sinks is not None:
        k = torch.cat((k, torch.zeros_like(k[:1])))
        v = torch.cat((v, torch.zeros_like(v[:1])))
        visible = torch.nn.functional.pad(visible, (0, 1), value=True)
    scores = torch.einsum("qhd,khd->hqk", q, k) * scale
    adjusted = cap * torch.tanh(scores / cap) if cap else scores.clone()
    adjusted.masked_fill_(~visible[None], -torch.inf)
    if sinks is not None:
        adjusted[:, :, -1] = sinks[:, None]
    out = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(0, 1),
        k.transpose(0, 1),
        v.transpose(0, 1),
        attn_mask=adjusted - scores,
        scale=scale,
    )
    return out.transpose(0, 1), adjusted.logsumexp(-1).T


class PagedFA2:
    """Simulate the pinned API's bit-pointer bug and base-two LSE on CPU."""

    plans = 0

    def __init__(self, workspace, layout, backend):
        assert layout == "NHD" and backend == "fa2"

    def plan(self, qo, kv, slots, last, nq, nk, dim, page_size, **kw):
        PagedFA2.plans += 1
        assert page_size == 1 and last.tolist() == [1] * (len(kv) - 1)
        assert slots.dtype == qo.dtype == kv.dtype == torch.int32
        self.qo, self.kv, self.slots = qo, kv, slots
        self.kw = kw
        self.mask = kw["packed_custom_mask"]
        if self.mask is not None:
            self._mask_indptr_buf = torch.zeros_like(qo)
            self._mask_indptr_buf[1:] = (qo.diff() * kv.diff()).cumsum(0)

    def run(self, q, pool, return_lse):
        k, v = pool
        assert k.shape[1] == 1 and v.shape == k.shape
        k = k.squeeze(1).repeat_interleave(q.shape[1] // k.shape[2], 1)
        v = v.squeeze(1).repeat_interleave(q.shape[1] // v.shape[2], 1)
        ys, lses = [], []
        for i, (n, m) in enumerate(
            zip(self.qo.diff().tolist(), self.kv.diff().tolist())
        ):
            ids = self.slots[self.kv[i] : self.kv[i + 1]]
            query = q[self.qo[i] : self.qo[i + 1]]
            scores = torch.einsum("qhd,khd->qhk", query, k[ids]) * self.kw["sm_scale"]
            cap = self.kw["logits_soft_cap"]
            if cap:
                scores = cap * torch.tanh(scores / cap)
            if self.mask is not None:
                a, b = self._mask_indptr_buf[i : i + 2]
                bits = np.unpackbits(self.mask[a:b].numpy(), bitorder="little")
                active = torch.from_numpy(bits[: n * m].reshape(n, m)).bool()
                scores.masked_fill_(~active[:, None], -torch.inf)
            elif self.kw["causal"]:
                scores.masked_fill_(
                    torch.ones(n, m, dtype=torch.bool).triu(m - n + 1)[:, None],
                    -torch.inf,
                )
            ys.append(torch.einsum("qhk,khd->qhd", scores.softmax(-1), v[ids]))
            lses.append(scores.logsumexp(-1) / np.log(2.0))
        out = torch.cat(ys)
        return (out, torch.cat(lses)) if return_lse else out


@pytest.mark.parametrize("mode", MODES)
def test_random_attention_end_to_end(mode, monkeypatch):
    monkeypatch.setitem(
        sys.modules, "flashinfer", NS(BatchPrefillWithPagedKVCacheWrapper=PagedFA2)
    )
    rng = np.random.default_rng(19499)
    torch.manual_seed(19499)
    for trial in range(20):
        n = 72 if trial % 3 else 5
        lengths = rng.integers(1, 7, size=4).tolist()
        total = sum(lengths)
        # IDs n,n+1 are different versions. n+2 drops and reappears.
        births = rng.permutation(total) + n + 3
        prefixes = []
        offset = 0
        for j, size in enumerate(lengths):
            prefix = np.r_[np.arange(n), n + min(j, 1), births[:offset]]
            if j != 1:
                prefix = np.r_[prefix, n + 2]
            prefixes.append(rng.permutation(prefix))
            offset += size
        seq = sequence(lengths, prefixes, births, n + 3 + total)
        plain = ctx.ContextSequence.ordinary(3, 4)
        batch = [plain, seq, plain] if trial % 2 else [seq]
        plan = ctx.ContextAttentionPlan.merge(batch)
        slots = torch.randperm(plan.occurrence_count)
        meta = plan.bind(slots, mode)
        stages = meta.mode_plan()
        q = torch.randn(meta.query_count, 4, 16)
        k, v = [torch.randn(plan.occurrence_count, 1 + trial % 2, 16) for _ in range(2)]
        sinks = torch.randn(4) if trial % 4 >= 2 else None
        cap = 1.7 if trial % 2 else 0.0
        rows = [slots[ids].tolist() for ids in visibility(batch)]
        gold, normalizers = oracle(q, k, v, rows, 0.23, cap, sinks)
        options = {
            "sm_scale": 0.23,
            "logit_cap": cap,
            "sinks": sinks,
            "return_lse": True,
        }
        if mode == "interval":
            out, lse = context_interval_attention_ref(
                q, k, v, stages.interval, **options
            )
        else:
            calls = PagedFA2.plans
            for _ in range(48 if trial == 1 else 1):
                assert meta.mode_plan() is stages
                out, lse = ctx.execute_context_stages(
                    stages, q, k, v, workspace=torch.empty(0), **options
                )
            assert PagedFA2.plans - calls == 1 + int(stages.shared is not None)
        assert (gold - out).abs().max() < 1e-5
        assert (normalizers - lse).abs().max() < 1e-5


def test_flashinfer_workspace_reused_across_forwards(monkeypatch):
    # Use the meta device to exercise the allocation path without reserving
    # 128 MiB of real memory or requiring a FlashInfer installation.
    monkeypatch.setattr(ctx, "_FLASHINFER_WORKSPACES", {})
    seen = []

    def run(stage, query, k, v, *, workspace, **kwargs):
        seen.append(workspace)
        return query, None

    monkeypatch.setattr(ctx, "_flashinfer_stage", run)
    q = torch.empty((1, 1, 16), device="meta")
    explicit = torch.empty(1, dtype=torch.uint8, device=q.device)
    for supplied in (None, explicit, None):
        plan = ctx.ContextAttentionPlan.merge([ctx.ContextSequence.ordinary(0, 1)])
        stages = plan.bind(torch.arange(1), "packed-mask").mode_plan()
        ctx.execute_context_stages(stages, q, q, q, sm_scale=0.25, workspace=supplied)

    first, override, second = seen
    assert first is second is ctx._FLASHINFER_WORKSPACES[q.device]
    assert first.dtype == torch.uint8 and first.numel() == 128 << 20
    assert override is explicit and override is not first


def test_empty_branch_safe_merge():
    a = torch.tensor([[0.0, -torch.inf, -torch.inf]])
    b = torch.tensor([[-torch.inf, 1.0, -torch.inf]])
    first = torch.tensor([[[1.0], [torch.nan], [torch.nan]]])
    other = torch.tensor([[[torch.nan], [3.0], [torch.nan]]])
    out, lse = ctx.merge_context_states(first, a, other, b)
    assert out.flatten().tolist() == [1.0, 3.0, 0.0]
    assert lse.tolist() == [[0.0, 1.0, -torch.inf]]


def backend_functions(filename, names):
    # Linux-only dispatch imports CUDA extensions. Exercise its actual Python
    # adapters and signature checks without loading a fake model runtime.
    path = ROOT / "python/sglang/srt/layers/attention" / filename
    selected = [
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    ns = {
        "torch": torch,
        "partial": partial,
        "flash_attention_with_sink": ctx.flash_attention_with_sink,
        "_MAX_CONTEXT_PAGE_TABLE_ENTRIES": 2048,
    }
    exec(compile(ast.Module(selected, []), str(path), "exec"), ns)  # noqa: S102 - repository source only
    return ns


def test_fa3_signature_and_page_one_fallback():
    ns = backend_functions(
        "flashattention_backend.py", {"_context_fa3_tables", "context_fa3_paged"}
    )
    seq = sequence([1, 2], [np.array([0, 1]), np.array([0, 1, 2])], [2, 3, 4], 5)
    plan = ctx.ContextAttentionPlan.merge([seq])
    slots = torch.tensor([9, 8, 7, 6, 5])

    def stage():
        return plan.bind(slots, "paged-segment").mode_plan().main

    q = torch.randn(3, 2, 8)
    pool = torch.randn(10, 1, 8)

    def run(s, fn):
        return ns["context_fa3_paged"](
            s, q, pool, pool, kernel=fn, scale=0.25, cap=0.0, window=-1, need_lse=True
        )

    assert run(stage(), lambda x: x) is None
    calls = []

    def impl(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        max_seqlen_q,
        return_softmax_lse,
        softcap,
        window_size,
        **kwargs,
    ):
        assert k_cache.shape == (10, 1, 1, 8) and k_cache.data_ptr() == pool.data_ptr()
        assert v_cache.data_ptr() == pool.data_ptr()
        assert page_table.tolist() == [[9, 8, 7, 0, 0], [9, 8, 7, 6, 5]]
        assert cache_seqlens.tolist() == [3, 5] and cu_seqlens_q.tolist() == [0, 1, 3]
        calls.append(page_table.data_ptr())
        if len(calls) == 3:
            raise RuntimeError("page size is not supported")
        return q, torch.ones(2, 3)

    s = stage()
    for _ in range(2):
        assert run(s, partial(ctx.flash_attention_with_sink, impl))[1].shape == (3, 2)
    assert calls[0] == calls[1]
    assert run(s, impl) is None and run(s, impl) is None and len(calls) == 3
    ns["_MAX_CONTEXT_PAGE_TABLE_ENTRIES"] = 9
    assert run(stage(), impl) is None and len(calls) == 3


def test_triton_split_prefix_and_birth():
    ns = backend_functions("triton_backend.py", {"_context_triton_stage"})
    seq = sequence([1, 2], [np.arange(70), np.arange(71)], [70, 71, 72], 73)
    s = (
        ctx.ContextAttentionPlan.merge([seq])
        .bind(torch.arange(73), "cascade-segment")
        .mode_plan()
    )
    q, k = torch.randn(3, 4, 8), torch.randn(3, 1, 8)
    pool = torch.randn(73, 1, 8)

    def check_kernel(
        query, bk, bv, out, kp, vp, qo, kv, slots, mask, causal, *args, **kw
    ):
        assert kp is pool and vp is pool and bk is k and bv is k
        assert kw["skip_extend"] == (not causal) and kw["lse_extend"].shape == (3, 4)
        if causal:
            assert (
                qo.tolist() == [0, 1, 3]
                and kv.tolist() == [0, 0, 1]
                and slots.tolist() == [70]
            )
        else:
            assert (
                qo.tolist() == [0, 3]
                and kv.tolist() == [0, 70]
                and slots.tolist() == list(range(70))
            )

    for stage in (s.shared, s.main):
        ns["_context_triton_stage"](
            stage,
            q,
            pool,
            pool,
            kernel=check_kernel,
            birth_k=k,
            birth_v=k,
            scale=0.25,
            cap=0.0,
            window=-1,
            need_lse=True,
        )


def test_lazy_segment_binding_and_write_before_read(monkeypatch):
    from sglang.srt import runtime_context

    seq = ctx.ContextSequence.ordinary(4, 3)
    plan = ctx.ContextAttentionPlan.merge([seq])
    empty = torch.empty(0, dtype=torch.int32)
    slots = torch.arange(7)
    seen = []

    def bind(inputs, mode):
        meta = inputs.attention_plan.bind(inputs.occurrence_slots, mode)
        return ctx.ContextForwardMetadata(
            meta, None, {0: NS(apply=lambda: seen.append("cow"))}
        )

    inputs = ctx.ContextPrefillInput(
        plan, slots, empty, empty, empty.reshape(0, 2), NS(bind=bind)
    )
    monkeypatch.setattr(
        runtime_context, "get_schedule", lambda: NS(context_attention_mode="interval")
    )
    context = inputs.bind(NS())
    meta = context.full
    assert meta.attention_mode == "interval" and meta.kv_indices is None
    assert not meta.native_plans
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.mem_cache.memory_pool",
        NS(KVWriteLoc=lambda *args: args),
    )
    layer = NS(
        layer_id=0,
        k_scale=None,
        v_scale=None,
        is_cross_attention=False,
        sliding_window_size=-1,
        head_dim=16,
        tp_q_head_num=4,
    )
    kp, vp = torch.randn(7, 2, 16), torch.randn(7, 2, 16)

    def buffers(_):
        assert seen[-1] == "cow"
        return kp, vp

    pool = NS(set_kv_buffer=lambda *args: seen.append("write"), get_kv_buffer=buffers)
    batch = NS(context_attention=context, out_cache_loc=slots[4:], spec_info=None)
    translator = NS(sliding_window_write_loc_for=lambda x: None)
    for save in (True, False):
        _, stages, q, key, value = ctx.prepare_native_context(
            torch.randn(8, 64), kp[4:], vp[4:], layer, batch, pool, translator, save
        )
        assert stages is meta.native_plans[("interval", -1)]
        assert q.shape == (3, 4, 16) and key is kp and value is vp
        assert meta.kv_indices is None and len(meta.native_plans) == 1
    assert seen == ["write", "cow", "cow"]
    lazy = plan.bind(slots, "auto")
    assert lazy.use_native_extend(-1)
    legacy = plan.bind(slots)
    tensors = lazy.extend_fields()
    for a, b, c in zip(tensors, legacy.extend_fields(), lazy.extend_fields()):
        assert a is c and torch.equal(a, b)


@pytest.mark.parametrize(
    "filename",
    ["flashattention_backend.py", "flashinfer_backend.py", "triton_backend.py"],
)
def test_mode_work_is_guarded_by_context_prefill(filename):
    # All production references must be dominated by the existing Context
    # guard in forward_extend. The native paths must not read the new mode.
    path = ROOT / "python/sglang/srt/layers/attention" / filename
    tree = ast.parse(path.read_text())

    def mode_names(node):
        return {getattr(n, "attr", getattr(n, "id", "")) for n in ast.walk(node)} & {
            "attention_mode",
            "context_attention_mode",
            "mode_plan",
            "use_native_extend",
            "execute_context_stages",
        }

    methods = {
        n.name: n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef)
        and n.name in ("forward_extend", "forward_decode")
    }
    assert not mode_names(methods["forward_decode"])
    extend = methods["forward_extend"]
    assert "execute_context_stages" in mode_names(extend)
    for stmt in extend.body:
        if mode_names(stmt):
            assert isinstance(stmt, ast.If)
            assert ast.unparse(stmt.test) in (
                "getattr(self.forward_metadata, 'context_attention', None) is not None",
                "context is not None",
            )
            assert not stmt.orelse


def test_insufficient_cascade_savings_and_mixed_rows():
    # 64 common IDs, but too few saved page reads to justify the second call.
    seq = sequence([1, 1], [np.r_[0:64, 64:500], np.r_[0:64, 500:936]], [936, 937], 938)
    plan = ctx.ContextAttentionPlan.merge([seq])
    assert plan.bind(torch.arange(938), "cascade-segment").mode_plan().shared is None
    interleaved = [
        ctx.ContextSequence.ordinary(1, 1),
        seq,
        ctx.ContextSequence.ordinary(2, 1),
        seq,
    ]
    p = ctx.ContextAttentionPlan.merge(interleaved)
    stages = p.bind(torch.arange(p.occurrence_count), "cascade-mask").mode_plan()
    assert stages.shared.query_rows.tolist() == [1, 2, 4, 5]
    check_layout(interleaved)
