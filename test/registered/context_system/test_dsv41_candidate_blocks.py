"""CPU oracles for the V4.1 torch candidate consumer, without CUDA imports."""

import os
from types import SimpleNamespace as NS

import pytest
import torch
from test_dsv41_context import INDEX, definitions


def _pin_api(mode):
    return definitions(
        "../kernels/ops/attention/dsv4/candidate_blocks.py",
        "_candidate_pin_mode",
        "_newest_nonempty_block",
        "select_candidate_block_ids",
        _CANDIDATE_PIN_MODE=mode,
        os=os,
        F=torch.nn.functional,
    )


def test_candidate_pin_env(monkeypatch):
    name = "SGLANG_DSV41_CANDIDATE_PIN_MODE"
    read = _pin_api("current")._candidate_pin_mode
    monkeypatch.delenv(name, raising=False)
    assert read() == "current"
    for mode in ("current", "redirect", "none"):
        monkeypatch.setenv(name, mode)
        assert read() == mode
    for bad in ("", "false", "CURRENT", "redirect "):
        monkeypatch.setenv(name, bad)
        with pytest.raises(ValueError, match=name):
            read()


@pytest.mark.parametrize("mode", ["current", "redirect", "none"])
def test_candidate_pin_masks(mode):
    pick = _pin_api(mode).select_candidate_block_ids
    # Empty tail, partial tail, all empty, full tail, zero length.
    logits = torch.full((5, 19), -torch.inf)
    logits[[0, 1, 3], :8] = 9
    logits[[0, 1, 3], 8:16] = 1
    logits[1, 18] = 0
    lens = torch.tensor([19, 19, 19, 16, 0])[:, None]
    original = logits.clone()
    pinned = mode != "none"
    expected = [int(mode == "redirect"), 2 if pinned else 0, -1, int(pinned), -1]
    assert pick(logits, lens, 1, 8, exclude_empty=True).flatten().tolist() == expected
    wide = pick(logits, lens, 8, 8, exclude_empty=True)
    assert wide.dtype == torch.int32
    assert wide.sort().values.tolist() == [
        [-1, 0, 1],
        [0, 1, 2],
        [-1, -1, -1],
        [-1, 0, 1],
        [-1, -1, -1],
    ]
    assert torch.equal(logits, original)
    assert pick(logits[1:2], 19, 1, 8).item() == (2 if pinned else 0)
    assert pick(logits[0:1], 19, 1, 8).item() == (2 if pinned else 0)


@pytest.mark.parametrize("mode", ["current", "redirect", "none"])
def test_candidate_pin_real_budget(mode):
    api = _pin_api(mode)
    scores = torch.arange(2050, 0, -1, dtype=torch.float32)[None, :]
    scores[:, -1] = -torch.inf
    logits = scores.repeat_interleave(8, dim=1)
    target = api._newest_nonempty_block(scores, 2049)
    assert target.item() == 2048
    blocks = api.select_candidate_block_ids(
        logits, logits.size(1), 2048, 8, exclude_empty=True
    )
    assert blocks.shape == (1, 2048)
    expected = set(range(2047)) | {2048 if mode == "redirect" else 2047}
    assert set(blocks[0].tolist()) == expected


@pytest.fixture(scope="module")
def api():
    candidates = definitions(
        "../kernels/ops/attention/dsv4/candidate_blocks.py",
        "topk_among_blocks",
        F=torch.nn.functional,
    )
    scoring = definitions(
        INDEX + "scoring.py",
        "_torch_score_budget_bytes",
        "_score_chunks",
        "prefill_requests",
        "visible_mask",
        "write_prefill",
        RequestScores=NS,
        ChunkScores=NS,
        os=os,
    )
    backend = definitions(
        INDEX + "dense_blocks.py",
        "DenseBlocksBackend",
        topk_among_blocks=candidates.topk_among_blocks,
        **vars(scoring),
    ).DenseBlocksBackend
    scores = definitions(
        "layers/attention/dsv4/dsv41_sparse.py", "DeepseekV41Indexer.scores"
    ).scores
    return NS(
        backend=backend,
        score=lambda q, k, w: scores(None, q, k, w),
        scoring=scoring,
        topk=candidates.topk_among_blocks,
    )


def test_score_budget_env(api, monkeypatch):
    name = "SGLANG_DSV41_TORCH_SCORE_BUDGET_BYTES"
    read = api.scoring._torch_score_budget_bytes
    monkeypatch.delenv(name, raising=False)
    assert read() == 512 << 20
    monkeypatch.setenv(name, "65536")
    assert read() == 65536
    for invalid in ("0", "-1", "", "1.5", "128MiB"):
        monkeypatch.setenv(name, invalid)
        with pytest.raises(ValueError, match=name):
            read()


def reference_scores(q, k, weights):
    scores = torch.einsum("bhd,nd->bhn", q, k)
    return (scores.relu() * weights.unsqueeze(-1)).sum(dim=1).float()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_scores_bitwise(api, dtype, weight_dtype):
    rng = torch.Generator().manual_seed(47)
    q = torch.randn(7, 32, 128, generator=rng).to(dtype)
    k = torch.randn(513, 128, generator=rng).to(dtype)
    weights = torch.randn(7, 32, generator=rng).to(weight_dtype)
    expected = reference_scores(q, k, weights)
    actual = api.score(q, k, weights)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("layout", ["missing", "interleaved", "stale"])
def test_request_row_grouping(api, monkeypatch, layout):
    compare_full(
        api, monkeypatch, 37, 2, True, lengths=(207, 29), width=6, layout=layout
    )


@pytest.mark.parametrize("akv", [False, True])
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("seed", [11, 47, 89])
def test_candidate_consumer_oracle(api, monkeypatch, seed, ratio, akv):
    # The first request needs multiple score chunks. The second fits in the
    # published width, but is padded because it shares the first one's batch.
    compare_full(api, monkeypatch, seed, ratio, akv, lengths=(203, 13), width=5)


@pytest.mark.parametrize("akv", [False, True])
def test_long_partial_block_and_padding(api, monkeypatch, akv):
    compare_full(api, monkeypatch, 13, 1, akv, lengths=(262141, 15), width=2048)


def test_no_candidates(api, monkeypatch):
    compare_full(api, monkeypatch, 19, 1, True, lengths=(101, 17), width=0)


@pytest.mark.parametrize("akv", [False, True])
def test_bf16_candidate_consumer(api, monkeypatch, akv):
    compare_full(api, monkeypatch, 73, 1, akv, lengths=(617, 37), width=11, bf16=True)


def test_overlapping_candidates_share_one_dequant(api, monkeypatch):
    # Each row shifts the 2048-block window by one block.
    candidates = torch.arange(32)[:, None] + torch.arange(2048)
    reads, scratch = compare_full(
        api,
        monkeypatch,
        17,
        1,
        True,
        lengths=(262141,),
        width=2048,
        heads=32,
        candidates=candidates,
    )
    assert len(reads) == 1
    assert scratch == [(4, 262141)] * 8


def test_disjoint_candidates_reuse_keys_across_score_chunks(api, monkeypatch):
    # Exactly four FP32 rows fit the 128 MiB test budget at 262144.
    candidates = torch.arange(15 * 2048).view(15, 2048)
    reads, scratch = compare_full(
        api,
        monkeypatch,
        29,
        1,
        True,
        lengths=(262144,),
        width=2048,
        heads=32,
        candidates=candidates,
    )
    assert len(reads) == 1
    assert scratch == [(4, 262144)] * 3 + [(3, 262144)]


def compare_full(
    api,
    monkeypatch,
    seed,
    ratio,
    akv,
    *,
    lengths,
    width,
    bf16=False,
    heads=3,
    candidates=None,
    layout="contiguous",
):
    generator = torch.Generator().manual_seed(seed)

    def rand(low, high, *shape):
        return torch.randint(low, high, shape, generator=generator)

    block_size = 8
    capacity = max(lengths)
    long = capacity > 16384
    topk = 512 if long else 19
    budget = (128 << 20) if long else 4096
    monkeypatch.setitem(
        api.scoring.prefill_requests.__globals__, "_TORCH_SCORE_BUDGET_BYTES", budget
    )
    # Scramble physical placement and request order. Multiple rows share a
    # slot table but have different causal lengths and candidate lists.
    compressed = torch.randperm(2 * capacity, generator=generator).view(2, -1)
    table = (compressed * ratio).repeat_interleave(ratio, dim=1)
    active = torch.tensor([False, True])
    visible = rand(0, 4, 2, capacity * ratio) == 0
    visible[0] = False  # an inactive slot must ignore stale mask contents
    visible[1, -1] = True
    rows = candidates.size(0) if candidates is not None else (4 if long else 13)
    req = torch.tensor([1, 0][: len(lengths)]).repeat_interleave(rows)
    lengths_per_row = torch.cat([torch.linspace(1, n, rows).long() for n in lengths])
    positions = lengths_per_row * ratio - 1
    # Small integer operands create frequent exact ties. Top-k must see the
    # original flattened block order, including duplicates and padding.
    q = rand(-2, 3, len(req), heads, 8).float()
    weights = rand(-1, 3, len(req), heads).float()
    keys = rand(-2, 3, 2 * capacity, 8).float()
    if bf16:
        q = torch.randn(len(req), heads, 128, generator=generator).bfloat16()
        weights = torch.randn(len(req), heads, generator=generator).bfloat16()
        keys = torch.randn(2 * capacity, 128, generator=generator).bfloat16()
    blocks = torch.full((len(req), width), -1, dtype=torch.int32)
    for i, length in enumerate(lengths):
        n = (length + block_size - 1) // block_size
        part = blocks[i * rows : (i + 1) * rows]
        if i == 0 and candidates is not None:
            part.copy_(candidates)
        elif width:
            part[:] = rand(-1, n, rows, width)
            part[0] = -1
            part[1, 0] = n + 9
            part[-1, :2] = n - 1
            part[-1, 2] = 0
            part[-1, 3] = -1

    sizes = [0] + [rows] * len(lengths)
    if layout == "missing":
        sizes = None
    elif layout == "stale":
        sizes = [len(req)]
    elif layout == "interleaved":
        order = torch.arange(len(req)).view(2, rows).flip(1).T.flatten()
        req, positions, lengths_per_row, blocks = (
            x[order] for x in (req, positions, lengths_per_row, blocks)
        )

    reads = []
    scratch = []

    def dequant(layer, slots):
        assert layer == 20
        reads.append(slots.clone())
        return keys[slots]

    def score(query, k, w):
        scratch.append((len(query), len(k)))
        return api.score(query, k, w)

    pool = NS(
        dsv4_akv_enabled=akv,
        dsv4_akv_visible=visible,
        dsv4_akv_active=active,
        get_low_ratio_index_k_dequant=dequant,
    )
    inputs = NS(
        req_rows=req,
        rows_per_request=sizes,
        seq_lens_cpu=[capacity * ratio] * len(lengths),  # not tail lengths
        positions=positions,
        layer_id=20,
        compress_ratio=ratio,
        q_lora=q,
        freqs_cis=torch.zeros(capacity * ratio),
        x=weights,
        indexer=NS(
            queries=lambda query, _: query,
            head_weights=lambda x: x,
            scores=score,
            index_topk=topk,
        ),
    )
    backend = api.backend(
        token_to_kv_pool=pool,
        req_to_token=table,
        candidate_topk_blocks=width,
        candidate_block_size=block_size,
        use_deep_gemm_prefill=False,
    )
    out = NS(
        page_indices=torch.empty(len(req), topk, dtype=torch.int32),
        raw_indices=torch.empty(len(req), topk, dtype=torch.int32),
    )

    def reset():
        out.page_indices.fill_(-1)
        out.raw_indices.fill_(-1)

    out.reset = reset
    backend.consume_prefill(inputs, NS(blocks=blocks), out)
    # Use the original out-of-place scoring formula as the dense oracle.
    for r, lc in zip((1, 0), lengths):
        tok = torch.where(req == r)[0]
        lens = lengths_per_row[tok]
        slots = compressed[r, :lc]
        # Keep the dense oracle's [queries, heads, lc] temporary small at 262K.
        dense_keys = keys[slots]
        dense_rows = max(1, (8 << 20) // (heads * lc))
        scores = torch.cat(
            [
                reference_scores(q[t], dense_keys, weights[t])
                for t in tok.split(dense_rows)
            ]
        )
        scores.masked_fill_(torch.arange(lc)[None, :] >= lens[:, None], -torch.inf)
        if akv and active[r]:
            mask = visible[r, : lc * ratio].view(-1, ratio).any(dim=1)
            scores.masked_fill_(~mask, -torch.inf)
        k = min(topk, lc)
        chosen = api.topk(scores, lens, blocks[tok], k, block_size)
        chosen = chosen.masked_fill(chosen < 0, lc).sort(dim=-1).values
        expected = torch.full_like(out.raw_indices[tok], -1)
        expected[:, :k] = chosen.masked_fill(chosen == lc, -1).int()
        physical = torch.where(expected < 0, -1, slots[expected.clamp_min(0).long()])
        assert torch.equal(out.raw_indices[tok], expected)
        assert torch.equal(out.page_indices[tok], physical.int())

    if not width:
        assert not reads and not scratch
        return
    assert all(n * q.size(1) * m * q.element_size() <= budget for n, m in scratch)
    assert len(reads) == len(lengths)
    for read, r, lc in zip(reads, (1, 0), lengths):
        assert torch.equal(read, compressed[r, :lc])
    return reads, scratch
