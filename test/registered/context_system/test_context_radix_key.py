"""Exercise the production RadixKey class without initializing the CUDA runtime."""

import ast
import hashlib
import random
from array import array

import pytest
import torch
from test_ir import ROOT, args, cases, load_file

pytest_plugins = ("test_ir",)


@pytest.fixture(scope="module")
def key_types():
    path = ROOT / "python/sglang/srt/mem_cache/radix_cache.py"
    source = ast.parse(path.read_text())
    key_class = next(
        n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "RadixKey"
    )
    # Execute the actual class, including slices, limits and native LCP. Importing
    # the complete module would initialize unrelated hardware/model dependencies.
    module = ast.Module(body=[source.body[0], key_class], type_ignores=[])
    namespace = {"array": array, "torch": torch}
    namespace["get_hash_str"] = lambda key, prior: hashlib.sha256(
        (prior or "").encode() + array("q", key).tobytes()
    ).hexdigest()
    exec(compile(module, str(path), "exec"), namespace)  # noqa: S102 - local source under test
    ir = load_file("context_key_ir", ROOT / "python/sglang/srt/context_system/ir.py")
    return namespace["RadixKey"], ir.ContextKeyData


def make_key(types, layout):
    key, data = types
    return key(
        array("q", layout.records[layout.token_to_key, 1].tolist()),
        context=data.from_layout(layout),
    )


def units(layout):
    records = layout.records.tolist()
    previous = 0
    result = []
    for index in layout.token_to_key.tolist():
        result.append(records[previous : index + 1])
        previous = index + 1
    return result


def prefix(a, b):
    count = 0
    for x, y in zip(a, b):
        if x != y:
            break
        count += 1
    return count


def test_structured_native_key_tokens_and_slices(compiler, key_types):
    rng = random.Random(49238)
    for tokens, drops, reposition in cases():
        layout = compiler(*args(tokens, drops, reposition))
        key = make_key(key_types, layout)
        oracle = units(layout)
        assert len(key) == len(tokens)
        assert list(key) == tokens
        other = make_key(key_types, compiler(*args(tokens, drops, [])))
        other_units = units(compiler(*args(tokens, drops, [])))
        assert key.match(other) == prefix(oracle, other_units)
        assert key.page_aligned(1) is key
        for _ in range(16):
            start = rng.randrange(len(tokens))
            end = rng.randrange(start + 1, len(tokens) + 1)
            edge = key[start:end]
            assert edge.context is key.context
            assert edge.match_at(key, start) == end - start
            assert edge.match_at(other, start) == prefix(
                oracle[start:end], other_units[start:]
            )
            assert edge.child_key() == key.child_key_at(start)
            assert (edge.child_key() == other.child_key_at(start)) == (
                edge.match_at(other, start) >= 1
            )


def test_plain_prefix_shares_native_keys_and_namespaces(compiler, key_types):
    Key, _ = key_types
    tokens = list(range(96))
    context = make_key(key_types, compiler(*args(tokens, {32: [(2, 9)]}, [])))
    plain = Key(array("q", tokens))
    assert context.match(plain) == plain.match(context) == 32
    assert context.child_key() == plain.child_key()
    assert context[32:].child_key() != plain[32:].child_key()
    assert context[33:].match(plain[33:]) == 63
    for key in (context, plain):
        key.extra_key, key.cache_salt = "adapter", "tenant"
        assert key[1:4].extra_key == "adapter"
        assert key[1:4].cache_salt == "tenant"
    assert context.match(plain) == 32
    plain.cache_salt = "different"
    with pytest.raises(ValueError, match="cache_salt"):
        context.match(plain)


def test_event_identity_final_positions_and_tail_events(compiler, key_types):
    tokens = [7] * 10
    drop_a = make_key(key_types, compiler(*args(tokens, {4: [(0, 1)]}, [])))
    drop_b = make_key(key_types, compiler(*args(tokens, {4: [(1, 2)]}, [])))
    assert drop_a.match(drop_b) == 4  # Same text and length, different history.
    assert drop_a[4:].child_key() != drop_b[4:].child_key()
    repos = make_key(key_types, compiler(*args(tokens, {4: [(0, 1)]}, [9])))
    assert repos.match(drop_a) == 1  # The dropped first token was never rotated.
    # Tail Drop changes no already-computed KV; its event must join the next
    # real token. Tail Reposition changed positions and was distinguished above.
    tail = make_key(key_types, compiler(*args(tokens, {10: [(0, 1)]}, [])))
    plain = key_types[0](array("q", tokens))
    assert tail.match(plain) == 10
    later = make_key(key_types, compiler(*args(tokens + [7], {10: [(0, 1)]}, [])))
    assert later[:10].match(tail) == 10
    assert later[10:].child_key() != plain[:1].child_key()
    assert drop_a.hash_page(4, 8) != drop_b.hash_page(4, 8)
    with pytest.raises(ValueError, match="bigrams"):
        drop_a.maybe_to_bigram_view(True)


def test_retry_preserves_events_and_ignores_only_token_positions(compiler, key_types):
    for tokens, drops, reposition in cases():
        target = make_key(key_types, compiler(*args(tokens, drops, reposition)))
        plain_repos = make_key(key_types, compiler(*args(tokens, drops, [])))
        left = units(compiler(*args(tokens, drops, reposition)))
        right = units(compiler(*args(tokens, drops, [])))
        for sequence in (left, right):
            for unit in sequence:
                unit[-1][2] = 0
        assert target.match_at(plain_repos, 0, context_retry=True) == prefix(
            left, right
        )
        assert (
            target.context_retry_child_key() == plain_repos.context_retry_child_key()
        ) == (prefix(left, right) > 0)


def test_retry_keeps_delta_endpoints_and_reposition_boundaries(compiler, key_types):
    tokens = [7] * 10
    left = make_key(key_types, compiler(*args(tokens, {4: [(0, 1)]}, [])))
    right = make_key(key_types, compiler(*args(tokens, {4: [(0, 2)]}, [])))
    assert left.match_at(right, 0, context_retry=True) == 4
    assert left[4:].context_retry_child_key() != right[4:].context_retry_child_key()
    early = make_key(key_types, compiler(*args(tokens, {4: [(0, 1)]}, [5])))
    late = make_key(key_types, compiler(*args(tokens, {4: [(0, 1)]}, [6])))
    assert early.match_at(late, 0, context_retry=True) == 6
    assert early[6:].context_retry_child_key() != late[6:].context_retry_child_key()
    for key in (left, right, early, late):
        records = torch.tensor(key.context.records).reshape(-1, 3)
        retry = torch.tensor(key.context.retry_records).reshape(-1, 3)
        virtual = records[:, 0] != 0
        assert torch.equal(records[virtual], retry[virtual])
        assert torch.count_nonzero(retry[~virtual, 2]) == 0


@pytest.mark.parametrize("page_size", [4, 16, 64])
def test_context_rejects_large_pages_but_native_keys_keep_them(
    compiler, key_types, page_size
):
    Key, _ = key_types
    tokens = list(range(128))
    context = make_key(key_types, compiler(*args(tokens, {64: [(0, 16)]}, [])))
    plain = Key(array("q", tokens))
    for operation in (
        lambda: context.page_aligned(page_size),
        lambda: context.child_key(page_size),
        lambda: context.match(context, page_size),
        lambda: context.match(plain, page_size),
        lambda: plain.match(context, page_size),
        lambda: context.match_at(context, 0, page_size, context_retry=True),
    ):
        with pytest.raises(ValueError, match="page_size=1"):
            operation()
    assert len(plain.page_aligned(page_size)) == len(tokens)
    assert plain.match(plain, page_size) == len(tokens)
    assert plain.child_key(page_size) == tuple(tokens[:page_size])


def test_decode_suffix_matches_full_compiler_and_preserves_published_edges(
    compiler, key_types
):
    Key, Data = key_types
    suffix = array("q", [999, 13, 2, 71])
    for tokens, drops, reposition in cases():
        layout = compiler(*args(tokens, drops, reposition))
        data = Data.from_layout(layout)
        prompt = Key(array("q", tokens), context=data)
        old_records = data.records[:]
        old_hash = prompt.hash_page(0, len(prompt))
        for i, token in enumerate(suffix):
            data.append_tokens(
                array("q", [token]),
                next_position=layout.next_position + i,
            )
        oracle = compiler(*args(tokens + list(suffix), drops, reposition))
        extended = Key(array("q", tokens) + suffix, context=data)
        expected = make_key(key_types, oracle)
        assert extended.match(expected) == len(extended)
        assert data.records[: len(old_records)] == old_records
        assert prompt.hash_page(0, len(prompt)) == old_hash
        assert list(data.positions) == oracle.positions.tolist()
        assert data.event_tokens == expected.context.event_tokens
        assert data.special_tokens == expected.context.special_tokens
        assert data.retry_records == expected.context.retry_records


def test_invalid_decode_suffix_is_atomic(compiler, key_types):
    _, Data = key_types
    layout = compiler(*args([1, 2, 3], {3: [(0, 1)]}, []))
    data = Data.from_layout(layout)
    before = tuple(bytes(value) for value in vars(data).values())
    for suffix, pos in [(array("q", [4, -1]), 3), (array("q", [4, 5]), 2**31 - 1)]:
        with pytest.raises(ValueError, match="int32"):
            data.append_tokens(suffix, next_position=pos)
        assert tuple(bytes(value) for value in vars(data).values()) == before


def _attention_dependencies(tokens, drops, reposition):
    """Two-layer causal dependency fingerprints, independent of Radix records.

    Each layer's K/V content depends on that layer's input. RoPE attention
    depends on relative positions; moving cached keys leaves their values and
    hidden states intact. Include the complete visible history, even for equal
    token IDs, so a wrong history match cannot pass by comparing text alone.
    """
    active, positions, inputs = [], [], []
    next_position = 0
    for insertion in range(len(tokens) + 1):
        for begin, end in drops.get(insertion, ()):
            active = [raw for raw in active if not begin <= raw < end]
        if insertion - 1 in reposition:
            changed = any(positions[raw] != rank for rank, raw in enumerate(active))
            if changed:
                for rank, raw in enumerate(active):
                    positions[raw] = rank
                next_position = len(active)
        if insertion == len(tokens):
            break
        positions.append(next_position)
        next_position += 1
        hidden = str(tokens[insertion])
        layer_inputs = []
        for layer in range(2):
            layer_inputs.append(hidden)
            visible = [
                (inputs[raw][layer], positions[raw] - positions[insertion])
                for raw in active
            ]
            visible.append((hidden, 0))
            hidden = hashlib.sha256(repr((hidden, visible)).encode()).hexdigest()
        inputs.append(tuple(layer_inputs))
        active.append(insertion)
    return list(zip(inputs, positions))


def test_three_field_matches_preserve_causal_kv_identity(compiler, key_types):
    tokens = [7, 7, 3, 7, 3, 7, 7, 3]
    histories = [({}, [])]
    for insertion in range(1, len(tokens)):
        for begin in range(insertion):
            for boundary in range(insertion, len(tokens)):
                histories.append(({insertion: [(begin, begin + 1)]}, [boundary]))
    histories += [
        (d, r)
        for _, d, r in cases()
        if max(d, default=0) <= len(tokens) and max(r, default=-1) < len(tokens)
    ]
    compiled = [
        (
            make_key(key_types, compiler(*args(tokens, d, r))),
            _attention_dependencies(tokens, d, r),
        )
        for d, r in histories
    ]
    for left, identity in compiled:
        for right, peer in compiled:
            matched = left.match(right)
            assert identity[:matched] == peer[:matched]
            assert (left.child_key() == right.child_key()) == (matched > 0)


def test_reposition_boundary_tag_does_not_split_equivalent_cached_tokens(
    compiler, key_types
):
    tokens, drops = [7] * 6, {1: [(0, 1)]}
    early = make_key(key_types, compiler(*args(tokens, drops, [2])))
    late = make_key(key_types, compiler(*args(tokens, drops, [3])))
    # Both histories computed raw 1/2 before repositioning and rotate them to
    # the same positions. The actual REPOSITION event still separates raw 3.
    assert early.match(late) == 3
    assert _attention_dependencies(tokens, drops, [2])[:3] == _attention_dependencies(
        tokens, drops, [3]
    )[:3]
    assert early[3:].child_key() != late[3:].child_key()


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("differ", [False, True])
def test_match_releases_both_arrays_before_immediate_append(
    compiler, key_types, retry, differ
):
    _, data_type = key_types
    tokens = list(range(24))
    drops = {5: [(1, 4)], 11: [(6, 9)]}
    left = data_type.from_layout(compiler(*args(tokens, drops, [10])))
    if differ:
        tokens[17] += 100
    right = data_type.from_layout(compiler(*args(tokens, drops, [10])))
    assert left.match(right, 3, 3, 21, retry=retry) == (14 if differ else 21)
    for data in (left, right):
        data.append_tokens(array("q", range(1024)), next_position=24)
        assert len(data.positions) == 1048
        assert len(data.records) == len(data.retry_records)


@pytest.mark.parametrize("bigram", [False, True])
def test_paged_insert_view_honors_limit_and_bigram_boundary(key_types, bigram):
    key_type, _ = key_types
    tokens = array("q", range(42))
    key = key_type(tokens, "ns", is_bigram=bigram, limit=33, cache_salt="a")
    view = key.page_aligned(8, as_view=True)
    expected = key.page_aligned(8)
    assert view.token_ids is tokens
    tokens.extend(range(50))
    assert len(view) == len(expected) == 32
    for i in range(0, len(view), 8):
        assert view.child_key_at(i, 8) == expected[i:].child_key(8)
        assert expected[i:].match_at(view, i, 8) == len(view) - i
        assert view[i:].raw_token_ids() == expected[i:].raw_token_ids()
