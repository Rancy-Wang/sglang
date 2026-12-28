"""Test only the CPU portion of the execution boundary."""

import hashlib
import json
import secrets
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Listener
from threading import Barrier

import capture
import common as c
import evaluate
import pipeline
import probe
import pytest
import rollout as ro
import service
import torch


def test_rollout_checkout_scope(monkeypatch, tmp_path):
    monkeypatch.setattr(c, "TOOL_REPO", tmp_path)
    with pytest.raises(PermissionError), c.rollout_scope("generate"):
        pytest.fail("arbitrary path")
    monkeypatch.setattr(c, "TOOL_REPO", c.ROLLOUT_REPO)
    for action in ("prepare", "publish", "formal", "gate", "smoke"):
        with pytest.raises(PermissionError), c.rollout_scope(action):
            pytest.fail(action)
    monkeypatch.setattr(c, "checked_revision", lambda repo, branch: "sha")
    for action in ("generate", "build"):
        with c.rollout_scope(action):
            assert c._rollout.get() == "sha" and c._publisher.get() is None
            with pytest.raises(PermissionError), c.pipeline_scope("publish"):
                pytest.fail("publisher in rollout checkout")
        assert c._rollout.get() is None


@pytest.fixture
def pool(tmp_path, monkeypatch):
    monkeypatch.setattr(ro, "ROOT", tmp_path)
    monkeypatch.setattr(ro, "OUT", tmp_path / "out")
    monkeypatch.setattr(ro, "POOL", tmp_path / "pool")
    monkeypatch.setattr(ro, "SHARDS", 3)
    monkeypatch.setattr(ro, "counts", lambda s, d: {3: 6})
    (tmp_path / "logs").mkdir()
    c.save(ro.POOL / "manifest.json", {})
    with (ro.POOL / "val-code.jsonl").open("x") as f:
        for i in range(30):
            ro.dump(f, {"id": i})
    for j in range(3):
        (ro.OUT / f"r3-{j:02}").mkdir(parents=True)

    def sample(group):
        for p in group:
            yield {"id": p["id"], "depth": 3, "sampling_seed": ro.SEED_BASE + p["id"]}

    def make(j, reject=()):
        return ro.generate_block(
            "val",
            "code",
            3,
            j,
            sample,
            lambda row: "eval" if row["id"] in reject else "ok",
        )

    return make


def audit(entries):
    primary = {
        (3, j): [p["id"] for p in ro.candidates("val", "code", 3, j)] for j in range(3)
    }
    complete = {}
    for j, entry in enumerate(entries):
        key = ro.job("val", "code", 3, j)
        report = {"files": {key: entry}}
        if "primary_consumed" in entry:
            report["rollout_tool_sha"] = "tool"
        complete[3, j] = report
    return ro.audit_family("val", "code", 3, primary, complete)


def test_rollout_primary_and_meta_tail(pool):
    donor = pool(0)
    assert (donor["primary_total"], donor["primary_consumed"]) == (6, 2)
    assert not donor["primary_exhausted"] and not donor["spillover"]
    assert ro.closed_entry("val", "code", 3, 0) == donor
    assert not ro.claim_dir("val", "code", 3).exists()
    receiver = pool(1, {6, 11, 16, 21, 26, 10})
    assert receiver["primary_exhausted"] and receiver["primary_consumed"] == 6
    assert receiver["spillover"] == [{"id": 15, "donor": 0}]
    assert receiver["spillover_rejected"] == [{"id": 10, "donor": 0, "reason": "eval"}]
    assert audit([donor, receiver, pool(2)]) == {(15, 0, 1)}


def test_closed_legacy_tail(pool):
    donor = pool(0, {5})
    entry = {k: donor[k] for k in ("rows", "rejects", "sha")}
    folder = ro.OUT / "r3-00"
    (folder / "val-code-r3-00.meta.json").unlink()
    log = ro.ROOT / "logs/vl-a10-s2-rollout-0-r17.log"
    log.write_text(f"val-code-r3-00 {entry}\n")
    assert ro.closed_entry("val", "code", 3, 0) is None
    (folder / "val-reasoning-r3-00.jsonl").touch()
    assert ro.closed_entry("val", "code", 3, 0) == entry
    receiver = pool(1, {6, 11, 16, 21, 26})
    assert audit([entry, receiver, pool(2)]) == {(15, 0, 1)}
    log.write_text(f"val-code-r3-00 {dict(entry, sha='bad')}\n")
    with pytest.raises(AssertionError):
        next(ro.spill_candidates("val", "code", 3, 1))
    log.unlink()
    c.save(
        folder / "complete.json",
        {
            "shard": 0,
            "depth": 3,
            "pool": c.sha(ro.POOL / "manifest.json"),
            "files": {"val-code-r3-00": entry},
        },
    )
    assert ro.closed_entry("val", "code", 3, 0) == entry


def test_concurrent_spillover(pool):
    donor = pool(0)
    barrier = Barrier(2)

    def receive(j):
        barrier.wait(timeout=10)
        return pool(j, {i for i in range(5, 30) if i % 5 == j})

    with ThreadPoolExecutor(2) as workers:
        a, b = workers.map(receive, [1, 2])
    grants = audit([donor, a, b])
    assert {cid for cid, _, _ in grants} == {10, 15}
    assert {recipient for _, _, recipient in grants} == {1, 2}


@pytest.mark.parametrize(
    "corrupt",
    [
        "undeclared",
        "unexhausted",
        "duplicate",
        "depth",
        "donor_used",
        "missing_claim",
        "extra",
        "wrong_owner",
        "nonempty_tail",
    ],
)
def test_build_rejects_bad_grant(pool, corrupt):
    entries = [pool(0), pool(1, {6, 11, 16, 21, 26}), pool(2)]
    assert audit(entries) == {(10, 0, 1)}
    receiver = entries[1]
    path = ro.OUT / "r3-01/val-code-r3-01.jsonl"
    rows = list(ro.lines(path))
    if corrupt == "undeclared":
        receiver["spillover"] = []
    elif corrupt == "unexhausted":
        receiver["primary_exhausted"] = False
    elif corrupt == "duplicate":
        rows[-1] = rows[0]
    elif corrupt in ("depth", "donor_used"):
        cid = 3 if corrupt == "depth" else 5
        rows[-1].update(id=cid, sampling_seed=ro.SEED_BASE + cid)
        receiver["spillover"][0]["id"] = cid
    elif corrupt == "missing_claim":
        (ro.claim_dir("val", "code", 3) / "10.json").unlink()
    elif corrupt == "extra":
        receiver["spillover"].append({"id": 15, "donor": 0})
    elif corrupt == "wrong_owner":
        receiver["spillover"][0]["donor"] = 2
    else:
        receiver["primary_consumed"] -= 1
    with path.open("w") as stream:
        for row in rows:
            ro.dump(stream, row)
    receiver["sha"] = c.sha(path)
    c.save(path.with_suffix(".meta.json"), receiver)
    with pytest.raises((AssertionError, FileNotFoundError)):
        audit(entries)


def test_spill_exhaustion(pool):
    with pytest.raises(RuntimeError, match="pending"):
        next(ro.spill_candidates("val", "code", 3, 2, timeout=0))
    pool(0, {0, 5, 10, 15})
    pool(1, {1, 6, 11, 16})
    with pytest.raises(RuntimeError, match="Exhausted"):
        pool(2, {7, 12, 17, 22, 27})
    assert not (ro.OUT / "r3-02/val-code-r3-02.meta.json").exists()


def test_sampling_streams(monkeypatch):
    starts = [
        evaluate.distribution_seed(r, m) for r in c.DEPTHS for m in evaluate.METHODS
    ]
    assert len({s + i for s in starts for i in range(1024)}) == 1024 * len(starts)
    with pytest.raises(ValueError, match="seed"):
        evaluate.sampling(True, 2)
    assert "sampling_seed" not in evaluate.sampling(False, 2)

    def draw(url, ids, opts):
        return {"output_ids": [len(ids), opts["sampling_seed"]]}

    monkeypatch.setattr(evaluate, "post", draw)
    rows = evaluate.distribution("test", starts[0])
    assert len(rows) == 8 and all(len(row) == 128 for row in rows)
    assert [o[1] for row in rows for o in row] == list(
        range(starts[0], starts[0] + 1024)
    )
    monkeypatch.setattr(evaluate, "post", lambda *a: {"output_ids": [10, 20]})
    with pytest.raises(ValueError, match="replayed"):
        evaluate.distribution("test", starts[1])


def test_seeded_batch(monkeypatch):
    def stream(url, ids, opts):
        return {
            "sent": 0.0,
            "events": [(1.0, 1)],
            "output_ids": [opts["sampling_seed"]],
            "meta": {
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "finish_reason": {"type": "length"},
            },
        }

    monkeypatch.setattr(evaluate, "stream", stream)
    opts = evaluate.sampling(True, 1, seed=50)
    for draft in (None, c.MINI):
        result = evaluate.measure("test", [[c.BOS]] * 16, opts, draft)
        assert result["outputs"] == [[50 + i] for i in range(16)]
        assert opts["sampling_seed"] == 50


def test_share_prefix_check(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "flush", lambda url: None)

    def check(hits, ids):
        seq = iter(zip(hits, ids, strict=True))

        def answer(url, prompt, params):
            if len(prompt) != 1023:
                return {}
            hit, token = next(seq)
            return {
                "output_ids": [token],
                "meta_info": {"cached_tokens": hit, "finish_reason": "stop"},
            }

        monkeypatch.setattr(evaluate, "post", answer)
        return evaluate.share_prefix_check(None, tmp_path)

    assert check([0, 512, 960], [1, 1, 1]) == [0, 512, 960]
    with pytest.raises(AssertionError):
        check([0, 512, 512], [1, 1, 1])
    with pytest.raises(AssertionError):
        check([0, 512, 960], [1, 1, 2])


def test_boundary_cold_warm_and_zero():
    rows = [
        {
            "name": f"{n}-{tag}",
            "cached": 0 if tag == "cold" else n - 1,
            "ids": [1, 2],
            "finish": {"type": "length"},
        }
        for n in evaluate.BOUNDARIES
        for tag in ("0", "1", "cold")
    ]
    assert evaluate.boundary_diffs(rows, rows) == []
    for index, field in [
        (0, {"ids": [1, 3]}),
        (1, {"cached": 0}),
        (2, {"cached": 512}),
        (7, {"finish": {"type": "stop"}}),
    ]:
        changed = rows.copy()
        changed[index] = dict(rows[index], **field)
        assert evaluate.boundary_diffs(rows, changed)
        assert evaluate.boundary_diffs(changed, changed)
    with pytest.raises(AssertionError):
        evaluate.boundary_diffs(rows, rows[:-1])


def test_admission_and_users(monkeypatch):
    monkeypatch.delenv("VARLOOP_GPU_RELEASED", raising=False)
    with pytest.raises(PermissionError):
        service.released()
    assert capture.layout("split") == [(0, i // 2) for i in range(8)]
    assert capture.layout("colocated") == [(h, g) for h in range(2) for g in range(8)]
    with pytest.raises(ValueError):
        capture.layout("fake")
    for depth in c.DEPTHS:
        args = service.cli(
            33445, depth, 2, "w4a16", 16, c.EXPORT[2], True, True, c.TARGET, 512, True
        )
        assert args[args.index("--inkling2-loop-num-passes") + 1] == str(depth)
        assert args.count("--enable-deterministic-inference") == 1
        assert (
            "--inkling2-loop-share-cache" in args
            and "--disable-radix-cache" not in args
        )
        assert args[args.index("--speculative-dflash-block-size") + 1] == "8"
        assert args[args.index("--tp-size") + 1] == "2"
    mini = service.base_args(3, 1, "bf16", service.MINI_TARGET)
    assert "--inkling2-loop-num-passes" not in mini
    assert "--enable-deterministic-inference" in mini
    assert "--enable-deterministic-inference" in service.base_args(5, 2, "bf16")
    with pytest.raises(ValueError):
        service.base_args(6, 1, "bf16")


@pytest.mark.parametrize("depth", c.DEPTHS)
@pytest.mark.parametrize("draft", [None, c.MINI, c.EXPORT[1], c.EXPORT[2]])
def test_paired_pool_capacity(depth, draft):
    def args_for(chunk, radix):
        return service.cli(
            33445, depth, 1, "bf16", 16, draft, False, True, c.TARGET, chunk, radix
        )

    args = args_for(4096, False)
    assert args.count("--max-total-tokens") == 1
    assert args[args.index("--max-running-requests") + 1] == "17"
    assert args[args.index("--context-length") + 1] == "8256"
    assert args[args.index("--max-total-tokens") + 1] == "140352"
    assert "--disable-radix-cache" in args
    assert "--max-total-tokens" not in args_for(-1, False)
    assert "--max-total-tokens" not in args_for(4096, True)


@pytest.mark.parametrize("corrupt", [False, True])
def test_capture_transport(corrupt):
    ids = [c.BOS, 45, 107]
    key = secrets.token_bytes()
    tensor = (
        torch.arange(len(ids) * capture.WIDTH).bfloat16().view(len(ids), capture.WIDTH)
    )
    raw = tensor.view(torch.uint8).numpy().tobytes()
    with (
        Listener(("127.0.0.1", 0), authkey=key) as listener,
        ThreadPoolExecutor(1) as pool,
    ):
        client = pool.submit(capture.fetch, listener.address, key, ids, 5)
        with listener.accept() as conn:
            request = conn.recv_bytes()
            assert json.loads(request) == [5, ids]
            conn.send_bytes(hashlib.sha256(request + raw).digest())
            conn.send_bytes(raw[::-1] if corrupt else raw)
        if corrupt:
            with pytest.raises(AssertionError):
                client.result()
        else:
            assert torch.equal(client.result(), tensor)
    with pytest.raises(AssertionError):
        capture.wire(ids + [200058], 5)
    with pytest.raises(ValueError):
        capture.wire(ids, 1)


def test_commands(tmp_path):
    for world in (8, 16):
        for stage in (1, 2):
            for part in ("first", "resume", "continuous", "warm", "formal"):
                args = pipeline.job_args(part, tmp_path, stage, tmp_path, world, 64)
                assert int(args[args.index("--accumulation") + 1]) * world == 64
                assert ("--stop-after" in args) == (part != "formal")
                assert ("--wandb-mode" in args) == (part == "formal")
                assert ("--init-checkpoint" in args) == (
                    (part == "warm" or stage == 2) and part != "resume"
                )
                assert ("--resume" in args) == (part == "resume")
                assert str(c.MINI) not in args
                if part == "formal":
                    assert ("--legacy-val" in args) == (stage == 2)
                    assert "varloop-dflash2" in args
    data = {
        "stage": 1,
        "mode": "split",
        "storage": "bf16",
        "source": {"a": "sha"},
        "draft": ["one"],
        "nodes": [{"uuids": ["two"]}],
    }
    assert c.cluster_digest(data) == c.cluster_digest(dict(data, endpoints=[1, 2]))
    assert c.cluster_digest(data) != c.cluster_digest(dict(data, storage="w4a16"))


def test_end_cursor():
    recipe = {
        "dataset_epochs": 3,
        "train_rows": 100000,
        "val_rows": 1024,
        "steps_per_epoch": 1563,
        "total_steps": 4689,
    }
    run = {
        "step": 4689,
        "full_epoch": True,
        "epochs_completed": 3,
        "consumed_samples": 300000,
        "step_in_epoch": 0,
    }
    ckpt = dict(run, recipe=recipe, epoch_cursor=3)
    val = {
        "samples": 1024,
        "full": True,
        "step": 4689,
        "metrics": {"loss": {"denominator": 3, "value": 1.0}},
    }
    pipeline.validate_completion(run, recipe, ckpt, val)
    with pytest.raises(ValueError):
        pipeline.validate_completion(
            dict(run, consumed_samples=299999), recipe, ckpt, val
        )
    with pytest.raises(ValueError):
        pipeline.validate_completion(run, recipe, ckpt, dict(val, full=False))


def test_reporting():
    base = {
        "prompts": [[1]],
        "sampling": {},
        "outputs": [[4, 5, 6]],
        "stops": ["stop"],
        "tokens": 200,
        "decoded": 199,
        "ttft_s": 0.1,
        "e2e_s": 2.1,
        "decode_s": 2.0,
        "cycles": 0,
        "accepted": 0,
    }
    row = dict(base, e2e_s=1.1, decode_s=1.0, cycles=100, accepted=100)
    stats = evaluate.summarize([base] * 8, [row] * 8)
    assert stats["decode_ratio"] == stats["decode_lo"] == stats["decode_hi"] == 2
    assert stats["accept_rate"] == 1 / 7 and stats["accepted_draft_tokens"] == 1
    assert evaluate.parity(base, row) == []
    assert evaluate.parity(base, dict(row, outputs=[[4, 9, 6]])) == [[0, 1, [5], [9]]]
    assert evaluate.parity(base, dict(row, stops=["length"]))
    assert evaluate.randomization([[[1, 2]] * 16], [[[3, 4]] * 16])["p"] <= 0.01
    ref = {
        "uuid": "u",
        "source": "s",
        "cases": {
            str(r): {"top1": 1, "logits": [2, 4], "sample": [5]} for r in c.DEPTHS
        },
        "parameters": 345,
        "buffers": 200,
        "peak_reserved": 1000,
    }
    assert probe.compare(ref, ref)["exact"]
    with pytest.raises(AssertionError):
        probe.compare(ref, dict(ref, uuid="different"))


def test_real_cli_to_runtime_parser(tmp_path, monkeypatch):
    """Export a tiny actual checkpoint. Import the runtime parser without CUDA dependencies."""
    import ast
    import os
    import runpy
    import subprocess
    import sys
    from dataclasses import dataclass
    from numbers import Integral
    from pathlib import Path

    if not os.getenv("VARLOOP_SF_ROOT"):
        pytest.skip("Set VARLOOP_SF_ROOT to the pinned CPU SpecForge checkout")
    sf = Path(os.environ["VARLOOP_SF_ROOT"]).resolve()
    assert c.revision(sf) == c.SPEC_SHA
    monkeypatch.syspath_prepend(str(sf))
    fixture = runpy.run_path(str(sf / "tests/test_varloop_dflash2.py"))
    fixture["checkpoint"](tmp_path)
    target = fixture["TargetWeights"](tmp_path)
    config = fixture["config"](target.config)
    model = fixture["initialize_draft"](config, target=target, dtype=torch.float32)
    objective = fixture["build_objective_model"](
        model,
        name="dflash2",
        options={"num_anchors": 2, "selector_stop_gradient": False},
        loss={
            "execution": {"chunk_size": 1, "checkpoint": True},
            "terms": {"selector": {"coefficient": 1.0}},
        },
        weighting={"kind": "exponential", "gamma": 7.0},
        frozen_modules=(model.embed_tokens, model.lm_head),
    )
    batch = {
        "input_ids": torch.arange(24)[None],
        "attention_mask": torch.ones(1, 24, dtype=torch.long),
        "loss_mask": torch.ones(1, 24, dtype=torch.long),
        "hidden_states": torch.randn(1, 24, 128),
    }
    result = objective(batch, step=0, total_steps=100)
    result.loss.backward()
    assert (
        torch.isfinite(result.loss)
        and torch.isfinite(model.candidate_selector.successor_codebook.grad).all()
    )
    fixture["save_draft"](model, tmp_path / "canonical")
    env = dict(
        os.environ, PYTHONPATH=str(sf), CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1"
    )
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "specforge.cli",
            "export",
            "--converter",
            "sglang",
            "--target-model",
            str(tmp_path),
            "--checkpoint",
            str(tmp_path / "canonical"),
            "--output-dir",
            str(tmp_path / "out"),
        ],
        cwd=sf,
        env=env,
        check=True,
    )
    raw = c.read(tmp_path / "out/config.json")
    source = c.HERE.parents[3] / "python/sglang/srt/speculative/dflash_utils.py"
    tree = ast.parse(source.read_text())
    keep = {
        "build_target_layer_ids",
        "_cfg_get",
        "_get_text_config",
        "_get_dflash_config",
        "_parse_optional_int",
        "DFlashDraftConfig",
        "parse_dflash_draft_config",
        "is_nemotron_35_draft_config",
    }
    tree.body = [node for node in tree.body if getattr(node, "name", None) in keep]
    context = {
        "dataclass": dataclass,
        "Integral": Integral,
        "DEFAULT_DFLASH_MASK_TOKEN": "<|MASK|>",
        "__name__": __name__,
    }
    program = compile(
        "from __future__ import annotations\n" + ast.unparse(tree), source, "exec"
    )
    exec(program, context)  # noqa: S102 - extract only the parser from this tree
    cfg = context["parse_dflash_draft_config"](draft_hf_config=raw)
    assert (
        cfg.num_target_layers == 48
        and cfg.final_logit_softcapping == 30
        and cfg.selector_top_k == 16
    )
    assert cfg.resolve_target_layer_ids(target_num_layers=49) == c.taps(3)
    assert raw["dflash_config"]["selector_softcap_mode"] == "after_correction"
    assert (
        raw["dflash_config"]["capture_final_norm"]
        and raw["dflash_config"]["valid_vocab_size"] == 60
    )
    assert raw["is_causal"] is False and raw["sliding_window"] == 2048
