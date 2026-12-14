"""Pinned read-only Floodgates reference. Never imported by the SGLang port.

Ragged graph adaptation based on Floodgates 351b77a, Apache-2.0. The batch
sampling extension is an experimental comparator, not an upstream feature.
"""

import statistics
import subprocess
import sys
import time
from pathlib import Path
import torch

OFFICIAL = Path.home() / "repo/floodgates-official"
REV = "351b77a66f18b7e0bd1eee1c651e49345e34fe04"


def check_reference():
    def git(*args):
        return subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(OFFICIAL), *args], text=True
        ).strip()

    if git("rev-parse", "HEAD") != REV or git("status", "--porcelain"):
        raise RuntimeError("Reference revision or files changed")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(OFFICIAL))
    from floodgates.engines import sampling_ops

    if not Path(sampling_ops.__file__).resolve().is_relative_to(OFFICIAL):
        raise RuntimeError("Wrong reference package")
    return sampling_ops


def official_rows(ops, p, d, q, widths, u):
    # Reject slot width with a sentinel uniform and a zero proposal, leaving
    # p[width] as the bonus. The upstream verifier handles the full-width case.
    valid = torch.arange(d.size(1), device=d.device)[None, :] < widths[:, None]
    u = torch.where(valid, u, 1.0)
    q = torch.where(valid[:, :, None], q, 0.0)
    out = [ops.verify(pi, di, qi, ui) for pi, di, qi, ui in zip(p, d, q, u)]
    a, e = zip(*out)
    return torch.stack(a), torch.stack(e)


def sampling_extension(base, ops):
    from floodgates.engines.engine_sample import _LMTap

    class SamplingExtension(base):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            if self.det:
                raise RuntimeError("No invariant mode")
            self.o = _LMTap(self.o, self)
            self.q = torch.empty(
                self.B, self.k, self.dr.V, device=self.dev, dtype=torch.float32
            )

        def _draft(self, Bs):
            super()._draft(Bs)
            lg = self._last_lm.view(Bs, self.k1, -1)[:, 1:]
            q = ops.probs_cand(lg, 1.0, 0.7, 0)[0]
            self.q[:Bs].copy_(q)
            self.d[:Bs].copy_(ops.sample(q))
            self.gains[:Bs].copy_(q.amax(-1).cumprod(1))

        def prefill(self, prompts, rows):
            super().prefill(prompts, rows)
            y = ops.sample(ops.probs_cand(self._last_lm, 1.0, 0.7, 0)[0])
            self.y[torch.tensor(rows, device=self.dev)] = y
            return y

        def _verify(self, Bs, N, alloc):
            k, k1 = self.k, self.k1
            j = self.ar[:k1][None, :]
            active, L, y, d = self.act[:Bs], self.Lc[:Bs], self.y[:Bs], self.d[:Bs]
            M = N - Bs
            if alloc == "uni" or M == 0:
                widths = torch.full_like(L, M // Bs)
            else:
                g = self.gains[:Bs] * active[:, None]
                best = torch.topk(g.flatten(), M, sorted=False).indices
                widths = (
                    torch.zeros_like(g)
                    .flatten()
                    .scatter_(0, best, 1.0)
                    .reshape(Bs, k)
                    .sum(-1)
                    .long()
                )
            count = widths + 1
            starts = count.cumsum(0) - count
            index = starts[:, None] + j
            dest = torch.where(j < count[:, None], index, N).flatten()

            def packed(x):
                return y.new_zeros(N + 1).scatter_(0, dest, x.flatten())[:N]

            xf = self._stack(
                Bs,
                N,
                packed(torch.cat([y[:, None], d], 1)),
                packed(L[:, None] + j),
                L,
                starts,
                count,
                one=False,
                rowid=None,
            )
            p = ops.probs_cand(self._lm(xf), 1.0, 0.7, 0)[0]
            acc, bonus = official_rows(
                ops,
                p[index.clamp(max=N - 1)],
                d,
                self.q[:Bs],
                widths,
                torch.rand((Bs, k), device=self.dev),
            )
            res = self.res[:Bs]
            res[:, 0].copy_(acc + 1)
            res[:, 1:k1].copy_(d)
            res[:, 1 : 1 + k1].scatter_(1, acc[:, None], bonus[:, None])
            res[:, -2].copy_(widths)
            res[:, -1].copy_(
                (1000 * (self.gains[:Bs] * (j[:, :k] < widths[:, None])).sum(1))
                .round()
                .long()
            )
            y.copy_(torch.where(active, bonus, y))
            L.add_((acc + 1) * active)

    return SamplingExtension


def clip(row, stops, n):
    row = row[:n]
    return row[: next((i + 1 for i, t in enumerate(row) if t in stops), len(row))]


class Reference:
    def __init__(
        self,
        model_path,
        draft_path,
        batch,
        calibration_prompt,
        capacity,
        sampling,
        mode,
    ):
        length = len(calibration_prompt)
        ops = check_reference()
        from floodgates.models.ouro_min import OuroMin
        from floodgates.drafters.drafter import LoopFlowDrafter
        from floodgates.engines.engine import Engine
        from floodgates.engines.engine_sample import OuroSampleEngine
        from floodgates.engines.engine_batch import BatchEngine
        from sglang.srt.speculative.floodgates.checkpoint import validate

        ouro, cfg = validate(model_path, draft_path)
        if not ouro:
            raise ValueError("Alignment reference is Ouro only")
        m = OuroMin(str(model_path))
        dr = LoopFlowDrafter(
            m,
            k=cfg["k"],
            rank=cfg["rank"],
            kappa=cfg["kappa"],
            use_noise=False,
            use_state=False,
        )
        state = torch.load(
            draft_path / "drafter.pt", weights_only=True, map_location="cpu"
        )
        missing, extra = dr.load_state_dict(state, strict=False)
        if (
            extra
            or any(not (k.startswith("ouro.") or k == "draft_emb") for k in missing)
            or m.R != 4
        ):
            raise ValueError((missing, extra, m.R))
        dr.eval().requires_grad_(False)
        self.single = batch == 1 and mode == "fixed"
        self.label = "official-native"
        self.batch = batch
        self.mode = mode
        self.last = []
        if self.single:
            cls = OuroSampleEngine if sampling else Engine
            kw = (
                dict(temp=1.0, top_p=0.7, q_topp=True, q_mode="sample", k_cand=0)
                if sampling
                else {}
            )
            e = cls(m, dr, n_rounds=1, tmax=capacity, graphs=True, S=1, **kw)
            e.warmup(capacity - 1)
            self.timing = {}
            # Calibration outside timed calls. Reset position before each pair.
            y = e.prefill(calibration_prompt)
            for _ in range(8):
                e.ids[0, 0] = y
                e.sid[0, 0] = y
                e.pos0.fill_(length)
                a, b, c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                a.record()
                e._run("d", 0, length + e.k1)
                b.record()
                e._run("t", e.k1, length + e.k1, "spec")
                c.record()
                c.synchronize()
                self.last.append([a.elapsed_time(b), b.elapsed_time(c)])
            self.timing["draft_ms"], self.timing["verify_ms"] = map(
                statistics.median, zip(*self.last[1:])
            )
            original = e.prefill

            def timed(prompt):
                x = time.perf_counter()
                y = original(prompt)
                torch.cuda.synchronize()
                self.prefill = time.perf_counter() - x
                return y

            e.prefill = timed
        else:
            cls = BatchEngine
            if sampling:
                cls = sampling_extension(BatchEngine, ops)
                self.label = "official-batch+sampling_ops"
            e = cls(m, dr, B=batch, tmax=capacity)
            e.prepare(batch, ["fixed", "cost"], Lcal=length)
            self.timing = e.cost[batch]
            wait = e._wait

            def stamp(*args):
                result = wait(*args)
                self.last.append(time.perf_counter())
                return result

            e._wait = stamp
        self.engine = e

    def generate(self, prompts, limit, stops):
        stop = lambda row: bool(stops.intersection(row))
        e = self.engine
        self.last.clear()
        torch.cuda.synchronize()
        start = time.perf_counter()
        if self.single:
            row, taus, dt = e.generate_spec(prompts[0], limit, stop)
            outs = [clip(row, stops, limit)]
            trace = [[(0, t, e.k, None)] for t in taus]
            pt = self.prefill
            verify = self.timing["verify_ms"]
        else:
            out = e.run_wave(prompts, self.mode, limit, stop)
            pt, dt = out["t_prefill"], out["t_decode"]
            outs, trace = out["outs"], out["cycles"]
            sizes = (
                [e.bucket_list(self.batch)[i][0] for i in out["choices"]]
                if self.mode == "cost"
                else [self.batch * e.k1] * len(trace)
            )
            verify = (
                statistics.mean(self.timing["verify_ms"][s] for s in sizes)
                if sizes
                else None
            )
        torch.cuda.synchronize()
        wall = time.perf_counter() - start
        rows = sum(map(len, trace))
        acc = sum(n - 1 for rec in trace for _, n, _, _ in rec)
        prop = sum(k for rec in trace for _, _, k, _ in rec)
        decode = sum(map(len, outs)) - self.batch
        remaining = [len(r) - 1 for r in outs]
        live_tokens = 0
        live_s = 0.0
        for i, rec in enumerate(trace):
            if len(rec) != self.batch:
                break
            for b, n, _, _ in rec:
                used = min(remaining[b], n)
                remaining[b] -= used
                live_tokens += used
            # The single-request engine returns the complete decode duration
            # but does not publish the BatchEngine's per-cycle timestamps.
            live_s = (
                dt
                if self.batch == 1 or i == len(trace) - 1
                else max(0.0, self.last[i] - start - pt)
            )
        return dict(
            reference=self.label,
            revision=REV,
            output_ids=outs,
            stop_reasons=["stop" if r[-1] in stops else "length" for r in outs],
            prompt_tokens=sum(map(len, prompts)),
            output_tokens=decode + self.batch,
            prefill_s=pt,
            decode_s=dt,
            e2e_s=wall,
            decode_tokens=decode,
            whole_decode_tok_s=decode / dt if decode else None,
            live_B_tokens=live_tokens,
            live_B_seconds=live_s,
            live_B_tok_s=live_tokens / live_s if live_s else None,
            active_row_cycles=rows,
            verify_cycles=len(trace),
            accepted_draft_tokens=acc,
            verified_draft_tokens=prop,
            accept_rate=acc / prop if prop else None,
            accept_length=decode / rows if rows else None,
            emit_per_row=decode / rows if rows else None,
            ms_per_cycle=1000 * dt / len(trace) if trace else None,
            trace=trace,
            draft_ms=self.timing["draft_ms"],
            verify_ms=verify,
            calibration=self.timing,
        )
