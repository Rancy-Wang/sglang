"""Opt-in full-logit and layer-output capture for same-prefix diagnostics.

Installed only by the two audit sitecustomize hooks. Copies inside graphs and
synchronous CPU saves deliberately invalidate timings. No generation decision
uses these tensors; the existing LCS audit still controls teacher forcing.
"""

import os
from pathlib import Path


def install(system):
    directory = os.environ.get("LCS_AUDIT_TENSORS")
    if not directory:
        return

    import torch

    from sglang.srt.layers.logits_processor import LogitsProcessor
    from sglang.srt.models.ouro import OuroDecoderLayer
    from sglang.srt.runtime_context import get_parallel

    destination = Path(directory) / system
    destination.mkdir(parents=True, exist_ok=True)
    state = {}
    original_layer = OuroDecoderLayer.forward

    def layer(self, positions, hidden, batch, depth):
        result = original_layer(self, positions, hidden, batch, depth)
        if get_parallel().tp_rank != 0 or not batch.forward_mode.is_decode_or_idle():
            return result
        attention = getattr(batch, "lcs_v2_attention", None)
        if system == "lcs":
            if attention is None:
                return result
            graph = attention.__self__
            value = result.view(graph.batch, -1, result.shape[-1])[:, :4]
        else:
            value = result[:, None, :]
        # One retained allocation, shared by all graph batch sizes. The audit
        # server disables overlap, so replay and publication cannot race.
        if "layers" not in state:
            owners = 32 if system == "lcs" else state["owner_capacity"]
            state["layers"] = torch.empty(
                (4, 48, owners, value.shape[1], result.shape[-1]),
                dtype=result.dtype,
                device=result.device,
            )
            state["positions"] = torch.full(
                (4, 48, owners, value.shape[1]),
                -1,
                dtype=torch.int64,
                device=result.device,
            )
        index = self.self_attn.attn[0].layer_id
        if system == "lcs":
            state["layers"][depth, index, : len(value)].copy_(value)
            state["positions"][depth, index, : len(value)].copy_(
                positions.view(len(value), -1)[:, :4]
            )
        else:
            # Native AR always invokes physical depth zero. Timeline's GPU
            # depth vector and original request IDs identify the actual state;
            # execution rows can move between recurrent scheduler dispatches.
            depths, owners = state["depths"], state["owners"]
            state["layers"][depths, index, owners, 0] = result
            state["positions"][depths, index, owners, 0] = positions
        return result

    def save(rid, generated, logits, layers):
        assert rid.replace("-", "").replace("_", "").isalnum()
        logits = logits.detach().float().cpu()
        layers = layers.detach().cpu()
        assert torch.isfinite(logits).all() and torch.isfinite(layers).all()
        path = destination / f"{rid}-{generated:04d}.pt"
        assert not path.exists(), path
        torch.save(
            dict(rid=rid, generated=generated, logits=logits, layers=layers), path
        )

    OuroDecoderLayer.forward = layer
    if system == "ar":
        from sglang.srt.managers.tp_worker import TpModelWorker
        from sglang.srt.model_executor.recurrent_runner import RecurrentRunner

        sample = TpModelWorker.sample_generation
        advance = RecurrentRunner.advance

        def advance_with_ids(self, batch, recurrent_state, depths, *, token_rows=None):
            state["owner_capacity"] = self.runner.req_to_token_pool.size + 1
            state["depths"] = depths
            state["owners"] = batch.req_pool_indices.long()
            return advance(self, batch, recurrent_state, depths, token_rows=token_rows)

        RecurrentRunner.advance = advance_with_ids

        def sample_and_save(self, result, batch, *, is_verify=False):
            if not is_verify and get_parallel().tp_rank == 0:
                for i, row in enumerate(batch.req_pool_indices.tolist()):
                    req = self._raw_ar_audit_requests[row]
                    if req.output_ids:
                        expected_position = (
                            len(req.origin_input_ids) + len(req.output_ids) - 1
                        )
                        assert (
                            state["positions"][:, :, row] == expected_position
                        ).all()
                        save(
                            req.rid,
                            len(req.output_ids),
                            result.logits_output.next_token_logits[i : i + 1],
                            state["layers"][:, :, row],
                        )
            return sample(self, result, batch, is_verify=is_verify)

        TpModelWorker.sample_generation = sample_and_save
    else:
        from sglang.srt.speculative.lcs_v2_worker import LCSV2Worker

        processor = LogitsProcessor.forward
        publish = LCSV2Worker._publish_cycle

        def capture_logits(
            self, input_ids, hidden_states, lm_head, metadata, *args, **kwargs
        ):
            result = processor(
                self, input_ids, hidden_states, lm_head, metadata, *args, **kwargs
            )
            attention = getattr(metadata, "lcs_v2_attention", None)
            if attention is not None and attention.__self__.tick == 3:
                attention.__self__._audit_full_logits = result.next_token_logits
            return result

        def publish_and_save(self, planned, graph, accepted, host_output, on_publish):
            if get_parallel().tp_rank == 0:
                logits = graph._audit_full_logits.view(graph.batch, 5, -1)
                assert torch.equal(
                    logits[:, :4].topk(4, -1).indices, graph.target_top.indices
                )
                for i, ((_, context), count) in enumerate(
                    zip(planned, accepted, strict=True)
                ):
                    expected_positions = context.length + torch.arange(
                        count, device=logits.device
                    )
                    assert (
                        state["positions"][:, :, i, :count] == expected_positions
                    ).all()
                    save(
                        context.req.rid,
                        context.generated + 1,
                        logits[i, :count],
                        state["layers"][:, :, i, :count],
                    )
            return publish(self, planned, graph, accepted, host_output, on_publish)

        LogitsProcessor.forward = capture_logits
        LCSV2Worker._publish_cycle = publish_and_save
