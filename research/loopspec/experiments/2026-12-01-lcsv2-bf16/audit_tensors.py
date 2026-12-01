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
            state["layers"] = torch.empty(
                (4, 48, 32, value.shape[1], result.shape[-1]),
                dtype=result.dtype,
                device=result.device,
            )
        index = self.self_attn.attn[0].layer_id
        state["layers"][depth, index, : len(value)].copy_(value)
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

        sample = TpModelWorker.sample_generation

        def sample_and_save(self, result, batch, *, is_verify=False):
            if not is_verify and get_parallel().tp_rank == 0:
                for i, row in enumerate(batch.req_pool_indices.tolist()):
                    req = self._raw_ar_audit_requests[row]
                    if req.output_ids:
                        save(
                            req.rid,
                            len(req.output_ids),
                            result.logits_output.next_token_logits[i : i + 1],
                            state["layers"][:, :, i],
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
                for i, ((_, context), count) in enumerate(
                    zip(planned, accepted, strict=True)
                ):
                    save(
                        context.req.rid,
                        context.generated + 1,
                        logits[i, :count],
                        state["layers"][:, :, i, :count],
                    )
            return publish(self, planned, graph, accepted, host_output, on_publish)

        LogitsProcessor.forward = capture_logits
        LCSV2Worker._publish_cycle = publish_and_save
