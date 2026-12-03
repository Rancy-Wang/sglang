"""Explicit measurement adapters inherited by spawned historical workers.

Never installed globally; the controller adds this directory to PYTHONPATH only
for the two requested diagnostics. Fail closed if an adapter cannot be applied.
"""
import os

try:
    if os.environ.get("LCS_DIAGNOSTIC_NATIVE_LEGACY") == "1":
        import sglang.srt.speculative.lcs_v2.linear as legacy_linear

        def native_install(model):
            print("LCS_DIAGNOSTIC: legacy invariant installation bypassed; native quant methods retained", flush=True)

        legacy_linear.install = native_install

    if os.environ.get("LCS_DIAGNOSTIC_TRACE_COMPAT") == "1":
        import inspect
        from sglang.srt.utils import recurrent_trace

        original_span = recurrent_trace.span

        def compatible_span(name, before=None, after=None, gpu=True):
            if before is not None and before.__name__ == "_phase_metadata" and "coalesce" not in inspect.signature(before).parameters:
                original_before = before

                def before(*args, coalesce=False, **kwargs):
                    return {**original_before(*args, **kwargs), "coalesce": coalesce,
                            "measurement_signature_adapter": True}

            return original_span(name, before=before, after=after, gpu=gpu)

        recurrent_trace.span = compatible_span

        import importlib.util
        if importlib.util.find_spec("sglang.srt.speculative.lcs_worker") is not None:
            from sglang.srt.speculative.lcs_worker import LCSWorker

            LCSWorker.split_recurrent_batch = recurrent_trace.span(
                "lcs.split_recurrent_batch", before=recurrent_trace.batch_metadata
            )(LCSWorker.split_recurrent_batch)

            if os.environ.get("LCS_DIAGNOSTIC_NO_COALESCE") == "1":
                original_forward = LCSWorker.forward_recurrent

                def single_tick(self, batches, on_publish=None, coalesce=False):
                    return original_forward(self, batches, on_publish, coalesce=False)

                LCSWorker.forward_recurrent = single_tick
except BaseException:
    import traceback
    traceback.print_exc()
    os._exit(86)
