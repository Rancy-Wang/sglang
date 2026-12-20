"""Native relay for the last output token and its committed KV frontier."""

from sglang.srt.speculative.loopspec.info import LoopSpecInput
from sglang.srt.speculative.spec_info import SpecInput, SpecInputType


class LoopCacheInput(LoopSpecInput):
    # The same two tensors and batch operations are used by both recurrent
    # workers. The method-specific state is private to each worker.
    dsa_topk_indices = None

    def __init__(self, tokens, lengths):
        SpecInput.__init__(self, SpecInputType.LOOPCACHE_STATE)
        self.bonus_tokens, self.new_seq_lens = tokens, lengths
        self.num_tokens_per_req = self.num_tokens_for_logprob_per_req = 1
