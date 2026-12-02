"""Check production batched publication ownership across CUDA graph replay.

The allocator and future-map boundaries record calls; the worker, result
objects and recurrent publication adapter are the production implementations.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS

import torch

from sglang.srt.managers.scheduler_components.recurrent import RecurrentScheduler
from sglang.srt.speculative.lcs_worker import Context, LCSWorker


def check(publish):
    worker = LCSWorker.__new__(LCSWorker)
    worker.block_width, worker.stages = 4, 4
    worker.policy = NS(private_kv=False)
    worker.host_timing = False
    worker.use_graphs = True
    worker.output_host = torch.empty(24, dtype=torch.int64, pin_memory=True)
    worker.row_host = torch.empty(16, dtype=torch.int64, pin_memory=True)
    worker.row_numpy = worker.row_host.numpy()
    worker.bank = NS(dummy=9)
    freed = []
    worker.allocator = NS(free_unmodified=lambda slots: freed.append(slots.clone()),
                          alloc=lambda n:torch.arange(1,n+1,device='cuda'))
    reqs = [NS(rid=str(i), kv=NS(kv_allocated_len=length))
            for i, length in enumerate((20, 30, 40))]
    batches = [NS(reqs=reqs[:2]), NS(reqs=reqs[2:])]
    assert worker.split_recurrent_batch(batches[1]) == [batches[1]]
    contexts = [Context(req, row, length, True, phase=3)
                for req, row, length in zip(reqs, (7, 3, 5), (20, 30, 40))]
    planned = [(batches[0], contexts[0]), (batches[0], contexts[1]),
               (batches[1], contexts[2])]
    inputs = NS(batch=4,owner_rows=None,
                step=3,owner_host=torch.empty(4,dtype=torch.int64,pin_memory=True),
                owner_copy_done=torch.cuda.Event(),owner_copy_pending=False,
                bank_ids=torch.empty(4,device='cuda',dtype=torch.int64),
                slots=torch.empty((4,4),device='cuda',dtype=torch.int64))
    inputs.owner_numpy=inputs.owner_host.numpy()
    # Unchanged membership, reordered membership and a smaller active batch
    # must all preserve/update the graph input map and its dummy rows correctly.
    for plan, expected in ((planned,[7,3,5,9]),(planned,[7,3,5,9]),
                           (planned[::-1],[5,3,7,9]),(planned[:2],[7,3,9,9]),
                           (planned,[7,3,5,9])):
        worker._prepare_cycle(plan,inputs,True)
        assert inputs.bank_ids.tolist()==expected
        assert inputs.slots[:len(plan)].flatten().tolist()==list(range(1,4*len(plan)+1))
    # Three active requests in a four-row graph bucket, with different accept
    # counts and a clipped row. Dummy metadata must never be published.
    source = torch.tensor([10, 11, 99, 99, 20, 21, 22, 23, 30, 99, 99, 99,
                           99, 99, 99, 99, 22, 34, 41, 0, 2, 4, 1, 0],
                          device='cuda', dtype=torch.int64)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        for _ in range(2):
            packed = source.clone()
        with torch.cuda.graph(capture):
            packed = source.clone()
            ids = packed[:16].view(4, 4)
            count = packed[20:]
            bonus = ids.gather(1, (count-1).clamp_min(0)[:, None]).flatten()
            relay = torch.stack((bonus, packed[16:20]))
    torch.cuda.current_stream().wait_stream(stream)
    graph = NS(batch=4, packed=packed, relay=relay,
               req_rows=torch.tensor([7, 3, 5, 0], device='cuda'))
    calls = []
    future_map = NS(
        stash_bonus_tokens=lambda rows, tokens: calls.append(
            ('tokens', rows.clone(), tokens.clone())),
        publish=lambda rows, lengths: calls.append(
            ('lengths', rows.clone(), lengths.clone())))
    coordinator = RecurrentScheduler.__new__(RecurrentScheduler)
    coordinator.scheduler = NS(future_map=future_map)
    capture.replay()
    counts, host = worker._wait_counts(graph, 3)
    outputs = worker._publish_cycle(planned, graph, counts, host,
                                    coordinator._publish_recurrent if publish else None)
    # Replay and pinned staging reuse must leave every queued result intact.
    source.fill_(-777)
    capture.replay()
    worker.output_host.fill_(-888)
    torch.cuda.synchronize()
    assert worker.reservations is None
    assert torch.cat(freed).tolist() == [8, 9, 10, 11, 12]
    if publish:
        assert [name for name, _, _ in calls] == ['tokens', 'lengths']
        assert all(rows.tolist() == [7, 3, 5] for _, rows, _ in calls)
        assert calls[0][2].tolist() == [11, 23, 30]
        assert calls[1][2].tolist() == [22, 34, 41]
    else:
        assert not calls
    assert len(outputs) == 2
    first, second = [result for _, result in outputs]
    assert first.next_token_ids.tolist() == [10, 11, 99, 99, 20, 21, 22, 23]
    assert second.next_token_ids.tolist() == [30, 99, 99, 99]
    assert first.accept_lens.tolist() == [2, 4]
    assert second.accept_lens.tolist() == [1]
    assert first.next_draft_input.bonus_tokens.tolist() == [11, 23]
    assert second.next_draft_input.bonus_tokens.tolist() == [30]
    assert first.new_seq_lens.tolist() == [22, 34]
    assert second.new_seq_lens.tolist() == [41]
    assert all(result.recurrent_host_ready and result.copy_done is None
               and result.next_token_ids.is_cpu and result.accept_lens.is_cpu
               for _, result in outputs)
    assert [c.req.kv.kv_allocated_len for c in contexts] == [22, 34, 41]
    assert [c.generated for c in contexts] == [2, 4, 1]
    return dict(passed=True, active_requests=3, graph_bucket=4,
                native_batches=2, graph_and_staging_reuse=True,future_map=publish)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = [check(publish) for publish in (False,True)]
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))
