"""DFlash extension of the exact reference 2K HTTP measurement driver."""
import importlib.util
from pathlib import Path

REFERENCE = Path(__file__).resolve().parents[1] / '2026-12-03-lcs-opt-and-6method-2k/bench_sglang_4methods.py'
spec = importlib.util.spec_from_file_location('reference_bench', REFERENCE)
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
original_build_command = ref.build_command
original_extract = ref.extract_acceptance


def build_command(args, method, batch):
    allowed = {'ar', 'loopspec', 'lcs', 'lcsh-dflash', 'lcsh-dspark', 'dflash'}
    if method not in allowed:
        raise ValueError(f'Unsupported method {method!r}; refusing silent AR fallback')
    command = original_build_command(args, method, batch)
    if method == 'dflash':
        if args.draft_model is None:
            raise ValueError('DFlash requires --draft-model')
        command += ['--speculative-algorithm', 'DFLASH',
                    '--speculative-draft-model-path', str(args.draft_model),
                    '--speculative-dflash-block-size', '16']
    return command


def extract_acceptance(rows, method, server_metrics=None):
    result = original_extract(rows, method, server_metrics)
    if method == 'dflash':
        if result['nominal_proposal_slots'] != 15 * result['verify_cycles']:
            raise AssertionError('DFlash counters do not represent 15 nominal slots/cycle')
        result['accept_length'] = result['gamma']
    return result


ref.build_command = build_command
ref.extract_acceptance = extract_acceptance
if __name__ == '__main__':
    ref.main()
