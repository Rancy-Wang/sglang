"""Reference 2K HTTP windows, with complete repeats/parity and provenance.

Timed passes preserve the reference instrumentation settings. A separate
untimed diagnostic server pass supplies actual scheduler prefill timing.
"""
import hashlib
import copy
import importlib.util
import json
from pathlib import Path
import socket
import statistics
import subprocess
from common import require_environment

REFERENCE = Path(__file__).resolve().parents[1] / '2026-12-03-lcs-opt-and-6method-2k/bench_sglang_4methods.py'
spec = importlib.util.spec_from_file_location('reference_bench', REFERENCE)
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
original_build_command = ref.build_command
original_extract = ref.extract_acceptance
original_batch = ref.run_batch
original_cell = ref.run_cell
ACTIVE = {}
HASHES = {}
FIXTURES = {'ouro':'47df8be5bd52db10f68483980e22019a989fe32a9d260bc726e05ef790c0ec40',
 'raven':'0d0aa5c01f31e75a7eb9b3a452cbdc1a56cee82b2493a7434a9f7520931a2f23',
 'huginn':'7965fb761fb145599d382e98f928be435a9ce87409db632df389d38af3e1f18a'}


def sha(path):
    path = Path(path)
    key = (str(path),path.stat().st_size,path.stat().st_mtime_ns)
    if key not in HASHES:
        h = hashlib.sha256()
        with path.open('rb') as f:
            for data in iter(lambda:f.read(8<<20),b''):
                h.update(data)
        HASHES[key] = h.hexdigest()
    return HASHES[key]


def build_command(args, method, batch):
    if method not in {'ar','dflash2'}:
        raise ValueError(f'Unsupported method {method!r}; refusing silent AR fallback')
    command = original_build_command(args, method, batch)
    # The final reference matrix used common graph buckets across B.
    pos = command.index('--cuda-graph-bs-decode') + 1
    end = pos
    while end < len(command) and not command[end].startswith('--'):
        end += 1
    command[pos:end] = ['1','2','4','8','16']
    command[command.index('--max-running-requests')+1] = '17'
    if ACTIVE.get('prefill_diagnostic', False):
        command += ['--enable-metrics']
    if method == 'dflash2':
        if args.draft_model is None:
            raise ValueError('DFlash requires --draft-model')
        command += ['--speculative-algorithm','DFLASH',
                    '--speculative-draft-model-path',str(args.draft_model),
                    '--speculative-dflash-block-size','8']
    return command


def extract_acceptance(rows, method, server_metrics=None):
    result = original_extract(rows, method, server_metrics)
    if method == 'dflash2':
        if result['nominal_proposal_slots'] != 7*result['verify_cycles']:
            raise AssertionError('DFlash must count 7 nominal candidate slots per verify cycle')
        result['accept_length'] = result['gamma']
    return result


def run_batch(url, chosen, prefix, gen_len):
    summary, rows = original_batch(url,chosen,prefix,gen_len)
    ref.save(ACTIVE['directory']/f'raw-{prefix}.json', {'summary':summary,'requests':rows})
    firsts = [next(e['time'] for e in r['events'] if e['tokens']>0) for r in rows]
    summary['ttft_seconds_cohort'] = max(firsts)-min(r['sent'] for r in rows)
    starts = [r['meta'].get('forward_entry_time') for r in rows]
    stops = [r['meta'].get('prefill_finished_time') for r in rows]
    if all(x is not None for x in starts+stops):
        summary['prefill_seconds'] = max(stops)-min(starts)
        summary['prefill_seconds_request_mean'] = statistics.mean(b-a for a,b in zip(starts,stops))
        summary['prefill_timing_source'] = 'scheduler cohort forward-entry to prefill-finish wallclock window'
    else:
        summary['prefill_seconds'] = None
        summary['prefill_timing_source'] = 'unavailable; TTFT is reported separately, not relabeled as prefill'
    if not summary['decode_valid']:
        raise RuntimeError('No valid whole-cohort decode window; raw stream preserved')
    return summary, rows


def parity(ar, candidate):
    original = {r['rid']:r['output_ids'] for r in ar}
    other = {r['rid']:r['output_ids'] for r in candidate}
    mismatches = []
    for rid in sorted(set(original)|set(other)):
        a,b = original.get(rid),other.get(rid)
        if a is None or b is None:
            mismatches.append({'rid':rid,'reason':'missing request','first_diff':None})
        elif a != b:
            first = next((i for i,(x,y) in enumerate(zip(a,b)) if x != y),min(len(a),len(b)))
            mismatches.append({'rid':rid,'first_diff':first,'ar_length':len(a),'candidate_length':len(b),
                               'ar_token':a[first] if first<len(a) else None,
                               'candidate_token':b[first] if first<len(b) else None})
    return {'passed':not mismatches,'num_requests':len(original),
            'matched_requests':len(original)-len(mismatches),'mismatches':mismatches}


def run_cell(args, prompts, method, batch):
    require_environment()
    assert args.model_kind == 'ouro'
    digest = sha(args.fixture)
    if digest != FIXTURES[args.model_kind]:
        raise ValueError('Fixture SHA256 differs from the reference')
    assert all(len(p)==args.length for p in prompts)
    directory = args.output/args.model_kind/method/f'L{args.length}-B{batch}'
    ACTIVE['directory'] = directory
    ACTIVE['prefill_diagnostic'] = False
    provenance = {'framework':'sglang','draft_architecture':'DFlash2DraftModel','block_size':8,'nominal_slots_per_cycle':7,'hostname':socket.gethostname(),
                  'gpu_before':ref.require_idle(args.gpu),'fixture_sha256':digest,
                  'reference_driver_sha256':sha(REFERENCE), 'scheduler_timing_metrics_enabled':False,
                  'prefill_observability':'separate diagnostic pass enables scheduler timing; main throughput does not' }
    if args.draft_model:
        provenance['draft_path'] = str(args.draft_model)
        provenance['draft_sha256'] = {name:sha(args.draft_model/name) for name in
            ('config.json','model.safetensors','export-manifest.json') if (args.draft_model/name).exists()}
        if args.gen_len==128 and args.repeats==2:
            manifest = json.loads((args.draft_model/'export-manifest.json').read_text())
            assert manifest['full_epoch'] and manifest['consumed_samples'] == manifest['train_rows']*manifest.get('epochs_completed',1)
            assert manifest['final_validation']['full']
            provenance['draft_global_step'] = manifest['global_step']
            provenance['budget_profile'] = manifest['budget_profile']
    ref.save(directory/'provenance.json',provenance)
    result = original_cell(args,prompts,method,batch)
    if result['status']=='ok' and args.gen_len==128 and args.repeats==2:
        diagnostic_args = copy.copy(args)
        diagnostic_args.output = args.output/'prefill-diagnostic'
        ACTIVE['directory'] = diagnostic_args.output/args.model_kind/method/f'L{args.length}-B{batch}'
        ACTIVE['prefill_diagnostic'] = True
        try:
            diagnostic = original_cell(diagnostic_args,prompts,method,batch)
            result['prefill_diagnostic_status'] = diagnostic['status']
            result['prefill_diagnostic_path'] = str(ACTIVE['directory'])
            for n, values in enumerate(diagnostic['repeats']):
                if n < len(result['repeats']):
                    for key in ('prefill_seconds','prefill_seconds_request_mean'):
                        result['repeats'][n][key] = values.get(key)
                    result['repeats'][n]['prefill_timing_source'] = 'separate scheduler timing diagnostic pass'
        finally:
            ACTIVE['directory'] = directory
            ACTIVE['prefill_diagnostic'] = False
    result['framework'] = 'sglang'
    result['provenance'] = provenance
    for key in ('whole_decode_tok_s','live_B_tok_s','e2e_tok_s','whole_decode_seconds',
                'e2e_seconds','prefill_seconds','ttft_seconds_cohort','gamma','accept_length',
                'accept_rate_pct','verify_cycles','accepted_draft_tokens','nominal_proposal_slots'):
        values = [row[key] for row in result['repeats'] if row.get(key) is not None]
        if values:
            result[key] = statistics.mean(values)
            result[key+'_min'] = min(values); result[key+'_max'] = max(values)
    if method != 'ar':
        comparisons = []
        for n in range(args.repeats):
            original = args.output/args.model_kind/'ar'/f'L{args.length}-B{batch}'/f'raw-rep{n}.json'
            candidate = directory/f'raw-rep{n}.json'
            if original.exists() and candidate.exists():
                comparisons.append({'repeat':n,**parity(json.loads(original.read_text())['requests'],json.loads(candidate.read_text())['requests'])})
        result['parity_all_repeats'] = comparisons
        result['parity_complete'] = len(comparisons)==args.repeats and all(x['passed'] for x in comparisons)
        ar_result = args.output/args.model_kind/'ar'/f'L{args.length}-B{batch}'/'result.json'
        if ar_result.exists() and result.get('whole_decode_tok_s'):
            baseline = json.loads(ar_result.read_text())
            if baseline.get('status')=='ok' and baseline.get('whole_decode_tok_s'):
                assert baseline['provenance']['hostname']==provenance['hostname']
                assert baseline['provenance']['gpu_before'].split(',')[1]==provenance['gpu_before'].split(',')[1]
                result['paired_ar_speedup'] = result['whole_decode_tok_s']/baseline['whole_decode_tok_s']
    ref.save(directory/'result.json',result)
    return result


ref.build_command = build_command
ref.extract_acceptance = extract_acceptance
ref.run_batch = run_batch
ref.run_cell = run_cell
if __name__ == '__main__':
    import sys
    if '--methods' not in sys.argv:
        sys.argv += ['--methods','ar','dflash2']
    ref.main()
