"""Generate a table only from complete, same-pair AIME25 cohorts."""
import argparse
import json
from pathlib import Path

METHODS=['bf16','loopspec','specvq','specvqplus']

def report(root,single=False):
    table=['| BS | BF16 tok/s | LoopSpec tok/s | ×BF16 | SpecVQ tok/s | ×BF16 | SpecVQ+ tok/s | ×BF16 |',
           '| --- | --- | --- | --- | --- | --- | --- | --- |']
    metadata=[];complete=True;head_modes=set();math_modes=set()
    for bs in (1,2,4,8,16):
        job=root/('throughput-single' if single else 'throughput')/f'bs{bs}'
        expected=bs if single else 30
        manifest=json.loads((job/'manifest.json').read_text()) if (job/'manifest.json').exists() else None
        if manifest is not None:
            head_modes.add(manifest['fp32_lm_head'])
            math_modes.add((manifest.get('full_precision_reduction',False),manifest.get('invariant_math',False)))
        values=[]
        for method in METHODS:
            path=job/method/'summary.json'
            if not path.exists():values.append(None);complete=False;continue
            s=json.loads(path.read_text());assert s['method']==method and s['samples']==expected and s['complete']
            assert s['cuda_graph_verified'] and manifest['require_cuda_graph']
            assert manifest['protocol']=='native-performance-with-disclosed-fp-drift' and not manifest['smoke']
            assert [i for c in s['cohorts'] for i in c['ids']]==list(range(expected))
            assert all(c['actual_batch']<=bs for c in s['cohorts'])
            if not s['valid_pure_decode']:values.append('capacity');continue
            rate=s['decode_tokens']/s['decode_seconds'];assert rate==s['decode_tokens_per_second']
            values.append(rate)
            metadata.append(dict(bs=bs,method=method,host=manifest['host'],gpus=manifest['gpus'],
                output_tokens=s['output_tokens'],decode_tokens=s['decode_tokens'],decode_seconds=s['decode_seconds']))
        base=values[0];line=[str(bs)]
        for i,v in enumerate(values):
            line.append(f'{v:.2f}' if isinstance(v,float) else '回退/并发不足' if v=='capacity' else '未完成')
            if i:line.append(f'{v/base:.3f}×' if isinstance(v,float) and isinstance(base,float) else '—')
        table.append('| '+' | '.join(line)+' |')
    assert len(head_modes)<=1, 'Do not combine different logits precision protocols'
    assert len(math_modes)<=1, 'Do not combine different GEMM/attention partition protocols'
    text='\n'.join(table)+('\n\nAIME25每个BS仅前BS题、单批，' if single else '\n\nAIME25 30题，')+'greedy，正常EOS，最多新增32768；TP2；每个BS的四方法使用同机同卡对。\n'
    text+='四方法decode均强制CUDA Graph（LoopSpec core及readout均有回退保护）；默认cuBLAS/BF16 logits/动态attention分块。固定归约配置已通过逐token正确性，默认路径存在浮点归约导致的输出差异，不能宣称逐token一致。\n'
    text+='主指标为cohort全部进入decode后的服务吞吐；实际输出长度不同，EOS后并发自然下降；单批口径起始请求数等于BS。不含prefill，发生回退重算的cell不计有效加速比。\n'
    if head_modes=={True}:text+='所有方法权重/KV按表中方案，LM head统一以BF16输入权重输出FP32 logits（移除最终BF16并列舍入）。\n'
    if any(mode[1] for mode in math_modes):text+='本表所有方法使用batch-invariant Triton GEMM；VQ/VQ+使用不随batch变化的attention分块。此为数值一致性配置，不代表默认cuBLAS/动态分块路径的性能。\n'
    (root/('throughput-single.md' if single else 'throughput.md')).write_text(text)
    (root/('throughput-single-metadata.json' if single else 'throughput-metadata.json')).write_text(json.dumps(dict(complete=complete,cells=metadata),indent=2)+'\n')
    print(text)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--single-cohort',action='store_true')
    a=p.parse_args();report(a.root,a.single_cohort)
