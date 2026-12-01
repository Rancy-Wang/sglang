"""Render audited JSON into a report without filling missing measurements."""
import argparse
import json
from pathlib import Path
import shlex

LABELS={'ar':'AR','fixed':'LoopSpec_fixed','dflash':'DFlash','loopcache':'LoopCache 官方'}
def load(path):return json.loads(path.read_text())
def fmt(value,digits=2):return '—' if value is None else f'{value:.{digits}f}'

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--correctness',type=Path,required=True);p.add_argument('--original-profile',type=Path,required=True);p.add_argument('--fixed-profile',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--token-audit',type=Path)
    a=p.parse_args();data=load(a.results);correct=load(a.correctness);orig=load(a.original_profile);fixed=load(a.fixed_profile)
    tokens=load(a.token_audit) if a.token_audit else None
    b8=[r for r in fixed if r['bs']==8]
    passed=correct['passed'] and len(b8)==2 and all(r['median_under_0_3_ms'] for r in b8)
    complete=passed and data['all_cells_accounted'] and len(data['systems'])==4 and bool(tokens and tokens['loopspec_full_matrix_token_exact']) and data.get('final_gpu_cleanup',{}).get('passed',False)
    overview=['', '## 主要结果', '',
              '下表只在完成三轮且无回退的实测点中比较；“最快”限于本报告配置与输入，不外推到其他硬件或模型。', '',
              '| 输入长度 | BS | 最快系统 | Decode tok/s | LoopSpec ×AR（Decode） | LoopSpec ×AR（E2E） |',
              '|---|---:|---|---:|---:|---:|']
    for length in (2048,4096):
        for bs in (1,8,16,32):
            valid=[r for r in data['cells'] if r['length']==length and r['bs']==bs and r['status']=='ok']
            if not valid:continue
            best=max(valid,key=lambda r:r['decode_tokens_s_median'])
            ls=next((r for r in valid if r['system']=='fixed'),{})
            overview.append(f'| {length} | {bs} | {LABELS[best["system"]]} | {fmt(best["decode_tokens_s_median"])} | {fmt(ls.get("speedup_vs_ar"))} | {fmt(ls.get("e2e_speedup_vs_ar"))} |')
    lines=['# Ouro-2.6B-Thinking：GPU metadata 修复与四系统吞吐对比','',
           f'状态：{"验收数据完整" if complete else "未完成；不能宣称全部通过"}。阶段一在本报告invariant数值配置下的正确性与性能门槛：{"通过" if passed else "未通过"}。',
           f'配置统计：{json.dumps(data.get("status_counts",{}),ensure_ascii=False)}。有效配置各有完整预热及3轮测量；边界点保留失败/排队证据，不提供虚构的有效吞吐。',
           *overview, '', '## 实验条件与证据范围','',
           '- 主机 A12；TP=2；物理 GPU4/5（A100-80GB），UUID `GPU-25a02b46-4353-43fa-acf3-62bedbd98cb6` / `GPU-77884f42-7b1e-cd9f-5040-d63776da5190`。A10/A11因全部GPU忙而跳过，A系列均经X5持久通道访问。',
           '- 同一 Ouro-2.6B-Thinking checkpoint，完整 `total_ut_steps=4`；权重、hidden 和 KV 为 BF16，不启用 KV quant。使用 checkpoint 自带 Thinking 模板；固定 AIME25 英文数学上下文拼接后在模板内部截断，各请求不同，输入 IDs 严格为2048或4096。完整模板、原文数据哈希、每请求 token IDs 见远端 `inputs.json`。',
           '- `temperature=0, top_k=1, ignore_eos=True`，每请求输出512 tokens；每个cell完整512-token预热，再独立3轮512-token测量取中位数。通过单次batch envelope提交BS，禁止把小组吞吐冒称完整BS。',
           '- AR/LoopSpec/DFlash：Torch2.14.1+cu130，SGLang基线v0.5.22的用户fork。使用已核验的invariant Triton GEMM，并禁用BF16 reduced-precision reduction；lm-head权重/输入仍BF16，输出FP32。AR/LoopSpec启用优化RoPE/SiLU；DFlash遵循现有hf_reference target适配及block_size=16。',
           '- 官方LoopCache固定SHA `e8bb649c260dce7ece85958ce1288b131596c74e`，独立SGLang0.5.9/Torch2.9.1+cu128/Transformers4.57.1环境，method=3；使用官方数值实现，没有注入移植repo的invariant hook。框架与算子路径差异属于本次四系统配置，不能宣称完全相同的浮点执行。',
           '- LoopCache固定method=3以测量用户指定的cyclic/width约束；当前官方`auto`在输入小于8192时选择method=1，本报告没有混入auto结果。外部observer仅增加计数与计时，官方tracked源码保持不变。',
           '- 四系统decode CUDA Graph开启；原生SGLang prefill graph关闭。正式吞吐不启用Profiler。',
           '', '## 修复与正确性','',
           '移植版实际链路为 `python/sglang/srt/speculative/loopspec/{worker,pipeline,utils}.py`。官方 `branching/manager.py` / `graph_ops.py`仅作只读参考。每请求预分配GPU mapping行，prefill一次初始化完整前缀，随后每lane仅更新有界未提交尾部和commit增量；R=4时增量大小与历史长度无关。一次固定16KiB控制包H2D、metadata kernel、embedding和hidden gather纳入prepare graph，core之后一次scatter保存稳定state-row中的hidden。 复杂度表述针对每lane的logical-prefix增量；整个batch仍随B和W增长。公共recurrent executor保留图内depth/role地址翻译，本次没有将注意力或全部GPU地址计算宣称为O(1)。',
           '',
           'TP2每rank缓存完整BF16 embedding表，增加192MiB，消除逐步TP embedding collective。使用仓库既有派生权重缓存协议拒绝在线替换权重；加载不同checkpoint须重启worker。优化范围为Ouro无input injection的embedding-only prelude。',
           '',
           f'严格三方核验结果：`passed={correct["passed"]}`；BS1/8各两次，共18条×128 tokens，AR/原版/修复版精确比对token IDs及长度，原版/修复版接受计数精确比对。CUDA lifecycle oracle另外覆盖单/双proposal、2K/8K前缀、异步拒绝、fork/prune/commit、请求row复用及eager/graph执行。',
           '',
           '默认native cuBLAS路径曾失败：AR/orig仅8/18、AR/fixed仅10/18精确相同，BS8发生数值分歧；这些反例保留在`native-correctness.json`。invariant配置通过不等于native配置通过，正式矩阵没有把native性能与invariant正确性混用。',
           '', '## prepare_rows 完整区间 profiling','',
           '以下是PyTorch Profiler与同步采集的完整函数CPU计时/CUDA event stream区间。GPU stream包含主机供给和TP等待，不是kernel busy时间；没有只挑metadata kernel，也没有移出slot分配。门槛为BS8两rank的CPU和GPU中位数均<0.3ms，P95/最大值仍保留。初始输入2048，profile输出128；历史A13约7ms不替代本次A12配对基线。',
           '', '| 版本 | BS | TP rank | 样本数 | CPU中位 ms | CPU均值 ms | CPU P95 ms | CPU最大 ms | GPU stream中位 ms |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,rows in (('原版',orig),('修复版',fixed)):
        for r in sorted(rows,key=lambda x:(x['bs'],x['tp_rank'])):
            c=r['cpu'];g=r['gpu_stream']
            lines.append(f'| {name} | {r["bs"]} | {r["tp_rank"]} | {c["n"]} | {fmt(c["median_ms"],4)} | {fmt(c["mean_ms"],4)} | {fmt(c["p95_ms"],4)} | {fmt(c["max_ms"],4)} | {fmt(g["median_ms"],4)} |')
    if b8:
        ranges={key:f'{fmt(min(r["gpu_stream"][key] for r in b8),4)}–{fmt(max(r["gpu_stream"][key] for r in b8),4)}' for key in ('mean_ms','p95_ms','max_ms')}
        lines += ['', f'修复版BS8的GPU stream均值为{ranges["mean_ms"]}ms，P95为{ranges["p95_ms"]}ms，最大值为{ranges["max_ms"]}ms；门槛通过不表示每一步均低于0.3ms。']
    if data.get('profiler_cpu_annotations'):
        lines += ['', '补充直接读取PyTorch CPU `user_annotation`：上表外层CPU计时额外包含测量用CUDA event的创建与record；下表是相同PID、相同调用顺序、相同完整BS过滤的完整函数body区间。两种口径并列保留，不改变已记录的外层中位数验收门槛。', '',
                  '| 版本 | BS | TP rank | 样本数 | CPU body中位 ms | CPU body均值 ms | CPU body P95 ms | CPU body最大 ms |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|']
        for name,key in (('原版','orig'),('修复版','fixed')):
            for r in sorted(data['profiler_cpu_annotations'].get(key,[]),key=lambda r:(r['bs'],r['tp_rank'])):
                c=r['cpu_profiler_annotation']
                lines.append(f'| {name} | {r["bs"]} | {r["tp_rank"]} | {c["n"]} | {fmt(c["median_ms"],4)} | {fmt(c["mean_ms"],4)} | {fmt(c["p95_ms"],4)} | {fmt(c["max_ms"],4)} |')
    lines += ['', '## 四系统测量','',
              '![四系统吞吐随BS变化](throughput.png)', '',
              'Pure decode以所有请求首token抵达之后为起点，以最后响应为终点，只计该区间剩余tokens。若有请求在此起点前已经结束，该cell无效，不把排队串行化当作完整BS。E2E包含提交、排队、prefill与decode。TTFT/prefill前段及所有原始时间戳保存在JSON；它不是独立GPU prefill kernel耗时。TPOT为逐请求首token后的时间/剩余tokens均值。显存为250ms采样的最大单卡占用，可能漏过更短的瞬时峰值；表中依次列三轮正式测量峰值/包含完整预热的峰值，含预留KV与graphs，不是两卡总和。连续sweep的含预热峰值还可能包含前一配置残留缓存的释放/重建过渡。原生服务预分配静态KV池，官方LoopCache随批次分配/复用缓存，NVML峰值差异不能直接解释为KV压缩倍率。',
              '', 'γ定义随算法不同：AR=1 token/full-R step；LoopSpec=verified token/core cycle（接受率=accepted/tested，另存等价AR步数4γ）；DFlash=completion tokens/verify calls（含bonus）；LoopCache method=3为verified outputs/完整depth=4 cyclic cycle，官方`BatchDecoder.cycle()`内部执行四个tick phase，JSON另存每core phase的γ/4。官方未提供draft accepted/tested概率。禁止将这些γ当成同一接受长度直接比较。']
    for length in (2048,4096):
        lines += ['',f'### 输入{length} / 输出512','',
                  '| 系统 | BS | 状态 | Decode tok/s | E2E tok/s | TPOT ms/tok | γ | 接受率 | 峰值 GiB/卡（测量/含预热） | Decode ×AR | Decode ×Fixed |',
                  '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for system in LABELS:
            for r in data['cells']:
                if r['system']!=system or r['length']!=length:continue
                rate=r.get('acceptance_rate_median');rate='—' if rate is None else f'{rate*100:.1f}%'
                memory='—' if r.get('peak_gpu_memory_gib_max') is None else fmt(r['peak_gpu_memory_gib_max'])+' / '+fmt(r.get('peak_workload_gpu_memory_gib_max'))
                values=[LABELS[system],str(r['bs']),r['status'],fmt(r.get('decode_tokens_s_median')),fmt(r.get('e2e_tokens_s_median')),fmt(r.get('tpot_ms_median')),fmt(r.get('gamma_median'),3),rate,memory,fmt(r.get('speedup_vs_ar')),fmt(r.get('speedup_vs_fixed'))]
                lines.append('| '+' | '.join(values)+' |')
    if tokens:
        lines += ['', '## 矩阵输出审计', '',
                  '除阶段一硬验收外，对共同可行cell的每轮输出进行逐请求比较。下表分别列前128 tokens及完整512 tokens与本次AR一致的序列数；不可行BS没有伪造参考输出。', '',
                  '| 系统对AR | 比较序列数 | 前128 tokens精确一致 | 完整512 tokens精确一致 |', '|---|---:|---:|---:|']
        for system, row in tokens['summary'].items():
            lines.append(f'| {LABELS[system]} | {row["total"]} | {row["prefix_128_exact"]} | {row["full_512_exact"]} |')
        lines += ['', f'LoopSpec矩阵完整512-token严格比较：`{tokens["loopspec_full_matrix_token_exact"]}`。逐请求首分歧位置和三轮重复一致性保存在`cross-system-tokens.json`。']
        if any(r['full_512_exact']<r['total'] for r in tokens['summary'].values()):
            lines += ['', '存在跨实现token分歧，不能把该系统的吞吐称为与此AR逐token相同输出的速度。不同框架/算子路径是已知配置差异，但尚未单独证明所有分歧的原因；此处性能表是输入/输出长度对齐的系统实测，不是做题准确率评测。']
    lines += ['', '## 容量与限制','', '| 系统 | 输入长度 | 最大无回退实测BS | 失败/限制点 |', '|---|---:|---:|---|']
    for r in data['limits']:
        text=', '.join(f'BS{x["bs"]}: {x["status"]}' for x in r['boundaries']) or '请求网格内未触边界；不推断更大BS可行'
        lines.append(f'| {LABELS[r["system"]]} | {r["length"]} | {r["max_no_fallback_bs"]} | {text} |')
    widths=[dict(length=r['length'],bs=r['bs'],status=r['status'],batches=r.get('actual_batches'),widths=r.get('actual_widths')) for r in data['cells'] if r['system']=='loopcache' and r.get('actual_widths')]
    lines += ['', '官方当前SHA在`sglang/loopcache_sglang/worker.py:164`要求greedy top_k=1；`loopcache/batching/decoder.py:20`使用`min(max_active, max(1,256//batch))`，Ouro的max_active=5。运行时实际batch/width如下，源代码行号与历史版本不同：','',
              '| 输入长度 | 请求BS | 实际内部batch | 实际width | 状态 |','|---|---:|---|---|---|']
    for r in widths:
        lines.append(f'| {r["length"]} | {r["bs"]} | {r["batches"]} | {r["widths"]} | {r["status"]} |')
    if widths and all(r['widths']==[5] for r in widths):
        lines += ['', '本次已测width始终为5，`256//batch`没有进一步降低max_active；实际分组较小且未通过并发barrier的点不能称为所请求BS的同步批次。']
    lines += ['', '状态说明：`kv_pool_oom`为已配置KV slot池耗尽，`cuda_oom`才是CUDA显存分配失败；`retraction`为KV回退；`invalid_decode_barrier`表示至少一条请求已完成而其他请求尚未收到首token，不满足该BS的并发计时条件；`split_batch`表示官方实际固定分组小于请求BS；`not_run_after_boundary`为触边界后未继续测量。没有实测到CUDA OOM就不写OOM，排队限制与显存OOM分开报告。', '', '## 复现与文件','',
              '远端根目录：`/homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata`。结构化汇总见同目录交付的`results.json`；每轮原始SSE token IDs、时间戳、内存样本、server.log、launch.json、preflight.json及gpu-after.json均保留。原始Profiler trace较大，留在远端profile目录；JSON汇总保留绝对原始路径。',
              '', '以下命令来自实际launch.json。须配套该文件记录的PYTHONPATH、CUDA_HOME、LD_LIBRARY_PATH及invariant环境变量；不可只复制模型参数而遗漏数值配置。']
    native=data['systems'].get('ar',{}).get('launch')
    if native:
        driver=str(Path(native['repo'])/'research/loopspec/experiments/2026-12-01-gpu-metadata/run_service.py')
        repro='/homes/ruoxi07/experiments/loopspec/reproduce-gpu-metadata-001'
        lines += ['', '新建一个未使用的复现目录，并复用原始输入fixture。以下命令只复制输入数据；代码仍通过Git检出实际SHA。', '', '```sh', f'mkdir -p {repro}', f'cp /homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata/inputs.json {repro}/inputs.json', '```']
    for system, meta in data['systems'].items():
        launch=meta.get('launch')
        if not launch:continue
        lines += ['',f'### {LABELS[system]}','',f'SHA：`{launch["sha"]}`；repo：`{launch["repo"]}`。','', '```sh']
        for key,value in launch['env'].items():
            lines.append('export '+key+'='+shlex.quote(value) if value is not None else 'unset '+key)
        lines += [shlex.join(launch['command']),'```','',f'原始矩阵目录：`{meta["directory"]}`。']
        if native:
            command=launch['command']
            measure=[native['command'][0],driver,'--root',repro,'--system',system,'--repo',launch['repo'],
                     '--phase','matrix','--gpus',launch['env']['CUDA_VISIBLE_DEVICES'],
                     '--port',command[command.index('--port')+1],'--attempt','reproduce',
                     '--math-profile',launch['math_profile'],'--server-python',command[0],
                     '--model',command[command.index('--model-path')+1]]
            if '--speculative-draft-model-path' in command:
                measure += ['--draft',command[command.index('--speculative-draft-model-path')+1]]
            lines += ['', '正式复现使用下列驱动命令；驱动自行启动并清理上面的服务，执行完整预热和三轮矩阵：', '', '```sh', shlex.join(measure),'```']
    if native:
        original_repo=str(Path(native['repo']).parent/'sglang-gpu-metadata-orig')
        audit_dir=str(Path(data.get('analysis_checkout',native['repo']))/'research/loopspec/experiments/2026-12-01-gpu-metadata')
        lines += ['', '### 阶段一复现', '',
                  '原版仓库须固定在`1fd5341571b1c5b092a3f9b62ed21cd1e8b6ac7d`，修复版为本报告native launch记录的SHA。使用前面的native CUDA环境；下列命令顺序执行，驱动会设置invariant math和服务端PYTHONPATH。', '', '```sh']
        for key,value in native['env'].items():
            lines.append('export '+key+'='+shlex.quote(value) if value is not None else 'unset '+key)
        for i,system in enumerate(('ar','orig','fixed')):
            repo=original_repo if system=='orig' else native['repo']
            lines.append(shlex.join([native['command'][0],driver,'--root',repro,'--system',system,'--repo',repo,'--phase','correctness','--gpus','4,5','--port',str(31501+i),'--attempt','reproduce','--math-profile','invariant']))
        lines.append(shlex.join([native['command'][0],audit_dir+'/analyze_correctness.py','--ar',repro+'/correctness/ar-reproduce','--orig',repro+'/correctness/orig-reproduce','--fixed',repro+'/correctness/fixed-reproduce','--output',repro+'/correctness-gate.json']))
        for i,system in enumerate(('orig','fixed')):
            repo=original_repo if system=='orig' else native['repo']
            lines.append(shlex.join([native['command'][0],driver,'--root',repro,'--system',system,'--repo',repo,'--phase','profile','--gpus','4,5','--port',str(31504+i),'--attempt','reproduce','--math-profile','invariant']))
        lines.append(shlex.join([native['command'][0],audit_dir+'/analyze_profile.py',repro+'/profile','--output',repro+'/profile-summary.json']))
        for eager,label in ((False,'graph'),(True,'eager')):
            cmd=[native['command'][0],audit_dir+'/check_metadata.py','--cuda',*(['--eager'] if eager else []),'--output',repro+'/cuda-oracle-'+label+'.json']
            lines.append('CUDA_VISIBLE_DEVICES=4 '+shlex.join(cmd))
        lines += ['```']
        raw='/homes/ruoxi07/experiments/loopspec/2026-12-01-gpu-metadata'
        audit_python='/tmp/loopspec-report-audit/bin/python'
        run_args=[v for system,meta in data['systems'].items() for v in ('--run',system+'='+Path(meta['directory']).name)]
        lines += ['', '### 从保存的原始数据重建交付物', '',
                  f'后处理代码提交：`{data.get("analysis_commit","尚未记录")}`；独立审计checkout：`{data.get("analysis_checkout",native["repo"])}`；各脚本SHA256见`results.json`。服务checkout继续固定实测SHA，独立审计checkout通过Git获取这些工具，避免后续分支新增功能改变实测源码。以下命令重建本次已保存的证据，不启动GPU服务。重新测量时应使用新实验目录及新的GPU终检快照。', '', '```sh',
                  'python3 -m venv /tmp/loopspec-report-audit',
                  audit_python+' -m pip install ijson==3.4.0 matplotlib==3.10.0',
                  shlex.join([audit_python,audit_dir+'/collect_matrix.py','--root',raw,*run_args,'--output',raw+'/four-system-matrix.json']),
                  shlex.join([audit_python,audit_dir+'/audit_tokens.py','--root',raw,'--results',raw+'/four-system-matrix.json',*run_args,'--output',raw+'/cross-system-tokens.json'])]
        for key,folder in (('orig','orig-r3-invariant'),('fixed','fixed-r5-invariant')):
            lines.append(shlex.join([audit_python,audit_dir+'/analyze_profiler_cpu.py',raw+'/profile/'+folder,'--output',raw+'/'+key+'-profiler-cpu.json']))
        lines += [shlex.join([audit_python,audit_dir+'/finalize_results.py','--root',raw,'--output',raw+'/results.json']),
                  shlex.join([audit_python,audit_dir+'/plot_results.py',raw+'/results.json','--output',raw+'/throughput.png']),
                  shlex.join([audit_python,audit_dir+'/render_report.py','--results',raw+'/results.json','--correctness',raw+'/invariant-correctness-r5.json','--original-profile',raw+'/orig-profile-r3.json','--fixed-profile',raw+'/fixed-profile-r5.json','--token-audit',raw+'/cross-system-tokens.json','--output',raw+'/report.md']), '```']
    lines += ['', '## 清理证据','']
    if data.get('final_gpu_cleanup'):
        lines += ['全部测量结束后的最终独立检查：', '', '```json',json.dumps(data['final_gpu_cleanup'],ensure_ascii=False,indent=2),'```','']
    for system,meta in data['systems'].items():
        lines += [f'{LABELS[system]} 服务退出后的GPU快照：','', '```text', str((meta.get('gpu_after') or {}).get('snapshot','尚无数据')), '```','']
    a.output.write_text('\n'.join(lines)+'\n')

if __name__=='__main__':main()
