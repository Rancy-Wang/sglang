"""Standalone scientific plot of measured medians and three-run ranges."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser();p.add_argument('results',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    data=json.loads(a.results.read_text())
    labels={'ar':'AR','fixed':'LoopSpec fixed','dflash':'DFlash','loopcache':'LoopCache official'}
    colors={'ar':'#455a64','fixed':'#006db0','dflash':'#c44e00','loopcache':'#7b3294'}
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for col,length in enumerate((2048,4096)):
        for row,metric in enumerate(('decode_tokens_s','e2e_tokens_s')):
            ax=axes[row,col]
            for system,label in labels.items():
                cells=sorted((r for r in data['cells'] if r['system']==system and r['length']==length and r['status']=='ok'),key=lambda r:r['bs'])
                if not cells:continue
                x=[r['bs'] for r in cells];y=[r[metric+'_median'] for r in cells]
                low=[v-min(t[metric] for t in r['repeats']) for r,v in zip(cells,y)]
                high=[max(t[metric] for t in r['repeats'])-v for r,v in zip(cells,y)]
                ax.errorbar(x,y,yerr=[low,high],label=label,color=colors[system],marker='o',capsize=3,linewidth=1.8)
            ax.set_xscale('log',base=2);ax.set_xticks([1,2,4,8,16,32],labels=['1','2','4','8','16','32'])
            ax.set_ylim(bottom=0);ax.set_xlabel('Batch size');ax.set_ylabel('Throughput (output tokens/s)')
            ax.set_title(f'Input {length}, output 512 — '+('pure decode' if row==0 else 'end-to-end'))
            ax.grid(alpha=.2)
    axes[0,0].legend(frameon=False)
    fig.suptitle('Ouro-2.6B-Thinking · BF16 weights/KV · A12, same A100-80GB pair · TP=2\nMedians of 3 runs; whiskers show min/max, not confidence intervals\nLength-aligned comparison; numerical paths and outputs differ (see report)',fontsize=12)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.output,dpi=180)
    fig.savefig(a.output.with_suffix('.svg'))
    plt.close(fig)


if __name__=='__main__':main()
