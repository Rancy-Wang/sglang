# SPDX-License-Identifier: Apache-2.0
"""Depth-addressed adapters of the accepted LoopVQ CUDA readers.

Only address selection changes. R1 is intentional: two lanes can have different
loop planes, so the standalone R2 block's shared codebook is not applicable.
Source anchors fail closed if the original kernels change.
"""
import torch
from .official_quant_cuda import _CUDA_SRC
from .residual_attention_paged_cuda import _SRC, _replace_once
from .residual_attention_payload_cuda import _SOURCE
from .residual_context import context_source, context_suffix


def quant_source():
    s = _replace_once(_CUDA_SRC,
        'int B, float sm_scale, int pos_offset,',
        'const int64_t* DEPTH, long book_stride, int B, float sm_scale, int pos_offset,')
    s = _replace_once(s, '    int kv0[R], len[R];',
        '    K_CB += DEPTH[gb * R] * book_stride;\n'
        '    V_CB += DEPTH[gb * R] * book_stride;\n    int kv0[R], len[R];')
    s = _replace_once(s, 'att_lse.data_ptr<float>(), B,',
        'att_lse.data_ptr<float>(), freq_idx.data_ptr<int64_t>(), k_cb.stride(0) * base_layers, B,')
    s = _replace_once(s, 'int64_t pos_offset, int64_t mode)', 'int64_t pos_offset, int64_t mode, int64_t base_layers)')
    s = _replace_once(s, 'mode == 1 || mode == 17', 'mode == 1')
    return s


def residual_source(payload, context):
    s = context_source(_SOURCE if payload else _SRC, context)
    s = _replace_once(s, 'int H, int offset, long qs, long qh, float scale, int active_target)',
        'const int64_t* DEPTH, long cb_stride, long r_stride, long s_stride, '
        'int H, int offset, long qs, long qh, float scale, int active_target)')
    s = _replace_once(s, '    const int begin = PTR[b];',
        '    const long depth = DEPTH[b];\n'
        '    KC += depth * cb_stride; VC += depth * cb_stride;\n'
        '    KR += depth * r_stride; VR += depth * r_stride;\n'
        '    KS += depth * s_stride; VS += depth * s_stride;\n'
        '    const int begin = PTR[b];')
    s = _replace_once(s, 'torch::Tensor lse, int64_t offset,',
        'torch::Tensor lse, torch::Tensor depth, int64_t offset,')
    # Full tables have [4*base_layers,...]; a slice starting at base is passed.
    s = _replace_once(s, 'lse.data_ptr<float>(), q.size(1), offset,',
        'lse.data_ptr<float>(), depth.data_ptr<int64_t>(), '
        'kc.stride(0) * base_layers, kr.stride(0) * base_layers, '
        'ks.stride(0) * base_layers, q.size(1), offset,')
    s = _replace_once(s, 'int64_t target)', 'int64_t target, int64_t base_layers)')
    return s


_EXT = {}

def prepare(device, *, residual, context):
    if not 0 < context <= 40960:
        raise ValueError('SpecVQ context must be within 40960')
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('Prepare SpecVQ CUDA before graph capture')
    if torch.cuda.get_device_capability(device) != (8, 0):
        raise ValueError('SpecVQ optimized readers require SM80')
    from torch.utils.cpp_extension import load_inline
    with torch.cuda.device(device):
        names = ('residual', 'payload') if residual else ('quant',)
        result = {}
        for name in names:
            key = (name, context > 32768)
            if key not in _EXT:
                if name == 'quant':
                    declaration = ('void vqwide_v2_init();\nvoid vqwide_v2_cuda(' +
                        ','.join(['torch::Tensor'] * 15) + ',int64_t,double,int64_t,int64_t,int64_t);')
                    source, functions = quant_source(), ['vqwide_v2_init', 'vqwide_v2_cuda']
                    flags = ['-DVQW_GEOM_NG=32', '-DVQW_GEOM_KC=256', '-DVQW_GEOM_NGV=32',
                        '-DVQW_GEOM_KCV=256', '-DVQW_GEOM_L=128', '-DVQW_SPLIT_CAP=2048',
                        '-DVQW_THR=512', '-DVQW_UA1=2', '-DVQW_UAG=1', '-DVQW_UC=8',
                        '-DVQG_R=2', '-DVQG_PC=1', '-DVQW_MAX_SPLITS=48']
                else:
                    declaration = ('void residual_init();\nvoid residual_cuda(' +
                        ','.join(['torch::Tensor'] * 17) + ',int64_t,double,int64_t,int64_t);')
                    source = residual_source(name == 'payload', context)
                    functions = ['residual_init', 'residual_cuda']
                    if name == 'payload':
                        declaration += '\nint64_t residual_capacity();'
                        functions += ['residual_capacity']
                    flags = ['--fmad=false', '-DVQPLUS_THREADS=512', '-DVQPLUS_UNROLL=1',
                        '-DVQPLUS_GLOBAL=1', '-DVQPLUS_ASYNC=0', '-DVQPAGE_LAYOUT=2',
                        '-DVQPAGE_COOP=0', '-DVQPAGE_SCALAR=0']
                _EXT[key] = load_inline(name='specvq_depth_r1_v1_' + name + context_suffix(context),
                    cpp_sources='#include <torch/extension.h>\n' + declaration,
                    cuda_sources=source, functions=functions,
                    extra_cuda_cflags=['-O3', '-lineinfo', '-gencode=arch=compute_80,code=sm_80'] + flags)
            extension = _EXT[key]
            if name == 'quant': extension.vqwide_v2_init()
            else: extension.residual_init()
            result[name] = extension
        return result
