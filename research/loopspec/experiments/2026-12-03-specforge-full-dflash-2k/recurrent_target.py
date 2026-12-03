"""Independent SpecForge target adapter for released Raven and Huginn checkpoints.

No checkpoint source or config is edited. IDs are zero-based unrolled block
outputs, not physical layer IDs or HF's nonstandard hidden_states member.
"""
import json
from pathlib import Path

import torch
from torch import nn
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from safetensors import safe_open
from specforge.inference.target_engine.dflash_target_model import (
    DFlashTargetEngine, DFlashTargetOutput,
)


class ScaledEmbedding(nn.Module):
    def __init__(self, embedding, scale):
        super().__init__()
        self.embedding, self.scale = embedding, float(scale)

    def forward(self, ids):
        x = self.embedding(ids)
        return x * self.scale if self.scale != 1.0 else x


class RavenDFlashTargetEngine(DFlashTargetEngine):
    backend = "hf"
    feature_semantics = "zero-based full-depth unrolled block output before extra stage/final norm"

    def __init__(self, model, seed=0):
        super().__init__()
        self.model = model.eval().requires_grad_(False)
        self.seed = seed
        self.config = model.config
        assert self.config.mean_recurrence == 32
        self.full_depth = (self.config.n_layers_in_prelude
                           + 32 * self.config.n_layers_in_recurrent_block
                           + self.config.n_layers_in_coda)
        self.scale = float(self.config.init_values['embed_scale'])
        self.embed_tokens = ScaledEmbedding(model.transformer.wte, self.scale)
        self.lm_head = model.lm_head
        self.capture_features = {}
        self.last_hidden = None
        self._counter = 0
        blocks = (list(model.transformer.prelude) + list(model.transformer.core_block)
                  + list(model.transformer.coda))
        self._handles = [block.register_forward_hook(self._capture) for block in blocks]
        self._handles.append(model.transformer.ln_f.register_forward_hook(self._capture_norm))

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, torch_dtype=torch.bfloat16,
                        device='cuda', cache_dir=None, seed=0, **kwargs):
        from sglang.srt.configs.raven import RavenConfig
        # Released config names differ from HF weight-tying defaults. Resolve
        # from the checkpoint itself, without altering the original directory.
        raw = json.loads((Path(pretrained_model_name_or_path) / 'config.json').read_text())
        config = RavenConfig(**raw)
        original = get_class_from_dynamic_module(
            'raven_modeling_minimal.RavenForCausalLM', pretrained_model_name_or_path)

        class CompatibleRaven(original):
            _tied_weights_keys = {'lm_head.weight': 'transformer.wte.weight'} if raw['tie_embeddings'] else {}

            def __init__(self, config):
                super().__init__(config)
                if not hasattr(self, 'all_tied_weights_keys'):
                    self.post_init()

        model, loading = CompatibleRaven.from_pretrained(
            pretrained_model_name_or_path, config=config, trust_remote_code=True,
            torch_dtype=torch_dtype, cache_dir=cache_dir, local_files_only=True,
            output_loading_info=True,
        )
        if loading.get('missing_keys') or loading.get('unexpected_keys') or loading.get('mismatched_keys'):
            raise RuntimeError(f'Incomplete target weight load: {loading}')
        model = model.to(device)
        if config.tie_word_embeddings:
            model.lm_head.weight = model.transformer.wte.weight
        if raw.get('qk_bias'):
            # from_pretrained(dtype=bf16) can cast floating buffers. Use the
            # checkpoint's exact FP32 RoPE table, as native SGLang does.
            loaded_frequency = False
            for shard in sorted(Path(pretrained_model_name_or_path).glob('*.safetensors')):
                with safe_open(shard, framework='pt', device='cpu') as f:
                    if 'freqs_cis' in f.keys():
                        freq = f.get_tensor('freqs_cis')
                        assert freq.dtype == torch.float32
                        model.freqs_cis = freq.to(device)
                        loaded_frequency = True
                        break
            if not loaded_frequency:
                raise ValueError('Huginn checkpoint has no FP32 frequency buffer')
        return cls(model, seed)

    def _capture(self, module, args, output):
        index = self._counter
        self._counter += 1
        if index in (self.capture_layer_ids or ()):
            self.capture_features[index] = output.detach().clone()

    def _capture_norm(self, module, args, output):
        # Huginn calls ln_f before coda and again after it. Keep final call.
        self.last_hidden = output.detach()

    def set_capture_layers(self, layer_ids=None):
        if (not layer_ids or len(set(layer_ids)) != len(layer_ids)
                or any(type(i) is not int or not 0 <= i < self.full_depth for i in layer_ids)):
            raise ValueError('Expected unique zero-based unrolled layer IDs')
        self.capture_layer_ids = tuple(layer_ids)

    @torch.no_grad()
    def forward_sentence(self, ids):
        from sglang.srt.models.raven import initialize_recurrent_state
        assert ids.ndim == 2 and ids.shape[0] == 1
        self.capture_features = {}
        self._counter = 0
        positions = torch.arange(ids.shape[1], device=ids.device, dtype=torch.long)
        shape = self.model.transformer.wte(ids).reshape(-1, self.config.n_embd)
        initial = initialize_recurrent_state(
            shape, float(self.config.init_values['std']), self.scale,
            positions=positions, tokens=ids.reshape(-1), seed=self.seed,
        ).unsqueeze(0)
        output = self.model(input_ids=ids, input_states=initial, num_steps=32,
                            use_cache=False, position_ids=positions.unsqueeze(0))
        if self._counter != self.full_depth:
            raise AssertionError((self._counter, self.full_depth))
        return output

    @torch.no_grad()
    def generate_dflash_data(self, input_ids, attention_mask, loss_mask):
        if self.capture_layer_ids is None:
            raise ValueError('Capture layers must be configured')
        batch, length = input_ids.shape
        features = torch.zeros(batch, length, len(self.capture_layer_ids) * self.config.n_embd,
                               device=input_ids.device, dtype=self.model.transformer.wte.weight.dtype)
        for b in range(batch):
            n = int(attention_mask[b].sum())
            if not torch.all(attention_mask[b, :n] == 1) or torch.any(attention_mask[b, n:] != 0):
                raise ValueError('Only contiguous right padding is supported')
            self.forward_sentence(input_ids[b:b+1, :n])
            features[b, :n] = torch.cat([self.capture_features[i] for i in self.capture_layer_ids], -1)[0]
        return DFlashTargetOutput(features, input_ids, attention_mask, loss_mask)
