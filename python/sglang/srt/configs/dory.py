"""Raw (alternating sublayer) Dory checkpoint and recurrent KV layout."""

from transformers import PretrainedConfig


class DoryConfig(PretrainedConfig):
    model_type = "dory"

    def __init__(
        self,
        *,
        n_input_layers=16,
        n_recurrent_layers=40,
        n_output_layers=16,
        n_recurrent_loops=2,
        recurrent_kv_cache_mode="per_loop",
        num_hidden_layers=72,
        hidden_size=2560,
        intermediate_size=7168,
        head_dim=256,
        num_attention_heads=16,
        num_key_value_heads=4,
        vocab_size=131072,
        sliding_window=1024,
        layer_types=None,
        rope_parameters=None,
        post_kv_repeats=1,
        **kwargs,
    ):
        kwargs.setdefault("architectures", ["DoryForCausalLM"])
        kwargs.setdefault("tie_word_embeddings", False)
        kwargs.setdefault("max_position_embeddings", 262144)
        kwargs.setdefault("initializer_range", 0.0177)
        kwargs.setdefault("ngpt_alpha_init", 0.05)
        kwargs.setdefault("attention_output_gate_logit_scale_init", None)
        super().__init__(**kwargs)
        self.n_input_layers = n_input_layers
        self.n_recurrent_layers = n_recurrent_layers
        self.n_output_layers = n_output_layers
        self.n_recurrent_loops = n_recurrent_loops
        self.recurrent_kv_cache_mode = recurrent_kv_cache_mode
        self.post_kv_repeats = post_kv_repeats
        self.num_hidden_layers = num_hidden_layers
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.vocab_size = vocab_size
        self.sliding_window = sliding_window
        if layer_types is None:
            layer_types = [
                "mlp"
                if i % 2
                else ("full_attention" if i % 8 == 6 else "sliding_attention")
                for i in range(num_hidden_layers)
            ]
        self.layer_types = layer_types
        self.rope_parameters = (
            rope_parameters
            if rope_parameters is not None
            else {
                kind: {
                    "rope_type": "default",
                    "rope_theta": base,
                    "partial_rotary_factor": 1.0,
                }
                for kind, base in (
                    ("full_attention", 10000000),
                    ("sliding_attention", 10000),
                )
            }
        )
        self.validate_layout()

    def validate_layer_type(self):
        # HF's generic validator assumes one attention per layer.
        if not hasattr(self, "layer_types"):
            return
        if len(self.layer_types) != self.num_hidden_layers or any(
            t not in (("mlp",) if i % 2 else ("sliding_attention", "full_attention"))
            for i, t in enumerate(self.layer_types)
        ):
            raise ValueError("Expected alternating Dory attention and MLP sublayers")

    def validate_layout(self):
        self.validate_layer_type()
        parts = (self.n_input_layers, self.n_recurrent_layers, self.n_output_layers)
        if (
            any(type(n) is not int or n <= 0 or n % 2 for n in parts)
            or sum(parts) != self.num_hidden_layers
        ):
            raise ValueError("Invalid Dory section boundaries")
        if type(
            self.n_recurrent_loops
        ) is not int or self.n_recurrent_loops not in range(1, 5):
            raise ValueError("Dory supports 1 to 4 loops")
        if self.recurrent_kv_cache_mode not in ("last_loop", "per_loop"):
            raise ValueError("Expected last_loop or per_loop")
        if type(self.post_kv_repeats) is not int or self.post_kv_repeats not in (
            1,
            self.n_recurrent_loops,
        ):
            raise ValueError("Invalid Dory post KV repeats")
        if (
            self.head_dim % 2
            or self.num_attention_heads % self.num_key_value_heads
            or self.sliding_window < 2
        ):
            raise ValueError("Invalid Dory GQA or window")
        for name in set(self.layer_types[::2]):
            rope = self.rope_parameters[name]
            if (
                rope["rope_type"] != "default"
                or rope["rope_theta"] <= 0
                or rope.get("partial_rotary_factor", 1) != 1
            ):
                raise ValueError("Expected full-dimensional default Dory RoPE")

    @property
    def total_ut_steps(self):
        return self.n_recurrent_loops

    def configure_speculation(self, algorithm, overrides):
        self.validate_layout()
        if algorithm is None:
            return
        if algorithm not in ("LOOPSPEC", "LCS", "LCS_V2", "LCSH", "DFLASH", "LOOPCACHE"):
            raise ValueError("Dory supports LoopSpec, LoopCache, LCS, LCSH and DFLASH speculation")
        if self.recurrent_kv_cache_mode != "per_loop" or self.total_ut_steps != 4:
            raise ValueError("Dory speculation requires four loops and per_loop KV")
        repeats = 4 if algorithm == "LOOPSPEC" else 1
        if "post_kv_repeats" in overrides and self.post_kv_repeats != repeats:
            raise ValueError(f"Dory {algorithm} requires post_kv_repeats={repeats}")
        self.post_kv_repeats = repeats

    @property
    def n_layers_in_recurrent_block(self):
        return self.n_recurrent_layers // 2

    @property
    def recurrent_kv_layout(self):
        # Recompute after --json-model-override-args, including in worker processes.
        return {
            "pre": (self.n_input_layers // 2, 1),
            "core": (
                self.n_layers_in_recurrent_block,
                1
                if self.recurrent_kv_cache_mode == "last_loop"
                else self.total_ut_steps,
            ),
            "post": (self.n_output_layers // 2, self.post_kv_repeats),
        }

    @property
    def attention_order(self):
        self.validate_layout()
        start = 0
        layers = []
        for count, copies in self.recurrent_kv_layout.values():
            stop = start + 2 * count
            layers.extend(list(range(start, stop, 2)) * copies)
            start = stop
        return layers

    @property
    def logical_attention_layers(self):
        return len(self.attention_order)

    def layer_ids(self, kind):
        return [
            i for i, p in enumerate(self.attention_order) if self.layer_types[p] == kind
        ]
