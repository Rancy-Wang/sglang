"""CPU contract tests for Raven/Huginn DFlash2 pipeline."""

import json
import os
from pathlib import Path

os.environ.setdefault("D2_ROOT", "/tmp/rh-dflash2-cpu-test")

import common
import train_anneal


def test_specs_match_json_configs():
    for mk, spec in common.SPECS.items():
        cfg = json.loads((Path(__file__).with_name(spec["config_file"])).read_text())
        assert cfg["hidden_size"] == spec["hidden_size"]
        assert cfg["vocab_size"] == spec["vocab_size"]
        assert cfg["spec_config"]["target_features"]["target_layer_ids"] == spec["taps"]
        assert cfg["spec_config"]["target_features"]["mask_token_id"] == spec["mask_token_id"]
        assert cfg["spec_config"]["selector_top_k"] == spec["selector_top_k"]
        assert cfg["spec_config"]["block"]["block_size"] == 8
        attn = cfg["attention_configs"]["sliding_attention"]
        assert (
            attn["num_attention_heads"],
            attn["num_key_value_heads"],
            attn["head_dim"],
        ) == (
            spec["num_attention_heads"],
            spec["num_key_value_heads"],
            spec["head_dim"],
        )
    assert common.SPECS["huginn"]["max_length"] == 4096
    assert common.SPECS["raven"]["stops"] == [128001, 128009]
    assert common.SPECS["huginn"]["stops"] == [65505, 65508]
    assert common.SPECS["huginn"]["hidden_size"] % 16 == 0


def test_schedule_coverage():
    train_anneal.cpu_contract()


def test_user_components():
    from prepare_data import grouped_validation
    # Validation 1 links to training via 2. Only 3 and 4 are pure held-out groups.
    rows = [(1, ["a"]), (2, ["a", "b"]), (3, ["c"]), (4, ["c"]),
            (5, ["b"]), (6, ["d"]), (7, ["e"])]
    assert grouped_validation(rows, {1, 2, 3, 4}) == {3, 4, 6, 7}


def test_native_stops():
    from types import SimpleNamespace
    import pytest

    for spec in common.SPECS.values():
        config = SimpleNamespace(
            hf_config=SimpleNamespace(bos_token_id=spec["bos_token_id"]),
            hf_eos_token_id={spec["stops"][0]},
        )
        assert common.check_stops(spec, config) == spec["stops"]
        config.hf_eos_token_id.add(65505 if spec["model_key"] == "raven" else 128001)
        with pytest.raises(AssertionError):
            common.check_stops(spec, config)
