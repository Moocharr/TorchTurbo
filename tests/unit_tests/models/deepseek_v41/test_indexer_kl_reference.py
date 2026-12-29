"""Check Indexer KL supervision, configuration and attention targets."""

import pytest
import torch

from torchturbo.engine.config import EngineConfig
from torchturbo.models.deepseek_v41 import DeepseekV41Config
from torchturbo.models.deepseek_v41.attention import compressed_attention_target
from torchturbo.models.deepseek_v41.configuration_deepseek_v41 import (
    DeepseekV41TextConfig,
)
from torchturbo.models.deepseek_v41.inputs import supervised_queries
from torchturbo.models.deepseek_v41.model import TurboDeepseekV41ForCausalLM
from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41ForCausalLM


@pytest.mark.parametrize("value", [-0.25, float("nan"), float("inf"), True, "0.25"])
def test_invalid_indexer_kl_coeff(value):
    with pytest.raises(ValueError, match="finite and non-negative"):
        DeepseekV41TextConfig(indexer_kl_loss_coeff=value)


def test_python_config_override_requires_valid_coefficient_and_fused_path():
    config = DeepseekV41Config()
    config.text_config.indexer_kl_loss_coeff = -1
    with pytest.raises(ValueError, match="finite and non-negative"):
        with TurboDeepseekV41ForCausalLM.init_context(config, EngineConfig()):
            pytest.fail("Negative KL coefficient was accepted.")
    config.text_config.indexer_kl_loss_coeff = 0.25
    with pytest.raises(ValueError, match="fused sparse attention"):
        with TurboDeepseekV41ForCausalLM.init_context(config, EngineConfig()):
            pytest.fail("KL was accepted without the fused path.")


def test_indexer_kl_training_requires_prepared_engine_inputs(config):
    config.text_config.indexer_kl_loss_coeff = 0.25
    native = DeepseekV41ForCausalLM(config).train()
    assert not native.layers[1].attn.indexer.wq_b.weight.requires_grad
    assert native(input_ids=torch.tensor([[4, 5]])).auxiliary_loss_sum is None
    model = TurboDeepseekV41ForCausalLM(config).train()
    assert model.layers[1].attn.indexer.wq_b.weight.requires_grad
    with pytest.raises(ValueError, match="packed Engine SFT input"):
        model(input_ids=torch.tensor([[4, 5]]))


def test_query_supervision_shifts_only_within_samples():
    labels = torch.tensor([[-100, 4, -100, 5, -100, 6, 7]])
    segments = torch.tensor([[1, 1, 1, 2, 2, 2, 0]])
    assert supervised_queries(labels, segments).tolist() == [[True, False, False, False, True, False, False]]


@pytest.mark.parametrize("coeff", [0.0, 0.25])
def test_reindex_requires_an_indexer_key_from_the_current_kv_source(config, coeff):
    text = config.text_config
    text.indexer_kl_loss_coeff = coeff
    text.index_source_layer_ids = [2]
    with pytest.raises(ValueError, match="layer 2 requires an Indexer key source with ratio 2"):
        DeepseekV41ForCausalLM(config)
    text.compress_ratios, text.kv_source_layer_ids = [2, 2, 2], [0, 1]
    text.index_source_layer_ids = [0, 2]
    with pytest.raises(ValueError, match="layer 2 requires an Indexer key source"):
        DeepseekV41ForCausalLM(config)
    text.index_source_layer_ids = [99]
    with pytest.raises(ValueError, match="index_source_layer_ids"):
        DeepseekV41ForCausalLM(config)


@pytest.mark.parametrize("stride", [1, 2])
def test_model_attention_target_matches_joint_denominator(stride):
    query = torch.zeros(1, 69, 2, 8, dtype=torch.bfloat16, requires_grad=True)
    original = torch.zeros(1, 2, 8)
    compressed = torch.zeros(1, 2, 8)
    window = torch.zeros(1, 69, 1, dtype=torch.long)
    selected = torch.tensor([[[0, 1]]]).repeat(1, 69, 1)
    window[:, 32] = selected[:, 32] = -1
    rows = torch.arange(0, 69, stride)
    result = compressed_attention_target(query, original, compressed, window, selected, torch.zeros(2), 1.0, rows)
    expected = torch.zeros(1, 69, 2)
    expected[:, ::stride] = 0.25
    expected[:, 32] = 0
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert not result.requires_grad
