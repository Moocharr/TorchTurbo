"""Check Indexer KL supervision, configuration and attention targets."""

import pytest
import torch

from torchturbo.engine.config import EngineConfig
from torchturbo.models.deepseek_v41 import DeepseekV41Config
from torchturbo.models.deepseek_v41.configuration_deepseek_v41 import DeepseekV41TextConfig
from torchturbo.models.deepseek_v41.model import TurboDeepseekV41ForCausalLM, supervised_queries
from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41ForCausalLM, compressed_attention_target
from torchturbo.models.deepseek_v41.npu import check_indexer_kl_config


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
    model = DeepseekV41ForCausalLM(config).train()
    with pytest.raises(ValueError, match="packed Engine SFT input"):
        model(input_ids=torch.tensor([[4, 5]]))


def test_query_supervision_shifts_only_within_samples():
    labels = torch.tensor([[-100, 4, -100, 5, -100, 6, 7]])
    segments = torch.tensor([[1, 1, 1, 2, 2, 2, 0]])
    assert supervised_queries(labels, segments).tolist() == [[True, False, False, False, True, False, False]]


def test_kl_requires_a_compatible_indexer_key_source():
    config = DeepseekV41TextConfig(
        num_hidden_layers=6, compress_ratios=[0, 2, 2, 2, 1, 1],
        kv_source_layer_ids=[1, 3, 4], index_source_layer_ids=[1, 3, 4, 5],
        index_head_dim=128, index_topk=512,
    )
    check_indexer_kl_config(config)
    config.index_source_layer_ids = [1, 3, 5]
    with pytest.raises(ValueError, match="layer 5 requires an Indexer key source with ratio 1"):
        check_indexer_kl_config(config)
    config.index_source_layer_ids = [99]
    with pytest.raises(ValueError, match="valid compressed index source layers"):
        check_indexer_kl_config(config)


def test_model_attention_target_matches_joint_denominator():
    query = torch.zeros(1, 2, 2, 8, requires_grad=True)
    original = torch.zeros(1, 2, 8)
    compressed = torch.zeros(1, 2, 8)
    window = torch.tensor([[[0], [-1]]])
    selected = torch.tensor([[[0, 1], [-1, -1]]])
    result = compressed_attention_target(query, original, compressed, window, selected, torch.zeros(2), 1.0)
    torch.testing.assert_close(result, torch.tensor([[[0.25, 0.25], [0.0, 0.0]]]), rtol=0, atol=0)
    assert not result.requires_grad
