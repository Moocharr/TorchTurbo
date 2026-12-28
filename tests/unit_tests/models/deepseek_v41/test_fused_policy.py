"""Exercise model bindings through the public dispatcher on a meta model."""

import importlib

import pytest
import torch
import torch.distributed as dist

from torchturbo.engine.config import EngineConfig, MixedPrecisionPolicy, OpsConfig
from torchturbo.models.deepseek_v41 import DeepseekV41Config, TurboDeepseekV41ForCausalLM, npu
from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41RMSNorm
from torchturbo.models.deepseek_v41.packed_metadata import PackedAttentionMetadata
from torchturbo.models.deepseek_v41.parallel_plan import replace_moe
from torchturbo.models.modules.moe.experts import GroupedMLP
from torchturbo.ops import OpPolicy


def _build(config, engine=None, sp_size=1):
    with TurboDeepseekV41ForCausalLM.init_context(config, engine or EngineConfig()), torch.device("meta"):
        model = TurboDeepseekV41ForCausalLM._from_config(config)
        model.on_parallelized({"sp": {"sp_size": sp_size, "sp_group": None, "sp_rank": 0}})
    return model


@pytest.mark.parametrize("policy,precision", [
    (OpPolicy.AUTO, MixedPrecisionPolicy.FP32),
    (OpPolicy.CUSTOM, MixedPrecisionPolicy.BF16),
    (OpPolicy.NATIVE, MixedPrecisionPolicy.BF16),
])
def test_non_fused_policy_preserves_native_methods(config, npu_dispatcher, policy, precision):
    npu_dispatcher({"rms_norm": torch.mul})
    model = _build(config, EngineConfig(ops=OpsConfig(policy=policy), mixed_precision=precision))
    assert model.norm.forward.__func__ is DeepseekV41RMSNorm.forward
    assert model.sequence_parallel is None
    assert "_use_npu_fusions" not in config.to_dict()


@pytest.mark.parametrize("value", [[], ["rms_norm"]])
def test_legacy_fusion_list_is_ignored(config, npu_dispatcher, value):
    raw = config.to_dict()
    raw["text_config"]["npu_fused_ops"] = value
    with pytest.warns(FutureWarning, match="npu_fused_ops is retired"):
        restored = DeepseekV41Config.from_dict(raw)
    assert "npu_fused_ops" not in restored.to_dict()["text_config"]
    npu_dispatcher({"rms_norm": torch.mul})
    assert _build(restored).norm.forward.__func__ is npu._fused_rms_norm


def test_missing_dispatcher_is_not_a_native_fallback(config, npu_dispatcher, monkeypatch):
    monkeypatch.setattr(importlib.import_module("torchturbo.ops.ops"), "_OPS", None)
    with pytest.raises(RuntimeError, match="dispatcher is not configured"):
        _build(config)


def test_nested_initialization_and_failed_sp_restore_config(config, npu_dispatcher):
    npu_dispatcher({})
    with pytest.raises(NotImplementedError, match="requires fused sparse attention"):
        with TurboDeepseekV41ForCausalLM.init_context(config, EngineConfig()), torch.device("meta"):
            model = TurboDeepseekV41ForCausalLM._from_config(config)
            with TurboDeepseekV41ForCausalLM.init_context(config, EngineConfig(ops=OpsConfig(policy=OpPolicy.NATIVE))):
                assert not config._use_npu_fusions
            model.on_parallelized({"sp": {"sp_size": 2}})
    assert "_use_npu_fusions" not in config.to_dict()


@pytest.mark.parametrize("width,mult,iters,pre,post", [
    (128, 4, 20, True, True), (128, 2, 20, False, False),
    (192, 4, 20, False, False), (128, 4, 10, False, True),
])
def test_mhc_bindings(config, npu_dispatcher, width, mult, iters, pre, post):
    npu_dispatcher({"mhc_pre_sinkhorn_premix": torch.add, "mhc_post": torch.add})
    text = config.text_config
    text.hidden_size, text.hc_mult, text.hc_sinkhorn_iters = width, mult, iters
    layer = _build(config).layers[0]
    assert (layer._hc_pre.__func__ is npu._fused_mhc_pre) == pre
    assert (layer.hc_post.forward.__func__ is npu._fused_mhc_post) == post


@pytest.mark.parametrize("case", ["auto", "narrow", "disabled", "missing", "native_norm", "no_mla", "no_indexer"])
def test_sparse_bindings(config, monkeypatch, npu_dispatcher, case):
    text = config.text_config
    text.hidden_size = 128 if case == "narrow" else 1024
    text.head_dim, text.sliding_window, text.index_head_dim = 512, 128, 128
    targets = dict(rms_norm=torch.mul, sparse_flash_mla=torch.add, compressor=torch.add, lightning_indexer_v2=torch.add)
    if case == "missing":
        del targets["compressor"]
    if case == "no_mla":
        del targets["sparse_flash_mla"]
    if case == "no_indexer":
        del targets["lightning_indexer_v2"]
    if case == "disabled":
        monkeypatch.setenv("TORCH_TURBO_DISABLE_V41_FUSED_COMPRESSOR", "1")
    npu_dispatcher(targets, {"rms_norm": "torch_rms_norm"} if case == "native_norm" else {})
    model = _build(config)
    attn = model.layers[1].attn
    assert (model.sequence_parallel is not None) == (case != "no_mla")
    assert (model.norm.forward.__func__ is npu._fused_rms_norm) == (case != "native_norm")
    assert (attn.compressor.forward.__func__ is npu.compress_csa2) == (case in ("auto", "no_indexer"))
    assert (attn.indexer._select_blocks.__func__ is npu.select_indexer_blocks) == (case not in ("no_mla", "no_indexer"))


def test_dispatcher_plugins_reach_model_calls(config, npu_dispatcher):
    calls = []

    def rms(x, gamma, eps):
        calls.append("rms_norm")
        assert gamma.dtype == torch.float32
        return (x.float() * gamma).to(x.dtype)

    def swiglu(x):
        calls.append("swiglu")
        assert x.dtype == torch.float32
        gate, up = x.chunk(2, -1)
        return torch.nn.functional.silu(gate) * up

    def mla(q, kv, *args, **kwargs):
        calls.append("sparse_flash_mla")
        assert kwargs["cu_seq_lens_q"].tolist() == [0, 2]
        return q + kv

    def pool(x, wkv, wgate, boundaries, num_blocks, head_dim):
        calls.append("compressor")
        return x[:num_blocks, :head_dim]

    targets = {"rms_norm": rms, "swiglu": swiglu, "sparse_flash_mla": mla, "compressor": pool}
    npu_dispatcher(targets, {"compressor": "test::compressor"})
    cfg = config.text_config
    cfg.hidden_size, cfg.head_dim, cfg.sliding_window = 1024, 512, 128
    model = _build(config)
    norm = model.norm.to_empty(device="cpu")
    compressor = model.layers[1].attn.compressor.to_empty(device="cpu")
    torch.nn.init.ones_(norm.weight)
    torch.nn.init.ones_(compressor.norm.weight)
    x = torch.ones(1, 2, 1024, dtype=torch.bfloat16, requires_grad=True)
    metadata = PackedAttentionMetadata.from_boundaries(torch.tensor([0, 2], dtype=torch.int32), 2)
    hidden = norm(x)[..., :512]
    activated = npu._fused_swiglu(hidden, hidden, 0)
    attention = model.layers[0].attn.inner_attention_ops(
        hidden.unsqueeze(2), hidden, None, None, None, torch.zeros(1), metadata=metadata,
    )
    latent = compressor(x, metadata)
    assert calls == ["rms_norm", "swiglu", "sparse_flash_mla", "compressor", "rms_norm"]
    assert latent.dtype == hidden.dtype == attention.dtype == torch.bfloat16
    assert activated.dtype == torch.float32
    (activated.sum() + attention.sum() + latent.sum()).backward()
    assert x.grad.isfinite().all() and x.grad.count_nonzero()
    assert norm.weight.grad is not None and compressor.norm.weight.grad is not None


@pytest.mark.parametrize("limit", [0.0, 10.0])
@pytest.mark.parametrize("overrides,fused", [
    ({}, True),
    ({"swiglu": "torch_swiglu"}, False),
    ({"gated_activation": "torch_gated_activation"}, False),
    ({"gated_activation": "torch_gated_activation", "swiglu": "test::swiglu"}, False),
])
def test_routed_activation_uses_fp32_and_skips_empty_kernel(config, monkeypatch, npu_dispatcher, limit, overrides, fused):
    calls = []

    def swiglu(x):
        calls.append((x.shape[0], x.dtype))
        gate, up = x.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate) * up

    monkeypatch.setattr(dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)
    dispatcher = npu_dispatcher({"swiglu": swiglu}, overrides)
    gated_activation = dispatcher.gated_activation

    def gated(x, **kwargs):
        calls.append(("gated", x.dtype))
        assert "impl" not in kwargs
        return gated_activation(x, **kwargs)

    monkeypatch.setattr(dispatcher, "gated_activation", gated)
    config.text_config.swiglu_limit = limit
    with TurboDeepseekV41ForCausalLM.init_context(config, EngineConfig()), torch.device("meta"):
        model = TurboDeepseekV41ForCausalLM._from_config(config)
        layer = model.layers[0]
        layer.ffn = replace_moe(layer.ffn, config, {"ep_size": 1, "ep_group": None})
        model.on_parallelized({"sp": {"sp_size": 1}})
    if "gated_activation" in overrides:
        assert layer.ffn.shared_experts._activate.__func__ is npu._fused_shared_activation
    experts = layer.ffn.experts
    assert type(experts) is GroupedMLP
    for count in (2, 0):
        x = torch.linspace(-16, 16, count * 16, dtype=torch.bfloat16).reshape(count, 16).requires_grad_()
        probs = torch.full((count, 1), 0.37, requires_grad=True)
        result = experts.activation_func_with_probs(x, probs)
        assert result.shape == (count, 8) and result.dtype == x.dtype
        gate, up = x.float().chunk(2, dim=-1)
        if limit:
            gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
        expected = (torch.nn.functional.silu(gate) * up * probs).to(x.dtype)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            torch.autograd.grad(result.sum(), (x, probs)),
            torch.autograd.grad(expected.sum(), (x, probs)), rtol=0, atol=0,
        )
    assert calls == ([(2, torch.float32)] if fused else [("gated", torch.float32)] * 2)
