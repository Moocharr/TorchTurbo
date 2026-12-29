"""Exercise model bindings through the public dispatcher on a meta model."""

import importlib
import json
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from torchturbo.engine.config import EngineConfig, MixedPrecisionPolicy, OpsConfig
from torchturbo.models.deepseek_v41 import (
    DeepseekV41Config,
    TurboDeepseekV41ForCausalLM,
    attention,
    modeling_deepseek_v41,
    npu,
)
from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41RMSNorm
from torchturbo.models.deepseek_v41.packed_metadata import PackedAttentionMetadata
from torchturbo.models.modules.attention.ulysses import ulysses
from torchturbo.models.modules.moe.experts import GroupedMLP
from torchturbo.ops import OpImplKind, OpPolicy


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
    npu_dispatcher({"rms_norm": torch.mul}, policy=policy)
    model = _build(config, EngineConfig(ops=OpsConfig(policy=policy), mixed_precision=precision))
    assert model.norm.forward.__func__ is DeepseekV41RMSNorm.forward
    assert model.sequence_parallel is None
    assert "_npu_patch_targets" not in config.to_dict()


@pytest.mark.parametrize("policy", [OpPolicy.NATIVE, OpPolicy.CUSTOM])
def test_non_auto_binds_only_explicit_overrides(config, npu_dispatcher, policy):
    overrides = {"rms_norm": "test::rms_norm"}
    rms = Mock(side_effect=lambda x, gamma, eps: (x * gamma).to(x.dtype))
    npu_dispatcher({"rms_norm": rms, "swiglu": torch.add}, overrides, policy=policy)
    model = _build(config, EngineConfig(ops=OpsConfig(policy=policy, overrides=overrides)))
    model.norm(torch.ones(1, 2, 16, dtype=torch.bfloat16, device="meta"))
    rms.assert_called_once()
    assert model.layers[0].ffn.shared_experts._activate.__func__ is not npu._fused_shared_activation
    assert model.sequence_parallel is None


@pytest.mark.parametrize("kind", [OpImplKind.CUSTOM, OpImplKind.NATIVE])
@pytest.mark.parametrize("name,precision,error", [
    ("rms_norm", MixedPrecisionPolicy.FP32, "rms_norm override requires BF16 on NPU"),
    ("mhc_post", MixedPrecisionPolicy.BF16, "explicit mhc_post override"),
    ("sli_kl_loss", MixedPrecisionPolicy.BF16, "positive indexer_kl_loss_coeff"),
])
def test_non_auto_rejects_incompatible_override(config, npu_dispatcher, kind, name, precision, error):
    overrides = {name: f"test::{name}"}
    npu_dispatcher({name: torch.mul}, overrides, policy=OpPolicy.NATIVE, kind=kind)
    engine = EngineConfig(ops=OpsConfig(policy=OpPolicy.NATIVE, overrides=overrides), mixed_precision=precision)
    with pytest.raises(ValueError, match=error):
        _build(config, engine)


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


def test_nested_initialization_and_failed_sp_restore_config(config, npu_dispatcher, monkeypatch):
    dispatcher = npu_dispatcher({"rms_norm": torch.mul})
    with pytest.raises(NotImplementedError, match="requires fused sparse attention"):
        with TurboDeepseekV41ForCausalLM.init_context(config, EngineConfig()), torch.device("meta"):
            model = TurboDeepseekV41ForCausalLM._from_config(config)
            with TurboDeepseekV41ForCausalLM.init_context(config, EngineConfig(ops=OpsConfig(policy=OpPolicy.NATIVE))):
                assert not config._npu_patch_targets
            assert json.loads(config.to_json_string())["_npu_patch_targets"] == ["rms_norm"]
            monkeypatch.setattr(dispatcher, "selected_spec", lambda name: pytest.fail(f"Rechecked {name}"))
            model.on_parallelized({"sp": {"sp_size": 1, "sp_rank": 0, "sp_group": None}})
            assert model.norm.forward.__func__ is npu._fused_rms_norm
            model.on_parallelized({"sp": {"sp_size": 2}})
    assert "_npu_patch_targets" not in config.to_dict()


@pytest.mark.parametrize("width,mult,iters,pre,post", [
    (128, 4, 20, True, True), (128, 2, 20, False, False),
    (192, 4, 20, False, False), (128, 4, 10, False, True),
])
def test_mhc_bindings(config, npu_dispatcher, width, mult, iters, pre, post):
    npu_dispatcher({"mhc_pre_sinkhorn_premix": torch.add, "mhc_post": torch.add})
    text = config.text_config
    text.hidden_size, text.hc_mult, text.hc_sinkhorn_iters = width, mult, iters
    model = _build(config)
    layer = model.layers[0]
    assert (layer._hc_pre.__func__ is npu._fused_mhc_pre) == pre
    assert (layer.hc_post.forward.__func__ is npu._fused_mhc_post) == post
    if pre:
        layer.hc_ffn_scale = torch.nn.Parameter(torch.empty(2, device="meta"))
        with pytest.raises(ValueError, match="incompatible parameter shapes in layer 0"):
            npu.apply_patches(model, model._npu_patch_targets)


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
    overrides = {"rms_norm": "torch_rms_norm"} if case == "native_norm" else {}
    if case == "no_mla":
        overrides = {op: f"test::{op}" for op in ("compressor", "lightning_indexer_v2")}
    npu_dispatcher(targets, overrides)
    model = _build(config)
    attn = model.layers[1].attn
    assert model.sequence_parallel is None
    native = modeling_deepseek_v41.DeepseekV41InnerAttentionOps.forward
    assert (attn.inner_attention_ops.forward.__func__ is native) == (case == "no_mla")
    metadata = PackedAttentionMetadata.from_boundaries(torch.tensor([0, 2], dtype=torch.int32), 2)
    _, window = attn.pre_attention_ops._window_kv(torch.zeros(1, 2, 512), metadata)
    assert (window is not None) == (case == "no_mla")
    assert (model.norm.forward.__func__ is npu._fused_rms_norm) == (case != "native_norm")
    fused_compressor = attn.compressor.forward.__func__ is attention.compress_csa2
    assert fused_compressor == (case not in ("missing", "disabled", "narrow"))
    assert (attn.indexer._select_blocks.__func__ is attention.select_indexer_blocks) == (case != "no_indexer")


@pytest.mark.parametrize("as_module", [False, True])
def test_standalone_mla_installs_window_and_inner_with_legacy_plugin(config, npu_dispatcher, as_module):
    calls = []

    def legacy(q, kv, *args, cu_seq_lens_q, cu_seq_lens_ori_kv, cu_seq_lens_cmp_kv):
        assert cu_seq_lens_q.tolist() == cu_seq_lens_ori_kv.tolist() == [0, 3]
        assert cu_seq_lens_cmp_kv is None
        calls.append(q.shape)
        return q + kv

    module = torch.nn.Module()
    module.forward = legacy
    hook = Mock(return_value=None)
    module.register_forward_hook(hook)
    npu_dispatcher({"sparse_flash_mla": module if as_module else legacy})
    text = config.text_config
    text.head_dim, text.sliding_window = 512, 128
    text.num_hidden_layers, text.compress_ratios = 1, [0]
    text.kv_source_layer_ids, text.index_source_layer_ids = [], []
    text.engram_layer_ids, text.engram_num_embeddings = [], []
    model = TurboDeepseekV41ForCausalLM._from_config(config)
    model._bind_packed_attention({"sparse_flash_mla"}, sp_group=None, sp_size=1, sp_rank=0)
    output = model(input_ids=torch.tensor([[4, 5, 6]]), cu_seq_lens_q=torch.tensor([0, 3], dtype=torch.int32))
    output.logits.sum().backward()
    assert calls == [(3, text.num_attention_heads, text.head_dim)]
    assert hook.call_count == int(as_module)
    assert model.layers[0].attn.wkv.weight.grad.isfinite().all()


def test_unpooled_compressor_gathers_projected_rows_before_trimming(config, npu_dispatcher, monkeypatch):
    text = config.text_config
    text.compress_ratios = [0, 1, 1]
    text.head_dim, text.sliding_window = 512, 128
    npu_dispatcher({"sparse_flash_mla": torch.add})
    with TurboDeepseekV41ForCausalLM.init_context(config, EngineConfig()):
        model = TurboDeepseekV41ForCausalLM._from_config(config)
    module = model.layers[1].attn.compressor
    x = torch.randn(1, 8, text.hidden_size, requires_grad=True)
    metadata = PackedAttentionMetadata.from_boundaries(torch.tensor([0, 5, 7], dtype=torch.int32), 8)
    expected = module(x, metadata)
    gathered = []

    def gather(context, projected):
        gathered.append(projected.shape)
        return torch.cat((module.norm(module.wkv(x[:, :4])), projected), dim=1)

    monkeypatch.setattr(attention.SequenceParallelContext, "gather", gather)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(
        modeling_deepseek_v41.DeepseekV41ForCausalLM, "forward",
        lambda self, input_ids, position_ids: (self.embed(input_ids).size(1), position_ids.size(1)),
    )
    ids = torch.arange(8)[None]
    sp = {"sp_size": 2, "sp_rank": 1, "sp_group": object()}
    patch = Mock(wraps=ulysses.patch_forward_for_sp_input_slicing)
    monkeypatch.setattr(ulysses, "patch_forward_for_sp_input_slicing", patch)
    ulysses.bind_model_sp_inputs(model, **sp)
    model.on_parallelized({"sp": sp})
    patch.assert_called_once()
    assert model(input_ids=ids, position_ids=ids) == (4, 4)
    actual = module(x[:, 4:], metadata)
    assert gathered == [(1, 4, text.head_dim)]
    torch.testing.assert_close(actual, expected)
    upstream = torch.randn_like(expected)
    params = (x, *module.parameters())
    torch.testing.assert_close(torch.autograd.grad(actual, params, upstream),
                               torch.autograd.grad(expected, params, upstream), atol=1e-4, rtol=1e-4)

    # Rebinding twice must not stack hooks. SP1 must release the previous group.
    model.on_parallelized({"sp": {**sp, "sp_rank": 0}})
    assert model(input_ids=ids, position_ids=ids) == (4, 4)
    model.on_parallelized({"sp": {"sp_size": 1, "sp_rank": 0, "sp_group": None}})
    assert model.sequence_parallel is None and not model._sp_hooks
    assert model(input_ids=ids, position_ids=ids) == (8, 8)
    torch.testing.assert_close(module(x, metadata), expected)
    kv, window = model.layers[1].attn.pre_attention_ops._window_kv(x, metadata)
    assert kv is x and window is None
    assert len(gathered) == 1


def test_fused_mla_reuses_indexer_projections_and_skips_unsupervised_kl(config, monkeypatch, npu_dispatcher):
    text = config.text_config
    text.head_dim, text.sliding_window, text.index_head_dim = 512, 128, 128
    text.index_topk, text.indexer_kl_loss_coeff = 512, 0.25
    text.index_source_layer_ids, text.candidate_source_layer_id = [1, 2], 1
    ids = torch.tensor([[4, 5, 6, 7]])
    slots = torch.zeros((ids.numel(), 1, 1), dtype=torch.int32)
    pool = slots.new_zeros((ids.numel(), 1, text.candidate_topk_blocks))
    reindex = Mock(return_value=slots)
    kl = Mock(side_effect=lambda q, k, w, *args, **kwargs: q.float().sum() + k.float().sum() + w.sum())
    npu_dispatcher({
        "sparse_flash_mla": lambda q, *args, **kwargs: q,
        "lightning_indexer_v2": lambda *args, **kwargs: (slots, pool),
        "sparse_lightning_indexer": reindex,
        "sli_kl_loss": kl,
    })
    with TurboDeepseekV41ForCausalLM.init_context(config, EngineConfig()):
        model = TurboDeepseekV41ForCausalLM._from_config(config)
        model.on_parallelized({"sp": {"sp_size": 1, "sp_group": None, "sp_rank": 0}})
    windows = Mock(wraps=attention.get_window_topk_idxs)
    monkeypatch.setattr(attention, "get_window_topk_idxs", windows)
    monkeypatch.setattr(modeling_deepseek_v41, "get_window_topk_idxs", windows)
    supervised = torch.ones_like(ids, dtype=torch.bool)
    model.eval()(input_ids=ids)
    model.train()(input_ids=ids, attention_mask=torch.arange(1, 5)[None], loss_mask=supervised)
    segments = torch.tensor([[1, 1, 2, 2]])
    reindex.reset_mock()
    empty = model(input_ids=ids, attention_mask=segments, loss_mask=~supervised)
    reindex.assert_called_once()
    assert reindex.call_args.args[4] is pool
    windows.assert_not_called()
    assert empty.auxiliary_loss_sum.item() == 0
    params = [p for layer in model.layers[1:] for p in layer.attn.indexer.parameters()]
    assert all(g.count_nonzero() == 0 for g in torch.autograd.grad(empty.auxiliary_loss_sum, params))

    projections = []
    for layer in model.layers[1:]:
        indexer = layer.attn.indexer
        for module in (layer.attn_norm, layer.attn.wq_a, indexer.wq_b, indexer.weights_proj):
            spy = Mock(wraps=module.forward)
            monkeypatch.setattr(module, "forward", spy)
            projections.append(spy)
    supervised[:, :3] = False
    gather = Mock(wraps=attention._select_kv_rows)
    monkeypatch.setattr(attention, "_select_kv_rows", gather)
    output = model(input_ids=ids, attention_mask=segments, loss_mask=supervised)
    assert [call.args[1].size(1) for call in gather.call_args_list] == [1, 1, 1, 1]
    probabilities = kl.call_args.args[4]
    assert probabilities.size(0) == 4 and not probabilities[:3].any() and probabilities[3].any()
    assert output["auxiliary_loss_sum"] is output.auxiliary_loss_sum
    assert output.to_tuple()[-1] is output.auxiliary_loss_sum
    assert reindex.call_count == 2
    for name in ("cu_seqlens_q", "cu_seqlens_k", "cmp_residual_k"):
        assert reindex.call_args.kwargs[name] is kl.call_args.kwargs[name]
    assert windows.call_count == 2
    for spy in projections:
        spy.assert_called_once()
    torch.testing.assert_close(output.logits, empty.logits)
    numerator = output.auxiliary_loss_sum
    total = model.on_lm_loss(torch.tensor(1.0), output, 3)
    torch.testing.assert_close(total, 1.0 + numerator / 3)
    assert output.auxiliary_loss_sum is None and "auxiliary_loss_sum" not in output
    total.backward()
    for name, param in model.named_parameters():
        assert (param.grad is not None) == (".indexer." in name), name


@pytest.mark.parametrize("field,value", [("index_topk", 4096), ("candidate_block_size", 3)])
def test_explicit_candidate_binding_rejects_incompatible_layout(config, npu_dispatcher, field, value):
    text = config.text_config
    text.candidate_source_layer_id = 1
    text.index_head_dim, text.index_topk = 128, 512
    text.candidate_block_size, text.candidate_topk_blocks = 8, 64
    setattr(text, field, value)
    npu_dispatcher(
        {"lightning_indexer_v2": torch.add, "sparse_lightning_indexer": torch.add},
        {"lightning_indexer_v2": "test::lightning_indexer_v2"},
    )
    with pytest.raises(ValueError, match=field):
        _build(config)


def test_compressor_override_conflicts_with_disable_flag(config, npu_dispatcher, monkeypatch):
    config.text_config.hidden_size, config.text_config.head_dim = 1024, 512
    npu_dispatcher({"compressor": torch.add}, {"compressor": "test::compressor"})
    monkeypatch.setenv("TORCH_TURBO_DISABLE_V41_FUSED_COMPRESSOR", "1")
    with pytest.raises(ValueError, match="compressor"):
        _build(config)


def test_incomplete_candidate_pair_falls_back_only_under_auto(config, npu_dispatcher):
    text = config.text_config
    text.index_source_layer_ids, text.candidate_source_layer_id = [1, 2], 1
    text.index_head_dim, text.index_topk = 128, 512
    text.candidate_block_size, text.candidate_topk_blocks = 8, 64
    targets = {"lightning_indexer_v2": torch.add}
    npu_dispatcher(targets)
    model = _build(config)
    for layer in model.layers[1:]:
        assert layer.attn.indexer._select_blocks.__func__ is not attention.select_indexer_blocks
    npu_dispatcher(targets, {"lightning_indexer_v2": "test::lightning_indexer_v2"})
    with pytest.raises(ValueError, match="sparse_lightning_indexer"):
        _build(config)


@pytest.mark.parametrize("kind", [OpImplKind.CUSTOM, OpImplKind.NATIVE])
@pytest.mark.parametrize("native_norm", [False, True])
def test_dispatcher_plugins_reach_model_calls(config, npu_dispatcher, kind, native_norm):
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
        assert kwargs["max_seqlens"] == (2, 2, 0)
        return q + kv

    def pool(x, wkv, wgate, boundaries, num_blocks, head_dim):
        calls.append("compressor")
        return x[:num_blocks, :head_dim]

    targets = {"rms_norm": rms, "swiglu": swiglu, "sparse_flash_mla": mla, "compressor": pool}
    overrides = {name: f"test::{name}" for name in targets}
    if native_norm:
        overrides["rms_norm"] = "torch_rms_norm"
    npu_dispatcher(targets, overrides, kind=kind)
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
    activated = model.layers[0].ffn.shared_experts._activate(hidden, hidden)
    attention = model.layers[0].attn.inner_attention_ops(
        hidden.unsqueeze(2), hidden, None, None, None, torch.zeros(1), metadata=metadata,
    )
    latent = compressor(x, metadata)
    expected = ["swiglu", "sparse_flash_mla", "compressor"]
    assert calls == (expected if native_norm else ["rms_norm", *expected, "rms_norm"])
    assert latent.dtype == hidden.dtype == attention.dtype == torch.bfloat16
    assert activated.dtype == torch.float32
    (activated.sum() + attention.sum() + latent.sum()).backward()
    assert x.grad.isfinite().all() and x.grad.count_nonzero()
    assert norm.weight.grad is not None and compressor.norm.weight.grad is not None


@pytest.mark.parametrize("limit", [0.0, 10.0])
@pytest.mark.parametrize("kind", [OpImplKind.CUSTOM, OpImplKind.NATIVE])
@pytest.mark.parametrize("overrides,routed,shared", [
    ({}, True, True),
    ({"swiglu": "test::swiglu"}, True, True),
    ({"swiglu": "torch_swiglu"}, False, False),
    ({"gated_activation": "torch_gated_activation"}, False, True),
    ({"gated_activation": "torch_gated_activation", "swiglu": "test::swiglu"}, False, True),
])
def test_routed_activation_uses_fp32_and_skips_empty_kernel(
    config, monkeypatch, npu_dispatcher, planned_moe, limit, kind, overrides, routed, shared,
):
    calls = []

    def swiglu(x):
        calls.append((x.shape[0], x.dtype))
        gate, up = x.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate) * up

    dispatcher = npu_dispatcher({"swiglu": swiglu}, overrides, kind=kind)
    gated = Mock(wraps=dispatcher.gated_activation)
    monkeypatch.setattr(dispatcher, "gated_activation", gated)
    config.text_config.swiglu_limit = limit
    with TurboDeepseekV41ForCausalLM.init_context(config, EngineConfig()), torch.device("meta"):
        model = TurboDeepseekV41ForCausalLM._from_config(config)
        layer = model.layers[0]
        layer.ffn = planned_moe(layer.ffn)
        model.on_parallelized({"sp": {"sp_size": 1, "sp_group": None, "sp_rank": 0}})
    expert = layer.ffn.shared_experts
    x = torch.tensor([[-15, 15, 3, -2, 15, -15, 1, -1]], dtype=torch.bfloat16, requires_grad=True)
    gate, up = x.chunk(2, dim=-1)
    result = expert._activate(gate, up)
    expected = modeling_deepseek_v41.DeepseekV41Expert._activate(expert, gate, up)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(result.sum(), x), torch.autograd.grad(expected.sum(), x))
    assert calls == ([(1, torch.float32)] if shared else [])
    calls.clear()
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
    assert calls == ([(2, torch.float32)] if routed else [])
    assert [call.args[0].dtype for call in gated.call_args_list] == [torch.float32] * 2
    assert all("impl" not in call.kwargs for call in gated.call_args_list)
