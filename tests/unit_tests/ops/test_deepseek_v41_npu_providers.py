"""Exercise NPU provider discovery and the model call sites with CPU tensors."""

import importlib
import math
import sys
from dataclasses import replace
from types import MethodType, ModuleType, SimpleNamespace

import pytest
import torch

from torchturbo.models.deepseek_v41 import attention, npu
from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41RMSNorm
from torchturbo.models.deepseek_v41.packed_metadata import PackedAttentionMetadata
from torchturbo.ops import OpDispatcher, OpPolicy, ops
from torchturbo.ops.registry import registry
from torchturbo.runtime.npu import NpuRuntime


@pytest.fixture
def vendor(monkeypatch):
    module = ModuleType("cann_ops_transformer")
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", module)
    return module


def _dispatch(monkeypatch, *names):
    dispatcher = OpDispatcher(device_runtime=NpuRuntime(), registry=registry)
    monkeypatch.setattr(importlib.import_module("torchturbo.ops.ops"), "_OPS", dispatcher)
    for name in names:
        assert dispatcher.get_impl(name).op_spec().impl_name == f"npu_{name}"
    return dispatcher


@pytest.mark.parametrize("symbols", [{}, {"npu_rms_norm": None, "npu_swiglu": None}])
def test_unavailable_torch_npu_functions_use_native_only_under_auto(monkeypatch, symbols):
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(**symbols))
    dispatcher = _dispatch(monkeypatch)
    for op, impl in (
        ("rms_norm", "npu_rms_norm"),
        ("grouped_rms_norm", "npu_grouped_rms_norm"),
        ("swiglu", "npu_fused_swiglu"),
    ):
        assert dispatcher.get_impl(op).op_spec().impl_name == f"torch_{op}"
        with pytest.raises(RuntimeError, match="Invalid override"):
            OpDispatcher(device_runtime=NpuRuntime(), registry=registry, overrides={op: impl})


def test_mhc_forward_and_backward(vendor, monkeypatch):
    def pre(x, phi, alpha, bias, premix, *options):
        assert options == (4, 20, 1e-6, 1e-5, True)
        return x.clone(), phi.clone(), alpha.clone(), premix.clone(), x, phi, alpha, bias

    def pre_grad(dh, dp, dr, *saved):
        assert saved[-1] == 1e-6
        return dh, dp, dr, dr, saved[-2]

    vendor.mhc_pre_sinkhorn_premix = pre
    vendor.mhc_pre_sinkhorn_premix_backward = pre_grad
    monkeypatch.setattr(torch.ops, "cann_ops_transformer", SimpleNamespace(
        mhc_post=lambda *args: sum(args),
        mhc_post_backward=lambda dy, *args: tuple(dy * i for i in range(1, 5)),
    ))
    _dispatch(monkeypatch, "mhc_pre_sinkhorn_premix", "mhc_post")
    inputs = [torch.tensor(float(i), requires_grad=True) for i in range(5)]
    outputs = ops.mhc_pre_sinkhorn_premix(*inputs, 1e-6, 1e-5)
    loss = ops.mhc_post(*outputs)
    assert loss.item() == 7
    assert [g.item() for g in torch.autograd.grad(loss, inputs)] == [1, 2, 3, 3, 4]


def test_v1_does_not_enable_v2(vendor, monkeypatch):
    vendor.ops = SimpleNamespace(lightning_indexer=lambda *args: None)
    vendor.lightning_indexer_v2 = vendor.ops
    dispatcher = _dispatch(monkeypatch, "lightning_indexer")
    with pytest.raises(RuntimeError, match="npu_lightning_indexer_v2"):
        dispatcher.get_impl("lightning_indexer_v2")


def test_v2_requires_both_candidate_keywords(vendor, monkeypatch):
    def incomplete(q, k, w, topk, *, candidate_topk_blocks=None):
        pytest.fail("An incompatible wrapper must not run.")

    vendor.lightning_indexer_v2 = SimpleNamespace(lightning_indexer=incomplete)
    with pytest.raises(RuntimeError, match="npu_lightning_indexer_v2"):
        _dispatch(monkeypatch).get_impl("lightning_indexer_v2")


@pytest.mark.parametrize("wrapped", [False, True])
def test_indexer_source_consumer_and_plain_packed_offsets(vendor, monkeypatch, wrapped):
    indices = torch.zeros(4, 1, 1, dtype=torch.int32)
    pool = torch.arange(8).view(2, 4).T

    def check_layout(kwargs):
        assert kwargs["cu_seqlens_q"].tolist() == [0, 2, 4]
        assert kwargs["cu_seqlens_k"].tolist() == [0, 1, 2]
        assert kwargs["cmp_residual_k"].tolist() == [0, 0] and kwargs["cmp_ratio"] == 2
        assert kwargs["layout_q"] == kwargs["layout_k"] == "TND"
        assert kwargs["mask_mode"] == 3 and kwargs["max_seqlen_q"] == -1

    def indexer(q, k, w, topk, *, candidate_topk_blocks=None, **kwargs):
        assert q.dtype == k.dtype == torch.bfloat16 and w.dtype == torch.float32
        assert [t.data_ptr() for t in (q, w, k)] == [t.data_ptr() for t in inputs[1:]]
        check_layout(kwargs)
        if candidate_topk_blocks is None:
            assert kwargs["return_value"] == 0
            return indices, None
        assert candidate_topk_blocks == 64 and kwargs["candidate_block_size"] == 8
        return indices, None, pool, None

    def sparse(q, k, w, topk, candidates, **kwargs):
        check_layout(kwargs)
        assert candidates.is_contiguous() and torch.equal(candidates, pool)
        assert kwargs["candidate_block_size"] == 8
        return indices, None

    def forwarding_wrapper(*args, **kwargs):
        return indexer(*args, **kwargs)

    vendor.lightning_indexer_v2 = SimpleNamespace(lightning_indexer=forwarding_wrapper if wrapped else indexer)
    vendor.sparse_lightning_indexer = sparse
    _dispatch(monkeypatch, "lightning_indexer_v2", "sparse_lightning_indexer")
    native = OpDispatcher(device_runtime=NpuRuntime(), registry=registry, default_policy=OpPolicy.NATIVE)
    with pytest.raises(RuntimeError, match="policy=native"):
        native.get_impl("lightning_indexer_v2")
    index = SimpleNamespace(
        compress_ratio=2, index_topk=1,
        candidate_source_ratio=2, candidate_topk_blocks=64, candidate_block_size=8, is_candidate_source=True,
    )
    inputs = (index, torch.ones(1, 4, 1, 2, dtype=torch.bfloat16), torch.ones(1, 4, 1),
              torch.ones(1, 2, 2, dtype=torch.bfloat16))
    metadata = PackedAttentionMetadata.from_boundaries(torch.tensor([0, 2, 4], dtype=torch.int32), 4)
    picks, candidates = attention.select_indexer_blocks(*inputs, None, metadata)
    assert picks.dtype == torch.int32
    assert picks.flatten().tolist() == [-1, 0, -1, 1]
    assert torch.equal(candidates, pool)
    index.is_candidate_source = False
    for source in (candidates, None):
        selected, unused = attention.select_indexer_blocks(*inputs, source, metadata)
        assert torch.equal(selected, picks) and unused is None


def test_sharded_indexer_uses_local_queries_and_visible_key_prefixes(monkeypatch):
    def score(q, k, w, topk, **kwargs):
        assert q.flatten().tolist() == w.flatten().tolist() == [4, 6, 7]
        assert k.flatten().tolist() == [0, 1, 2]
        assert kwargs["cu_seqlens_q"].tolist() == [0, 1, 3]
        assert kwargs["cu_seqlens_k"].tolist() == [0, 2, 3]
        assert kwargs["cmp_residual_k"].tolist() == [1, 0]
        return torch.tensor([[[1]], [[0]], [[0]]], dtype=torch.int32), None

    monkeypatch.setattr(attention, "ops", SimpleNamespace(lightning_indexer_v2=score))
    index = SimpleNamespace(
        compress_ratio=2, index_topk=1,
        candidate_block_size=8, is_candidate_source=False,
    )
    metadata = PackedAttentionMetadata.from_boundaries(torch.tensor([0, 5, 6, 11], dtype=torch.int32), 12)
    metadata = replace(metadata, query_start=4)
    q, k = torch.arange(4, 8).view(1, 4, 1, 1), torch.arange(4).view(1, 4, 1)
    picks, _ = attention.select_indexer_blocks(index, q, q.squeeze(-1), k, None, metadata)
    assert picks.dtype == torch.int32
    assert picks.flatten().tolist() == [1, -1, -1, 2]


@pytest.mark.parametrize("precomputed", [False, True])
def test_sparse_mla_provider_makes_backward_input_contiguous(vendor, monkeypatch, precomputed):
    lengths = []

    def metadata(*args, **kwargs):
        lengths.append((kwargs["max_seqlen_q"], kwargs["max_seqlen_ori_kv"], kwargs["max_seqlen_cmp_kv"]))

    def backward(q, grad, *args, ori_kv, **kwargs):
        assert grad.is_contiguous()
        return grad, torch.zeros_like(ori_kv), None, None, None, None

    vendor.sparse_flash_mla_metadata = vendor.sparse_flash_mla_grad_metadata = metadata
    vendor.sparse_flash_mla = lambda q, **kw: (q.clone(), q.new_zeros(q.shape[:2]))
    vendor.sparse_flash_mla_grad = backward
    dispatcher = _dispatch(monkeypatch, "sparse_flash_mla")
    q = torch.randn(3, 2, 8, requires_grad=True)
    cu = torch.tensor([0, 1, 3], dtype=torch.int32)
    if precomputed:
        provider = importlib.import_module("torchturbo.ops.providers.npu.sparse_flash_mla")
        monkeypatch.setattr(provider, "_max_seqlens", lambda *args: pytest.fail("unexpected length readback"))
    output = dispatcher.sparse_flash_mla(
        q, q[:, :1], None, None, None, torch.zeros(2), 1.0, 1, 127, 0,
        cu_seq_lens_q=cu, cu_seq_lens_ori_kv=cu, max_seqlens=(2, 2, 0) if precomputed else None,
    )
    grad = torch.randn(2, 3, 8).transpose(0, 1)
    torch.testing.assert_close(torch.autograd.grad(output, q, grad)[0], grad)
    assert lengths == [(2, 2, 0)] * 2


def test_compressor_packed_pages_casts_and_norm(vendor, monkeypatch):
    def compressor(x, wkv, wgate, state, ape, ratio, **kwargs):
        assert x.shape == (5, 1024)
        assert x.dtype == wkv.dtype == wgate.dtype == torch.bfloat16
        assert state.dtype == ape.dtype == torch.float32 and ratio == 2
        assert kwargs["state_block_table"].tolist() == [[1], [0]]
        assert kwargs["cu_seqlens"].tolist() == [0, 3, 5]
        assert kwargs["coff"] == kwargs["cache_mode"] == 1
        return x @ (wkv + wgate).T

    def norm(x, gamma, eps):
        assert x.shape == (2, 2) and gamma.dtype == torch.float32 and eps == 1e-6
        return (x * gamma.to(x.dtype), None)

    vendor.compressor = compressor
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_rms_norm=norm))
    monkeypatch.delenv("TORCH_TURBO_DISABLE_V41_FUSED_COMPRESSOR", raising=False)
    dispatcher = _dispatch(monkeypatch, "rms_norm")
    model = SimpleNamespace(
        compress_ratio=2, head_dim=2, wkv=torch.nn.Linear(1024, 2), wgate=torch.nn.Linear(1024, 2),
        norm=DeepseekV41RMSNorm(2, eps=1e-6),
    )
    model.norm.forward = MethodType(npu._fused_rms_norm, model.norm)
    x = torch.ones(1, 6, 1024, dtype=torch.bfloat16, requires_grad=True)
    assert dispatcher.get_impl("compressor").op_spec().impl_name == "cann_compressor"
    metadata = PackedAttentionMetadata.from_boundaries(torch.tensor([0, 3, 5], dtype=torch.int32), 6)
    result = attention.compress_csa2(model, x, metadata)
    assert result.shape == (1, 2, 2) and result.dtype == torch.bfloat16
    result.sum().backward()
    assert x.grad[:, 5].count_nonzero() == 0
    for weight in (model.wkv.weight, model.wgate.weight, model.norm.weight):
        assert weight.grad.dtype == torch.float32


def test_kl_paired_slots_sum_and_upstream_gradient(vendor, monkeypatch):
    from torchturbo.ops.providers.npu import sparse_lightning_indexer_kl_loss_grad as kl

    monkeypatch.setattr(kl, "_SORT_ELEMENTS", 6)  # Two rows and a partial final chunk.
    metadata = torch.tensor([42])

    def make_metadata(*dims, **kwargs):
        assert dims == (2, 1, 4)
        assert kwargs["batch_size"] == 1 and kwargs["topk"] == 3
        assert kwargs["layout_q"] == kwargs["layout_k"] == "TND"
        assert kwargs["mask_mode"] == 3 and kwargs["cmp_ratio"] == 1
        assert kwargs["max_seqlen_q"] == kwargs["max_seqlen_k"] == 3
        return metadata

    def grad(q, k, w, indices, target, **kwargs):
        assert kwargs["metadata"] is metadata and kwargs["cmp_ratio"] == 1
        assert indices.tolist() == [[[0, -1, -1]], [[1, 0, -1]], [[2, 1, -1]]]
        assert target.tolist() == [[[0, 0, 0]], [[0.375, 0.125, 0]], [[0.125, 0.125, 0]]]
        prob = torch.tensor([[[1, math.nan, math.nan]], [[0.5, 0.5, math.nan]], [[0.5, 0.5, math.nan]]])
        return q, k * 2, w * 3, prob

    vendor.sparse_lightning_indexer_kl_loss_grad_metadata = make_metadata
    vendor.sparse_lightning_indexer_kl_loss_grad = grad
    _dispatch(monkeypatch, "sli_kl_loss")
    inputs = [torch.ones(shape, requires_grad=True) for shape in ((3, 2, 4), (3, 1, 4), (3, 2))]
    # One ignored row, one half-mass row, and one exact match after normalization.
    target = torch.tensor([[[0, 0, 0]], [[0, 0.375, 0.125]], [[0.125, 0, 0.125]]], requires_grad=True)
    packed = PackedAttentionMetadata.from_boundaries(torch.tensor([0, 3], dtype=torch.int32), 3)
    slots = torch.tensor([[[0, -1, -1], [-1, 1, 0], [2, -1, 1]]])
    q, k, w = inputs
    loss = attention.packed_indexer_kl_sum(
        q[None], k.transpose(0, 1), w[None], slots, target.transpose(0, 1),
        packed, ratio=1,
    )
    assert loss.item() == pytest.approx(0.5 * (0.75 * math.log(1.5) + 0.25 * math.log(0.5)))
    (loss * 0.25).backward()
    assert target.grad is None
    for i, tensor in enumerate(inputs, 1):
        torch.testing.assert_close(tensor.grad, tensor.detach() * (i * 0.25), rtol=0, atol=0)
