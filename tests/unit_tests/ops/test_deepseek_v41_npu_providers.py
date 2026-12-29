"""Exercise NPU provider discovery and the model call sites with CPU tensors."""

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from torchturbo.ops import OpDispatcher, ops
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
