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
