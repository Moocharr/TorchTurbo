"""Gated activation for packed expert projections on Ascend."""

from collections.abc import Callable

import torch

from torchturbo.runtime import TurboDevice

from ...base import OpImplKind
from ...moe import can_use_packed_swiglu, packed_swiglu
from ...registry import register_op
from ..native.gated_activation import _torch_gated_activation
from .swiglu import NpuFusedSwiGLU


@register_op(
    op_name="gated_activation",
    impl_name="npu_gated_activation",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class NpuGatedActivation(NpuFusedSwiGLU):
    def __call__(
        self,
        x: torch.Tensor,
        *,
        activation_func: Callable[[torch.Tensor], torch.Tensor],
        limit: float = 0.0,
        clamp_gate_after_activation: bool = False,
    ) -> torch.Tensor:
        if can_use_packed_swiglu(x, activation_func, limit, clamp_gate_after_activation):
            return packed_swiglu(x, limit, super().__call__)
        return _torch_gated_activation(
            x, activation_func=activation_func, limit=limit,
            clamp_gate_after_activation=clamp_gate_after_activation,
        )
