"""CANN sparse Lightning Indexer KL metadata and summed loss with vendor gradients."""

from __future__ import annotations

import torch

from torchturbo.runtime import TurboDevice

from ...base import OpImpl, OpImplKind
from ...registry import register_op

# Cap the int64 permutation at 8 MiB for packed [T, 1, topk] selections.
_SORT_ELEMENTS = 1 << 20


def _compact_slots(selected: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Move invalid slots to the tail without changing valid index and target pairs."""
    topk = selected.size(-1)
    chunk_rows = max(1, _SORT_ELEMENTS // max(1, topk))
    slots = torch.arange(topk, device=selected.device, dtype=torch.float32)
    invalid_slots = slots + topk
    indices = selected.new_empty(selected.shape)
    probabilities = target.new_empty(target.shape, dtype=torch.float32)
    for start in range(0, selected.size(0), chunk_rows):
        rows = slice(start, start + chunk_rows)
        order = torch.where(selected[rows] < 0, invalid_slots, slots).argsort(dim=-1)
        torch.gather(selected[rows], -1, order, out=indices[rows])
        torch.gather(target[rows].float(), -1, order, out=probabilities[rows])
        del order
    return indices, probabilities


class _IndexerKLSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, weights, selected, target, metadata, options):
        import cann_ops_transformer as kernels

        indices, target = _compact_slots(selected, target)
        dq, dk, dw, distribution = kernels.sparse_lightning_indexer_kl_loss_grad(
            query.contiguous(), key.contiguous(), weights.contiguous(),
            indices, target, metadata=metadata, **options,
        )
        ctx.save_for_backward(dq, dk, dw)
        predicted = torch.where(target > 0, distribution.float(), 1.0).clamp_min(1e-30)
        # CANN differentiates Z * KL(target / Z || predicted), with Z per query.
        mass = target.sum(dim=-1)
        terms = (torch.xlogy(target, target) - target * predicted.log()).sum(dim=-1)
        return (terms - torch.xlogy(mass, mass)).sum()

    @staticmethod
    def backward(ctx, grad_output):
        dq, dk, dw = ctx.saved_tensors
        return dq * grad_output, dk * grad_output, dw * grad_output, None, None, None, None


@register_op(
    op_name="sli_kl_loss",
    impl_name="npu_sli_kl_loss",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class NpuSliKlLoss(OpImpl):
    def available(self) -> bool:
        try:
            import cann_ops_transformer as kernels

            return callable(kernels.sparse_lightning_indexer_kl_loss_grad) and callable(
                kernels.sparse_lightning_indexer_kl_loss_grad_metadata
            )
        except (ImportError, AttributeError, OSError, RuntimeError):
            return False

    def __call__(
        self, query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor,
        selected: torch.Tensor, target: torch.Tensor, *,
        cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor,
        cmp_residual_k: torch.Tensor | None, cmp_ratio: int,
        max_seqlen_q: int, max_seqlen_k: int,
    ) -> torch.Tensor:
        """Sum mass-weighted KL over packed queries using the same mask for both kernels."""
        import cann_ops_transformer as kernels

        options = {
            "cu_seqlens_q": cu_seqlens_q, "cu_seqlens_k": cu_seqlens_k,
            "cmp_residual_k": cmp_residual_k, "layout_q": "TND", "layout_k": "TND",
            "mask_mode": 3, "cmp_ratio": cmp_ratio,
        }
        metadata = kernels.sparse_lightning_indexer_kl_loss_grad_metadata(
            query.size(1), key.size(1), query.size(-1), batch_size=cu_seqlens_q.numel() - 1,
            max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k, topk=selected.size(-1), **options,
        )
        return _IndexerKLSum.apply(query, key, weights, selected, target.detach(), metadata, options)
