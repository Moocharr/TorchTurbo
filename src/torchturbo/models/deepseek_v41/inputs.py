"""Prepare global DeepSeek V4.1 SFT inputs for packed training."""

from typing import Any

import torch

from ...utils.flash_attn_utils import validate_packed_row
from .packed_metadata import PackedAttentionMetadata


def prepare_packed_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    """Normalize sample boundaries and reset positions for each packed sample."""
    prepared = dict(inputs)
    input_ids = prepared["input_ids"]
    cu_q = validate_packed_row(prepared).to(input_ids.device)
    width = input_ids.shape[-1]
    metadata = PackedAttentionMetadata.from_boundaries(cu_q, width)
    prepared["cu_seq_lens_q"] = prepared["cu_seq_lens_k"] = cu_q
    segments = metadata.segment_ids
    positions = metadata.position_ids
    provided = prepared.get("position_ids")
    if provided is None:
        prepared["position_ids"] = positions
    elif (
        provided.shape != segments.shape
        or provided.device != input_ids.device
        or not torch.equal(provided.masked_fill(segments == 0, 0), positions)
    ):
        raise ValueError("Packed text position IDs must restart at each sample boundary.")
    return prepared
