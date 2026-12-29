"""Prepare global DeepSeek V4.1 SFT inputs before sequence parallel slicing."""

from typing import Any

import torch

from ...utils.flash_attn_utils import validate_packed_row
from .packed_metadata import PackedAttentionMetadata


def prepare_packed_inputs(inputs: dict[str, Any], *, sp_size: int = 1) -> dict[str, Any]:
    """Normalize sample boundaries and reset positions for each packed sample."""
    prepared = dict(inputs)
    input_ids = prepared["input_ids"]
    cu_q = validate_packed_row(prepared).to(input_ids.device)
    width = input_ids.shape[-1]
    # Cache the physical row used by forward. The backend pads the input fields later.
    padding = -width % sp_size
    metadata = PackedAttentionMetadata.from_boundaries(cu_q, width + padding).local_queries(width)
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
