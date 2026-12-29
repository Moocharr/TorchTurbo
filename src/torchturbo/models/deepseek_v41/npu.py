"""Optional Ascend training kernels scoped to DeepSeek V4.1."""

from __future__ import annotations

import os
from types import MethodType
from typing import TYPE_CHECKING

import torch

from ...engine.config import EngineConfig, MixedPrecisionPolicy
from ...logging import get_logger
from ...ops import OpImplKind, OpPolicy, get_ops, ops
from ...ops.moe import packed_swiglu
from ...runtime import TurboDevice, get_device_runtime
from .configuration_deepseek_v41 import DeepseekV41TextConfig
from .modeling_deepseek_v41 import (
    DeepseekV41DecoderLayer,
    DeepseekV41Expert,
    DeepseekV41RMSNorm,
    HcPost,
)

if TYPE_CHECKING:
    from .model import TurboDeepseekV41ForCausalLM

logger = get_logger(__name__)


def _patch_support(text: DeepseekV41TextConfig) -> dict[str, bool]:
    """Describe model-side constraints, independent of the installed providers."""
    mhc = text.hc_mult == 4 and text.hidden_size % 128 == 0
    disabled = os.environ.get("TORCH_TURBO_DISABLE_V41_FUSED_COMPRESSOR", "").lower() in ("1", "true", "yes")
    has_indexer = bool(text.index_source_layer_ids)
    return {
        "rms_norm": True,
        "swiglu": True,
        "mhc_post": mhc,
        "mhc_pre_sinkhorn_premix": mhc and text.hc_sinkhorn_iters == 20,
        "compressor": (
            not disabled and text.head_dim == 512 and 1024 <= text.hidden_size <= 10240 and text.hidden_size % 512 == 0
            and any(ratio == 2 and i in text.kv_source_layer_ids for i, ratio in enumerate(text.compress_ratios))
        ),
        "sparse_flash_mla": True,
        "lightning_indexer_v2": has_indexer,
        "sparse_lightning_indexer": has_indexer and text.candidate_source_layer_id >= 0,
        "sli_kl_loss": bool(text.indexer_kl_loss_coeff),
    }


def check_fusion_policy(
    text: DeepseekV41TextConfig, engine_config: EngineConfig, sp_size: int,
) -> frozenset[str]:
    """Validate the dispatcher's bindings at startup and retain only the patch targets."""
    supported = (
        engine_config.mixed_precision is MixedPrecisionPolicy.BF16
        and get_device_runtime().turbo_device is TurboDevice.NPU
    )
    auto = supported and engine_config.ops.policy is OpPolicy.AUTO
    if not text.indexer_kl_loss_coeff and "sli_kl_loss" in engine_config.ops.overrides:
        raise ValueError("Explicit Indexer KL overrides require a positive indexer_kl_loss_coeff.")
    if text.indexer_kl_loss_coeff and not auto:
        raise ValueError("Indexer KL requires the fused sparse attention and Lightning Indexer path.")
    if sp_size != 1 and not auto:
        raise NotImplementedError("DeepSeek V4.1 Native training requires SP=1.")

    support = _patch_support(text)
    requested = support.keys() if auto else support.keys() & engine_config.ops.overrides.keys()
    if not requested:
        return frozenset()

    dispatcher = get_ops()
    overrides = dispatcher.overrides.keys()
    bindings = {}
    for name in requested:
        spec = dispatcher.selected_spec(name)
        # Built-in native RMSNorm rounds before scaling. Preserve the model's FP32 scale.
        if spec is None or (spec.kind is OpImplKind.NATIVE and dispatcher.selected_plugin(name) is None):
            continue
        if not supported:
            raise ValueError(f"DeepSeek V4.1 {name} override requires BF16 on NPU.")
        if support[name]:
            bindings[name] = spec.impl_name
        elif name in overrides:
            raise ValueError(f"DeepSeek V4.1 cannot use the explicit {name} override with this configuration.")

    if "sparse_flash_mla" in bindings:
        try:
            check_mla_config(text)
        except ValueError as exc:
            if "sparse_flash_mla" in overrides or text.indexer_kl_loss_coeff:
                raise
            del bindings["sparse_flash_mla"]
            logger.info_rank0("DeepSeek V4.1 using native attention: %s", exc)

    # Candidate source and consumer share a packed pool and must switch together.
    required = {"lightning_indexer_v2"}
    if text.candidate_source_layer_id >= 0:
        required.add("sparse_lightning_indexer")
    if text.index_source_layer_ids and (auto or required & bindings.keys()):
        try:
            check_indexer_kernels(text)
            if missing := required - bindings.keys():
                raise ValueError(f"Missing fused Indexer providers: {sorted(missing)}")
        except ValueError as exc:
            if text.indexer_kl_loss_coeff or required & overrides:
                raise
            for name in required:
                bindings.pop(name, None)
            logger.warning_rank0("Native Indexer may use substantial memory for long sequences: %s", exc)

    if text.indexer_kl_loss_coeff:
        if "sparse_flash_mla" not in bindings or "lightning_indexer_v2" not in bindings:
            raise ValueError("Indexer KL requires the fused sparse attention and Lightning Indexer path.")
        check_indexer_kl_config(text)
        if "sli_kl_loss" not in bindings:
            raise RuntimeError("Indexer KL requires a provider for op='sli_kl_loss'.")
    logger.info_rank0("DeepSeek V4.1 active NPU bindings: %s", bindings)
    return frozenset(bindings)


def apply_patches(model: TurboDeepseekV41ForCausalLM, selected: frozenset[str]) -> None:
    """Install layer and expert kernels outside the packed attention adapter."""
    for module in model.modules():
        if "rms_norm" in selected and isinstance(module, DeepseekV41RMSNorm):
            module.forward = MethodType(_fused_rms_norm, module)
        if "mhc_pre_sinkhorn_premix" in selected and isinstance(module, DeepseekV41DecoderLayer):
            _check_mhc_parameters(module, model.config.text_config.hidden_size)
            module._hc_pre = MethodType(_fused_mhc_pre, module)
        if "mhc_post" in selected and isinstance(module, HcPost):
            module.forward = MethodType(_fused_mhc_post, module)
        if "swiglu" in selected and isinstance(module, DeepseekV41Expert):
            module._activate = MethodType(_fused_shared_activation, module)


def _check_mhc_parameters(layer: DeepseekV41DecoderLayer, hidden_size: int) -> None:
    n = layer.hc_mult
    mixes = (2 + n) * n
    for fn, scale, base in (
        (layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base),
        (layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base),
    ):
        if fn.shape != (mixes, n * hidden_size) or scale.shape != (3,) or base.shape != (mixes,):
            raise ValueError(f"Fused mHC received incompatible parameter shapes in layer {layer.layer_idx}.")


def _check_mhc_dtype(x: torch.Tensor) -> None:
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("Fused mHC residual streams must use BF16 or FP16.")


def _fused_mhc_pre(self, x, fn, scale, base, premix):
    _check_mhc_dtype(x)
    b, s, n, _ = x.shape
    if premix.shape != (b, s, n) or premix.dtype != torch.float32:
        raise ValueError("Fused mHC requires an FP32 delayed mix with shape [B,S,N].")
    hin, post, residual, pre = ops.mhc_pre_sinkhorn_premix(
        x.contiguous(), fn.float().contiguous(), scale.float().contiguous(),
        base.float().contiguous(), premix.contiguous(), self.hc.hc_split_sinkhorn.hc_eps, self.hc.norm_eps,
    )
    return hin, post, residual.reshape(b, s, n, n), pre


def _fused_mhc_post(self, x, residual, post, comb):
    _check_mhc_dtype(residual)
    b, s, n, d = residual.shape
    if x.shape != (b, s, d) or x.dtype != residual.dtype:
        raise ValueError("Fused mHC post requires matching [B,S,D] sublayer streams.")
    if post.shape != (b, s, n) or comb.shape != (b, s, n, n):
        raise ValueError("Fused mHC post received incompatible mixing coefficient shapes.")
    if post.dtype != torch.float32 or comb.dtype != torch.float32:
        raise ValueError("Fused mHC post requires FP32 mixing coefficients.")
    return ops.mhc_post(residual.contiguous(), comb.contiguous(), x.contiguous(), post.contiguous())


def _fused_rms_norm(self, x):
    return ops.rms_norm(x, self.weight.float(), self.variance_epsilon)


def _fused_shared_activation(self, gate, up):
    projections = torch.cat((gate, up), dim=-1).float()
    return packed_swiglu(projections, max(0.0, self.swiglu_limit), ops.swiglu)


# Packed sparse MLA

def check_mla_config(config: DeepseekV41TextConfig) -> None:
    """Validate the supported DeepSeek V4.1 fused MLA configurations."""
    if config.head_dim != 512 or config.sliding_window != 128:
        raise ValueError("Fused MLA requires head_dim=512 and sliding_window=128.")
    if config.num_attention_heads not in (1, 2, 4, 8, 16, 32, 64, 128):
        raise ValueError("Fused MLA received an unsupported query head count.")
    if set(config.compress_ratios) - {0, 1, 2, 4} or config.index_topk > 8192:
        raise ValueError("Fused MLA requires ratios 0, 1, 2, or 4 and top-k at most 8192.")


# Lightning Indexer

def check_indexer_kernels(config: DeepseekV41TextConfig) -> None:
    if config.index_head_dim != 128:
        raise ValueError(f"Fused Indexer requires index_head_dim=128, got {config.index_head_dim}.")
    if config.candidate_source_layer_id >= 0:
        blocks = config.candidate_topk_blocks
        if not 0 < blocks <= 2048 or blocks % 64:
            raise ValueError("Fused Indexer candidate_topk_blocks must be a multiple of 64 in [64, 2048].")
        if config.index_topk > 2048:
            raise ValueError("Fused Indexer candidate mode requires index_topk <= 2048.")
        if config.candidate_block_size not in (2, 4, 8, 16, 32, 64):
            raise ValueError("Fused Indexer candidate_block_size must be a power of two in [2, 64].")


def check_indexer_kl_config(config: DeepseekV41TextConfig) -> None:
    if config.index_head_dim != 128 or config.index_topk not in (512, 1024, 2048, 4096, 8192):
        raise ValueError("Fused Indexer KL requires index_head_dim=128 and top-k in {512,1024,2048,4096,8192}.")
