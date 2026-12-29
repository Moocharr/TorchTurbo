"""TorchTurbo integration for DeepSeek V4.1 text SFT."""

from __future__ import annotations

import re
from collections import OrderedDict
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from dataclasses import replace
from functools import partial, wraps
from types import MethodType
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.utils.hooks import RemovableHandle
from transformers import AutoModelForCausalLM

from ...engine.backends.fsdp2.config import CPUOffloadMode
from ...engine.checkpoint.distributed import collective_check, rank_zero_call
from ...engine.config import EngineConfig
from ...engine.metrics.flops import BaseModelFlops
from ...logging import get_logger
from ...parallel import FSDPParallelPlan
from ...runtime import TurboDevice, get_device_runtime
from ..base import TurboModel
from ..modules.attention.ulysses import bind_model_sp_inputs
from ..modules.cpu_resident import CPUResidentParameter, NodeSharedCPUResidentParameter
from ..modules.moe.moe_utils import MoEAuxLossAutoScaler
from ..registry import register_model
from ..weight_converter import BaseWeightConverter
from . import attention
from .attention import SequenceParallelContext, indexer_attention_loss
from .configuration_deepseek_v41 import DeepseekV41Config, DeepseekV41TextConfig
from .engram import prefetch_host_engram
from .inputs import prepare_packed_inputs
from .modeling_deepseek_v41 import DeepseekV41ForCausalLM
from .packed_metadata import prepare_metadata
from .parallel_plan import get_parallel_plan

if TYPE_CHECKING:
    from ...engine import TorchTurboEngine
    from ..modules.attention.ulysses import SequenceParallelInputSlicingSpec


logger = get_logger(__name__)


def bind_indexer_step_tokens(engine: TorchTurboEngine) -> None:
    """Forward the trainer's step token count only on this engine's V4.1 SFT calls."""
    backend = engine.backend
    compute_loss = backend.compute_loss
    if getattr(compute_loss, "_v41_step_tokens", False):
        return

    @wraps(compute_loss)
    def with_step_tokens(model, inputs, return_outputs=False, **kwargs):
        tokens = kwargs.get("num_items_in_batch")
        if (
            tokens is not None and isinstance(model, TurboDeepseekV41ForCausalLM)
            and model.training and model.config.text_config.indexer_kl_loss_coeff
        ):
            # HF counts each batch once per SP replica. Megatron clamps the global
            # denominator to one even for a step with no supervised labels.
            sp = model.sequence_parallel.size if model.sequence_parallel is not None else 1
            tokens = tokens.clamp_min(sp) if torch.is_tensor(tokens) else max(tokens, sp)
            kwargs["num_items_in_batch"] = tokens
            inputs = {**inputs, "indexer_step_tokens": tokens // sp}
        return compute_loss(model, inputs, return_outputs, **kwargs)

    with_step_tokens._v41_step_tokens = True
    backend.compute_loss = with_step_tokens


def _validate_sft_config(text: DeepseekV41TextConfig, engine_config: EngineConfig) -> None:
    # TODO: Support MTP/DSpark training, resume and HF export together.
    # Until then, load the backbone only and omit draft weights and ratios.
    if engine_config.mtp.enabled:
        raise NotImplementedError("DeepSeek V4.1 Native training supports the text backbone only.")
    layers = text.num_hidden_layers
    drafts = text.num_nextn_predict_layers
    count = len(text.compress_ratios)
    if count not in (layers, layers + drafts):
        raise ValueError(
            f"compress_ratios has {count} entries for {layers} decoder layers and {drafts} MTP layers. "
            "Expected one entry per decoder layer, optionally followed by one per MTP layer."
        )
    text.validate_sft_settings()
    # TopKRouter normalizes selected sigmoid/sqrtsoftplus scores, but not pre-softmax routing.
    if text.gate_temp != 1.0:
        raise ValueError("DeepSeek V4.1 training requires gate_temp=1.0.")
    if text.num_experts_per_tok > 1 and text.norm_topk_prob != (text.scoring_func != "softmax"):
        raise ValueError(f"Unsupported norm_topk_prob={text.norm_topk_prob} for {text.scoring_func} routing.")
    if text.routed_scaling_factor == 0:
        raise ValueError("DeepSeek V4.1 training requires a nonzero routed_scaling_factor.")
    moe = engine_config.moe
    if moe.aux_loss_coeff or moe.z_loss_coeff or moe.token_dispatcher != "alltoall" or moe.virtual_expert_load_balance:
        raise ValueError(
            "DeepSeek V4.1 requires alltoall without virtual experts, aux loss or z-loss. "
            f"Received {moe}."
        )
    if text.engram_layer_ids and not text.engram_host_offload and get_device_runtime().turbo_device is TurboDevice.NPU:
        raise ValueError("DeepSeek V4.1 NPU SFT requires engram_host_offload=true for Engram layers.")
    if text.engram_host_offload:
        if not text.engram_layer_ids:
            raise ValueError("engram_host_offload requires configured Engram layers.")
        offload = engine_config.backend_config.cpu_offload
        if offload.enabled and offload.mode is CPUOffloadMode.FULL:
            raise ValueError("Frozen Host Engram is incompatible with full FSDP CPU offload.")
    logger.info_rank0(
        "DeepSeek V4.1 engram_host_offload=%s train_engram=%s indexer_kl_loss_coeff=%s",
        text.engram_host_offload, text.train_engram, text.indexer_kl_loss_coeff,
    )


def validate_sft_resume(
    current: DeepseekV41TextConfig, saved_text: dict[str, Any], *, model_path: str | None = None,
) -> None:
    """Check SFT settings and the frozen table's row mapping before native load."""
    saved = DeepseekV41TextConfig(**saved_text)
    if current.engram_host_offload != saved.engram_host_offload:
        raise ValueError("engram_host_offload conflicts with the checkpoint.")
    if current.indexer_kl_loss_coeff != saved.indexer_kl_loss_coeff:
        raise ValueError("indexer_kl_loss_coeff conflicts with the checkpoint.")
    if not current.engram_layer_ids and not saved.engram_layer_ids:
        return
    if current.engram_layout() != saved.engram_layout():
        raise ValueError("Engram layout conflicts with the checkpoint.")
    digest = saved_text.get("engram_token_map_digest", "")
    if not re.fullmatch(r"v1:[0-9a-f]{64}", digest):
        logger.warning_rank0("Cannot verify the Engram token map for this checkpoint.")
        return

    if model_path is None:
        current_digest = current.engram_token_map_digest
    else:
        from transformers import AutoTokenizer

        from .engram import build_compressed_token_map, token_map_digest

        token_map, _ = build_compressed_token_map(AutoTokenizer.from_pretrained(model_path))
        current_digest = token_map_digest(token_map)
    if current_digest != digest:
        raise ValueError("Engram token map mismatch between MODEL and the checkpoint.")


class DeepseekV41WeightConverter(BaseWeightConverter):
    """Map TorchTurbo expert and router names to the flat HF checkpoint."""

    def __init__(
        self, model: TurboDeepseekV41ForCausalLM, parallel_context: dict[str, Any], model_path: str,
    ) -> None:
        super().__init__(model, parallel_context, model_path)
        # BaseWeightConverter reads expert dimensions directly from self.config.
        self.config = model.config.text_config

    def get_expert_gate_name(self) -> str:
        return "w1"

    def get_expert_up_name(self) -> str:
        return "w3"

    def get_expert_down_name(self) -> str:
        return "w2"

    def get_hf_expert_mlp_name(self) -> str:
        return "ffn"

    def get_hf_gate_bias_name(self) -> str:
        return "gate.bias"


@register_model(
    "deepseek_v41", config_cls=DeepseekV41Config, auto_class=AutoModelForCausalLM
)
class TurboDeepseekV41ForCausalLM(TurboModel, DeepseekV41ForCausalLM):
    def __init__(self, config: DeepseekV41Config) -> None:
        super().__init__(config)
        self.sequence_parallel: SequenceParallelContext | None = None
        self._sp_hooks: list[RemovableHandle] = []
        self._indexer_kl_sum: Callable[..., torch.Tensor] | None = None
        self._npu_patch_targets = frozenset(vars(config).get("_npu_patch_targets", ()))
        if config.text_config.engram_host_offload:
            self._prepare_engram_inputs = MethodType(prefetch_host_engram, self)
            for layer_id in config.text_config.engram_layer_ids:
                engram = self.layers[layer_id].engram
                engram.embed.weight = NodeSharedCPUResidentParameter(
                    engram.embed.weight.detach().bfloat16(), requires_grad=engram.embed.weight.requires_grad,
                )

    @classmethod
    @contextmanager
    def init_context(cls, config: DeepseekV41Config, engine_config: EngineConfig) -> Iterator[None]:
        from . import npu

        text = config.text_config
        collective_check(lambda: _validate_sft_config(text, engine_config))
        # Source checkpoints may append MTP ratios before base init strips MTP.
        if len(text.compress_ratios) != text.num_hidden_layers:
            text.compress_ratios = text.compress_ratios[:text.num_hidden_layers]
        host_layout = text.engram_layout() if text.engram_host_offload else None
        sp_size = engine_config.parallel_plan.sp_size if engine_config.parallel_plan is not None else 1
        reference_kl, reference_host, reference_ratios, reference_sp = rank_zero_call(
            lambda: (text.indexer_kl_loss_coeff, host_layout, text.compress_ratios, sp_size)
        )

        def check_settings() -> frozenset[str]:
            if sp_size != reference_sp:
                raise ValueError("DeepSeek V4.1 requires the same SP size on all ranks.")
            if text.indexer_kl_loss_coeff != reference_kl:
                raise ValueError("DeepSeek V4.1 requires the same indexer_kl_loss_coeff on all ranks.")
            if text.compress_ratios != reference_ratios:
                raise ValueError("DeepSeek V4.1 requires the same decoder compress_ratios on all ranks.")
            if host_layout != reference_host:
                raise ValueError("DeepSeek V4.1 requires the same Host Engram layout on all ranks.")
            text.validate_attention_layout()
            return npu.check_fusion_policy(text, engine_config, sp_size)

        patch_targets = collective_check(check_settings)
        ac_config = engine_config.activation_checkpointing
        if ac_config.enabled:
            cls._validate_checkpointing(ac_config.use_reentrant)
        with super().init_context(config, engine_config):
            config._attn_implementation = "eager"
            state = cls._force_config_dtype_float32(config.text_config)
            previous = vars(config).get("_npu_patch_targets")
            config._npu_patch_targets = sorted(patch_targets)
            try:
                yield
            finally:
                if previous is None:
                    del config._npu_patch_targets
                else:
                    config._npu_patch_targets = previous
                cls._restore_config_dtype(config.text_config, state)

        if text.indexer_kl_loss_coeff:
            from ...adapters.msswift.engine_registry import get_engine_or_none
            from ...registry import get_adapter

            for engine in (get_engine_or_none(), getattr(get_adapter("llamafactory_v0"), "engine", None)):
                if engine is not None and engine.config is engine_config:
                    bind_indexer_step_tokens(engine)

    @classmethod
    def get_default_parallel_plan(cls, **kwargs: Any) -> FSDPParallelPlan:
        return get_parallel_plan()

    def on_parallelized(self, parallel_context: dict[str, Any]) -> None:
        from . import npu

        sp = parallel_context["sp"]
        targets = self._npu_patch_targets
        if sp["sp_size"] > 1 and "sparse_flash_mla" not in targets:
            raise NotImplementedError("DeepSeek V4.1 sequence parallelism requires fused sparse attention.")
        if targets:
            self._bind_packed_attention(targets, **sp)
            npu.apply_patches(self, targets)

    def _bind_packed_attention(
        self, selected: Collection[str], *, sp_group: torch.distributed.ProcessGroup | None,
        sp_size: int, sp_rank: int,
    ) -> None:
        """Bind the packed kernels and their input hooks in one pass over the layers."""
        mla = "sparse_flash_mla" in selected
        indexer = "lightning_indexer_v2" in selected
        compressor = "compressor" in selected
        if not (mla or indexer or compressor):
            return
        if sp_size > 1 and sp_group is None:
            raise ValueError("DeepSeek V4.1 sequence parallelism requires a process group.")

        sp = SequenceParallelContext(sp_group, sp_size, sp_rank) if sp_size > 1 else None
        bind_model_sp_inputs(self, sp_group, sp_size, sp_rank)
        for hook in self._sp_hooks:
            hook.remove()
        self._sp_hooks.clear()
        self.sequence_parallel = sp
        self._prepare_metadata = partial(
            prepare_metadata, require_boundaries=True, sp_size=sp_size, sp_rank=sp_rank,
        )
        self._indexer_kl_sum = attention.packed_indexer_kl_sum if "sli_kl_loss" in selected else None
        if sp is not None and self.engram_hash is not None:
            self._sp_hooks.append(self.embed.register_forward_pre_hook(sp.slice_embedding_input))

        window_size = self.config.text_config.sliding_window
        inner_forward = partial(attention.packed_inner_attention, window_size=window_size)
        project = partial(attention.project_unpooled_kv, sp=sp)
        shared_kv = partial(attention.compact_shared_kv, compact_indexer=indexer)
        for layer in self.layers:
            attn = layer.attn
            if mla:
                # The producer and consumer must agree on the original KV span.
                attn.pre_attention_ops._window_kv = partial(
                    attention.window_kv, sp=sp, window_size=window_size, ratio=attn.compress_ratio,
                )
                inner = attn.inner_attention_ops
                inner.forward = MethodType(inner_forward, inner)
            if indexer and attn.indexer is not None:
                attn.indexer._select_blocks = MethodType(attention.select_indexer_blocks, attn.indexer)
            if not layer.is_kv_source:
                continue
            if mla:
                layer._compute_shared_kv = MethodType(shared_kv, layer)
            if attn.compress_ratio == 1:
                if mla:
                    attn.compressor.forward = MethodType(project, attn.compressor)
                continue
            if sp is not None:
                hook = attn.compressor.register_forward_pre_hook(sp.gather_compressor_input)
                self._sp_hooks.append(hook)
            if compressor and attn.compress_ratio == 2:
                attn.compressor.forward = MethodType(attention.compress_csa2, attn.compressor)

    @wraps(DeepseekV41ForCausalLM.forward)
    def forward(self, *args: Any, indexer_step_tokens: int | torch.Tensor | None = None, **kwargs: Any) -> Any:
        coeff = self.config.text_config.indexer_kl_loss_coeff
        if not self.training or not coeff:
            return super().forward(*args, **kwargs)

        return_dict = kwargs.get("return_dict")
        if return_dict is None:
            return_dict = self.config.return_dict
        if self._indexer_kl_sum is None or not return_dict:
            raise ValueError("Indexer KL training requires packed Engine SFT inputs and dict output.")
        if indexer_step_tokens is None:
            raise ValueError(
                "Indexer KL requires the step-wide num_items_in_batch. "
                "For a standalone Engine, call bind_indexer_step_tokens(engine) before training."
            )

        loss_fn = partial(indexer_attention_loss, kl_sum=self._indexer_kl_sum)
        outputs = super().forward(*args, attention_loss=loss_fn, **kwargs)
        # Setting the attribute to None does not remove the ModelOutput mapping entry.
        numerator = OrderedDict.pop(outputs, "auxiliary_loss_sum")
        outputs.auxiliary_loss_sum = None
        # Undo FSDP averaging and the AutoScaler's 1/GA. The denominator
        # already covers every replica and microbatch in the optimizer step.
        world = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        scale = coeff * world / indexer_step_tokens / MoEAuxLossAutoScaler.loss_scale
        # With chunked CE, logits holds the hidden states returned by the bypassed head.
        outputs.logits = MoEAuxLossAutoScaler.apply(outputs.logits, numerator * scale)
        return outputs

    def _freeze_fixed_parameters(self) -> None:
        text = self.config.text_config
        super()._freeze_fixed_parameters(freeze_indexer=not text.indexer_kl_loss_coeff)
        for layer_id in text.engram_layer_ids:
            self.layers[layer_id].engram.embed.weight.requires_grad_(text.train_engram)

    def on_materialized(self) -> None:
        text = self.config.text_config
        if text.engram_host_offload:
            for layer_id in text.engram_layer_ids:
                if self.layers[layer_id].engram.embed.weight.shard_sizes is None:
                    raise RuntimeError("Host Engram requires its BF16 source checkpoint rows.")
        if self.engram_hash is not None:
            device = torch.device("cpu") if text.engram_host_offload else get_device_runtime().device
            self.engram_hash.build(device, model_path=self.name_or_path)
        self._freeze_fixed_parameters()

    def validate_checkpoint_config(self, saved_config: dict[str, Any]) -> None:
        validate_sft_resume(self.config.text_config, saved_config["text_config"])

    def get_weight_converter(
        self, parallel_context: dict[str, Any], model_path: str,
    ) -> DeepseekV41WeightConverter:
        converter = DeepseekV41WeightConverter(self, parallel_context, model_path)
        # Check source metadata before allocating the node-shared tables.
        for layer_id in self.config.text_config.engram_layer_ids:
            name = f"layers.{layer_id}.engram.embed.weight"
            if isinstance(self.get_parameter(name), CPUResidentParameter):
                if converter.get_default_hf_dtype(name) != torch.bfloat16:
                    raise ValueError(f"Frozen Engram {name} requires a BF16 checkpoint tensor.")
        return converter

    def get_lm_head(self) -> nn.Module:
        return self.head

    def get_norm(self) -> nn.Module:
        return self.norm

    def get_flops_class(self) -> type[BaseModelFlops]:
        from .mfu import DeepseekV41Flops

        return DeepseekV41Flops

    def get_sequence_parallel_input_slicing_spec(self) -> SequenceParallelInputSlicingSpec:
        """Keep boundary metadata global and slice aligned token inputs."""
        spec = super().get_sequence_parallel_input_slicing_spec()
        sliced_inputs = (*spec.sliced_inputs, ("inputs_embeds", 1))
        if self.engram_hash is not None:
            # Preserve left context for Engram. Only the token embedding receives sliced IDs.
            sliced_inputs = tuple(entry for entry in sliced_inputs if entry[0] != "input_ids")
        return replace(spec, sliced_inputs=sliced_inputs)

    def on_prepare_inputs(
        self,
        inputs: dict[str, Any],
        *,
        source_inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        prepared = super().on_prepare_inputs(inputs, source_inputs=source_inputs)
        sp_size = self.sequence_parallel.size if self.sequence_parallel is not None else 1
        return prepare_packed_inputs(prepared, sp_size=sp_size)
