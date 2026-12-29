# DeepSeek V4.1 NPU

See the [NPU Training Guide](../README_NPU.md) for dataset preparation, container setup, and common training options.

This branch includes the tensor cache invalidation and explicit FSDP2
input casting support needed from [PR #117](https://github.com/inclusionAI/TorchTurbo/pull/117).
The text-only SFT path trains the backbone and Engram projections with frozen
Engram tables. Keep MTP and DSpark disabled. Use the default all-to-all
MoE dispatcher without MegaMoE, virtual expert balancing, auxiliary router loss
or z-loss. The Flash checkpoint uses `gate_temp=1.0`, `sqrtsoftplus` and
`norm_topk_prob=true`. Both launchers set `--average_tokens_across_devices true`.
Custom launchers must also count supervised tokens across the whole optimizer
step. A rank or microbatch may be empty, but the global step count must be positive.

## Model Preparation

Mount a DeepSeek V4.1 Flash BF16 checkpoint in the container with its model
config, tokenizer files, and indexed safetensors shards. The example uses a
six-layer checkpoint. Set `MODEL` to its in-container path.

```bash
export MODEL=/models/DeepSeek-V4.1-Flash-6layer
```

On A3, models with Engram layers require `text_config.engram_host_offload=true`
and `text_config.train_engram=false`. Only the embedding table is frozen.
Its projection and gate remain trainable.
Each node shares one copy of the frozen BF16 tables across its local ranks.
Reserve enough free space in `/dev/shm` for all tables on each node,
independent of EP size. For example, two tables with 768,022,850 rows in
total and 256 BF16 values per row require 366.22 GiB before overhead.
Before the decoder loop, each rank looks up its local rows once per frozen
host table and transfers the BF16 vectors to the device. Activation
checkpointing retains these vectors for backward and recomputes the
trainable Engram projection and gate independently of the decoder.
For two tables with 24 vectors of width 256 per token, a 128K sequence at SP16 keeps
192 MiB of vectors per rank (96 MiB at SP32) for a microbatch of one.
With SP, each rank embeds its own slice and copies its local token IDs
plus at most `engram_max_ngram_size - 1` left neighbors to the CPU for Host
Engram. The CPU computes hashes and looks up rows using the packed sample
boundaries, so n-grams never cross samples. The CPU reference tests also
exercise ordinary embedding parameters for numerical comparison.

Only the text backbone is trained. Training the MTP or DSpark draft layers
is not supported. Load the original 40-layer checkpoint with `--tt_enable_mtp false`.
Its three MTP layers and their weights are skipped. TorchTurbo keeps the
40 decoder compression ratios in the runtime configuration and HF export.
Keep the original checkpoint configuration and files intact.

A compressed layer that reuses KV must match the compression ratio of
the most recent KV source. Reindex also requires that source to produce
Indexer keys, even with Indexer KL disabled. For fused attention, supply
one packed token row with padding only at the right edge. The Engine
passes global sample boundaries and slices the queries across SP ranks.
Fused MLA handles the sliding window internally. Explicit window indices
are built only when computing an Indexer KL target on this path.

## A3 operator checks

Use separate environments for ms-swift 4.4.2 and LLaMA-Factory 0.9.5.
For Swift use Transformers 5.9.0, datasets 4.8.4 (provides
`datasets.features.Json`), binpacking 1.5.2 and future 1.0.0. Test the raw
JSONL path with packing enabled. Keep datasets 4.8.4 in the Swift environment
even if a shared environment setup script selects a newer release.
For LF use Transformers 5.5.4 and
datasets 4.0.0. Keep the dependency checks and `--pure_bf16 true` enabled.
Install the appropriate framework and TorchTurbo before launching.

### Operator versions and vendor names

Build each operator from `ops-transformers` using the `commit_id` and
`vendor_name` in its row. The forward and backward kernels for sparse MLA
use different commits.

| Operator | `commit_id` | `vendor_name` |
| --- | --- | --- |
| `mhc_pre_sinkhorn_premix` | `37c2329bf06f32bc34689191d3a327401375e77b` | `dsv41exp_mhc_pre` |
| `mhc_pre_sinkhorn_premix_backward` | `37c2329bf06f32bc34689191d3a327401375e77b` | `dsv41exp_mhc_pre_bwd` |
| `compressor` | `aa49e6ba9f63f66beca7a8e958add074a16d87c1` | `dsv41_compressor` |
| `compressor_grad` | `aa49e6ba9f63f66beca7a8e958add074a16d87c1` | `dsv41_compressor_bwd` |
| `lightning_indexer_v2` | `2c3164142fcb4cbd9c070d9211189a739127b7b5` | `dsv41_li` |
| `sparse_lightning_indexer` | `525196cfc19a1592d307bb8e8822f67085aafac5` | `dsv41_sli` |
| `sparse_flash_mla` | `030ddc32b93cf32d55a10ad9e4e61b39560deee5` | `dsv41_smla` |
| `sparse_flash_mla_grad` | `aa49e6ba9f63f66beca7a8e958add074a16d87c1` | `dsv41_smlag` |

TorchTurbo exposes `compressor` as `csa2_compressor` through the
`cann_compressor` provider. See [CSA2 Compressor Selection](#csa2-compressor-selection).

### Verify the fused operators

Check the full fused path inside the container with the NPU devices mounted.
Sparse MLA needs both forward and backward kernels and their metadata.
The Indexer checks below cover candidate selection and KL training.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PYTHON'
import torch
import torch_npu
from torchturbo.ops import get_or_create_ops
from torchturbo.runtime import get_device_runtime

assert torch.npu.is_available()
ops = get_or_create_ops(device_runtime=get_device_runtime())
for name in ("sparse_flash_mla", "csa2_compressor", "lightning_indexer_v2", "sparse_lightning_indexer", "sli_kl_loss"):
    print(name, ops.get_impl(name).op_spec().impl_name)
PYTHON
python -m pytest -q tests/unit_tests/ops/npu/test_deepseek_v41_*.py
```

## Training Examples

Both launchers use [engine_sft.yaml](../../../scripts/runs/deepseek_v41/engine_sft.yaml)
and the `deepseek_v41` non-thinking chat template. Supply plain assistant
answers without role markers or thinking tags. Each conversation starts
with BOS, an optional `<｜System｜>` message, then user/assistant pairs.
The prompt ends in `<｜Assistant｜></think>`. Only answers and their EOS
tokens are supervised, including previous turns. The V4 templates differ
in system formatting or loss masking.

### Shared settings

Run from the repository root on each node. For example, with an
appropriately sized six-layer checkpoint, use two nodes of 16 NPUs.
Set `NODE_RANK` to 0 or 1 on the corresponding node and set `MASTER_ADDR`
to the address of node zero. Both are required for multi-node runs.
Keep all other settings and the shared output directory identical.

```bash
export NNODES=2 NPUS_PER_NODE=16 SP_SIZE=1 EP_SIZE=32
export NODE_RANK="${NODE_RANK:?Set this node index}" MASTER_ADDR="${MASTER_ADDR:?Set node zero address}"
export MASTER_PORT=29500 SEQ_LEN=4096 MAX_STEPS=2
export BATCH_SIZE=1 GRADIENT_ACCUMULATION_STEPS=2 LEARNING_RATE=1e-6
export SAVE_STEPS=1
```

The shell wrappers accept only `--print-command` or no arguments.
Set `TT_CONFIG` to replace the shared YAML. Its only top-level key is
`engine_config`. The launchers set SP and EP explicitly (both default to
1), disable MTP and DSpark, and request full-parameter BF16 SFT with
non-reentrant activation checkpointing. Size resources separately for
the 40-layer checkpoint. The examples write checkpoints and a final
export, so reserve space before starting.

Use the same HF model directory on every rank. In a private copy of
`config.json`, enable Host Engram as described above for models with Engram
layers. Keep offload disabled for models without Engram. In `text_config`,
set `indexer_kl_loss_coeff` to the
training coefficient (zero for Native). The launchers reject legacy
environment overrides so a stale setting cannot silently change a run.

### Text SFT with ms-swift

Use JSONL with a `messages` column, one conversation per line.

```json
{"messages":[{"role":"system","content":"Answer briefly."},{"role":"user","content":"2+2?"},{"role":"assistant","content":"4"}]}
```

```bash
export DATASET=/data/train.jsonl OUTPUT_DIR=/output/v41-swift
bash scripts/runs/deepseek_v41/swift_text_sft.sh --print-command
bash scripts/runs/deepseek_v41/swift_text_sft.sh
```

The [Swift launcher](../../../scripts/runs/deepseek_v41/swift_text_sft.sh)
calls [run_swift.py](../../../scripts/runs/run_swift.py) with
`--model_type turbo_deepseek_v41` and padding-free packing.

### Text SFT with LLaMA-Factory

Register the same JSONL as `v41_chat` in `DATASET_DIR/dataset_info.json`.

```json
{
  "v41_chat": {
    "file_name": "train.jsonl",
    "formatting": "sharegpt",
    "columns": {"messages": "messages"},
    "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system"}
  }
}
```

```bash
export DATASET_DIR=/data DATASET=v41_chat OUTPUT_DIR=/output/v41-lf
bash scripts/runs/deepseek_v41/lf_text_sft.sh --print-command
bash scripts/runs/deepseek_v41/lf_text_sft.sh
```

The [LF launcher](../../../scripts/runs/deepseek_v41/lf_text_sft.sh) uses
[run_lf.py](../../../scripts/runs/run_lf.py) with neat packing. Keep
`--pure_bf16 true` so LF full tuning leaves the Engine's parameter dtypes
intact. Otherwise LF 0.9.5 upcasts even the frozen BF16 host table.
The LF gradient checkpointing request must match the Engine configuration.

### Checkpoint and resume

Keep `MODEL` pointing to the source HF checkpoint. To resume, set
`RESUME_FROM_CHECKPOINT` to a complete native Trainer checkpoint such as
`/output/v41-swift/checkpoint-1` and run the **same** launcher with
`MAX_STEPS` set to the original total target. Use an intermediate checkpoint
to reproduce uninterrupted training. A completed cosine schedule can
restore a zero learning rate even if you increase `MAX_STEPS`, leaving
the first resumed update unchanged. Unset the resume variable for a new run.

Swift and LLaMA-Factory load the Engram tokenizer from `MODEL` on both
initial training and resume. If you pass a separate config to the Engine,
load it from the same source with `AutoConfig.from_pretrained(MODEL)` or
`DeepseekV41Config.from_pretrained(MODEL)`. For a manually constructed
config, set `config.name_or_path` to the source tokenizer directory.
The Engine leaves this value unchanged, including with `load_weights=False`.

Both SFT launchers check Engram offload mode
and the Indexer KL coefficient before restoring native weights. Frozen
tables on the host and on the device must match the saved layout and
ordered token map. A tokenizer with the same vocabulary size can still
map tokens to different rows. A mismatch stops the restore. For older
checkpoints without a recognized token map digest, the launchers check the
layout and warn that the mapping cannot be verified. Use the original
tokenizer in that case. Checkpoints with trainable tables are unsupported.

Direct calls to `engine.load_from_checkpoint` skip these model-specific
checks. Custom launchers can call `validate_sft_resume` before loading,
as shown in `scripts/runs/deepseek_v41/text_sft_common.sh`.

Periodic saves include model and optimizer DCP plus scheduler state. The
example exports HF weights at the final Swift checkpoint under
`checkpoint-<step>/huggingface/`, or under `OUTPUT_DIR/huggingface/` for
LF. LF's `save_strategy=no` suppresses periodic saves only. The historical
six-layer no-export trial skipped the final export separately.

### Output Head and Loss

The output head and final RMSNorm follow the default FSDP2 policy.
In BF16 training, regular and chunked CE both project BF16 hidden states
with BF16 head weights and compute cross-entropy in FP32. The Engine
keeps the head parameter, its gradient and AdamW moments sharded in FP32.
The mHC parameters and delayed mixing coefficients remain FP32.
Only explicit decoder units set `cast_forward_inputs=False` to preserve
these coefficients at layer boundaries. FSDP2 installs SP input slicing
once before activation checkpointing. Build a new engine and model when
changing the SP group or size.

For chunked CE, copy the shared YAML, add `loss_chunk` under
`engine_config` and point `TT_CONFIG` to the copy. For example, this
configuration runs a Native baseline with chunked CE.

```yaml
engine_config:
  backend: fsdp2
  mixed_precision: bf16
  ops:
    policy: native
  loss_chunk:
    enabled: true
  activation_checkpointing:
    enabled: true
    use_reentrant: false
  checkpoint:
    hf_export: final
```

```bash
export TT_CONFIG=/path/to/native_chunked.yaml SP_SIZE=1
```

Use `engine_config.ops.policy: auto` for NPU fusions. Set
`engine_config.loss_chunk.enabled` to `false` for regular CE. The
equivalent flags `--tt_enable_chunk_loss true` and `--tt_op_policy native`
are for the underlying Python entry points. Qualify each CE path separately.

### CSA2 Compressor Selection

Check the `csa2_compressor` row in the TorchTurbo dispatcher log for the
selected provider. The `DeepSeek V4.1 active NPU bindings` log records
which providers the model actually installs. With CANN, look for
`cann_compressor` in both logs. To select it explicitly, set
`ops.overrides.csa2_compressor` to `cann_compressor`.
To verify execution, run a supported BF16 packed sample with at least
one complete compression block and check the device trace. An empty block
set takes the Torch fallback.

Under BF16 FSDP2, both routes receive the same BF16 projection weights
from the forward pass. The Torch Compressor converts
those weights and activations to FP32 for its projection and pooling.
AdamW continues to update the sharded FP32 parameters.

Historical six-layer replays (production tree shared by `ac97437` and `afb2b6e`) with identical effective BF16 weights, inputs,
and upstream gradients passed the 1% relative L2 limit against independent
Torch in six initial-weight and six controlled AdamW-update cases. The
maximum post-update error was 0.2880%. The `70f2416` repository operator tests
measured a maximum of 0.2861% in four CANN kernel cases. Earlier replays
with unrounded Native FP32 weights exceeded 1%. Long-run SFT convergence
remains unverified.

To use the Torch Compressor with the other AUTO-selected fusions, set
the following on every node before running the same command.

```bash
export TORCH_TURBO_DISABLE_V41_FUSED_COMPRESSOR=1
```

Keep Indexer KL and the parallel configuration unchanged for a Compressor
comparison. This fallback can still use fused RMSNorm.

Use SP1 and `text_config.indexer_kl_loss_coeff: 0` with NATIVE or CUSTOM.
With either policy on BF16 NPU, the model installs only the fusions
requested in `ops.overrides`. CUSTOM requires providers for the operations
called by shared modules, including the expert activation described below.
The public dispatcher selects providers by priority or `ops.overrides`.
During `init_context`, the model checks the selected bindings against its
precision, layout and kernel requirements. After module replacement,
`on_parallelized` installs the recorded patch targets on that instance.
The model honors selected external
bindings of either `OpImplKind.NATIVE` or `OpImplKind.CUSTOM`. Built-in native
implementations keep the model's original path.

Routed and shared experts use the same GroupedMLP activation. A positive
`swiglu_limit` selects `gated_activation`, which caps the gate before SiLU
and clips the up projection on both sides. A zero limit selects `swiglu`.
Set `ops.overrides` for the selected operation. With BF16 projections, the
built-in providers return BF16 activations. Routed experts then multiply
by the FP32 routing weights and cast the result back to BF16 before FC2.

At SP1 with KL disabled, sparse MLA, CSA2 Compressor and Lightning Indexer
can use fused providers independently. CSA2 applies its configured RMSNorm
after pooling. Native RMSNorm keeps FP32 scaling and rounds the output to
BF16 even with fused pooling. Candidate generation and selection share a
packed layout and switch together. Incompatible explicit overrides fail
at startup, including a `csa2_compressor` override with the disable flag set.
SP greater than one requires fused sparse MLA. The packed attention adapter
installs the implicit sliding window and MLA forward together and passes
the packed sequence boundaries through `ops.sparse_flash_mla`.

On this path, ratio-1 KV sources project and normalize local tokens before
gathering the narrower vectors. Ranks trim alignment padding after the
gather. Ratio-2 sources still gather hidden states before pooling so that
blocks can cross an SP boundary within a sample. The change in gradient
reduction order for ratio 1 can introduce BF16 rounding differences.

Use identical providers, overrides, precision and fusion settings on all
ranks. Each rank selects locally. The fused Indexer scores local queries
against the visible prefix of each sample's global compressed keys.
Sparse MLA reuses the validated selection, sorted indices and TND boundaries
across layers sharing the same TopK. The fused Indexer keeps these indices
in INT32. A single ordered group covering all local queries returns
the MLA output directly. Other shards concatenate output views in local
query order with any right padding in the same operation. The native Indexer can require substantial memory for long
sequences.

The MFU estimate counts attention slots and Indexer score pairs separately
for each packed sample. The score estimate is an upper bound before causal
masking and candidate filtering.

### Indexer KL and Full-Checkpoint Verification

Set a positive `text_config.indexer_kl_loss_coeff` only with the packed
sparse attention and Lightning Indexer fusions enabled. The CANN
`sparse_lightning_indexer_kl_loss_grad` and
`sparse_lightning_indexer_kl_loss_grad_metadata` entry points are required.
The startup check reports a missing dependency to all ranks. The
`sli_kl_loss` provider builds its own metadata. Remove the former
`sli_kl_loss_grad_metadata` override from custom configurations.

For Swift + Megatron parity, set the same positive KL coefficient and use
`dsa_indexer_use_sparse_loss=true` and `calculate_per_token_loss=true`.
The A3 kernel compares distributions on the selected TopK keys only.
Every valid input query participates, including prompts and the final token
of each packed sample. Padding and queries without a visible compressed
block contribute zero. Each Full or Reindex layer computes its own detached
teacher in chunks of 32 rows. Each head includes the window and sink in its
softmax. The compressed probabilities are then summed across heads and
L1-normalized over selected keys. Reuse layers add no loss.

The reported training loss is CE. The same AutoScaler used by DeepSeek V4
injects Indexer gradients during backward. Their global scale is
`indexer_kl_loss_coeff / max(1, global_supervised_tokens)` over the entire
optimizer step. Swift token weights (`loss_scale`) affect only CE.
Both launchers set `average_tokens_across_devices=true`. They pass the
trainer's `num_items_in_batch` including all microbatches and SP replicas.
For a standalone Engine, call
`torchturbo.models.deepseek_v41.model.bind_indexer_step_tokens(engine)`
once before training and pass the same step count to every `compute_loss`
call. The model removes SP duplication and compensates for FSDP averaging
and the AutoScaler's microbatch factor.

Local pytest checks cover the Indexer KL math and startup failure propagation
with CPU/Gloo. The separate four-rank Engine/LLaMA-Factory driver,
`test_indexer_kl_engine.py`, requires NPU/HCCL and remains to be run on this
candidate.

## Validation scope

Before the node-shared table migration, both launchers were exercised on
a synthetic three-layer CPU/Gloo fixture with frozen Host Engram. Each
finished two updates and resumed from step one with identical final
model and optimizer tensors, scheduler
state and HF exports within that framework. The checkpoint tokenizer and
reference chat encoder were checked separately on one- and two-turn
examples with and without a system message. These checks do not establish
cross-framework training equivalence or NPU performance.

Historical runs on `043b61d` include 40-layer 64K SFT with SP16/EP64 on
256 NPUs. The reorganized code and new launchers still need their own NPU
validation.

## Implementation map

Model files are in [deepseek_v41](../../../src/torchturbo/models/deepseek_v41).
NPU providers are in [ops/providers/npu](../../../src/torchturbo/ops/providers/npu).

| Responsibility | Entry points |
| --- | --- |
| Native model, HF conversion, FSDP2 and EP | `modeling_deepseek_v41.py`, `model.py`, `parallel_plan.py`, `mfu.py` |
| Shared RMSNorm and GroupedMLP activation | `npu.py::apply_patches`, `parallel_plan.py::replace_moe` |
| mHC and CSA2 compression | `npu.py::check_fusion_policy`, `mhc_pre_sinkhorn_premix.py`, `mhc_post.py`, `attention.py::compress_csa2`, `cann_compressor.py` |
| Packed inputs and sequence parallelism | `model.py::on_prepare_inputs`, `packed_metadata.py`, `attention.py::SequenceParallelContext`, `model.py::on_parallelized` |
| Sparse attention using the existing MLA provider | `attention.py::packed_sparse_attention` calls `ops.sparse_flash_mla` |
| Lightning Indexer selection | `attention.py::select_indexer_blocks`, `lightning_indexer_v2.py`, `sparse_lightning_indexer.py` |
| Indexer KL targets and gradient scaling | `attention.py::indexer_attention_loss`, `model.py::bind_indexer_step_tokens`, `model.py::TurboDeepseekV41ForCausalLM.forward`, `sparse_lightning_indexer_kl_loss_grad.py` |
| Frozen node-shared Host Engram and resume checks | `engram.py`, `model.py::validate_sft_resume` |
| LLaMA-Factory and ms-swift SFT | `lf_template.py`, `swift_template.py`, [launchers](../../../scripts/runs/deepseek_v41) |
