# Scaling memo (not executed)

The measured run is **pretrained single-GPU inference** on two independent
H100s. This page is the systems write-up: how you would scale SAP-RPT
*training or long-context inference* using ideas TabICL already exposes
and that RelBench / relational transformers make necessary. None of this
is run in v1.

SAP-RPT’s public estimator is explicit: one CUDA device, `eval()`,
context stored in `fit()`. There is **no** open pretraining loop in
`sap-rpt-1-oss`. Scaling SAP-RPT is therefore a research-engineering
problem on top of a frozen architecture, not a flag you pass to
`run_benchmark.py`.

## Why the comparison did not use DDP / TorchComms / RDMA

- `rpt.py` hard-picks a single device. Wrapping that estimator in
  `torchrun` would either no-op or fight the module.
- The 2-GPU OpenShift env copies `openshift-dev/gpu-3node-1gpu-env`
  (DRA, PVC, `sleep infinity`). It deliberately does **not** copy
  `openshift-dev/rdma/torchcomms-2node-2gpu-env`.
- Two GPUs buy **wall-clock parallelism** (SAP on pod A, TabICL+CatBoost
  on pod B), not model parallelism.

## Where the memory goes today

SAP-RPT inference memory is dominated by:

1. MiniLM (`all-MiniLM-L6-v2`) held on GPU for column/cell strings.
2. The `(rows, cols, hidden)` activation tensor inside each
   `TwoDimensionalAttentionLayer`. Cross-column attention is already
   chunked by row; cross-row attention is chunked by column (`batch_step
   = 100` in the OSS clone).
3. The ICL attention mask: `(rows, rows)` per layer, with
   `rows = n_context + n_query_chunk`.
4. Optional bagging: `bagging=8` at `max_context_size=8192` is the README
   quality path and the reason this diagnostic stays at 2048/1.

TabICL’s `kv_cache=True` is the obvious inference counterpart to (3):
don’t recompute context keys for every query chunk. SAP-RPT’s OSS
`predict` re-tokenizes context per query chunk and per bag. A first
systems patch, still single-GPU, is **context KV reuse** across
`test_chunk_size` windows.

## Inference scaling (single node, then two)

Ordered by how much of the OSS estimator you have to touch:

1. **KV cache the context rows.** Freeze MiniLM embeddings and encoder
   keys/values for `self.X_` after `fit()`. Query chunks only pay for
   query rows + cross-attention into cached context. This is TabICL’s
   `kv_cache` idea applied to SAP’s 2D stack.
2. **Keep MiniLM on GPU, cache string embeddings on host/PVC.** The OSS
   tokenizer already has an LRU. Persist it next to `HF_HOME` so repeated
   datasets do not re-encode column names.
3. **Pipeline MiniLM and RPT.** Cell embedding is a separate HF model.
   Overlap `embed_sentences` for the next query chunk with RPT forward
   on the current chunk (`torch.cuda.Stream`).
4. **Sequence / context parallelism for 8192+.** Split context rows
   across two H100s, all-gather the row-attention outputs. This is the
   first place a comms library matters. On this cluster that would be
   the TorchComms/RDMA env, **not** the comparison env.
5. **Bagging as data parallel.** `bagging=8` is embarrassingly parallel
   over context resamples. Eight bags on two GPUs is four bags each,
   then average softmaxes. No gradient sync. Easy win if you ever leave
   `bagging=1`.

## Training scaling (if SAP opened a pretraining loop)

TabICL is the template: synthetic (or real) table minibatches, `torchrun`,
FlashAttention, gradient accumulation, optional compilation.

A SAP-style pretraining job on real tables (T4/TabLib-like) would need:

| Layer | Choice | Notes |
| --- | --- | --- |
| Data | Packed variable-size tables, not square NLP batches | RelBench / relational tables add primary-key joins; a world-model analogue is predicting a cell or a future snapshot given related tables |
| Precision | bf16 + FlashAttention-2 / SDPA | OSS already sets `TORCH_CUDNN_SDPA_ENABLED=1` |
| Intra-node | FSDP2 (or DeepSpeed ZeRO-3) on the 12×768 encoder | MiniLM can stay frozen or LoRA’d; don’t FSDP it unless you must |
| Activation | The OSS `checkpointing_segments` knob already exists on `RPT` | Use it before reaching for more GPUs |
| Inter-node | DDP/FSDP all-gather over NCCL; on this OpenShift fabric, TorchComms + RDMA when the job leaves a single node | Only after the data loader can feed more than one H100 |
| Batch | Tables, not tokens. Global batch = tables per step × GPUs | Gradient accumulation over tables of different `(R, C)` needs a custom collate that pads the 2D stack |

FSDP is the right default for the encoder because the activation tensor
is `(R, C, H)` and `R=8192` already strains an 80 GB H100 when bagging.
Tensor-parallel attention along the row axis is the next step if FSDP
communication dominates; that is also where a custom all-to-all (and
TorchComms) would show up.

Do not start there. The first training prototype is: freeze MiniLM, train
the 2D encoder + heads on a packed real-table mix, one node, FSDP2,
activation checkpointing, `torch.compile` on the column-attention chunk
loop.

## RelBench / relational world models

SAP’s structured-data problem is not only “one table, one target.”
Enterprise objects are graphs of tables. RelBench-style tasks
(predict a field given a join tree) change the batch:

- A sample is a **root row plus k-hop neighbors**, not a rectangular
  `(R, C)` slice.
- SAP’s cell+column MiniLM still applies per constituent table.
- The missing piece is a **relation-aware mixer**: either (a) flatten
  joined tables into a wider 2D context (lossy, simple, closest to
  today’s RPT), or (b) add a message-passing / latent-node layer on top
  of per-table RPT encoders (closer to a world model).

(b) is where “foundation and world models on structured data” actually
starts. It is also where checkpointing, FSDP over encoder replicas, and
pipeline parallelism over hop depth become real engineering, not
benchmark flags.

## What we would *not* do

- Compile FlashAttention in the comparison budget. Log it; move on.
- Pretend two inference pods are a distributed trainer.
- Fine-tune SAP-RPT weights on credit-g. That would void the ICL claim
  and the `fit_kind: context_store` contract.

## Mapping to this cluster

| Job | Env | GPUs | Comms |
| --- | --- | --- | --- |
| This comparison | `openshift-dev/gpu-2node-1gpu-env` | 2×1 DRA H100 | none |
| SAP bagging=8 data-parallel inference | same env, two `oc exec` workers | 2 | host-side average |
| FSDP pretraining prototype | copy of this env plus NCCL, still no RDMA until it leaves one node | 2+ | PyTorch FSDP2 |
| Multi-node 8192 training | `openshift-dev/rdma/torchcomms-2node-2gpu-env` | 2×2 | TorchComms / RDMA |

The comparison repo’s job is to make that ladder obvious, then measure
only the first rung.
