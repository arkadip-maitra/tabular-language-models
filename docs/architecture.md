# Architecture: SAP-RPT vs TabICL

Written from the local clone at `dump/sap-rpt-1-oss` (formerly ConTextTab,
NeurIPS 2025, [arXiv 2506.10707](https://arxiv.org/abs/2506.10707)) and from
TabICL’s public design. This repo does **not** vendor either codebase.

## Inductive-bias contrast

| | SAP-RPT-1-OSS | TabICL |
| --- | --- | --- |
| Prior | Real tables (T4 / TabLib subsets) | Synthetic SCM / algorithmic prior |
| Semantics | Column MiniLM + content MiniLM + numeric + date | Numeric table after optional encoding; names are not a first-class MiniLM path |
| Layout | 2D alternating **column then row** attention on a `(rows, cols, hidden)` tensor | Column-then-row encoder, then an ICL / row-level predictor |
| `fit()` | Stores context. Weights stay frozen | Stores context. Weights stay frozen |
| Pretraining stack in public repo | **None.** Inference estimator + HF checkpoint | **Yes.** `torchrun`, FlashAttention, open training entry points. **This comparison does not execute them.** |
| Device | `rpt.py` picks `cuda` if available, one device, `eval()` | Single-GPU inference here; pretraining is distributed-capable |

SAP injects **real-table semantics**. TabICL injects a **synthetic
algorithmic prior**. The short run is meant to show that contrast on three
tables, not to rank the models globally.

## SAP-RPT-1-OSS (local clone)

### Cell embeddings

[`sap_rpt_oss/model/embeddings.py`](../../sap-rpt-1-oss/sap_rpt_oss/model/embeddings.py)
sums four contributions per cell, then layer-norm + dropout:

1. **Numbers.** For the released `l2` regression type, a linear map
   `R^1 → hidden`. Non-finite sentinels (`<= -99`) are zeroed.
2. **Dates.** `DateEmbeddings`: year / month / day / weekday embedding
   tables, summed.
3. **Column names.** Sentence embedding of the column name, linearly
   remapped from MiniLM dim (384) to model `hidden_size` (base = 768).
4. **String contents.** Sentence embedding of the cell text, same remap.
   The target column’s content embedding is zeroed for the input side
   under cross-entropy classification so the model cannot read the label.

The sentence encoder is `sentence-transformers/all-MiniLM-L6-v2` via
Hugging Face `AutoModel`, mean pooling, fp16 on CUDA
([`sentence_embedder.py`](../../sap-rpt-1-oss/sap_rpt_oss/data/sentence_embedder.py),
[`tokenizer.py`](../../sap-rpt-1-oss/sap_rpt_oss/data/tokenizer.py)). Texts
are LRU-cached. This is why **keeping pandas column names** is a fairness
requirement, not a style preference.

Target heads: classification uses an embedding of class indices;
regression (`l2`) uses a linear map of the scaled scalar target.

### Alternating row / column attention

[`attention.py`](../../sap-rpt-1-oss/sap_rpt_oss/model/attention.py)
`TwoDimensionalAttentionLayer`:

- Hidden state shape: `(num_rows, num_columns, hidden_size)`.
- **Cross-column** (horizontal): a RoBERTa-style layer with each *row* as
  a batch element. Full attention over columns. Chunked by row to bound
  activation memory (`max_rows_per_batch` scaled by column count).
- **Cross-row** (vertical): permute to `(num_columns, num_rows, hidden)`,
  apply a second RoBERTa-style layer with an attention mask, chunked by
  column.

The mask is the ICL contract.

### Query / context mask

[`torch_model.py`](../../sap-rpt-1-oss/sap_rpt_oss/model/torch_model.py)
`RPT.build_context_attention_mask`:

- Context rows (target `> -99`) may be attended by everyone.
- Query / test rows may only attend to context and themselves, not to
  other queries.
- Implemented as `0` (attend) vs `-inf` (block) in a `(rows, rows)` mask
  broadcast across heads.

The encoder is a stack of `TwoDimensionalAttentionLayer`s sized from
`ModelSize.base` = 12 layers × 768 hidden. Released checkpoint type:
`regression_type='l2'`, `classification_type='cross-entropy'`.

Forward is inference-only here: the estimator calls
`self.model.to(device).eval()` at construction and wraps predict in
`torch.no_grad()`.

### `fit()` stores context

[`rpt.py`](../../sap-rpt-1-oss/sap_rpt_oss/rpt.py):

- Constructor downloads `SAP/sap-rpt-1-oss` via `hf_hub_download`
  (gated; needs a Hugging Face token).
- Device: `torch.device('cuda' if available else 'cpu')`. Comment in
  source: *“We're using a single GPU here, even if more are available.”*
  bf16 on Ampere+ (`capability >= 8`), else fp16.
- `fit(X, y)` keeps `self.X_`, `self.y_`, sets bagging to 1 if
  `n < max_context_size`, and records `classes_` / regression metadata.
  **No optimizer step.**
- `predict` tokenizes `(context rows + query chunk)`, runs the frozen
  model, softmaxes. `test_chunk_size` (default 1000) bounds query-side
  memory. `bagging>1` averages softmaxes over resampled context bags.

That is why this comparison never launches `torchrun` for SAP-RPT, and
why two H100s mean two processes, one GPU each.

## TabICL (not vendored)

TabICL (SODA / Inria) is a table-native ICL model trained on a **synthetic
prior**: structural causal models / random numerical tables, not T4/TabLib.
The public package exposes:

- `TabICLClassifier` / `TabICLRegressor` sklearn estimators.
- Released v2 checkpoints (this repo’s default: the TabICLv2 weights
  pulled by the `tabicl` package; no local pretraining).
- `n_estimators`: ensemble over feature permutations / bagging-like
  views. Default here is 4.
- `kv_cache=True`: cache keys/values across ICL queries.
- Optional FlashAttention. If the wheel is missing we **do not** compile
  it; `constructor_kwargs.flash_attn` records availability.

Architecturally TabICL also does column-wise then row-wise mixing, then
an ICL predictor over in-context labeled rows. The important difference
for this repo is the **prior**, not the existence of 2D attention:

- SAP’s 2D attention is applied to cells that already contain MiniLM
  column/content vectors plus typed numeric/date encodings, trained on
  real tables.
- TabICL’s 2D attention is applied to a representation learned from
  synthetic tables. It is a strong open systems artifact (`torchrun`
  pretraining, FlashAttention, scaling knobs) and the right non-SAP
  counterpart for a research-engineer application.

`fit()` is again a context store. `fit_kind` must stay `context_store`.

## CatBoost control

`catboost-default` is a 200-iteration CPU gradient boosting baseline with
categorical columns marked explicitly. It *does* train on the same
matched context rows. It exists so a “both FMs lose to a tree at 2048
rows” outcome is visible rather than surprising.

## What this comparison’s code does

Wrappers in `src/saprpt_vs_tabicl/models/` only construct the public
estimators, pass DataFrames, and profile CUDA/latency. They do not
reimplement attention, do not wrap DDP, and do not download unofficial
checkpoints.
