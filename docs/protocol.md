# Protocol

This is a **short pretrained-ICL diagnostic**, not a leaderboard. The question it
is allowed to answer:

> On mixed-type business-style tables, when does SAP’s semantics-aware
> table-native ICL beat a strong open synthetic-prior ICL model, and what
> does that cost in latency and memory?

It is **not** allowed to answer “which tabular foundation model is SOTA.”
That would require TabArena / CARTE.

Four configs exist:

| Config | What it is |
| --- | --- |
| [`configs/default.yaml`](../configs/default.yaml) | v1 diagnostic (seed 42, cap 2048, bagging 1). Ames was wrongly OpenML 531. |
| [`configs/full.yaml`](../configs/full.yaml) | 3-seed 8192 matrix on Kaggle-train Ames (`house_prices`, 1460 rows). Bagging=8 did **not** engage on Ames. |
| [`configs/comprehensive.yaml`](../configs/comprehensive.yaml) | Extra pass: full Ames (~2930), matched `n_test_latency=1000`, profile split, `catboost-tuned`, TabICL+skrub on Ames+credit-g. Ames SAP override is `max_context_size=2048` / `bagging=8`. |
| [`configs/ablation.yaml`](../configs/ablation.yaml) | Same splits: Ames bagging=1, name/cell destruction, credit-g 512×8 bagging, California numeric control, TabPFN on credit-g, TabICL Adult latency burn-in. |

Headline numbers in `docs/findings.md` are from the latest collected protocol (comprehensive + ablation).

## Extra pass (`comprehensive.yaml`)

| Knob | Value |
| --- | --- |
| Seeds | `{42, 123, 7}` |
| Split | 70/30, stratified for classification |
| Context cap | `min(n_train, 8192)` except SAP Ames uses `max_context_size=2048` so bagging=8 can engage |
| Latency | warmup 8 rows, then time `min(n_test, 1000)`; quality on full test |
| Profile | `load_s` (construct/checkpoint), `fit_s` (context store or tree train), `warmup_s`, `latency_s`, `predict_full_s` |
| SAP | released `SAP/sap-rpt-1-oss`. Adult 8192/8. Ames 2048/8. OOM retries at fallback and marks `degraded` |
| TabICL | TabICLv2, `n_estimators=8`, `kv_cache=True`. Optional `tabicl-skrub` on Ames + credit-g only |
| CatBoost | 500 iterations default, plus a tiny depth × learning-rate grid (`catboost-tuned`) |
| Ames | full ~2930-row table (ISU / OpenIntro). Not OpenML 531, not Kaggle 1460 |

`fit()` for SAP-RPT and TabICL is recorded as `fit_kind: context_store`.
CatBoost is `fit_kind: supervised_train`. Logs that claim otherwise are bugs.

## Ablation (`ablation.yaml`)

Same seeds and 70/30 splits as comprehensive. Transforms run **after** the split.

| Job | Isolates |
| --- | --- |
| Ames SAP `bagging=1` | Whether the Ames win needs 8 bags, not just 2051 rows |
| Ames + credit-g `anonymize_columns` | MiniLM column-name semantics |
| Ames + credit-g `hash_categoricals` | MiniLM cell-string semantics |
| Ames + credit-g `anonymize_and_hash` | both |
| credit-g SAP `max_context_size=512`, `bagging=8` | bagging on a table that cannot bag at 2048 |
| California housing | numeric-only control at 8192 / bagging=8 |
| TabPFN on credit-g only | Prior Labs small-data FM, not Adult/Ames. `tabpfn` 8.4.0 needs `TABPFN_TOKEN`; cluster runs are `TabPFNLicenseError`. |
| Adult TabICL with 3 warmups + untimed 1000-row burn-in | cold-start contamination of `latency_s` |

Ablation latency uses `warmup_rounds=3` and `latency_burn_in=true`. Comprehensive Adult TabICL means remain in `results/raw/` for comparison.

## What ran in v1

Default config: [`configs/default.yaml`](../configs/default.yaml).

| Knob | Value | Why |
| --- | --- | --- |
| Seed | `42` only | One seed is enough for a diagnostic; 3-seed averages are in `full.yaml` |
| Split | 70/30, stratified for classification | Matches ordinary sklearn practice |
| Context cap | `min(n_train, 2048)` for **all** models | Fairness: TabICL and CatBoost see the same rows SAP is allowed to attend over |
| SAP `max_context_size` | 2048 | SAP README lightweight path. H100 can do 8192; we still default to 2048 so wall clock stays bounded |
| SAP `bagging` | 1 | Same README lightweight path. Bagging=8 multiplies GPU time |
| TabICL | released TabICLv2 checkpoint, `n_estimators=4`, `kv_cache=True` | Pretrained inference only. No `tabicl.train` |
| CatBoost | `iterations=200`, CPU, name `catboost-default` | Tree control with default-ish hyperparameters, not a tuned GBDT |
| OOM | retry SAP at 512 and mark `degraded` | Do not silently change settings |

`fit()` for SAP-RPT and TabICL is recorded as `fit_kind: context_store`.
CatBoost is `fit_kind: supervised_train`. Logs that claim otherwise are bugs.

## Datasets

All loaders return **pandas DataFrames with original column names**. SAP’s
cell/column MiniLM path is the reason; dropping names would handicap the
model whose whole point is semantics.

| Dataset | Source | Task | Semantic? | Role |
| --- | --- | --- | --- | --- |
| `credit-g` | OpenML `31` | classification | yes | Small mixed-type, business-like (German credit) |
| `ames_housing` | OpenML `531` | regression | yes | Mixed-type; SAP’s own README example |
| `california_housing` | sklearn | regression | no | Numeric-only control. Column names exist (`MedInc`, …) but cells are not textual categories |

Smoke test is `sklearn.datasets.load_breast_cancer()` and is not part of
the comparison matrix.

`adult` (OpenML `1590`) is implemented in `src/saprpt_vs_tabicl/data.py`
and is part of `configs/full.yaml` (executed as the fuller matrix).

`ames_housing` in v1 used OpenML `531` (506×13 numeric). The fuller matrix
loads OpenML `house_prices` (real Ames, mixed-type, 79 columns) and
refuses to run if the frame is smaller than 40 columns / 1000 rows.

## Tiny context / ensemble sweep

Same seed, `credit-g` only:

- SAP `max_context_size` in `{512, 2048}` at `bagging=1`
- TabICL `n_estimators` in `{1, 4}`

Two points are enough for a latency/quality figure. 8192 and bagging 8
are skipped.

The main matrix already runs SAP at 2048 and TabICL at `n_estimators=4`.
The sweep files are tagged `ctx` / `est` so `generate_report.py` can split
them from the matched-context table. Duplicate compute on those two
settings is accepted; it keeps the runner simple.

## Fairness rules

1. **Matched row budget.** After the 70/30 split, train rows are subsampled
   to `context_cap` with a seeded choice. SAP, TabICL, and CatBoost all
   receive that same frame.
2. **Keep column names.** No `X.values`. No renaming to `f0..fn`.
3. **No extra feature engineering** except CatBoost’s required categorical
   cast (`object`/`category` → string, missing → `"__missing__"`). SAP and
   TabICL see the raw frame.
4. **No foundation-model training or fine-tuning.** Checkpoints are the
   released weights. This repo does not call `tabicl.train`, does not run
   SAP pretraining (the public OSS repo has no pretraining stack), and
   does not launch `torchrun`.
5. **OOM is visible.** A 2048-context SAP OOM retries at 512 and writes
   `degraded: true` plus `fallback_from`. Settings are never rewritten in
   place.

## What was not compared

- TabICL + skrub. The wrapper idea is noted here as a one-liner: skrub
  table vectorization before TabICL roughly doubles TabICL GPU time and
  confuses the “synthetic prior vs real-table semantics” contrast. Dropped
  from the default run.
- TabPFN / Prior Labs. Strategically relevant (SAP acquired Prior Labs)
  but the current public TabPFN repo is not the right *systems* counterpart
  to SAP-RPT; TabICL exposes `torchrun` pretraining, FlashAttention, and
  an open synthetic SCM prior.
- LLM-as-table baselines (TabuLa-8B, Table-LLM). Different compute class.
- Native-capability appendix, 3-seed averages, Adult, 8192 context,
  bagging=8. See `configs/full.yaml`.
- Distributed training. SAP-RPT’s public estimator hard-picks a single
  CUDA device. Two OpenShift H100s are used for **parallel independent
  inference**, not DDP. Scaling ideas live in [`scaling_memo.md`](scaling_memo.md).

## Metrics

| Task | Primary | Secondary | Cost |
| --- | --- | --- | --- |
| Classification | ROC-AUC | accuracy, log loss | `fit_s`, `predict_s`, peak CUDA GiB, rows/sec |
| Regression | R² | RMSE, MAE | same |

Latency and peak CUDA memory are first-class results, not footnotes.

## How to read a SAP win / TabICL win

- A SAP-RPT edge on `credit-g` and `ames_housing` supports the **semantic
  hypothesis**: real-table column/cell MiniLM + date/numeric encodings
  help on mixed-type business tables.
- A TabICL or CatBoost edge on `california_housing` supports the
  **numeric-control hypothesis**: a synthetic algorithmic prior (or a
  tree) is enough when cells are not language.
- If CatBoost wins overall at 200 iterations, the diagnostic still has
  value: it bounds how much the FMs buy at this context size versus a
  cheap supervised tree.

None of those readings survive a claim of global ranking.
