# Findings

Short pretrained-ICL diagnostic. Foundation-model weights were **not**
trained here. `fit()` for SAP-RPT and TabICL only stores context
(`fit_kind: context_store`). CatBoost is a 200-iteration CPU control.

Runs: **13 ok / 0 error / 13 total**. No SAP OOM; nothing marked `degraded`.
FlashAttention was **not** present (not compiled). Seed `42`, 70/30 split,
matched cap `min(n_train, 2048)`.

Hardware: two already-running OpenShift H100 80GB pods from
`gpu-3node-1gpu-env` (h72vf = SAP, s4fxf = TabICL+CatBoost). New
`gpu-2node-1gpu-env` pods were **not** applied; those nodes’ DRA GPUs were
already claimed. Host RAM limit was 32Gi. Python 3.13 + torch 2.11 cu128
in the existing PVC conda. SAP wall clock ~49s after checkpoint download;
TabICL+CatBoost ~29s.

## Headline

On the **only mixed-type business table** (`credit-g`), TabICL won ROC-AUC
(0.792 vs SAP 0.768 vs CatBoost 0.785) and SAP’s predict path was about
**100× slower** than TabICL (7.57s vs 0.076s) at ~2× the CUDA memory.

SAP-RPT led both **numeric** regressions: OpenML `531` R² 0.925 vs TabICL
0.911 vs CatBoost 0.874, and California housing 0.849 vs 0.842 vs 0.793.

The semantic hypothesis (SAP MiniLM column/cell embeddings win on
mixed-type tables) is **not** supported by this short matrix. The cost
hypothesis (SAP is slower and hungrier than TabICL at the README
lightweight 2048/bagging=1 setting) **is**.

OpenML `531` is the dataset in SAP’s own README regression snippet. It
has **13 numeric columns and 506 rows** (n_train=354). That is not Ames
Housing’s mixed 80-column schema; we kept the plan/README name
`ames_housing` and treat it here as a small numeric regression, not as a
CARTE-style semantics test.

## Matched-context results

### credit-g (classification, mixed-type, OpenML 31)

- Primary metric: `roc_auc`
- n_train / n_test: 700 / 300 (under the 2048 cap, so the full train split)

| model | status | roc_auc | accuracy | fit_s | predict_s | peak_cuda_GiB | notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| tabicl | ok | 0.7924 | 0.7633 | 1.4592 | 0.0757 | 0.424 | context_store, n_estimators=4 |
| catboost-default | ok | 0.7848 | 0.7667 | 0.5147 | 0.0119 | 0.032 | supervised_train |
| sap-rpt | ok | 0.7675 | 0.7100 | 5.4091 | 7.5685 | 0.849 | context_store, bagging=1 |

TabICL wins the primary metric. CatBoost wins accuracy and is the
cheapest. SAP is last on AUC/accuracy and dominates latency.

### ames_housing / OpenML 531 (regression, 13 numeric cols)

- Primary metric: `r2`
- n_train / n_test: 354 / 152

| model | status | r2 | rmse | fit_s | predict_s | peak_cuda_GiB | notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sap-rpt | ok | 0.9253 | 2.359 | 2.7571 | 1.6259 | 0.558 | context_store |
| tabicl | ok | 0.9114 | 2.570 | 2.3454 | 0.1266 | 0.283 | context_store |
| catboost-default | ok | 0.8736 | 3.069 | 0.1157 | 0.0019 | 0.032 | supervised_train |

SAP-RPT wins quality. TabICL is close and ~13× faster at predict.
CatBoost is far cheaper and clearly worse on R² at 200 iterations.

### california_housing (regression, numeric control)

- Primary metric: `r2`
- n_train / n_test: 2048 / 6192 (train capped at 2048)

| model | status | r2 | rmse | fit_s | predict_s | peak_cuda_GiB | notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sap-rpt | ok | 0.8486 | 0.446 | 2.6173 | 2.7659 | 0.997 | context_store |
| tabicl | ok | 0.8415 | 0.456 | 2.5851 | 1.1748 | 0.765 | context_store |
| catboost-default | ok | 0.7933 | 0.521 | 0.0950 | 0.0017 | 0.032 | supervised_train |

Numeric-control hypothesis (TabICL or a tree should win when cells are
not language) is **not** supported at this cap: SAP still edges TabICL
on R². The gap is small (0.007 R²). Predict cost still favors TabICL
(~2.4×) and CatBoost (~1600×).

## Context / ensemble sweep (credit-g)

| tag | n_train | roc_auc | fit_s | predict_s | peak_cuda_GiB |
| --- | --- | --- | --- | --- | --- |
| credit-g__sap__ctx512 | 512 | 0.7618 | 5.0268 | 7.3350 | 0.764 |
| credit-g__sap__ctx2048 | 700 | 0.7675 | 2.6533 | 2.3408 | 0.850 |
| credit-g__tabicl__est1 | 700 | 0.7914 | 1.2851 | 0.0446 | 0.239 |
| credit-g__tabicl__est4 | 700 | 0.7924 | 1.0207 | 0.0636 | 0.424 |

SAP 512 → 2048: +0.006 AUC. TabICL 1 → 4 estimators: +0.001 AUC.
Going from 512 to the full 700-row train split does not close the gap to
TabICL. The first SAP credit-g timed run (7.57s predict) includes MiniLM
warmup; the later ctx2048 sweep (2.34s predict) is the better latency
estimate for a warm process, and is still ~30× TabICL.

## What this does *not* mean

- Not TabArena, not CARTE, not 3 seeds, not Adult, not 8192/bagging=8.
- Not a claim that TabICL is globally better, or that SAP-RPT’s
  semantics-aware prior is useless. It did not win **this** mixed-type
  table at the lightweight inference setting.
- We did not train or fine-tune either foundation model.
- We did not run DDP, FSDP, TorchComms, or RDMA. Two GPUs were two
  independent inference processes.

Raw JSON: `results/raw/`. Machine summary: `results/summary.json`.
