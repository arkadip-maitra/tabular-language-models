# SAP-RPT vs TabICL

Short pretrained-ICL comparison of **SAP-RPT-1-OSS** (semantics-aware
table-native in-context learning) against **TabICL** (open synthetic-prior
ICL) and a **CatBoost** control.

The repo is the product. Two OpenShift H100s exist only to fill
`results/summary.json` with real numbers.

**Question:** On mixed-type business-style tables, when does SAP’s
semantics-aware table-native ICL beat a strong open synthetic-prior ICL
model, and what does that cost in latency and memory?

This repository does **not** train foundation models. `fit()` for SAP-RPT
and TabICL stores ICL context (`fit_kind: context_store`). Checkpoints are
the released weights.

## Headline results

Extra pass on two OpenShift H100s (`configs/comprehensive.yaml`):
3 seeds, full Ames (ISU 2930×79), matched `n_test≈1000` latency,
profile split, CatBoost grid, TabICL+skrub on Ames+credit-g.
**42/42 runs ok**. Details: [`docs/findings.md`](docs/findings.md).
Earlier matrices: [`docs/findings_full.md`](docs/findings_full.md)
(`house_prices` 1460-row Ames) and [`docs/findings_v1.md`](docs/findings_v1.md)
(OpenML 531).

- **Full Ames** (bagging=8, n_train=2051): SAP-RPT R² **0.936 ± 0.001**,
  TabICL+skrub 0.931 ± 0.011, CatBoost 0.928 ± 0.002, TabICL 0.926 ± 0.013.
- **credit-g**: TabICL AUC **0.784 ± 0.010**, CatBoost 0.776 ± 0.021,
  SAP-RPT 0.770 ± 0.009. Skrub does not help TabICL here.
- **Adult** (8192 context, SAP bagging=8): CatBoost-tuned AUC **0.923 ± 0.001**,
  TabICL 0.922 ± 0.001, SAP-RPT 0.917 ± 0.000. Matched 1000-row latency:
  SAP ~16.5s vs TabICL ~0.5s vs CatBoost ~0.01s. SAP full 14.6k test is
  still ~245s.

SAP’s MiniLM semantics plus bagging=8 **do** win the real mixed-type Ames
table. They did not on the 1460-row Kaggle split where bagging could not
engage. Quality is close on Adult/credit-g; matched-n predict is still
~30× slower than TabICL, and full Adult test is ~200×. No run was
`degraded`. FlashAttention was missing.

![Quality](results/figures/quality.png)

![Matched latency](results/figures/latency.png)

## Resume-ready bullets

- Built a pretrained-only ICL comparison of SAP-RPT-1-OSS vs TabICL vs
  CatBoost that keeps pandas column names, matches the context budget,
  splits load/warmup/matched-n latency from full-test quality, and
  records `fit_kind: context_store` (no FM training or fine-tune).
- On two independent OpenShift H100s, 3 seeds × full Ames (2930×79,
  bagging=8) + German credit + Adult: SAP-RPT wins Ames R²
  (0.936 ± 0.001) once bagging can engage; TabICL still wins credit-g;
  CatBoost-tuned wins Adult. Matched 1000-row SAP latency is ~30× TabICL
  (~16.5s vs ~0.5s on Adult); full 14.6k Adult test remains ~245s.
- Documented how SAP-RPT would scale (context KV-cache, bagging as data
  parallel, FSDP2 / TorchComms) without pretending this comparison was
  distributed training.

## Protocol

Headline numbers come from [`configs/comprehensive.yaml`](configs/comprehensive.yaml)
(full Ames, matched latency, tuned CatBoost, TabICL+skrub). The 8192 /
`house_prices` matrix is [`configs/full.yaml`](configs/full.yaml). The
original short diagnostic is [`configs/default.yaml`](configs/default.yaml).
Write-up: [`docs/protocol.md`](docs/protocol.md).

- One seed (`42`), 70/30 split, stratified for classification.
- Matched context cap `min(n_train, 2048)` for **all** models.
- Datasets: OpenML `credit-g` (31), Ames housing (531), sklearn
  California housing (numeric control).
- SAP-RPT: released `SAP/sap-rpt-1-oss`, `max_context_size=2048`,
  `bagging=1`. OOM retries at 512 and marks `degraded`.
- TabICL: released TabICLv2 checkpoint, `n_estimators=4`, `kv_cache=True`.
  No `tabicl.train`. FlashAttention is optional and is not compiled here.
- CatBoost: 200 iterations, CPU, labeled `catboost-default`.
- Tiny sweep on `credit-g` only: SAP `{512, 2048}`, TabICL `{1, 4}`
  estimators.
- Dropped from v1: TabICL+skrub, Adult, 3-seed averages, 8192/bagging=8.
  Those knobs live in [`configs/full.yaml`](configs/full.yaml) as
  documentation only.

Smoke test: `load_breast_cancer()` via `scripts/smoke_test.py`.

## Layout

```
configs/default.yaml          # v1 short diagnostic
configs/full.yaml             # 8192 / house_prices Ames matrix
configs/comprehensive.yaml    # extra pass (headline)
src/saprpt_vs_tabicl/         # loaders, splits, adapters, profiler, report
scripts/run_benchmark.py
scripts/run_context_sweep.py
scripts/generate_report.py
scripts/smoke_test.py
scripts/cluster/              # OpenShift apply / rsync / run / collect / delete
docs/protocol.md
docs/architecture.md          # from dump/sap-rpt-1-oss
docs/scaling_memo.md          # FSDP/DDP/TorchComms live here, not in the run
docs/cluster.md
docs/findings.md
results/raw/                  # gitignored per-run JSON
results/summary.json          # committed after collect
results/figures/              # quality + log-latency bars
```

SAP-RPT is **not** vendored. Install the sibling clone
`dump/sap-rpt-1-oss` editable (`pip install -e ../sap-rpt-1-oss`).

## Cluster how-to

Env manifests: [`openshift-dev/gpu-2node-1gpu-env`](../../openshift-dev/gpu-2node-1gpu-env)
— 2 pods × 1 DRA GPU, PVC `/workspace`, no RDMA. Runbook:
[`docs/cluster.md`](docs/cluster.md).

**v1 measured run:** reused the existing `gpu-3node-1gpu-env` H100 pods
(those DRA GPUs were already allocated). See “What actually ran” in the
runbook. The 3-node env was **not** deleted after collect.

```bash
bash scripts/cluster/apply.sh
bash scripts/cluster/wait.sh
bash scripts/cluster/rsync.sh
bash scripts/cluster/hf_auth.sh      # required; laptop HF login does not transfer
bash scripts/cluster/install_deps.sh
bash scripts/cluster/run.sh          # SAP on pod A, TabICL+CatBoost on pod B
bash scripts/cluster/collect.sh
bash scripts/cluster/delete.sh
```

Pod A: smoke + SAP on three datasets + SAP half of the context sweep.
Pod B: TabICL on three datasets + CatBoost on three datasets + TabICL
half of the sweep. Wall clock ≈ max(A, B).

## Local (no cluster)

Python ≥ 3.11, a GPU for the FMs, a Hugging Face login that can read
`SAP/sap-rpt-1-oss`.

```bash
pip install -e ../sap-rpt-1-oss
pip install -e .
python scripts/smoke_test.py
python scripts/run_benchmark.py --config configs/comprehensive.yaml --models sap,tabicl,catboost,catboost_tuned,tabicl_skrub
python scripts/run_context_sweep.py --model sap
python scripts/run_context_sweep.py --model tabicl
python scripts/generate_report.py
```

## License warning

This repo’s comparison code is Apache-2.0. **SAP-RPT checkpoints are
research-only** (trained on T4 / TabLib subsets). Commercial or production
use of those default weights is not permitted by the dataset
restrictions. TabICL and CatBoost are third-party packages; see
[`NOTICE`](NOTICE). Results here are for research / application prep, not
a production benchmark.
