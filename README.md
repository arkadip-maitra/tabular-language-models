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

Extra pass + ablations on two OpenShift H100s
(`configs/comprehensive.yaml` + `configs/ablation.yaml`):
3 seeds, full Ames (ISU 2930×79), matched `n_test≈1000` latency.
**114/117 runs ok** (3 TabPFN license errors). Details:
[`docs/findings.md`](docs/findings.md). Earlier matrices:
[`docs/findings_full.md`](docs/findings_full.md) (Kaggle Ames 1460) and
[`docs/findings_v1.md`](docs/findings_v1.md) (OpenML 531).

- **Full Ames** (n_train=2051): SAP-RPT R² **0.936 ± 0.001**,
  TabICL+skrub 0.931 ± 0.011, CatBoost 0.928 ± 0.002, TabICL 0.926 ± 0.013.
  Seed 123 TabICL is higher (0.9405 > SAP 0.9364).
- Same splits, SAP **bagging=1**: R² **0.935 ± 0.001** — bagging=8 does not
  move quality; it does move latency (~21s → **2.65s**).
- Destroying column names or hashing categorical cells **does not drop**
  SAP Ames (0.935–0.937). The 1460-row miss was row count, not English headers.
- **credit-g**: TabICL AUC **0.784 ± 0.010**. SAP 0.770; 512×8 bags 0.773.
  TabPFN did not score (`TABPFN_TOKEN` / Prior Labs license).
- **California** (8192/8): TabICL 0.870 vs SAP 0.868 (tie); CatBoost 0.838.
- **Adult**: CatBoost-tuned AUC **0.923**. Matched n=1000: SAP ~16.5s vs
  TabICL **0.20s** after burn-in (comprehensive 0.54s mixed a cold seed).
  SAP full 14.6k test is still ~245s.

SAP wins mean Ames R² on the real mixed-type table. Ablations show that
is **not** MiniLM names/cells and **not** bagging=8. Quality is close on
Adult/credit-g; even the fair TabICL latency is still ~80× faster at
n=1000. No run was `degraded`. FlashAttention was missing.

![Quality](results/figures/quality.png)

![Matched latency](results/figures/latency.png)

## Resume-ready bullets

- Built a pretrained-only ICL comparison of SAP-RPT-1-OSS vs TabICL vs
  CatBoost that keeps pandas column names, matches the context budget,
  splits load/warmup/matched-n latency from full-test quality, and
  records `fit_kind: context_store` (no FM training or fine-tune).
- On two independent OpenShift H100s, 3 seeds × full Ames (2930×79)
  + German credit + Adult + California: SAP-RPT wins Ames mean R²
  (0.936 ± 0.001) even at bagging=1 and with names/cells destroyed;
  TabICL still wins credit-g; CatBoost-tuned wins Adult. Fair TabICL
  Adult matched-n latency is 0.20s (not 0.54s); SAP is ~16.5s / ~245s
  full test. TabPFN credit-g blocked on Prior Labs license.
- Documented how SAP-RPT would scale (context KV-cache, bagging as data
  parallel, FSDP2 / TorchComms) without pretending this comparison was
  distributed training.

## Protocol

Headline numbers come from [`configs/comprehensive.yaml`](configs/comprehensive.yaml)
plus the [`configs/ablation.yaml`](configs/ablation.yaml) isolation runs.
Older matrices: [`configs/full.yaml`](configs/full.yaml) (Kaggle Ames 1460),
[`configs/default.yaml`](configs/default.yaml) (v1 / OpenML 531). Write-up:
[`docs/protocol.md`](docs/protocol.md).

- Seeds `{42, 123, 7}`, 70/30 split, stratified for classification.
- Matched context cap `min(n_train, 8192)`; Ames SAP uses `max_context_size=2048` so bagging=8 can engage.
- Datasets: full Ames (ISU ~2930×79), OpenML `credit-g`, OpenML Adult; California in the ablation pass.
- SAP-RPT: released `SAP/sap-rpt-1-oss`. Adult 8192/8. Ames 2048/8. OOM retries and `degraded`.
- TabICL: TabICLv2, `n_estimators=8`, `kv_cache=True`. FlashAttention was not compiled.
- CatBoost 500 iterations plus a tiny tuned grid. TabICL+skrub on Ames+credit-g. TabPFN on credit-g only.
- Ablations keep the same splits: bagging=1, anonymized column names, hashed categorical cells, credit-g 512×8 bagging, California, TabPFN, Adult TabICL burn-in.
- SAP Ames mean R² wins; seed 123 TabICL is higher. Bagging=8 and MiniLM names are **not** why. That is in `docs/findings.md`.

Smoke test: `load_breast_cancer()` via `scripts/smoke_test.py`.

## Layout

```
configs/default.yaml          # v1 short diagnostic
configs/full.yaml             # 8192 / house_prices Ames matrix
configs/comprehensive.yaml    # extra pass (headline quality)
configs/ablation.yaml         # bagging × semantics isolation
scripts/run_ablation.py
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
results/ablation/             # gitignored ablation JSON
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
python scripts/run_ablation.py --role sap
python scripts/run_ablation.py --role other
python scripts/generate_report.py --raw results/raw --raw results/ablation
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
