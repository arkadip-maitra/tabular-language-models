# Cluster runbook

Two OpenShift H100s, **parallel independent inference**, no RDMA, no
TorchComms, no `torchrun`. Namespace `arkadip-maitra`.

Env manifests: [`openshift-dev/gpu-2node-1gpu-env`](../../../openshift-dev/gpu-2node-1gpu-env).
Helpers in this repo: [`scripts/cluster/`](../scripts/cluster).

## Topology

```
laptop (oc logged in)
  apply-k  →  pod A  gpu-2node-1gpu-h72vf   node ...-h72vf  role=sap     1× DRA H100
           →  pod B  gpu-2node-1gpu-s4fxf   node ...-s4fxf  role=tabicl  1× DRA H100
  rsync    →  /workspace/sap-rpt-vs-tabicl  and  /workspace/sap-rpt-1-oss  (shared PVC)
  exec A   →  smoke + SAP 3 datasets + SAP context sweep
  exec B   →  TabICL 3 datasets + CatBoost 3 datasets + TabICL sweep
  collect  →  results/raw/*.json  →  generate_report.py
  delete-k
```

| Item | Value |
| --- | --- |
| Namespace | `arkadip-maitra` |
| Image | `docker.io/nvidia/cuda:13.0.0-cudnn-devel-ubuntu24.04` |
| DRA | `ResourceClaimTemplate` `gpu-2node-1`, `deviceClassName: gpu.nvidia.com`, `count: 1` |
| Node pin | `nodeAffinity.matchFields(metadata.name)` — **not** `spec.nodeName` (DRA needs the scheduler) |
| Nodes | `pytorch-openshift-tjqvv-worker-3-h72vf` (sap), `pytorch-openshift-tjqvv-worker-3-s4fxf` (tabicl) |
| Labels | `gpu-env-group=gpu-2node-1gpu-env`, `gpu-env-role=sap\|tabicl` |
| PVC | `pytorch-ibmc-storage-arkadip-maitra` → `/workspace` |
| Persist root | `/workspace/gpu-2node-1gpu-env` (miniforge, pip cache, HF cache, sklearn/openml caches) |
| Memory | request 32Gi / limit 96Gi |
| CPU | request 8 / limit 16 |
| Python | conda 3.11 (SAP requires `>=3.11`) |
| Bootstrap sentinel | `/workspace/gpu-2node-1gpu-env/.deps-ok-v1` |

Do **not** apply `openshift-dev/rdma/torchcomms-2node-2gpu-env` for this
job. Do **not** install AutoFedMoE / Flower / PEFT.

## What actually ran (v1)

The dedicated `gpu-2node-1gpu-env` was **not** applied. Both target H100s
were already claimed by `gpu-3node-1gpu-env`. Per operator request the
comparison reused those pods instead of scaling the 3-node env down:

| Role | Pod | Node |
| --- | --- | --- |
| SAP | `gpu-3node-1gpu-h72vf-*` | `pytorch-openshift-tjqvv-worker-3-h72vf` |
| TabICL + CatBoost | `gpu-3node-1gpu-s4fxf-*` | `pytorch-openshift-tjqvv-worker-3-s4fxf` |

Override:

```bash
export SAP_POD_NAME=$(oc get pod -n arkadip-maitra -l app=gpu-3node-1gpu-h72vf \
  --field-selector=status.phase=Running -o jsonpath='{.items[0].metadata.name}')
export TABICL_POD_NAME=$(oc get pod -n arkadip-maitra -l app=gpu-3node-1gpu-s4fxf \
  --field-selector=status.phase=Running -o jsonpath='{.items[0].metadata.name}')
export PERSIST_ROOT=/workspace/gpu-3node-1gpu-env
```

That env is Python 3.13, 8/32Gi RAM (not 32/96Gi), persist root
`/workspace/gpu-3node-1gpu-env`. SAP still requires a Hugging Face login
that has **accepted the gated terms** on `SAP/sap-rpt-1-oss`. The 3-node
deployments were left running after collect.

The rest of this page is the intended 2-node env if those GPUs are free.

Target wall clock **after pods are Ready and deps exist on the PVC**:
under 45 minutes for `full.yaml`. `comprehensive.yaml` is longer (full Ames
SAP bagging=8 + tuned CatBoost + TabICL+skrub; Adult full-test SAP still
dominates). `ablation.yaml` was ~27 min wall on the same H100s (75 JSON,
TabPFN license-blocked). First miniforge + torch + HF checkpoint download is a
one-time PVC cost and can take longer.

## Exact commands

From `dump/sap-rpt-vs-tabicl`:

```bash
# 1. Create the two pods (needs oc login against this cluster).
bash scripts/cluster/apply.sh

# 2. Wait until both are Running 1/1 AND the PVC sentinel exists.
bash scripts/cluster/wait.sh

# 3. Confirm one GPU each.
SAP=$(oc get pod -n arkadip-maitra -l gpu-env-group=gpu-2node-1gpu-env,gpu-env-role=sap \
  --field-selector=status.phase=Running -o jsonpath='{.items[0].metadata.name}')
TAB=$(oc get pod -n arkadip-maitra -l gpu-env-group=gpu-2node-1gpu-env,gpu-env-role=tabicl \
  --field-selector=status.phase=Running -o jsonpath='{.items[0].metadata.name}')
oc exec -n arkadip-maitra "$SAP" -- nvidia-smi -L
oc exec -n arkadip-maitra "$TAB" -- nvidia-smi -L

# 4. Copy this repo and dump/sap-rpt-1-oss onto the PVC (visible to both pods).
bash scripts/cluster/rsync.sh

# 5. Copy a Hugging Face token. Laptop `huggingface-cli login` does NOT
#    appear in the cluster. Required for SAP/sap-rpt-1-oss.
#    Uses $HF_TOKEN or ~/.cache/huggingface/token.
bash scripts/cluster/hf_auth.sh

# 6. pip install -e both trees into the PVC conda env.
bash scripts/cluster/install_deps.sh

# 7. Parallel pretrained run (SAP on A, TabICL+CatBoost on B).
bash scripts/cluster/run.sh

# 8. Pull JSON, write results/summary.json and docs/findings.md locally.
bash scripts/cluster/collect.sh

# 9. Tear down. PVC contents (conda, HF cache) remain.
bash scripts/cluster/delete.sh
```

Equivalent raw `oc` for apply / delete:

```bash
oc apply  -k ../../openshift-dev/gpu-2node-1gpu-env
oc delete -k ../../openshift-dev/gpu-2node-1gpu-env
```

## Hugging Face auth

`SAP_RPT_OSS_Estimator` calls `hf_hub_download(repo_id="SAP/sap-rpt-1-oss")`.
That repo is gated. MiniLM (`sentence-transformers/all-MiniLM-L6-v2`) is
public but still fetched through the same cache.

`scripts/cluster/hf_auth.sh` writes the token to
`/workspace/gpu-2node-1gpu-env/hf-home/token` (and the symlink
`/root/.cache/huggingface/token`). `conda_exec` exports `HF_TOKEN` and
`HUGGING_FACE_HUB_TOKEN` from that file.

## Bootstrap lock

Both pods share miniforge on the PVC. `bootstrap.sh` uses a directory
lock plus `.deps-ok-v1`. The first pod to win the lock installs Python
3.11, torch (cu128), tabicl, catboost, transformers. The second waits.
Stale lock timeout is 3600s because a cold torch install can exceed 20
minutes.

`wait.sh` does not return until **both** pods see `.deps-ok-v1`.

## What each pod runs

| Pod | Node | Commands |
| --- | --- | --- |
| A `role=sap` | h72vf | `smoke_test.py --skip-tabicl`; `run_benchmark.py --models sap`; `run_context_sweep.py --model sap` |
| B `role=tabicl` | s4fxf | `smoke_test.py --skip-sap`; `run_benchmark.py --models tabicl,catboost[,catboost_tuned,tabicl_skrub]`; optional TabICL sweep |

Benchmarks start together; sweeps start together after both benches
return. Wall clock ≈ max(A, B), not the sum.

CatBoost is CPU-bound and shares pod B with TabICL. It does not need a
third GPU.

## Persistence vs teardown

`oc delete -k` removes deployments, the headless Service, the
ResourceClaimTemplate, and the script ConfigMap. It does **not** delete
PVC `pytorch-ibmc-storage-arkadip-maitra`. The next apply reuses
miniforge and HF weights.

To force a clean conda, delete `/workspace/gpu-2node-1gpu-env/.deps-ok-v1`
(and optionally the miniforge dir) inside a pod before `delete.sh`.

## Failure modes

| Symptom | Likely cause |
| --- | --- |
| Pods Pending, no GPU | DRA claim / node already has a GPU env. Check `oc get resourceclaim -n arkadip-maitra` and other `gpu-*-env` deployments |
| `hf_hub_download` 401/403 | Token not copied; re-run `hf_auth.sh` |
| TabPFN `TabPFNLicenseError` | `tabpfn` 8.x needs `TABPFN_TOKEN` from priorlabs.ai; not the HF token |
| SAP OOM at 2048 | Runner retries 512, writes `degraded`. Do not lower `context_cap` by hand |
| TabICL import error | Bootstrap `tabicl>=2` missing regressor API; check `python -c 'from tabicl import TabICLRegressor'` |
| `wait.sh` stuck on sentinel | Other pod still installing torch; read `oc logs deploy/gpu-2node-1gpu-h72vf` |
| `oc rsync` exclude ignored | Older `oc`; fall back to copying without excludes |
