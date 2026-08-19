# Cluster helpers

Thin wrappers around `openshift-dev/gpu-2node-1gpu-env`. Full runbook:
[`docs/cluster.md`](../../docs/cluster.md).

```bash
./apply.sh && ./wait.sh && ./rsync.sh && ./hf_auth.sh && ./install_deps.sh
./run.sh && ./collect.sh && ./delete.sh
```

| Script | Action |
| --- | --- |
| `apply.sh` | `oc apply -k` the 2×1 GPU env |
| `wait.sh` | both pods Running and `.deps-ok-v1` on the PVC |
| `rsync.sh` | this repo + `dump/sap-rpt-1-oss` onto `/workspace` |
| `hf_auth.sh` | copy `$HF_TOKEN` or `~/.cache/huggingface/token` into both pods |
| `install_deps.sh` | `pip install -e` both trees |
| `run.sh` | SAP on role=sap, TabICL+CatBoost on role=tabicl, in parallel |
| `collect.sh` | rsync `results/raw`, run `generate_report.py` locally |
| `delete.sh` | `oc delete -k` the env (PVC is kept) |
