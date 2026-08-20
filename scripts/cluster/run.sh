#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

SAP_POD="$(sap_pod)"
TABICL_POD="$(tabicl_pod)"
LOG_DIR="${REPO_ROOT}/results/cluster-logs"
mkdir -p "${LOG_DIR}"

CONFIG="${CONFIG:-configs/full.yaml}"
if [[ "${CONFIG}" == *comprehensive* ]]; then
  SKIP_SWEEP="${SKIP_SWEEP:-1}"
  TABICL_MODELS="${TABICL_MODELS:-tabicl,catboost,catboost_tuned,tabicl_skrub}"
elif [[ "${CONFIG}" == *ablation* ]]; then
  SKIP_SWEEP=1
  TABICL_MODELS="${TABICL_MODELS:-other}"
else
  SKIP_SWEEP="${SKIP_SWEEP:-0}"
  TABICL_MODELS="${TABICL_MODELS:-tabicl,catboost}"
fi

echo "sap pod: ${SAP_POD}"
echo "tabicl pod: ${TABICL_POD}"
echo "config: ${CONFIG}"
echo "tabicl models: ${TABICL_MODELS}"
echo "skip sweep: ${SKIP_SWEEP}"

conda_exec "${SAP_POD}" "mkdir -p results/raw results/full results/ablation"
if [[ "${CONFIG}" == *comprehensive* ]]; then
  echo "archiving previous raw JSON so skip-existing cannot reuse 1460-row Ames"
  conda_exec "${SAP_POD}" "shopt -s nullglob; mv results/raw/*.json results/full/ 2>/dev/null || true; mkdir -p results/raw"
fi

# Smoke SAP APIs on pod A first so a missing HF token fails fast.
echo "=== smoke SAP pod ==="
conda_exec "${SAP_POD}" "python scripts/smoke_test.py --skip-tabicl" \
  | tee "${LOG_DIR}/smoke-sap.log"

echo "=== smoke TabICL pod ==="
conda_exec "${TABICL_POD}" "python scripts/smoke_test.py --skip-sap" \
  | tee "${LOG_DIR}/smoke-tabicl.log"

echo "=== parallel pretrained benchmark (${CONFIG}) ==="
if [[ "${CONFIG}" == *ablation* ]]; then
  conda_exec "${SAP_POD}" "python scripts/run_ablation.py --config ${CONFIG} --role sap --out results/ablation --skip-existing" \
    > "${LOG_DIR}/ablation-sap.log" 2>&1 &
  sap_pid=$!
  conda_exec "${TABICL_POD}" "python scripts/run_ablation.py --config ${CONFIG} --role other --out results/ablation --skip-existing" \
    > "${LOG_DIR}/ablation-tabicl.log" 2>&1 &
  tabicl_pid=$!
else
  conda_exec "${SAP_POD}" "python scripts/run_benchmark.py --config ${CONFIG} --models sap --out results/raw --skip-existing" \
    > "${LOG_DIR}/bench-sap.log" 2>&1 &
  sap_pid=$!
  conda_exec "${TABICL_POD}" "python scripts/run_benchmark.py --config ${CONFIG} --models ${TABICL_MODELS} --out results/raw --skip-existing" \
    > "${LOG_DIR}/bench-tabicl.log" 2>&1 &
  tabicl_pid=$!
fi

wait "${sap_pid}"
sap_status=$?
wait "${tabicl_pid}"
tabicl_status=$?

sweep_sap_status=0
sweep_tabicl_status=0
if [ "${SKIP_SWEEP}" != "1" ]; then
  echo "=== context sweep ==="
  conda_exec "${SAP_POD}" "python scripts/run_context_sweep.py --config ${CONFIG} --model sap --out results/raw --skip-existing" \
    > "${LOG_DIR}/sweep-sap.log" 2>&1 &
  sweep_sap_pid=$!

  conda_exec "${TABICL_POD}" "python scripts/run_context_sweep.py --config ${CONFIG} --model tabicl --out results/raw --skip-existing" \
    > "${LOG_DIR}/sweep-tabicl.log" 2>&1 &
  sweep_tabicl_pid=$!

  wait "${sweep_sap_pid}"
  sweep_sap_status=$?
  wait "${sweep_tabicl_pid}"
  sweep_tabicl_status=$?
else
  echo "=== skip context sweep ==="
fi

echo "sap bench=${sap_status} tabicl bench=${tabicl_status} sap sweep=${sweep_sap_status} tabicl sweep=${sweep_tabicl_status}"
echo "logs: ${LOG_DIR}"
if [ "${sap_status}" -ne 0 ] || [ "${tabicl_status}" -ne 0 ] || [ "${sweep_sap_status}" -ne 0 ] || [ "${sweep_tabicl_status}" -ne 0 ]; then
  exit 1
fi
