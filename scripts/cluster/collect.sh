#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

SAP_POD="$(sap_pod)"
TABICL_POD="$(tabicl_pod)"
RAW_DIR="${REPO_ROOT}/results/raw"
mkdir -p "${RAW_DIR}"

echo "collecting from ${SAP_POD} and ${TABICL_POD}"
oc exec -n "${NAMESPACE}" "${SAP_POD}" -- mkdir -p /workspace/sap-rpt-vs-tabicl/results/raw
oc exec -n "${NAMESPACE}" "${TABICL_POD}" -- mkdir -p /workspace/sap-rpt-vs-tabicl/results/raw
oc rsync -n "${NAMESPACE}" "${SAP_POD}:/workspace/sap-rpt-vs-tabicl/results/raw/" "${RAW_DIR}/"
oc rsync -n "${NAMESPACE}" "${TABICL_POD}:/workspace/sap-rpt-vs-tabicl/results/raw/" "${RAW_DIR}/"

python3 "${REPO_ROOT}/scripts/generate_report.py" \
  --raw "${RAW_DIR}" \
  --summary "${REPO_ROOT}/results/summary.json" \
  --findings "${REPO_ROOT}/docs/findings.md" \
  --figures "${REPO_ROOT}/results/figures"

echo "collected $(ls -1 "${RAW_DIR}"/*.json 2>/dev/null | wc -l) run files"
