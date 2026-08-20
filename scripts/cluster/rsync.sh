#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

SAP_OSS="${WORKSPACE_ROOT}/dump/sap-rpt-1-oss"
SAP_POD="$(sap_pod)"
TABICL_POD="$(tabicl_pod)"

echo "sap pod: ${SAP_POD}"
echo "tabicl pod: ${TABICL_POD}"

sync_one() {
  local pod="$1"
  oc exec -n "${NAMESPACE}" "${pod}" -- mkdir -p /workspace/sap-rpt-vs-tabicl /workspace/sap-rpt-1-oss
  oc rsync -n "${NAMESPACE}" "${REPO_ROOT}/" "${pod}:/workspace/sap-rpt-vs-tabicl/" \
    --exclude '.git' --exclude 'results/raw' --exclude 'results/full' --exclude 'results/v1' --exclude 'results/ablation' --exclude '__pycache__' --exclude '*.egg-info' --exclude 'results/cluster-logs'
  oc rsync -n "${NAMESPACE}" "${SAP_OSS}/" "${pod}:/workspace/sap-rpt-1-oss/" \
    --exclude '.git' --exclude '__pycache__' --exclude '*.egg-info'
}

sync_one "${SAP_POD}"
sync_one "${TABICL_POD}"
echo "rsync complete"
