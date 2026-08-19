#!/usr/bin/env bash
set -euo pipefail

CLUSTER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${CLUSTER_DIR}/../.." && pwd)"
WORKSPACE_ROOT="$(cd "${REPO_ROOT}/../.." && pwd)"
ENV_DIR="${WORKSPACE_ROOT}/openshift-dev/gpu-2node-1gpu-env"
NAMESPACE="${NAMESPACE:-arkadip-maitra}"
LABEL="${LABEL:-gpu-env-group=gpu-2node-1gpu-env}"
PERSIST_ROOT="${PERSIST_ROOT:-/workspace/gpu-2node-1gpu-env}"

sap_pod() {
  if [ -n "${SAP_POD_NAME:-}" ]; then
    printf '%s' "${SAP_POD_NAME}"
    return
  fi
  oc get pod -n "${NAMESPACE}" -l "${LABEL},gpu-env-role=sap" \
    --field-selector=status.phase=Running \
    -o jsonpath='{.items[0].metadata.name}'
}

tabicl_pod() {
  if [ -n "${TABICL_POD_NAME:-}" ]; then
    printf '%s' "${TABICL_POD_NAME}"
    return
  fi
  oc get pod -n "${NAMESPACE}" -l "${LABEL},gpu-env-role=tabicl" \
    --field-selector=status.phase=Running \
    -o jsonpath='{.items[0].metadata.name}'
}

conda_exec() {
  local pod="$1"
  shift
  oc exec -n "${NAMESPACE}" "${pod}" -- bash -lc "
    source /opt/miniforge3/etc/profile.d/conda.sh
    conda activate base
    export HF_HOME=${PERSIST_ROOT}/hf-home
    export PIP_CACHE_DIR=${PERSIST_ROOT}/pip-cache
    export SCIKIT_LEARN_DATA=${PERSIST_ROOT}/sklearn-data
    export OPENML_CACHE=${PERSIST_ROOT}/openml
    export XDG_CACHE_HOME=${PERSIST_ROOT}/xdg-cache
    mkdir -p \"\$HF_HOME\" \"\$PIP_CACHE_DIR\" \"\$SCIKIT_LEARN_DATA\" \"\$OPENML_CACHE\" \"\$XDG_CACHE_HOME\"
    if [ -f \"\$HF_HOME/token\" ]; then
      export HF_TOKEN=\$(tr -d '[:space:]' < \"\$HF_HOME/token\")
      export HUGGING_FACE_HUB_TOKEN=\$HF_TOKEN
    fi
    export PYTHONPATH=/workspace/sap-rpt-vs-tabicl/src:\${PYTHONPATH:-}
    cd /workspace/sap-rpt-vs-tabicl
    $*
  "
}
