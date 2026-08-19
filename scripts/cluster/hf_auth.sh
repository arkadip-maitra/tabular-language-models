#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

TOKEN_FILE="${HF_TOKEN_FILE:-${HOME}/.cache/huggingface/token}"
SAP_POD="$(sap_pod)"
TABICL_POD="$(tabicl_pod)"

if [ -z "${HF_TOKEN:-}" ] && [ -f "${TOKEN_FILE}" ]; then
  HF_TOKEN="$(tr -d '[:space:]' < "${TOKEN_FILE}")"
fi

if [ -z "${HF_TOKEN:-}" ]; then
  echo "No HF token. Set HF_TOKEN or login so ${TOKEN_FILE} exists."
  exit 1
fi

push_token() {
  local pod="$1"
  oc exec -n "${NAMESPACE}" "${pod}" -- mkdir -p /root/.cache/huggingface "${PERSIST_ROOT}/hf-home"
  printf '%s\n' "${HF_TOKEN}" | oc exec -i -n "${NAMESPACE}" "${pod}" -- \
    tee "${PERSIST_ROOT}/hf-home/token" /root/.cache/huggingface/token >/dev/null
  oc exec -n "${NAMESPACE}" "${pod}" -- bash -lc \
    "chmod 600 ${PERSIST_ROOT}/hf-home/token /root/.cache/huggingface/token"
}

push_token "${SAP_POD}"
push_token "${TABICL_POD}"
echo "HF token copied to both pods"
