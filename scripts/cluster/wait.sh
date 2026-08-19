#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

echo "waiting for 2 Running pods with ${LABEL}"
for _ in $(seq 1 90); do
  ready="$(oc get pods -n "${NAMESPACE}" -l "${LABEL}" \
    --no-headers 2>/dev/null | awk '$2 ~ /^1\/1$/ && $3=="Running" {c++} END {print c+0}')"
  echo "ready=${ready}/2"
  if [ "${ready}" = "2" ]; then
    break
  fi
  sleep 10
  ready="0"
done
if [ "${ready:-0}" != "2" ]; then
  echo "timed out waiting for pods"
  oc get pods -n "${NAMESPACE}" -l "${LABEL}" -o wide || true
  exit 1
fi

oc get pods -n "${NAMESPACE}" -l "${LABEL}" -o wide
echo "waiting for PVC bootstrap sentinel .deps-ok-v1 on both pods"
for _ in $(seq 1 360); do
  sap="$(sap_pod || true)"
  tab="$(tabicl_pod || true)"
  if [ -n "${sap}" ] && [ -n "${tab}" ]; then
    sap_ok="$(oc exec -n "${NAMESPACE}" "${sap}" -- test -f /workspace/gpu-2node-1gpu-env/.deps-ok-v1 && echo 1 || echo 0)"
    tab_ok="$(oc exec -n "${NAMESPACE}" "${tab}" -- test -f /workspace/gpu-2node-1gpu-env/.deps-ok-v1 && echo 1 || echo 0)"
    echo "bootstrap sap=${sap_ok} tabicl=${tab_ok}"
    if [ "${sap_ok}" = "1" ] && [ "${tab_ok}" = "1" ]; then
      exit 0
    fi
  fi
  sleep 10
done

echo "timed out waiting for pods"
oc get pods -n "${NAMESPACE}" -l "${LABEL}" -o wide || true
exit 1
