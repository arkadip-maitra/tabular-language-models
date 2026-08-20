#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

install_one() {
  local pod="$1"
  conda_exec "${pod}" "python -m pip install -e /workspace/sap-rpt-1-oss"
  conda_exec "${pod}" "python -m pip install -e /workspace/sap-rpt-vs-tabicl"
  conda_exec "${pod}" "python -m pip install 'skrub>=0.5' matplotlib pytest 'tabpfn>=2.0'"
}

SAP_POD="$(sap_pod)"
TABICL_POD="$(tabicl_pod)"
install_one "${SAP_POD}"
install_one "${TABICL_POD}"
echo "editable installs complete"
