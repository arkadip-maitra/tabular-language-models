#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
import pandas as pd

from saprpt_vs_tabicl.profile import current_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fail-fast smoke test for CUDA, HF auth, and both FM APIs")
    parser.add_argument("--skip-sap", action="store_true")
    parser.add_argument("--skip-tabicl", action="store_true")
    return parser.parse_args()


def _frame() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    bunch = load_breast_cancer(as_frame=True)
    X = bunch.data
    y = bunch.target
    return train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)


def check_hf() -> None:
    try:
        from huggingface_hub import get_token

        token = get_token()
    except Exception:
        token = None
    if not token:
        raise SystemExit(
            "Hugging Face token not found. Run huggingface-cli login locally, then scripts/cluster/hf_auth.sh"
        )
    print("HF token: present")


def check_cuda() -> None:
    print(f"device: {current_device()}")
    try:
        import torch

        print(f"torch: {torch.__version__} cuda={torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"gpu: {torch.cuda.get_device_name(0)}")
    except Exception as exc:  # noqa: BLE001
        print(f"torch import failed: {exc}")
    try:
        import flash_attn  # noqa: F401

        print("flash_attn: available")
    except Exception:
        print("flash_attn: missing (not compiled; TabICL still runs)")


def run_sap(X_train, X_test, y_train, y_test) -> None:
    from sap_rpt_oss import SAP_RPT_OSS_Classifier

    clf = SAP_RPT_OSS_Classifier(max_context_size=256, bagging=1, test_chunk_size=64)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    print(f"sap-rpt smoke preds={len(preds)}")


def run_tabicl(X_train, X_test, y_train, y_test) -> None:
    from tabicl import TabICLClassifier

    clf = TabICLClassifier(n_estimators=1, kv_cache=False, random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    print(f"tabicl smoke preds={len(preds)}")


def main() -> None:
    args = parse_args()
    check_cuda()
    if not args.skip_sap:
        check_hf()
    X_train, X_test, y_train, y_test = _frame()
    print(f"smoke dataset: breast_cancer n_train={len(X_train)} n_test={len(X_test)}")
    if not args.skip_sap:
        run_sap(X_train, X_test, y_train, y_test)
    if not args.skip_tabicl:
        run_tabicl(X_train, X_test, y_train, y_test)
    print(json.dumps({"status": "ok", "fit_kind": "context_store"}))


if __name__ == "__main__":
    main()
