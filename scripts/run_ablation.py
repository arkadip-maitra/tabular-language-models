#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from saprpt_vs_tabicl.config import ExperimentConfig
from saprpt_vs_tabicl.runner import run_ablation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ames bagging/semantics ablations plus California, TabPFN, warmup")
    parser.add_argument("--config", default=str(ROOT / "configs/ablation.yaml"))
    parser.add_argument("--role", choices=("sap", "other"), required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig.from_yaml(args.config)
    out_dir = Path(args.out or cfg.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    results = run_ablation(cfg, args.role, out_dir, skip_existing=args.skip_existing)
    ok = sum(1 for r in results if r.get("status") == "ok")
    print(f"ablation role={args.role} wrote {len(results)} runs ({ok} ok) to {out_dir}")
    for result in results:
        print(f"  {result.get('tag')} {result.get('status')}")


if __name__ == "__main__":
    main()
