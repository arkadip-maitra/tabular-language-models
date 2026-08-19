#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from saprpt_vs_tabicl.config import ExperimentConfig
from saprpt_vs_tabicl.runner import run_benchmark


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the short pretrained-ICL comparison")
    parser.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    parser.add_argument(
        "--models",
        default="sap",
        help="comma-separated: sap,tabicl,catboost,catboost_tuned,tabicl_skrub",
    )
    parser.add_argument("--out", default=None)
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig.from_yaml(args.config)
    out_dir = Path(args.out or cfg.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    models = [item.strip() for item in args.models.split(",") if item.strip()]
    results = run_benchmark(cfg, models, out_dir, skip_existing=args.skip_existing)
    ok = sum(1 for r in results if r.get("status") == "ok")
    print(f"wrote {len(results)} runs ({ok} ok) to {out_dir} protocol={cfg.protocol} seeds={cfg.seeds}")
    for result in results:
        print(
            f"  seed={result.get('seed')} {result.get('dataset')} {result.get('model')} {result.get('status')}"
        )


if __name__ == "__main__":
    main()
