#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from saprpt_vs_tabicl.report import write_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate raw JSON runs into summary + findings")
    parser.add_argument("--raw", default=str(ROOT / "results/raw"))
    parser.add_argument("--summary", default=str(ROOT / "results/summary.json"))
    parser.add_argument("--findings", default=str(ROOT / "docs/findings.md"))
    parser.add_argument("--figures", default=str(ROOT / "results/figures"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    compact = write_summary(
        Path(args.raw),
        Path(args.summary),
        Path(args.findings),
        Path(args.figures),
    )
    print(f"summary: {args.summary} ({compact['n_ok']} ok / {compact['n_error']} error)")
    print(f"findings: {args.findings}")
    print(f"figures: {args.figures}")


if __name__ == "__main__":
    main()
