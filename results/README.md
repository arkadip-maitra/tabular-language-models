Raw per-run JSON from `scripts/run_benchmark.py` and `scripts/run_context_sweep.py`.

`results/raw/` is gitignored (latest protocol). `results/full/` holds the
previous 8192 / `house_prices` Ames matrix. `results/v1/` is the OpenML-531
diagnostic. After collect, `scripts/generate_report.py` writes
`summary.json`, `docs/findings.md`, and `results/figures/`.
