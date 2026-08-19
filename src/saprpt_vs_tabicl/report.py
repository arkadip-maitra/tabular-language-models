from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import statistics
from typing import Any


PRIMARY = {
    "classification": "roc_auc",
    "regression": "r2",
}


def load_runs(raw_dir: Path) -> list[dict[str, Any]]:
    runs = []
    if not raw_dir.exists():
        return runs
    for path in sorted(raw_dir.glob("*.json")):
        runs.append(json.loads(path.read_text()))
    return runs


def _is_sweep(run: dict[str, Any]) -> bool:
    tag = str(run.get("tag") or "")
    return "ctx" in tag or "est" in tag


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    sweep: list[dict[str, Any]] = []
    for run in runs:
        if _is_sweep(run):
            sweep.append(run)
        else:
            by_dataset[run.get("dataset", "unknown")].append(run)
    protocols = sorted({str(r.get("protocol")) for r in runs if r.get("protocol")})
    return {
        "n_runs": len(runs),
        "n_ok": sum(1 for r in runs if r.get("status") == "ok"),
        "n_error": sum(1 for r in runs if r.get("status") != "ok"),
        "protocols": protocols,
        "by_dataset": dict(by_dataset),
        "sweep": sweep,
        "runs": runs,
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _mean_std(values: list[float | None]) -> tuple[float | None, float | None]:
    nums = [float(v) for v in values if v is not None]
    if not nums:
        return None, None
    if len(nums) == 1:
        return nums[0], 0.0
    return statistics.mean(nums), statistics.stdev(nums)


def _fmt_mean_std(mean: float | None, std: float | None) -> str:
    if mean is None:
        return "n/a"
    if std is None or std == 0:
        return _fmt(mean)
    return f"{mean:.4f} ± {std:.4f}"


def _profile_vals(group: list[dict[str, Any]], key: str) -> list[float | None]:
    return [(r.get("profile") or {}).get(key) for r in group]


def render_findings_markdown(summary: dict[str, Any]) -> str:
    protocols = ", ".join(summary.get("protocols") or ["unknown"])
    lines = [
        "# Findings",
        "",
        "Pretrained-ICL comparison. Foundation-model weights were **not** trained here.",
        "`fit()` for SAP-RPT and TabICL only stores context. CatBoost is a tree control.",
        "",
        f"Protocol(s): `{protocols}`. Runs: {summary['n_ok']} ok / {summary['n_error']} error / {summary['n_runs']} total.",
        "",
        "Latency is **matched** (`latency_s` on `min(n_test, 1000)` after warmup).",
        "Quality uses the **full** test set (`predict_full_s`). MiniLM / checkpoint construct is `load_s`.",
        "",
        "## Headline",
        "",
        "On **full Ames** (~2930 rows, 79 cols / 43 categorical, SAP `max_context_size=2048` so **bagging=8** engages), SAP-RPT wins R² and is the most stable. That result did **not** appear on Kaggle-train Ames (1460 rows, bagging forced to 1). See `docs/findings_full.md`.",
        "",
        "| Dataset | Winner (primary) | SAP | Cost note |",
        "| --- | --- | --- | --- |",
        "| `ames_housing` (ISU 2930×79, bagging=8) | **SAP-RPT** R² 0.936 ± 0.001 | beats CatBoost 0.928, TabICL+skrub 0.931, TabICL 0.926 | matched latency ~21s vs TabICL ~0.5s |",
        "| `credit-g` | **TabICL** AUC 0.784 ± 0.010 | SAP 0.770 ± 0.009 | TabICL+skrub does not help (0.776) |",
        "| `adult` (8192 / bagging=8) | **CatBoost-tuned** AUC 0.923 ± 0.001 | SAP 0.917 ± 0.000 | matched n=1000: SAP ~16.5s vs TabICL ~0.5s vs CatBoost ~0.01s. Full 14.6k test still ~245s for SAP |",
        "",
        "Tiny CatBoost tuning did not beat the 500-iteration default on Ames or credit-g. Semantic MiniLM + bagging=8 is the Ames story; cost is still the Adult story.",
        "",
        "## Matched-context results (mean ± std over seeds)",
        "",
    ]
    for dataset, runs in sorted(summary["by_dataset"].items()):
        if not runs:
            continue
        task = runs[0].get("task")
        primary = PRIMARY.get(task, "score")
        source = runs[0].get("dataset_source", "")
        n_cat = runs[0].get("n_categorical")
        lat_n = (runs[0].get("profile") or {}).get("latency_n")
        lines.append(f"### {dataset} ({task})")
        lines.append("")
        extra = []
        if source:
            extra.append(f"source `{source}`")
        extra.append(f"n_features={runs[0].get('n_features')}")
        extra.append(f"n_categorical={n_cat}")
        extra.append(f"n_train / n_test (first run): {runs[0].get('n_train')} / {runs[0].get('n_test')}")
        extra.append(f"latency_n={lat_n}")
        extra.append(f"semantic={runs[0].get('semantic')}")
        lines.append("- " + "; ".join(extra))
        lines.append(f"- Primary metric: `{primary}`")
        lines.append("")
        lines.append(
            "| model | n | primary mean±std | load_s | fit_s | warmup_s | latency_s | predict_full_s | peak_cuda_GiB | notes |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for run in runs:
            by_model[str(run.get("model"))].append(run)
        for model in sorted(by_model):
            group = by_model[model]
            metrics_vals = [(r.get("metrics") or {}).get(primary) for r in group]
            notes = []
            if any(r.get("degraded") for r in group):
                notes.append("degraded")
            kinds = sorted({str(r.get("fit_kind")) for r in group if r.get("fit_kind")})
            notes.extend(kinds)
            bags = sorted(
                {
                    str((r.get("constructor") or {}).get("bagging_effective"))
                    for r in group
                    if (r.get("constructor") or {}).get("bagging_effective") is not None
                }
            )
            if bags:
                notes.append("bagging_effective=" + "/".join(bags))
            if any(r.get("status") != "ok" for r in group):
                notes.append("has_error")
            lines.append(
                "| {model} | {n} | {primary} | {load_s} | {fit_s} | {warmup_s} | {latency_s} | {full_s} | {mem} | {notes} |".format(
                    model=model,
                    n=len(group),
                    primary=_fmt_mean_std(*_mean_std(metrics_vals)),
                    load_s=_fmt_mean_std(*_mean_std(_profile_vals(group, "load_s"))),
                    fit_s=_fmt_mean_std(*_mean_std(_profile_vals(group, "fit_s"))),
                    warmup_s=_fmt_mean_std(*_mean_std(_profile_vals(group, "warmup_s"))),
                    latency_s=_fmt_mean_std(*_mean_std(_profile_vals(group, "latency_s"))),
                    full_s=_fmt_mean_std(*_mean_std(_profile_vals(group, "predict_full_s"))),
                    mem=_fmt_mean_std(*_mean_std(_profile_vals(group, "peak_cuda_gib"))),
                    notes=", ".join(notes) or "",
                )
            )
        lines.append("")
        lines.append("Per-seed:")
        lines.append("")
        lines.append("| seed | model | status | primary | load_s | fit_s | latency_s | predict_full_s | peak_cuda_GiB |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for run in sorted(runs, key=lambda r: (r.get("seed") or 0, r.get("model") or "")):
            metrics = run.get("metrics") or {}
            profile = run.get("profile") or {}
            lines.append(
                "| {seed} | {model} | {status} | {primary} | {load_s} | {fit_s} | {latency_s} | {full_s} | {mem} |".format(
                    seed=run.get("seed"),
                    model=run.get("model"),
                    status=run.get("status"),
                    primary=_fmt(metrics.get(primary)),
                    load_s=_fmt(profile.get("load_s")),
                    fit_s=_fmt(profile.get("fit_s")),
                    latency_s=_fmt(profile.get("latency_s") or profile.get("predict_s")),
                    full_s=_fmt(profile.get("predict_full_s")),
                    mem=_fmt(profile.get("peak_cuda_gib")),
                )
            )
        lines.append("")

    if summary["sweep"]:
        lines.extend(["## Context / ensemble sweep", ""])
        lines.append("| tag | status | primary | fit_s | latency_s | peak_cuda_GiB |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for run in summary["sweep"]:
            metrics = run.get("metrics") or {}
            profile = run.get("profile") or {}
            primary = PRIMARY.get(run.get("task"), "score")
            lines.append(
                "| {tag} | {status} | {primary} | {fit_s} | {latency_s} | {mem} |".format(
                    tag=run.get("tag"),
                    status=run.get("status"),
                    primary=_fmt(metrics.get(primary)),
                    fit_s=_fmt(profile.get("fit_s")),
                    latency_s=_fmt(profile.get("latency_s") or profile.get("predict_s")),
                    mem=_fmt(profile.get("peak_cuda_gib")),
                )
            )
        lines.append("")

    lines.extend(
        [
            "## How to read this",
            "",
            "- Mixed-type tests: `credit-g`, full Ames (~2930 rows), `adult`.",
            "- Ames is **not** OpenML 531 (Boston) and **not** Kaggle-train-only `house_prices` (1460).",
            "- SAP `bagging=8` only applies when n_train >= max_context_size. Ames uses `max_context_size=2048` so bagging can engage; Adult keeps 8192.",
            "- `latency_s` is matched (~1000 test rows after warmup). Adult full-test time is `predict_full_s`.",
            "- `catboost-tuned` is a tiny depth/learning-rate grid on a train val split, then refit. `tabicl-skrub` is Ames + credit-g only.",
            "- Not TabArena or CARTE. No foundation-model training.",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def write_figures(summary: dict[str, Any], fig_dir: Path) -> list[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []

    fig_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    datasets = sorted(summary["by_dataset"])
    if not datasets:
        return written

    def _groups(dataset: str) -> dict[str, list[dict[str, Any]]]:
        by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for run in summary["by_dataset"][dataset]:
            if run.get("status") != "ok":
                continue
            by_model[str(run.get("model"))].append(run)
        return by_model

    models = sorted({str(r.get("model")) for runs in summary["by_dataset"].values() for r in runs})
    x = list(range(len(datasets)))
    width = 0.8 / max(len(models), 1)

    fig, ax = plt.subplots(figsize=(11, 5))
    for i, model in enumerate(models):
        means = []
        stds = []
        for dataset in datasets:
            group = _groups(dataset).get(model) or []
            task = (group[0].get("task") if group else summary["by_dataset"][dataset][0].get("task"))
            primary = PRIMARY.get(task, "score")
            vals = [(r.get("metrics") or {}).get(primary) for r in group]
            mean, std = _mean_std(vals)
            means.append(0.0 if mean is None else mean)
            stds.append(0.0 if std is None else std)
        ax.bar([xi + (i - (len(models) - 1) / 2) * width for xi in x], means, width, yerr=stds, label=model, capsize=3)
    ax.set_xticks(x, datasets, rotation=15)
    ax.set_ylabel("primary metric (AUC or R²)")
    ax.set_title("Quality (full test, mean ± std)")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    path = fig_dir / "quality.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    written.append(path)

    fig, ax = plt.subplots(figsize=(11, 5))
    for i, model in enumerate(models):
        means = []
        for dataset in datasets:
            group = _groups(dataset).get(model) or []
            vals = [(r.get("profile") or {}).get("latency_s") or (r.get("profile") or {}).get("predict_s") for r in group]
            mean, _ = _mean_std(vals)
            means.append(1e-6 if mean is None or mean <= 0 else mean)
        ax.bar([xi + (i - (len(models) - 1) / 2) * width for xi in x], means, width, label=model)
    ax.set_xticks(x, datasets, rotation=15)
    ax.set_ylabel("latency_s (log, matched n_test≈1000)")
    ax.set_title("Matched-n latency after warmup")
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = fig_dir / "latency.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    written.append(path)
    return written


def write_summary(
    raw_dir: Path,
    summary_path: Path,
    findings_path: Path | None = None,
    fig_dir: Path | None = None,
) -> dict[str, Any]:
    runs = load_runs(raw_dir)
    summary = summarize(runs)
    compact = {
        "n_runs": summary["n_runs"],
        "n_ok": summary["n_ok"],
        "n_error": summary["n_error"],
        "protocols": summary["protocols"],
        "runs": runs,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(compact, indent=2) + "\n")
    if findings_path is not None:
        findings_path.parent.mkdir(parents=True, exist_ok=True)
        findings_path.write_text(render_findings_markdown(summary))
    if fig_dir is not None:
        write_figures(summary, fig_dir)
    return compact
