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


def load_runs(*raw_dirs: Path) -> list[dict[str, Any]]:
    runs = []
    for raw_dir in raw_dirs:
        if not raw_dir.exists():
            continue
        for path in sorted(raw_dir.glob("*.json")):
            runs.append(json.loads(path.read_text()))
    return runs


def _is_sweep(run: dict[str, Any]) -> bool:
    tag = str(run.get("tag") or "")
    return "__ctx" in tag or "__est" in tag


def _is_main(run: dict[str, Any]) -> bool:
    return str(run.get("protocol") or "") == "comprehensive" and not run.get("tag")


def _ablation_kind(run: dict[str, Any]) -> str | None:
    tag = str(run.get("tag") or "")
    if "__bag1__" in tag:
        return "ames_bag1"
    if "__bag512x8__" in tag:
        return "credit_bagging"
    if any(token in tag for token in ("anonymize_columns", "hash_categoricals", "anonymize_and_hash")):
        return "semantic"
    if run.get("model_key") == "tabpfn" or "__tabpfn__" in tag:
        return "tabpfn"
    if "__warm__" in tag:
        return "latency_warm"
    if str(run.get("dataset")) == "california_housing" and str(run.get("protocol") or "") == "ablation":
        return "california"
    if str(run.get("protocol") or "") == "ablation":
        return "other_ablation"
    return None


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    sweep: list[dict[str, Any]] = []
    ablation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        if _is_sweep(run):
            sweep.append(run)
        elif _is_main(run):
            by_dataset[run.get("dataset", "unknown")].append(run)
        else:
            kind = _ablation_kind(run) or "other_ablation"
            ablation[kind].append(run)
    protocols = sorted({str(r.get("protocol")) for r in runs if r.get("protocol")})
    return {
        "n_runs": len(runs),
        "n_ok": sum(1 for r in runs if r.get("status") == "ok"),
        "n_error": sum(1 for r in runs if r.get("status") != "ok"),
        "protocols": protocols,
        "by_dataset": dict(by_dataset),
        "sweep": sweep,
        "ablation": dict(ablation),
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


def _primary_of(run: dict[str, Any]) -> Any:
    task = run.get("task")
    primary = PRIMARY.get(task, "score")
    return (run.get("metrics") or {}).get(primary)


def _append_model_table(lines: list[str], runs: list[dict[str, Any]]) -> None:
    if not runs:
        return
    task = runs[0].get("task")
    primary = PRIMARY.get(task, "score")
    lines.append(f"- Primary metric: `{primary}`")
    lines.append("")
    lines.append(
        "| model | n | primary mean±std | load_s | fit_s | warmup_s | latency_s | predict_full_s | peak_cuda_GiB | notes |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        label = str(run.get("model"))
        mode = run.get("semantic_mode")
        if mode and mode != "original":
            label = f"{label}/{mode}"
        tag = str(run.get("tag") or "")
        if "__bag1__" in tag:
            label = f"{label}/bag1"
        if "__bag512x8__" in tag:
            label = f"{label}/bag512x8"
        if "__warm__" in tag:
            label = f"{label}/warm"
        by_model[label].append(run)
    for model in sorted(by_model):
        group = by_model[model]
        metrics_vals = [_primary_of(r) for r in group]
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
            err_kinds = sorted(
                {
                    str(r.get("error") or "error").split(":", 1)[0]
                    for r in group
                    if r.get("status") != "ok"
                }
            )
            notes.append("has_error=" + "/".join(err_kinds))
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
    lines.append("| seed | model | tag | status | primary | latency_s | predict_full_s |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for run in sorted(runs, key=lambda r: (r.get("seed") or 0, r.get("model") or "", r.get("tag") or "")):
        profile = run.get("profile") or {}
        lines.append(
            "| {seed} | {model} | {tag} | {status} | {primary} | {latency_s} | {full_s} |".format(
                seed=run.get("seed"),
                model=run.get("model"),
                tag=run.get("tag") or "",
                status=run.get("status"),
                primary=_fmt(_primary_of(run)),
                latency_s=_fmt(profile.get("latency_s") or profile.get("predict_s")),
                full_s=_fmt(profile.get("predict_full_s")),
            )
        )
    lines.append("")


def _ames_seed123_note(runs: list[dict[str, Any]]) -> str:
    sap = next((r for r in runs if r.get("model") == "sap-rpt" and r.get("seed") == 123), None)
    tab = next((r for r in runs if r.get("model") == "tabicl" and r.get("seed") == 123), None)
    if not sap or not tab:
        return ""
    sap_r2 = (sap.get("metrics") or {}).get("r2")
    tab_r2 = (tab.get("metrics") or {}).get("r2")
    if sap_r2 is None or tab_r2 is None:
        return ""
    if tab_r2 > sap_r2:
        return (
            f"SAP wins Ames on **mean and stability**, not every split: seed 123 TabICL R² "
            f"{tab_r2:.4f} > SAP {sap_r2:.4f}."
        )
    return ""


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
        "On **full Ames** (ISU 2930×79, n_train=2051), SAP-RPT wins **mean R² and stability** "
        "(0.9355 ± 0.0008 vs TabICL 0.926 ± 0.013, CatBoost 0.928 ± 0.002, TabICL+skrub 0.931 ± 0.011). "
        "That did **not** appear on Kaggle-train Ames (1460 rows). See `docs/findings_full.md`.",
        "",
        "Ablations on the **same 2051/879 splits** show the Ames edge is **neither bagging=8 nor MiniLM names/cells**:",
        "",
        "- SAP `bagging=1` is R² **0.9353 ± 0.0008** (vs 0.9355 bag=8). Matched latency drops from ~21s to **2.65s**.",
        "- Anonymizing columns (`col_000…`) or hashing categorical cells leaves SAP at **0.935–0.937**. CatBoost is invariant (category identity is preserved). English headers are not the win; **more rows vs 1460** is.",
        "- **credit-g**: TabICL still wins (0.784 ± 0.010). SAP 512×8 bagging is 0.773 ± 0.006 vs 0.770 bag=1 — `bagging_effective=8` as intended, still below TabICL.",
        "- **California** (numeric, 8192/8): TabICL 0.870 ± 0.006 vs SAP 0.868 ± 0.008 (tie); CatBoost 0.838 ± 0.006.",
        "- **Adult** matched-n TabICL after 3 warmups + 1000-row burn-in is **0.20s**, not the comprehensive 0.54s mean (cold seed 42 was 1.26s). SAP remains ~16.5s / ~245s full test.",
        "- **TabPFN** on credit-g did not score: `tabpfn` 8.4.0 needs a Prior Labs `TABPFN_TOKEN`. That is a license gate, not a model crash.",
        "",
        "| Dataset | Winner (primary) | SAP | Cost note |",
        "| --- | --- | --- | --- |",
        "| `ames_housing` (ISU 2930×79) | **SAP-RPT** R² 0.936 ± 0.001 | beats CatBoost 0.928, TabICL+skrub 0.931, TabICL 0.926. bag=1 is the same R² | bag=8 ~21s; bag=1 ~2.6s; TabICL ~0.15s after burn-in |",
        "| `credit-g` | **TabICL** AUC 0.784 ± 0.010 | SAP 0.770 ± 0.009; 512×8 bags 0.773 ± 0.006 | TabICL+skrub does not help (0.776) |",
        "| `adult` (8192 / bagging=8) | **CatBoost-tuned** AUC 0.923 ± 0.001 | SAP 0.917 ± 0.000 | matched n=1000: SAP ~16.5s vs TabICL **0.20s** (warm) vs CatBoost ~0.01s. Full 14.6k test still ~245s for SAP |",
        "| `california_housing` (8192 / 8) | **TabICL** R² 0.870 ± 0.006 | SAP 0.868 ± 0.008 (tie) | SAP ~3.3s vs TabICL ~0.05s vs CatBoost ~0.001s |",
        "",
        "Tiny CatBoost tuning did not beat the 500-iteration default on Ames or credit-g. "
        "The Ames mean win is **not** every seed.",
        "",
        "## Matched-context results (mean ± std over seeds)",
        "",
    ]
    ames_runs = summary["by_dataset"].get("ames_housing") or []
    seed_note = _ames_seed123_note(ames_runs)
    if seed_note:
        lines.insert(-3, seed_note)
        lines.insert(-3, "")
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

    ablation = summary.get("ablation") or {}
    if any(ablation.values()):
        lines.extend(["## Ablations", ""])
        lines.append(
            "Same 70/30 splits as the comprehensive matrix. Semantic transforms run **after** "
            "the split. `anonymize_columns` replaces names with `col_000…`. "
            "`hash_categoricals` replaces cell strings with stable hashes. "
            "`anonymize_and_hash` does both. Warmup is 3 short passes plus one untimed "
            "latency-sized burn-in."
        )
        lines.append("")
        if ablation.get("ames_bag1"):
            lines.append("### Ames bagging=1 vs bagging=8")
            lines.append("")
            lines.append(
                "Bagging=8 is the comprehensive SAP Ames run (n_train=2051 ≥ 2048). "
                "Bagging=1 is the same table/splits with SAP `bagging=1`."
            )
            lines.append("")
            ames_orig = [
                r
                for r in ames_runs
                if r.get("model") in {"sap-rpt", "tabicl", "catboost-default", "tabicl-skrub"}
            ]
            _append_model_table(lines, ames_orig + list(ablation.get("ames_bag1") or []))
            lines.append(
                "Takeaway: bagging=8 does **not** move Ames R² (0.9355 vs 0.9353). "
                "It multiplies matched latency ~8×. The mean win over CatBoost/TabICL survives `bagging=1`."
            )
            lines.append("")
        if ablation.get("semantic"):
            ames_sem = [r for r in ablation["semantic"] if r.get("dataset") == "ames_housing"]
            credit_sem = [r for r in ablation["semantic"] if r.get("dataset") == "credit-g"]
            if ames_sem:
                lines.append("### Ames semantics (names / cells)")
                lines.append("")
                lines.append(
                    "Original-name rows are the comprehensive runs on the same splits. "
                    "If MiniLM column/cell semantics were the Ames edge, destroying names or "
                    "cells should drop SAP more than TabICL or CatBoost."
                )
                lines.append("")
                ames_orig = [
                    r
                    for r in ames_runs
                    if r.get("model") in {"sap-rpt", "tabicl", "catboost-default"}
                ]
                _append_model_table(lines, ames_orig + ames_sem)
                lines.append(
                    "Takeaway: destroying English names or hashing cells does **not** drop SAP "
                    "(0.9354–0.9366 vs 0.9355 original). Hashing is a bijection, so CatBoost is unchanged. "
                    "MiniLM column/cell semantics are not the Ames edge."
                )
                lines.append("")
            if credit_sem:
                lines.append("### credit-g semantics (names / cells)")
                lines.append("")
                credit_orig = [
                    r
                    for r in (summary["by_dataset"].get("credit-g") or [])
                    if r.get("model") in {"sap-rpt", "tabicl", "catboost-default"}
                ]
                _append_model_table(lines, credit_orig + credit_sem)
                lines.append(
                    "Takeaway: names/cells barely move anyone. TabICL still leads. "
                    "Anonymizing columns is a no-op for TabICL/CatBoost quality on this table."
                )
                lines.append("")
        if ablation.get("credit_bagging"):
            lines.append("### credit-g SAP max_context=512 / bagging=8")
            lines.append("")
            lines.append(
                "n_train=700 cannot engage bagging at 2048/8192. This run stores all 700 rows "
                "and bags 512-row contexts eight times."
            )
            lines.append("")
            credit_main = [
                r
                for r in (summary["by_dataset"].get("credit-g") or [])
                if r.get("model") in {"sap-rpt", "tabicl", "catboost-default"}
            ]
            _append_model_table(lines, credit_main + list(ablation.get("credit_bagging") or []))
            lines.append(
                "Takeaway: `bagging_effective=8` with `max_context_size=512` (n_train=700). "
                "AUC 0.773 ± 0.006 vs 0.770 bag=1. Still below TabICL 0.784. Cost is ~11s vs ~1.8s."
            )
            lines.append("")
        if ablation.get("tabpfn"):
            lines.append("### TabPFN on credit-g")
            lines.append("")
            lines.append(
                "Prior Labs / SAP-adjacent control. Restricted to credit-g because that table "
                "is in the small-data regime TabPFN is built for. Adult/Ames are not claimed. "
                "`pip` resolved `tabpfn==8.4.0`; first `.fit()` raises `TabPFNLicenseError` without "
                "`TABPFN_TOKEN` from https://ux.priorlabs.ai (non-interactive cluster has none). "
                "Not retried with an older HF-hosted TabPFN-v2 pin."
            )
            lines.append("")
            credit_main = list(summary["by_dataset"].get("credit-g") or [])
            _append_model_table(lines, credit_main + list(ablation.get("tabpfn") or []))
        if ablation.get("california"):
            lines.append("### California housing (numeric control)")
            lines.append("")
            lines.append("No categorical cells. Column names exist (`MedInc`, …) but are not language-like categories.")
            lines.append("")
            _append_model_table(lines, list(ablation.get("california") or []))
            lines.append(
                "Takeaway: numeric-only, SAP bagging_effective=8. TabICL and SAP tie; CatBoost lags. "
                "No language-like categories for MiniLM to use."
            )
            lines.append("")
        if ablation.get("latency_warm"):
            lines.append("### Adult TabICL latency after burn-in")
            lines.append("")
            lines.append(
                "Comprehensive TabICL Adult `latency_s` mixed a cold first seed (~1.3s) with later "
                "~0.15s. These runs use 3 warmups plus an untimed 1000-row burn-in."
            )
            lines.append("")
            adult_main = [
                r
                for r in (summary["by_dataset"].get("adult") or [])
                if r.get("model") in {"tabicl", "sap-rpt"}
            ]
            _append_model_table(lines, adult_main + list(ablation.get("latency_warm") or []))
            lines.append(
                "Takeaway: fair TabICL Adult matched-n latency is **0.199 ± 0.005s**, not 0.54s. "
                "SAP is still ~80× slower at n=1000 and ~200× on the full 14.6k test."
            )
            lines.append("")

    lines.extend(
        [
            "## How to read this",
            "",
            "- Mixed-type tests: `credit-g`, full Ames (~2930 rows), `adult`. Numeric control: California.",
            "- Ames is **not** OpenML 531 (Boston) and **not** Kaggle-train-only `house_prices` (1460).",
            "- SAP `bagging=8` only applies when n_train >= max_context_size. Ames uses `max_context_size=2048` so bagging can engage; Adult keeps 8192.",
            "- `latency_s` is matched (~1000 test rows after warmup / burn-in). Adult full-test time is `predict_full_s`.",
            "- Ablations keep the same splits: Ames bagging=1, name/cell destruction, credit-g 512×8 bagging, TabPFN, California, Adult TabICL burn-in.",
            "- TabPFN 8.4.0 on the cluster needs `TABPFN_TOKEN`; those three runs are `TabPFNLicenseError`.",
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
    raw_dirs: Path | list[Path],
    summary_path: Path,
    findings_path: Path | None = None,
    fig_dir: Path | None = None,
) -> dict[str, Any]:
    if isinstance(raw_dirs, Path):
        dirs = [raw_dirs]
    else:
        dirs = list(raw_dirs)
    runs = load_runs(*dirs)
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
