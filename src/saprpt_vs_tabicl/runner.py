from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import traceback
from typing import Any

import numpy as np
import pandas as pd

from saprpt_vs_tabicl.config import ExperimentConfig
from saprpt_vs_tabicl.data import LoadedDataset, load_dataset, n_categorical
from saprpt_vs_tabicl.metrics import classification_metrics, regression_metrics
from saprpt_vs_tabicl.models import ADAPTERS
from saprpt_vs_tabicl.models.base import ModelAdapter
from saprpt_vs_tabicl.models.catboost_model import CatBoostAdapter, CatBoostTunedAdapter
from saprpt_vs_tabicl.models.sap_rpt import SapRptAdapter
from saprpt_vs_tabicl.models.tabicl import TabiclAdapter
from saprpt_vs_tabicl.models.tabicl_skrub import TabiclSkrubAdapter
from saprpt_vs_tabicl.profile import ProfileStats, current_device, peak_cuda_bytes, reset_cuda_peak, timed
from saprpt_vs_tabicl.splits import split_dataset


def _json_ready(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def write_run(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_ready) + "\n")


def _build_adapter(model_name: str, dataset: LoadedDataset, cfg: ExperimentConfig, **overrides) -> ModelAdapter:
    if model_name == "sap":
        return SapRptAdapter(
            dataset.task,
            cfg.sap,
            context_size=overrides.get("context_size"),
            degraded=bool(overrides.get("degraded", False)),
        )
    if model_name == "tabicl":
        return TabiclAdapter(dataset.task, cfg.tabicl, n_estimators=overrides.get("n_estimators"))
    if model_name == "tabicl_skrub":
        return TabiclSkrubAdapter(dataset.task, cfg.tabicl, n_estimators=overrides.get("n_estimators"))
    if model_name == "catboost":
        return CatBoostAdapter(dataset.task, cfg.catboost, seed=cfg.seed)
    if model_name == "catboost_tuned":
        return CatBoostTunedAdapter(dataset.task, cfg.catboost, seed=cfg.seed)
    raise KeyError(f"Unknown model {model_name!r}")


def _score(dataset: LoadedDataset, y_test: pd.Series, preds: np.ndarray, proba) -> dict[str, Any]:
    if dataset.task == "classification":
        return classification_metrics(y_test, preds, proba)
    return regression_metrics(y_test, preds)


def _is_oom(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return "out of memory" in text or "cuda oom" in text


def _infer(adapter: ModelAdapter, dataset: LoadedDataset, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
    preds = adapter.predict(frame)
    proba = adapter.predict_proba(frame) if dataset.task == "classification" else None
    return preds, proba


def run_one(
    *,
    model_name: str,
    dataset_name: str,
    cfg: ExperimentConfig,
    out_dir: Path,
    tag: str | None = None,
    skip_existing: bool = False,
    **overrides,
) -> dict[str, Any]:
    cfg = cfg.for_dataset(dataset_name)
    stem = tag or f"{dataset_name}__{model_name}__seed{cfg.seed}"
    out_path = out_dir / f"{stem}.json"
    if skip_existing and out_path.exists():
        return json.loads(out_path.read_text())

    dataset = load_dataset(dataset_name)
    X_train, X_test, y_train, y_test = split_dataset(
        dataset,
        seed=cfg.seed,
        test_size=cfg.test_size,
        context_cap=overrides.get("context_cap", cfg.context_cap),
    )
    adapter = _build_adapter(model_name, dataset, cfg, **overrides)
    stats = ProfileStats(device=current_device())
    payload: dict[str, Any] = {
        "status": "ok",
        "protocol": cfg.protocol,
        "model": adapter.name,
        "model_key": model_name,
        "dataset": dataset.name,
        "dataset_source": dataset.source,
        "task": dataset.task,
        "semantic": dataset.semantic,
        "n_categorical": n_categorical(X_train),
        "seed": cfg.seed,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features": int(X_train.shape[1]),
        "fit_kind": adapter.fit_kind,
        "constructor": adapter.constructor_kwargs(),
        "tag": tag,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "error": None,
        "degraded": False,
        "n_test_latency": int(cfg.n_test_latency),
    }

    def _fail(exc: BaseException, degraded: bool = False) -> dict[str, Any]:
        payload["status"] = "error"
        payload["degraded"] = degraded
        payload["error"] = f"{type(exc).__name__}: {exc}"
        payload["traceback"] = traceback.format_exc()
        payload["profile"] = stats.as_dict()
        payload["constructor"] = adapter.constructor_kwargs()
        write_run(out_path, payload)
        return payload

    try:
        reset_cuda_peak()
        with timed() as load_box:
            adapter.ensure_loaded()
        stats.load_s = load_box[0]
        with timed() as fit_box:
            adapter.fit(X_train, y_train)
        stats.fit_s = fit_box[0]
        if model_name == "sap" and getattr(adapter, "_estimator", None) is not None:
            estimator = adapter._estimator
            payload["constructor"]["bagging_requested"] = cfg.sap.bagging
            try:
                payload["constructor"]["bagging_effective"] = int(estimator.bagging_number)
            except Exception:
                payload["constructor"]["bagging_effective"] = None
        n_warm = max(1, min(int(cfg.warmup_rows), len(X_test)))
        with timed() as warm_box:
            _infer(adapter, dataset, X_test.iloc[:n_warm])
        stats.warmup_s = warm_box[0]
        n_lat = max(1, min(int(cfg.n_test_latency), len(X_test)))
        with timed() as lat_box:
            _infer(adapter, dataset, X_test.iloc[:n_lat])
        stats.latency_s = lat_box[0]
        stats.latency_n = n_lat
        stats.predict_s = stats.latency_s
        with timed() as full_box:
            preds, proba = _infer(adapter, dataset, X_test)
        stats.predict_full_s = full_box[0]
        stats.peak_cuda_bytes = peak_cuda_bytes()
        payload["constructor"] = adapter.constructor_kwargs()
        if model_name == "sap" and getattr(adapter, "_estimator", None) is not None:
            payload["constructor"]["bagging_requested"] = cfg.sap.bagging
            try:
                payload["constructor"]["bagging_effective"] = int(adapter._estimator.bagging_number)
            except Exception:
                payload["constructor"]["bagging_effective"] = None
        payload["metrics"] = _score(dataset, y_test, preds, proba)
        payload["profile"] = stats.as_dict()
        payload["predict_rows_per_s"] = round(n_lat / max(stats.latency_s, 1e-9), 2)
        write_run(out_path, payload)
        return payload
    except Exception as exc:  # noqa: BLE001 - we persist the failure
        if (
            model_name == "sap"
            and _is_oom(exc)
            and adapter.context_size != cfg.sap.oom_fallback_context
        ):
            fallback = run_one(
                model_name=model_name,
                dataset_name=dataset_name,
                cfg=cfg,
                out_dir=out_dir,
                tag=f"{stem}__degraded{cfg.sap.oom_fallback_context}",
                context_size=cfg.sap.oom_fallback_context,
                degraded=True,
                context_cap=cfg.sap.oom_fallback_context,
                skip_existing=skip_existing,
            )
            fallback["degraded"] = True
            fallback["fallback_from"] = adapter.context_size
            return fallback
        return _fail(exc)


def run_benchmark(
    cfg: ExperimentConfig,
    models: list[str],
    out_dir: Path,
    skip_existing: bool = False,
) -> list[dict[str, Any]]:
    results = []
    for model_name in models:
        if model_name not in ADAPTERS:
            raise KeyError(f"Unknown model {model_name!r}. Known: {sorted(ADAPTERS)}")
        for seed in cfg.seeds:
            seeded = cfg.with_seed(seed)
            for dataset_name in cfg.datasets:
                if model_name == "tabicl_skrub" and dataset_name not in cfg.skrub_datasets:
                    continue
                result = run_one(
                    model_name=model_name,
                    dataset_name=dataset_name,
                    cfg=seeded,
                    out_dir=out_dir,
                    skip_existing=skip_existing,
                )
                profile = result.get("profile") or {}
                ctor = result.get("constructor") or {}
                print(
                    f"done seed={result.get('seed')} {result.get('dataset')} "
                    f"{result.get('model')} {result.get('status')} "
                    f"n_train={result.get('n_train')} n_feat={result.get('n_features')} "
                    f"n_cat={result.get('n_categorical')} "
                    f"bagging={ctor.get('bagging_effective')} "
                    f"latency_s={profile.get('latency_s')} n={profile.get('latency_n')} "
                    f"degraded={result.get('degraded')}",
                    flush=True,
                )
                results.append(result)
    return results


def run_context_sweep(
    cfg: ExperimentConfig,
    model_name: str,
    out_dir: Path,
    skip_existing: bool = False,
) -> list[dict[str, Any]]:
    results = []
    dataset_name = cfg.sweep.dataset
    seeded = cfg.with_seed(cfg.seed)
    if model_name == "sap":
        for size in cfg.sweep.sap_context_sizes:
            result = run_one(
                model_name="sap",
                dataset_name=dataset_name,
                cfg=seeded,
                out_dir=out_dir,
                tag=f"{dataset_name}__sap__ctx{size}__seed{seeded.seed}",
                context_size=size,
                context_cap=size,
                skip_existing=skip_existing,
            )
            print(f"done {result.get('tag')} {result.get('status')}", flush=True)
            results.append(result)
    elif model_name == "tabicl":
        for n_est in cfg.sweep.tabicl_n_estimators:
            result = run_one(
                model_name="tabicl",
                dataset_name=dataset_name,
                cfg=seeded,
                out_dir=out_dir,
                tag=f"{dataset_name}__tabicl__est{n_est}__seed{seeded.seed}",
                n_estimators=n_est,
                skip_existing=skip_existing,
            )
            print(f"done {result.get('tag')} {result.get('status')}", flush=True)
            results.append(result)
    else:
        raise KeyError("context sweep supports sap and tabicl only")
    return results
