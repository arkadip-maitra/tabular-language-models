from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml


def _from_dict(cls, raw: dict[str, Any] | None):
    data = raw or {}
    allowed = set(cls.__dataclass_fields__)
    return cls(**{key: value for key, value in data.items() if key in allowed})


@dataclass
class SapConfig:
    max_context_size: int = 2048
    bagging: int = 1
    test_chunk_size: int = 1000
    oom_fallback_context: int = 512


@dataclass
class TabiclConfig:
    n_estimators: int = 4
    kv_cache: bool = True


@dataclass
class CatboostConfig:
    iterations: int = 200
    verbose: bool = False
    allow_writing_files: bool = False
    val_frac: float = 0.2
    grid_depths: list[int] = field(default_factory=lambda: [4, 6, 8])
    grid_learning_rates: list[float] = field(default_factory=lambda: [0.03, 0.1])


@dataclass
class SweepConfig:
    dataset: str = "credit-g"
    sap_context_sizes: list[int] = field(default_factory=lambda: [512, 2048])
    tabicl_n_estimators: list[int] = field(default_factory=lambda: [1, 4])


@dataclass
class ExperimentConfig:
    seed: int = 42
    seeds: list[int] = field(default_factory=lambda: [42])
    test_size: float = 0.3
    context_cap: int = 2048
    n_test_latency: int = 1000
    warmup_rows: int = 8
    warmup_rounds: int = 1
    latency_burn_in: bool = False
    out_dir: str = "results/raw"
    protocol: str = "default"
    datasets: list[str] = field(default_factory=lambda: ["credit-g", "ames_housing", "california_housing"])
    skrub_datasets: list[str] = field(default_factory=lambda: ["credit-g", "ames_housing"])
    tabpfn_datasets: list[str] = field(default_factory=lambda: ["credit-g"])
    dataset_overrides: dict[str, Any] = field(default_factory=dict)
    sap: SapConfig = field(default_factory=SapConfig)
    tabicl: TabiclConfig = field(default_factory=TabiclConfig)
    catboost: CatboostConfig = field(default_factory=CatboostConfig)
    sweep: SweepConfig = field(default_factory=SweepConfig)

    def with_seed(self, seed: int) -> "ExperimentConfig":
        return replace(self, seed=seed)

    def for_dataset(self, dataset_name: str) -> "ExperimentConfig":
        raw = self.dataset_overrides.get(dataset_name) or {}
        if not raw:
            return self
        sap_raw = raw.get("sap") or {}
        tabicl_raw = raw.get("tabicl") or {}
        cat_raw = raw.get("catboost") or {}
        return replace(
            self,
            context_cap=int(raw.get("context_cap", self.context_cap)),
            n_test_latency=int(raw.get("n_test_latency", self.n_test_latency)),
            sap=_from_dict(SapConfig, {**self.sap.__dict__, **sap_raw}) if sap_raw else self.sap,
            tabicl=_from_dict(TabiclConfig, {**self.tabicl.__dict__, **tabicl_raw}) if tabicl_raw else self.tabicl,
            catboost=_from_dict(CatboostConfig, {**self.catboost.__dict__, **cat_raw}) if cat_raw else self.catboost,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        raw: dict[str, Any] = yaml.safe_load(Path(path).read_text()) or {}
        models = raw.get("models") or {}
        sap_raw = models.get("sap") or {}
        tabicl_raw = models.get("tabicl") or {}
        cat_raw = models.get("catboost") or {}
        sweep_raw = raw.get("sweep") or {}
        seed = int(raw.get("seed", 42))
        seeds = [int(s) for s in (raw.get("seeds") or [seed])]
        return cls(
            seed=seed,
            seeds=seeds,
            test_size=float(raw.get("test_size", 0.3)),
            context_cap=int(raw.get("context_cap", 2048)),
            n_test_latency=int(raw.get("n_test_latency", 1000)),
            warmup_rows=int(raw.get("warmup_rows", 8)),
            warmup_rounds=int(raw.get("warmup_rounds", 1)),
            latency_burn_in=bool(raw.get("latency_burn_in", False)),
            out_dir=str(raw.get("out_dir", "results/raw")),
            protocol=str(raw.get("protocol", Path(path).stem)),
            datasets=list(raw.get("datasets") or ["credit-g", "ames_housing", "california_housing"]),
            skrub_datasets=list(raw.get("skrub_datasets") or ["credit-g", "ames_housing"]),
            tabpfn_datasets=list(raw.get("tabpfn_datasets") or ["credit-g"]),
            dataset_overrides=dict(raw.get("dataset_overrides") or {}),
            sap=_from_dict(SapConfig, sap_raw),
            tabicl=_from_dict(TabiclConfig, tabicl_raw),
            catboost=_from_dict(CatboostConfig, cat_raw),
            sweep=_from_dict(SweepConfig, sweep_raw),
        )
