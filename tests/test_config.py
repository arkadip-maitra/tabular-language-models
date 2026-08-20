from pathlib import Path

from saprpt_vs_tabicl.config import ExperimentConfig
from saprpt_vs_tabicl.runner import iter_ablation_jobs

ROOT = Path(__file__).resolve().parents[1]


def test_comprehensive_ames_uses_2048_context_for_bagging() -> None:
    cfg = ExperimentConfig.from_yaml(ROOT / "configs/comprehensive.yaml")
    ames = cfg.for_dataset("ames_housing")
    adult = cfg.for_dataset("adult")
    assert ames.sap.max_context_size == 2048
    assert ames.sap.bagging == 8
    assert adult.sap.max_context_size == 8192
    assert cfg.n_test_latency == 1000
    assert "adult" not in cfg.skrub_datasets
    assert "ames_housing" in cfg.skrub_datasets


def test_ablation_config_enables_warmup_burn_in() -> None:
    cfg = ExperimentConfig.from_yaml(ROOT / "configs/ablation.yaml")
    assert cfg.protocol == "ablation"
    assert cfg.warmup_rounds == 3
    assert cfg.latency_burn_in is True
    assert cfg.for_dataset("ames_housing").sap.bagging == 8
    assert cfg.for_dataset("ames_housing").sap.max_context_size == 2048


def test_ablation_job_counts() -> None:
    cfg = ExperimentConfig.from_yaml(ROOT / "configs/ablation.yaml")
    sap = iter_ablation_jobs("sap", cfg)
    other = iter_ablation_jobs("other", cfg)
    assert len(sap) == 27
    assert len(other) == 48
    assert any(j["tag"].endswith("bag1__seed42") for j in sap)
    assert any("tabpfn" in j["tag"] for j in other)
    assert any("__warm__" in j["tag"] for j in other)
