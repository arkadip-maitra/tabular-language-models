from pathlib import Path

from saprpt_vs_tabicl.config import ExperimentConfig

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
