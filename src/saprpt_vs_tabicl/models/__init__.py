from saprpt_vs_tabicl.models.base import ModelAdapter
from saprpt_vs_tabicl.models.catboost_model import CatBoostAdapter, CatBoostTunedAdapter
from saprpt_vs_tabicl.models.sap_rpt import SapRptAdapter
from saprpt_vs_tabicl.models.tabicl import TabiclAdapter
from saprpt_vs_tabicl.models.tabicl_skrub import TabiclSkrubAdapter

ADAPTERS = {
    "sap": SapRptAdapter,
    "tabicl": TabiclAdapter,
    "catboost": CatBoostAdapter,
    "catboost_tuned": CatBoostTunedAdapter,
    "tabicl_skrub": TabiclSkrubAdapter,
}

__all__ = [
    "ADAPTERS",
    "ModelAdapter",
    "SapRptAdapter",
    "TabiclAdapter",
    "TabiclSkrubAdapter",
    "CatBoostAdapter",
    "CatBoostTunedAdapter",
]
