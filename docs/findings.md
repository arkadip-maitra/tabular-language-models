# Findings

Pretrained-ICL comparison. Foundation-model weights were **not** trained here.
`fit()` for SAP-RPT and TabICL only stores context. CatBoost is a tree control.

Protocol(s): `comprehensive`. Runs: 42 ok / 0 error / 42 total.

Latency is **matched** (`latency_s` on `min(n_test, 1000)` after warmup).
Quality uses the **full** test set (`predict_full_s`). MiniLM / checkpoint construct is `load_s`.

## Headline

On **full Ames** (~2930 rows, 79 cols / 43 categorical, SAP `max_context_size=2048` so **bagging=8** engages), SAP-RPT wins R² and is the most stable. That result did **not** appear on Kaggle-train Ames (1460 rows, bagging forced to 1). See `docs/findings_full.md`.

| Dataset | Winner (primary) | SAP | Cost note |
| --- | --- | --- | --- |
| `ames_housing` (ISU 2930×79, bagging=8) | **SAP-RPT** R² 0.936 ± 0.001 | beats CatBoost 0.928, TabICL+skrub 0.931, TabICL 0.926 | matched latency ~21s vs TabICL ~0.5s |
| `credit-g` | **TabICL** AUC 0.784 ± 0.010 | SAP 0.770 ± 0.009 | TabICL+skrub does not help (0.776) |
| `adult` (8192 / bagging=8) | **CatBoost-tuned** AUC 0.923 ± 0.001 | SAP 0.917 ± 0.000 | matched n=1000: SAP ~16.5s vs TabICL ~0.5s vs CatBoost ~0.01s. Full 14.6k test still ~245s for SAP |

Tiny CatBoost tuning did not beat the 500-iteration default on Ames or credit-g. Semantic MiniLM + bagging=8 is the Ames story; cost is still the Adult story.

## Matched-context results (mean ± std over seeds)

### adult (classification)

- source `openml:1590`; n_features=14; n_categorical=8; n_train / n_test (first run): 8192 / 14653; latency_n=1000; semantic=True
- Primary metric: `roc_auc`

| model | n | primary mean±std | load_s | fit_s | warmup_s | latency_s | predict_full_s | peak_cuda_GiB | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| catboost-default | 3 | 0.9225 ± 0.0005 | 0.0000 | 2.3734 ± 0.1214 | 0.0070 ± 0.0002 | 0.0134 ± 0.0007 | 0.0795 ± 0.0062 | 0.0320 | supervised_train |
| catboost-tuned | 3 | 0.9229 ± 0.0006 | 0.0000 | 16.6070 ± 0.9357 | 0.0067 ± 0.0004 | 0.0135 ± 0.0010 | 0.0770 ± 0.0027 | 0.0320 | supervised_train |
| sap-rpt | 3 | 0.9174 ± 0.0001 | 3.1111 ± 0.3054 | 0.0212 ± 0.0017 | 16.2634 ± 2.5287 | 16.4981 ± 0.4098 | 244.6824 ± 0.9048 | 3.4330 | context_store, bagging_effective=8 |
| tabicl | 3 | 0.9218 ± 0.0006 | 0.0000 | 1.7666 ± 0.7981 | 0.4582 ± 0.6357 | 0.5442 ± 0.6235 | 1.2441 ± 0.9533 | 4.7027 ± 0.0006 | context_store |

Per-seed:

| seed | model | status | primary | load_s | fit_s | latency_s | predict_full_s | peak_cuda_GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7 | catboost-default | ok | 0.9231 | 0.0000 | 2.5083 | 0.0140 | 0.0865 | 0.0320 |
| 7 | catboost-tuned | ok | 0.9232 | 0.0000 | 16.0513 | 0.0130 | 0.0753 | 0.0320 |
| 7 | sap-rpt | ok | 0.9174 | 2.8687 | 0.0213 | 16.2609 | 244.0208 | 3.4330 |
| 7 | tabicl | ok | 0.9225 | 0.0000 | 1.2956 | 0.1506 | 0.7035 | 4.7030 |
| 42 | catboost-default | ok | 0.9224 | 0.0000 | 2.3389 | 0.0126 | 0.0746 | 0.0320 |
| 42 | catboost-tuned | ok | 0.9222 | 0.0000 | 17.6873 | 0.0146 | 0.0801 | 0.0320 |
| 42 | sap-rpt | ok | 0.9174 | 3.4541 | 0.0229 | 16.9713 | 245.7135 | 3.4330 |
| 42 | tabicl | ok | 0.9215 | 0.0000 | 2.6881 | 1.2631 | 2.3448 | 4.7020 |
| 123 | catboost-default | ok | 0.9221 | 0.0000 | 2.2729 | 0.0137 | 0.0775 | 0.0320 |
| 123 | catboost-tuned | ok | 0.9232 | 0.0000 | 16.0824 | 0.0128 | 0.0757 | 0.0320 |
| 123 | sap-rpt | ok | 0.9175 | 3.0105 | 0.0195 | 16.2621 | 244.3129 | 3.4330 |
| 123 | tabicl | ok | 0.9215 | 0.0000 | 1.3162 | 0.2188 | 0.6840 | 4.7030 |

### ames_housing (regression)

- source `https://jse.amstat.org/v19n3/decock/AmesHousing.txt`; n_features=79; n_categorical=43; n_train / n_test (first run): 2051 / 879; latency_n=879; semantic=True
- Primary metric: `r2`

| model | n | primary mean±std | load_s | fit_s | warmup_s | latency_s | predict_full_s | peak_cuda_GiB | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| catboost-default | 3 | 0.9280 ± 0.0020 | 0.0000 | 4.5128 ± 0.2292 | 0.0110 ± 0.0023 | 0.0165 ± 0.0010 | 0.0145 ± 0.0002 | 0.0320 | supervised_train |
| catboost-tuned | 3 | 0.9276 ± 0.0027 | 0.0000 | 33.7001 ± 2.2128 | 0.0100 ± 0.0009 | 0.0164 ± 0.0004 | 0.0142 ± 0.0002 | 0.0320 | supervised_train |
| sap-rpt | 3 | 0.9355 ± 0.0008 | 2.6603 ± 0.2024 | 0.0338 ± 0.0012 | 20.4102 ± 4.0479 | 20.9118 ± 0.7504 | 20.8161 ± 0.5687 | 5.2920 | context_store, bagging_effective=8 |
| tabicl | 3 | 0.9262 ± 0.0128 | 0.0000 | 2.1110 ± 0.8668 | 1.0330 ± 0.7545 | 0.5033 ± 0.6554 | 0.1262 ± 0.0042 | 2.7667 ± 0.0150 | context_store |
| tabicl-skrub | 3 | 0.9309 ± 0.0114 | 0.0000 | 5.8424 ± 0.0640 | 1.2213 ± 0.1856 | 1.2703 ± 0.0208 | 0.4516 ± 0.0052 | 8.9783 ± 0.0866 | context_store |

Per-seed:

| seed | model | status | primary | load_s | fit_s | latency_s | predict_full_s | peak_cuda_GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7 | catboost-default | ok | 0.9301 | 0.0000 | 4.7753 | 0.0176 | 0.0146 | 0.0320 |
| 7 | catboost-tuned | ok | 0.9303 | 0.0000 | 34.2445 | 0.0161 | 0.0142 | 0.0320 |
| 7 | sap-rpt | ok | 0.9348 | 2.8341 | 0.0352 | 20.4745 | 20.2913 | 5.2920 |
| 7 | tabicl | ok | 0.9224 | 0.0000 | 1.6058 | 0.1264 | 0.1307 | 2.7580 |
| 7 | tabicl-skrub | ok | 0.9296 | 0.0000 | 5.7691 | 1.2831 | 0.4462 | 8.9430 |
| 42 | catboost-default | ok | 0.9277 | 0.0000 | 4.4105 | 0.0163 | 0.0147 | 0.0320 |
| 42 | catboost-tuned | ok | 0.9249 | 0.0000 | 35.5899 | 0.0164 | 0.0143 | 0.0320 |
| 42 | sap-rpt | ok | 0.9353 | 2.7088 | 0.0331 | 21.7783 | 20.7366 | 5.2920 |
| 42 | tabicl | ok | 0.9157 | 0.0000 | 3.1119 | 1.2601 | 0.1224 | 2.7580 |
| 42 | tabicl-skrub | ok | 0.9202 | 0.0000 | 5.8709 | 1.2463 | 0.4520 | 8.9150 |
| 123 | catboost-default | ok | 0.9262 | 0.0000 | 4.3525 | 0.0157 | 0.0143 | 0.0320 |
| 123 | catboost-tuned | ok | 0.9277 | 0.0000 | 31.2659 | 0.0168 | 0.0140 | 0.0320 |
| 123 | sap-rpt | ok | 0.9364 | 2.4381 | 0.0331 | 20.4826 | 21.4203 | 5.2920 |
| 123 | tabicl | ok | 0.9405 | 0.0000 | 1.6152 | 0.1233 | 0.1256 | 2.7840 |
| 123 | tabicl-skrub | ok | 0.9429 | 0.0000 | 5.8873 | 1.2816 | 0.4566 | 9.0770 |

### credit-g (classification)

- source `openml:31`; n_features=20; n_categorical=13; n_train / n_test (first run): 700 / 300; latency_n=300; semantic=True
- Primary metric: `roc_auc`

| model | n | primary mean±std | load_s | fit_s | warmup_s | latency_s | predict_full_s | peak_cuda_GiB | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| catboost-default | 3 | 0.7763 ± 0.0205 | 0.0000 | 1.3236 ± 0.1712 | 0.0086 ± 0.0004 | 0.0114 ± 0.0001 | 0.0102 ± 0.0001 | 0.0320 | supervised_train |
| catboost-tuned | 3 | 0.7698 ± 0.0207 | 0.0000 | 12.0879 ± 1.0158 | 0.0088 ± 0.0003 | 0.0111 ± 0.0005 | 0.0099 ± 0.0005 | 0.0320 | supervised_train |
| sap-rpt | 3 | 0.7704 ± 0.0086 | 3.6143 ± 1.2694 | 0.0103 ± 0.0018 | 3.4830 ± 3.3380 | 1.7602 ± 0.3744 | 1.5139 ± 0.1021 | 0.8497 ± 0.0006 | context_store, bagging_effective=1 |
| tabicl | 3 | 0.7844 ± 0.0101 | 0.0343 ± 0.0594 | 1.1683 ± 0.1699 | 0.0729 ± 0.0080 | 0.0831 ± 0.0015 | 0.0824 ± 0.0004 | 0.7033 ± 0.0006 | context_store |
| tabicl-skrub | 3 | 0.7758 ± 0.0096 | 0.0000 ± 0.0001 | 1.9000 ± 0.8145 | 0.1521 ± 0.0052 | 0.1733 ± 0.0002 | 0.1749 ± 0.0024 | 1.4110 | context_store |

Per-seed:

| seed | model | status | primary | load_s | fit_s | latency_s | predict_full_s | peak_cuda_GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7 | catboost-default | ok | 0.7550 | 0.0000 | 1.4798 | 0.0113 | 0.0101 | 0.0320 |
| 7 | catboost-tuned | ok | 0.7480 | 0.0000 | 13.2451 | 0.0110 | 0.0104 | 0.0320 |
| 7 | sap-rpt | ok | 0.7636 | 3.1177 | 0.0110 | 1.5829 | 1.6215 | 0.8500 |
| 7 | tabicl | ok | 0.7732 | 0.0000 | 1.0674 | 0.0829 | 0.0826 | 0.7040 |
| 7 | tabicl-skrub | ok | 0.7662 | 0.0000 | 1.3719 | 0.1734 | 0.1725 | 1.4110 |
| 42 | catboost-default | ok | 0.7958 | 0.0000 | 1.1406 | 0.0115 | 0.0101 | 0.0320 |
| 42 | catboost-tuned | ok | 0.7892 | 0.0000 | 11.6749 | 0.0116 | 0.0094 | 0.0320 |
| 42 | sap-rpt | ok | 0.7675 | 5.0570 | 0.0117 | 2.1903 | 1.4183 | 0.8490 |
| 42 | tabicl | ok | 0.7929 | 0.1029 | 1.3645 | 0.0847 | 0.0826 | 0.7030 |
| 42 | tabicl-skrub | ok | 0.7853 | 0.0001 | 2.8381 | 0.1731 | 0.1751 | 1.4110 |
| 123 | catboost-default | ok | 0.7780 | 0.0000 | 1.3503 | 0.0113 | 0.0103 | 0.0320 |
| 123 | catboost-tuned | ok | 0.7723 | 0.0000 | 11.3436 | 0.0106 | 0.0099 | 0.0320 |
| 123 | sap-rpt | ok | 0.7801 | 2.6683 | 0.0083 | 1.5073 | 1.5020 | 0.8500 |
| 123 | tabicl | ok | 0.7872 | 0.0000 | 1.0730 | 0.0818 | 0.0819 | 0.7030 |
| 123 | tabicl-skrub | ok | 0.7759 | 0.0000 | 1.4901 | 0.1733 | 0.1772 | 1.4110 |

## How to read this

- Mixed-type tests: `credit-g`, full Ames (~2930 rows), `adult`.
- Ames is **not** OpenML 531 (Boston) and **not** Kaggle-train-only `house_prices` (1460).
- SAP `bagging=8` only applies when n_train >= max_context_size. Ames uses `max_context_size=2048` so bagging can engage; Adult keeps 8192.
- `latency_s` is matched (~1000 test rows after warmup). Adult full-test time is `predict_full_s`.
- `catboost-tuned` is a tiny depth/learning-rate grid on a train val split, then refit. `tabicl-skrub` is Ames + credit-g only.
- Not TabArena or CARTE. No foundation-model training.

