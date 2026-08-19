# Findings

Pretrained-ICL comparison. Foundation-model weights were **not** trained here.
`fit()` for SAP-RPT and TabICL only stores context (`fit_kind: context_store`).
CatBoost is a 500-iteration CPU control.

**Protocol `full`:** seeds `{42, 123, 7}`, context cap 8192, SAP
`max_context_size=8192` / `bagging=8` (SAP itself drops bagging to 1 when
`n_train < 8192`), TabICL `n_estimators=8`, `kv_cache=True`. FlashAttention
was not present. **42/42 ok**, nothing `degraded`. Wall clock ~16 min on two
existing OpenShift H100s. v1 (2048/bagging=1, OpenML 531-as-Ames) is in
`docs/findings_v1.md`.

## Headline

On **real mixed-type tables**, TabICL (or CatBoost) matches or beats SAP-RPT
at this setting, at a much lower predict cost.

| Dataset | Type | Winner (primary) | SAP vs winner | SAP predict vs TabICL |
| --- | --- | --- | --- | --- |
| `ames_housing` (OpenML `house_prices`, 79 cols / 43 cat) | mixed regression | **TabICL** R² 0.927 ± 0.011 | SAP 0.896 ± 0.015 | ~9× slower |
| `credit-g` | mixed classification | **TabICL** AUC 0.784 ± 0.010 | SAP 0.770 ± 0.009 | ~50× slower (warm ~20×) |
| `adult` (8192 context, SAP bagging=8) | mixed classification | **CatBoost** AUC 0.923 ± 0.001 (TabICL 0.922) | SAP 0.917 ± 0.000 | ~200× slower (245s vs 1.2s) |
| `california_housing` (8192, bagging=8) | numeric regression | **TabICL** R² 0.870 ± 0.006 | SAP 0.868 ± 0.008 (tie within noise) | ~46× slower |

The v1 “SAP wins OpenML 531” result does **not** survive a real Ames table.
OpenML 531 is 13 numeric columns; `house_prices` is 79 columns with 43
categorical names/cells, which is the semantic test SAP-RPT is built for.
TabICL wins that test here.

SAP bagging=8 **did** engage on Adult and California (`n_train=8192`). It
did not on credit-g (700) or Ames (1022). That is SAP’s own estimator
behavior, logged as `bagging_effective`.

Runs: 42 ok / 0 error / 42 total.

## Matched-context results (mean ± std over seeds)

### adult (classification)

- source `openml:1590`; n_features=14; n_categorical=8; n_train / n_test (first run): 8192 / 14653; semantic=True
- Primary metric: `roc_auc`

| model | n | primary mean±std | fit_s | predict_s | peak_cuda_GiB | notes |
| --- | --- | --- | --- | --- | --- | --- |
| catboost-default | 3 | 0.9226 ± 0.0009 | 2.4235 ± 0.0358 | 0.0771 ± 0.0012 | 0.0320 | supervised_train |
| sap-rpt | 3 | 0.9174 ± 0.0001 | 2.9579 ± 0.1081 | 245.4659 ± 3.0546 | 3.4330 | context_store |
| tabicl | 3 | 0.9218 ± 0.0006 | 1.8119 ± 0.7846 | 1.2044 ± 0.9464 | 4.7027 ± 0.0006 | context_store |

Per-seed:

| seed | model | status | primary | fit_s | predict_s | peak_cuda_GiB |
| --- | --- | --- | --- | --- | --- | --- |
| 7 | catboost-default | ok | 0.9236 | 2.4083 | 0.0780 | 0.0320 |
| 7 | sap-rpt | ok | 0.9174 | 2.8434 | 243.5612 | 3.4330 |
| 7 | tabicl | ok | 0.9225 | 1.3589 | 0.6583 | 4.7030 |
| 42 | catboost-default | ok | 0.9224 | 2.4644 | 0.0757 | 0.0320 |
| 42 | sap-rpt | ok | 0.9174 | 2.9722 | 248.9892 | 3.4330 |
| 42 | tabicl | ok | 0.9215 | 2.7179 | 2.2972 | 4.7020 |
| 123 | catboost-default | ok | 0.9219 | 2.3977 | 0.0776 | 0.0320 |
| 123 | sap-rpt | ok | 0.9175 | 3.0582 | 243.8472 | 3.4330 |
| 123 | tabicl | ok | 0.9215 | 1.3590 | 0.6576 | 4.7030 |

### ames_housing (regression)

- source `openml:house_prices`; n_features=79; n_categorical=43; n_train / n_test (first run): 1022 / 438; semantic=True
- Primary metric: `r2`

| model | n | primary mean±std | fit_s | predict_s | peak_cuda_GiB | notes |
| --- | --- | --- | --- | --- | --- | --- |
| catboost-default | 3 | 0.8900 ± 0.0256 | 3.9500 ± 0.1230 | 0.0142 ± 0.0008 | 0.0320 | supervised_train |
| sap-rpt | 3 | 0.8962 ± 0.0154 | 3.0363 ± 0.0869 | 4.7438 ± 4.1651 | 2.8450 | context_store |
| tabicl | 3 | 0.9272 ± 0.0109 | 2.0337 ± 0.8234 | 0.5253 ± 0.6967 | 1.4573 ± 0.0006 | context_store |

Per-seed:

| seed | model | status | primary | fit_s | predict_s | peak_cuda_GiB |
| --- | --- | --- | --- | --- | --- | --- |
| 7 | catboost-default | ok | 0.8613 | 3.9832 | 0.0151 | 0.0320 |
| 7 | sap-rpt | ok | 0.8790 | 3.1365 | 2.3554 | 2.8450 |
| 7 | tabicl | ok | 0.9154 | 1.5547 | 0.1255 | 1.4580 |
| 42 | catboost-default | ok | 0.9104 | 3.8138 | 0.0136 | 0.0320 |
| 42 | sap-rpt | ok | 0.9009 | 2.9908 | 9.5532 | 2.8450 |
| 42 | tabicl | ok | 0.9369 | 2.9845 | 1.3297 | 1.4570 |
| 123 | catboost-default | ok | 0.8983 | 4.0530 | 0.0140 | 0.0320 |
| 123 | sap-rpt | ok | 0.9086 | 2.9817 | 2.3227 | 2.8450 |
| 123 | tabicl | ok | 0.9292 | 1.5620 | 0.1206 | 1.4570 |

### california_housing (regression)

- source `sklearn:california_housing`; n_features=8; n_categorical=0; n_train / n_test (first run): 8192 / 6192; semantic=False
- Primary metric: `r2`

| model | n | primary mean±std | fit_s | predict_s | peak_cuda_GiB | notes |
| --- | --- | --- | --- | --- | --- | --- |
| catboost-default | 3 | 0.8387 ± 0.0036 | 0.5172 ± 0.0038 | 0.0021 ± 0.0003 | 0.0320 | supervised_train |
| sap-rpt | 3 | 0.8684 ± 0.0075 | 2.8468 ± 0.2994 | 22.9981 ± 0.9472 | 2.2860 | context_store |
| tabicl | 3 | 0.8703 ± 0.0064 | 1.5468 ± 0.6201 | 0.4965 ± 0.6149 | 2.5190 | context_store |

Per-seed:

| seed | model | status | primary | fit_s | predict_s | peak_cuda_GiB |
| --- | --- | --- | --- | --- | --- | --- |
| 7 | catboost-default | ok | 0.8370 | 0.5192 | 0.0019 | 0.0320 |
| 7 | sap-rpt | ok | 0.8606 | 2.8132 | 22.5547 | 2.2860 |
| 7 | tabicl | ok | 0.8647 | 1.1883 | 0.1391 | 2.5190 |
| 42 | catboost-default | ok | 0.8363 | 0.5197 | 0.0025 | 0.0320 |
| 42 | sap-rpt | ok | 0.8693 | 3.1616 | 24.0856 | 2.2860 |
| 42 | tabicl | ok | 0.8689 | 2.2628 | 1.2065 | 2.5190 |
| 123 | catboost-default | ok | 0.8429 | 0.5128 | 0.0019 | 0.0320 |
| 123 | sap-rpt | ok | 0.8755 | 2.5656 | 22.3539 | 2.2860 |
| 123 | tabicl | ok | 0.8773 | 1.1892 | 0.1438 | 2.5190 |

### credit-g (classification)

- source `openml:31`; n_features=20; n_categorical=13; n_train / n_test (first run): 700 / 300; semantic=True
- Primary metric: `roc_auc`

| model | n | primary mean±std | fit_s | predict_s | peak_cuda_GiB | notes |
| --- | --- | --- | --- | --- | --- | --- |
| catboost-default | 3 | 0.7784 ± 0.0161 | 1.3506 ± 0.1940 | 0.0122 ± 0.0006 | 0.0320 | supervised_train |
| sap-rpt | 3 | 0.7704 ± 0.0086 | 3.9797 ± 0.9290 | 3.6544 ± 3.4497 | 0.8497 ± 0.0006 | context_store |
| tabicl | 3 | 0.7844 ± 0.0101 | 1.2445 ± 0.2238 | 0.0762 ± 0.0016 | 0.7033 ± 0.0006 | context_store |

Per-seed:

| seed | model | status | primary | fit_s | predict_s | peak_cuda_GiB |
| --- | --- | --- | --- | --- | --- | --- |
| 7 | catboost-default | ok | 0.7641 | 1.4379 | 0.0129 | 0.0320 |
| 7 | sap-rpt | ok | 0.7636 | 3.2623 | 1.7084 | 0.8500 |
| 7 | tabicl | ok | 0.7732 | 1.2540 | 0.0762 | 0.7040 |
| 42 | catboost-default | ok | 0.7958 | 1.1283 | 0.0120 | 0.0320 |
| 42 | sap-rpt | ok | 0.7675 | 5.0291 | 7.6375 | 0.8490 |
| 42 | tabicl | ok | 0.7929 | 1.4633 | 0.0778 | 0.7030 |
| 123 | catboost-default | ok | 0.7753 | 1.4857 | 0.0118 | 0.0320 |
| 123 | sap-rpt | ok | 0.7801 | 3.6478 | 1.6174 | 0.8500 |
| 123 | tabicl | ok | 0.7872 | 1.0161 | 0.0747 | 0.7030 |

## Context / ensemble sweep

| tag | status | primary | fit_s | predict_s | peak_cuda_GiB |
| --- | --- | --- | --- | --- | --- |
| credit-g__sap__ctx2048__seed42 | ok | 0.7675 | 2.5973 | 2.2677 | 0.8500 |
| credit-g__sap__ctx512__seed42 | ok | 0.7610 | 5.0101 | 16.7250 | 0.7650 |
| credit-g__sap__ctx8192__seed42 | ok | 0.7675 | 2.6948 | 1.6022 | 0.8500 |
| credit-g__tabicl__est1__seed42 | ok | 0.7914 | 1.4027 | 0.0396 | 0.2390 |
| credit-g__tabicl__est4__seed42 | ok | 0.7924 | 1.0481 | 0.0605 | 0.4240 |
| credit-g__tabicl__est8__seed42 | ok | 0.7929 | 1.1072 | 0.0732 | 0.7030 |

## How to read this

- Mixed-type tests: `credit-g`, `ames_housing` (OpenML `house_prices`, 1460×79), `adult`.
- Numeric control: `california_housing`. The v1 “Ames” run was OpenML 531 (Boston, 13 numeric cols) and is archived as `docs/findings_v1.md`.
- SAP `bagging=8` only applies when n_train >= max_context_size; smaller tables drop to bagging 1 inside the OSS estimator. Adult and California used bagging 8; credit-g and Ames used 1.
- First-seed SAP predict times include MiniLM warmup (Ames seed 42 9.6s vs later ~2.3s). Prefer mean±std.
- Latency and peak CUDA memory are first-class results. Adult SAP at 8192/8 is ~4 minutes per predict pass.
- Not TabArena or CARTE. Three seeds, four tables, pretrained inference only.

