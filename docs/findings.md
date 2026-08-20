# Findings

Pretrained-ICL comparison. Foundation-model weights were **not** trained here.
`fit()` for SAP-RPT and TabICL only stores context. CatBoost is a tree control.

Protocol(s): `ablation, comprehensive`. Runs: 114 ok / 3 error / 117 total.

Latency is **matched** (`latency_s` on `min(n_test, 1000)` after warmup).
Quality uses the **full** test set (`predict_full_s`). MiniLM / checkpoint construct is `load_s`.

## Headline

On **full Ames** (ISU 2930×79, n_train=2051), SAP-RPT wins **mean R² and stability** (0.9355 ± 0.0008 vs TabICL 0.926 ± 0.013, CatBoost 0.928 ± 0.002, TabICL+skrub 0.931 ± 0.011). That did **not** appear on Kaggle-train Ames (1460 rows). See `docs/findings_full.md`.

Ablations on the **same 2051/879 splits** show the Ames edge is **neither bagging=8 nor MiniLM names/cells**:

- SAP `bagging=1` is R² **0.9353 ± 0.0008** (vs 0.9355 bag=8). Matched latency drops from ~21s to **2.65s**.
- Anonymizing columns (`col_000…`) or hashing categorical cells leaves SAP at **0.935–0.937**. CatBoost is invariant (category identity is preserved). English headers are not the win; **more rows vs 1460** is.
- **credit-g**: TabICL still wins (0.784 ± 0.010). SAP 512×8 bagging is 0.773 ± 0.006 vs 0.770 bag=1 — `bagging_effective=8` as intended, still below TabICL.
- **California** (numeric, 8192/8): TabICL 0.870 ± 0.006 vs SAP 0.868 ± 0.008 (tie); CatBoost 0.838 ± 0.006.
- **Adult** matched-n TabICL after 3 warmups + 1000-row burn-in is **0.20s**, not the comprehensive 0.54s mean (cold seed 42 was 1.26s). SAP remains ~16.5s / ~245s full test.
- **TabPFN** on credit-g did not score: `tabpfn` 8.4.0 needs a Prior Labs `TABPFN_TOKEN`. That is a license gate, not a model crash.

| Dataset | Winner (primary) | SAP | Cost note |
| --- | --- | --- | --- |
| `ames_housing` (ISU 2930×79) | **SAP-RPT** R² 0.936 ± 0.001 | beats CatBoost 0.928, TabICL+skrub 0.931, TabICL 0.926. bag=1 is the same R² | bag=8 ~21s; bag=1 ~2.6s; TabICL ~0.15s after burn-in |
| `credit-g` | **TabICL** AUC 0.784 ± 0.010 | SAP 0.770 ± 0.009; 512×8 bags 0.773 ± 0.006 | TabICL+skrub does not help (0.776) |
| `adult` (8192 / bagging=8) | **CatBoost-tuned** AUC 0.923 ± 0.001 | SAP 0.917 ± 0.000 | matched n=1000: SAP ~16.5s vs TabICL **0.20s** (warm) vs CatBoost ~0.01s. Full 14.6k test still ~245s for SAP |
| `california_housing` (8192 / 8) | **TabICL** R² 0.870 ± 0.006 | SAP 0.868 ± 0.008 (tie) | SAP ~3.3s vs TabICL ~0.05s vs CatBoost ~0.001s |

Tiny CatBoost tuning did not beat the 500-iteration default on Ames or credit-g. The Ames mean win is **not** every seed.
SAP wins Ames on **mean and stability**, not every split: seed 123 TabICL R² 0.9405 > SAP 0.9364.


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

## Ablations

Same 70/30 splits as the comprehensive matrix. Semantic transforms run **after** the split. `anonymize_columns` replaces names with `col_000…`. `hash_categoricals` replaces cell strings with stable hashes. `anonymize_and_hash` does both. Warmup is 3 short passes plus one untimed latency-sized burn-in.

### Ames bagging=1 vs bagging=8

Bagging=8 is the comprehensive SAP Ames run (n_train=2051 ≥ 2048). Bagging=1 is the same table/splits with SAP `bagging=1`.

- Primary metric: `r2`

| model | n | primary mean±std | load_s | fit_s | warmup_s | latency_s | predict_full_s | peak_cuda_GiB | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| catboost-default | 3 | 0.9280 ± 0.0020 | 0.0000 | 4.5128 ± 0.2292 | 0.0110 ± 0.0023 | 0.0165 ± 0.0010 | 0.0145 ± 0.0002 | 0.0320 | supervised_train |
| sap-rpt | 3 | 0.9355 ± 0.0008 | 2.6603 ± 0.2024 | 0.0338 ± 0.0012 | 20.4102 ± 4.0479 | 20.9118 ± 0.7504 | 20.8161 ± 0.5687 | 5.2920 | context_store, bagging_effective=8 |
| sap-rpt/bag1 | 3 | 0.9353 ± 0.0008 | 3.4344 ± 1.3488 | 0.0411 ± 0.0015 | 10.6785 ± 5.9126 | 2.6471 ± 0.0450 | 2.6342 ± 0.0620 | 5.2907 ± 0.0006 | context_store, bagging_effective=1 |
| tabicl | 3 | 0.9262 ± 0.0128 | 0.0000 | 2.1110 ± 0.8668 | 1.0330 ± 0.7545 | 0.5033 ± 0.6554 | 0.1262 ± 0.0042 | 2.7667 ± 0.0150 | context_store |
| tabicl-skrub | 3 | 0.9309 ± 0.0114 | 0.0000 | 5.8424 ± 0.0640 | 1.2213 ± 0.1856 | 1.2703 ± 0.0208 | 0.4516 ± 0.0052 | 8.9783 ± 0.0866 | context_store |

Per-seed:

| seed | model | tag | status | primary | latency_s | predict_full_s |
| --- | --- | --- | --- | --- | --- | --- |
| 7 | catboost-default |  | ok | 0.9301 | 0.0176 | 0.0146 |
| 7 | sap-rpt |  | ok | 0.9348 | 20.4745 | 20.2913 |
| 7 | sap-rpt | ames_housing__sap__bag1__seed7 | ok | 0.9346 | 2.6969 | 2.7042 |
| 7 | tabicl |  | ok | 0.9224 | 0.1264 | 0.1307 |
| 7 | tabicl-skrub |  | ok | 0.9296 | 1.2831 | 0.4462 |
| 42 | catboost-default |  | ok | 0.9277 | 0.0163 | 0.0147 |
| 42 | sap-rpt |  | ok | 0.9353 | 21.7783 | 20.7366 |
| 42 | sap-rpt | ames_housing__sap__bag1__seed42 | ok | 0.9352 | 2.6349 | 2.5864 |
| 42 | tabicl |  | ok | 0.9157 | 1.2601 | 0.1224 |
| 42 | tabicl-skrub |  | ok | 0.9202 | 1.2463 | 0.4520 |
| 123 | catboost-default |  | ok | 0.9262 | 0.0157 | 0.0143 |
| 123 | sap-rpt |  | ok | 0.9364 | 20.4826 | 21.4203 |
| 123 | sap-rpt | ames_housing__sap__bag1__seed123 | ok | 0.9362 | 2.6094 | 2.6120 |
| 123 | tabicl |  | ok | 0.9405 | 0.1233 | 0.1256 |
| 123 | tabicl-skrub |  | ok | 0.9429 | 1.2816 | 0.4566 |

Takeaway: bagging=8 does **not** move Ames R² (0.9355 vs 0.9353). It multiplies matched latency ~8×. The mean win over CatBoost/TabICL survives `bagging=1`.

### Ames semantics (names / cells)

Original-name rows are the comprehensive runs on the same splits. If MiniLM column/cell semantics were the Ames edge, destroying names or cells should drop SAP more than TabICL or CatBoost.

- Primary metric: `r2`

| model | n | primary mean±std | load_s | fit_s | warmup_s | latency_s | predict_full_s | peak_cuda_GiB | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| catboost-default | 3 | 0.9280 ± 0.0020 | 0.0000 | 4.5128 ± 0.2292 | 0.0110 ± 0.0023 | 0.0165 ± 0.0010 | 0.0145 ± 0.0002 | 0.0320 | supervised_train |
| catboost-default/anonymize_and_hash | 3 | 0.9280 ± 0.0020 | 0.0000 | 4.5313 ± 0.2407 | 0.0357 ± 0.0021 | 0.0203 ± 0.0008 | 0.0209 ± 0.0010 | 0.0320 | supervised_train |
| catboost-default/anonymize_columns | 3 | 0.9280 ± 0.0020 | 0.0000 | 4.1758 ± 0.4627 | 0.0281 ± 0.0008 | 0.0152 ± 0.0015 | 0.0150 ± 0.0006 | 0.0320 | supervised_train |
| catboost-default/hash_categoricals | 3 | 0.9280 ± 0.0020 | 0.0000 | 4.5622 ± 0.2578 | 0.0365 ± 0.0007 | 0.0215 ± 0.0009 | 0.0203 ± 0.0007 | 0.0320 | supervised_train |
| sap-rpt | 3 | 0.9355 ± 0.0008 | 2.6603 ± 0.2024 | 0.0338 ± 0.0012 | 20.4102 ± 4.0479 | 20.9118 ± 0.7504 | 20.8161 ± 0.5687 | 5.2920 | context_store, bagging_effective=8 |
| sap-rpt/anonymize_and_hash | 3 | 0.9366 ± 0.0010 | 3.0648 ± 0.3850 | 0.0436 ± 0.0009 | 49.2748 ± 0.8461 | 21.0536 ± 0.1073 | 21.2721 ± 0.2831 | 5.2910 | context_store, bagging_effective=8 |
| sap-rpt/anonymize_columns | 3 | 0.9354 ± 0.0010 | 2.6872 ± 0.1740 | 0.0388 ± 0.0008 | 50.2419 ± 1.9878 | 20.7640 ± 0.2106 | 21.0409 ± 0.1006 | 5.2910 | context_store, bagging_effective=8 |
| sap-rpt/hash_categoricals | 3 | 0.9364 ± 0.0006 | 2.8193 ± 0.2958 | 0.0450 ± 0.0008 | 52.6738 ± 4.2164 | 21.1816 ± 0.2773 | 21.2875 ± 0.0180 | 5.2910 | context_store, bagging_effective=8 |
| tabicl | 3 | 0.9262 ± 0.0128 | 0.0000 | 2.1110 ± 0.8668 | 1.0330 ± 0.7545 | 0.5033 ± 0.6554 | 0.1262 ± 0.0042 | 2.7667 ± 0.0150 | context_store |
| tabicl/anonymize_and_hash | 3 | 0.9273 ± 0.0121 | 0.0000 | 1.6486 ± 0.0868 | 0.5811 ± 0.0140 | 0.1388 ± 0.0226 | 0.1355 ± 0.0156 | 2.7660 ± 0.0156 | context_store |
| tabicl/anonymize_columns | 3 | 0.9262 ± 0.0128 | 0.0347 ± 0.0602 | 2.2076 ± 1.0496 | 1.4375 ± 0.7716 | 0.1470 ± 0.0203 | 0.1388 ± 0.0292 | 2.7663 ± 0.0153 | context_store |
| tabicl/hash_categoricals | 3 | 0.9273 ± 0.0121 | 0.0000 | 1.6460 ± 0.0422 | 0.5830 ± 0.0115 | 0.1425 ± 0.0302 | 0.1558 ± 0.0260 | 2.7660 ± 0.0156 | context_store |

Per-seed:

| seed | model | tag | status | primary | latency_s | predict_full_s |
| --- | --- | --- | --- | --- | --- | --- |
| 7 | catboost-default |  | ok | 0.9301 | 0.0176 | 0.0146 |
| 7 | catboost-default | ames_housing__catboost__anonymize_and_hash__seed7 | ok | 0.9301 | 0.0207 | 0.0201 |
| 7 | catboost-default | ames_housing__catboost__anonymize_columns__seed7 | ok | 0.9301 | 0.0146 | 0.0153 |
| 7 | catboost-default | ames_housing__catboost__hash_categoricals__seed7 | ok | 0.9301 | 0.0224 | 0.0208 |
| 7 | sap-rpt |  | ok | 0.9348 | 20.4745 | 20.2913 |
| 7 | sap-rpt | ames_housing__sap__anonymize_and_hash__seed7 | ok | 0.9358 | 21.0250 | 20.9748 |
| 7 | sap-rpt | ames_housing__sap__anonymize_columns__seed7 | ok | 0.9348 | 20.5905 | 21.0988 |
| 7 | sap-rpt | ames_housing__sap__hash_categoricals__seed7 | ok | 0.9359 | 21.0361 | 21.2674 |
| 7 | tabicl |  | ok | 0.9224 | 0.1264 | 0.1307 |
| 7 | tabicl | ames_housing__tabicl__anonymize_and_hash__seed7 | ok | 0.9246 | 0.1293 | 0.1528 |
| 7 | tabicl | ames_housing__tabicl__anonymize_columns__seed7 | ok | 0.9224 | 0.1500 | 0.1221 |
| 7 | tabicl | ames_housing__tabicl__hash_categoricals__seed7 | ok | 0.9246 | 0.1237 | 0.1764 |
| 42 | catboost-default |  | ok | 0.9277 | 0.0163 | 0.0147 |
| 42 | catboost-default | ames_housing__catboost__anonymize_and_hash__seed42 | ok | 0.9277 | 0.0193 | 0.0206 |
| 42 | catboost-default | ames_housing__catboost__anonymize_columns__seed42 | ok | 0.9277 | 0.0142 | 0.0143 |
| 42 | catboost-default | ames_housing__catboost__hash_categoricals__seed42 | ok | 0.9277 | 0.0206 | 0.0195 |
| 42 | sap-rpt |  | ok | 0.9353 | 21.7783 | 20.7366 |
| 42 | sap-rpt | ames_housing__sap__anonymize_and_hash__seed42 | ok | 0.9378 | 20.9636 | 21.5384 |
| 42 | sap-rpt | ames_housing__sap__anonymize_columns__seed42 | ok | 0.9347 | 20.7033 | 20.9248 |
| 42 | sap-rpt | ames_housing__sap__hash_categoricals__seed42 | ok | 0.9371 | 21.5013 | 21.3019 |
| 42 | tabicl |  | ok | 0.9157 | 1.2601 | 0.1224 |
| 42 | tabicl | ames_housing__tabicl__anonymize_and_hash__seed42 | ok | 0.9167 | 0.1226 | 0.1226 |
| 42 | tabicl | ames_housing__tabicl__anonymize_columns__seed42 | ok | 0.9157 | 0.1656 | 0.1219 |
| 42 | tabicl | ames_housing__tabicl__hash_categoricals__seed42 | ok | 0.9167 | 0.1264 | 0.1645 |
| 123 | catboost-default |  | ok | 0.9262 | 0.0157 | 0.0143 |
| 123 | catboost-default | ames_housing__catboost__anonymize_and_hash__seed123 | ok | 0.9262 | 0.0208 | 0.0221 |
| 123 | catboost-default | ames_housing__catboost__anonymize_columns__seed123 | ok | 0.9262 | 0.0169 | 0.0154 |
| 123 | catboost-default | ames_housing__catboost__hash_categoricals__seed123 | ok | 0.9262 | 0.0214 | 0.0207 |
| 123 | sap-rpt |  | ok | 0.9364 | 20.4826 | 21.4203 |
| 123 | sap-rpt | ames_housing__sap__anonymize_and_hash__seed123 | ok | 0.9362 | 21.1723 | 21.3030 |
| 123 | sap-rpt | ames_housing__sap__anonymize_columns__seed123 | ok | 0.9366 | 20.9983 | 21.0992 |
| 123 | sap-rpt | ames_housing__sap__hash_categoricals__seed123 | ok | 0.9362 | 21.0073 | 21.2933 |
| 123 | tabicl |  | ok | 0.9405 | 0.1233 | 0.1256 |
| 123 | tabicl | ames_housing__tabicl__anonymize_and_hash__seed123 | ok | 0.9405 | 0.1646 | 0.1310 |
| 123 | tabicl | ames_housing__tabicl__anonymize_columns__seed123 | ok | 0.9405 | 0.1254 | 0.1725 |
| 123 | tabicl | ames_housing__tabicl__hash_categoricals__seed123 | ok | 0.9405 | 0.1773 | 0.1266 |

Takeaway: destroying English names or hashing cells does **not** drop SAP (0.9354–0.9366 vs 0.9355 original). Hashing is a bijection, so CatBoost is unchanged. MiniLM column/cell semantics are not the Ames edge.

### credit-g semantics (names / cells)

- Primary metric: `roc_auc`

| model | n | primary mean±std | load_s | fit_s | warmup_s | latency_s | predict_full_s | peak_cuda_GiB | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| catboost-default | 3 | 0.7763 ± 0.0205 | 0.0000 | 1.3236 ± 0.1712 | 0.0086 ± 0.0004 | 0.0114 ± 0.0001 | 0.0102 ± 0.0001 | 0.0320 | supervised_train |
| catboost-default/anonymize_and_hash | 3 | 0.7763 ± 0.0205 | 0.0000 | 1.5150 ± 0.1244 | 0.0218 ± 0.0013 | 0.0090 ± 0.0002 | 0.0090 ± 0.0003 | 0.0320 | supervised_train |
| catboost-default/anonymize_columns | 3 | 0.7763 ± 0.0205 | 0.0000 | 1.4610 ± 0.1702 | 0.0237 ± 0.0024 | 0.0099 ± 0.0004 | 0.0100 ± 0.0006 | 0.0320 | supervised_train |
| catboost-default/hash_categoricals | 3 | 0.7763 ± 0.0205 | 0.0000 | 1.5300 ± 0.1200 | 0.0230 ± 0.0012 | 0.0094 ± 0.0005 | 0.0095 ± 0.0008 | 0.0320 | supervised_train |
| sap-rpt | 3 | 0.7704 ± 0.0086 | 3.6143 ± 1.2694 | 0.0103 ± 0.0018 | 3.4830 ± 3.3380 | 1.7602 ± 0.3744 | 1.5139 ± 0.1021 | 0.8497 ± 0.0006 | context_store, bagging_effective=1 |
| sap-rpt/anonymize_and_hash | 3 | 0.7743 ± 0.0062 | 2.5707 ± 0.0430 | 0.0101 ± 0.0005 | 4.2549 ± 0.1777 | 1.5674 ± 0.1299 | 1.5469 ± 0.1065 | 0.8470 | context_store, bagging_effective=1 |
| sap-rpt/anonymize_columns | 3 | 0.7757 ± 0.0095 | 2.6870 ± 0.0703 | 0.0107 ± 0.0005 | 5.5844 ± 1.7782 | 1.5510 ± 0.1603 | 1.6229 ± 0.1604 | 0.8470 | context_store, bagging_effective=1 |
| sap-rpt/hash_categoricals | 3 | 0.7728 ± 0.0068 | 2.5778 ± 0.0618 | 0.0105 ± 0.0006 | 5.0711 ± 1.2393 | 1.4557 ± 0.0373 | 1.5606 ± 0.0527 | 0.8470 | context_store, bagging_effective=1 |
| tabicl | 3 | 0.7844 ± 0.0101 | 0.0343 ± 0.0594 | 1.1683 ± 0.1699 | 0.0729 ± 0.0080 | 0.0831 ± 0.0015 | 0.0824 ± 0.0004 | 0.7033 ± 0.0006 | context_store |
| tabicl/anonymize_and_hash | 3 | 0.7819 ± 0.0115 | 0.0000 | 1.0561 ± 0.0350 | 0.2093 ± 0.0118 | 0.0862 ± 0.0025 | 0.0891 ± 0.0052 | 0.7040 | context_store |
| tabicl/anonymize_columns | 3 | 0.7844 ± 0.0101 | 0.0000 | 1.1078 ± 0.0214 | 0.2107 ± 0.0091 | 0.0899 ± 0.0048 | 0.0877 ± 0.0046 | 0.7033 ± 0.0012 | context_store |
| tabicl/hash_categoricals | 3 | 0.7819 ± 0.0115 | 0.0000 | 1.2608 ± 0.2135 | 0.2143 ± 0.0151 | 0.0892 ± 0.0074 | 0.0885 ± 0.0024 | 0.7033 ± 0.0012 | context_store |

Per-seed:

| seed | model | tag | status | primary | latency_s | predict_full_s |
| --- | --- | --- | --- | --- | --- | --- |
| 7 | catboost-default |  | ok | 0.7550 | 0.0113 | 0.0101 |
| 7 | catboost-default | credit-g__catboost__anonymize_and_hash__seed7 | ok | 0.7550 | 0.0091 | 0.0090 |
| 7 | catboost-default | credit-g__catboost__anonymize_columns__seed7 | ok | 0.7550 | 0.0097 | 0.0096 |
| 7 | catboost-default | credit-g__catboost__hash_categoricals__seed7 | ok | 0.7550 | 0.0092 | 0.0091 |
| 7 | sap-rpt |  | ok | 0.7636 | 1.5829 | 1.6215 |
| 7 | sap-rpt | credit-g__sap__anonymize_and_hash__seed7 | ok | 0.7706 | 1.6939 | 1.6253 |
| 7 | sap-rpt | credit-g__sap__anonymize_columns__seed7 | ok | 0.7691 | 1.5246 | 1.7977 |
| 7 | sap-rpt | credit-g__sap__hash_categoricals__seed7 | ok | 0.7706 | 1.4772 | 1.5998 |
| 7 | tabicl |  | ok | 0.7732 | 0.0829 | 0.0826 |
| 7 | tabicl | credit-g__tabicl__anonymize_and_hash__seed7 | ok | 0.7686 | 0.0847 | 0.0855 |
| 7 | tabicl | credit-g__tabicl__anonymize_columns__seed7 | ok | 0.7732 | 0.0854 | 0.0855 |
| 7 | tabicl | credit-g__tabicl__hash_categoricals__seed7 | ok | 0.7686 | 0.0853 | 0.0863 |
| 42 | catboost-default |  | ok | 0.7958 | 0.0115 | 0.0101 |
| 42 | catboost-default | credit-g__catboost__anonymize_and_hash__seed42 | ok | 0.7958 | 0.0088 | 0.0088 |
| 42 | catboost-default | credit-g__catboost__anonymize_columns__seed42 | ok | 0.7958 | 0.0097 | 0.0097 |
| 42 | catboost-default | credit-g__catboost__hash_categoricals__seed42 | ok | 0.7958 | 0.0090 | 0.0090 |
| 42 | sap-rpt |  | ok | 0.7675 | 2.1903 | 1.4183 |
| 42 | sap-rpt | credit-g__sap__anonymize_and_hash__seed42 | ok | 0.7708 | 1.4343 | 1.5897 |
| 42 | sap-rpt | credit-g__sap__anonymize_columns__seed42 | ok | 0.7716 | 1.7229 | 1.5886 |
| 42 | sap-rpt | credit-g__sap__hash_categoricals__seed42 | ok | 0.7674 | 1.4127 | 1.5813 |
| 42 | tabicl |  | ok | 0.7929 | 0.0847 | 0.0826 |
| 42 | tabicl | credit-g__tabicl__anonymize_and_hash__seed42 | ok | 0.7884 | 0.0849 | 0.0868 |
| 42 | tabicl | credit-g__tabicl__anonymize_columns__seed42 | ok | 0.7929 | 0.0893 | 0.0845 |
| 42 | tabicl | credit-g__tabicl__hash_categoricals__seed42 | ok | 0.7884 | 0.0846 | 0.0881 |
| 123 | catboost-default |  | ok | 0.7780 | 0.0113 | 0.0103 |
| 123 | catboost-default | credit-g__catboost__anonymize_and_hash__seed123 | ok | 0.7780 | 0.0091 | 0.0093 |
| 123 | catboost-default | credit-g__catboost__anonymize_columns__seed123 | ok | 0.7780 | 0.0104 | 0.0107 |
| 123 | catboost-default | credit-g__catboost__hash_categoricals__seed123 | ok | 0.7780 | 0.0099 | 0.0104 |
| 123 | sap-rpt |  | ok | 0.7801 | 1.5073 | 1.5020 |
| 123 | sap-rpt | credit-g__sap__anonymize_and_hash__seed123 | ok | 0.7815 | 1.5740 | 1.4256 |
| 123 | sap-rpt | credit-g__sap__anonymize_columns__seed123 | ok | 0.7866 | 1.4055 | 1.4825 |
| 123 | sap-rpt | credit-g__sap__hash_categoricals__seed123 | ok | 0.7804 | 1.4773 | 1.5007 |
| 123 | tabicl |  | ok | 0.7872 | 0.0818 | 0.0819 |
| 123 | tabicl | credit-g__tabicl__anonymize_and_hash__seed123 | ok | 0.7887 | 0.0891 | 0.0951 |
| 123 | tabicl | credit-g__tabicl__anonymize_columns__seed123 | ok | 0.7872 | 0.0950 | 0.0930 |
| 123 | tabicl | credit-g__tabicl__hash_categoricals__seed123 | ok | 0.7887 | 0.0978 | 0.0911 |

Takeaway: names/cells barely move anyone. TabICL still leads. Anonymizing columns is a no-op for TabICL/CatBoost quality on this table.

### credit-g SAP max_context=512 / bagging=8

n_train=700 cannot engage bagging at 2048/8192. This run stores all 700 rows and bags 512-row contexts eight times.

- Primary metric: `roc_auc`

| model | n | primary mean±std | load_s | fit_s | warmup_s | latency_s | predict_full_s | peak_cuda_GiB | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| catboost-default | 3 | 0.7763 ± 0.0205 | 0.0000 | 1.3236 ± 0.1712 | 0.0086 ± 0.0004 | 0.0114 ± 0.0001 | 0.0102 ± 0.0001 | 0.0320 | supervised_train |
| sap-rpt | 3 | 0.7704 ± 0.0086 | 3.6143 ± 1.2694 | 0.0103 ± 0.0018 | 3.4830 ± 3.3380 | 1.7602 ± 0.3744 | 1.5139 ± 0.1021 | 0.8497 ± 0.0006 | context_store, bagging_effective=1 |
| sap-rpt/bag512x8 | 3 | 0.7731 ± 0.0060 | 2.6166 ± 0.1575 | 0.0098 ± 0.0008 | 29.8758 ± 0.8793 | 10.9028 ± 0.2636 | 10.8328 ± 0.4024 | 0.7660 | context_store, bagging_effective=8 |
| tabicl | 3 | 0.7844 ± 0.0101 | 0.0343 ± 0.0594 | 1.1683 ± 0.1699 | 0.0729 ± 0.0080 | 0.0831 ± 0.0015 | 0.0824 ± 0.0004 | 0.7033 ± 0.0006 | context_store |

Per-seed:

| seed | model | tag | status | primary | latency_s | predict_full_s |
| --- | --- | --- | --- | --- | --- | --- |
| 7 | catboost-default |  | ok | 0.7550 | 0.0113 | 0.0101 |
| 7 | sap-rpt |  | ok | 0.7636 | 1.5829 | 1.6215 |
| 7 | sap-rpt | credit-g__sap__bag512x8__seed7 | ok | 0.7665 | 10.7070 | 10.3993 |
| 7 | tabicl |  | ok | 0.7732 | 0.0829 | 0.0826 |
| 42 | catboost-default |  | ok | 0.7958 | 0.0115 | 0.0101 |
| 42 | sap-rpt |  | ok | 0.7675 | 2.1903 | 1.4183 |
| 42 | sap-rpt | credit-g__sap__bag512x8__seed42 | ok | 0.7781 | 11.2025 | 10.9047 |
| 42 | tabicl |  | ok | 0.7929 | 0.0847 | 0.0826 |
| 123 | catboost-default |  | ok | 0.7780 | 0.0113 | 0.0103 |
| 123 | sap-rpt |  | ok | 0.7801 | 1.5073 | 1.5020 |
| 123 | sap-rpt | credit-g__sap__bag512x8__seed123 | ok | 0.7748 | 10.7990 | 11.1945 |
| 123 | tabicl |  | ok | 0.7872 | 0.0818 | 0.0819 |

Takeaway: `bagging_effective=8` with `max_context_size=512` (n_train=700). AUC 0.773 ± 0.006 vs 0.770 bag=1. Still below TabICL 0.784. Cost is ~11s vs ~1.8s.

### TabPFN on credit-g

Prior Labs / SAP-adjacent control. Restricted to credit-g because that table is in the small-data regime TabPFN is built for. Adult/Ames are not claimed. `pip` resolved `tabpfn==8.4.0`; first `.fit()` raises `TabPFNLicenseError` without `TABPFN_TOKEN` from https://ux.priorlabs.ai (non-interactive cluster has none). Not retried with an older HF-hosted TabPFN-v2 pin.

- Primary metric: `roc_auc`

| model | n | primary mean±std | load_s | fit_s | warmup_s | latency_s | predict_full_s | peak_cuda_GiB | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| catboost-default | 3 | 0.7763 ± 0.0205 | 0.0000 | 1.3236 ± 0.1712 | 0.0086 ± 0.0004 | 0.0114 ± 0.0001 | 0.0102 ± 0.0001 | 0.0320 | supervised_train |
| catboost-tuned | 3 | 0.7698 ± 0.0207 | 0.0000 | 12.0879 ± 1.0158 | 0.0088 ± 0.0003 | 0.0111 ± 0.0005 | 0.0099 ± 0.0005 | 0.0320 | supervised_train |
| sap-rpt | 3 | 0.7704 ± 0.0086 | 3.6143 ± 1.2694 | 0.0103 ± 0.0018 | 3.4830 ± 3.3380 | 1.7602 ± 0.3744 | 1.5139 ± 0.1021 | 0.8497 ± 0.0006 | context_store, bagging_effective=1 |
| tabicl | 3 | 0.7844 ± 0.0101 | 0.0343 ± 0.0594 | 1.1683 ± 0.1699 | 0.0729 ± 0.0080 | 0.0831 ± 0.0015 | 0.0824 ± 0.0004 | 0.7033 ± 0.0006 | context_store |
| tabicl-skrub | 3 | 0.7758 ± 0.0096 | 0.0000 ± 0.0001 | 1.9000 ± 0.8145 | 0.1521 ± 0.0052 | 0.1733 ± 0.0002 | 0.1749 ± 0.0024 | 1.4110 | context_store |
| tabpfn | 3 | n/a | 0.1220 ± 0.2114 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | n/a | context_store, has_error=TabPFNLicenseError |

Per-seed:

| seed | model | tag | status | primary | latency_s | predict_full_s |
| --- | --- | --- | --- | --- | --- | --- |
| 7 | catboost-default |  | ok | 0.7550 | 0.0113 | 0.0101 |
| 7 | catboost-tuned |  | ok | 0.7480 | 0.0110 | 0.0104 |
| 7 | sap-rpt |  | ok | 0.7636 | 1.5829 | 1.6215 |
| 7 | tabicl |  | ok | 0.7732 | 0.0829 | 0.0826 |
| 7 | tabicl-skrub |  | ok | 0.7662 | 0.1734 | 0.1725 |
| 7 | tabpfn | credit-g__tabpfn__seed7 | error | n/a | 0.0000 | 0.0000 |
| 42 | catboost-default |  | ok | 0.7958 | 0.0115 | 0.0101 |
| 42 | catboost-tuned |  | ok | 0.7892 | 0.0116 | 0.0094 |
| 42 | sap-rpt |  | ok | 0.7675 | 2.1903 | 1.4183 |
| 42 | tabicl |  | ok | 0.7929 | 0.0847 | 0.0826 |
| 42 | tabicl-skrub |  | ok | 0.7853 | 0.1731 | 0.1751 |
| 42 | tabpfn | credit-g__tabpfn__seed42 | error | n/a | 0.0000 | 0.0000 |
| 123 | catboost-default |  | ok | 0.7780 | 0.0113 | 0.0103 |
| 123 | catboost-tuned |  | ok | 0.7723 | 0.0106 | 0.0099 |
| 123 | sap-rpt |  | ok | 0.7801 | 1.5073 | 1.5020 |
| 123 | tabicl |  | ok | 0.7872 | 0.0818 | 0.0819 |
| 123 | tabicl-skrub |  | ok | 0.7759 | 0.1733 | 0.1772 |
| 123 | tabpfn | credit-g__tabpfn__seed123 | error | n/a | 0.0000 | 0.0000 |

### California housing (numeric control)

No categorical cells. Column names exist (`MedInc`, …) but are not language-like categories.

- Primary metric: `r2`

| model | n | primary mean±std | load_s | fit_s | warmup_s | latency_s | predict_full_s | peak_cuda_GiB | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| catboost-default | 3 | 0.8379 ± 0.0060 | 0.0000 | 0.5365 ± 0.0225 | 0.0027 ± 0.0003 | 0.0012 ± 0.0001 | 0.0019 ± 0.0001 | 0.0320 | supervised_train |
| sap-rpt | 3 | 0.8684 ± 0.0075 | 2.8612 ± 0.2892 | 0.0009 ± 0.0001 | 8.4910 ± 0.4443 | 3.2701 ± 0.0557 | 22.6302 ± 0.2525 | 2.2850 | context_store, bagging_effective=8 |
| tabicl | 3 | 0.8703 ± 0.0064 | 0.0000 | 1.5755 ± 0.7297 | 0.4779 ± 0.6071 | 0.0507 ± 0.0059 | 0.4763 ± 0.5959 | 2.5180 | context_store |

Per-seed:

| seed | model | tag | status | primary | latency_s | predict_full_s |
| --- | --- | --- | --- | --- | --- | --- |
| 7 | catboost-default | california_housing__catboost__seed7 | ok | 0.8329 | 0.0012 | 0.0019 |
| 7 | sap-rpt | california_housing__sap__seed7 | ok | 0.8606 | 3.3005 | 22.6562 |
| 7 | tabicl | california_housing__tabicl__seed7 | ok | 0.8647 | 0.0484 | 0.1343 |
| 42 | catboost-default | california_housing__catboost__seed42 | ok | 0.8363 | 0.0011 | 0.0018 |
| 42 | sap-rpt | california_housing__sap__seed42 | ok | 0.8693 | 3.2059 | 22.8686 |
| 42 | tabicl | california_housing__tabicl__seed42 | ok | 0.8689 | 0.0464 | 1.1644 |
| 123 | catboost-default | california_housing__catboost__seed123 | ok | 0.8446 | 0.0012 | 0.0019 |
| 123 | sap-rpt | california_housing__sap__seed123 | ok | 0.8755 | 3.3040 | 22.3657 |
| 123 | tabicl | california_housing__tabicl__seed123 | ok | 0.8773 | 0.0574 | 0.1303 |

Takeaway: numeric-only, SAP bagging_effective=8. TabICL and SAP tie; CatBoost lags. No language-like categories for MiniLM to use.

### Adult TabICL latency after burn-in

Comprehensive TabICL Adult `latency_s` mixed a cold first seed (~1.3s) with later ~0.15s. These runs use 3 warmups plus an untimed 1000-row burn-in.

- Primary metric: `roc_auc`

| model | n | primary mean±std | load_s | fit_s | warmup_s | latency_s | predict_full_s | peak_cuda_GiB | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sap-rpt | 3 | 0.9174 ± 0.0001 | 3.1111 ± 0.3054 | 0.0212 ± 0.0017 | 16.2634 ± 2.5287 | 16.4981 ± 0.4098 | 244.6824 ± 0.9048 | 3.4330 | context_store, bagging_effective=8 |
| tabicl | 3 | 0.9218 ± 0.0006 | 0.0000 | 1.7666 ± 0.7981 | 0.4582 ± 0.6357 | 0.5442 ± 0.6235 | 1.2441 ± 0.9533 | 4.7027 ± 0.0006 | context_store |
| tabicl/warm | 3 | 0.9218 ± 0.0006 | 0.0000 | 1.6452 ± 0.5658 | 0.5569 ± 0.4535 | 0.1988 ± 0.0051 | 1.2415 ± 0.9251 | 4.7040 | context_store |

Per-seed:

| seed | model | tag | status | primary | latency_s | predict_full_s |
| --- | --- | --- | --- | --- | --- | --- |
| 7 | sap-rpt |  | ok | 0.9174 | 16.2609 | 244.0208 |
| 7 | tabicl |  | ok | 0.9225 | 0.1506 | 0.7035 |
| 7 | tabicl | adult__tabicl__warm__seed7 | ok | 0.9225 | 0.1930 | 0.7051 |
| 42 | sap-rpt |  | ok | 0.9174 | 16.9713 | 245.7135 |
| 42 | tabicl |  | ok | 0.9215 | 1.2631 | 2.3448 |
| 42 | tabicl | adult__tabicl__warm__seed42 | ok | 0.9215 | 0.2027 | 2.3097 |
| 123 | sap-rpt |  | ok | 0.9175 | 16.2621 | 244.3129 |
| 123 | tabicl |  | ok | 0.9215 | 0.2188 | 0.6840 |
| 123 | tabicl | adult__tabicl__warm__seed123 | ok | 0.9215 | 0.2007 | 0.7098 |

Takeaway: fair TabICL Adult matched-n latency is **0.199 ± 0.005s**, not 0.54s. SAP is still ~80× slower at n=1000 and ~200× on the full 14.6k test.

## How to read this

- Mixed-type tests: `credit-g`, full Ames (~2930 rows), `adult`. Numeric control: California.
- Ames is **not** OpenML 531 (Boston) and **not** Kaggle-train-only `house_prices` (1460).
- SAP `bagging=8` only applies when n_train >= max_context_size. Ames uses `max_context_size=2048` so bagging can engage; Adult keeps 8192.
- `latency_s` is matched (~1000 test rows after warmup / burn-in). Adult full-test time is `predict_full_s`.
- Ablations keep the same splits: Ames bagging=1, name/cell destruction, credit-g 512×8 bagging, TabPFN, California, Adult TabICL burn-in.
- TabPFN 8.4.0 on the cluster needs `TABPFN_TOKEN`; those three runs are `TabPFNLicenseError`.
- `catboost-tuned` is a tiny depth/learning-rate grid on a train val split, then refit. `tabicl-skrub` is Ames + credit-g only.
- Not TabArena or CARTE. No foundation-model training.

