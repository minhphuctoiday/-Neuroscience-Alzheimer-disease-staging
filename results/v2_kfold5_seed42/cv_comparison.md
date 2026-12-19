# Pooled out-of-fold results (5 folds, 225 patients, 81 with dementia)

Every patient is scored once, by a model that never saw them; thresholds come from each fold's own validation patients.

| run | roc_auc | roc_auc_ci95 | auc_per_fold_mean | auc_per_fold_sd | balanced_accuracy | sensitivity | specificity | f1 | mcc | n |
|---|---|---|---|---|---|---|---|---|---|---|
| attention_ms_noclahe_s42 | 0.7299 | [0.660, 0.794] | 0.8205 | 0.031 | 0.6763 | 0.5679 | 0.7847 | 0.5823 | 0.3567 | 225 |
| attn_mil_noclahe_s42 | 0.7889 | [0.728, 0.848] | 0.822 | 0.0317 | 0.745 | 0.8025 | 0.6875 | 0.6806 | 0.4705 | 225 |
| mean_mil_noclahe_s42 | 0.7875 | [0.725, 0.846] | 0.8266 | 0.0371 | 0.7365 | 0.8272 | 0.6458 | 0.6734 | 0.4546 | 225 |
| xgb_noclahe_s42 | 0.7653 | [0.705, 0.824] | 0.775 | 0.0443 | 0.7122 | 0.716 | 0.7083 | 0.6409 | 0.4099 | 225 |
| age_only (reference) | 0.7126 | [0.645, 0.777] | 0.7161 | 0.0117 | 0.7033 | 0.9136 | 0.4931 | 0.6491 | 0.4101 | 225 |

## Paired bootstrap of the AUC difference (Holm-adjusted)

| a | b | delta AUC | 95% CI | p (Holm) |
|---|---|---|---|---|
| attention_ms_noclahe_s42 | attn_mil_noclahe_s42 | -0.059 | [-0.097, -0.023] | 0.000 |
| attention_ms_noclahe_s42 | mean_mil_noclahe_s42 | -0.058 | [-0.088, -0.027] | 0.000 |
| attention_ms_noclahe_s42 | xgb_noclahe_s42 | -0.035 | [-0.093, 0.024] | 1.000 |
| attention_ms_noclahe_s42 | age_only (reference) | +0.017 | [-0.054, 0.091] | 1.000 |
| attn_mil_noclahe_s42 | mean_mil_noclahe_s42 | +0.001 | [-0.030, 0.033] | 1.000 |
| attn_mil_noclahe_s42 | xgb_noclahe_s42 | +0.024 | [-0.032, 0.081] | 1.000 |
| attn_mil_noclahe_s42 | age_only (reference) | +0.076 | [0.008, 0.141] | 0.192 |
| mean_mil_noclahe_s42 | xgb_noclahe_s42 | +0.022 | [-0.032, 0.077] | 1.000 |
| mean_mil_noclahe_s42 | age_only (reference) | +0.075 | [0.001, 0.144] | 0.287 |
| xgb_noclahe_s42 | age_only (reference) | +0.053 | [-0.018, 0.125] | 0.906 |

## Age-adjusted AUC (pairs compared only inside the same age bin)

Age bins: ['(34.999, 50.0]', '(50.0, 60.0]', '(60.0, 70.0]', '(70.0, 80.0]', '(80.0, 200.0]']. The age-only baseline should be close to 0.5 here.

| run | AUC | 95% CI | pairs | delta vs age-only | 95% CI | p (Holm) |
|---|---|---|---|---|---|---|
| attention_ms_noclahe_s42 | 0.638 | [0.548, 0.728] | 2369 | +0.131 | [0.017, 0.247] | 0.034 |
| attn_mil_noclahe_s42 | 0.680 | [0.588, 0.770] | 2369 | +0.172 | [0.060, 0.289] | 0.012 |
| mean_mil_noclahe_s42 | 0.705 | [0.620, 0.788] | 2369 | +0.197 | [0.088, 0.311] | 0.000 |
| xgb_noclahe_s42 | 0.629 | [0.532, 0.719] | 2369 | +0.121 | [0.002, 0.242] | 0.043 |
| age_only (reference) | 0.508 | [0.407, 0.601] | 2369 | | | |

## AUC where both classes exist (age 62-94: 162 patients, 80 with dementia)

| run | AUC | 95% CI | delta vs age-only | 95% CI |
|---|---|---|---|---|
| attention_ms_noclahe_s42 | 0.633 | [0.543, 0.715] | +0.144 | [0.047, 0.240] |
| attn_mil_noclahe_s42 | 0.680 | [0.595, 0.761] | +0.191 | [0.096, 0.284] |
| mean_mil_noclahe_s42 | 0.695 | [0.609, 0.771] | +0.206 | [0.114, 0.301] |
| xgb_noclahe_s42 | 0.643 | [0.554, 0.724] | +0.154 | [0.048, 0.258] |
| age_only (reference) | 0.489 | [0.401, 0.581] |  |  |

## Score vs age inside each class (Spearman)

| run | healthy: rho (p) | dementia: rho (p) |
|---|---|---|
| attention_ms_noclahe_s42 | +0.48 (1.19e-09) | +0.23 (0.0368) |
| attn_mil_noclahe_s42 | +0.64 (8.2e-18) | +0.21 (0.0618) |
| mean_mil_noclahe_s42 | +0.56 (2.81e-13) | +0.23 (0.0415) |
| xgb_noclahe_s42 | +0.56 (1.66e-13) | +0.23 (0.0423) |

## AUC per fold

| run | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|---|
| attention_ms_noclahe_s42 | 0.825 | 0.829 | 0.861 | 0.811 | 0.776 |
| attn_mil_noclahe_s42 | 0.841 | 0.833 | 0.857 | 0.779 | 0.800 |
| mean_mil_noclahe_s42 | 0.847 | 0.876 | 0.830 | 0.796 | 0.784 |
| xgb_noclahe_s42 | 0.819 | 0.771 | 0.771 | 0.706 | 0.808 |
| age_only (reference) | 0.732 | 0.714 | 0.714 | 0.721 | 0.699 |
