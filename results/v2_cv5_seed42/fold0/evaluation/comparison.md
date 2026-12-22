# Patient-level test results

| run | roc_auc | roc_auc_ci95 | balanced_accuracy | sensitivity | specificity | f1 | mcc | threshold | n_test |
|---|---|---|---|---|---|---|---|---|---|
| attention_ms_noclahe_s42 | 0.8254 | [0.692, 0.927] | 0.7338 | 0.8125 | 0.6552 | 0.6667 | 0.4478 | 0.4853 | 45 |
| attn_mil_noclahe_s42 | 0.8405 | [0.716, 0.940] | 0.7996 | 0.875 | 0.7241 | 0.7368 | 0.5737 | 0.391 | 45 |
| mean_mil_noclahe_s42 | 0.847 | [0.715, 0.942] | 0.7306 | 0.875 | 0.5862 | 0.6667 | 0.447 | 0.101 | 45 |
| xgb_noclahe_s42 | 0.819 | [0.666, 0.933] | 0.7823 | 0.875 | 0.6897 | 0.7179 | 0.5407 | 0.3948 | 45 |
| age_only (reference) | 0.7317 | [0.581, 0.863] | 0.7414 | 1.0 | 0.4828 | 0.6809 | 0.4992 | 0.2508 | 45 |

## Paired bootstrap of the AUC difference (Holm-adjusted)

| a | b | delta AUC | 95% CI | p (Holm) |
|---|---|---|---|---|
| attention_ms_noclahe_s42 | attn_mil_noclahe_s42 | -0.015 | [-0.073, +0.034] | 1.000 |
| attention_ms_noclahe_s42 | mean_mil_noclahe_s42 | -0.022 | [-0.095, +0.050] | 1.000 |
| attention_ms_noclahe_s42 | xgb_noclahe_s42 | +0.006 | [-0.099, +0.121] | 1.000 |
| attn_mil_noclahe_s42 | mean_mil_noclahe_s42 | -0.006 | [-0.088, +0.073] | 1.000 |
| attn_mil_noclahe_s42 | xgb_noclahe_s42 | +0.022 | [-0.082, +0.140] | 1.000 |
| mean_mil_noclahe_s42 | xgb_noclahe_s42 | +0.028 | [-0.091, +0.153] | 1.000 |
