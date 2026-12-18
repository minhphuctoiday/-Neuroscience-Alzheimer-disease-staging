# Patient-level test results

| run | roc_auc | roc_auc_ci95 | balanced_accuracy | sensitivity | specificity | f1 | mcc | threshold | n_test |
|---|---|---|---|---|---|---|---|---|---|
| attention_ms_noclahe_s42 | 0.7651 | [0.621, 0.890] | 0.7338 | 0.8125 | 0.6552 | 0.6667 | 0.4478 | 0.2088 | 45 |
| attn_mil_noclahe_s42 | 0.8147 | [0.683, 0.925] | 0.7338 | 0.8125 | 0.6552 | 0.6667 | 0.4478 | 0.0022 | 45 |
| mean_mil_noclahe_s42 | 0.7672 | [0.612, 0.894] | 0.6853 | 0.75 | 0.6207 | 0.6154 | 0.355 | 0.0162 | 45 |
| xgb_noclahe_s42 | 0.7241 | [0.562, 0.860] | 0.6401 | 0.625 | 0.6552 | 0.5556 | 0.2699 | 0.3172 | 45 |
| age_only (reference) | 0.7198 | [0.571, 0.853] | 0.7101 | 0.9375 | 0.4828 | 0.6522 | 0.4267 | 0.2629 | 45 |

## Paired bootstrap of the AUC difference (Holm-adjusted)

| a | b | delta AUC | 95% CI | p (Holm) |
|---|---|---|---|---|
| attention_ms_noclahe_s42 | attn_mil_noclahe_s42 | -0.050 | [-0.112, +0.006] | 0.450 |
| attention_ms_noclahe_s42 | mean_mil_noclahe_s42 | -0.002 | [-0.084, +0.067] | 1.000 |
| attention_ms_noclahe_s42 | xgb_noclahe_s42 | +0.041 | [-0.058, +0.149] | 1.000 |
| attn_mil_noclahe_s42 | mean_mil_noclahe_s42 | +0.047 | [-0.028, +0.127] | 0.952 |
| attn_mil_noclahe_s42 | xgb_noclahe_s42 | +0.091 | [-0.004, +0.188] | 0.408 |
| mean_mil_noclahe_s42 | xgb_noclahe_s42 | +0.043 | [-0.041, +0.142] | 1.000 |
