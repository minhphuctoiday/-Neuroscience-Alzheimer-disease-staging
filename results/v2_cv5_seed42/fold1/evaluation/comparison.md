# Patient-level test results

| run | roc_auc | roc_auc_ci95 | balanced_accuracy | sensitivity | specificity | f1 | mcc | threshold | n_test |
|---|---|---|---|---|---|---|---|---|---|
| attention_ms_noclahe_s42 | 0.8289 | [0.693, 0.931] | 0.65 | 0.5333 | 0.7667 | 0.5333 | 0.3 | 0.7212 | 45 |
| attn_mil_noclahe_s42 | 0.8333 | [0.696, 0.940] | 0.7167 | 0.8667 | 0.5667 | 0.6341 | 0.4136 | 0.0233 | 45 |
| mean_mil_noclahe_s42 | 0.8756 | [0.753, 0.964] | 0.7667 | 0.8667 | 0.6667 | 0.6842 | 0.503 | 0.0982 | 45 |
| xgb_noclahe_s42 | 0.7711 | [0.622, 0.891] | 0.7333 | 0.7333 | 0.7333 | 0.6471 | 0.4454 | 0.3621 | 45 |
| age_only (reference) | 0.7144 | [0.558, 0.850] | 0.6833 | 0.8667 | 0.5 | 0.6047 | 0.3565 | 0.3077 | 45 |

## Paired bootstrap of the AUC difference (Holm-adjusted)

| a | b | delta AUC | 95% CI | p (Holm) |
|---|---|---|---|---|
| attention_ms_noclahe_s42 | attn_mil_noclahe_s42 | -0.004 | [-0.064, +0.047] | 0.900 |
| attention_ms_noclahe_s42 | mean_mil_noclahe_s42 | -0.047 | [-0.124, +0.016] | 0.596 |
| attention_ms_noclahe_s42 | xgb_noclahe_s42 | +0.058 | [-0.038, +0.171] | 0.687 |
| attn_mil_noclahe_s42 | mean_mil_noclahe_s42 | -0.042 | [-0.098, +0.002] | 0.340 |
| attn_mil_noclahe_s42 | xgb_noclahe_s42 | +0.062 | [-0.031, +0.178] | 0.687 |
| mean_mil_noclahe_s42 | xgb_noclahe_s42 | +0.104 | [+0.018, +0.216] | 0.126 |
