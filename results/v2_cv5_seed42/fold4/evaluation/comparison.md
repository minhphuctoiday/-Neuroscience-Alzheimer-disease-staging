# Patient-level test results

| run | roc_auc | roc_auc_ci95 | balanced_accuracy | sensitivity | specificity | f1 | mcc | threshold | n_test |
|---|---|---|---|---|---|---|---|---|---|
| attention_ms_noclahe_s42 | 0.7759 | [0.638, 0.903] | 0.6918 | 0.625 | 0.7586 | 0.6061 | 0.3788 | 0.0518 | 45 |
| attn_mil_noclahe_s42 | 0.7996 | [0.666, 0.918] | 0.7511 | 0.8125 | 0.6897 | 0.6842 | 0.4809 | 0.0467 | 45 |
| mean_mil_noclahe_s42 | 0.7845 | [0.634, 0.918] | 0.7478 | 0.875 | 0.6207 | 0.6829 | 0.4775 | 0.0094 | 45 |
| xgb_noclahe_s42 | 0.8082 | [0.662, 0.931] | 0.7716 | 0.75 | 0.7931 | 0.7059 | 0.5307 | 0.2513 | 45 |
| age_only (reference) | 0.6994 | [0.540, 0.845] | 0.7274 | 0.9375 | 0.5172 | 0.6667 | 0.4547 | 0.2993 | 45 |

## Paired bootstrap of the AUC difference (Holm-adjusted)

| a | b | delta AUC | 95% CI | p (Holm) |
|---|---|---|---|---|
| attention_ms_noclahe_s42 | attn_mil_noclahe_s42 | -0.024 | [-0.069, +0.019] | 1.000 |
| attention_ms_noclahe_s42 | mean_mil_noclahe_s42 | -0.009 | [-0.060, +0.045] | 1.000 |
| attention_ms_noclahe_s42 | xgb_noclahe_s42 | -0.032 | [-0.125, +0.050] | 1.000 |
| attn_mil_noclahe_s42 | mean_mil_noclahe_s42 | +0.015 | [-0.047, +0.086] | 1.000 |
| attn_mil_noclahe_s42 | xgb_noclahe_s42 | -0.009 | [-0.108, +0.080] | 1.000 |
| mean_mil_noclahe_s42 | xgb_noclahe_s42 | -0.024 | [-0.119, +0.065] | 1.000 |
