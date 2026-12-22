# Patient-level test results

| run | roc_auc | roc_auc_ci95 | balanced_accuracy | sensitivity | specificity | f1 | mcc | threshold | n_test |
|---|---|---|---|---|---|---|---|---|---|
| attention_ms_noclahe_s42 | 0.8613 | [0.744, 0.954] | 0.6113 | 0.2941 | 0.9286 | 0.4167 | 0.2979 | 0.5792 | 45 |
| attn_mil_noclahe_s42 | 0.8571 | [0.737, 0.954] | 0.7637 | 0.7059 | 0.8214 | 0.7059 | 0.5273 | 0.5158 | 45 |
| mean_mil_noclahe_s42 | 0.8298 | [0.704, 0.935] | 0.7395 | 0.7647 | 0.7143 | 0.6842 | 0.4655 | 0.2088 | 45 |
| xgb_noclahe_s42 | 0.771 | [0.616, 0.897] | 0.6807 | 0.6471 | 0.7143 | 0.6111 | 0.3547 | 0.5118 | 45 |
| age_only (reference) | 0.7143 | [0.566, 0.857] | 0.6618 | 0.8235 | 0.5 | 0.6222 | 0.3235 | 0.2733 | 45 |

## Paired bootstrap of the AUC difference (Holm-adjusted)

| a | b | delta AUC | 95% CI | p (Holm) |
|---|---|---|---|---|
| attention_ms_noclahe_s42 | attn_mil_noclahe_s42 | +0.004 | [-0.034, +0.046] | 1.000 |
| attention_ms_noclahe_s42 | mean_mil_noclahe_s42 | +0.032 | [-0.006, +0.078] | 0.672 |
| attention_ms_noclahe_s42 | xgb_noclahe_s42 | +0.090 | [-0.059, +0.244] | 1.000 |
| attn_mil_noclahe_s42 | mean_mil_noclahe_s42 | +0.027 | [-0.023, +0.082] | 1.000 |
| attn_mil_noclahe_s42 | xgb_noclahe_s42 | +0.086 | [-0.071, +0.244] | 1.000 |
| mean_mil_noclahe_s42 | xgb_noclahe_s42 | +0.059 | [-0.090, +0.206] | 1.000 |
