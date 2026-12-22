# Patient-level test results

| run | roc_auc | roc_auc_ci95 | balanced_accuracy | sensitivity | specificity | f1 | mcc | threshold | n_test |
|---|---|---|---|---|---|---|---|---|---|
| attention_ms_noclahe_s42 | 0.8109 | [0.672, 0.929] | 0.7048 | 0.5882 | 0.8214 | 0.625 | 0.4213 | 0.0441 | 45 |
| attn_mil_noclahe_s42 | 0.7794 | [0.630, 0.901] | 0.7038 | 0.7647 | 0.6429 | 0.65 | 0.3953 | 0.0022 | 45 |
| mean_mil_noclahe_s42 | 0.7962 | [0.649, 0.918] | 0.7038 | 0.7647 | 0.6429 | 0.65 | 0.3953 | 0.0012 | 45 |
| xgb_noclahe_s42 | 0.7059 | [0.553, 0.849] | 0.5977 | 0.5882 | 0.6071 | 0.5263 | 0.1899 | 0.4566 | 45 |
| age_only (reference) | 0.7206 | [0.569, 0.856] | 0.7027 | 0.9412 | 0.4643 | 0.6667 | 0.4246 | 0.2812 | 45 |

## Paired bootstrap of the AUC difference (Holm-adjusted)

| a | b | delta AUC | 95% CI | p (Holm) |
|---|---|---|---|---|
| attention_ms_noclahe_s42 | attn_mil_noclahe_s42 | +0.032 | [-0.017, +0.086] | 0.835 |
| attention_ms_noclahe_s42 | mean_mil_noclahe_s42 | +0.015 | [-0.055, +0.097] | 1.000 |
| attention_ms_noclahe_s42 | xgb_noclahe_s42 | +0.105 | [-0.015, +0.233] | 0.546 |
| attn_mil_noclahe_s42 | mean_mil_noclahe_s42 | -0.017 | [-0.090, +0.061] | 1.000 |
| attn_mil_noclahe_s42 | xgb_noclahe_s42 | +0.074 | [-0.032, +0.193] | 0.835 |
| mean_mil_noclahe_s42 | xgb_noclahe_s42 | +0.090 | [-0.032, +0.216] | 0.835 |
