# HIGGS split validation report

Source rows: 11,000,000; pool signal fraction: 0.52996

| split | rows | signal fraction | max abs SMD vs train_p100 |
|---|---|---|---|
| train_p10 | 80,000 | 0.52996 | 0.0077 |
| train_p25 | 200,000 | 0.52997 | 0.0035 |
| train_p100 | 800,000 | 0.52996 | 0.0 |
| val | 200,000 | 0.52997 | 0.0052 |
| test | 500,000 | 0.52901 | 0.0032 |

| check | result |
|---|---|
| nested_10_in_25 | PASS |
| nested_25_in_100 | PASS |
| train_val_disjoint | PASS |
| test_is_last_rows | PASS |
| test_disjoint | PASS |
| sizes | PASS |
| no_missing | PASS |
| class_balance_within_0.002 | PASS |
| feature_means_close (max |SMD| < 0.05) | PASS |
