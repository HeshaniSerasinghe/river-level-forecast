# Results on the test months

46,519 predictions at 36 gauges, 6 hours ahead, 2026-11-01 to 2026-12-29.

| Model | MAE_m | RMSE_m | skill_vs_no_change_% | MAE_when_level_moves_m |
|---|---|---|---|---|
| No change | 0.1998 | 0.3869 | 0 | 0.7052 |
| Ridge regression | 0.1837 | 0.3528 | 16.9 | 0.5792 |
| Decision tree | 0.1811 | 0.3477 | 19.2 | 0.5564 |
| LightGBM | 0.1478 | 0.3051 | 37.8 | 0.4433 |
| CatBoost | 0.1527 | 0.3103 | 35.7 | 0.4531 |
| Ensemble | 0.1481 | 0.3051 | 37.8 | 0.4442 |

MAE = average error. RMSE punishes big errors more. Skill = share of the squared error of "No change" that is removed.

## New alerts

| Rule | new_alert_hours | caught | caught_% | warnings_given | warnings_correct_% |
|---|---|---|---|---|---|
| Main prediction reaches alert level | 366 | 65 | 17.8 | 128 | 50.8 |
| Top of range reaches alert level | 366 | 148 | 40.4 | 539 | 27.5 |

The real level was inside the predicted range 72.0% of the time (aim: 80%).

![Models](model_comparison.png)

![Flood](flood_example.png)

![Inputs](feature_importance.png)
