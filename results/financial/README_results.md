# WTI Crude Oil Volatility-Regime MBU Experiment

## Execution status

The experiment completed successfully using the supplied WTI CSV and the uploaded preprocessing, MLP/MBU and quantification code. The execution used a reduced, reproducible validation grid and three random seeds (42, 43, 44) to keep runtime practical. This is a preliminary research run, not a final publication-grade result.

## Dataset and task

- Input: third-party continuous WTI crude-oil futures daily OHLCV CSV.
- Observations: 7,550 rows, 1996-08-16 to 2026-12-01.
- Features: daily log return, 5/10/20-day rolling return volatility, log high-low range and three lagged returns.
- Target: next-five-trading-day realised volatility, defined as `sqrt(sum(future daily log return squared))`.
- Classes: low, medium and high, with cut-offs at the training-set 33.3% and 66.7% quantiles.
- Chronological sample counts: train 5,185; validation 1,127; test 1,128.
- Training class counts: 1,728 / 1,728 / 1,729. Validation: 424 / 336 / 367. Test: 312 / 365 / 451.
- The last five rows of each chronological split are purged so future target windows do not cross split boundaries. Feature scaling and class thresholds are fitted on training data only.

## Models

- Original: MLP trained on all three training classes.
- Oracle: same MLP trained from scratch on low- and medium-volatility training samples only.
- MBU: original MLP updated using gradient ascent on the high-volatility forget set, then retain NLL plus KL regularisation to frozen original-model predictions.
- MLP: 8 -> 64 ReLU -> 32 ReLU -> 3, dropout 0.1.
- Seeds: 42, 43, 44.
- Validation-only MBU grid: learning rate {5e-5, 2e-4}, 10 epochs, memory-KL coefficient {0.5, 2.0}. Selected setting: learning rate 2e-4, 10 epochs, KL coefficient 0.5.

## Main test results (mean across 3 seeds)

| Metric | Original | Oracle | MBU |
|---|---:|---:|---:|
| Accuracy on high-volatility test class | 0.653 | 0.000 | 0.000 |
| Accuracy on low/medium test classes | 0.426 | 0.628 | 0.631 |
| Overall test accuracy | 0.517 | 0.377 | 0.379 |
| Balanced test accuracy | 0.510 | 0.418 | 0.419 |
| Macro F1 | 0.500 | 0.324 | 0.326 |
| Histogram margin KL to oracle, test-all (lower is closer) | 3.817 | N/A | 0.453 |

The MBU model's high-volatility accuracy falls to zero, matching the oracle on this test set. Its retained-class accuracy is close to the oracle (0.631 vs 0.628). Its test-all histogram margin KL to oracle is much smaller than the original model's (0.453 vs 3.817). Overall accuracy falls because the model is deliberately no longer predicting the high-volatility class; this should not be presented as a general predictive-performance improvement.

## Membership inference result and limitation

The confidence-based MIA uses forget-set training observations as members and same-class validation observations as non-members. The validation period is closer in time to training than the final test period, but chronological distribution shift can still affect the attack.

- Raw forget-set MIA AUC: Original 0.420; MBU 0.637.
- Direction-invariant forget-set attack advantage `max(AUC, 1-AUC)`: Original 0.580; MBU 0.637.

This result does **not** demonstrate reduced membership leakage. In this run, forget-set membership was more distinguishable after MBU. This is an important negative result and must be discussed honestly. Oracle forget-set MIA is not reported because the oracle never trained on the forget samples, so they are not members for that model.

Retain-set raw MIA AUC was close to chance: Original 0.539, Oracle 0.537, MBU 0.533.

## Interpretation

This preliminary experiment supports selective behavioural forgetting: MBU suppresses high-volatility classification and approaches the oracle on retained-class accuracy and the custom margin-distribution comparison. However, the MIA result does not support a privacy-improvement claim. The result should be described as selective class/regime unlearning behaviour, not certified or mathematically guaranteed data removal.

## Metric definitions and caveats

- `KLoM_style_KL_oracle_to_model` is a custom 30-bin histogram KL divergence between true-label prediction-margin distributions, with percentile clipping and smoothing. It is **not** the canonical per-example KLoM metric.
- MIA is a simplified confidence-based membership attack, not full LiRA.
- The MIA non-members come from a later validation period. Temporal distribution shift is a limitation; results should not be interpreted as a definitive privacy audit.
- The source CSV is a continuous futures series. The exact roll-adjustment methodology should be confirmed from the data provider and disclosed in the final report.
- High-volatility information is deliberately selected as the forget target for a controlled experiment. This is not a recommendation to remove high-volatility information from operational risk systems.
- No live trading or execution strategy was tested.

## Files

- `results_all_long.csv`: per-seed, per-model metrics.
- `results_summary.csv`: means, standard deviations, minima and maxima.
- `hp_grid_validation_per_seed.csv` and `hp_grid_validation_mean.csv`: validation-only hyperparameter selection.
- `experiment_config.json`: data, model and MBU configuration.
- `unlearning_histories.json`: training and unlearning histories.
- `confusion_matrix_*.csv`, `classification_report_*.csv`: test diagnostics for seed 42.
- PNG figures: forgetting, retention, histogram KL, MIA and runtime.

## Reproduction

Run from the directory containing the Python files:

```bash
python run_experiment_verified.py WTI_Historical_Data.csv.csv wti_mbu_verified_outputs
```

The implementation uses NumPy because PyTorch was unavailable in the original Claude execution environment. A finite-difference check of one MLP cross-entropy gradient component matched the analytic backpropagation gradient with absolute error approximately `5.7e-11`.
