# Forecasting the Green Bond Index: experiment report

[Open the interactive dashboard](dashboard.html) · [Tableau / Power BI data](forecast_facts.csv)

**Data:** Synthetic demonstration. **Horizon:** next observed index date. **Test observations:** 175.

All models forecast the same dates in original index units. Predictors are shifted by one observation.
Predictors enter as one-observation changes, held back 0 further observation(s). Compare a run with `--predictor-delay 1`: gains that vanish there reflect market closing-time differences.
Parameters and preprocessing use training data; LSTM early stopping and search use validation only.
ARIMA state updates after each forecast, without parameter refitting. Prior test observations become
available for subsequent one-step forecasts. This is not a fixed-origin multistep forecast.

| Model | MAE | RMSE | R2 | MSE skill vs naive | MSE improvement vs ARIMA |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Naive (last value) | 0.1756 | 0.2216 | 0.9887 | 0.00% | -2.25% |
| ARIMA | 0.1741 | 0.2191 | 0.9890 | 2.20% | 0.00% |
| Random Forest | 0.1805 | 0.2248 | 0.9884 | -2.95% | -5.26% |
| Random Forest (random search) | 0.1730 | 0.2171 | 0.9892 | 4.01% | 1.85% |
| Ridge | 0.1763 | 0.2218 | 0.9887 | -0.18% | -2.43% |
| Lasso | 0.1743 | 0.2212 | 0.9887 | 0.30% | -1.94% |
| Average of 3 models | 0.1754 | 0.2207 | 0.9888 | 0.76% | -1.47% |
| LSTM | 0.1693 | 0.2162 | 0.9893 | 4.81% | 2.67% |
| LSTM (random search) | 0.1677 | 0.2144 | 0.9894 | 6.35% | 4.25% |
| LSTM (bayesian search) | 0.1705 | 0.2171 | 0.9892 | 4.00% | 1.85% |

Positive skill means lower MSE than last-value persistence; negative skill means worse.
High R2 on persistent index levels does not establish economically useful forecasting skill.

![Test forecasts](figures/forecasts.png)
![Test error](figures/model_comparison.png)
![Feature importance](figures/feature_importance.png)

## Reproducibility

See [run metadata](run.json), [metrics](metrics.csv), and [dated predictions](predictions.csv).
Feature importance describes the fitted forest and is not causal evidence. Synthetic results
are a software demonstration, not evidence of performance on the S&P Green Bond Index.
