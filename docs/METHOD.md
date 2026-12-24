# Forecast protocol

## Time boundaries

[Generate the series](../examples/generate.py) with `python examples/generate.py`. Seed 318 drives Gaussian innovations. Daily scales are 0.008 for 330 rows, 0.018 for 90 and 0.010 for 80. The generator adds a constant drift of 0.00025 and 0.14 times the previous return. It compounds from 100 on a weekday calendar. Exchange holidays are outside the simulation.

The [backtest](../src/benchmark.py) starts with rows 1–300. The first forecast covers 301–310. After all ten values are observed, the second training set extends to 310. No forecast sees the true value of an earlier step within its block. Fitting functions receive the training series and future dates only. The final fit uses rows 1–490.

| Method | Fit at each origin |
|---|---|
| Persistence | Repeat the final observed close |
| Drift | Extend the mean change from first to last close |
| ARIMA | Fit order (1,1,1) to levels |
| Prophet | Estimate trend and weekly seasonality on the training calendar, predict on exact target dates |
| LSTM | Standardize log returns on the prefix, use 20 lags and 16 hidden units, fit for eight epochs and feed each prediction back into the next window |

[Settings](../config/model_config.yaml) control the horizon, window and interval defaults. Each LSTM fit starts fresh with seed 42. Minor numeric changes can arise across compute libraries. The archived rows preserve the reported run.

## Scoring and diagnostics

In the [forecast ledger](../reports/forecasts.csv), a positive error means the forecast was low. Group by model and step to compare like horizons. Step zero in [metrics](../reports/metrics.csv) pools all steps. MAE and RMSE are in price units. MAPE is a percentage. MASE divides absolute error by the average absolute one-step change of the training prefix. Its scale is undefined on a flat prefix. Skill equals one minus the ratio of model MAE to persistence MAE.

Pooled R² can look strong when levels move together. Here persistence reaches 0.885 even though it predicts no change. Assess performance relative to that baseline before drawing conclusions from R².

For each model and step, the radius is the absolute error at rank ceil((n + 1) × 0.8) among n completed blocks. A minimum of ten previous errors is required. Early rows retain blank bounds. Coverage and average width use eligible rows only. Dependence and shifting volatility prevent a universal coverage guarantee.

## Paired uncertainty

[Report code](../src/report.py) computes each block’s MAE difference versus persistence. It samples circular runs of three adjacent blocks, truncates to 20 and averages the differences. The 2.5th and 97.5th percentiles of 4,000 replicates (seed 70) form descriptive limits. They preserve some serial structure but depend on block length and a small number of origins.

To extend this study, freeze the model settings, vary the generator seed and volatility regime, and report the distribution of paired improvements across paths. Keep new simulations separate from tuning data.
