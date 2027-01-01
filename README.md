# Can a fitted model beat the last close?

[![Reproduce analysis](https://github.com/Dhruv-Anaylst/stock-forecasting-lstm/actions/workflows/ci.yml/badge.svg)](https://github.com/Dhruv-Anaylst/stock-forecasting-lstm/actions/workflows/ci.yml)

[**Interactive case**](https://dhruvagnihotri.cv/projects/#forecast-validation) · [Stress-test the model ranking](insights/) · [One-page PDF](PROJECT-BRIEF.pdf)

An expanding-window comparison of ARIMA, Prophet and a PyTorch LSTM against two simple baselines. The experiment uses **500 synthetic closing prices** with changing volatility. Every method forecasts the same 200 unseen observations, ten sessions at a time.

[Study design](docs/METHOD.md) · [Forecast ledger](reports/forecasts.csv) · [Metrics by horizon](reports/metrics.csv) · [Paired comparisons](reports/paired.csv) · [Run settings](reports/run.json)

![Forecast errors by horizon and paired mean differences against persistence](reports/figures/comparison.png)

[Inspect the backtest](src/benchmark.py)

## A narrow lead with little supporting evidence

ARIMA had the lowest mean absolute error (MAE). It beat persistence in 11 of 20 blocks and improved the average by only **0.0084 price units**. Resampling adjacent blocks gives a 95% interval from −0.0895 to +0.0729 for the difference. That leaves both improvement and deterioration plausible.

| Forecast | MAE ↓ | Blocks beating the last close | Difference in MAE |
|---|---:|---:|---:|
| ARIMA(1,1,1) | 2.6669 | 11/20 | −0.0084 |
| Last close | 2.6753 | — | 0.0000 |
| Drift | 2.6785 | 10/20 | +0.0032 |
| LSTM | 2.8943 | 7/20 | +0.2190 |
| Prophet | 7.9181 | 1/20 | +5.2428 |

The recurrent network adds fitting cost and misses by more on average. Prophet extrapolates trend and weekly patterns on a series constructed without a weekday effect. These findings are specific to one simulated path and fixed configurations.

## Are the uncertainty bands useful?

![Persistence predictions and uncertainty bands after ten warm-up blocks](reports/figures/intervals.png)

The last-close bands include **97 of 100** eligible points against an 80% target. Average width is 12.89 units. Recent large errors stay in the calibration pool as volatility falls. A rolling window is worth testing on fresh simulations. Higher coverage alone can reward overly wide intervals.

## Reproduce locally

Use Python 3.11 in a virtual environment. The CPU installation below works on Linux and Windows. The default experiment uses the checked-in data and requires no market feed.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest -q
python train.py --out runs/latest
python -m src.report --path runs/latest
```

- **Read the results without fitting** with `python -m src.report --path reports`. This rebuilds the paired table and both figures from the stored predictions.
- **Run fewer models** with `python train.py --model lstm --out runs/lstm`. Each fitted model includes both baselines. Use `--model baselines` for the fastest replay. Prophet needs permission to run its bundled CmdStan binary.
- **Change the input** with `--input path/to/prices.csv`. Supply increasing, unique daily dates in `Date` and positive finite `Close` values. The optional `--ticker SYMBOL --period 5y` path requests adjusted prices over the network. Save a dated CSV for repeatability.
- **Change the split** with `--folds 12 --horizon 5`. Use `--test-size 0.2` for one holdout and read the raw metrics directly. Paired resampling needs at least three blocks.

The study evaluates forecast error. It excludes execution costs, positions and trading rules. No live-market performance is claimed.
