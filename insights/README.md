# Can one evaluation block reverse the ranking?

[Project overview](../README.md) · [Forecast ledger](../reports/forecasts.csv) · [Original uncertainty estimates](../reports/paired.csv) · [Backtest design](../docs/METHOD.md)

**Two of the 20 single-block omissions reverse the ordering.** With all blocks included ARIMA has a 0.0084-unit advantage. Omit block 13 and the last observed close has a 0.0194-unit advantage.

![The mean error difference is negative on all blocks together and positive when block 13 is omitted.](result.svg)

For each target I subtract the last-close absolute error from ARIMA's absolute error. Negative values favor ARIMA. I average the ten differences within each forecast origin and recalculate the overall mean after leaving out each origin in turn. The figure shows both extremes.

**Decision.** Retain the simpler benchmark as the comparison for the next backtest. This sensitivity check reuses stored predictions and leaves training history untouched. It does not estimate a confidence interval. The separate block bootstrap addresses uncertainty.

## Reproduce the comparison

Run from the repository root with Python 3.11 or newer. The [calculation](review.py) reads the committed data directly and uses only the standard library.

```sh
python -m insights.review
python -m unittest insights.test_review
python -m insights.review --check
```

The [tests](test_review.py) cover the calculation and invalid inputs. The final command checks the saved figure. After reviewing a change to the data or method, run `python -m insights.review --write` to refresh it.
