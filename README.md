# Stock Price Forecasting: ARIMA, Prophet, and LSTM

A small Python project for comparing three time-series forecasting approaches on historical market prices. It downloads data from Yahoo Finance, keeps the final portion as a chronological holdout, and reports metrics for each model alongside a naive persistence baseline.

## Models and evaluation

- **ARIMA** uses an ARIMA(1, 1, 1) model.
- **Prophet** fits on the training dates and forecasts the held-out dates.
- **LSTM** trains on 60-day windows and forecasts the holdout recursively.
- **Naive baseline** carries the last training close forward for every test date.

The CLI reports RMSE, MAE, MAPE, and R² from the predictions it generates. Results depend on the ticker, date range, package versions, and model run; this repository does not claim fixed benchmark scores.

The training workflow uses closing prices. `src/data_collector.py` also provides optional trailing indicators (moving averages, Bollinger Bands, RSI, and MACD). Indicator warm-up values remain missing so future observations are not used to fill them.

## Run it

Requires Python 3.10 or newer and the packages in `requirements.txt`.

```bash
git clone https://github.com/Dhruv-Anaylst/stock-forecasting-lstm.git
cd stock-forecasting-lstm
python -m venv .venv
```

Activate the virtual environment for your shell, then install dependencies and run a model: 

```bash
pip install -r requirements.txt
python train.py --ticker AAPL --period 5y --model all
```

Choose a single model or adjust the chronological holdout fraction and LSTM epochs: 

```bash
python train.py --ticker MSFT --period 3y --model arima --test-size 0.2
python train.py --ticker AAPL --period 5y --model lstm --epochs 20
```

Available model choices are `arima`, `prophet`, `lstm`, and `all`. The `all` option requires Prophet to be installed; the script reports a clear error when a requested dependency or market data is unavailable.

## Limitations

This is an educational time-series example. It does not account for transaction costs, corporate actions beyond the provider’s adjusted data, or trading risk, and it is not financial advice. Forecast errors on one historical holdout do not predict future performance.

## License

See [LICENSE](LICENSE).
