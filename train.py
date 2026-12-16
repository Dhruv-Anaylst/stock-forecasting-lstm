"""Run time-series forecasts and report holdout metrics."""
from __future__ import annotations
import argparse
import math
import numpy as np
import pandas as pd
from src.data_collector import download_stock_data
from src.evaluation import calculate_metrics
from src.utils import set_seed

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate forecasts on a chronological holdout.")
    parser.add_argument("--ticker", default="AAPL")
    parser.add_argument("--period", default="5y")
    parser.add_argument("--model", choices=["arima", "prophet", "lstm", "all"], default="all")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=20)
    return parser.parse_args()

def forecast_arima(train, horizon):
    from src.arima_model import fit_arima, forecast_arima as predict
    return predict(fit_arima(train, order=(1, 1, 1)), steps=horizon)

def forecast_prophet(train, test_index):
    from src.prophet_model import fit_prophet, prepare_prophet_data
    model = fit_prophet(prepare_prophet_data(train.to_frame(name="Close")))
    if model is None:
        raise RuntimeError("Prophet is unavailable. Install dependencies from requirements.txt.")
    future = pd.DataFrame({"ds": pd.to_datetime(test_index)})
    return model.predict(future)["yhat"].to_numpy(dtype=float)

def forecast_lstm(train, horizon, epochs):
    from sklearn.preprocessing import MinMaxScaler
    from src.lstm_model import build_lstm_model, create_sequences
    sequence_length = 60
    if len(train) <= sequence_length:
        raise ValueError("LSTM needs more than 60 training observations.")
    scaler = MinMaxScaler()
    values = scaler.fit_transform(train.to_numpy(dtype=float).reshape(-1, 1))
    x_train, y_train = create_sequences(values, seq_length=sequence_length)
    model = build_lstm_model((sequence_length, 1))
    model.fit(x_train, y_train, epochs=epochs, batch_size=32, shuffle=False, verbose=0)
    context = values[-sequence_length:].reshape(1, sequence_length, 1)
    forecasts = []
    for _ in range(horizon):
        value = float(model.predict(context, verbose=0)[0, 0])
        forecasts.append(value)
        context = np.concatenate([context[:, 1:, :], np.array(value).reshape(1, 1, 1)], axis=1)
    return scaler.inverse_transform(np.array(forecasts).reshape(-1, 1)).ravel()

def main():
    args = parse_args()
    if not 0 < args.test_size < 0.5:
        raise SystemExit("--test-size must be greater than 0 and less than 0.5.")
    if args.epochs < 1:
        raise SystemExit("--epochs must be at least 1.")
    set_seed(42)
    df = download_stock_data(ticker=args.ticker, period=args.period)
    if "Close" not in df.columns:
        raise ValueError("Downloaded data has no Close price column.")
    prices = df["Close"].dropna().astype(float)
    if len(prices) < 100:
        raise ValueError("At least 100 valid daily closing prices are required.")
    split = len(prices) - max(1, math.ceil(len(prices) * args.test_size))
    train, test = prices.iloc[:split], prices.iloc[split:]
    if len(train) < 61:
        raise ValueError("Training split must contain at least 61 observations.")
    forecasts = {
        "arima": lambda: forecast_arima(train, len(test)),
        "prophet": lambda: forecast_prophet(train, test.index),
        "lstm": lambda: forecast_lstm(train, len(test), args.epochs),
    }
    models = list(forecasts) if args.model == "all" else [args.model]
    print(f"{args.ticker} | train={len(train)} rows | test={len(test)} rows")
    print(f"{'Model':<12} {'RMSE':>12} {'MAE':>12} {'MAPE (%)':>12} {'R²':>10}")
    print("-" * 62)
    baseline = np.full(len(test), train.iloc[-1], dtype=float)
    metrics = calculate_metrics(test.to_numpy(), baseline)
    print(f"{'Naive':<12} {metrics['RMSE']:>12.4f} {metrics['MAE']:>12.4f} {metrics['MAPE']:>12.2f} {metrics['R2']:>10.4f}")
    for name in models:
        prediction = np.asarray(forecasts[name](), dtype=float).reshape(-1)
        if len(prediction) != len(test):
            raise ValueError(f"{name} returned {len(prediction)} forecasts for {len(test)} test rows.")
        metrics = calculate_metrics(test.to_numpy(), prediction)
        print(f"{name:<12} {metrics['RMSE']:>12.4f} {metrics['MAE']:>12.4f} {metrics['MAPE']:>12.2f} {metrics['R2']:>10.4f}")

if __name__ == "__main__":
    main()
