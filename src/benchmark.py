"""Expanding, nonoverlapping test blocks on one price series."""

from collections import defaultdict
import numpy as np
import pandas as pd
from src.evaluation import previous_radius, calculate_metrics


def validate(series):
    if not isinstance(series.index, pd.DatetimeIndex) or series.index.hasnans:
        raise ValueError("A complete DatetimeIndex is required")
    if series.index.has_duplicates or not series.index.is_monotonic_increasing:
        raise ValueError("Dates must be unique and increasing")
    values = series.to_numpy(dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Expected one finite positive Close per row")


def models(epochs, lookback):
    def arima(train, dates):
        from src.arima_model import fit_arima, forecast_arima

        fit = fit_arima(train)
        if not fit.mle_retvals["converged"]:
            raise RuntimeError("ARIMA failed to converge. Inspect this origin.")
        return forecast_arima(fit, len(dates))

    def prophet(train, dates):
        from src.prophet_model import (
            prepare_prophet_data,
            fit_prophet,
            forecast_prophet,
        )

        return forecast_prophet(
            fit_prophet(prepare_prophet_data(train.to_frame("Close"))), dates
        )

    def lstm(train, dates):
        from src.lstm_model import predict

        return predict(train, len(dates), epochs, lookback)

    return {
        "persistence": lambda x, d: np.repeat(x.iloc[-1], len(d)),
        "drift": lambda x, d: x.iloc[-1]
        + np.arange(1, len(d) + 1) * (x.iloc[-1] - x.iloc[0]) / (len(x) - 1),
        "arima": arima,
        "prophet": prophet,
        "lstm": lstm,
    }


def walk(series, methods, folds, horizon, level=0.8, minimum=10):
    validate(series)
    start = len(series) - folds * horizon
    if min(folds, horizon) < 1 or start < 30 or not methods:
        raise ValueError(
            "Need methods, positive folds and horizon and at least 30 training rows"
        )
    errors = defaultdict(list)
    rows = []
    for j in range(folds):
        stop = start + j * horizon
        train = series.iloc[:stop]
        dates = series.index[stop : stop + horizon]
        scale = np.abs(np.diff(train.to_numpy())).mean()
        for name, forecaster in methods.items():
            preds = np.asarray(forecaster(train.copy(), dates), dtype=float)
            if preds.shape != (horizon,) or not np.isfinite(preds).all():
                raise ValueError(f"{name} returned malformed forecasts at fold {j + 1}")
            for h, (date, pred) in enumerate(zip(dates, preds), 1):
                past = errors[name, h]
                radius = previous_radius(past, level, minimum)
                actual = float(series.iloc[stop + h - 1])
                err = actual - pred
                rows.append(
                    dict(
                        model=name,
                        fold=j + 1,
                        n_train=stop,
                        origin=train.index[-1].date(),
                        target=date.date(),
                        step=h,
                        actual=actual,
                        forecast=pred,
                        error=err,
                        scaled_abs=abs(err) / scale if scale > 0 else None,
                        lower=pred - radius if radius is not None else None,
                        upper=pred + radius if radius is not None else None,
                        covered=int(abs(err) <= radius) if radius is not None else None,
                    )
                )
                past.append(err)
    return pd.DataFrame(rows)


def summarize(df):
    result = []
    for model, group in df.groupby("model", sort=False):
        for step in [0, *sorted(group.step.unique())]:
            g = group if not step else group[group.step == step]
            metrics = calculate_metrics(g.actual, g.forecast)
            result.append(
                dict(
                    model=model,
                    step=step,
                    n=len(g),
                    **metrics,
                    MASE=g.scaled_abs.mean(),
                    bias=g.error.mean(),
                    band_n=g.covered.count(),
                    coverage=g.covered.mean(),
                    width=(g.upper - g.lower).mean(),
                )
            )
    summary = pd.DataFrame(result)
    base = summary[summary.model == "persistence"].set_index("step").MAE
    summary["skill"] = 1 - summary.MAE / summary.step.map(base).replace(0, np.nan)
    return summary
