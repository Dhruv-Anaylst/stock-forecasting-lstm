"""Statistical model wrapper. Never fabricate a diagnostic when fitting fails."""

import numpy as np


def test_stationarity(series):
    from statsmodels.tsa.stattools import adfuller

    stat, p, *_ = adfuller(series.dropna())
    return {
        "adf_statistic": float(stat),
        "p_value": float(p),
        "is_stationary": bool(p < 0.05),
    }


def fit_arima(train_series, order=(1, 1, 1)):
    from statsmodels.tsa.arima.model import ARIMA

    return ARIMA(np.asarray(train_series, dtype=float), order=order).fit()


def forecast_arima(fitted_model, steps=30):
    return np.asarray(fitted_model.forecast(steps=steps), dtype=float)
