"""Date-aware forecast at the exact future session dates supplied by the caller."""

import pandas as pd


def prepare_prophet_data(df):
    return pd.DataFrame(
        {"ds": pd.to_datetime(df.index).tz_localize(None), "y": df["Close"].values}
    )


def fit_prophet(df_prophet):
    from prophet import Prophet

    return Prophet(
        daily_seasonality=False,
        weekly_seasonality=True,
        yearly_seasonality=False,
        uncertainty_samples=0,
    ).fit(df_prophet, seed=42)


def forecast_prophet(model, test_index):
    future = pd.DataFrame({"ds": pd.to_datetime(test_index).tz_localize(None)})
    return model.predict(future)["yhat"].to_numpy(dtype=float)
