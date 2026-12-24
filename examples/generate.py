"""Fictional business-day series with two changes in return volatility."""

from pathlib import Path
import numpy as np
import pandas as pd


def fixture():
    rng = np.random.default_rng(318)
    z = rng.normal(size=500)
    daily_scale = np.repeat([0.008, 0.018, 0.010], [330, 90, 80])
    returns = 0.00025 + daily_scale * z
    for j in range(1, len(returns)):
        returns[j] += 0.14 * returns[j - 1]
    return pd.DataFrame(
        {
            "Date": pd.bdate_range("2023-01-02", periods=500),
            "Close": (100 * np.exp(returns.cumsum())).round(4),
        }
    )


if __name__ == "__main__":
    fixture().to_csv(
        Path(__file__).with_name("synthetic.csv"), index=False, lineterminator="\n"
    )
