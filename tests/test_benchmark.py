from pathlib import Path
import pandas as pd
import numpy as np
import pytest

from src.benchmark import models, walk, summarize
from src.data_collector import add_technical_indicators
from src.evaluation import previous_radius, calculate_metrics
from src.lstm_model import create_sequences, predict
from src.report import uncertainty
from examples.generate import fixture


@pytest.fixture
def series():
    return fixture().set_index("Date").Close.iloc[:120]


def test_prefix_only(series):
    seen = []

    def recorder(history, dates):
        assert history.index.max() < dates.min()
        seen.append(len(history))
        return np.full(len(dates), history.iloc[-1])

    df = walk(series, {"recorder": recorder}, 3, 5)
    assert seen == [105, 110, 115]
    assert df.target.nunique() == 15
    assert df.groupby("fold").forecast.nunique().eq(1).all()


def test_future_mutation_cannot_change_earlier_fits(series):
    changed = series.copy()
    changed.iloc[-8:] *= 10
    methods = {
        k: v for k, v in models(1, 10).items() if k in ("persistence", "drift", "arima")
    }
    before = walk(series, methods, 3, 8)
    after = walk(changed, methods, 3, 8)
    np.testing.assert_allclose(before.forecast, after.forecast)
    assert not before.actual.equals(after.actual)


def test_radius_uses_earlier_blocks_and_same_step(series):
    df = walk(
        series, {"persistence": models(1, 5)["persistence"]}, 8, 4, level=0.5, minimum=3
    )
    assert df[df.fold <= 3].lower.isna().all()
    prior = df[(df.fold < 4) & (df.step == 2)].error.abs()
    row = df[(df.fold == 4) & (df.step == 2)].iloc[0]
    assert row.forecast - row.lower == pytest.approx(prior.median())


def test_order_statistic():
    assert previous_radius([1, 3, -4, 2], level=0.8, minimum=3) == 4
    assert previous_radius([1, 3, -4, 2], level=0.9, minimum=3) is None


@pytest.mark.parametrize("bad", [0, -5, np.nan, np.inf])
def test_invalid_price(series, bad):
    series.iloc[-1] = bad
    with pytest.raises(ValueError, match="positive"):
        walk(series, models(1, 5), 1, 5)


def test_bad_dates(series):
    with pytest.raises(ValueError, match="unique"):
        walk(series[::-1], models(1, 5), 1, 5)
    with pytest.raises(ValueError, match="unique"):
        walk(pd.concat([series, series.tail(1)]), models(1, 5), 1, 5)


@pytest.mark.parametrize("bad", [[1, 2], [1, np.inf, 2], [[1, 2, 3]]])
def test_malformed_forecasts(series, bad):
    with pytest.raises(ValueError, match="malformed"):
        walk(series, {"broken": lambda a, b: bad}, 2, 3)


def test_indicators_use_past(series):
    base = add_technical_indicators(series.to_frame())
    assert base.SMA_20.isna().sum() == 19
    pd.testing.assert_frame_equal(
        base.head(60), add_technical_indicators(series.head(60).to_frame())
    )


def test_window_alignment():
    x, y = create_sequences(np.arange(8)[:, None], 3)
    np.testing.assert_array_equal(x[-1, :, 0], [4, 5, 6])
    np.testing.assert_array_equal(y, [3, 4, 5, 6, 7])


def test_stationary_series_baseline():
    np.testing.assert_allclose(predict(np.ones(80), 4, 1), 1)
    assert calculate_metrics([1, 1], [0, 1])["R2"] is None
    assert calculate_metrics([0, 1], [0, 1])["MAPE"] is None


def test_trained_lstm(series):
    a = predict(series, 4, 1, 10)
    b = predict(series, 4, 1, 10)
    assert (a > 0).all() and a.shape == (4,)
    np.testing.assert_allclose(a, b)


def test_committed_panel_reconciles():
    root = Path(__file__).resolve().parents[1]
    panel = pd.read_csv(root / "reports/forecasts.csv")
    source = pd.read_csv(root / "examples/synthetic.csv").set_index("Date").Close
    assert len(panel) == 1000 and (panel.origin < panel.target).all()
    assert not panel.duplicated(["model", "target"]).any()
    np.testing.assert_allclose(panel.actual, source.loc[panel.target])
    np.testing.assert_allclose(panel.actual - panel.forecast, panel.error, atol=1e-7)
    actual = summarize(panel)
    expected = pd.read_csv(root / "reports/metrics.csv")
    pd.testing.assert_frame_equal(actual, expected, atol=1e-6, rtol=1e-6)
    pd.testing.assert_frame_equal(
        uncertainty(panel), pd.read_csv(root / "reports/paired.csv"), atol=1e-6
    )
    assert actual.query("step==0").band_n.eq(100).all()
