"""Fetch market history and calculate trailing technical indicators."""

from __future__ import annotations

import pandas as pd


def download_stock_data(ticker: str = "AAPL", period: str = "5y") -> pd.DataFrame:
    """Download OHLCV history. Fail clearly instead of substituting synthetic prices."""
    if not ticker.strip() or len(ticker.split()) != 1 or "," in ticker:
        raise ValueError("Choose exactly one ticker")
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError(
            "Install yfinance from requirements.txt to download market data."
        ) from exc
    try:
        df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
    except Exception as exc:
        raise RuntimeError(f"Could not download data for {ticker}: {exc}") from exc
    if df.empty:
        raise ValueError(
            f"No market data returned for {ticker!r} and period {period!r}."
        )
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if "Close" not in df.columns:
        raise ValueError(f"Downloaded data for {ticker!r} has no Close column.")
    return df


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add moving averages, Bollinger Bands, RSI, and MACD. Warm-up NaNs remain."""
    df = df.copy()
    df["SMA_20"] = df["Close"].rolling(window=20).mean()
    df["SMA_50"] = df["Close"].rolling(window=50).mean()
    df["EMA_20"] = df["Close"].ewm(span=20, adjust=False).mean()
    rolling_std = df["Close"].rolling(window=20).std()
    df["BB_upper"] = df["SMA_20"] + 2 * rolling_std
    df["BB_lower"] = df["SMA_20"] - 2 * rolling_std

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(window=14).mean()
    loss = -delta.clip(upper=0).rolling(window=14).mean()
    relative_strength = gain / (loss + 1e-9)
    df["RSI"] = 100 - (100 / (1 + relative_strength))

    ema_12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema_26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema_12 - ema_26
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    return df
