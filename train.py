"""Benchmark closing-price forecasts on expanding windows or one final holdout."""

import argparse
import json
import math
from pathlib import Path
import pandas as pd
import yaml
from src.benchmark import models, walk, summarize
from src.data_collector import download_stock_data
from src.utils import set_seed

ROOT = Path(__file__).resolve().parent


def main():
    defaults = yaml.safe_load(
        (ROOT / "config/model_config.yaml").read_text(encoding="utf8")
    )
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="CSV with Date and Close columns")
    source.add_argument("--ticker", help="Opt into downloading adjusted prices")
    parser.add_argument("--period", default="5y")
    parser.add_argument(
        "--model",
        choices=["arima", "prophet", "lstm", "all", "baselines"],
        default="all",
    )
    parser.add_argument(
        "--test-size", type=float, help="Use one chronological holdout of this fraction"
    )
    parser.add_argument("--out", type=Path, default=Path("runs/latest"))
    for k, value in defaults.items():
        parser.add_argument("--" + k.replace("_", "-"), type=type(value), default=value)
    args = parser.parse_args()
    set_seed()
    if args.ticker:
        prices = download_stock_data(ticker=args.ticker, period=args.period)["Close"]
        label = "provider"
    else:
        prices = pd.read_csv(
            args.input or ROOT / "examples/synthetic.csv",
            parse_dates=["Date"],
            index_col="Date",
        )["Close"]
        label = "csv" if args.input else "synthetic"
    if args.test_size is not None:
        if not 0 < args.test_size < 0.5:
            parser.error("Use a test fraction between zero and 0.5")
        args.folds, args.horizon = 1, math.ceil(args.test_size * len(prices))
    if min(args.epochs, args.lookback) < 1:
        parser.error("Epoch count and lookback must be positive")
    selected = {
        k: f
        for k, f in models(args.epochs, args.lookback).items()
        if k in ("persistence", "drift", args.model) or args.model == "all"
    }
    results = walk(
        prices, selected, args.folds, args.horizon, args.level, args.minimum_blocks
    )
    summary = summarize(results)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in (("forecasts", results), ("metrics", summary)):
        table.to_csv(
            args.out / f"{name}.csv",
            index=False,
            float_format="%.8f",
            lineterminator="\n",
        )
    info = {k: getattr(args, k) for k in defaults}
    info.update(source=label, model=args.model, seed=42, observations=len(prices))
    (args.out / "run.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf8"
    )
    print(summary[summary.step == 0].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
