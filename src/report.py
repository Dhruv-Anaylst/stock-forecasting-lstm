"""Publication figures and paired, moving-block sensitivity summaries."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from src.benchmark import summarize

COLORS = {
    "persistence": "#172d48",
    "drift": "#8c67ae",
    "arima": "#007c72",
    "lstm": "#c65036",
    "prophet": "#956407",
}
LABELS = {
    "persistence": "Persistence",
    "drift": "Drift",
    "arima": "ARIMA",
    "lstm": "LSTM",
    "prophet": "Prophet",
}
INK = "#172d48"
MUTED = "#4b6275"


def uncertainty(df, length=3):
    """Pair models on dates, then resample contiguous, circular runs of fold MAE differences."""
    mae = df.assign(loss=df.error.abs()).pivot_table(
        index="fold", columns="model", values="loss"
    )
    if mae.isna().any().any() or len(mae) < length:
        raise ValueError("Require a balanced panel of at least three folds")
    n = len(mae)
    rng = np.random.default_rng(70)
    origins = rng.integers(n, size=(4000, int(np.ceil(n / length))))
    blocks = (origins[:, :, None] + np.arange(length)) % n
    indices = blocks.reshape(len(origins), -1)[:, :n]
    out = []
    for model in mae:
        if model == "persistence":
            continue
        delta = (mae[model] - mae.persistence).to_numpy()
        lo, hi = np.quantile(delta[indices].mean(1), [0.025, 0.975])
        out.append(
            dict(
                model=model,
                folds=n,
                block=length,
                better_folds=int((delta < 0).sum()),
                delta=delta.mean(),
                lower=lo,
                upper=hi,
            )
        )
    return pd.DataFrame(out)


def canvas(title, sub, source):
    fig = plt.figure(figsize=(12.6, 6.6), facecolor="#f8fafc")
    fig.text(
        0.055,
        0.914,
        "FORECAST EVALUATION    /    " + source.upper(),
        fontsize=10,
        color="#007c72",
        weight="bold",
    )
    fig.text(0.055, 0.84, title, fontsize=23, color=INK, weight="bold")
    fig.text(0.055, 0.786, sub, fontsize=11.5, color=MUTED)
    return fig


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=MUTED, length=0, pad=7, labelsize=10)
    ax.set_axisbelow(True)
    ax.set_facecolor("none")
    ax.grid(axis="y", color="#dbe4ec", lw=0.9)


def render(path):
    info = json.loads((path / "run.json").read_text())
    df = pd.read_csv(path / "forecasts.csv")
    stats = summarize(df)
    resampling = uncertainty(df)
    resampling.to_csv(
        path / "paired.csv", index=False, float_format="%.7f", lineterminator="\n"
    )
    print(resampling.round(4).to_string(index=False))
    dest = path / "figures"
    dest.mkdir(exist_ok=True)
    fig = canvas(
        "Does a fitted model beat the last close?",
        f"{info['folds']} nonoverlapping blocks  /  {info['horizon']}-step forecasts  /  Lower absolute error is better",
        info["source"],
    )
    ax = fig.add_axes([0.08, 0.19, 0.425, 0.46])
    style(ax)
    ax.set_title(
        "Mean absolute error by horizon",
        loc="left",
        color=INK,
        fontweight="bold",
        pad=18,
    )
    for m, g in stats[stats.step > 0].groupby("model"):
        ax.plot(
            g.step,
            g.MAE,
            color=COLORS[m],
            lw=2.2,
            marker="o",
            ms=4,
            label=LABELS[m],
            ls="--" if m in ("persistence", "drift") else "-",
            zorder=6 if m == "persistence" else 3,
        )
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Sessions after forecast origin", labelpad=10, color=MUTED)
    ax.legend(
        frameon=False, fontsize=9, ncol=3, loc="upper left", bbox_to_anchor=(0, 0.995)
    )
    ax.set_ylim(0, stats.MAE.max() * 1.35)
    ax = fig.add_axes([0.645, 0.19, 0.296, 0.46])
    style(ax)
    ax.set_title(
        "MAE difference vs. persistence",
        loc="left",
        color=INK,
        fontweight="bold",
        pad=18,
    )
    ax.set_xscale("symlog", linthresh=0.10)
    ax.set_xticks([-0.1, 0, 0.1, 1, 10], ["−0.1", "0", "0.1", "1", "10"])
    ax.axvline(0, lw=1.5, color=INK, ls=":")
    for j, r in resampling.iterrows():
        c = COLORS[r.model]
        ax.plot([r.lower, r.upper], [j, j], color=c, lw=4, solid_capstyle="round")
        ax.scatter(r.delta, j, color=c, edgecolors="white", s=90, zorder=3)
        ax.text(
            r.delta,
            j + 0.18,
            f"{r.delta:+.3f}",
            ha="center",
            color=c,
            fontsize=10,
            weight="bold",
        )
    ax.set_yticks(range(len(resampling)), [LABELS[m] for m in resampling.model])
    ax.set_ylim(-0.45, len(resampling) - 0.35)
    ax.margins(x=0.14)
    ax.set_xlabel(
        "Symmetric log scale  /  negative favors model", labelpad=10, color=MUTED
    )
    fig.text(
        0.055,
        0.04,
        "Dots show paired differences in price units. Lines show 95% resampling ranges from runs of three neighboring blocks.",
        fontsize=10,
        color=MUTED,
    )
    fig.savefig(dest / "comparison.png", dpi=150)
    plt.close(fig)
    band = df[(df.model == "persistence") & df.covered.notna()].copy()
    if band.empty:
        return
    label = f"{info['level']:.0%} target    /    {band.covered.mean():.0%} observed coverage    /    {len(band)} eligible points"
    fig = canvas("How wide is the baseline error band?", label, info["source"])
    ax = fig.add_axes([0.085, 0.19, 0.855, 0.49])
    style(ax)
    x = np.arange(1, len(band) + 1)
    ax.fill_between(
        x,
        band.lower.to_numpy(),
        band.upper.to_numpy(),
        color="#bde6df",
        alpha=0.85,
        label="Prior absolute errors",
    )
    ax.plot(x, band.forecast, color="#007c72", lw=1.7, ls="--", label="Persistence")
    ax.plot(x, band.actual, color=INK, lw=2, label="Observed close")
    outside = band.covered == 0
    ax.scatter(
        x[outside],
        band.actual[outside],
        color="#c65036",
        s=42,
        zorder=4,
        label="Outside band",
    )
    ax.legend(ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.set_xlim(0, len(band) + 1)
    ax.set_ylabel("Price units", color=MUTED)
    ax.set_xlabel("Session in evaluation period after warm-up", color=MUTED, labelpad=8)
    fig.text(
        0.055,
        0.04,
        "Each forecast block starts from the latest observed close. Widths use errors at the same horizon from completed blocks only.",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(dest / "intervals.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--path", type=Path, default=Path("reports"))
    render(cli.parse_args().path)
