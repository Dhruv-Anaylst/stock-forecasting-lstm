# %% [markdown]
# # Walk-forward evaluation
# Run from the repository root after producing reports with train.py.
# Each plotted estimate is an actual out-of-sample prediction.

# %%
from pathlib import Path
import pandas as pd
from matplotlib import pyplot as plt

root = Path("reports") if Path("reports").exists() else Path("../reports")
panel = pd.read_csv(root / "forecasts.csv", parse_dates=["origin", "target"])
assert (panel.origin < panel.target).all()
assert panel.groupby("target").actual.nunique().max() == 1
print(panel.groupby("model").error.apply(lambda series: series.abs().mean()))

# %% [markdown]
# Compare losses on exactly the same dates. A positive gap means persistence won.

# %%
by_fold = panel.assign(loss=panel.error.abs()).pivot_table(
    index="fold", columns="model", values="loss"
)
print(by_fold.subtract(by_fold.persistence, axis=0).describe())
fig, ax = plt.subplots(figsize=(11, 4))
by_fold.plot(ax=ax, marker="o", title="Absolute error by forecast block")
ax.set_ylabel("Mean absolute error")
fig.tight_layout()
plt.show()
