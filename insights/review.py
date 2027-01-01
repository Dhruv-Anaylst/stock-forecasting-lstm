"""Can one evaluation block reverse the ranking?"""

from collections import defaultdict
from statistics import mean

from .figure import Bar, read, report

SOURCE = "reports/forecasts.csv"


def differences(data):
    paired = defaultdict(dict)
    for row in data:
        model = row["model"]
        if model not in ("arima", "persistence"):
            continue
        key = int(row["fold"]), int(row["step"]), row["target"]
        if model in paired[key]:
            raise ValueError("Repeated prediction")
        paired[key][model] = float(row["actual"]), float(row["forecast"])
    blocks = defaultdict(list)
    for (fold, _, _), pair in paired.items():
        if len(pair) != 2:
            raise ValueError("Unpaired forecast")
        y, a = pair["arima"]
        same, b = pair["persistence"]
        if y != same:
            raise ValueError("Different observations")
        blocks[fold].append(abs(a - y) - abs(b - y))
    if len(blocks) < 3 or {len(v) for v in blocks.values()} != {10}:
        raise ValueError("Expected complete ten-step blocks")
    means = {k: mean(v) for k, v in blocks.items()}
    removed = {k: mean(v for j, v in means.items() if j != k) for k in means}
    return mean(means.values()), removed


def calculate():
    full, other = differences(read(SOURCE))
    low = min(other, key=other.get)
    high = max(other, key=other.get)

    def result(label, v, tag):
        return Bar(label, v, f"{v:+.4f}", tag)

    return [
        result("Full sample", full, f"{len(other)} evaluation blocks"),
        result(f"Omit block {low}", other[low], "Lowest remaining difference"),
        result(f"Omit block {high}", other[high], "Highest remaining difference"),
    ]


if __name__ == "__main__":
    report(
        "Can one evaluation block reverse the ranking?",
        "Synthetic series  /  ARIMA MAE minus last-close MAE",
        calculate(),
    )
