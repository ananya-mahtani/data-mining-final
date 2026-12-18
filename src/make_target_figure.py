"""Compare both models with the baseline on percentage error, for log listeners and log plays.

    figures/listeners_vs_plays.png   baseline, spectrogram model and spectrogram + metadata model for each target

Relative error is total absolute error divided by the total actual value, on the log values
the models predict: sum|actual - predicted| / sum(actual), which equals MAE / mean(actual).

Needs results/model_a{,_plays}_predictions.csv and results/mlp{,_plays}_predictions.csv.

    python src/make_target_figure.py
"""
import json

import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from make_figures import (BASELINE_COLOR, FIGURES, INK, META_COLOR, MUTED, PX, ROOT, SPECTRO_COLOR, GRIDLINE,
                          header, legend, plt, rounded_bar, save)

RESULTS = ROOT / "results"
TARGETS = {"Listeners": ("listeners", ""), "Plays": ("playcount", "_plays")}
MODELS = [("Baseline (median guess)", BASELINE_COLOR), ("Spectrograms", SPECTRO_COLOR),
          ("Spectrograms + metadata", META_COLOR)]


def test_predictions():
    """For each target: actual log values and the three sets of predictions on the test songs."""
    out = {}
    for name, (target, suffix) in TARGETS.items():
        a = pd.read_csv(RESULTS / f"model_a{suffix}_predictions.csv", dtype={"deezer_id": str})
        # Spectrograms + metadata: the version with one hidden layer (train_mlp_head.py), which beat
        # the single linear layer on validation. For spectrograms alone the hidden layer made no real
        # difference, so that model stays the linear one.
        c = pd.read_csv(RESULTS / f"mlp{suffix}_predictions.csv", dtype={"deezer_id": str})
        a = a[a["split"] == "test"]
        c = c[c["split"] == "test"].set_index("deezer_id").loc[a["deezer_id"]]
        y = a[f"log_{target}"].to_numpy()
        median = json.loads((RESULTS / f"model_a{suffix}.json").read_text())["baseline_median"]
        out[name] = (y, [np.full_like(y, median), a[f"predicted_log_{target}"].to_numpy(),
                         c["predicted_spectrograms_metadata"].to_numpy()])
    return out


def relative_error(y, prediction):
    """sum|actual - predicted| / sum(actual) on the log scale (the 1/n in MAE and the mean cancel)."""
    return float(np.abs(y - prediction).sum() / y.sum())


def main():
    data = test_predictions()
    n = len(next(iter(data.values()))[0])
    values = np.array([[relative_error(y, p) for p in preds] for y, preds in data.values()])  # targets x models

    fig, ax = plt.subplots(figsize=(8, 5.2))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.72, bottom=0.1)
    header(fig, "Adding metadata more than doubles the improvement over guessing",
           f"Relative error on {n:,} held-out songs: total |actual − predicted| ÷ total actual, on the log scale. "
           "Lower is better.")
    legend(fig, [Patch(facecolor=c, alpha=0.9, label=m) for m, c in MODELS], 0.9)
    width, gap = 0.22, 0.04
    x = np.arange(len(TARGETS))
    ax.set_xlim(-0.5, len(TARGETS) - 0.5)
    ax.set_ylim(0, values.max() * 1.18)
    for j, (_, color) in enumerate(MODELS):
        offset = (j - 1) * (width + gap) - width / 2
        for i in range(len(TARGETS)):
            v = values[i, j]
            rounded_bar(ax, x[i] + offset, width, v, color)
            ax.annotate(f"{v:.1%}", (x[i] + offset + width / 2, v), xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=11 * PX, color=INK, fontweight="bold")
    ax.set_xticks(x, list(TARGETS))
    ax.tick_params(axis="x", colors=INK, labelsize=12 * PX)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_ylabel("Relative error")
    ax.yaxis.grid(True, color=GRIDLINE, lw=0.8)
    ax.set_axisbelow(True)
    save(fig, "listeners_vs_plays.png")

    table = pd.DataFrame(values, index=list(TARGETS), columns=[m for m, _ in MODELS])
    print((table * 100).round(1).to_string())
    print("\nGain over the baseline in percentage points, with 95% bootstrap intervals:")
    rng = np.random.default_rng(42)
    for t, (y, (base, *models)) in data.items():
        idx = rng.integers(0, len(y), (10000, len(y)))
        for (m, _), p in zip(MODELS[1:], models):
            gains = (np.abs(y - base)[idx].sum(1) - np.abs(y - p)[idx].sum(1)) / y[idx].sum(1)
            low, high = np.percentile(gains, [2.5, 97.5])
            print(f"  {t:<10}{m:<25}{relative_error(y, base) - relative_error(y, p):.1%}  ({low:.1%} to {high:.1%})")
    print("Saved figures/listeners_vs_plays.png")


if __name__ == "__main__":
    main()
