"""Compare predicting log listeners with predicting log plays: MAE and MSE on test songs.

    figures/listeners_vs_plays.png   baseline, spectrogram model and spectrogram + metadata model for each target

Needs results/model_{a,c}_predictions.csv and results/model_{a,c}_plays_predictions.csv.

    python src/make_target_figure.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch, PathPatch  # noqa: E402
from matplotlib.path import Path as DrawPath  # noqa: E402

from make_figures import FIGURES, ROOT  # noqa: E402

RESULTS = ROOT / "results"
TARGETS = {"Listeners": ("listeners", ""), "Plays": ("playcount", "_plays")}
MODELS = [("Baseline (median guess)", "#F59E0B"), ("Spectrograms", "#3B82F6"),
          ("Spectrograms + metadata", "#10B981")]
INK, MUTED, GRIDLINE = "#0F172A", "#64748B", "#E2E8F0"
PX = 72 / 100  # points per pixel at the figure's 100 dpi layout size
RADIUS_PX = 6


def test_errors():
    """Test-set errors of the baseline and both models, for each target."""
    errors = {}
    for name, (target, suffix) in TARGETS.items():
        a = pd.read_csv(RESULTS / f"model_a{suffix}_predictions.csv", dtype={"deezer_id": str})
        c = pd.read_csv(RESULTS / f"model_c{suffix}_predictions.csv", dtype={"deezer_id": str})
        a = a[a["split"] == "test"]
        c = c[c["split"] == "test"].set_index("deezer_id").loc[a["deezer_id"]]
        y = a[f"log_{target}"].to_numpy()
        median = json.loads((RESULTS / f"model_a{suffix}.json").read_text())["baseline_median"]
        errors[name] = [median - y, a[f"predicted_log_{target}"].to_numpy() - y,
                        c[f"predicted_log_{target}"].to_numpy() - y]
    return errors, len(y)


def rounded_bar(ax, x0, width, height, color):
    """A bar with rounded top corners (RADIUS_PX) and a flat bottom, in data coordinates."""
    bbox = ax.get_window_extent()
    (xmin, xmax), (ymin, ymax) = ax.get_xlim(), ax.get_ylim()
    rx = min(RADIUS_PX / bbox.width * (xmax - xmin), width / 2)
    ry = min(RADIUS_PX / bbox.height * (ymax - ymin), height)
    x1, top = x0 + width, height
    vertices = [(x0, 0), (x0, top - ry), (x0, top), (x0 + rx, top), (x1 - rx, top), (x1, top),
                (x1, top - ry), (x1, 0), (x0, 0)]
    codes = [DrawPath.MOVETO, DrawPath.LINETO, DrawPath.CURVE3, DrawPath.CURVE3, DrawPath.LINETO,
             DrawPath.CURVE3, DrawPath.CURVE3, DrawPath.LINETO, DrawPath.CLOSEPOLY]
    ax.add_patch(PathPatch(DrawPath(vertices, codes), facecolor=color, edgecolor="none", alpha=0.9, zorder=2))


def main():
    errors, n = test_errors()
    metrics = {"Mean absolute error (MAE)": lambda e: np.abs(e).mean(),
               "Mean squared error (MSE)": lambda e: (e ** 2).mean()}
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "Arial", "sans-serif"]})
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), dpi=100)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.76, bottom=0.11, wspace=0.18)
    fig.text(0.04, 0.955, "Adding metadata roughly doubles the improvement over guessing",
             fontsize=16 * PX, fontweight="bold", color=INK, ha="left")
    fig.text(0.04, 0.905, f"Test-set error when predicting log listeners or log plays, {n:,} held-out songs. "
             "Lower is better; percentages are the change from the baseline.",
             fontsize=12 * PX, color=MUTED, ha="left")

    width, gap = 0.22, 0.04
    x = np.arange(len(TARGETS))
    rows = []
    for ax, (metric, f) in zip(axes, metrics.items()):
        values = np.array([[f(e) for e in errors[t]] for t in TARGETS])  # targets x models
        ax.set_xlim(-0.5, len(TARGETS) - 0.5)
        ax.set_ylim(0, values.max() * 1.22)
        for j, (model, color) in enumerate(MODELS):
            offset = (j - 1) * (width + gap) - width / 2
            for i in range(len(TARGETS)):
                v, base = values[i, j], values[i, 0]
                rounded_bar(ax, x[i] + offset, width, v, color)
                center = x[i] + offset + width / 2
                ax.annotate(f"{v:.2f}", (center, v), xytext=(0, 14 if j else 4), textcoords="offset points",
                            ha="center", va="bottom", fontsize=11 * PX, color=INK, fontweight="bold")
                if j:
                    # Change from the baseline: (model error - baseline error) / baseline error.
                    ax.annotate(f"{(v - base) / base:+.0%}".replace("-", "−"), (center, v), xytext=(0, 3),
                                textcoords="offset points", ha="center", va="bottom", fontsize=10 * PX,
                                color=MUTED)
        rows += [[metric, t, *values[i]] for i, t in enumerate(TARGETS)]
        ax.set_title(metric, loc="left", fontsize=12 * PX, fontweight="bold", color=INK, pad=10)
        ax.set_xticks(x, list(TARGETS))
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRIDLINE)
        ax.tick_params(axis="both", labelsize=11 * PX, colors=MUTED, length=0, pad=6)
        ax.tick_params(axis="x", labelsize=12 * PX, colors=INK)
        ax.yaxis.grid(True, color=GRIDLINE, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Error on the log scale", fontsize=11 * PX, color=MUTED, labelpad=8)
    handles = [Patch(facecolor=color, alpha=0.9, label=model) for model, color in MODELS]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.035, 0.885), ncol=3, frameon=False,
               fontsize=11 * PX, labelcolor=INK, handlelength=1.2, handleheight=1.0, columnspacing=1.8)
    path = FIGURES / "listeners_vs_plays.png"
    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.35)

    table = pd.DataFrame(rows, columns=["metric", "target", *[m for m, _ in MODELS]])
    for m, _ in MODELS[1:]:
        table[f"{m} vs baseline"] = (table[m] - table[MODELS[0][0]]) / table[MODELS[0][0]]
    print(table.round(3).to_string(index=False))
    print("\nMAE gain over the baseline (baseline error minus model error), with 95% bootstrap intervals:")
    rng = np.random.default_rng(42)
    for t, (base, *models) in errors.items():
        for (m, _), e in zip(MODELS[1:], models):
            gain = np.abs(base) - np.abs(e)
            means = gain[rng.integers(0, len(gain), (10000, len(gain)))].mean(axis=1)
            low, high = np.percentile(means, [2.5, 97.5])
            print(f"  {t:<10}{m:<25}{gain.mean():.3f}  ({low:.3f} to {high:.3f})")
    print(f"Saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
