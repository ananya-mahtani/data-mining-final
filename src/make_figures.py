"""Make the presentation figures from the spectrogram model's test-set predictions.

    figures/spectrogram_examples.png        one song each from low, middle and high popularity
    figures/predicted_vs_actual.png         test songs, predicted vs actual listeners
    figures/predicted_vs_actual_plays.png   the same for the model trained on plays
    figures/one_dance_spectrogram.png       Drake, "One Dance", for the example-row slide
    figures/error_by_quintile.png           percentage error of both models and the baseline, by popularity fifth

All figures share one editorial style (see make_target_figure.py for the listeners vs plays chart).

    python src/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch, PathPatch  # noqa: E402
from matplotlib.path import Path as DrawPath  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"

# Editorial style: Tailwind colours, muted text, light gridlines, no side spines.
INK, MUTED, GRIDLINE = "#0F172A", "#64748B", "#E2E8F0"
BASELINE_COLOR, SPECTRO_COLOR, META_COLOR = "#F59E0B", "#3B82F6", "#10B981"
RAMP = LinearSegmentedColormap.from_list(
    "blues", ["#FFFFFF", "#DBEAFE", "#93C5FD", "#3B82F6", "#1D4ED8", "#1E3A8A"])
PX = 72 / 100  # points per pixel at the 100 dpi layout size; figures are saved at 300 dpi
RADIUS_PX = 6
FONT = ["Helvetica Neue", "Helvetica", "Arial", "sans-serif"]

plt.rcParams.update({
    "font.family": FONT, "font.size": 11 * PX, "text.color": INK, "axes.labelcolor": MUTED,
    "axes.labelsize": 11 * PX, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 11 * PX,
    "ytick.labelsize": 11 * PX, "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 6,
    "ytick.major.pad": 6, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": GRIDLINE, "figure.dpi": 100, "savefig.dpi": 300, "savefig.facecolor": "white",
})


def header(fig, title, subtitle):
    """Left-aligned bold title and muted subtitle at the top of the figure."""
    height = fig.get_figheight()
    fig.text(0.04, 1 - 0.38 / height, title, fontsize=16 * PX, fontweight="bold", color=INK, ha="left")
    fig.text(0.04, 1 - 0.62 / height, subtitle, fontsize=12 * PX, color=MUTED, ha="left", va="top")


def legend(fig, handles, y_inches):
    """A one-row legend under the header, y_inches from the top of the figure."""
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.035, 1 - y_inches / fig.get_figheight()),
               ncol=len(handles), frameon=False, fontsize=11 * PX, labelcolor=INK, handlelength=1.2,
               handleheight=1.0, columnspacing=1.8)


def save(fig, name):
    fig.savefig(FIGURES / name, bbox_inches="tight", pad_inches=0.35)
    plt.close(fig)


def rounded_bar(ax, x0, width, height, color):
    """A bar with rounded top corners (RADIUS_PX) and a flat bottom. Set the axis limits first."""
    bbox = ax.get_window_extent()
    (xmin, xmax), (ymin, ymax) = ax.get_xlim(), ax.get_ylim()
    rx = min(RADIUS_PX / bbox.width * (xmax - xmin), width / 2)
    ry = min(RADIUS_PX / bbox.height * (ymax - ymin), height)
    x1 = x0 + width
    vertices = [(x0, 0), (x0, height - ry), (x0, height), (x0 + rx, height), (x1 - rx, height), (x1, height),
                (x1, height - ry), (x1, 0), (x0, 0)]
    codes = [DrawPath.MOVETO, DrawPath.LINETO, DrawPath.CURVE3, DrawPath.CURVE3, DrawPath.LINETO,
             DrawPath.CURVE3, DrawPath.CURVE3, DrawPath.LINETO, DrawPath.CLOSEPOLY]
    ax.add_patch(PathPatch(DrawPath(vertices, codes), facecolor=color, edgecolor="none", alpha=0.9, zorder=2))


def count_label(value, _=None):
    """Format a log1p(count) axis value as a count: 1, 10, 1k, 1.5k, 2M."""
    n = round(float(np.expm1(value)))
    for size, suffix in ((1e6, "M"), (1e3, "k")):
        if n >= size:
            return f"{n / size:.0f}{suffix}" if n / size >= 10 or n / size == int(n / size) else f"{n / size:.1f}{suffix}"
    return f"{n:.0f}"


# Chosen by hand near the 10th, 50th and 95th percentile of listeners, all electronic songs
# from 2021, so genre and age don't differ between the examples.
EXAMPLES = [("Low", "1393262912"), ("Middle", "1388615542"), ("High", "1512225562")]


def spectrogram_examples(songs):
    import librosa.display
    by_id = songs.set_index("deezer_id")
    picks = [(label, by_id.loc[deezer_id]) for label, deezer_id in EXAMPLES]
    fig, axes = plt.subplots(1, 3, figsize=(10, 4), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.9, top=0.66, bottom=0.13, wspace=0.08)
    header(fig, "What the model hears: 30-second previews at three popularity levels",
           "Spectrograms of three electronic songs from 2021. Darker means louder, relative to each clip's peak.")
    for ax, (label, song) in zip(axes, picks):
        mel = np.load(ROOT / song["spectrogram"]).astype(np.float32)
        mel -= mel.max()  # decibels below the clip's loudest point, so clips share one scale
        image = librosa.display.specshow(mel, sr=22050, hop_length=512, x_axis="time", y_axis="mel",
                                         ax=ax, cmap=RAMP, vmin=-70, vmax=0, rasterized=True)
        ax.set_title(f"{label} · {song['listeners']:,} listeners", loc="left", fontsize=12 * PX,
                     fontweight="bold", color=INK, pad=20)
        ax.text(0, 1.03, f"{song['artist']} – {song['title']}", transform=ax.transAxes, va="bottom",
                fontsize=11 * PX, color=MUTED)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (Hz)" if ax is axes[0] else "")
        ax.spines["bottom"].set_visible(False)
    cax = fig.add_axes([0.915, 0.13, 0.01, 0.53])
    bar = fig.colorbar(image, cax=cax, format="%+.0f dB")
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=10 * PX, colors=MUTED, length=0)
    save(fig, "spectrogram_examples.png")
    return picks


def one_song_spectrogram(songs, deezer_id="124603270", path="one_dance_spectrogram.png"):
    """The spectrogram of one song (default: Drake, "One Dance"), for the example-row slide."""
    import librosa.display
    song = songs.set_index("deezer_id").loc[deezer_id]
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.subplots_adjust(left=0.1, right=0.86, top=0.74, bottom=0.15)
    header(fig, f"{song['artist']} – {song['title']} ({song['year']})",
           f"Spectrogram of its 30-second Deezer preview · {song['listeners']:,} listeners · "
           f"{song['playcount']:,} plays")
    mel = np.load(ROOT / song["spectrogram"]).astype(np.float32)
    mel -= mel.max()
    image = librosa.display.specshow(mel, sr=22050, hop_length=512, x_axis="time", y_axis="mel", ax=ax,
                                     cmap=RAMP, vmin=-70, vmax=0, rasterized=True)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.spines["bottom"].set_visible(False)
    cax = fig.add_axes([0.875, 0.15, 0.015, 0.59])
    bar = fig.colorbar(image, cax=cax, format="%+.0f dB")
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=10 * PX, colors=MUTED, length=0)
    save(fig, path)


def predicted_vs_actual(test, baseline, error, baseline_error, target="listeners", path="predicted_vs_actual.png"):
    """Predicted vs actual on the log scale; tick labels show the matching raw counts."""
    actual, predicted = test[f"log_{target}"], test[f"predicted_log_{target}"]
    noun = {"listeners": "listeners", "playcount": "plays"}[target]
    fig, ax = plt.subplots(figsize=(7, 7))
    fig.subplots_adjust(left=0.12, right=0.97, top=0.85, bottom=0.1)
    header(fig, f"Predictions of {noun} bunch near the middle",
           f"Spectrogram model on {len(test):,} held-out songs. Relative error {error:.1%},\n"
           f"vs {baseline_error:.1%} for always guessing the median. Axes are log scale, labeled in raw counts.")
    low, high = 0, np.ceil(max(actual.max(), predicted.max()))
    ax.plot([low, high], [low, high], color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(high - 0.3, high - 0.75, "perfect prediction", color=MUTED, ha="right", fontsize=10 * PX,
            rotation=45, rotation_mode="anchor", transform_rotates_text=True)
    ax.axhline(baseline, color=BASELINE_COLOR, lw=1.6, alpha=0.9, zorder=1)
    ax.text(low + 0.25, baseline + 0.18, f"baseline: always guess {count_label(baseline)}", color=INK,
            fontsize=10 * PX, zorder=3, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5, "alpha": 0.85})
    ax.scatter(actual, predicted, s=16, color=SPECTRO_COLOR, alpha=0.6, edgecolors="white", linewidths=0.4,
               zorder=2)
    ticks = np.log1p([10 ** k for k in range(8)])
    ticks = ticks[ticks <= high]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(count_label))
    ax.set_xticks(ticks), ax.set_yticks(ticks)
    ax.set_xlim(low, high), ax.set_ylim(low, high)
    ax.grid(color=GRIDLINE, lw=0.8), ax.set_axisbelow(True)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel(f"Actual {noun} (log scale)")
    ax.set_ylabel(f"Predicted {noun} (log scale)")
    save(fig, path)


def percentage_error(actual, predicted):
    """Relative error: sum|actual - predicted| / sum(actual), on the log values (= MAE / mean actual)."""
    return float(np.abs(actual - predicted).sum() / np.sum(actual))


def error_by_quintile(test, baseline, with_metadata):
    """Percentage error by fifth of actual listeners: baseline, spectrograms, spectrograms + metadata."""
    test = test.assign(quintile=pd.qcut(test["log_listeners"], 5, labels=False),
                       metadata=with_metadata.set_index("deezer_id").loc[test["deezer_id"],
                                                                         "predicted_log_listeners"].to_numpy())
    rows = []
    for q, group in test.groupby("quintile"):
        lo, hi, y = group["log_listeners"].min(), group["log_listeners"].max(), group["log_listeners"]
        rows.append({"label": f"{['Lowest', '2nd', 'Middle', '4th', 'Highest'][q]} fifth\n"
                              f"{count_label(lo)}–{count_label(hi)}",
                     "baseline": percentage_error(y, baseline),
                     "spectrograms": percentage_error(y, group["predicted_log_listeners"]),
                     "metadata": percentage_error(y, group["metadata"]), "n": len(group)})
    table = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.76, bottom=0.14)
    header(fig, "The models help most for the least and most popular songs",
           f"Relative error (log listeners) on {len(test):,} held-out songs, grouped into fifths by "
           f"actual listeners (about {table['n'].iloc[0]} songs each). Lower is better.")
    series = [("baseline", BASELINE_COLOR, "Baseline (median guess)"), ("spectrograms", SPECTRO_COLOR, "Spectrograms"),
              ("metadata", META_COLOR, "Spectrograms + metadata")]
    legend(fig, [Patch(facecolor=c, alpha=0.9, label=name) for _, c, name in series], 0.82)
    x, width, gap = np.arange(len(table)), 0.24, 0.03
    ax.set_xlim(-0.6, len(table) - 0.4)
    ax.set_ylim(0, table[[c for c, _, _ in series]].max().max() * 1.12)
    for k, (column, color, _) in enumerate(series):
        offset = (k - 1) * (width + gap) - width / 2
        for i, value in enumerate(table[column]):
            rounded_bar(ax, x[i] + offset, width, value, color)
            ax.annotate(f"{value:.0%}", (x[i] + offset + width / 2, value), xytext=(0, 4),
                        textcoords="offset points", ha="center", va="bottom", fontsize=10 * PX,
                        fontweight="bold", color=INK)
    ax.set_xticks(x, table["label"])
    ax.tick_params(axis="x", colors=INK, labelsize=12 * PX)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_ylabel("Relative error")
    ax.yaxis.grid(True, color=GRIDLINE, lw=0.8), ax.set_axisbelow(True)
    save(fig, "error_by_quintile.png")
    return table


def main():
    FIGURES.mkdir(exist_ok=True)
    songs = pd.read_csv(ROOT / "data/processed/songs.csv", dtype={"deezer_id": str})
    results = {}
    for target, suffix in (("listeners", ""), ("playcount", "_plays")):
        pred = pd.read_csv(ROOT / f"results/model_a{suffix}_predictions.csv", dtype={"deezer_id": str})
        test = pred[pred["split"] == "test"]
        baseline = float(np.median(pred.loc[pred["split"] == "train", f"log_{target}"]))
        y = test[f"log_{target}"]
        results[target] = (test, baseline)
        predicted_vs_actual(test, baseline, percentage_error(y, test[f"predicted_log_{target}"]),
                            percentage_error(y, baseline), target=target, path=f"predicted_vs_actual{suffix}.png")

    picks = spectrogram_examples(songs)
    one_song_spectrogram(songs)
    # Spectrograms + metadata: the hidden-layer version (train_mlp_head.py), as in listeners_vs_plays.png.
    with_metadata = pd.read_csv(ROOT / "results/mlp_predictions.csv", dtype={"deezer_id": str}).rename(
        columns={"predicted_spectrograms_metadata": "predicted_log_listeners"})
    table = error_by_quintile(*results["listeners"], with_metadata)
    print("Spectrogram examples:", "; ".join(f"{l}: {s['artist']} – {s['title']}" for l, s in picks))
    print(table.round(3).to_string(index=False))
    print(f"Saved 5 figures to {FIGURES.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
