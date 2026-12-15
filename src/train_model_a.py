"""Spectrogram model (file name: model A): predict log listeners from audio alone, with a new last layer on CNN14.

CNN14's pretrained layers stay frozen (their output is precomputed by
src/cnn14_features.py). Its 527-class output layer is replaced by a single
linear output trained with mean squared error on log1p(listeners).

Songs are split about 70/15/15 into train, validation and test so that no
artist is in more than one set; the split is saved to data/processed/splits.csv
and reused by later models. Settings are chosen on validation MAE only, and
the test set is scored once at the end.

    python src/train_model_a.py              # predict log listeners
    python src/train_model_a.py playcount    # predict log plays instead
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
PROCESSED, RESULTS = ROOT / "data/processed", ROOT / "results"
SEED = 42
WEIGHT_DECAYS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]


def target_from_args():
    """The Last.fm count to predict ("listeners" or "playcount") and the results-file suffix."""
    target = sys.argv[1] if len(sys.argv) > 1 else "listeners"
    assert target in ("listeners", "playcount"), "target must be listeners or playcount"
    return target, "" if target == "listeners" else "_plays"


def split_by_artist(songs):
    """Assign each song to train, val or test, keeping each artist in one set.

    Songs in the saved split keep their set. When songs are added, an artist already
    in the split keeps its set, and new artists are split about 70/15/15 among themselves.
    """
    path = PROCESSED / "splits.csv"
    groups = songs["artist"].str.casefold()
    split = np.empty(len(songs), dtype=object)
    if path.exists():
        saved = pd.read_csv(path, dtype={"deezer_id": str})
        by_song = saved.set_index("deezer_id")["split"]
        by_artist = saved.assign(a=saved["artist"].str.casefold()).groupby("a")["split"].first()
        split[:] = songs["deezer_id"].map(by_song).fillna(groups.map(by_artist)).to_numpy()
        if pd.isna(split).sum() == 0 and set(songs["deezer_id"]) <= set(by_song.index):
            return split
        print(f"Adding {(~songs['deezer_id'].isin(by_song.index)).sum():,} songs to the saved split.")
    new = np.flatnonzero(pd.isna(split))
    if len(new):
        g = groups.iloc[new]
        rest, test = next(GroupShuffleSplit(1, test_size=0.15, random_state=SEED).split(new, groups=g))
        train, val = next(GroupShuffleSplit(1, test_size=0.15 / 0.85, random_state=SEED).split(
            rest, groups=g.iloc[rest]))
        split[new[test]], split[new[rest[train]]], split[new[rest[val]]] = "test", "train", "val"
    pd.DataFrame({"deezer_id": songs["deezer_id"], "artist": songs["artist"], "split": split}).to_csv(path, index=False)
    return split


def fit_last_layer(x, y, x_val, y_val, weight_decay, epochs=3000):
    """Train one linear output with MSE; keep the epoch with the best validation MAE."""
    torch.manual_seed(SEED)
    layer = torch.nn.Linear(x.shape[1], 1)
    with torch.no_grad():
        layer.bias.fill_(float(y.mean()))
    optimizer = torch.optim.AdamW(layer.parameters(), lr=1e-3, weight_decay=weight_decay)
    best = (np.inf, None, 0)
    for epoch in range(epochs):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(layer(x).squeeze(1), y)
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0:
            with torch.no_grad():
                mae = (layer(x_val).squeeze(1) - y_val).abs().mean().item()
            if mae < best[0]:
                best = (mae, {k: v.clone() for k, v in layer.state_dict().items()}, epoch)
    layer.load_state_dict(best[1])
    return layer, best[0], best[2]


def main():
    target, suffix = target_from_args()
    songs = pd.read_csv(PROCESSED / "songs.csv", dtype={"deezer_id": str})
    songs["log_target"] = np.log1p(songs[target])
    print(f"Target: log {target}")
    features = np.load(PROCESSED / "cnn14_features.npz")
    row = {d: i for i, d in enumerate(features["deezer_id"])}
    songs = songs[songs["deezer_id"].isin(row)].reset_index(drop=True)
    embedding = features["embedding"][[row[d] for d in songs["deezer_id"]]]
    songs["split"] = split_by_artist(songs)
    print(songs["split"].value_counts().to_string())

    part = {s: (songs["split"] == s).to_numpy() for s in ("train", "val", "test")}
    # Use the features unscaled, as CNN14's own last layer did. They are already in a small
    # range (0 to about 9). Standardizing breaks them: most are zero for every training song,
    # so dividing by their spread turned small values in other songs into huge numbers.
    x = {s: torch.tensor(embedding[m], dtype=torch.float32) for s, m in part.items()}
    y = {s: torch.tensor(songs.loc[m, "log_target"].to_numpy(), dtype=torch.float32) for s, m in part.items()}

    median = float(y["train"].median())
    baseline = {s: float((y[s] - median).abs().mean()) for s in ("val", "test")}
    print(f"\nBaseline (always guess the training median, {median:.2f}): val MAE {baseline['val']:.3f}")

    tried = []
    for wd in WEIGHT_DECAYS:
        layer, val_mae, epoch = fit_last_layer(x["train"], y["train"], x["val"], y["val"], wd)
        tried.append({"weight_decay": wd, "val_mae": val_mae, "best_epoch": epoch})
        print(f"  weight decay {wd:g}: val MAE {val_mae:.3f} (epoch {epoch})")
    chosen = min(tried, key=lambda t: t["val_mae"])
    layer, _, _ = fit_last_layer(x["train"], y["train"], x["val"], y["val"], chosen["weight_decay"])

    with torch.no_grad():
        pred = {s: layer(x[s]).squeeze(1).numpy() for s in part}
    mae = {s: float(np.abs(pred[s] - y[s].numpy()).mean()) for s in part}
    print(f"\nChosen weight decay {chosen['weight_decay']:g}")
    for s in ("train", "val", "test"):
        note = f"   baseline {baseline[s]:.3f}" if s in baseline else ""
        print(f"  {s:<5} MAE {mae[s]:.3f}{note}")
    print(f"Test: typical error is a factor of {np.exp(mae['test']):.1f} in {target} "
          f"(baseline {np.exp(baseline['test']):.1f})")

    RESULTS.mkdir(exist_ok=True)
    songs["predicted_log_listeners"] = np.nan
    for s, m in part.items():
        songs.loc[m, "predicted_log_listeners"] = pred[s]
    songs = songs.drop(columns=[f"log_{target}"], errors="ignore").rename(columns={"log_target": f"log_{target}", "predicted_log_listeners": f"predicted_log_{target}"})
    songs[["deezer_id", "artist", "title", "year", "split", f"log_{target}", f"predicted_log_{target}",
           "spectrogram", "preview"]].to_csv(RESULTS / f"model_a{suffix}_predictions.csv", index=False)
    summary = {"target": f"log1p({target})", "songs": {s: int(m.sum()) for s, m in part.items()}, "baseline_median": median,
               "baseline_mae": baseline, "model_a_mae": mae, "chosen": chosen, "tried": tried}
    (RESULTS / f"model_a{suffix}.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved results/model_a{suffix}_predictions.csv and results/model_a{suffix}.json")


if __name__ == "__main__":
    main()
