"""Spectrogram + metadata model (file name: model C): predict log listeners from audio plus song metadata.

Identical to the spectrogram model (train_model_a.py) (same songs, same artist-grouped split, same single linear
output trained with MSE, settings chosen on validation MAE) except for its
inputs: CNN14's 2,048 audio features plus metadata from the Kaggle list.

Metadata used: release year, duration, explicit flag, Spotify's audio features
(danceability, energy, loudness, speechiness, acousticness, instrumentalness,
liveness, valence, tempo, mode, time signature), key (one column per key) and
genre (one column per genre; a song listed under several genres gets several).
Never used: Spotify's popularity score, which measures nearly what we predict.

    python src/train_model_c.py              # predict log listeners
    python src/train_model_c.py playcount    # predict log plays instead
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train_model_a import PROCESSED, RESULTS, WEIGHT_DECAYS, fit_last_layer, split_by_artist, target_from_args

ROOT = Path(__file__).resolve().parents[1]
NUMERIC = ["year", "duration_ms", "explicit", "danceability", "energy", "loudness", "speechiness",
           "acousticness", "instrumentalness", "liveness", "valence", "tempo", "mode", "time_signature"]


def metadata_features(songs, train, numeric_columns=NUMERIC, keys=True, min_genre_songs=1):
    """Numeric columns standardized with training statistics, plus 0/1 key and genre columns.

    Genres with fewer than min_genre_songs training songs are merged into one "genre_other" column.
    """
    numeric = songs[numeric_columns].astype({"explicit": str}).replace({"explicit": {"True": 1, "False": 0}})
    numeric = numeric.astype(float)
    mean, std = numeric[train].mean(), numeric[train].std().clip(lower=1e-3)
    numeric = (numeric - mean) / std
    parts = [numeric]
    if keys:
        parts.append(pd.get_dummies(songs["key"].astype(int), prefix="key").astype(float))
    genres = songs["genres"].str.get_dummies(sep=";").add_prefix("genre_")
    counts = genres[train].sum()
    rare = genres.loc[:, counts < min_genre_songs]
    genres = genres.loc[:, counts >= min_genre_songs]  # a genre no training song has cannot be learned
    if min_genre_songs > 1 and rare.shape[1]:
        genres["genre_other"] = (rare.sum(axis=1) > 0).astype(float)
    parts.append(genres)
    table = pd.concat(parts, axis=1)
    assert not table.isna().any().any(), "missing metadata"
    return table


def main():
    target, suffix = target_from_args()
    songs = pd.read_csv(PROCESSED / "songs.csv", dtype={"deezer_id": str})
    songs["log_target"] = np.log1p(songs[target])
    print(f"Target: log {target}")
    features = np.load(PROCESSED / "cnn14_features.npz")
    row = {d: i for i, d in enumerate(features["deezer_id"])}
    songs = songs[songs["deezer_id"].isin(row)].reset_index(drop=True)
    songs["split"] = split_by_artist(songs)
    part = {s: (songs["split"] == s).to_numpy() for s in ("train", "val", "test")}

    audio = features["embedding"][[row[d] for d in songs["deezer_id"]]]
    meta = metadata_features(songs, part["train"])
    combined = np.hstack([audio, meta.to_numpy()])
    print(f"Inputs: {audio.shape[1]:,} audio features + {meta.shape[1]} metadata columns "
          f"({len(NUMERIC)} numeric, {meta.columns.str.startswith('key_').sum()} key, "
          f"{meta.columns.str.startswith('genre_').sum()} genre)")

    x = {s: torch.tensor(combined[m], dtype=torch.float32) for s, m in part.items()}
    y = {s: torch.tensor(songs.loc[m, "log_target"].to_numpy(), dtype=torch.float32) for s, m in part.items()}
    median = float(y["train"].median())
    baseline = {s: float((y[s] - median).abs().mean()) for s in ("val", "test")}

    tried = []
    for wd in WEIGHT_DECAYS:
        _, val_mae, epoch = fit_last_layer(x["train"], y["train"], x["val"], y["val"], wd)
        tried.append({"weight_decay": wd, "val_mae": val_mae, "best_epoch": epoch})
        print(f"  weight decay {wd:g}: val MAE {val_mae:.3f} (epoch {epoch})")
    chosen = min(tried, key=lambda t: t["val_mae"])
    layer, _, _ = fit_last_layer(x["train"], y["train"], x["val"], y["val"], chosen["weight_decay"])

    with torch.no_grad():
        pred = {s: layer(x[s]).squeeze(1).numpy() for s in part}
    mae = {s: float(np.abs(pred[s] - y[s].numpy()).mean()) for s in part}
    model_a = json.loads((RESULTS / f"model_a{suffix}.json").read_text())["model_a_mae"]
    print(f"\nChosen weight decay {chosen['weight_decay']:g}")
    print(f"  {'':<6}{'baseline':>9}{'Spectro':>9}{'+ meta':>9}")
    for s in ("train", "val", "test"):
        print(f"  {s:<6}{baseline.get(s, float('nan')):>9.3f}{model_a[s]:>9.3f}{mae[s]:>9.3f}")
    print(f"Test: typical error is a factor of {np.exp(mae['test']):.1f} "
          f"(spectrograms only {np.exp(model_a['test']):.1f}, baseline {np.exp(baseline['test']):.1f})")

    songs["predicted_log_listeners"] = np.nan
    for s, m in part.items():
        songs.loc[m, "predicted_log_listeners"] = pred[s]
    songs = songs.drop(columns=[f"log_{target}"], errors="ignore").rename(columns={"log_target": f"log_{target}", "predicted_log_listeners": f"predicted_log_{target}"})
    songs[["deezer_id", "artist", "title", "year", "split", f"log_{target}",
           f"predicted_log_{target}"]].to_csv(RESULTS / f"model_c{suffix}_predictions.csv", index=False)
    summary = {"target": f"log1p({target})", "songs": {s: int(m.sum()) for s, m in part.items()}, "inputs": {
        "audio": int(audio.shape[1]), "metadata": list(meta.columns)}, "baseline_mae": baseline,
        "model_c_mae": mae, "chosen": chosen, "tried": tried}
    (RESULTS / f"model_c{suffix}.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved results/model_c{suffix}_predictions.csv and results/model_c{suffix}.json")


if __name__ == "__main__":
    main()
