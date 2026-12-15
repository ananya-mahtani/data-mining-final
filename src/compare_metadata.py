"""Which metadata should the spectrogram + metadata model use? Compare versions on validation songs only.

Each version is the spectrogram + metadata model (CNN14's 2,048 audio features plus metadata, one linear
output) with a different set of metadata columns. Weight decay is chosen per
version on validation MAE, and the version with the best validation MAE is the
only one scored on the test songs.

    cd src; python compare_metadata.py            # add --no-test for a dry run
"""
import json
import sys

import numpy as np
import pandas as pd
import torch

from train_model_a import PROCESSED, RESULTS, SEED, WEIGHT_DECAYS, fit_last_layer, split_by_artist
from train_model_c import NUMERIC, metadata_features

VERSIONS = {
    "all metadata": dict(),
    "no key, rare genres merged": dict(keys=False, min_genre_songs=10),
    "not already in the audio": dict(numeric_columns=["year", "explicit", "duration_ms", "speechiness",
                                                     "liveness", "valence"], keys=False, min_genre_songs=10),
    "year, genre, explicit": dict(numeric_columns=["year", "explicit"], keys=False, min_genre_songs=10),
}


def bootstrap_gain(err_a, err_b, n=10000):
    """Mean of err_a - err_b with a 95% interval from resampling songs."""
    rng = np.random.default_rng(SEED)
    diff = err_a - err_b
    means = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(axis=1)
    return float(diff.mean()), [float(v) for v in np.percentile(means, [2.5, 97.5])]


def main(score_test=True):
    songs = pd.read_csv(PROCESSED / "songs.csv", dtype={"deezer_id": str})
    features = np.load(PROCESSED / "cnn14_features.npz")
    row = {d: i for i, d in enumerate(features["deezer_id"])}
    songs = songs[songs["deezer_id"].isin(row)].reset_index(drop=True)
    songs["split"] = split_by_artist(songs)
    part = {s: (songs["split"] == s).to_numpy() for s in ("train", "val", "test")}
    audio = features["embedding"][[row[d] for d in songs["deezer_id"]]]
    y = {s: torch.tensor(songs.loc[m, "log_listeners"].to_numpy(), dtype=torch.float32) for s, m in part.items()}

    results = []
    for name, options in VERSIONS.items():
        meta = metadata_features(songs, part["train"], **options)
        combined = np.hstack([audio, meta.to_numpy()])
        x = {s: torch.tensor(combined[m], dtype=torch.float32) for s, m in part.items()}
        best = min(((fit_last_layer(x["train"], y["train"], x["val"], y["val"], wd), wd) for wd in WEIGHT_DECAYS),
                   key=lambda t: t[0][1])
        (layer, val_mae, _), wd = best
        results.append({"version": name, "metadata_columns": int(meta.shape[1]), "weight_decay": wd,
                        "val_mae": val_mae, "layer": layer, "x": x})
        print(f"  {name:<28}{meta.shape[1]:>4} columns   val MAE {val_mae:.3f}   (weight decay {wd:g})", flush=True)

    winner = min(results, key=lambda r: r["val_mae"])
    print(f"\nBest on validation: {winner['version']}")
    summary = {"versions": [{k: v for k, v in r.items() if k not in ("layer", "x")} for r in results],
               "winner": winner["version"]}
    if score_test:
        with torch.no_grad():
            err = {r["version"]: (r["layer"](r["x"]["test"]).squeeze(1) - y["test"]).abs().numpy()
                   for r in (winner, results[0])}
        summary["winner_test_mae"] = float(err[winner["version"]].mean())
        print(f"Test MAE: {summary['winner_test_mae']:.3f} (all metadata: {err['all metadata'].mean():.3f})")
        if winner is not results[0]:
            gain, ci = bootstrap_gain(err["all metadata"], err[winner["version"]])
            summary["gain_over_all_metadata"] = {"mae": gain, "ci95": ci}
            print(f"Gain over all metadata: {gain:.3f} (95% interval {ci[0]:.3f} to {ci[1]:.3f})")
        (RESULTS / "metadata_comparison.json").write_text(json.dumps(summary, indent=2))
        print("Saved results/metadata_comparison.json")


if __name__ == "__main__":
    main(score_test="--no-test" not in sys.argv)
