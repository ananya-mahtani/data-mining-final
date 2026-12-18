"""Replace the single linear output layer with a small fully connected network (MLP).

Same songs, same artist-grouped split and the same inputs as the linear models:
CNN14's 2,048 audio features alone, or with the 140 metadata columns. The MLP is

    inputs -> Linear(hidden) -> ReLU -> Dropout -> Linear(1)

trained with MSE on the log target. Hidden size, dropout and weight decay are chosen on
validation MAE (averaged over 3 seeds); the chosen setting is then retrained with seed 42
and scored once on the test songs.

    cd src; python train_mlp_head.py              # log listeners
    cd src; python train_mlp_head.py playcount    # log plays
"""
import itertools
import json

import numpy as np
import pandas as pd
import torch

from train_model_a import PROCESSED, RESULTS, SEED, split_by_artist, target_from_args
from train_model_c import metadata_features

GRID = {"hidden": [64, 256], "dropout": [0.2, 0.5], "weight_decay": [1e-4, 1e-2]}
SEEDS = [42, 43, 44]


def fit_mlp(x, y, x_val, y_val, hidden, dropout, weight_decay, seed, epochs=300, patience=25, batch=256):
    """Train with minibatches; keep the epoch with the best validation MAE."""
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout),
                              torch.nn.Linear(hidden, 1))
    with torch.no_grad():
        net[-1].bias.fill_(float(y.mean()))
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(seed)
    best, best_state, best_epoch, waited = np.inf, None, 0, 0
    for epoch in range(epochs):
        net.train()
        for idx in torch.randperm(len(x), generator=generator).split(batch):
            optimizer.zero_grad()
            torch.nn.functional.mse_loss(net(x[idx]).squeeze(1), y[idx]).backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            mae = (net(x_val).squeeze(1) - y_val).abs().mean().item()
        if mae < best:
            best, best_state, best_epoch, waited = mae, {k: v.clone() for k, v in net.state_dict().items()}, epoch, 0
        else:
            waited += 1
            if waited >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, best, best_epoch


def main():
    target, suffix = target_from_args()
    torch.set_num_threads(4)
    songs = pd.read_csv(PROCESSED / "songs.csv", dtype={"deezer_id": str})
    features = np.load(PROCESSED / "cnn14_features.npz")
    row = {d: i for i, d in enumerate(features["deezer_id"])}
    songs = songs[songs["deezer_id"].isin(row)].reset_index(drop=True)
    songs["split"] = split_by_artist(songs)
    part = {s: (songs["split"] == s).to_numpy() for s in ("train", "val", "test")}
    audio = features["embedding"][[row[d] for d in songs["deezer_id"]]]
    meta = metadata_features(songs, part["train"]).to_numpy()
    y_all = np.log1p(songs[target].to_numpy())
    y = {s: torch.tensor(y_all[m], dtype=torch.float32) for s, m in part.items()}
    print(f"Target: log {target}")

    summary, predictions = {"target": f"log1p({target})"}, songs[["deezer_id", "artist", "title", "split"]].copy()
    predictions[f"log_{target}"] = y_all
    for name, inputs in (("spectrograms", audio), ("spectrograms + metadata", np.hstack([audio, meta]))):
        x = {s: torch.tensor(inputs[m], dtype=torch.float32) for s, m in part.items()}
        tried = []
        for hidden, dropout, wd in itertools.product(*GRID.values()):
            maes = [fit_mlp(x["train"], y["train"], x["val"], y["val"], hidden, dropout, wd, seed)[1] for seed in SEEDS]
            tried.append({"hidden": hidden, "dropout": dropout, "weight_decay": wd,
                          "val_mae_mean": float(np.mean(maes)), "val_mae_sd": float(np.std(maes))})
            print(f"  {name:<24} hidden {hidden:>3}  dropout {dropout}  wd {wd:g}:  "
                  f"val MAE {np.mean(maes):.3f} ± {np.std(maes):.3f}", flush=True)
        chosen = min(tried, key=lambda t: t["val_mae_mean"])
        net, val_mae, epoch = fit_mlp(x["train"], y["train"], x["val"], y["val"], chosen["hidden"],
                                      chosen["dropout"], chosen["weight_decay"], SEED)
        with torch.no_grad():
            pred = net(torch.tensor(inputs, dtype=torch.float32)).squeeze(1).numpy()
        predictions[f"predicted_{name.replace(' + ', '_').replace(' ', '_')}"] = pred
        test = part["test"]
        test_mae = float(np.abs(pred[test] - y_all[test]).mean())
        summary[name] = {"chosen": chosen, "best_epoch": epoch, "val_mae": val_mae, "test_mae": test_mae,
                         "test_relative_error": float(np.abs(pred[test] - y_all[test]).sum() / y_all[test].sum()),
                         "tried": tried}
        print(f"  -> chosen {chosen}; test MAE {test_mae:.3f}", flush=True)
    predictions.to_csv(RESULTS / f"mlp{suffix}_predictions.csv", index=False)
    (RESULTS / f"mlp{suffix}.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved results/mlp{suffix}_predictions.csv and results/mlp{suffix}.json")


if __name__ == "__main__":
    main()
