"""Run each preview through the pretrained CNN14 and save its audio features.

CNN14 (PANNs, Kong et al. 2020) was trained to tag AudioSet clips with 527
sound classes, including dozens of music genres. Its weights stay frozen: we
keep the 2,048 numbers it computes just before its final layer (the
"embedding"), and the spectrogram model replaces that final layer with one that predicts
log listeners. The 527 class scores are saved too, for exploring the data.

Weights: data/models/Cnn14_mAP=0.431.pth, from https://zenodo.org/record/3987831

    python src/cnn14_features.py      # re-running processes only new clips
"""
import importlib
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "data/models/Cnn14_mAP=0.431.pth"
AUDIO, OUT = ROOT / "data/raw/previews", ROOT / "data/processed/cnn14_features.npz"
SR, SECONDS, BATCH = 32000, 30, 8


def load_cnn14(device):
    # Import the model code without the package's __init__, which tries to download files.
    package = Path(importlib.util.find_spec("panns_inference").origin).parent
    stub = types.ModuleType("panns_inference")
    stub.__path__ = [str(package)]
    sys.modules["panns_inference"] = stub
    from panns_inference.models import Cnn14
    model = Cnn14(sample_rate=SR, window_size=1024, hop_size=320, mel_bins=64, fmin=50, fmax=14000, classes_num=527)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True)["model"])
    return model.to(device).eval()


def load_clip(path):
    import librosa
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        audio, _ = librosa.load(path, sr=SR, mono=True)
    audio = audio[: SR * SECONDS]
    return np.pad(audio, (0, SR * SECONDS - len(audio))), len(audio) / SR


def main(limit=None):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = load_cnn14(device)
    target = OUT if limit is None else OUT.with_name("cnn14_test.npz")
    old = dict(np.load(target)) if target.exists() and limit is None else None
    done = set(old["deezer_id"]) if old else set()
    paths = [p for p in sorted(AUDIO.glob("*.mp3")) if p.stem not in done][:limit]
    print(f"{len(paths):,} clips to process, {len(done):,} already done", flush=True)
    if not paths:
        return
    ids, embeddings, scores, seconds = [], [], [], []
    for start in range(0, len(paths), BATCH):
        batch = [load_clip(p) for p in paths[start:start + BATCH]]
        with torch.no_grad():
            out = model(torch.from_numpy(np.stack([b[0] for b in batch])).float().to(device))
        ids += [p.stem for p in paths[start:start + BATCH]]
        embeddings.append(out["embedding"].cpu().numpy())
        scores.append(out["clipwise_output"].cpu().numpy())
        seconds += [b[1] for b in batch]
        if (start // BATCH + 1) % 25 == 0:
            print(f"{start + len(batch):,}/{len(paths):,}", flush=True)
    new = {"deezer_id": np.array(ids), "embedding": np.concatenate(embeddings),
           "class_scores": np.concatenate(scores), "seconds": np.array(seconds)}
    if old:
        new = {k: np.concatenate([old[k], v]) for k, v in new.items()}
    part = target.with_suffix(".part.npz")
    np.savez(part, **new)
    part.replace(target)
    print(f"Saved {len(new['deezer_id']):,} clips to {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
