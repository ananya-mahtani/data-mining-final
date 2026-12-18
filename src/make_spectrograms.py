"""Turn each downloaded preview into a log-mel spectrogram.

Every clip becomes a 128 x 1,290 array (mel bands x frames, about 30 s at
22,050 Hz with a hop of 512), in decibels, saved as float16 to
data/processed/mels/<deezer_id>.npy. Short clips are padded with silence and
long ones are cut. Existing files are skipped, so re-running resumes.

    python src/make_spectrograms.py --workers 4
"""
import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUDIO, MELS = ROOT / "data/raw/previews", ROOT / "data/processed/mels"
SR, N_MELS, HOP, N_FFT, FRAMES = 22050, 128, 512, 2048, 1290


def convert(path):
    import librosa
    out = MELS / f"{path.stem}.npy"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            audio, _ = librosa.load(path, sr=SR, mono=True)
        if len(audio) < SR * 10:
            return path.name, "shorter than 10 seconds"
        mel = librosa.feature.melspectrogram(y=audio, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
        db = librosa.power_to_db(mel, ref=1.0, top_db=None)
        db = np.maximum(db, -80.0)  # silence floor, so padding and quiet parts match
        db = db[:, :FRAMES] if db.shape[1] >= FRAMES else np.pad(
            db, ((0, 0), (0, FRAMES - db.shape[1])), constant_values=-80.0)
        part = out.with_suffix(".part.npy")
        np.save(part, db.astype(np.float16))
        part.replace(out)
        return path.name, ""
    except Exception as error:  # a broken file should not stop the rest
        return path.name, type(error).__name__


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    MELS.mkdir(parents=True, exist_ok=True)
    remaining = sorted(p for p in AUDIO.glob("*.mp3") if not (MELS / f"{p.stem}.npy").exists())
    print(f"{len(remaining):,} clips to convert", flush=True)
    failed = []
    with ProcessPoolExecutor(args.workers) as pool:
        for n, (name, problem) in enumerate(pool.map(convert, remaining, chunksize=8), 1):
            if problem:
                failed.append(name)
                print(f"  {name}: {problem}", flush=True)
            if n % 250 == 0:
                print(f"{n:,}/{len(remaining):,}", flush=True)
    print(f"Done: {len(remaining) - len(failed):,} converted, {len(failed):,} failed")


if __name__ == "__main__":
    main()
