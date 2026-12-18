#!/usr/bin/env bash
# Reproduce the full analysis and figures, from the raw data to results/ and figures/.
# (The two top 10 tables in figures/ were made separately and aren't regenerated here.)
#
# Before running, follow data/README.md: download the Kaggle dataset, download
# the CNN14 weights and set LASTFM_API_KEY. Every step resumes where it left
# off, so if the run is interrupted, run this script again.
#
#     bash reproduce.sh
set -euo pipefail
cd "$(dirname "$0")"

# Use the project's virtual environment if there is one (see README).
if [ -f .venv/bin/activate ]; then
  source .venv/bin/activate
fi

if [ -z "${LASTFM_API_KEY:-}" ]; then
  echo "LASTFM_API_KEY is not set. See data/README.md." >&2
  exit 1
fi
for f in data/raw/dataset.csv "data/models/Cnn14_mAP=0.431.pth"; do
  [ -f "$f" ] || { echo "Missing $f. See data/README.md." >&2; exit 1; }
done

echo "== 1. Match 15,000 random songs to Deezer and Last.fm"
python scripts/deezer_sample.py --n 15000 --no-download

echo "== 2. Flag non-songs and check release years on MusicBrainz"
python scripts/clean_sample.py --from-year 2015

echo "== 3. Download previews for songs that pass every filter"
python scripts/download_audio.py --from-year 2015

echo "== 4. Convert previews to spectrograms"
python src/make_spectrograms.py

echo "== 5. Build the final dataset (data/processed/songs.csv)"
python src/build_dataset.py

echo "== 6. Extract CNN14 audio features"
python src/cnn14_features.py

echo "== 7. Train the models (listeners, then plays)"
for target in listeners playcount; do
  python src/train_model_a.py "$target"   # spectrograms, linear output
  python src/train_model_c.py "$target"   # spectrograms + metadata, linear output
  python src/train_mlp_head.py "$target"  # both, with the 64-neuron hidden layer
done
python src/compare_metadata.py            # which metadata columns to use

echo "== 8. Make the figures"
python src/make_figures.py
python src/make_target_figure.py

echo "Done. Results are in results/ and figures in figures/."
