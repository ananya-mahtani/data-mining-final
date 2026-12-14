# Predicting song popularity from audio

This project investigates whether the sonic properties of music, as represented in spectrograms, can predict its popularity. A convolutional neural network (CNN) takes the mel spectrogram of a 30-second clip and predicts the log of the song's all-time popularity.

Predictions are evaluated with mean absolute error (MAE) on held-out songs.

## Data

| Source | Used for |
|---|---|
| [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) (Kaggle) | Artist and track names only |
| [Deezer API](https://developers.deezer.com/api) | 30-second previews and release dates |
| [Last.fm API](https://www.last.fm/api/show/track.getInfo) | All-time playcount and listeners (the target) |

Spotify's own popularity score is not used as the target because it is weighted toward recent plays. Release year is kept so that song age can be controlled for.

## Setup

```bash
git clone https://github.com/ananya-mahtani/data-mining-final.git
cd data-mining-final
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

1. Download the Kaggle dataset and save it as `data/raw/dataset.csv`.
2. [Create a Last.fm API key](https://www.last.fm/api/account/create) and set it as the `LASTFM_API_KEY` environment variable. Never commit it.

## Matching songs

```bash
# Check coverage without downloading audio
python scripts/deezer_sample.py --n 1000 --no-download

# Download previews as well (about 0.5 MB per song)
python scripts/deezer_sample.py --n 1000

# Summarize saved results
python scripts/deezer_sample.py --summary-only
```

Results are saved to `data/interim/matches.csv`. If a run is interrupted, the same command resumes it.

## Project steps

1. Check how many songs have both a Deezer preview and Last.fm data.
2. Explore the matched songs: popularity, release years and wrong matches.
3. Collect the full sample and its previews.
4. Build mel spectrograms, and split songs into training, validation and test sets with no artist in more than one set.
5. Train the CNN on `log1p` popularity with mean squared error loss, and compare it with simple baselines.
6. Evaluate on the test set and make the figures: example spectrograms, predicted vs. actual popularity, and MAE by popularity quintile.

## Folders

| Folder | Contents |
|---|---|
| `data/raw/` | Song list and audio previews (not committed) |
| `data/interim/` | Matched songs (not committed) |
| `data/processed/` | Spectrograms and splits (not committed) |
| `scripts/` | Data collection |
| `src/` | Spectrograms, model, training and evaluation |
| `notebooks/` | Exploration |
| `figures/` | Final visuals |
