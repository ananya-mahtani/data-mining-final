# Obtaining the data

None of the data is committed to this repository. The song list comes from Kaggle, the audio previews and play counts come from public APIs, and the CNN14 weights come from Zenodo. Everything below goes inside this `data/` folder, which is ignored by git apart from this file.

## What you need before running

| What | Where to get it | Where it goes |
|---|---|---|
| Spotify Tracks dataset | [Kaggle: Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset). Download it (a free Kaggle account is needed) and unzip it. | `data/raw/dataset.csv` |
| Last.fm API key | [Create a Last.fm API account](https://www.last.fm/api/account/create). It's free and gives you a key right away. | The `LASTFM_API_KEY` environment variable: `export LASTFM_API_KEY=your_key`. Never commit it. |
| CNN14 weights | [Zenodo record 3987831](https://zenodo.org/record/3987831), file `Cnn14_mAP=0.431.pth` (about 300 MB). | `data/models/Cnn14_mAP=0.431.pth` |

The Deezer API and MusicBrainz don't need a key.

## How the rest of the data is collected

`bash reproduce.sh` (at the top level of the repository) builds everything else from those three things:

1. `scripts/deezer_sample.py` takes a fixed random sample (seed 42) of 15,000 of the 80,093 unique songs in the Kaggle list, matches each one to Deezer by artist and title, and looks up its listeners and plays on Last.fm. Output: `data/interim/matches.csv`.
2. `scripts/clean_sample.py` flags non-songs (noise, sleep sounds, karaoke and similar) and looks up each song's earliest release year on MusicBrainz. Output: `data/interim/cleaned.csv`.
3. `scripts/download_audio.py` downloads the 30-second Deezer preview for each song released from 2015 to 2022 that passed every filter. Output: `data/raw/previews/<deezer_id>.mp3`.
4. `src/make_spectrograms.py` converts each preview into a log-mel spectrogram. Output: `data/processed/mels/<deezer_id>.npy`.
5. `src/build_dataset.py` joins everything into one table with one row per song (6,962 songs). Output: `data/processed/songs.csv`.
6. `src/cnn14_features.py` runs each preview through CNN14 and saves its 2,048 audio features. Output: `data/processed/cnn14_features.npz`.

The API steps make tens of thousands of requests, and MusicBrainz allows about one request per second, so collecting the data takes several hours. Every step resumes where it stopped if it's interrupted.

Last.fm counts keep changing, and Deezer previews and matches can change over time, so a fresh run will give slightly different numbers from the ones in the main README. The exact test-set predictions behind those numbers are saved in `results/`.

## Folder layout after a full run

```
data/
├── raw/
│   ├── dataset.csv          Kaggle song list
│   └── previews/            30-second MP3 previews (about 0.5 MB each)
├── interim/
│   ├── matches.csv          Deezer and Last.fm matches
│   └── cleaned.csv          non-song flags and release years
├── processed/
│   ├── songs.csv            the final dataset, one row per song
│   ├── splits.csv           train / validation / test split by artist
│   ├── mels/                spectrograms
│   └── cnn14_features.npz   CNN14 audio features
└── models/
    └── Cnn14_mAP=0.431.pth  pretrained CNN14 weights
```

The previews are copyrighted, so they must never be committed.
