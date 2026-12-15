"""Build data/processed/songs.csv: one row per song we use, with everything about it.

Columns: identifiers, the Last.fm target, the release year and where it came
from, the Kaggle song details (genres merged when a song is listed more than
once), the spectrogram and preview files, and a Deezer link that plays the song.
Spotify's own popularity score is kept for reference only and must never be
used as a model input.

Run it again after the release-year lookup changes: it rebuilds from scratch.

    python src/build_dataset.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from clean_sample import LAST_YEAR  # noqa: E402
from deezer_sample import clean_title, normalize  # noqa: E402

FROM_YEAR = 2015
KAGGLE_COLUMNS = ["track_id", "album_name", "duration_ms", "explicit", "danceability", "energy", "key",
                  "loudness", "mode", "speechiness", "acousticness", "instrumentalness", "liveness",
                  "valence", "tempo", "time_signature", "popularity"]


def kaggle_details():
    """One row per song_id, built the same way as the sample's song IDs."""
    raw = pd.read_csv(ROOT / "data/raw/dataset.csv", dtype=str, keep_default_na=False)
    artist = raw["artists"].str.split(";").str[0].str.strip()
    title = raw["track_name"].str.strip()
    raw["song_id"] = [f"{normalize(a) or a}|{normalize(clean_title(t)) or t}" for a, t in zip(artist, title)]
    genres = raw.groupby("song_id")["track_genre"].agg(lambda g: ";".join(sorted(set(g))))
    first = raw.drop_duplicates("song_id").set_index("song_id")
    out = first[KAGGLE_COLUMNS].rename(columns={"popularity": "spotify_popularity_DO_NOT_USE"})
    out["all_artists"] = first["artists"]
    out["genres"] = genres
    out["kaggle_rows"] = raw.groupby("song_id").size()
    return out


def main():
    songs = pd.read_csv(ROOT / "data/interim/cleaned.csv", dtype=str, keep_default_na=False)
    songs = songs[(songs["usable"] == "True") & (songs["non_song"] == "")].copy()
    deezer_year = pd.to_numeric(songs["release_date"].str[:4], errors="coerce")
    mb_year = pd.to_numeric(songs["mb_year"].where(songs["mb_status"] == "match"), errors="coerce")
    songs["year"] = pd.to_numeric(songs["year"], errors="coerce")
    songs["year_source"] = np.select(
        [mb_year.notna() & (mb_year == songs["year"]), songs["year"].notna()], ["musicbrainz", "deezer"], "none")
    songs["year_checked"] = songs["mb_status"].isin(["match", "no_match"])
    songs = songs[songs["year"].between(FROM_YEAR, LAST_YEAR)]
    songs = songs[songs["year_checked"]]  # Deezer dates alone are often wrong; use checked years only

    songs["spectrogram"] = [f"data/processed/mels/{i}.npy" for i in songs["deezer_id"]]
    songs["preview"] = [f"data/raw/previews/{i}.mp3" for i in songs["deezer_id"]]
    exists = lambda paths: np.array([(ROOT / p).exists() for p in paths])
    songs = songs[exists(songs["spectrogram"]) & exists(songs["preview"])]
    songs = songs.drop_duplicates("deezer_id")  # two list entries can match one Deezer track
    songs["deezer_url"] = "https://www.deezer.com/track/" + songs["deezer_id"]

    songs["listeners"] = songs["listeners"].astype(int)
    songs["playcount"] = songs["playcount"].astype(int)
    songs["log_listeners"] = np.log1p(songs["listeners"])  # the target
    songs["deezer_year"] = deezer_year.astype("Int64")
    songs["year"] = songs["year"].astype(int)

    table = songs.join(kaggle_details(), on="song_id")
    columns = ["song_id", "artist", "title", "all_artists", "album_name", "genres", "year", "year_source",
               "year_checked", "deezer_year", "listeners", "playcount", "log_listeners", "duration_ms",
               "explicit", "danceability", "energy", "key", "loudness", "mode", "speechiness",
               "acousticness", "instrumentalness", "liveness", "valence", "tempo", "time_signature",
               "spotify_popularity_DO_NOT_USE", "kaggle_rows", "track_id", "deezer_id", "deezer_artist",
               "deezer_title", "spectrogram", "preview", "deezer_url"]
    out = ROOT / "data/processed/songs.csv"
    table[columns].sort_values("log_listeners", ascending=False).to_csv(out, index=False)
    print(f"{len(table):,} songs written to {out.relative_to(ROOT)}")
    print(f"Release years checked on MusicBrainz: {table['year_checked'].sum():,} of {len(table):,}")


if __name__ == "__main__":
    main()
