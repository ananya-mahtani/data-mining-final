"""Download Deezer previews for songs that pass every filter.

A song passes if it has a preview and Last.fm data, is not flagged as a
non-song, and was released between --from-year and 2022. The year comes from
data/interim/cleaned.csv where the song has been looked up, and from Deezer
otherwise. Files already downloaded are skipped, so re-running resumes and
picks up songs whose year has been corrected since.

    python scripts/download_audio.py
"""
import argparse
import sys

import pandas as pd

from clean_sample import LAST_YEAR, non_song
from deezer_sample import ROOT, ApiError, Client, deezer_get, download

INTERIM, AUDIO = ROOT / "data/interim", ROOT / "data/raw/previews"


def passing_songs(from_year):
    songs = pd.read_csv(INTERIM / "matches.csv", dtype=str, keep_default_na=False)
    songs = songs[(songs["has_preview"] == "True") & (songs["lastfm_status"] == "match")]
    songs = songs[[not non_song(a, t) for a, t in zip(songs["artist"], songs["title"])]]
    year = pd.to_numeric(songs["release_date"].str[:4], errors="coerce")
    if (INTERIM / "cleaned.csv").exists():
        cleaned = pd.read_csv(INTERIM / "cleaned.csv", dtype=str, keep_default_na=False)
        cleaned = cleaned[cleaned["mb_status"] == "match"].set_index("song_id")["year"]
        year = pd.to_numeric(songs["song_id"].map(cleaned), errors="coerce").fillna(year)
    return songs[year.between(from_year, LAST_YEAR)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-year", type=int, default=2015)
    args = parser.parse_args()

    AUDIO.mkdir(parents=True, exist_ok=True)
    ids = passing_songs(args.from_year)["deezer_id"].unique()
    remaining = [i for i in ids if not (AUDIO / f"{i}.mp3").exists()]
    print(f"{len(ids):,} songs pass, {len(remaining):,} still to download", flush=True)
    client, failed = Client("Deezer", 0.25), 0
    for n, song in enumerate(remaining, 1):
        try:
            preview = deezer_get(client, f"track/{song}").get("preview")  # saved links expire
            if not preview:
                raise ApiError("no preview any more")
            download(preview, AUDIO / f"{song}.mp3")
        except ApiError as error:
            failed += 1
            print(f"  {song}: {error}")
        if n % 100 == 0:
            print(f"{n:,}/{len(remaining):,}", flush=True)
    print(f"Done: {len(remaining) - failed:,} downloaded, {failed:,} failed")
    if remaining and failed == len(remaining):
        sys.exit("Every download failed. Check the connection, then re-run.")


if __name__ == "__main__":
    main()
