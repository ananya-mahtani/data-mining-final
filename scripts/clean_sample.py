"""Flag non-songs and estimate original release years for matched songs.

Reads data/interim/matches.csv and writes data/interim/cleaned.csv with every
song kept and flagged, so the rules can be reviewed before anything is dropped.

Deezer often gives a reissue date. MusicBrainz is searched for the earliest
release of the same recording, and `year` is the earlier of the two. Deezer
dates after the song list was published (October 2022) are known to be wrong,
so they count as missing. Re-running resumes.

    python scripts/clean_sample.py --from-year 2015
"""
import argparse
import re
from pathlib import Path

import pandas as pd

from deezer_sample import (MIN_ARTIST, MIN_TITLE, ROOT, ApiError, Client, clean_title,
                           similarity, title_similarity, versions)

MUSICBRAINZ = "https://musicbrainz.org/ws/2/recording"
LAST_YEAR = 2022  # the song list was published in October 2022

# Checked against "artist | title". Deliberately narrow: words like "baby",
# "sleep" and "rain" on their own appear in plenty of real songs.
NON_SONGS = {
    "noise or sleep audio": re.compile(
        r"\b(?:white|brown|pink|green) noise\b|nature sounds|rain sounds|ocean sounds|sleep (?:music|sounds)|"
        r"(?:music|noise|sounds) for (?:sleep|babies|dogs|cats|meditation)|baby lullab|lullaby (?:baby|music)|"
        r"\b\d+ ?hz\b|binaural|\basmr\b", re.I),
    "karaoke or cover act": re.compile(
        r"karaoke|made famous by|originally performed|in the style of|tribute (?:band|to)\b|"
        r"kidz bop|mini pop kids|kids hit masters|countdown kids|cooltime kids|kids dance party", re.I),
}


def non_song(artist, title):
    return next((label for label, rule in NON_SONGS.items() if rule.search(f"{artist} | {title}")), "")


def musicbrainz_year(client, artist, title):
    """Earliest release year of the same song and version by the same artist, or ""."""
    quote = lambda text: '"' + re.sub(r'(["\\])', r"\\\1", text) + '"'
    data, _ = client.get(MUSICBRAINZ, {
        "query": f"recording:{quote(clean_title(title))} AND artist:{quote(artist)}",
        "limit": 100, "fmt": "json"}, retry_codes=set())
    if "recordings" not in data:
        raise ApiError("MusicBrainz: unexpected response")
    years = []
    for r in data["recordings"]:
        date = r.get("first-release-date") or ""
        credits = [c.get("name", "") for c in r.get("artist-credit", []) if isinstance(c, dict)]
        if (date[:4].isdigit() and title_similarity(title, r["title"]) >= MIN_TITLE
                and max((similarity(artist, c) for c in credits), default=0) >= MIN_ARTIST
                and versions(title) == versions(f"{r['title']} {r.get('disambiguation', '')}")):
            years.append(int(date[:4]))
    return str(min(years)) if years else ""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=ROOT / "data/interim/matches.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data/interim/cleaned.csv")
    parser.add_argument("--from-year", type=int, default=2015,
                        help="skip MusicBrainz for songs Deezer already dates before this year")
    args = parser.parse_args()

    songs = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    songs["non_song"] = [non_song(a, t) for a, t in zip(songs["artist"], songs["title"])]
    songs["usable"] = (songs["has_preview"] == "True") & (songs["lastfm_status"] == "match")

    done = {}
    if args.output.exists():
        old = pd.read_csv(args.output, dtype=str, keep_default_na=False)
        done = {i: (s, y) for i, s, y in zip(old["song_id"], old["mb_status"], old["mb_year"]) if s in ("match", "no_match")}

    client = Client("MusicBrainz", 1.1, retries=15)  # the limit is one request per second
    client.session.headers["User-Agent"] = "python-music-lookup/1.0"
    deezer_year = pd.to_numeric(songs["release_date"].str[:4], errors="coerce")
    wanted = songs["usable"] & (songs["non_song"] == "") & ~(deezer_year < args.from_year)
    status, years = [""] * len(songs), [""] * len(songs)

    def save():
        table = songs.assign(mb_status=status, mb_year=years)
        mb = pd.to_numeric(table["mb_year"], errors="coerce")
        dz = deezer_year.where(deezer_year <= LAST_YEAR)
        table["year"] = pd.concat([dz, mb.where(mb <= LAST_YEAR)], axis=1).min(axis=1).astype("Int64")
        part = args.output.with_suffix(".part")
        table.to_csv(part, index=False)
        part.replace(args.output)

    count = 0
    try:
        for i, row in enumerate(songs.itertuples()):
            if row.song_id in done:
                status[i], years[i] = done[row.song_id]
            elif wanted.iloc[i]:
                try:
                    years[i] = musicbrainz_year(client, row.artist, row.title)
                    status[i] = "match" if years[i] else "no_match"
                except ApiError as error:
                    status[i] = "error"
                    print(f"  {row.artist} - {row.title}: {error}")
                count += 1
                if count % 50 == 0:
                    save()
                    print(f"{count} looked up", flush=True)
    finally:
        save()
    print(pd.Series(status).replace("", "not needed").value_counts().to_string())


if __name__ == "__main__":
    main()
