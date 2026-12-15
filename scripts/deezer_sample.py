"""Match a random sample of songs to Deezer previews and Last.fm play counts.

For each song in data/raw/dataset.csv (only artist and track name are used):
  1. search Deezer for the best match, its 30-second preview and release date
  2. download the preview straight away, because preview links expire
  3. look up all-time playcount and listeners on Last.fm

Results go to data/interim/matches.csv. Re-running the same command resumes:
finished songs are skipped, and failed or missing steps are tried again.

    export LASTFM_API_KEY=...          # without it, the Last.fm step is skipped
    python scripts/deezer_sample.py --n 1000 --no-download
    python scripts/deezer_sample.py --summary-only
"""
import argparse
import os
import re
import sys
import time
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DEEZER = "https://api.deezer.com"
LASTFM = "https://ws.audioscrobbler.com/2.0/"
MIN_TITLE, MIN_ARTIST = 0.90, 0.75
SAVE_EVERY = 20  # seconds

COLUMNS = [
    "song_id", "artist", "title",
    "deezer_status", "deezer_query", "deezer_id", "deezer_artist", "deezer_title",
    "title_score", "artist_score", "has_preview", "release_date", "preview_file",
    "lastfm_status", "lastfm_query", "playcount", "listeners",
]

# Song IDs, and so the random sample, depend on these rules: changing them
# reshuffles the sample. Put looser matching rules in title_similarity instead.
# Labels that do not change which recording it is, so they are safe to remove.
# "Live", "Remix", "Acoustic" etc. are different recordings and are kept.
NOISE = (r"(?:\d{4}\s+)?(?:digital(?:ly)?\s+)?re-?master(?:ed)?\b.*|feat\b.*|ft\b.*|featuring\b.*|"
         r"with\s.*|from\s.*|radio edit|single version|album version|original mix|"
         r"mono|stereo|bonus track|explicit")
BRACKETS = re.compile(rf"\s*[\(\[]\s*(?:{NOISE})\s*[\)\]]", re.I)
DASHED = re.compile(rf"\s+-\s+(?:{NOISE})\s*$", re.I)
INLINE_FEAT = re.compile(r"\s+(?:feat\.|ft\.|featuring)\s.*$", re.I)
VERSIONS = re.compile(
    r"\b(live|ao vivo|en vivo|en directo|remix|acoustic|karaoke|instrumental|cover|tribute|sped up|slowed|"
    r"nightcore|demo|unplugged)\b", re.I)
LIVE = {"ao vivo", "en vivo", "en directo"}


class ApiError(Exception):
    """A request that kept failing; the song is retried on the next run."""


class FatalError(Exception):
    """A problem that would affect every song, such as a bad API key."""


def clean_title(title):
    out = title
    for pattern in (BRACKETS, DASHED, INLINE_FEAT):
        out = pattern.sub("", out)
    return out.strip() or title


def normalize(text):
    text = unicodedata.normalize("NFKD", text.casefold().replace("&", " and "))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^\w\s]", " ", text.replace("'", "").replace("’", "")).split())


def versions(title):
    """Which kind of recording a title describes, e.g. {"live"}."""
    return {"live" if v.lower() in LIVE else v.lower() for v in VERSIONS.findall(title)}


def title_similarity(a, b):
    """Compare titles without harmless labels, so "(Acoustic Version)" equals "- Acoustic"."""
    a, b = (re.sub(r"[(\[]\d{4} - remaster(?:ed)?[)\]]", "", t, flags=re.I) for t in (a, b))
    a, b = (re.sub(r"\bversion\b", "", clean_title(t), flags=re.I) for t in (a, b))
    return similarity(a, b)


def similarity(a, b):
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()


class Client:
    """GET JSON no faster than one request per `interval` seconds, with retries."""

    def __init__(self, name, interval, retries=5):
        self.name, self.interval, self.retries = name, interval, retries
        self.session = requests.Session()
        self.last = 0.0

    def get(self, url, params, retry_codes):
        problem, wait = "", 0
        for attempt in range(self.retries):
            if attempt:
                time.sleep(wait or min(2 ** attempt, 30))
            wait = 0
            time.sleep(max(0.0, self.last + self.interval - time.monotonic()))
            self.last = time.monotonic()
            # Report only the error type: full messages can contain the API key.
            try:
                response = self.session.get(url, params=params, timeout=20)
                data = response.json()
            except (requests.RequestException, ValueError) as error:
                problem = type(error).__name__
                continue
            error = data.get("error") if isinstance(data, dict) else None
            code = error.get("code") if isinstance(error, dict) else error
            if response.status_code == 429 or response.status_code >= 500 or code in retry_codes:
                problem = f"HTTP {response.status_code}, code {code}"
                # Use the server's own wait time if it gives one, plus a little more each time.
                asked = response.headers.get("Retry-After", "")
                wait = int(asked) + 0.5 * attempt if asked.isdigit() else 0
                continue
            return data, code
        raise ApiError(f"{self.name}: {problem}")


def deezer_get(client, path, **params):
    data, code = client.get(f"{DEEZER}/{path}", params, retry_codes={4, 700})
    if code == 800:  # not found
        return {}
    if code:
        raise ApiError(f"Deezer: code {code}")
    return data


def best_match(candidates, artists, title):
    """Best candidate that is the same song and the same kind of version."""
    wanted = versions(title)
    best, best_key = None, None
    for c in candidates:
        name = c.get("title", "")
        found = versions(name)
        title_score = title_similarity(title, name)
        credit = c.get("artist", {}).get("name", "")
        artist_score = max(similarity(a, b) for a in artists for b in [credit, *credit.split(", ")])
        if title_score < MIN_TITLE or artist_score < MIN_ARTIST or wanted != found:
            continue
        key = (bool(c.get("preview")), title_score + artist_score)
        if best is None or key > best_key:
            best, best_key = (c, title_score, artist_score), key
    return best


def match_deezer(client, artists, title):
    # Plain text works far better than Deezer's artist:"" track:"" syntax, which
    # found 5 of 40 test songs against 33 of 40 for plain text.
    queries = [("raw", f"{artists[0]} {title}")]
    if clean_title(title) != title:
        queries.append(("cleaned", f"{artists[0]} {clean_title(title)}"))

    chosen = None
    for label, query in queries:
        found = best_match(deezer_get(client, "search", q=query, limit=10).get("data", []), artists, title)
        if found and (chosen is None or found[0].get("preview")):
            chosen = (label, *found)
        if chosen and chosen[1].get("preview"):
            break
    if chosen is None:
        return {"deezer_status": "no_match", "has_preview": False}, None

    label, candidate, title_score, artist_score = chosen
    track = deezer_get(client, f"track/{candidate['id']}")  # search results lack the release date
    preview = track.get("preview") or candidate.get("preview")
    release = track.get("release_date") or ""
    return {
        "deezer_status": "match", "deezer_query": label, "deezer_id": str(candidate["id"]),
        "deezer_artist": candidate["artist"]["name"], "deezer_title": candidate["title"],
        "title_score": round(title_score, 3), "artist_score": round(artist_score, 3),
        "has_preview": bool(preview), "release_date": "" if release.startswith("0000") else release,
    }, preview


def download(url, path):
    """Save a preview, writing to a temporary name so partial files never count."""
    part = path.with_suffix(".part")
    for attempt in range(3):
        if attempt:
            time.sleep(2 ** attempt)
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
        except requests.RequestException:
            continue
        if len(response.content) > 10_000:
            part.write_bytes(response.content)
            part.replace(path)
            return
    raise ApiError("preview download failed")


def match_lastfm(client, key, artist, title):
    """Look up the raw and cleaned titles and keep whichever has more listeners.

    Last.fm often has a separate, far less played page for "Song - Remastered".
    """
    best = None
    titles = {"raw": title}
    if clean_title(title) != title:
        titles["cleaned"] = clean_title(title)
    for label, name in titles.items():
        data, code = client.get(LASTFM, {
            "method": "track.getInfo", "api_key": key, "artist": artist, "track": name,
            "autocorrect": 1, "format": "json"}, retry_codes={8, 11, 16, 29})
        if code == 6:  # not found
            continue
        if code in (4, 9, 10, 13, 26):
            raise FatalError(f"Last.fm rejected the API key (code {code}). Check LASTFM_API_KEY.")
        if code or "track" not in data:
            raise ApiError(f"Last.fm: code {code}")
        listeners = int(data["track"].get("listeners") or 0)
        if best is None or listeners > best["listeners"]:
            best = {"lastfm_status": "match", "lastfm_query": label,
                    "playcount": int(data["track"].get("playcount") or 0), "listeners": listeners}
    return best or {"lastfm_status": "no_match"}


def load_sample(path, n, seed):
    """Unique songs in a fixed random order, so a larger --n extends a smaller one."""
    songs = pd.read_csv(path, usecols=["artists", "track_name"], dtype=str, keep_default_na=False)
    songs["credits"] = songs["artists"].str.split(";")
    songs["artist"] = songs["credits"].str[0].str.strip()
    songs["title"] = songs["track_name"].str.strip()
    songs = songs[(songs["artist"] != "") & (songs["title"] != "")]
    songs["song_id"] = [f"{normalize(a) or a}|{normalize(clean_title(t)) or t}"
                        for a, t in zip(songs["artist"], songs["title"])]
    total = len(songs)
    songs = songs.drop_duplicates("song_id").sample(frac=1, random_state=seed)
    print(f"{total:,} rows, {len(songs):,} unique songs; sampling {min(n, len(songs)):,}")
    return songs[["song_id", "artist", "title", "credits"]].head(n).to_dict("records")


def read_results(path):
    if not path.exists():
        return {}
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {row["song_id"]: row for row in table.to_dict("records")}


def save_results(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    pd.DataFrame(list(rows.values()), columns=COLUMNS).to_csv(part, index=False)
    part.replace(path)


def summarize(path, ids=None):
    table = pd.read_csv(path, keep_default_na=False, dtype=str)
    if ids is not None:
        table = table[table["song_id"].isin(ids)]
    total = len(table)
    if not total:
        print("No results yet.")
        return
    line = lambda label, count: print(f"  {label:<28}{count:>7,}  {count / total:6.1%}")
    deezer, lastfm = table["has_preview"] == "True", table["lastfm_status"] == "match"
    print(f"\nCoverage ({total:,} songs)")
    line("Deezer match with preview", deezer.sum())
    line("Deezer match, no preview", ((table["deezer_status"] == "match") & ~deezer).sum())
    if table["lastfm_status"].isin(["match", "no_match"]).any():
        line("Both", (deezer & lastfm).sum())
        line("Deezer only", (deezer & ~lastfm).sum())
        line("Last.fm only", (~deezer & lastfm).sum())
        line("Neither", (~deezer & ~lastfm).sum())
    for step in ("deezer_status", "lastfm_status"):
        bad = table[step].isin(["error", "skipped", ""]).sum()
        if bad:
            line(f"{step[:-7]} not checked", bad)
    print("\nDeezer matches by the search that found them")
    for label, count in table.loc[deezer, "deezer_query"].value_counts().items():
        line(label, count)
    for column in ("playcount", "listeners"):
        values = pd.to_numeric(table.loc[lastfm, column], errors="coerce").dropna()
        if len(values):
            print(f"\n{column} (Last.fm)")
            print(values.describe(percentiles=[.05, .25, .5, .75, .95]).map("{:,.0f}".format).to_string())
    years = pd.to_numeric(table.loc[deezer, "release_date"].str[:4], errors="coerce").dropna()
    if len(years):
        print(f"\nRelease decade (Deezer; {deezer.sum() - len(years)} missing)")
        for decade, count in (years // 10 * 10).astype(int).value_counts().sort_index().items():
            print(f"  {decade}s{count:>7,}  {count / len(years):6.1%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=1000, help="number of songs to sample")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-download", action="store_true", help="only check that a preview exists")
    parser.add_argument("--summary-only", action="store_true", help="summarize saved results and exit")
    parser.add_argument("--input", type=Path, default=ROOT / "data/raw/dataset.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data/interim/matches.csv")
    parser.add_argument("--audio-dir", type=Path, default=ROOT / "data/raw/previews")
    args = parser.parse_args()

    if args.summary_only:
        if not args.output.exists():
            sys.exit(f"No results at {args.output}")
        return summarize(args.output)

    key = os.environ.get("LASTFM_API_KEY", "").strip()
    if not key:
        print("LASTFM_API_KEY is not set: checking Deezer only. Re-run with it set to add Last.fm.")
    if not args.no_download:
        args.audio_dir.mkdir(parents=True, exist_ok=True)

    sample = load_sample(args.input, args.n, args.seed)
    rows = read_results(args.output)
    deezer = Client("Deezer", 0.125)  # 40 requests per 5 s; the limit is 50
    lastfm = Client("Last.fm", 0.34)  # about 3 per second
    saved, failures = time.monotonic(), 0

    try:
        for i, song in enumerate(sample, 1):
            row = rows.setdefault(song["song_id"], {**dict.fromkeys(COLUMNS, ""), **song})
            failed = False

            needs_match = row["deezer_status"] not in ("match", "no_match")
            needs_audio = (not args.no_download and str(row["has_preview"]) == "True"
                           and not (row["preview_file"] and (args.audio_dir / row["preview_file"]).exists()))
            if needs_match or needs_audio:
                try:
                    if needs_match:
                        result, preview = match_deezer(deezer, song["credits"], song["title"])
                        row.update(result)
                    else:  # saved links have expired, so ask for a new one
                        preview = deezer_get(deezer, f"track/{row['deezer_id']}").get("preview")
                    if preview and not args.no_download:
                        name = f"{row['deezer_id']}.mp3"
                        if not (args.audio_dir / name).exists():
                            download(preview, args.audio_dir / name)
                        row["preview_file"] = name
                except ApiError as error:
                    failed = True
                    if row["deezer_status"] not in ("match", "no_match"):
                        row["deezer_status"] = "error"
                    print(f"  {song['artist']} - {song['title']}: {error}")

            if row["lastfm_status"] not in ("match", "no_match"):
                if key:
                    try:
                        row.update(match_lastfm(lastfm, key, song["artist"], song["title"]))
                    except ApiError as error:
                        failed = True
                        row["lastfm_status"] = "error"
                        print(f"  {song['artist']} - {song['title']}: {error}")
                else:
                    row["lastfm_status"] = "skipped"

            failures = failures + 1 if failed else 0
            if failures >= 10:
                raise FatalError("10 songs in a row failed. Check the connection, then re-run to resume.")
            if time.monotonic() - saved > SAVE_EVERY:
                save_results(rows, args.output)
                saved = time.monotonic()
            if i % 100 == 0:
                print(f"{i:,}/{len(sample):,}", flush=True)
    except KeyboardInterrupt:
        sys.exit("\nStopped. Run the same command to resume.")
    except FatalError as error:
        sys.exit(f"Stopped: {error}")
    finally:
        save_results(rows, args.output)
    summarize(args.output, {song["song_id"] for song in sample})


if __name__ == "__main__":
    main()
