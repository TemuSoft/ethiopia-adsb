#!/usr/bin/env python3
"""
Stream adsb.lol daily history from GitHub releases and keep only aircraft
positions inside an Ethiopia bounding box.

Nothing large is stored on disk: each day's release (~4 GB, split into
.tar.aa/.tar.ab parts) is streamed straight into a tar reader, every
aircraft trace is filtered, and only the Ethiopia points are saved as one
small Parquet file per day. Finished days are skipped, so you can stop and
restart the script at any time.

Install:   pip install requests pandas pyarrow
Run:       python scrape_adsblol_ethiopia.py --start 2024-01-01 --out data
Try first: python scrape_adsblol_ethiopia.py --start 2025-03-05 --end 2025-03-05
Merge:     python scrape_adsblol_ethiopia.py --merge-only --out data
Iceland:   python scrape_adsblol_ethiopia.py --bbox -25 63 -13 67 --prefix iceland

Set GITHUB_TOKEN (any free GitHub personal access token, no scopes needed)
to avoid the low unauthenticated API rate limit.

Data: adsb.lol, ODbL 1.0 licence. Cite adsb.lol in your work.
"""
import argparse
import datetime as dt
import gzip
import io
import json
import os
import re
import sys
import tarfile
import time
from pathlib import Path

import pandas as pd
import requests

OWNER = "adsblol"
API = "https://api.github.com"
DEFAULT_BBOX = (33.0, 3.0, 48.0, 15.5)  # west, south, east, north
TAG_RE = re.compile(r"^v(\d{4})\.(\d{2})\.(\d{2})-(.*)$")
COLUMNS = ["icao", "reg", "type", "time", "lat", "lon", "alt_baro",
           "on_ground", "gs", "track", "vrate", "alt_geom",
           "callsign", "squawk", "category"]


# --------------------------------------------------------------------------
# GitHub helpers
# --------------------------------------------------------------------------
def make_session():
    s = requests.Session()
    s.headers["Accept"] = "application/vnd.github+json"
    s.headers["User-Agent"] = "ethiopia-adsb-scraper"
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        s.headers["Authorization"] = f"Bearer {token}"
    return s


def list_releases(sess, repo, cache_dir, max_age_h=12):
    """Return {date: best_release} for one globe_history_YYYY repository."""
    cache = cache_dir / f"_index_{repo}.json"
    if cache.exists() and time.time() - cache.stat().st_mtime < max_age_h * 3600:
        return json.loads(cache.read_text())

    releases, page = [], 1
    while True:
        r = sess.get(f"{API}/repos/{OWNER}/{repo}/releases",
                     params={"per_page": 100, "page": page}, timeout=60)
        if r.status_code in (403, 429):
            sys.exit("GitHub API rate limit hit. Set GITHUB_TOKEN and retry.\n"
                     + r.text[:200])
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        releases.extend(batch)
        page += 1

    best = {}
    for rel in releases:
        m = TAG_RE.match(rel.get("tag_name", ""))
        if not m or "mlatonly" in m.group(4):
            continue  # skip the MLAT-only dumps
        day = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        assets = [{"name": a["name"], "url": a["browser_download_url"],
                   "size": a["size"]} for a in rel.get("assets", [])]
        total = sum(a["size"] for a in assets)
        if not assets:
            continue
        # Several servers dump the same day (prod-0, prod-1, staging-0):
        # keep the biggest one, as the adsb.lol README advises.
        if day not in best or total > best[day]["total"]:
            best[day] = {"tag": rel["tag_name"], "total": total, "assets": assets}

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(best))
    return best


class ConcatStream(io.RawIOBase):
    """Read several HTTP downloads back to back as one byte stream."""

    def __init__(self, sess, urls):
        self.sess, self.urls, self.resp = sess, list(urls), None

    def readable(self):
        return True

    def _open_next(self):
        if self.resp is not None:
            self.resp.close()
            self.resp = None
        if not self.urls:
            return False
        r = self.sess.get(self.urls.pop(0), stream=True, timeout=(30, 120))
        r.raise_for_status()
        self.resp = r
        return True

    def readinto(self, b):
        while True:
            if self.resp is None and not self._open_next():
                return 0
            chunk = self.resp.raw.read(len(b))
            if chunk:
                b[:len(chunk)] = chunk
                return len(chunk)
            self.resp.close()
            self.resp = None


# --------------------------------------------------------------------------
# Trace parsing
# --------------------------------------------------------------------------
def parse_trace(data, bbox):
    """Return rows of one aircraft's trace that fall inside the bbox."""
    west, south, east, north = bbox
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    try:
        d = json.loads(data)
    except ValueError:
        return []
    t0, trace = d.get("timestamp"), d.get("trace")
    if t0 is None or not trace:
        return []
    icao, reg, typ = d.get("icao"), d.get("r"), d.get("t")
    callsign = squawk = category = None
    rows = []
    for p in trace:
        # Some points carry an info dict (callsign, squawk, category).
        # Remember the latest values so every kept row has them.
        if len(p) > 8 and isinstance(p[8], dict):
            info = p[8]
            callsign = (info.get("flight") or "").strip() or callsign
            squawk = info.get("squawk") or squawk
            category = info.get("category") or category
        # readsb trace point: [sec_after_timestamp, lat, lon, alt_baro, gs,
        # track, flags, vrate, aircraft_obj, source, alt_geom, ...]
        lat, lon = p[1], p[2]
        if south <= lat <= north and west <= lon <= east:
            alt = p[3]
            ground = alt == "ground"
            rows.append((icao, reg, typ, t0 + p[0], lat, lon,
                         None if ground else alt, ground, p[4], p[5],
                         p[7] if len(p) > 7 else None,
                         p[10] if len(p) > 10 else None,
                         callsign, squawk, category))
    return rows


def process_release(sess, release, bbox):
    urls = [a["url"] for a in sorted(release["assets"], key=lambda a: a["name"])]
    stream = io.BufferedReader(ConcatStream(sess, urls), buffer_size=1 << 20)
    rows, seen = [], 0
    with tarfile.open(fileobj=stream, mode="r|*") as tf:
        for member in tf:
            if not member.isfile():
                continue
            name = member.name
            if "traces" not in name.split("/") or "trace_full" not in name:
                continue
            seen += 1
            rows.extend(parse_trace(tf.extractfile(member).read(), bbox))
    if seen == 0:
        print("  WARNING: no trace_full files found - archive layout may differ")
    return rows


def save_day(rows, path):
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df.to_parquet(path, index=False)
    return df


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def merge(out, prefix):
    files = sorted(out.glob(f"{prefix}_????-??-??.parquet"))
    if not files:
        sys.exit("Nothing to merge.")
    df = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
    target = out / f"{prefix}-merged.parquet"
    df.to_parquet(target, index=False)
    print(f"Merged {len(files)} days, {len(df):,} points, "
          f"{df['icao'].nunique()} aircraft -> {target}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default=dt.date.today().isoformat())
    ap.add_argument("--out", default="data")
    ap.add_argument("--bbox", nargs=4, type=float, default=DEFAULT_BBOX,
                    metavar=("W", "S", "E", "N"))
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--prefix", default="eth",
                    help="output file name prefix, e.g. iceland")
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.merge_only:
        return merge(out, args.prefix)

    start = dt.date.fromisoformat(args.start)
    end = dt.date.fromisoformat(args.end)
    sess = make_session()

    index = {}
    for year in range(start.year, end.year + 1):
        repo = f"globe_history_{year}"
        try:
            index.update(list_releases(sess, repo, out))
            print(f"Indexed {repo}")
        except requests.HTTPError as e:
            print(f"Could not list {repo}: {e}")

    day, failed = start, []
    while day <= end:
        key = day.isoformat()
        target = out / f"{args.prefix}_{key}.parquet"
        if target.exists():
            day += dt.timedelta(days=1)
            continue
        release = index.get(key)
        if release is None:
            print(f"{key}: no release found, skipping")
            day += dt.timedelta(days=1)
            continue

        size_gb = release["total"] / 1e9
        print(f"{key}: {release['tag']} ({size_gb:.1f} GB) ...", flush=True)
        for attempt in range(1, args.retries + 1):
            try:
                t = time.time()
                rows = process_release(sess, release, tuple(args.bbox))
                df = save_day(rows, target)
                print(f"  {len(df):,} points, {df['icao'].nunique()} aircraft, "
                      f"{(time.time() - t) / 60:.1f} min")
                break
            except Exception as e:  # network drop, truncated archive, ...
                print(f"  attempt {attempt} failed: {e}")
                time.sleep(10 * attempt)
        else:
            failed.append(key)
            with open(out / "failed_days.txt", "a") as fh:
                fh.write(key + "\n")
        day += dt.timedelta(days=1)

    print("Done." + (f" Failed days: {failed}" if failed else ""))


if __name__ == "__main__":
    main()
