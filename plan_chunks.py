"""Plan an adsb.lol scrape for GitHub Actions.

Reads the form inputs (environment variables), then writes to $GITHUB_OUTPUT:
  matrix - the date chunks, one job per chunk
  bbox   - "west south east north" for the requested area
  prefix - a file-name prefix made from the area name

AREA can be a country or place name ("Iceland", "Kenya") or four numbers
("-30 60 -5 70" = west south east north). Names are looked up once, here,
with OpenStreetMap Nominatim; a margin in degrees is added around the result.
"""
import datetime as dt
import json
import os
import re
import urllib.parse
import urllib.request


def parse_numbers(text):
    parts = text.replace(",", " ").split()
    if len(parts) != 4:
        return None
    try:
        return [float(x) for x in parts]
    except ValueError:
        return None


def lookup_place(name):
    """Return (west, south, east, north) of a place from Nominatim."""
    query = urllib.parse.urlencode(
        {"q": name, "format": "jsonv2", "limit": 1})
    req = urllib.request.Request(
        "https://nominatim.openstreetmap.org/search?" + query,
        headers={"User-Agent": "adsblol-area-scraper (research use)"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            results = json.load(resp)
    except Exception as exc:  # network error, rate limit, ...
        raise SystemExit(f"Place lookup failed ({exc}). Try again later, or "
                         "enter the area as four numbers: west south east north.")
    if not results:
        raise SystemExit(f"Could not find '{name}'. Check the spelling, or "
                         "enter four numbers: west south east north.")
    south, north, west, east = (float(v) for v in results[0]["boundingbox"])
    if west > east or (east - west) > 120:
        raise SystemExit(
            f"'{name}' crosses the date line or is very wide "
            f"(west {west}, east {east}). Enter the area as four numbers.")
    return west, south, east, north


def main():
    area = os.environ["AREA"].strip()
    margin = float(os.environ.get("MARGIN", "1") or 1)

    numbers = parse_numbers(area)
    if numbers:
        west, south, east, north = numbers
        prefix = "custom"
    else:
        west, south, east, north = lookup_place(area)
        west -= margin
        south -= margin
        east += margin
        north += margin
        prefix = re.sub(r"[^a-z0-9]+", "-", area.lower()).strip("-") or "area"

    bbox = " ".join(f"{v:g}" for v in (west, south, east, north))

    start = dt.date.fromisoformat(os.environ["START"].strip())
    end_text = os.environ.get("END", "").strip()
    end = dt.date.fromisoformat(end_text) if end_text else dt.date.today()
    step = int(os.environ["CHUNK"].strip())

    include = []
    day = start
    while day <= end:
        chunk_end = min(day + dt.timedelta(days=step - 1), end)
        include.append({"start": day.isoformat(), "end": chunk_end.isoformat()})
        day = chunk_end + dt.timedelta(days=1)

    print(f"Area: {area} -> bbox {bbox} (prefix '{prefix}'), "
          f"{len(include)} job(s) from {start} to {end}")
    lines = [
        "matrix=" + json.dumps({"include": include}),
        f"bbox={bbox}",
        f"prefix={prefix}",
    ]
    with open(os.environ["GITHUB_OUTPUT"], "a") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
