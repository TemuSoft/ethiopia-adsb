#!/usr/bin/env python3
"""
Prepare adsb.lol Parquet files for (1) model training and (2) traffic replay
in your own simulation / ATC-style display.

Three steps, run in this order:

  clean    raw daily Parquet files  ->  clean flights, fixed time step,
                                        local x/y coordinates in nautical miles
  windows  clean flights            ->  train / val / test arrays (history in,
                                        future out) for trajectory prediction
  replay   clean flights            ->  one compact JSON file to animate

Install:  pip install pandas pyarrow numpy

Examples
  python prepare_training_data.py clean   --input "raw/japan_*.parquet" --out prepared
  python prepare_training_data.py windows --flights "prepared/flights/*.parquet" --out prepared
  python prepare_training_data.py replay  --flights prepared/flights/japan_2025-03-05_flights.parquet \\
        --out replay_tokyo.json --from "2025-03-05 06:00" --to "2025-03-05 07:00" \\
        --bbox 138.5 34.5 141.5 37

Notes
  * Every raw file is processed on its own (one day per file), so memory use
    stays small. A flight that crosses midnight UTC is split at midnight.
  * Coordinates: azimuthal-equidistant projection around one fixed centre
    (saved in out/meta.json and reused for every file). Distances measured
    from the centre are exact; distances between two far-away points are
    approximate. For conflict detection over a small sector, re-centre on it
    with --center.
  * Units: x, y and distances in NM, altitude in ft, speed in kt,
    vertical rate in ft/min, track in degrees (0 = north, clockwise).
"""
import argparse
import glob
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R_NM = 3440.065  # Earth radius in nautical miles
NON_AIRCRAFT_TYPES = {"TWR", "GND", "GRND"}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def expand(pattern):
    files = sorted(glob.glob(pattern)) if any(c in pattern for c in "*?[") \
        else ([pattern] if Path(pattern).is_file() else
              sorted(glob.glob(str(Path(pattern) / "*.parquet"))))
    if not files:
        sys.exit(f"No files match: {pattern}")
    return files


def project(lat, lon, lat0, lon0):
    """Azimuthal-equidistant projection -> (x east, y north) in NM."""
    phi, lam = np.radians(lat), np.radians(lon)
    phi0, lam0 = math.radians(lat0), math.radians(lon0)
    dl = lam - lam0
    cosc = np.sin(phi0) * np.sin(phi) + np.cos(phi0) * np.cos(phi) * np.cos(dl)
    c = np.arccos(np.clip(cosc, -1.0, 1.0))
    k = np.where(c < 1e-9, 1.0, c / np.sin(np.maximum(c, 1e-12)))
    x = R_NM * k * np.cos(phi) * np.sin(dl)
    y = R_NM * k * (math.cos(phi0) * np.sin(phi)
                    - math.sin(phi0) * np.cos(phi) * np.cos(dl))
    return x, y


def epoch_seconds(series):
    return (series - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()


def load_meta(out):
    p = Path(out) / "meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_meta(out, meta):
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "meta.json").write_text(json.dumps(meta, indent=2))


def interp_valid(tg, t, v):
    """Interpolate only over the valid (non-NaN) samples."""
    ok = ~np.isnan(v)
    if ok.sum() < 2:
        return np.full(len(tg), np.nan)
    return np.interp(tg, t[ok], v[ok])


def interp_angle(tg, t, deg):
    ok = ~np.isnan(deg)
    if ok.sum() < 2:
        return np.full(len(tg), np.nan)
    s = np.interp(tg, t[ok], np.sin(np.radians(deg[ok])))
    c = np.interp(tg, t[ok], np.cos(np.radians(deg[ok])))
    return np.degrees(np.arctan2(s, c)) % 360


def first_valid(series):
    s = series.dropna()
    s = s[s.astype(str).str.strip() != ""]
    return s.iloc[0] if len(s) else None


# --------------------------------------------------------------------------
# Step 1: clean
# --------------------------------------------------------------------------
def clean_file(path, args, center):
    df = pd.read_parquet(path)
    required = ["icao", "time", "lat", "lon", "alt_baro"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        sys.exit(f"{path}: missing columns {missing}")
    for col in ["type", "reg", "callsign", "squawk", "category"]:
        if col not in df.columns:
            df[col] = None
    for col in ["gs", "track", "vrate", "alt_geom"]:
        if col not in df.columns:
            df[col] = np.nan
    if "on_ground" not in df.columns:
        df["on_ground"] = False
    df["on_ground"] = df["on_ground"].fillna(False).astype(bool)
    for col in ["lat", "lon", "alt_baro", "gs", "track", "vrate"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    n_raw = len(df)

    # 1. keep aircraft only (drop tower / ground vehicles / obstacles)
    df = df[~df["type"].isin(NON_AIRCRAFT_TYPES)]
    df = df[~df["category"].astype("string").str.startswith("C", na=False)]

    # 2. ground points
    if args.keep_ground:
        df.loc[df["on_ground"], "alt_baro"] = 0.0
    else:
        df = df[~df["on_ground"]]

    # 3. missing / impossible values
    df = df.dropna(subset=["icao", "time", "lat", "lon", "alt_baro"])
    df = df[df["alt_baro"].between(-1500, 60000)]
    df = df[df["gs"].isna() | (df["gs"] <= 700)]
    df = df[df["vrate"].isna() | (df["vrate"].abs() <= 10000)]
    if len(df) == 0:
        return None

    df = df.sort_values(["icao", "time"]).drop_duplicates(["icao", "time"])
    df = df.reset_index(drop=True)
    df["t"] = epoch_seconds(df["time"])
    df["x"], df["y"] = project(df["lat"].to_numpy(), df["lon"].to_numpy(),
                               center[0], center[1])

    # 4. position glitches and flight segmentation
    same = df["icao"].eq(df["icao"].shift())
    dt = df["t"].diff().where(same)
    dist = np.hypot(df["x"].diff(), df["y"].diff()).where(same)
    speed_prev = (dist / dt * 3600).where(dt > 0)
    speed_next = speed_prev.shift(-1)
    glitch = (speed_prev > args.max_speed) & (speed_next > args.max_speed)
    df = df[~glitch.fillna(False)].reset_index(drop=True)

    same = df["icao"].eq(df["icao"].shift())
    dt = df["t"].diff().where(same)
    dist = np.hypot(df["x"].diff(), df["y"].diff()).where(same)
    speed_prev = (dist / dt * 3600).where(dt > 0)
    new_seg = (~same) | (dt > args.gap) | (speed_prev > args.max_speed)
    df["seg"] = new_seg.cumsum()

    step = args.step
    out = {k: [] for k in ["flight_id", "icao", "callsign", "reg", "type",
                           "squawk", "category", "t", "lat", "lon", "x_nm", "y_nm", "alt_ft",
                           "gs_kt", "track_deg", "vrate_fpm", "interpolated"]}
    n_flights = 0
    for _, g in df.groupby("seg", sort=False):
        t = g["t"].to_numpy()
        if len(g) < 3 or t[-1] - t[0] < args.min_minutes * 60:
            continue
        tg = np.arange(math.ceil(t[0] / step) * step,
                       math.floor(t[-1] / step) * step + 1e-6, step)
        if len(tg) < 3:
            continue
        xg = np.interp(tg, t, g["x"].to_numpy())
        yg = np.interp(tg, t, g["y"].to_numpy())
        ag = np.interp(tg, t, g["alt_baro"].to_numpy())
        lat = np.interp(tg, t, g["lat"].to_numpy())
        lon = np.interp(tg, t, g["lon"].to_numpy())

        # velocity: reported values where available, derived otherwise
        vx = np.gradient(xg, step) * 3600
        vy = np.gradient(yg, step) * 3600
        gs = interp_valid(tg, t, g["gs"].to_numpy())
        gs = np.where(np.isnan(gs), np.hypot(vx, vy), gs)
        trk = interp_angle(tg, t, g["track"].to_numpy())
        trk = np.where(np.isnan(trk), np.degrees(np.arctan2(vx, vy)) % 360, trk)
        vr = interp_valid(tg, t, g["vrate"].to_numpy())
        vr = np.where(np.isnan(vr), np.gradient(ag, step) * 60, vr)

        idx = np.searchsorted(t, tg)
        left = t[np.clip(idx - 1, 0, len(t) - 1)]
        right = t[np.clip(idx, 0, len(t) - 1)]
        near = np.minimum(np.abs(tg - left), np.abs(tg - right))
        interpolated = near > args.interp_s

        icao = g["icao"].iloc[0]
        callsign = first_valid(g["callsign"]) or first_valid(g["reg"]) or icao
        n = len(tg)
        out["flight_id"].append(np.full(n, f"{icao}_{int(tg[0])}"))
        out["icao"].append(np.full(n, icao))
        out["callsign"].append(np.full(n, callsign))
        out["reg"].append(np.full(n, first_valid(g["reg"]) or ""))
        out["type"].append(np.full(n, first_valid(g["type"]) or ""))
        # squawk can change during a flight: carry the latest real value
        sq = g["squawk"].ffill().bfill().fillna("").astype(str).to_numpy()
        last = np.clip(np.searchsorted(t, tg, side="right") - 1, 0, len(t) - 1)
        out["squawk"].append(sq[last])
        out["category"].append(np.full(n, first_valid(g["category"]) or ""))
        out["t"].append(tg)
        out["lat"].append(lat)
        out["lon"].append(lon)
        out["x_nm"].append(xg)
        out["y_nm"].append(yg)
        out["alt_ft"].append(ag)
        out["gs_kt"].append(gs)
        out["track_deg"].append(trk)
        out["vrate_fpm"].append(vr)
        out["interpolated"].append(interpolated)
        n_flights += 1

    if n_flights == 0:
        return None
    flights = pd.DataFrame({k: np.concatenate(v) for k, v in out.items()})
    flights["time"] = pd.to_datetime(flights["t"], unit="s", utc=True)
    flights["vx_kt"] = flights["gs_kt"] * np.sin(np.radians(flights["track_deg"]))
    flights["vy_kt"] = flights["gs_kt"] * np.cos(np.radians(flights["track_deg"]))
    v, alt = flights["vrate_fpm"], flights["alt_ft"]
    flights["phase"] = np.select(
        [v >= 300, v <= -300, alt >= 25000], ["climb", "descent", "cruise"],
        default="level")
    print(f"  {n_raw:,} raw points -> {len(flights):,} clean points, "
          f"{n_flights:,} flights, "
          f"{flights['interpolated'].mean() * 100:.1f}% interpolated")
    return flights


def cmd_clean(args):
    files = expand(args.input)
    out = Path(args.out)
    (out / "flights").mkdir(parents=True, exist_ok=True)
    meta = load_meta(out)

    if args.center:
        center = args.center
    elif "center" in meta:
        center = meta["center"]
    else:
        first = pd.read_parquet(files[0], columns=["lat", "lon"]).dropna()
        if first.empty:
            sys.exit("First file has no points; give --center LAT LON.")
        center = [float((first.lat.min() + first.lat.max()) / 2),
                  float((first.lon.min() + first.lon.max()) / 2)]
    meta.update({"center": center, "step_s": args.step,
                 "projection": "azimuthal_equidistant", "radius_nm": R_NM})
    save_meta(out, meta)
    print(f"Centre: lat {center[0]:.3f}, lon {center[1]:.3f}; step {args.step}s")

    for f in files:
        print(Path(f).name)
        flights = clean_file(f, args, center)
        if flights is None:
            print("  nothing left after cleaning, skipped")
            continue
        stem = Path(f).stem
        flights.to_parquet(out / "flights" / f"{stem}_flights.parquet",
                           index=False)


# --------------------------------------------------------------------------
# Step 2: windows for training
# --------------------------------------------------------------------------
FEATURES = ["x_nm", "y_nm", "alt_ft", "vx_kt", "vy_kt", "vrate_fpm"]
TARGETS = ["x_nm", "y_nm", "alt_ft"]


def day_split_map(days, fractions=(0.70, 0.15, 0.15)):
    days = sorted(days)
    n = len(days)
    n_train = max(1, int(round(n * fractions[0])))
    n_val = max(1, int(round(n * fractions[1])))
    mapping = {}
    for i, d in enumerate(days):
        mapping[d] = 0 if i < n_train else (1 if i < n_train + n_val else 2)
    return mapping


def hash_split(flight_id, fractions=(0.70, 0.15, 0.15)):
    h = int(hashlib.md5(flight_id.encode()).hexdigest(), 16) % 100
    return 0 if h < fractions[0] * 100 else (
        1 if h < (fractions[0] + fractions[1]) * 100 else 2)


def cmd_windows(args):
    files = expand(args.flights)
    meta = load_meta(args.out)
    step = float(meta.get("step_s", args.step))
    H = int(round(args.history / step))
    F = int(round(args.horizon / step))
    S = max(1, int(round(args.stride / step)))
    rng = np.random.default_rng(args.seed)

    X, Y, ORIGIN, FID, T0, DAY = [], [], [], [], [], []
    for f in files:
        df = pd.read_parquet(f)
        taken = 0
        for fid, g in df.groupby("flight_id", sort=False):
            if len(g) < H + F:
                continue
            feat = g[FEATURES].to_numpy(dtype=np.float32)
            targ = g[TARGETS].to_numpy(dtype=np.float32)
            interp = g["interpolated"].to_numpy(dtype=np.float32)
            times = g["t"].to_numpy()
            starts = np.arange(0, len(g) - H - F + 1, S)
            for s in starts:
                if interp[s:s + H + F].mean() > args.max_interp:
                    continue
                X.append(feat[s:s + H])
                Y.append(targ[s + H:s + H + F])
                ORIGIN.append(targ[s + H - 1])
                FID.append(fid)
                T0.append(times[s + H - 1])
                DAY.append(pd.Timestamp(times[s + H - 1], unit="s").strftime("%Y-%m-%d"))
                taken += 1
        print(f"{Path(f).name}: {taken:,} windows so far {len(X):,}")

    if not X:
        sys.exit("No windows produced (flights too short or too interpolated).")

    X = np.stack(X); Y = np.stack(Y); ORIGIN = np.stack(ORIGIN)
    FID = np.array(FID); T0 = np.array(T0); DAY = np.array(DAY)
    if args.max_windows and len(X) > args.max_windows:
        keep = np.sort(rng.choice(len(X), args.max_windows, replace=False))
        X, Y, ORIGIN, FID, T0, DAY = (a[keep] for a in (X, Y, ORIGIN, FID, T0, DAY))

    days = set(DAY.tolist())
    if len(days) >= 3:
        mapping = day_split_map(days)
        split = np.array([mapping[d] for d in DAY])
        how = "by day (earlier days train, later days validate/test)"
    else:
        split = np.array([hash_split(f) for f in FID])
        how = "by flight (fewer than 3 days of data)"
    print(f"Split {how}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, code in (("train", 0), ("val", 1), ("test", 2)):
        m = split == code
        np.savez_compressed(out / f"{name}.npz", X=X[m], Y=Y[m],
                            origin=ORIGIN[m], flight_id=FID[m], t_last=T0[m],
                            day=DAY[m])
        print(f"  {name}: {m.sum():,} windows")
    meta.update({"history_steps": H, "horizon_steps": F, "stride_steps": S,
                 "features": FEATURES, "targets": TARGETS})
    save_meta(out, meta)
    print(f"X shape {X.shape} (windows, history steps, features); "
          f"Y shape {Y.shape} (windows, future steps, targets)")


# --------------------------------------------------------------------------
# Step 3: replay JSON
# --------------------------------------------------------------------------
def cmd_replay(args):
    files = expand(args.flights)
    meta = load_meta(Path(files[0]).parent.parent)
    df = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)

    if args.from_time:
        df = df[df["time"] >= pd.Timestamp(args.from_time, tz="UTC")]
    if args.to_time:
        df = df[df["time"] <= pd.Timestamp(args.to_time, tz="UTC")]
    if args.bbox:
        w, s, e, n = args.bbox
        df = df[df["lon"].between(w, e) & df["lat"].between(s, n)]
    if df.empty:
        sys.exit("Nothing in that time range / area.")

    step = float(meta.get("step_s", args.step))
    every = max(1, args.every)
    base = step * every
    flights = []
    for fid, g in df.groupby("flight_id", sort=False):
        g = g.sort_values("t").iloc[::every]
        t = g["t"].to_numpy()
        # split where the aircraft left the area / time range and came back
        cut = np.where(np.diff(t) > base * 1.5)[0] + 1
        for k, part in enumerate(np.split(np.arange(len(g)), cut)):
            if len(part) < 2:
                continue
            p = g.iloc[part]
            flights.append({
                "id": fid if k == 0 else f"{fid}_r{k}",
                "icao": p["icao"].iloc[0],
                "callsign": p["callsign"].iloc[0],
                "type": p["type"].iloc[0],
                "t0": float(p["t"].iloc[0]),
                "n": int(len(p)),
                "lat": p["lat"].round(5).tolist(),
                "lon": p["lon"].round(5).tolist(),
                "x": p["x_nm"].round(2).tolist(),
                "y": p["y_nm"].round(2).tolist(),
                "alt": p["alt_ft"].round(0).astype(int).tolist(),
                "gs": p["gs_kt"].round(0).astype(int).tolist(),
                "trk": p["track_deg"].round(1).tolist(),
                "vr": p["vrate_fpm"].round(0).astype(int).tolist(),
            })
    doc = {
        "meta": {
            "start": float(df["t"].min()), "end": float(df["t"].max()),
            "step_s": base,
            "center": meta.get("center"),
            "units": {"x": "NM", "y": "NM", "alt": "ft", "gs": "kt",
                      "trk": "deg (0=N, clockwise)", "vr": "ft/min",
                      "time": "t0 is UTC epoch seconds; sample i is at t0 + i*step_s"},
            "n_flights": len(flights),
        },
        "flights": flights,
    }
    Path(args.out).write_text(json.dumps(doc, separators=(",", ":")))
    size = Path(args.out).stat().st_size / 1e6
    print(f"{len(flights):,} flights, step {base:g}s -> {args.out} ({size:.1f} MB)")
    if size > 50:
        print("Large file: use --from/--to, --bbox or --every to shrink it.")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("clean", help="raw Parquet -> clean fixed-step flights")
    c.add_argument("--input", required=True, help="file, folder or glob")
    c.add_argument("--out", default="prepared")
    c.add_argument("--step", type=float, default=5.0, help="seconds between samples")
    c.add_argument("--gap", type=float, default=60.0,
                   help="start a new flight when points are further apart (s)")
    c.add_argument("--interp-s", type=float, default=10.0,
                   help="flag a sample as interpolated when no real point is "
                        "within this many seconds")
    c.add_argument("--min-minutes", type=float, default=2.0)
    c.add_argument("--max-speed", type=float, default=900.0,
                   help="implied speed (kt) above which a position is a glitch")
    c.add_argument("--center", type=float, nargs=2, metavar=("LAT", "LON"))
    c.add_argument("--keep-ground", action="store_true")
    c.set_defaults(func=cmd_clean)

    w = sub.add_parser("windows", help="clean flights -> train/val/test arrays")
    w.add_argument("--flights", required=True)
    w.add_argument("--out", default="prepared")
    w.add_argument("--step", type=float, default=5.0)
    w.add_argument("--history", type=float, default=120.0, help="seconds in")
    w.add_argument("--horizon", type=float, default=300.0, help="seconds out")
    w.add_argument("--stride", type=float, default=60.0, help="seconds between windows")
    w.add_argument("--max-interp", type=float, default=0.3,
                   help="skip windows with more interpolated share than this")
    w.add_argument("--max-windows", type=int, default=0, help="0 = no cap")
    w.add_argument("--seed", type=int, default=0)
    w.set_defaults(func=cmd_windows)

    r = sub.add_parser("replay", help="clean flights -> JSON for animation")
    r.add_argument("--flights", required=True)
    r.add_argument("--out", default="replay.json")
    r.add_argument("--step", type=float, default=5.0)
    r.add_argument("--from", dest="from_time", help='UTC, e.g. "2025-03-05 06:00"')
    r.add_argument("--to", dest="to_time")
    r.add_argument("--bbox", type=float, nargs=4, metavar=("W", "S", "E", "N"))
    r.add_argument("--every", type=int, default=1, help="keep every Nth sample")
    r.set_defaults(func=cmd_replay)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
