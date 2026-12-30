"""Write site/data/pm25.json: modelled PM2.5 for every district (Open-Meteo / CAMS).

The model has one value per 0.4 degrees (about 45 km), coarser than most districts.
Each grid point is requested once, and districts are interpolated between the four
points around them. This smooths the map; it does not add real local detail.
"""
import json
import math
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

DATA = Path(__file__).resolve().parent.parent / "site" / "data"
API = "https://air-quality-api.open-meteo.com/v1/air-quality"
ICT = timezone(timedelta(hours=7))
BATCH = 100
GRID = 0.4


def fetch(points):
    form = {"latitude": ",".join(f"{p[0] * GRID:.1f}" for p in points),
            "longitude": ",".join(f"{p[1] * GRID:.1f}" for p in points),
            "hourly": "pm2_5", "past_days": 2, "forecast_days": 3, "timezone": "Asia/Bangkok"}
    for wait in (5, 30, 65, None):
        try:
            r = requests.post(API, data=form, timeout=60)
            if r.ok and len(r.json()) == len(points):
                return r.json()
            err = f"HTTP {r.status_code} {r.text[:200]}"
        except requests.RequestException as e:
            err = str(e)
        if wait is None:
            raise RuntimeError(err)
        time.sleep(wait)


def mean(series, start, hours):
    """Mean over a window, or None when over a quarter of the hours are missing."""
    got = [series[t] for h in range(hours)
           if series.get(t := (start + timedelta(hours=h)).strftime("%Y-%m-%dT%H:00")) is not None]
    return round(sum(got) / len(got), 1) if len(got) >= hours * 0.75 else None


def corners(d):
    """The four grid points around a district, with bilinear weights."""
    y, x = d["lat"] / GRID, d["lon"] / GRID
    i, j = math.floor(y), math.floor(x)
    fy, fx = y - i, x - j
    return {(i, j): (1 - fy) * (1 - fx), (i, j + 1): (1 - fy) * fx,
            (i + 1, j): fy * (1 - fx), (i + 1, j + 1): fy * fx}


def blend(weights, grid, k):
    got = [(w, grid[p][k]) for p, w in weights.items() if grid[p][k] is not None]
    total = sum(w for w, _ in got)
    return round(sum(w * v for w, v in got) / total, 1) if total > 0.5 else None


def main():
    features = json.loads((DATA / "districts.json").read_text(encoding="utf-8"))["features"]
    districts = {f["properties"]["id"]: corners(f["properties"]) for f in features}
    points = sorted({p for c in districts.values() for p in c})
    now = datetime.now(ICT)
    hour = now.replace(minute=0, second=0, microsecond=0)
    midnight = hour.replace(hour=0)
    last24 = hour - timedelta(hours=23)
    # last 24 h, tomorrow, the day after, and the 24 h before the last 24 h
    windows = [last24, midnight + timedelta(days=1), midnight + timedelta(days=2), last24 - timedelta(hours=24)]
    grid = {}
    for i in range(0, len(points), BATCH):
        batch = points[i:i + BATCH]
        for p, x in zip(batch, fetch(batch)):
            s = dict(zip(x["hourly"]["time"], x["hourly"]["pm2_5"]))
            grid[p] = [mean(s, w, 24) for w in windows]
    values = {k: [blend(c, grid, n) for n in range(4)] for k, c in districts.items()}
    missing = sum(v[0] is None for v in values.values())
    if missing > len(values) * 0.1:
        raise RuntimeError(f"{missing} districts have no data; keeping the previous file")
    out = {"generated": now.isoformat(timespec="minutes"),
           "days": [w.strftime("%Y-%m-%d") for w in windows[1:3]], "source": "model", "values": values}
    (DATA / "pm25.json").write_text(json.dumps(out, separators=(",", ":")))
    v = sorted(x[0] for x in values.values() if x[0] is not None)
    print(f"{len(points)} grid points, {len(values)} districts, {missing} missing, min {v[0]} median {v[len(v)//2]} max {v[-1]}")


if __name__ == "__main__":
    main()
