"""Write site/data/sensors.json: PM2.5 from volunteers' sensors on Sensor.Community.

Readings are open data under the Database Contents License. The 24-hour file holds one
average per sensor. A district is "confirmed" only when sensors at two or more places
agree; otherwise its readings are shown as unconfirmed and never change the colour.
Low-cost sensors read high in damp air; no correction is made for that yet.
"""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median

import requests

DATA = Path(__file__).resolve().parent.parent / "site" / "data"
FEED = "https://data.sensor.community/static/v2/data.24h.json"
ICT = timezone(timedelta(hours=7))
MAX_AGE = timedelta(hours=6)


def contains(geometry, x, y):
    def ring(r):
        hit, j = False, len(r) - 1
        for i in range(len(r)):
            (xi, yi), (xj, yj) = r[i], r[j]
            if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
                hit = not hit
            j = i
        return hit
    polys = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
    return any(ring(p[0]) and not any(ring(h) for h in p[1:]) for p in polys)


def judge(readings):
    """[confirmed value or None, places that agree, all readings], one reading per place."""
    mid = median(readings)
    agree = [r for r in readings if abs(r - mid) <= max(10, 0.3 * mid)]
    ok = len(agree) >= 2
    return [round(median(agree), 1) if ok else None, len(agree) if ok else 0, sorted(round(r, 1) for r in readings)]


def collect(records, districts, now):
    places = {}
    for r in records:
        loc = r["location"]
        if loc.get("country") != "TH" or loc.get("indoor"):
            continue
        if now - datetime.fromisoformat(r["timestamp"]).replace(tzinfo=timezone.utc) > MAX_AGE:
            continue
        for v in r["sensordatavalues"]:
            if v["value_type"] == "P2" and 0 < float(v["value"]) <= 600:
                # rounded, so sensors side by side count as one place
                spot = (round(float(loc["longitude"]), 3), round(float(loc["latitude"]), 3))
                places.setdefault(spot, []).append(float(v["value"]))
    by_district = {}
    for (x, y), values in places.items():
        home = next((f["properties"]["id"] for f in districts if contains(f["geometry"], x, y)), None)
        if home:
            by_district.setdefault(home, []).append(median(values))
    return {k: judge(v) for k, v in sorted(by_district.items())}


def main():
    r = requests.get(FEED, timeout=90)
    r.raise_for_status()
    records = r.json()
    if not records:
        raise RuntimeError("the feed is empty")
    districts = json.loads((DATA / "districts.json").read_text(encoding="utf-8"))["features"]
    now = datetime.now(timezone.utc)
    values = collect(records, districts, now)
    (DATA / "sensors.json").write_text(json.dumps(
        {"generated": now.astimezone(ICT).isoformat(timespec="minutes"), "values": values}, separators=(",", ":")))
    print(f"{len(values)} districts with sensors, {sum(v[0] is not None for v in values.values())} confirmed")


if __name__ == "__main__":
    main()
