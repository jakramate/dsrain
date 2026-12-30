"""Download sea-level and rainfall history into data/ (incremental, no login needed).

Sea level: NOAA CoastWatch blended altimetry, daily SLA at 0.25 degrees.
Rainfall:  Open-Meteo archive (reanalysis), daily totals in Asia/Bangkok days.
"""
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
STATIONS = ROOT / "static" / "thailand_metstation.csv"
START = date(2017, 1, 1)
OVERLAP = 14  # re-fetch recent days, since both sources revise them

# The same dataset on two NOAA servers; either can be very slow on a given day
ERDDAP = [f"https://{h}.noaa.gov/erddap/griddap/noaacwBLENDEDsshDaily.csvp" for h in ("polarwatch", "coastwatch")]
RAIN = "https://archive-api.open-meteo.com/v1/archive"

# name: (lat min, lat max, lon min, lon max)
# bpos uses 87-89E, as the original ingestion code did. bpos_doc is the 82-84E
# box described on the original website. The two never agreed.
BOXES = {
    "bpos": (11, 13, 87, 89),
    "bpos_doc": (11, 13, 82, 84),
    "bneg": (11, 13, 96, 98),
    "spos": (-2, 2, 94, 96),
    "sneg": (-10, -8, 88, 99),
}


def get(url, tries=5, **kw):
    for i in range(tries):
        try:
            r = requests.get(url, timeout=180, **kw)
            if r.status_code == 200:
                return r
            err = f"HTTP {r.status_code}: {r.text[:200]}"
        except requests.RequestException as e:
            err = str(e)
        if i < tries - 1:
            time.sleep(15 * (i + 1))
    raise RuntimeError(f"{url} failed: {err}")


def stations():
    return pd.read_csv(STATIONS, dtype={"stncode": str}, encoding="utf-8-sig")


def load(name):
    path = DATA / name
    return pd.read_csv(path, index_col="date", parse_dates=True) if path.exists() else None


def save(new, name):
    """Merge new rows over what is on disk, so an interrupted run loses nothing."""
    old = load(name)
    if old is not None:
        new = new.combine_first(old)
    new = new.sort_index()
    new.index.name = "date"
    tmp = DATA / (name + ".tmp")
    new.to_csv(tmp)
    tmp.replace(DATA / name)
    print(f"{name}: {len(new)} days, {new.index.min().date()} to {new.index.max().date()}", flush=True)


def sla_chunk(first, last, step):
    """Mean sea level anomaly per box. One request covers all boxes."""
    q = f"?sla[({first}T00:00:00Z):{step}:({last}T00:00:00Z)][(-10):1:(13)][(82):1:(99)]"
    for server in ERDDAP:
        try:
            text = get(server + q, tries=2).text
            break
        except RuntimeError as e:
            error = e
    else:
        raise error
    df = pd.read_csv(io.StringIO(text))
    df.columns = ["time", "lat", "lon", "sla"]
    day = pd.to_datetime(df.time.str[:10])
    out = {}
    for name, (s, n, w, e) in BOXES.items():
        inside = df.lat.between(s, n) & df.lon.between(w, e)
        out[name] = df[inside].groupby(day[inside]).sla.mean()
    return pd.DataFrame(out).round(5)


def fetch_sla():
    """The server opens one file per day, so ask for little: every 5th day of
    history in 25-day pieces, and every day only for the last two weeks."""
    today = date.today()
    recent = today - timedelta(14)
    old = load("sea_level.csv")
    have = set() if old is None else {d.date() for d in old.index}
    jobs = [(recent, None, 1)]
    first = START
    while first < recent:
        last = min(first + timedelta(24), recent)
        if not any(first <= d <= last for d in have):
            jobs.append((first, last, 5))
        first += timedelta(25)

    failed = []
    with ThreadPoolExecutor(1) as pool:  # this server times out when asked for more at once
        runs = {pool.submit(sla_chunk, a, b or today - timedelta(1), k): a for a, b, k in jobs}
        for run in as_completed(runs):
            try:
                save(run.result(), "sea_level.csv")
            except Exception as e:
                failed.append(runs[run])
                print("sea level piece failed:", runs[run], str(e)[:150], flush=True)
    if recent in failed:
        raise RuntimeError("could not fetch recent sea level")


def rain_chunk(first, last, st):
    r = get(RAIN, params={
        "latitude": ",".join(map(str, st.lat)), "longitude": ",".join(map(str, st.lng)),
        "start_date": first, "end_date": last, "daily": "precipitation_sum",
        "timezone": "Asia/Bangkok"}, tries=1 if first.year == last.year and (last - first).days > 60 else 4).json()
    return pd.DataFrame(
        {p: x["daily"]["precipitation_sum"] for p, x in zip(st.province, r)},
        index=pd.to_datetime(r[0]["daily"]["time"]), dtype=float)


def fetch_rain():
    """Recent days first, then missing years, newest first. A year of all stations
    is a large share of the free hourly quota, so stop at the limit and resume next run."""
    st = stations()
    last = date.today() - timedelta(1)
    save(rain_chunk(last - timedelta(OVERLAP), last, st), "rain.csv")
    for year in range(last.year, START.year - 1, -1):
        a, b = date(year, 1, 1), min(date(year, 12, 31), last)
        have = load("rain.csv").loc[str(a):str(b)].dropna(how="all")
        if len(have) >= (b - a).days - 5:
            continue
        try:
            save(rain_chunk(a, b, st), "rain.csv")
        except RuntimeError as e:
            print(f"rain {year} not fetched, run again later:", str(e)[-200:], flush=True)
            break


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    what = sys.argv[1:] or ["sla", "rain"]
    if "sla" in what:
        fetch_sla()
    if "rain" in what:
        fetch_rain()
