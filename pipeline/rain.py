"""Rain for today and tomorrow in every province, from the boosting model.

python pipeline/rain.py train   fit on data/*.csv and write pipeline/rain_model.joblib
python pipeline/rain.py         fetch the latest inputs and write site/data/rain.json

Inputs: day of year, latitude, longitude, BoB and Sumatra indexes (as in the original
dsRain model), plus rain on the day before and over the week before. See evaluate.py:
without recent rain the model loses to a plain seasonal average, and more than one day
ahead it does not beat it either, so nothing beyond tomorrow is published.
"""
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import fetch
from evaluate import fit_model, table

HERE = Path(__file__).resolve().parent
MODEL = HERE / "rain_model.joblib"
OUT = HERE.parent / "site" / "data" / "rain.json"
ICT = timezone(timedelta(hours=7))
FORECAST = "https://api.open-meteo.com/v1/forecast"
# Province codes for the station names; Bueng Kan has no station in the original list
NEW = pd.DataFrame([{"province": "BuengKan", "lat": 18.36, "lng": 103.65}])


def features(rain, st, sla):
    """One row per day and place, using only what is known by the end of the day before."""
    s = sla.reindex(rain.index.union(sla.index)).sort_index().ffill(limit=30).reindex(rain.index).shift(1)
    return table(rain, st, {"last": rain.shift(1).to_numpy(), "week": rain.shift(1).rolling(7).mean().to_numpy(),
                            "bob": s.bpos - s.bneg, "smt": s.spos - s.sneg})


def train():
    st = fetch.stations()
    rain = fetch.load("rain.csv")[st.province]
    x, y = features(rain, st, fetch.load("sea_level.csv")), rain.to_numpy().ravel()
    ok = np.isfinite(y) & x["week"].notna().to_numpy()
    joblib.dump(fit_model(x[ok], y[ok]), MODEL, compress=3)
    print(f"trained on {ok.sum()} rows up to {rain.index.max().date()}, {MODEL.stat().st_size // 1024} KB")


def recent_rain(st, today):
    past = fetch.rain_chunk(today - timedelta(9), today - timedelta(1), st)
    r = fetch.get(FORECAST, params={
        "latitude": ",".join(map(str, st.lat)), "longitude": ",".join(map(str, st.lng)),
        "daily": "precipitation_sum", "forecast_days": 1, "timezone": "Asia/Bangkok"}).json()
    # today's total is part measured, part forecast until midnight
    past.loc[pd.Timestamp(today)] = [x["daily"]["precipitation_sum"][0] for x in r]
    past.loc[pd.Timestamp(today + timedelta(1))] = np.nan
    return past


def recent_sla(today):
    """The slow part. An older value is fine for a day or two: sea level drifts slowly."""
    old = fetch.load("sea_level.csv")
    try:
        new = fetch.sla_chunk(today - timedelta(4), today - timedelta(2), 1)
        return new.combine_first(old)
    except Exception as e:
        print("using saved sea level:", str(e)[:150])
        return old


def predict():
    now = datetime.now(ICT)
    today = now.date()
    st = pd.concat([fetch.stations(), NEW], ignore_index=True)
    rain = recent_rain(st, today)
    if rain.iloc[:-1].isna().any(axis=None):
        raise RuntimeError("recent rain is incomplete; keeping the previous forecast")
    sla = recent_sla(today)
    age = (pd.Timestamp(today) - sla.index.max()).days
    x = features(rain, st, sla).tail(2 * len(st))
    mm = np.clip(joblib.load(MODEL).predict(x), 0, None).reshape(2, -1).round(1)
    codes = json.loads((HERE / "province_codes.json").read_text())
    out = {"generated": now.isoformat(timespec="minutes"), "days": [str(today), str(today + timedelta(1))],
           "sea_level_date": str(sla.index.max().date()),
           "values": {codes[p]: [float(a), float(b)] for p, a, b in zip(st.province, *mm)}}
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{len(out['values'])} provinces, sea level {age} days old, today {mm[0].min()}-{mm[0].max()}, tomorrow {mm[1].min()}-{mm[1].max()} mm")


if __name__ == "__main__":
    train() if sys.argv[1:] == ["train"] else predict()
