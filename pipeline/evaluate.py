"""Does a rain model beat simple rules? Always scored on years it was not trained on.

Every rule uses only what is known the day before. Skill is the share of the
seasonal average's squared error that a rule removes: 0 = no better, below 0 = worse.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from fetch import load, stations

TEST_YEARS = [2022, 2023, 2024, 2025]
WET = 1.0  # mm; a day with at least this much counts as rainy


def seasonal(train, days):
    """Average by day of year and province, smoothed over about a month."""
    by_day = train.groupby(train.index.day_of_year).mean().reindex(range(1, 367)).interpolate()
    wide = pd.concat([by_day] * 3).rolling(31, center=True).mean().iloc[366:732]
    return wide.loc[days.day_of_year].to_numpy()


def table(rain, st, extra=None):
    """One row per day and province, as in the original model: date, place, then indexes."""
    n, m = rain.shape
    cols = {"doy": np.repeat(rain.index.day_of_year, m), "lat": np.tile(st.lat, n), "lng": np.tile(st.lng, n)}
    for name, v in (extra or {}).items():
        v = np.asarray(v, dtype=float)
        cols[name] = np.repeat(v, m) if v.ndim == 1 else v.ravel()
    return pd.DataFrame(cols)


def fit_model(x, y):
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
                                         min_samples_leaf=200, random_state=0).fit(x, y)


def fit_predict(x, y, train, test):
    ok = train & np.isfinite(y)
    return np.clip(fit_model(x[ok], y[ok]).predict(x[test]), 0, None)


def evaluate(extra_sets):
    st = stations()
    rain = load("rain.csv")[st.province]
    y = rain.to_numpy().ravel()
    year = np.repeat(rain.index.year, rain.shape[1])
    last = rain.shift(1)
    week = rain.shift(1).rolling(7).mean()
    sets = {"date + place only": {}, **extra_sets(rain, last, week)}
    rows = []
    for t in TEST_YEARS:
        # train on earlier years only: this is how it would be used
        tr_days, te_days = rain.index.year < t, rain.index.year == t
        truth = rain[te_days].to_numpy()
        base = seasonal(rain[tr_days], rain.index[te_days])
        preds = {"seasonal average": base, "same as yesterday": last[te_days].to_numpy()}
        for name, extra in sets.items():
            x = table(rain, st, extra)
            preds[name] = fit_predict(x, y, year < t, year == t).reshape(truth.shape)
        for name, p in preds.items():
            wet = truth >= WET
            # each rule gets the rain/no-rain cut-off that suits it best on this scale
            hit = max(((p >= c) == wet).mean() for c in (0.5, 1, 2, 3, 4, 5, 6))
            rows.append({"rule": name, "year": t, "mse": np.nanmean((p - truth) ** 2), "mae": np.nanmean(abs(p - truth)),
                         "wet_day_right": hit, "always_dry_or_wet": max(wet.mean(), 1 - wet.mean())})
    r = pd.DataFrame(rows)
    base = r[r.rule == "seasonal average"].set_index("year").mse
    r["skill"] = 1 - r.mse / r.year.map(base)
    print(r.pivot(index="rule", columns="year", values="skill").reindex(r.rule.unique()).round(3).to_string())
    print(r.groupby("rule", sort=False)[["mse", "mae", "wet_day_right", "always_dry_or_wet", "skill"]].mean().round(3).to_string())


if __name__ == "__main__":
    sla = load("sea_level.csv")
    print(f"sea level: {len(sla)} days, {sla.index.min().date()} to {sla.index.max().date()}")

    def sets(rain, last, week):
        # yesterday's value at the latest, carried forward between samples: never the future
        s = sla.reindex(rain.index.union(sla.index)).ffill().reindex(rain.index).shift(1)
        smt = s.spos - s.sneg
        code, doc = {"bob": s.bpos - s.bneg, "smt": smt}, {"bob": s.bpos_doc - s.bneg, "smt": smt}
        slow = {k + "_month": v.rolling(30, min_periods=10).mean() for k, v in code.items()}
        recent = {"last": last.to_numpy(), "week": week.to_numpy()}
        return {"original: date, place, BoB, SMT": code, "same, website's BoB box": doc,
                "original + monthly indexes": code | slow,
                "date, place, recent rain": recent, "recent rain + BoB, SMT": recent | code,
                "recent rain + all indexes": recent | code | slow}

    evaluate(sets)
