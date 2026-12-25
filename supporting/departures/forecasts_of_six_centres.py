"""Did the weather bring the peak? Repeat forecasts of past years by six centres, first days against later days.

The first five days of a forecast still have the observed weather, days 32 to 36 do not. The archive holds no sunlight at the top
of the atmosphere; the sunlight absorbed at the surface is compared, September 2019 to May 2020 against other years
(Supplementary Note 30).

Reads   data/extract/s2s_days, data/extract/cmip7_sfc, data/extract/real_weather_boxes.nc, CERES EBAF
Writes  results/supporting/departures/forecasts_of_six_centres.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from datetime import date, timedelta

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import t as student

from sunlight.drawn import (
    AFTER,
    PEAK,
    SEASONS,
)
from sunlight.months import decimal_year
from sunlight.paths import CERES, REDUCED, store
from sunlight.statistics import correlation, without_line

S2S = REDUCED / "s2s_days"
CENTRES = ("cnrm", "jma", "ecmwf", "kma", "eccc", "cma", "hmcr")
YEARS_ALL = ("2009-01", "2017-12")  # the common years of the forecasts


def s2s_series():
    """{centre: {band: monthly global means of the sunlight absorbed at the surface, W m-2}}.

    A start counts for the month of the middle day of its five days, taken from a year without leap day, so
    that every year has the same starts.
    """

    e = np.clip(np.linspace(90.75, -90.75, 122), -90, 90)
    w = np.abs(np.diff(np.sin(np.deg2rad(e)))) / 2
    X = {}
    for o in CENTRES:
        if not (S2S / f"{o}.nc").exists():
            continue
        d = xr.open_dataset(S2S / f"{o}.nc")
        g = (d.energy.values * w).sum(2)
        t = d.start.values.astype(str)
        h = [int(k) // 24 for k in d.hours.values]
        X[o] = {}
        for n, v, mid in (
            ("days 1-5", g[:, 0], 2),
            ("days 6-10", g[:, 1] - g[:, 0], 7),
            ("later days", g[:, 3] - g[:, 2], h[2] + 2),
        ):
            k = [
                (lambda q: f"{int(i[:4]) + q.year - 2001}-{q.month:02d}")(
                    date(2001, int(i[4:6]), min(int(i[6:]), 28) if i[4:6] == "02" else int(i[6:]))
                    + timedelta(mid)
                )
                for i in t
            ]
            c = pd.Series(v / 432000, k).groupby(level=0)
            m = c.mean()
            full = c.size().groupby(m.index.str[5:]).transform("max")
            X[o][n] = m[c.size() == full]
    return X


def excess(x, w, base):
    """Mean of a window above the base line:

    `mean` (2009-2017), `seasons` (the three before the peak, same months) or `line` (through the months from
    2005, or from the first year, to 2017).
    """
    if base == "seasons":
        k = int(w[0][:4]) - 2019
        return float(
            x[w[0] : w[1]].mean()
            - np.mean([x[f"{int(a[:4]) + k}{a[4:]}" : f"{int(b[:4]) + k}{b[4:]}"].mean() for a, b in SEASONS])
        )
    c = x[YEARS_ALL[0] : YEARS_ALL[1]].groupby(x[YEARS_ALL[0] : YEARS_ALL[1]].index.str[5:]).mean()
    d = pd.Series(x.values - c.reindex(x.index.str[5:]).values, x.index)
    if base == "line":
        b = d["2005-01":"2017-12"]
        d = d - np.polyval(np.polyfit(decimal_year(b.index), b.values, 1), decimal_year(d.index))
    return float(d[w[0] : w[1]].mean())


def spread(v):
    """Mean and 90 % half-width (Student) over the centres."""

    v = np.array(v, float)
    return [
        float(v.mean()),
        float(student.ppf(0.95, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None,
        len(v),
    ]


def s2s_map(o, band, windows):
    """Mean 5-degree map of the five-day means whose middle day lies in the windows (all windows with equal
    weight).
    """

    d = xr.open_dataset(S2S / f"{o}.nc")
    mid = {"days 1-5": 2, "days 6-10": 7, "later days": int(d.hours.values[2]) // 24 + 2}[band]
    t = d.start.values.astype(str)
    k = np.array([(date(int(i[:4]), int(i[4:6]), int(i[6:])) + timedelta(mid)).strftime("%Y-%m") for i in t])
    z = d.boxes.sel(band=band).values.astype(float)
    return np.mean([z[(k >= a) & (k <= b)].mean(0) for a, b in windows], 0)


def surface_models():
    """{model: sunlight absorbed at the surface} of the eight models that are given only the observed ocean,
    up to three runs each.
    """
    A = {}
    for f in sorted((REDUCED / "cmip7_sfc").glob("*amip/*__rsds.nc")):
        u = f.with_name(f.name.replace("rsds", "rsus"))
        if u.exists():
            a, b = xr.open_dataset(f), xr.open_dataset(u)
            A.setdefault(f.name.split("__")[0], []).append(
                pd.Series(a.rsds_global.values - b.rsus_global.values, a.month.values.astype(str))
            )
    return {m: sum(v) / len(v) for m, v in A.items()}


def main():
    """First days against later days, by centre and band, against three base lines; their response to ordinary
    months; the map of the peak.
    """
    X = s2s_series()
    e = xr.open_dataset(CERES)
    la = e.lat.values
    w = np.sin(np.deg2rad(la + 0.5)) - np.sin(np.deg2rad(la - 0.5))
    C = pd.Series(
        (e.sfc_net_sw_all_mon.mean("lon").values.astype(float) * w).sum(1) / w.sum(),
        [str(t)[:7] for t in e.time.values],
    )
    A = surface_models()
    R = {
        "months": {
            o: [x["days 1-5"].index[0], x["days 1-5"].index[-1], len(x["days 1-5"])] for o, x in X.items()
        },
        "mean level 2009-2017": {
            o: {n: float(v["2009":"2017-12"].mean()) for n, v in x.items()} for o, x in X.items()
        },
        "satellites, mean level 2009-2017": float(C["2009":"2017-12"].mean()),
    }
    D = {o: (x["days 1-5"] - x["later days"]).dropna() for o, x in X.items()}
    W = {
        "peak": PEAK,
        "after": AFTER,
        "2022-2023": ("2022-01", "2023-12"),
        "before May 2002": ("2000-05", "2002-04"),
    }

    def months_between(u):
        return [
            f"{y}-{m:02d}"
            for y in range(int(u[0][:4]), int(u[1][:4]) + 1)
            for m in range(1, 13)
            if u[0] <= f"{y}-{m:02d}" <= u[1]
        ]

    def is_complete(x, u):
        return all(m in x.index for m in months_between(u))

    for k, u in W.items():
        for b in ("line", "mean", "seasons"):
            if b == "seasons" and k != "peak":
                continue

            def usable(x):
                return is_complete(x, u) and (b != "seasons" or all(is_complete(x, i) for i in SEASONS))

            q = {o: excess(d, u, b) for o, d in D.items() if usable(d)}
            r = {
                "brought by the weather (days 1-5 minus later days)": {
                    "mean, half-width, centres": spread(list(q.values())) if q else None,
                    "by centre": q,
                }
            }
            for n in ("days 1-5", "days 6-10", "later days"):
                v = {
                    o: excess((C - x[n]).dropna(), u, b)
                    for o, x in X.items()
                    if usable(x[n]) and is_complete(C, u)
                }
                r[f"left of the satellites, {n}"] = {
                    "mean, half-width, centres": spread(list(v.values())) if v else None,
                    "by centre": v,
                }
            if A and u[0] >= "2000-03" and u[1] <= "2021-12":
                v = {m: excess((C - x).dropna(), u, b) for m, x in A.items()}
                r["left of the satellites, models given only the ocean"] = {
                    "mean, half-width, centres": spread(list(v.values())),
                    "by centre": v,
                }
            R[f"{k}, {b}"] = r
    Y = (
        pd.DataFrame(
            {
                o: d
                - d[YEARS_ALL[0] : YEARS_ALL[1]]
                .groupby(d[YEARS_ALL[0] : YEARS_ALL[1]].index.str[5:])
                .mean()
                .reindex(d.index.str[5:])
                .values
                for o, d in D.items()
                if is_complete(d, ("2009-01", PEAK[1]))
            }
        )
        .dropna()
        .mean(axis=1)
        if D
        else None
    )
    if Y is not None:
        q = Y[:"2018-12"].rolling(9).mean().dropna()
        R["chance"] = dict(
            peak=float(Y[PEAK[0] : PEAK[1]].mean()),
            windows=len(q),
            as_large=int((q.abs() >= abs(float(Y[PEAK[0] : PEAK[1]].mean()))).sum()),
            largest=float(q.abs().max()),
            months=[Y.index[0], Y.index[-1]],
        )
    # how much of a change of the globe would D show? nine-month means of ordinary months, March 2009 to
    # August 2018, straight line taken out
    if A:

        def nine_month_swings(series):
            """Running means over nine months, 2009 to 2018, without the calendar means and the straight line."""
            series = series["2009-03":"2018-08"]
            series = series - series.groupby(series.index.str[5:]).transform("mean")
            return pd.Series(without_line(series), series.index).rolling(9).mean().dropna()

        def slope_and_correlation(y, x):
            y, x = pd.concat([y, x], axis=1, join="inner").values.T
            x, y = x - x.mean(), y - y.mean()
            return [float(y @ x / (x @ x)), correlation(y, x)]

        gap = nine_month_swings(C) - nine_month_swings(sum(A.values()) / len(A))
        R["sensitivity, nine-month means 2009-2018: slope, correlation"] = {}
        for n, use in (
            ("six centres", [o for o in D if o != "kma"]),
            ("without CMA and HMCR", [o for o in D if o not in ("kma", "cma", "hmcr")]),
        ):

            def mean_of_centres(k):
                return sum(nine_month_swings(X[o][k]) for o in use) / len(use)

            R["sensitivity, nine-month means 2009-2018: slope, correlation"][n] = {
                "first days on satellites": slope_and_correlation(
                    mean_of_centres("days 1-5"), nine_month_swings(C)
                ),
                "later days on satellites": slope_and_correlation(
                    mean_of_centres("later days"), nine_month_swings(C)
                ),
                "D on satellites minus ocean-only models": slope_and_correlation(
                    mean_of_centres("days 1-5") - mean_of_centres("later days"), gap
                ),
            }
    f = np.diff(np.sin(np.deg2rad(np.arange(-90, 91, 5))))[:, None] * np.ones(72)
    f /= f.sum()

    def centred(q):
        return q - (q * f).sum()

    def map_correlation(u, v):
        return float(
            (centred(u) * centred(v) * f).sum()
            / np.sqrt((centred(u) ** 2 * f).sum() * (centred(v) ** 2 * f).sum())
        )

    d = xr.open_dataset(REDUCED / "real_weather_boxes.nc")
    M = list(d.month.values.astype(str))

    def change_at_the_peak(n):
        return -(
            np.nanmean(d[n].values[M.index(PEAK[0]) : M.index(PEAK[1]) + 1].astype(float), 0)
            - np.mean(
                [np.nanmean(d[n].values[M.index(i) : M.index(j) + 1].astype(float), 0) for i, j in SEASONS], 0
            )
        )

    miss = change_at_the_peak("CERES") - change_at_the_peak("ocean only")
    B = {
        o: {n: s2s_map(o, n, [PEAK]) - s2s_map(o, n, SEASONS) for n in ("days 1-5", "later days")}
        for o, x in D.items()
        if is_complete(x, PEAK) and all(is_complete(x, i) for i in SEASONS)
    }
    if B:
        G = {o: b["days 1-5"] - b["later days"] for o, b in B.items()}
        Y1 = np.mean(list(G.values()), 0)
        R[
            "map: what the weather brings (surface) against what the ocean-only models miss (top of the atmosphere)"
        ] = dict(
            correlation=map_correlation(miss, Y1),
            by_centre={o: map_correlation(miss, q) for o, q in G.items()},
            globe=dict(missed=float((miss * f).sum()), brought=float((Y1 * f).sum())),
        )
    store("departures/forecasts_of_six_centres", R)


if __name__ == "__main__":
    main()
