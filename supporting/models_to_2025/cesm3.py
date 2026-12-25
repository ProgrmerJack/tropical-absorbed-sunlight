"""CESM3/CAM7 over the observed ocean with and without the winds of ERA5, against the satellites (Supplementary Notes 1 and 2).

The curves come from the drawing of an open poster (download/cesm3_poster.py). The panel of absorbed sunlight is the one whose
CERES line agrees with CERES EBAF, and this line gives the scale.

Reads   results/series/cesm3_poster_curves.json, data/extract/cmip7_toa, CERES EBAF
Writes  results/supporting/models_to_2025/cesm3.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json

import numpy as np
import pandas as pd
import xarray as xr

from sunlight.months import TO_2017
from sunlight.paths import CERES, NEW_MODELS, SERIES, store
from sunlight.statistics import three_month_swings, trend, window_excess

LATE = {
    "2019-09..2020-05": ("2019-09", "2020-05"),
    "2018-09..2021-12": ("2018-09", "2021-12"),
    "2020-06..2021-12": ("2020-06", "2021-12"),
}


def main():
    e = xr.open_dataset(CERES)
    w = np.cos(np.deg2rad(e.lat.values))
    T = [str(t)[:7] for t in e.time.values]

    def global_mean(v):
        return pd.Series((v.mean("lon").values.astype(float) * w).sum(1) / w.sum(), T)["2000-03":"2021-12"]

    S = global_mean(e.solar_mon) - global_mean(e.toa_sw_all_mon)

    def departures_from(s, a, b):
        return pd.Series(
            s.values - s[a:b].groupby(s[a:b].index.str[5:]).mean().reindex(s.index.str[5:]).values, s.index
        )

    own = departures_from(S, "2003-01", "2021-12")
    P = json.loads((SERIES / "cesm3_poster_curves.json").read_text())
    best = None
    for k, v in P.items():  # the panel whose CERES line is absorbed sunlight as departures
        if "CERES" not in v or len(v["CERES"]) != 262 or len(v) < 5:
            continue
        b, a = np.polyfit(own.values, v["CERES"], 1)
        d = (np.array(v["CERES"]) - a) / b - own.values
        r = float(np.sqrt((d**2).mean()))
        if best is None or r < best[0]:
            best = (r, k, a, b)
    r, k, a, b = best
    if r >= 0.05:
        raise SystemExit("check failed: nothing is used")
    X = {
        n: departures_from(pd.Series((np.array(v[-262:]) - a) / b, own.index), "2003-01", "2017-12")
        for n, v in P[k].items()
    }
    C = departures_from(own, "2003-01", "2017-12")

    def slope(s):
        return float(120 * np.polyfit(np.arange(len(s)), s.values, 1)[0])

    R = dict(check=dict(rms=r, scale=b), trends_2000_2021={n: slope(s) for n, s in X.items()}, runs={})

    def above_line(s, w, line=True):
        return {
            z: dict(excess=v[0], half_width=v[1], months=v[2])
            for z, v in window_excess(s, w, line=line, base=TO_2017).items()
        }  # above the line of 2003-2017, as for the other models

    for n in ("winds", "winds, MODIS aerosol", "free", "free, MODIS aerosol"):
        d = C - X[n]
        f = "2000-05" if "MODIS" in n else "2000-03"
        q = {**above_line(d, LATE), **above_line(d, {"before 2002": (f, "2002-04")}, line=False)}
        q["against the mean of 2003-2017"] = {z: float(d[u[0] : u[1]].mean()) for z, u in LATE.items()}
        y = d.groupby(d.index.str[:4]).mean()

        q["follows"] = float(np.corrcoef(three_month_swings(C), three_month_swings(X[n]))[0, 1])
        q["yearly"] = {i: round(float(v), 2) for i, v in y.items()}
        q["trend_2003_2018"] = float(120 * np.polyfit(np.arange(192), d["2003-01":"2018-12"].values, 1)[0])
        R["runs"][n] = q

    for n, q in R["runs"].items():
        y = pd.Series({int(k_): v for k_, v in (C - X[n]).groupby(C.index.str[:4]).mean().items()})
        q["yearly_trend_2003_2018"], q["yearly_trend_2001_2021"] = (
            list(trend(y.loc[2003:2018])),
            list(trend(y.loc[2001:2021])),
        )

    def reflected_light(path):
        data = xr.open_dataset(path)
        return pd.Series(data.rsut_global.values, data.month.values.astype(str))

    Z = -departures_from(global_mean(e.toa_sw_all_mon), "2003-01", "2017-12")
    R["GFDL-CM4"] = {}
    GF = {}
    for n, folder in (("free", "ceresmip-amip"), ("winds", "ceresmip-amip-nudge")):
        v = [
            Z - (-departures_from(reflected_light(f), "2003-01", "2017-12")).reindex(Z.index)
            for f in sorted((NEW_MODELS / folder).glob("GFDL-CM4__*__rsut.nc"))
        ]
        d = sum(v) / len(v)
        GF[n] = d
        R["GFDL-CM4"][n] = dict(
            runs=len(v),
            **above_line(d, LATE),
            **above_line(d, {"before 2002": ("2000-03", "2002-04")}, line=False),
            **{"against the mean of 2003-2017": {z: float(d[u[0] : u[1]].mean()) for z, u in LATE.items()}},
            yearly_trend_2003_2018=list(
                trend(d.groupby([int(i[:4]) for i in d.index]).mean().loc[2003:2018])
            ),
        )
    R["made by the winds"] = {
        "GFDL-CM4": above_line(GF["free"] - GF["winds"], LATE),
        "CESM3": above_line(X["winds"] - X["free"], LATE),
        "CESM3, MODIS aerosol": above_line(X["winds, MODIS aerosol"] - X["free, MODIS aerosol"], LATE),
    }
    store("models_to_2025/cesm3", R)


if __name__ == "__main__":
    main()
