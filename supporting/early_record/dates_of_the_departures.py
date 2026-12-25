"""When do satellites and models part, and is each departure a jump or a slow slide? (Extended Data Fig. 7a; Supplementary Note 27)

SeaWiFS minus the eight models over the ocean 1998-2007, and CERES minus the models for the globe until 2018 and from 2003.

Reads   data/extract/{seawifs_par,amip_rsut_1deg,cmip7_toa}, results/supporting/early_record/seawifs.json, CERES EBAF
Writes  results/supporting/early_record/dates_of_the_departures.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import collections

import numpy as np
import pandas as pd
import xarray as xr

from sunlight.cameras import read
from sunlight.dates import best_jump
from sunlight.models import NEW_MODELS
from sunlight.months import departures
from sunlight.paths import CERES, REDUCED, store, supporting
from sunlight.yearly import belt_of_model


def monthly_departure(s, a="2003-01", b="2018-12"):
    """Departures from the calendar means of 2003-2018."""
    k = s[(s.index >= a) & (s.index <= b)]
    c = k.groupby(k.index.str[5:]).mean()
    return pd.Series(s.values - c.reindex(s.index.str[5:]).values, s.index)


def main():
    rng = np.random.default_rng(1592)
    R = {}
    t, P, N = read("seawifs_par")
    k = np.array(["1998-01" <= str(m) <= "2007-12" for m in t])
    t, P, N = t[k], P[k], N[k]
    ix = [str(m) for m in t]
    mo = t.month.values
    lat = np.arange(-89.5, 90)
    b = supporting("early_record/seawifs")["primary: EBAF, ocean 60S-60N"]["slope"]
    ok = (N >= 130) & np.isfinite(P)
    W = np.stack(
        [
            np.cos(np.deg2rad(lat))[:, None] * np.ones(360) * (np.abs(lat) < 60)[:, None] * ok[mo == m].all(0)
            for m in range(1, 13)
        ]
    )[mo - 1]

    def mean_over_cells(X):
        return pd.Series(np.nansum(np.where(W > 0, X, 0) * W, (1, 2)) / W.sum((1, 2)), ix)

    def departures_to_2006(series):
        return departures(series, ("2003-01", "2006-12"))

    A = collections.defaultdict(list)
    for f in sorted((REDUCED / "amip_rsut_1deg").glob("*.nc")):
        d = xr.open_dataset(f)
        A[d.attrs["model"]].append(departures_to_2006(mean_over_cells(d.rsut.sel(month=ix).values)))
    S = {
        "SeaWiFS minus models, ocean, 1998-2007": b * departures_to_2006(mean_over_cells(P))
        - sum(sum(v) / len(v) for v in A.values()) / len(A)
    }
    e = xr.open_dataset(CERES)
    w = np.cos(np.deg2rad(e.lat.values))
    o = pd.Series(
        (e.toa_sw_all_mon.mean("lon").values.astype(float) * w).sum(1) / w.sum(),
        [str(x)[:7] for x in e.time.values],
    )
    M = collections.defaultdict(list)
    for q in ("amip", "ceresmip-amip"):
        for f in sorted((NEW_MODELS / q).glob("*__rsut.nc")):
            M[f.stem.split("__")[0]].append(
                monthly_departure(belt_of_model(xr.open_dataset(f), "rsut", (-90, 90)))
            )
    D = (monthly_departure(o) - sum(sum(v) / len(v) for v in M.values()) / len(M)).dropna()
    S["CERES minus models, globe, 2000-2018"] = D[D.index <= "2018-12"]
    S["CERES minus models, globe, 2003-2021"] = D[D.index >= "2003-01"]
    for n, y in S.items():
        r = best_jump(y.values, rng)
        i = y.index
        r.update(
            first_month_after=i[r["index"]],
            range=[i[min(j, len(i) - 1)] for j in r["date_range"]],
            months=len(y),
            series={i: float(v) for i, v in y.items()},
            before=float(y.values[: r["index"]].mean()),
            after=float(y.values[r["index"] :].mean()),
        )
        R[n] = r
        y.groupby([y.index.str[:4], (y.index.str[5:].astype(int) - 1) // 6]).mean()
    store("early_record/dates_of_the_departures", R)


if __name__ == "__main__":
    main()
