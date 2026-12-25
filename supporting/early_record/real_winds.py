"""Did the real winds make the planet brighter before 2002? Chemistry-climate models tied to the analysed winds, and the same free.

CCMI-1 experiments refC1SD and refC1, March 2000 to April 2002 less 2003-2009 (Extended Data Fig. 7c; Supplementary Note 29).

Reads   data/raw/ccmi1_rsut (download/chemistry_climate_models.py), CERES EBAF
Writes  results/supporting/early_record/real_winds.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import collections

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

from sunlight.months import departures
from sunlight.paths import CERES, RAW, store
from sunlight.statistics import correlation, three_month_swings

FOLDER = RAW / "ccmi1_rsut"
MODELS = (
    "CMAM",
    "CHASER-MIROC-ESM",
    "EMAC-L47MA",
    "EMAC-L90MA",
    "MRI-ESM1r1",
    "CCSRNIES-MIROC3.2",
    "GRIMs-CCM",
    "UMUKCA-UCAM",
)
EARLY, REF = ("2000-03", "2002-04"), ("2003-01", "2009-12")
CENTRE = {"EMAC-L47MA": "EMAC", "EMAC-L90MA": "EMAC"}


def sunlight():
    """Incoming sunlight of CERES by month and latitude; before March 2000 its mean over 2000-2010."""
    e = xr.open_dataset(CERES)
    S = {str(t)[:7]: z for t, z in zip(e.time.values, e.solar_mon.mean("lon").values.astype(float))}
    c = {m: np.mean([S[f"{y}-{m:02d}"] for y in range(2001, 2011)], 0) for m in range(1, 13)}
    return lambda y, m, lat: np.interp(lat, e.lat.values, S.get(f"{y}-{m:02d}", c[m]))


SUN = sunlight()


def ceres_cycle():
    """Seasonal cycle of the zonal means of CERES, 2003-2009, on 1 degree rows."""
    e = xr.open_dataset(CERES)
    z = e.toa_sw_all_mon.mean("lon").values.astype(float)
    t = [str(q)[:7] for q in e.time.values]
    return e.lat.values, np.stack(
        [
            np.mean([z[i] for i, q in enumerate(t) if q[5:] == f"{m:02d}" and "2003" <= q[:4] <= "2009"], 0)
            for m in range(1, 13)
        ]
    )


CYCLE = ceres_cycle()


def zonal(files):
    """Months, latitudes, zonal means of reflected sunlight of one run, and what had to be repaired.

    Files with negative values hold reflected minus incoming sunlight (EMAC r1i1p2): the incoming part is
    added. Files whose seasonal cycle fits CERES better upside down have their latitudes reversed (EMAC
    refC1SD r1i1p1; their maps then follow the real weather).
    """
    t, Z = [], []
    for f in files:
        d = xr.open_dataset(f, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))
        x = d["rsut"]
        la = next(c for c in ("lat", "latitude") if c in d.variables)
        y = d[la].values.astype(float)
        z = x.values.astype(float)
        z = np.where(np.abs(z) < 2000, z, np.nan)
        z = (
            z.mean(tuple(i for i, n in enumerate(x.dims) if n not in ("time", d[la].dims[0])))
            if z.ndim > 2
            else z
        )
        z = z if np.nanmean(z) > 0 else z + np.stack([SUN(q.year, q.month, y) for q in d.time.values])
        t += [f"{q.year}-{q.month:02d}" for q in d.time.values]
        Z.append(z)
    o = np.argsort(t)
    t = [t[i] for i in o]
    Z = np.concatenate(Z)[o]
    k = [i for i, q in enumerate(t) if "2003" <= q[:4] <= "2009"]
    own = np.stack([np.mean([Z[i] for i in k if t[i][5:] == f"{m:02d}"], 0) for m in range(1, 13)])
    ref = np.stack([np.interp(y, *(CYCLE[0], c)) for c in CYCLE[1]])
    fit = [float(np.corrcoef(own.ravel(), ref[:, ::q].ravel())[0, 1]) for q in (1, -1)]
    if fit[1] > fit[0]:
        Z = Z[:, ::-1]
    return t, y, Z, dict(upside_down=bool(fit[1] > fit[0]), fit_to_the_cycle=max(fit))


def series(run, lim):
    """Monthly mean of reflected sunlight between two latitudes."""
    t, y, Z, _ = run
    e = np.r_[np.sign(y[0]) * 90, (y[1:] + y[:-1]) / 2, np.sign(y[-1]) * 90]
    w = np.abs(np.diff(np.sin(np.deg2rad(np.clip(e, *lim)))))
    return pd.Series((Z * w).sum(1) / w.sum(), t)


def follows(a, b):
    """Correlation of three-month means, 2003-2009, trend removed."""

    return correlation(*(three_month_swings(departures(series, REF), REF) for series in (a, b)))


def main():
    e = xr.open_dataset(CERES)
    R = {}

    def early(s, a=EARLY):
        return float(departures(s, REF)[a[0] : a[1]].mean())

    X, note = {}, {}
    for m in MODELS:
        for x in ("refC1SD", "refC1"):
            A = collections.defaultdict(list)
            for f in sorted(FOLDER.glob(f"{m}__{x}__*.nc")):
                A[f.name.split("__")[2]].append(f)
            for v, f in A.items():
                q = zonal(f)
                g = float(series(q, (-90, 90))["2003-01":"2009-12"].mean())
                note[f"{m} {x} {v}"] = dict(global_mean=g, used=75 < g < 125, **q[3])
                if 75 < g < 125 and set(pd.period_range(EARLY[0], REF[1], freq="M").astype(str)) <= set(q[0]):
                    X.setdefault(m, {}).setdefault(x, {})[v] = q
    for band, lim in (
        ("globe", (-90, 90)),
        ("60S-60N", (-60, 60)),
        ("30S-30N", (-30, 30)),
        ("60-30S", (-60, -30)),
        ("30-60N", (30, 60)),
    ):
        y = e.lat.values
        k = (y > lim[0]) & (y < lim[1])
        w = np.cos(np.deg2rad(y[k]))
        C = pd.Series(
            (e.toa_sw_all_mon.mean("lon").values[:, k].astype(float) * w).sum(1) / w.sum(),
            [str(t)[:7] for t in e.time.values],
        )
        T = {}
        for m in MODELS:
            T[m] = {}
            for x in ("refC1SD", "refC1"):
                q = {v: series(z, lim) for v, z in X.get(m, {}).get(x, {}).items()}
                if q:
                    T[m][x] = dict(
                        runs=sorted(q),
                        mean=float(np.mean([z[REF[0] : REF[1]].mean() for z in q.values()])),
                        change=float(np.mean([early(z) for z in q.values()])),
                        changes=[early(z) for z in q.values()],
                        from_1998=float(np.mean([early(z, ("1998-01", EARLY[1])) for z in q.values()])),
                        follows=float(np.mean([follows(z, C) for z in q.values()])),
                    )
        S = {}
        for x in ("refC1SD", "refC1"):
            for lab, use in (
                ("all", [m for m in MODELS if x in T[m]]),
                ("following", [m for m in MODELS if x in T[m] and T[m][x]["follows"] >= 0.3]),
            ):
                by = collections.defaultdict(list)
                [by[CENTRE.get(m, m)].append(T[m][x]["change"]) for m in use]
                v = np.array([np.mean(c) for c in by.values()])
                h = (
                    float(stats.t.ppf(0.95, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
                    if len(v) > 1
                    else None
                )
                S[f"{x}, {lab}"] = dict(
                    centres=len(v), mean=float(v.mean()) if len(v) else None, half_width=h, models=use
                )
        c = early(C)
        R[band] = dict(ceres=c, models=T, summary=S)
        R["files"] = note
    store("early_record/real_winds", R)


if __name__ == "__main__":
    main()
