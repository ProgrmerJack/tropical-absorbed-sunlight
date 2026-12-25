"""Do runs that are drawn to the observed atmosphere contain the two departures of the satellites from the models?

  compare   satellites minus runs before May 2002, in September 2019 to May 2020 and after it, against three base lines: the
            eight models given only the ocean, seven reanalyses and replays, and two models with observed winds
            -> runs_drawn_to_the_atmosphere
  belts     trends of 2003 to August 2018 by latitude, and maps of the peak -> belts_of_drawn_runs

Supplementary Note 30. All numbers are reflected sunlight, satellites minus run.
Reads   data/extract/{ufs_replay,m2_rad,jra3q_rad,cmip7_toa}, data/extract/{merra2_gmi,era5_recent,real_weather_boxes}.nc,
        data/raw/{era5_toa_sw_gdex,ncep_r2,jra55_uswrf}, results/series/cesm3_poster_curves.json, CERES EBAF
Writes  results/supporting/departures/*.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import xarray as xr

from sunlight.drawn import (
    AFTER,
    BOTH,
    EARLY,
    FAMILY,
    PEAK,
    SEASONS,
    against_seasons,
    drawn_runs,
    ocean_only,
    satellites,
)
from sunlight.months import TO_2017, decimal_year, departures
from sunlight.paths import REDUCED, store
from sunlight.statistics import three_month_swings, trend, window_excess


def measure(d):
    """What is left in a series satellites minus model (reflected sunlight, monthly departures) in the
    windows, with the three base lines.
    """
    d = d.dropna()
    R = {}
    last = d.index[-1]
    w = {k: v for k, v in dict(peak=PEAK, after=AFTER, all=BOTH).items() if v[1] <= last}
    if last >= "2020-05":
        R["above the line"] = {k: list(v) for k, v in window_excess(d, w, base=TO_2017).items()}
        R["against the mean"] = {k: list(v) for k, v in window_excess(d, w, line=False, base=TO_2017).items()}
        R["against the three seasons before"] = {"peak": against_seasons(d, PEAK, SEASONS)}
    if d.index[0] <= "2001-01":
        u = (max(EARLY[0], d.index[0]), EARLY[1])
        R.setdefault("against the mean", {})["early"] = list(
            window_excess(d, {"e": u}, line=False, base=TO_2017)["e"]
        )
        R.setdefault("above the line", {})["early"] = list(window_excess(d, {"e": u}, base=TO_2017)["e"])
        R["against the three years after"] = {"early": against_seasons(d, u, [("2002-06", "2005-05")])}
    b = d["2003-01":"2018-12"]
    R["trend of the difference 2003-2018, per decade"] = float(
        120 * np.polyfit(np.arange(len(b)), b.values, 1)[0]
    )
    return R


def mean_above_line(d, w, line=True):
    """Mean of a window above the line (or the mean) of 2003-2017."""
    d = d.dropna()

    b = d["2003-01":"2017-12"]
    m = b.groupby(b.index.str[5:]).mean()
    d = pd.Series(d.values - m.reindex(d.index.str[5:]).values, d.index)
    b = d["2003-01":"2017-12"]
    e = d - np.polyval(np.polyfit(decimal_year(b.index), b.values, 1), decimal_year(d.index)) if line else d
    return float(e[w[0] : w[1]].mean())


def follows(a, b):
    """Correlation of three-month means without trend, 2003-2017."""

    return float(np.corrcoef(three_month_swings(a), three_month_swings(b))[0, 1])


def compare():
    """Satellites minus every run, family of runs and mean of the families."""
    r, s, h = satellites()
    C = departures(r, TO_2017)
    A = ocean_only()
    R = {
        "eight models, ocean only": dict(
            measure(C - sum(A.values()) / len(A)), follows=follows(C, sum(A.values()) / len(A))
        )
    }
    M = drawn_runs()
    X = {n: departures(x["2000-03":], TO_2017) for n, x in M.items()}
    V = {}
    for n, x in X.items():
        R[n] = dict(measure((C - x).dropna()), follows=follows(C, x))
        if n in FAMILY:
            V.setdefault(FAMILY[n], []).append(x["2000-03":"2021-12"])
    V = {k: sum(v) / len(v) for k, v in V.items()}
    Y = sum(V.values()) / len(V)
    R[f"all with the real weather, {len(V)} model families"] = dict(
        measure((C - Y).dropna()), follows=follows(C, Y)
    )
    R["families, peak left"] = {
        "above the line": {k: -mean_above_line(C - v, PEAK) for k, v in V.items()},
        "against the mean": {k: -mean_above_line(C - v, PEAK, False) for k, v in V.items()},
        "against the three seasons before": {
            k: -against_seasons((C - v).dropna(), PEAK, SEASONS)[0] for k, v in V.items()
        },
    }
    R["families, after left"] = {
        "above the line": {k: -mean_above_line(C - v, AFTER) for k, v in V.items()},
        "against the mean": {k: -mean_above_line(C - v, AFTER, False) for k, v in V.items()},
    }

    AM = sum(A.values()) / len(A)

    def years(x):
        """Yearly means of absorbed sunlight, satellites minus model, above the line through the months of
        2003-2017.
        """
        e = -(C - x).dropna()
        b = e["2003-01":"2017-12"]
        e = e - np.polyval(np.polyfit(decimal_year(b.index), b.values, 1), decimal_year(e.index))
        g = e.groupby(e.index.str[:4])
        return g.mean()[g.count() >= 10]

    L = {}
    for n, x in X.items():
        if n in FAMILY:
            L.setdefault(FAMILY[n], []).append(years(x))
    L = pd.DataFrame({k: pd.concat(v, axis=1).mean(axis=1) for k, v in L.items()})
    Q = pd.DataFrame(
        {"ocean only": years(AM), "real weather": L.mean(axis=1), "families": L.notna().sum(axis=1)}
    )
    R["yearly, above the line"] = {k: {y: float(v) for y, v in Q[k].dropna().items()} for k in Q}
    R["yearly, by family"] = {k: {y: float(v) for y, v in L[k].dropna().items()} for k in L}
    R["yearly, scatter 2003-2017"] = Q.loc["2003":"2017"].std().to_dict()
    P = [(f"{2017 - k}-09", f"{2018 - k}-05") for k in range(6)]
    R["peak left, base the last n seasons before"] = {
        n: [
            -against_seasons(C - AM, PEAK, P[:n])[0],
            -against_seasons(C - Y, PEAK, P[:n])[0],
            against_seasons(C - Y, PEAK, P[:n])[1],
        ]
        for n in range(1, 7)
    }
    R["peak left, one family left out"] = {
        k: -against_seasons(C - sum(v for j, v in V.items() if j != k) / (len(V) - 1), PEAK, P[:3])[0]
        for k in V
    }
    u = (AM - Y).dropna()
    b = u["2003-01":"2017-12"]
    u = u - np.polyval(np.polyfit(decimal_year(b.index), b.values, 1), decimal_year(u.index))
    q = u["2003-01":"2018-12"].rolling(9).mean().dropna()
    top = float(u[PEAK[0] : PEAK[1]].mean())

    c3, y3 = three_month_swings(C), three_month_swings(Y)
    R["chance"] = dict(
        taken_away_in_the_peak=top,
        windows=len(q),
        as_large=int((q.abs() >= abs(top)).sum()),
        largest=float(q.abs().max()),
        sd=float(q.std()),
    )
    R["slope of the satellites on the runs, three-month means 2003-2017"] = float(c3 @ y3 / (y3 @ y3))
    w2 = [n for n in X if n.endswith("winds")]
    R["winds alone, peak left"] = float(np.mean([-R[n]["above the line"]["peak"][0] for n in w2]))
    late = {}
    for n, x in X.items():
        if n in FAMILY and x.index[-1] >= "2023-12":
            late.setdefault(FAMILY[n], []).append(x["2000-03":"2023-12"])
    late = {k: sum(v) / len(v) for k, v in late.items()}
    Z = sum(late.values()) / len(late)
    Q3 = {"2022-2023": ("2022-01", "2023-12"), "2020-2021": ("2020-01", "2021-12"), "peak": PEAK}
    R["to 2023"] = dict(
        families=sorted(late),
        **{k: [-v[0], v[1]] for k, v in window_excess((C - Z).dropna(), Q3, base=TO_2017).items()},
        by_family={k: -mean_above_line(C - v, Q3["2022-2023"]) for k, v in late.items()},
        change_of_the_satellites_above_their_own_line=-mean_above_line(C, Q3["2022-2023"]),
    )

    def complete_years(series):
        years = series.groupby(series.index.str[:4])
        means = years.mean()[years.count() == 12]
        return pd.Series(means.values, means.index.astype(int))

    a1, b1 = (
        trend(complete_years(-C).loc[2001:2021]),
        trend(complete_years(-(C - AM).dropna()).loc[2001:2021]),
    )
    R["2001-2021, eight models"] = dict(
        satellites=list(a1),
        satellites_minus_models=list(b1),
        share_of_the_models=[1 - b1[0] / a1[0], 1 - (b1[0] + b1[1]) / a1[0], 1 - (b1[0] - b1[1]) / a1[0]],
    )
    for n, q in R.items():
        if not isinstance(q, dict) or "follows" not in q:
            continue
    store("departures/runs_drawn_to_the_atmosphere", R)


MAPS = {
    "GFS": ["NOAA replay"],
    "IFS": ["ERA5"],
    "GEOS": ["MERRA-2"],
    "JMA": ["JRA-3Q", "JRA-55"],
    "NCEP 1990s": ["NCEP-DOE 2"],
}


def belts_and_maps():
    """Trends of 2003 to August 2018 by latitude, and how far the runs repeat the map of the peak that the
    ocean alone does not give.
    """
    d = xr.open_dataset(REDUCED / "real_weather_boxes.nc")
    M = list(d.month.values.astype(str))
    la = d.lat.values
    i0, i1 = M.index("2003-01"), M.index("2018-08") + 1
    w = np.sin(np.deg2rad(la + 2.5)) - np.sin(np.deg2rad(la - 2.5))
    B = {
        "90-60 S": (-90, -60),
        "60-30 S": (-60, -30),
        "30 S-30 N": (-30, 30),
        "30-60 N": (30, 60),
        "60-90 N": (60, 90),
        "globe": (-90, 90),
    }
    mon = np.array([int(i[5:]) for i in M[i0:i1]])

    def trend(v):
        z = -v[i0:i1].astype(float).mean(2)
        z = z - np.stack([z[mon == k].mean(0) for k in range(1, 13)])[mon - 1]
        b = np.polyfit(np.arange(i1 - i0) / 120, z, 1)[0]
        return {
            n: float((b * w)[(la > a) & (la < e)].sum() / w[(la > a) & (la < e)].sum())
            for n, (a, e) in B.items()
        }

    F = {k: [trend(d[m].values) for m in v] for k, v in MAPS.items()}
    F = {k: {n: float(np.mean([q[n] for q in v])) for n in B} for k, v in F.items()}
    R = {
        "satellites": trend(d["CERES"].values),
        "ocean only": trend(d["ocean only"].values),
        **F,
        "drawn to the atmosphere, mean": {n: float(np.mean([v[n] for v in F.values()])) for n in B},
    }

    def change(x, y0, a, e):
        return -(
            np.nanmean(x[M.index(f"{y0}-{a}") : M.index(f"{y0 + (e < a)}-{e}") + 1], 0)
            - np.mean(
                [
                    np.nanmean(x[M.index(f"{y}-{a}") : M.index(f"{y + (e < a)}-{e}") + 1], 0)
                    for y in (2015, 2016, 2017)
                ],
                0,
            )
        )

    W = (w[:, None] * np.ones(72)) / (w.sum() * 72)
    lo = d.lon.values
    ind = ((la > -30) & (la < 15))[:, None] & ((lo > 40) & (lo < 160))[None]

    def centred(a):
        return a - (a * W).sum()

    def mean_change(*k):
        return np.mean(
            [np.mean([change(d[m].values.astype(float), *k) for m in v], 0) for v in MAPS.values()], 0
        )

    for n, k in (
        ("September 2019 to May 2020", (2019, "09", "05")),
        ("September to November 2019", (2019, "09", "11")),
    ):  # absorbed sunlight against the same months of the three seasons before, beyond the ocean-only models
        o = change(d["ocean only"].values.astype(float), *k)
        E, G = change(d["CERES"].values.astype(float), *k) - o, mean_change(*k) - o
        cov = (centred(E) * centred(G) * W).sum()
        R[f"map, {n}"] = dict(
            correlation=float(cov / np.sqrt((centred(E) ** 2 * W).sum() * (centred(G) ** 2 * W).sum())),
            slope=float(cov / (centred(G) ** 2 * W).sum()),
            globe=dict(satellites=float((E * W).sum()), runs=float((G * W).sum())),
            indian_ocean_to_maritime_continent=dict(
                satellites=float((E * W)[ind].sum()), runs=float((G * W)[ind].sum())
            ),
        )
    store("departures/belts_of_drawn_runs", R)


STAGES = {"compare": compare, "belts": belts_and_maps}

if __name__ == "__main__":
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
