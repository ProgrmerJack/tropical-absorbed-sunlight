"""More comparisons of the new models with the satellites.

  aerosol   GFDL-CM4 with and without changing aerosol, by latitude (Extended Data Fig. 2b) -> ../emissions/cleaner_air_by_latitude
  belts     is the agreement of 2003-2018 a balance of regional errors? by latitude, with and without clouds -> belts
  free      models with an ocean of their own, 2003-2018 and other periods -> free_running

Methods "Models given the observed ocean"; Supplementary Notes 1 to 3.
Reads   data/extract/cmip7_toa, CERES EBAF
Writes  results/supporting/models_and_satellites/*.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import collections

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

from sunlight.paths import CERES, NEW_MODELS, store
from sunlight.statistics import trend
from sunlight.yearly import BELTS, absorbed_years, annual, belt_of_model, model_years, satellite_years

CALIBRATION = 0.10  # allowance for the calibration of the satellites, W m-2 per decade (90 %)


def detrended_r(a, b):
    """Correlation of two yearly series without their trends."""
    x = a.index.values.astype(float)

    def detrended(s):
        return s.values - np.polyval(np.polyfit(x, s.values, 1), x)

    return float(np.corrcoef(detrended(a), detrended(b))[0, 1])


def aerosol(y0=2001, y1=2021):
    """GFDL-CM4 with the observed ocean, five runs with all changes and five without changing aerosol: the
    footprint of cleaner air.
    """
    R = {}
    for b in BELTS:
        A, B = (
            model_years(x, first=y0, last=y1, belt=BELTS[b]) for x in ("ceresmip-amip", "ceresmip-amip-noaer")
        )
        T = trend(satellite_years(y0, y1, BELTS[b]).absorbed)
        a, n = (np.array([trend(d.absorbed)[0] for d in x.values()]) for x in (A, B))
        s = float(
            stats.t.ppf(0.95, len(a) + len(n) - 2) * np.sqrt(a.var(ddof=1) / len(a) + n.var(ddof=1) / len(n))
        )
        R[b] = dict(
            satellites=T,
            all_changes=float(a.mean()),
            without_aerosol_change=float(n.mean()),
            aerosol=[float(a.mean() - n.mean()), s],
            runs=[len(a), len(n)],
        )
    store("emissions/cleaner_air_by_latitude", R)


def free_running():
    """Trend of absorbed sunlight in free-running models with the real emissions.

    Models count equally; natural variability enters once, through the spread of each model's own runs. Three
    periods.
    """
    R = {}
    for y0, y1 in ((2001, 2021), (2003, 2018), (2003, 2021)):
        for band in BELTS:
            T = trend(satellite_years(y0, y1, BELTS[band]).absorbed)
            F, A = collections.defaultdict(list), collections.defaultdict(list)
            for e in ("historical", "esm-hist"):
                for (m, r), d in absorbed_years(e, y0, y1, BELTS[band]).items():
                    F[m].append(trend(d)[0])
            for e in ("amip", "ceresmip-amip"):
                for (m, r), d in absorbed_years(e, y0, y1, BELTS[band]).items():
                    A[m].append(trend(d)[0])
            f = {m: float(np.mean(v)) for m, v in F.items()}
            a = {m: float(np.mean(v)) for m, v in A.items()}
            both = sorted(set(f) & set(a))

            def half_width(v):
                return float(stats.t.ppf(0.95, len(v) - 1) * np.std(v, ddof=1) / np.sqrt(len(v)))

            R[f"{y0}-{y1} {band}"] = dict(
                satellites=T,
                free={
                    m: dict(
                        mean=f[m],
                        runs=len(F[m]),
                        sd=float(np.std(F[m], ddof=1)) if len(F[m]) > 1 else None,
                        reach=float(np.mean(np.array(F[m]) >= T[0])),
                    )
                    for m in f
                },
                mean_free=float(np.mean(list(f.values()))),
                sd_free=float(np.std(list(f.values()), ddof=1)),
                hw_free=half_width(list(f.values())),
                share_of_runs_reaching=float(np.mean([np.mean(np.array(v) >= T[0]) for v in F.values()])),
                models_reaching=[m for m in f if f[m] >= T[0]],
                observed_ocean=a,
                mean_observed_ocean=float(np.mean(list(a.values()))),
                hw_observed_ocean=half_width(list(a.values())),
                same_models=both,
                same_free=float(np.mean([f[m] for m in both])),
                same_observed_ocean=float(np.mean([a[m] for m in both])),
                difference_same=[
                    float(np.mean([a[m] - f[m] for m in both])),
                    half_width([a[m] - f[m] for m in both]),
                ],
            )
    store("models_and_satellites/free_running", R)


def belts(a=2003, b=2018):
    """Is the agreement of 2003-2018 a balance of regional errors?

    Absorbed sunlight by latitude band: all-sky, cloud-free, cloud effect.
    """
    L = {
        **BELTS,
        "90-60S": (-90, -60),
        "60-90N": (60, 90),
        **{f"{i}": (i, i + 10) for i in range(-90, 90, 10)},
    }
    e = xr.open_dataset(CERES)
    lat = e.lat.values
    ix = [str(t)[:7] for t in e.time.values]
    Z = {
        v: e[v].mean("lon").values.astype(float) for v in ("solar_mon", "toa_sw_all_mon", "toa_sw_clr_t_mon")
    }
    G = collections.defaultdict(list)
    R, P = {}, {}
    for x in ("amip", "ceresmip-amip"):
        for p in sorted((NEW_MODELS / x).glob("*__rsut.nc")):
            m, r, _ = p.stem.split("__")
            G[m].append(
                {
                    v: xr.open_dataset(q).load()
                    for v, q in (
                        ("rsdt", NEW_MODELS / x / f"{m}__rsdt.nc"),
                        ("rsut", p),
                        ("rsutcs", p.with_name(f"{m}__{r}__rsutcs.nc")),
                    )
                    if q.exists()
                }
            )

    def parts(s, u, c):
        return {"all": s - u, **({"clear": s - c, "cloud": c - u} if c is not None else {})}

    for n, lim in L.items():
        k = (lat > lim[0]) & (lat < lim[1])
        w = np.cos(np.deg2rad(lat))[k]

        def annual_mean(v):
            return annual(pd.Series((Z[v][:, k] * w).sum(1) / w.sum(), ix), a, b)

        O = parts(annual_mean("solar_mon"), annual_mean("toa_sw_all_mon"), annual_mean("toa_sw_clr_t_mon"))
        R[n] = {}
        M = {
            m: [
                parts(
                    *(
                        annual(belt_of_model(d[v], v, lim), a, b) if v in d else None
                        for v in ("rsdt", "rsut", "rsutcs")
                    )
                )
                for d in g
            ]
            for m, g in G.items()
        }
        for q in ("all", "clear", "cloud"):
            Q = {m: [d[q] for d in g if q in d] for m, g in M.items()}
            Q = {m: g for m, g in Q.items() if g}
            E = {m: sum(g) / len(g) for m, g in Q.items()}
            mean = sum(E.values()) / len(E)
            D = O[q] - mean
            D = D - D.mean()
            T = {m: trend(s)[0] for m, s in E.items()}
            v = np.array(list(T.values()))
            W = [
                (trend(s)[0] - T[m]) * np.sqrt(len(g) / (len(g) - 1))
                for m, g in Q.items()
                if len(g) > 2
                for s in g
            ]
            own = sum(1 / len(g) for g in Q.values()) / len(Q) ** 2
            sd = float(np.sqrt(np.mean(np.square(W))))
            R[n][q] = dict(
                satellites=trend(O[q]),
                models=float(v.mean()),
                difference=trend(D),
                weather_half_width=float(1.645 * sd * np.sqrt(1 + own)),
                between_models=float(stats.t.ppf(0.95, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))),
                correlation=float(np.corrcoef(O[q], mean)[0, 1]),
                correlation_detrended=detrended_r(O[q], mean),
                scatter=float(D.std(ddof=1)),
                per_model=T,
                runs=sum(map(len, Q.values())),
            )
            if q == "all":  # benchmark: each run taken as the truth, against the mean of the other models
                rest = {m: sum(E[i] for i in E if i != m) / (len(E) - 1) for m in E}
                V = np.array(
                    [
                        (np.corrcoef(s, rest[m])[0, 1], detrended_r(s, rest[m]), 1 / len(g))
                        for m, g in Q.items()
                        for s in g
                    ]
                )
                h = V[:, 2] / V[:, 2].sum()
                x = R[n][q]
                x["run_as_truth"] = dict(
                    correlation=float(h @ V[:, 0]),
                    detrended=float(h @ V[:, 1]),
                    lowest=float(V[:, 0].min()),
                    share_below_satellites=float(h @ (V[:, 0] < x["correlation"])),
                    share_below_satellites_detrended=float(h @ (V[:, 1] < x["correlation_detrended"])),
                )
                P[n] = (
                    x["satellites"][0],
                    x["models"],
                    {m: [trend(s)[0] for s in g] for m, g in Q.items()},
                    T,
                )
    five = ("90-60S", "60-30S", "30S-30N", "30-60N", "60-90N")
    f = {n: (np.sin(np.deg2rad(L[n][1])) - np.sin(np.deg2rad(L[n][0]))) / 2 for n in L}
    c = {n: float(f[n] * R[n]["all"]["difference"][0]) for n in five}
    ten = [str(i) for i in range(-60, 60, 10)]
    w = np.array([f[n] for n in ten])

    def map_correlation(x, y):
        return float(np.cov(x, y, aweights=w)[0, 1] / np.sqrt(np.cov(x, aweights=w) * np.cov(y, aweights=w)))

    K = [
        (
            map_correlation(
                [P[n][2][m][i] for n in ten], [np.mean([P[n][3][j] for j in G if j != m]) for n in ten]
            ),
            1 / len(G[m]),
        )
        for m in G
        for i in range(len(G[m]))
    ]
    R["balance"] = dict(
        contribution_to_globe=c,
        net=sum(c.values()),
        gross=sum(map(abs, c.values())),
        gross_expected_from_weather=float(
            sum(f[n] * 0.7979 * R[n]["all"]["weather_half_width"] / 1.645 for n in five)
        ),
        ten_degrees=dict(
            contribution_to_globe={
                i: float(f[i] * R[i]["all"]["difference"][0]) for i in map(str, range(-90, 90, 10))
            },
            gross=float(sum(abs(f[i] * R[i]["all"]["difference"][0]) for i in map(str, range(-90, 90, 10)))),
            gross_expected_from_weather=float(
                sum(
                    f[i] * 0.7979 * R[i]["all"]["weather_half_width"] / 1.645
                    for i in map(str, range(-90, 90, 10))
                )
            ),
        ),
    )
    R["profile_60S_60N"] = dict(
        correlation=map_correlation([P[n][0] for n in ten], [P[n][1] for n in ten]),
        run_as_truth=float(np.average([k[0] for k in K], weights=[k[1] for k in K])),
        share_below_satellites=float(
            np.average(
                [k[0] < map_correlation([P[n][0] for n in ten], [P[n][1] for n in ten]) for k in K],
                weights=[k[1] for k in K],
            )
        ),
    )
    store("models_and_satellites/belts", R)


STAGES = {
    "aerosol": aerosol,
    "belts": belts,
    "free": free_running,
}

if __name__ == "__main__":
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
