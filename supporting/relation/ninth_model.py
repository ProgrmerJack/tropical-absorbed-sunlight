"""The relation against models from which it has not learned, for net radiation.

E3SMv2 was run ten times over each of four records of the sea temperature from 1979 to 2022, HadGEM3-GC31-LL once to 2020 (yearly
values, doi:10.5281/zenodo.19958908). The relation is given the ocean of each run. The yardstick is every teacher in turn as the
unknown model (Supplementary Note 5).

Reads   data/raw/feedback_runs_2026, data/extract/amip_piforcing/maps, ocean as analysis/02, CERES EBAF
Writes  results/supporting/relation/ninth_model.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json

import numpy as np
import pandas as pd
import xarray as xr

from sunlight.models import (
    teachers_global,
)
from sunlight.months import BASE, TEACHING, departures, shifted, yearly
from sunlight.ocean import predictors
from sunlight.paths import RAW, REDUCED, store
from sunlight.relation import learn, predict
from sunlight.statistics import correlation


def main():
    w = np.cos(np.deg2rad(np.arange(-87.5, 90, 5)))

    def global_mean(x):
        return x.mean(2) @ w / w.sum()

    L, C = {}, []
    for f in sorted((REDUCED / "amip_piforcing/maps/rlut").glob("*.npz")):
        z = np.load(f)
        L.setdefault(f.stem.split("__")[0], {})[f.stem.split("__")[1]] = pd.Series(
            global_mean(z["rlut"]), z["months"].astype(str)
        )
        r = np.load(f.parent.parent / f.name)
        q = pd.Series(
            json.loads((REDUCED / "amip_piforcing/series.json").read_text())[f.stem.split("__")[0]][
                f.stem.split("__")[1]
            ]
        ).sort_index()
        C.append(float(np.abs(global_mean(r["reflected"]) - q.reindex(r["months"].astype(str)).values).max()))
    S = pd.DataFrame(dict(teachers_global()))
    H = pd.DataFrame(
        {
            m: departures(pd.DataFrame(q).sort_index().mean(axis=1), TEACHING)["1870-01":"2014-12"]
            for m, q in L.items()
        }
    )[list(S)]
    N = S - H
    x, xh = (predictors(weigh_by_sunlight=i)[:"2014-12"] for i in (True, False))
    Z = xr.open_dataset(RAW / "feedback_runs_2026/RTl_tas2Rg_amip_trend_random_CFMIP.nc")
    R = {}
    b, a, c = learn(x, S.mean(axis=1))
    bh, ah, ch = learn(xh, H.mean(axis=1))
    net = c - ch
    m_ = yearly(N.mean(axis=1))
    R["left_out_years"] = dict(
        sunlight=correlation(yearly(S.mean(axis=1)), yearly(c)),
        heat=correlation(yearly(H.mean(axis=1)), yearly(ch)),
        net=correlation(m_, yearly(net)),
    )
    R["own_fields_against_theirs"] = {
        str(m): correlation(yearly(N[str(m)]).values, Z.R_true.sel(model=m).isel(member=0).values)
        for m in Z.model.values
        if str(m) in N
    }
    G = {}  # yardstick: every teacher as the stranger, relation learned from the other seven, years left out
    for m in S:
        o = [k for k in S if k != m]
        e = N[m] - (
            learn(x, S[o].mean(axis=1), penalties=[a])[2] - learn(xh, H[o].mean(axis=1), penalties=[ah])[2]
        )
        G[m] = [
            float(
                departures(
                    e[shifted(BASE[0], -h) : shifted("2022-12", -h)],
                    (shifted(BASE[0], -h), shifted(BASE[1], -h)),
                )[shifted("2019-01", -h) :].mean()
            )
            for h in range(2003 - 1870, 2022 - 2014 - 1, -1)
        ]
    g = np.ravel(list(G.values()))
    R["yardstick"] = dict(
        cases=len(g),
        range_90=[float(np.percentile(g, 5)), float(np.percentile(g, 95))],
        rms=float(np.sqrt((g**2).mean())),
        by_model={m: float(np.sqrt(np.mean(np.square(v)))) for m, v in G.items()},
    )

    def by_relation(which, ice, taught):
        q = [
            predict(predictors(which, ice=ice, taught=taught, weigh_by_sunlight=i), v)["1979-01":]
            for i, v in ((True, b), (False, bh))
        ]
        return pd.DataFrame({"net": q[0] - q[1], "sunlight": q[0]})

    def from_base(q):
        return q - q.loc["2003":"2018"].mean()

    E3 = xr.open_dataset(RAW / "feedback_runs_2026/RTl_tas2Rg_amip_trend_random_E3SMv2.nc")
    O = {
        "PCMDI": ("pcmdi", None, "pcmdi"),
        "HadISST-1.1": ("had", None, "had"),
        "NOAA-OISST-v2.1": ("oisst", None, "pcmdi"),
        "NOAA_ERSST_V5": ("ersst", None, "pcmdi"),
    }
    R["stranger"] = {}
    for k, v in O.items():
        q = E3.R_true.sel(model=k)
        t = pd.Series(q.mean("member").values, q.year.values.astype(str))
        u = by_relation(*v)
        u = u.groupby(u.index.str[:4]).mean().reindex(t.index)
        T_, U = from_base(t), u - u.loc["2003":"2018"].mean()
        f = np.polyfit(U.net, T_, 1)
        one = (q.sel(year=slice(2019, 2022)).mean("year") - q.sel(year=slice(2003, 2018)).mean("year")).values

        def detrended(y):
            return y - np.polyval(np.polyfit(np.arange(len(y)), y.values, 1), np.arange(len(y)))

        R["stranger"][k] = dict(
            model=float(T_["2019":].mean()),
            noise_90=float(1.645 * one.std(ddof=1) / np.sqrt(len(one))),
            relation=float(U.net["2019":].mean()),
            relation_sunlight=float(U.sunlight["2019":].mean()),
            model_minus_relation=float((T_ - U.net)["2019":].mean()),
            by_year={y: [float(T_[y]), float(U.net[y])] for y in ("2019", "2020", "2021", "2022")},
            correlation_1979_2022=correlation(T_, U.net),
            without_trends=correlation(detrended(T_), detrended(U.net)),
            correlation_2003_2022=correlation(T_["2003":], U.net["2003":]),
            strength=float(f[0]),
        )
    q = xr.open_dataset(RAW / "feedback_runs_2026/RTl_tas2Rg_amip_trend_random_HadGEM3.nc").R_true.squeeze()
    t = from_base(pd.Series(q.values, q.year.values.astype(str))["1979":])
    u = by_relation("pcmdi", None, "pcmdi").net
    u = from_base(u.groupby(u.index.str[:4]).mean()).reindex(t.index)
    R["hadgem_to_2020"] = dict(
        model=float(t["2019":].mean()),
        relation=float(u["2019":].mean()),
        correlation_1979_2020=correlation(t, u),
    )
    q = xr.open_dataset(RAW / "feedback_runs_2026/RTl_tas2Rg_amip_trend_random_reconstructions.nc").R
    u = by_relation("oisst", "nsidc", "pcmdi")
    u = u[:"2025-12"].groupby(u[:"2025-12"].index.str[:4]).mean()
    u = u - u.loc["2003":"2018"].mean()
    t = pd.DataFrame(
        {
            str(k): from_base(pd.Series(q.sel(data=k).values, q.year.values.astype(str))["1979":])
            for k in q["data"].values
        }
    )
    R["network"] = dict(
        relation={"2019-2022": float(u.net["2019":"2022"].mean()), "2019-2025": float(u.net["2019":].mean())},
        network={
            k: {
                "2019-2022": float(t[k]["2019":"2022"].mean()),
                "2019-2025": float(t[k]["2019":].mean()),
                "correlation_since_2003": correlation(
                    t[k]["2003":"2025"].dropna(), u.net.reindex(t[k]["2003":"2025"].dropna().index)
                ),
                "last_year": str(t[k].dropna().index[-1]),
            }
            for k in t
        },
    )
    store("relation/ninth_model", R)


if __name__ == "__main__":
    main()
