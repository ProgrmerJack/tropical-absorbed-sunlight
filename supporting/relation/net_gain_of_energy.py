"""Earth's net gain of energy: forcing, the ocean's contribution, and what is left; heat of the ocean.

The ocean's contribution is the relation for sunlight minus a second relation, learned in the same way from the outgoing heat of
the same runs. The neural network of Van Loon et al. 2026 (doi:10.5281/zenodo.19958908) gives a second estimate (Methods, "Net
gain of energy"; Extended Data Fig. 9).

Reads   data/extract/amip_piforcing/maps, data/raw/{igcc2025,feedback_runs_2026,ncei_ohc}, results/series/ocean_heat_iap.csv,
        CERES EBAF, ocean as analysis/02
Writes  results/supporting/relation/net_gain_of_energy.json
"""

import io
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import xarray as xr

from sunlight.models import (
    teachers_global,
)
from sunlight.months import BASE, TEACHING, departures, shifted, yearly
from sunlight.ocean import ocean_boxes, predictors
from sunlight.paths import CERES, RAW, REDUCED, SERIES, store
from sunlight.relation import learn, predict


def main():

    def from_base(q):
        return q - q.loc["2003":"2018"].mean()

    w = np.cos(np.deg2rad(np.arange(-87.5, 90, 5)))
    R = {}
    W = {
        "2019-2025": ("2019", "2025"),
        "2019-2021": ("2019", "2021"),
        "2022-2025": ("2022", "2025"),
        "2019-2024": ("2019", "2024"),
        "2001-2002": ("2001", "2002"),
        **{str(y): (str(y), str(y)) for y in range(2019, 2026)},
    }
    e = xr.open_dataset(CERES)
    a = np.cos(np.deg2rad(e.lat.values))
    N = yearly(
        pd.Series((e.toa_net_all_mon.mean("lon").values @ a) / a.sum(), [str(t)[:7] for t in e.time.values])[
            "2001-01":"2025-12"
        ]
    )
    z = zipfile.ZipFile(RAW / "igcc2025/data-IGCC-2025a.zip")
    top = [n for n in z.namelist() if n.endswith("effective_radiative_forcing/ERF_best_aggregates.csv")][0]
    F = pd.read_csv(io.BytesIO(z.read(top)))
    F.index = F.time.astype(int).astype(str)
    F = F.loc["2001":"2025"]
    L = {}
    for f in sorted((REDUCED / "amip_piforcing/maps/rlut").glob("*.npz")):
        q = np.load(f)
        L.setdefault(f.stem.split("__")[0], []).append(
            pd.Series(q["rlut"].mean(2) @ w / w.sum(), q["months"].astype(str))
        )
    S = pd.DataFrame(dict(teachers_global()))
    H = pd.DataFrame({m: departures(sum(v) / len(v), TEACHING) for m, v in L.items()})[list(S)]
    x, xh = (predictors(weigh_by_sunlight=i)[:"2014-12"] for i in (True, False))
    b, pa, _ = learn(x, S.mean(axis=1))
    bh, ph, _ = learn(xh, H.mean(axis=1))
    q = [
        predict(predictors("oisst", ice="nsidc", weigh_by_sunlight=i), v)["2001-01":"2025-12"]
        for i, v in ((True, b), (False, bh))
    ]
    sun_, heat_ = yearly(q[0]), yearly(q[1])
    Q = xr.open_dataset(RAW / "feedback_runs_2026/RTl_tas2Rg_amip_trend_random_reconstructions.nc").R
    net = pd.DataFrame(
        {str(k): pd.Series(Q.sel(data=k).values, Q.year.values.astype(str)) for k in Q["data"].values}
    ).loc["2001":"2025"]
    G = {
        k: []
        for k in W
        # error of the ocean's contribution: every teacher in the place of the planet, relation learned from the other seven,
        # years left out
    }
    for m in S:
        o = [k for k in S if k != m]
        d = (
            S[m]
            - H[m]
            - (
                learn(x, S[o].mean(axis=1), penalties=[pa])[2]
                - learn(xh, H[o].mean(axis=1), penalties=[ph])[2]
            )
        )
        for h in range(2003 - 1870, 2025 - 2014 - 1, -1):
            A = (shifted(BASE[0], -h), shifted(BASE[1], -h))
            for k, (u, v) in W.items():
                if min(int(u) - h, 2003 - h) >= 1870:
                    lo, hi = min(A[0], f"{int(u) - h}-01"), max(A[1], f"{int(v) - h}-12")
                    G[k].append(
                        (
                            int(v) - h,
                            float(departures(d[lo:hi], A)[f"{int(u) - h}-01" : f"{int(v) - h}-12"].mean()),
                        )
                    )
    D = pd.DataFrame(
        {
            "gain": from_base(N),
            "forcing": from_base(F.total),
            "ocean": from_base(sun_ - heat_),
            "network": pd.DataFrame({k: from_base(net[k]) for k in net}).mean(axis=1),
            "ocean_sunlight": from_base(sun_),
            "ocean_heat": -from_base(heat_),
        }
    )
    D["rest"] = D.gain - D.forcing - D.ocean
    D["rest_network"] = D.gain - D.forcing - D.network

    def slope_between(v, a_, b_):
        return float(np.polyfit(np.arange(int(b_) - int(a_) + 1), v.loc[a_:b_], 1)[0] * 10)

    P = {k: from_base(F[k]) for k in ("wmghg", "aerosol", "O3", "solar", "volcanic", "minor")}
    R["windows"] = {}
    for k, (u, v) in W.items():
        far = abs((int(u) + int(v)) / 2 - 2010.5) / 10
        r = {i: float(D[i][u:v].mean()) for i in D}
        e_ = np.array(G[k])

        def half_width_of(z_):
            return float(1.645 * np.sqrt(np.mean(np.square(z_))))

        err = dict(
            relation=max(half_width_of(e_[:, 1]), half_width_of(e_[e_[:, 0] >= 1986, 1])),
            ocean_data=0.13,
            aerosol=0.20 * far,
            greenhouse=0.10 * abs(float(P["wmghg"][u:v].mean())),
            satellites=float(np.hypot(0.10 * far, 0.10)),
        )
        r.update(
            half_width=float(np.sqrt(sum(i**2 for i in err.values()))),
            errors=err,
            forcing_parts={i: float(j[u:v].mean()) for i, j in P.items()},
        )
        R["windows"][k] = r
    R["years"] = D.to_dict()
    R["trends"] = {
        k: {
            i: slope_between(D[i], *k.split("-"))
            for i in ("gain", "forcing", "ocean", "network", "rest", "rest_network")
        }
        for k in ("2003-2018", "2001-2025")
    }
    R["scatter_of_the_rest_2003_2018"] = float(D.rest["2003":"2018"].std())
    c = D.loc["2003":"2018"]
    R["correlation_2003_2018"] = float(np.corrcoef(c.gain, c.forcing + c.ocean)[0, 1])
    R["other_oceans"] = {}
    warm = {}  # the same with other records of the sea surface temperature, ice of NSIDC throughout
    for name, (which, taught) in {
        "OISST 2.1 (as above)": ("oisst", "pcmdi"),
        "ERSSTv5": ("ersst", "pcmdi"),
        "COBE-SST 2": ("cobe2", "pcmdi"),
        "HadISST 1.1": ("had", "had"),
        "PCMDI, to 2022": ("pcmdi", "pcmdi"),
    }.items():
        t = [
            predict(predictors(which, ice="nsidc", taught=taught, weigh_by_sunlight=i), v)[
                "2001-01":"2025-12"
            ]
            for i, v in ((True, b), (False, bh))
        ]
        u = from_base(yearly(t[0] - t[1]))
        r = (D.gain - D.forcing).reindex(u.index) - u
        l_ = u.index[-1]
        m1, T1, sh, _ = ocean_boxes(which)
        k_ = np.cos(np.deg2rad(np.arange(-55, 60, 10.0)))[:, None] * sh
        g_ = pd.Series((T1 * k_).sum((1, 2)) / k_.sum(), m1)["2001-01":"2025-12"]
        warm[name] = from_base(yearly(g_))
        R["other_oceans"][name] = {
            **{
                k: dict(ocean=float(u[a_:b_].mean()), rest=float(r[a_:b_].mean()))
                for k, (a_, b_) in {
                    "2019-2021": ("2019", "2021"),
                    "2019-2022": ("2019", "2022"),
                    "2019-2025": ("2019", "2025"),
                    "2022-2025": ("2022", "2025"),
                }.items()
                if b_ <= l_
            },
            "trend_of_the_rest_2003_2018": slope_between(r, "2003", "2018"),
            "warming_of_the_sea_2019_to_the_end": float(warm[name]["2019":].mean()),
        }
    q = xr.open_dataset(RAW / "feedback_runs_2026/NFRTl_tas2Rg_amip_trend_random_satellite.nc")
    y = q.year.values.astype(str)
    t = pd.DataFrame(
        {"gain": from_base(pd.Series(q.N.values, y)), "forcing": from_base(pd.Series(q.F.values, y))}
    ).join(D.network)
    t["rest"] = t.gain - t.forcing - t.network
    t = t.loc["2001":"2024"]
    R["as_published"] = {
        k: {i: float(t[i][u:v].mean()) for i in t} for k, (u, v) in W.items() if int(v) <= 2024
    }
    R["as_published"]["trend_of_the_rest_2003_2018"] = slope_between(t.rest, "2003", "2018")
    R["ocean_heat"] = {}
    s_ = 365.25 * 86400 * 5.1007e14
    C = (
        pd.Series((e.toa_net_all_mon.mean("lon").values @ a) / a.sum(), [str(t)[:7] for t in e.time.values])[
            "2005-01":"2025-12"
        ]
        * s_
        / 12
    ).cumsum() / 1e21  # zettajoule
    iap = pd.read_csv(SERIES / "ocean_heat_iap.csv", index_col=0)
    heat = {"IAP 0-2000 m": iap["0-2000 m (ZJ)"], "IAP 0-6000 m": iap["0-6000 m (ZJ)"]}
    T = pd.concat(
        [
            pd.read_csv(RAW / f"ncei_ohc/3month_h22-w0-2000m{k}.dat", sep=r"\s+")[["YEAR", "WO"]]
            for k in ("1-3", "4-6", "7-9", "10-12")
        ]
    ).sort_values("YEAR")
    heat["NCEI 0-2000 m"] = pd.Series(
        T.WO.values * 10, [f"{int(t_)}-{int((t_ % 1) * 12) + 1:02d}" for t_ in T.YEAR]
    )
    for k, h in heat.items():
        h = h["2005-01":"2025-12"].dropna()
        h = h * (1.0 if 10 < h.max() - h.min() < 1000 else 1e22 / 1e21 if h.max() - h.min() <= 10 else 1e-21)
        d = h / 0.90 - C.reindex(h.index)
        d = d.dropna()
        d = d.groupby(d.index.str[:4]).mean()
        t_ = d.index.astype(float) + 0.5
        X = np.c_[np.ones(len(t_)), t_ - 2015, np.maximum(t_ - 2019, 0)]
        f, *_ = np.linalg.lstsq(X, d.values, rcond=None)
        r = d.values - X @ f
        rho = max(0.0, float(np.corrcoef(r[1:], r[:-1])[0, 1]))
        V = np.linalg.inv(X.T @ X) * (r @ r) / (len(d) - 3) * (1 + rho) / (1 - rho)
        u = 1e21 / s_
        g = h.groupby(h.index.str[:4]).mean()
        g.index = g.index.astype(float) + 0.5

        def rate(a_, b_):
            return float(np.polyfit(g.loc[a_:b_].index, g.loc[a_:b_].values, 1)[0] * u / 0.90)

        R["ocean_heat"][k] = dict(
            range_ZJ=float(h.max() - h.min()),
            rate_2005_2018=rate(2005, 2019),
            rate_2019_2025=rate(2019, 2026),
            ocean_minus_ceres_since_2019=float(f[2] * u),
            half_width=float(1.74 * np.sqrt(V[2, 2]) * u),
            last=str(h.index[-1]),
        )
    q = pd.read_csv(
        io.BytesIO(
            z.read(
                [n for n in z.namelist() if n.endswith("earth_energy_imbalance/earth_energy_imbalance.csv")][
                    0
                ]
            )
        )
    )
    t = q["ocean_full-depth"].copy()
    t.index = q.time.where(q.time.notna(), q.time.shift() + 1)
    u = 1e21 / s_
    R[
        "heat_inventory"
        # assessed heat of the whole ocean (mean of several analyses), ZJ, middle of the years; the last row has
        # no year, by its place 2025
    ] = {}
    for b_ in (2024, 2025):
        v = {
            k: float(np.polyfit(t.loc[k[0] : k[1] + 1].index, t.loc[k[0] : k[1] + 1].values, 1)[0] * u / 0.90)
            for k in ((2005, 2018), (2019, b_))
        }
        r = list(v.values())
        R["heat_inventory"][f"to {b_}"] = dict(
            rate_2005_2018=r[0],
            rate_since_2019=r[1],
            growth=r[1] - r[0],
            ceres_growth=float(N["2019" : str(b_)].mean() - N["2005":"2018"].mean()),
        )
    R["growth"] = {
        k: dict(ocean=v["rate_2019_2025"] - v["rate_2005_2018"]) for k, v in R["ocean_heat"].items()
    }
    R["ceres_means"] = {
        k: float(N[u:v].mean())
        for k, (u, v) in {
            "2003-2018": ("2003", "2018"),
            "2005-2018": ("2005", "2018"),
            "2019-2025": ("2019", "2025"),
        }.items()
    }
    store("relation/net_gain_of_energy", R)


if __name__ == "__main__":
    main()
