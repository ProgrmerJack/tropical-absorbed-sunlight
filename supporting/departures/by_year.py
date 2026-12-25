"""When do the satellites leave the models? The difference by year and season, 2000 to 2021.

Globe and belts; the change of 2002 also in MISR, a camera with its own calibration; weather of single runs (Extended Data
Fig. 1; Supplementary Note 27).

Reads   data/extract/{cmip7_toa,misr_mal}, CERES EBAF
Writes  results/supporting/departures/by_year.json
"""

import glob
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import collections

import numpy as np
import pandas as pd
import xarray as xr

from sunlight.paths import CERES, NEW_MODELS, REDUCED, store
from sunlight.statistics import trend
from sunlight.yearly import BELTS, belt_of_model


def monthly_departure(s, a="2003-01", b="2018-12"):
    """Departures from the calendar means of 2003-2018."""
    k = s[(s.index >= a) & (s.index <= b)]
    c = k.groupby(k.index.str[5:]).mean()
    return pd.Series(s.values - c.reindex(s.index.str[5:]).values, s.index)


def season_mean(s):
    """Means of complete seasons, December with the year that follows."""
    k = [
        f"{int(i[:4]) + (i[5:] == '12')}-{('DJF', 'MAM', 'JJA', 'SON')[(int(i[5:]) % 12) // 3]}"
        for i in s.index
    ]
    g = s.groupby(k)
    return g.mean()[g.count() == 3]


def reflected_departures(band, a="2000-03", b="2021-12"):
    """{model: [run, ...]} of minus reflected sunlight, monthly departures, for all runs given the observed
    ocean and all changes.
    """
    M = collections.defaultdict(list)
    for e in ("amip", "ceresmip-amip"):
        for f in sorted((NEW_MODELS / e).glob("*__rsut.nc")):
            M[f.stem.split("__")[0]].append(
                -monthly_departure(belt_of_model(xr.open_dataset(f), "rsut", band).loc[a:b])
            )
    return M


def main():
    """Satellites minus models month by month, 2000-03..2021-12, as departures from each series' own
    2003-2018.
    """

    e = xr.open_dataset(CERES)
    lat = e.lat.values
    T = [str(t)[:7] for t in e.time.values]
    Z = e.toa_sw_all_mon.mean("lon").values.astype(float)
    R = {}
    order = ("DJF", "MAM", "JJA", "SON")
    for b, (lo, hi) in {**BELTS, "30S-0": (-30, 0), "0-30N": (0, 30)}.items():
        k = (lat > lo) & (lat < hi)
        w = np.cos(np.deg2rad(lat))[k]
        o = -monthly_departure(pd.Series((Z[:, k] * w).sum(1) / w.sum(), T).loc["2000-03":"2021-12"])
        M = reflected_departures((lo, hi))
        E = {m: sum(v) / len(v) for m, v in M.items()}
        G = o - sum(E.values()) / len(E)
        y = G.groupby(G.index.str[:4]).mean().loc["2001":"2021"]
        y.index = y.index.astype(int)
        h = y.loc[2003:2018]
        sd = float(h.std(ddof=1))
        q = season_mean(G)
        z = q[(q.index >= "2003-MAM") & (q.index <= "2018-SON")]
        keys = sorted((i for i in q.index if i >= "2018"), key=lambda i: (i[:4], order.index(i[5:])))
        early, late, ms = (
            G.loc["2000-03":"2002-06"],
            G.loc["2002-07":"2004-12"],
            G.loc["2003-01":"2018-12"].std(),
        )
        R[b] = dict(
            yearly=y.round(3).to_dict(),
            trend_2003_2018=trend(h),
            sd_year=sd,
            years_in_sd={int(i): float((y[i] - h.mean()) / sd) for i in (2001, 2002, 2019, 2020, 2021)},
            sd_season=float(z.std(ddof=1)),
            seasons={i: float(q[i]) for i in keys},
            sep2019_may2020=float(np.mean([q[i] for i in ("2019-SON", "2020-DJF", "2020-MAM")])),
            step_2002=[
                float(late.mean() - early.mean()),
                float(1.645 * ms * np.sqrt(1 / len(early) + 1 / len(late))),
            ],
        )
        if b == "globe":

            def years_of_base(s):
                return s.groupby(s.index.str[:4]).mean().loc["2003":"2018"]

            u, v = years_of_base(o), years_of_base(sum(E.values()) / len(E))
            x = np.arange(16.0)

            def d(s):
                return s.values - np.polyval(np.polyfit(x, s.values, 1), x)

            R[b]["correlation_2003_2018"] = [
                float(np.corrcoef(u, v)[0, 1]),
                float(np.corrcoef(d(u), d(v))[0, 1]),
            ]
            R[b]["by_model"] = {
                m: dict(
                    runs=len(M[m]),
                    sep2019_may2020=float(
                        np.mean([season_mean(o - x)[i] for i in ("2019-SON", "2020-DJF", "2020-MAM")])
                    ),
                    sep_nov_2019=float(season_mean(o - x)["2019-SON"]),
                    step_2002=float(
                        (o - x).loc["2002-07":"2004-12"].mean() - (o - x).loc["2000-03":"2002-06"].mean()
                    ),
                )
                for m, x in E.items()
            }
            D = np.concatenate(
                [
                    ((r - E[m]) * np.sqrt(len(v) / (len(v) - 1)))
                    .loc["2001-01":]
                    .groupby(lambda i: i[:4])
                    .mean()
                    .values
                    for m, v in M.items()
                    if len(v) > 2
                    for r in v
                ]
            )
            R[b]["weather_noise_year"] = dict(
                sd=float(D.std()), largest=float(np.abs(D).max()), run_years=int(D.size)
            )
    # MISR: albedo with its own calibration, on Terra; both records on the cells MISR sees, 60 S-60 N
    I = e.solar_mon
    w = np.cos(np.deg2rad(lat))[:, None]
    m0 = ((lat > -60) & (lat < 60))[:, None]
    O, C = {}, {}
    for p in sorted(glob.glob(str(REDUCED / "misr_mal/*.nc"))):
        t = "-".join(re.search(r"_(\d{4})(\d{2})\.nc", p).groups())
        if t not in T or t > "2021-12":
            continue
        d = xr.open_dataset(p).squeeze()
        a = d.albedo_bb.values.astype(float)
        a = a[::-1] if d.lat.values[0] > d.lat.values[-1] else a
        a = np.roll(a, 180, axis=1) if d.lon.values.min() < 0 else a
        i = T.index(t)
        q = I[i].values.astype(float)
        k = np.isfinite(a) & (a > 0) & (a < 1.2) & m0
        W = w * q * k
        O[t] = -340 * (a * W)[k].sum() / W.sum()
        C[t] = -340 * (e.toa_sw_all_mon[i].values.astype(float) * w * k).sum() / W.sum()
    o, c = (monthly_departure(pd.Series(x).sort_index()) for x in (O, C))
    M = reflected_departures((-60, 60))
    m = sum(sum(v) / len(v) for v in M.values()) / len(M)

    def early_step(x):
        return [
            float(x.loc["2002-07":"2004-12"].mean() - x.loc["2000-03":"2002-06"].mean()),
            float(1.645 * x.loc["2003-01":"2018-12"].std() * np.sqrt(1 / 28 + 1 / 30)),
        ]

    def by_calendar_year(x):
        return {int(k): float(v) for k, v in x.groupby(x.index.str[:4]).mean().loc["2001":].items()}

    R["misr"] = dict(
        step_2002=dict(
            ceres=early_step(c),
            misr=early_step(o),
            models=early_step(m.reindex(c.index)),
            misr_minus_ceres=early_step(o - c),
            ceres_minus_models=early_step((c - m).dropna()),
            misr_minus_models=early_step((o - m).dropna()),
        ),
        yearly=dict(
            ceres_minus_models=by_calendar_year((c - m).dropna()),
            misr_minus_models=by_calendar_year((o - m).dropna()),
        ),
    )
    store("departures/by_year", R)


if __name__ == "__main__":
    main()
