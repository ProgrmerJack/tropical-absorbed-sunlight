"""The relation between ocean and sunlight learned from a second set of teachers.

35 other CMIP6 models were run over the observed ocean of 1979-2014 with real emissions. The same regression, with a straight
and a bent line in time for the emissions, is tested on the eight teachers over the ocean of 1870-1978 and then applied to the
observed ocean (Supplementary Note 7). A stricter set shares neither centre nor atmosphere with the eight.

Reads   results/series/cmip6_amip_1979_2014.json, results/ocean_and_budget/months.csv, ocean and teachers as script 02
Writes  results/supporting/relation/second_set_of_teachers.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json

import numpy as np
import pandas as pd

from sunlight.budget import budget_months
from sunlight.models import (
    teachers_global,
)
from sunlight.months import BASE, departures, shifted, yearly
from sunlight.ocean import predictors
from sunlight.paths import SERIES, store
from sunlight.relation import fit, predict
from sunlight.satellites import absorbed_global
from sunlight.statistics import common_swings, correlation

RELATED = (
    "CESM2",
    "CNRM",
    "CanESM",
    "HadGEM3",
    "UKESM1",
    "KACE",
    "ACCESS",
    "IPSL",
    "MIROC",
    "MRI",
    "TaiESM",
    "NorESM2",
    "NorCPM1",
    "CIESM",
    "SAM0",
    "CMCC",
    "E3SM",
    "FGOALS-g3",
)  # the eight teachers and their relatives: same centre or same atmosphere


def main():
    O = json.loads((SERIES / "cmip6_amip_1979_2014.json").read_text())

    def detrended(y):
        return y - np.polyval(np.polyfit(np.arange(len(y)), y.values, 1), np.arange(len(y)))

    m79 = [f"{y}-{k:02d}" for y in range(1979, 2015) for k in range(1, 13)]
    T8 = pd.DataFrame(dict(teachers_global()))
    S = {
        k: departures(-pd.Series(v["reflected"], m79), ("1979-01", "2014-12"))
        for k, v in O.items()
        if k not in T8
    }
    sets = {"other models": list(S), "without relatives": [k for k in S if not k.startswith(RELATED)]}
    X = predictors()[:"2014-12"]
    Z = predictors("oisst", ice="nsidc")["2000-01":]
    P = absorbed_global()[:"2025-12"]
    D = budget_months()
    D.index = D.index.astype(str)

    def after_an_eruption(i):
        return ("1982-04" <= i <= "1984-12") or ("1991-06" <= i <= "1994-12")

    keep = [i for i in m79 if not after_an_eruption(i)]
    t = pd.Series([(int(i[:4]) + (int(i[5:]) - 0.5) / 12 - 1997) / 18 for i in X.index], X.index)
    R = {}
    W = {
        "2019-2021": ("2019-01", "2021-12"),
        "2022-2025": ("2022-01", "2025-12"),
        "2019-2025": ("2019-01", "2025-12"),
        **{str(y): (f"{y}-01", f"{y}-12") for y in range(2019, 2026)},
    }
    free = ("ice N", "ice S", "t", "t2")

    def without_time(b):
        return b.drop(["t", "t2"])

    for name, L in sets.items():
        y = pd.DataFrame({k: S[k] for k in L}).mean(axis=1)[keep]
        x = X.loc[keep].assign(t=t[keep], t2=t[keep] ** 2)
        blocks = pd.Series([int(i[:4]) // 3 for i in keep], keep)
        Q = {a: [] for a in np.logspace(-3, 2, 21)}
        for j in sorted(set(blocks)):
            for a, b in fit(x[(blocks != j).values], y[(blocks != j).values], list(Q), free).items():
                Q[a].append(predict(x[(blocks == j).values], b))
        Q = {a: pd.concat(v).sort_index() for a, v in Q.items()}
        whole = [k for k in sorted({i[:4] for i in keep}) if sum(i[:4] == k for i in keep) == 12]

        def whole_years(q):
            return yearly(q)[whole]

        a = min(Q, key=lambda k: float(((whole_years(Q[k]) - whole_years(y)) ** 2).mean()))
        b = fit(x, y, [a], free)[a]
        bo = without_time(b)
        r = dict(models=L, penalty=float(a), months=len(keep))
        r["left_out_years"] = dict(
            correlation=correlation(whole_years(y), whole_years(Q[a])),
            without_trends=correlation(detrended(whole_years(y)), detrended(whole_years(Q[a]))),
        )
        s = predict(X, bo)
        e8 = T8.mean(axis=1)
        r["eight_teachers"] = {}
        for u, v in (("1870", "1978"), ("1870", "2014"), ("1920", "1978")):
            p, q = yearly(e8)[u:v], yearly(s)[u:v]
            r["eight_teachers"][f"{u}-{v}"] = dict(
                correlation=correlation(p, q),
                without_trends=correlation(detrended(p), detrended(q)),
                slope=float(np.polyfit(q, p, 1)[0]),
                error=float((p - q).std()),
            )
        e = predict(Z, bo)[:"2025-12"]
        f = common_swings(departures(e, ("2003-01", "2017-12")), P)
        r["satellites_2003_2018"] = dict(correlation=f["correlation"], strength=f["slope"])
        r["paper_2003_2018"] = correlation(
            detrended(yearly(departures(e))["2003":"2018"]), detrended(yearly(D.ocean)["2003":"2018"])
        )
        ok = (
            r["eight_teachers"]["1870-1978"]["correlation"] >= 0.7
            and r["satellites_2003_2018"]["correlation"] >= 0.7
        )
        r["close_enough"] = bool(ok)
        R[name] = r
        if not ok:
            continue
        o = departures(e)
        q = D.satellites - o.reindex(D.index) - D.emissions
        G = {k: [] for k in W}
        for m in (
            T8
        ):  # the eight teachers in the place of the planet: base of 16 years, windows after it, 1870-2014
            for h in range(2003 - 1870, 2025 - 2014 - 1, -1):
                A = (shifted(BASE[0], -h), shifted(BASE[1], -h))
                z = departures((T8[m] - s)[A[0] : shifted("2025-12", -h)], A)
                [G[k].append(float(z[shifted(w[0], -h) : shifted(w[1], -h)].mean())) for k, w in W.items()]
        r["windows"] = {}
        for k, w in W.items():
            far = ((int(w[0][:4]) + int(w[1][:4]) + 1) / 2 - 2011) / 10
            g = np.array(G[k])
            h_ = float(np.hypot(1.645 * np.sqrt((g**2).mean()), 0.20 * far))
            r["windows"][k] = dict(
                ocean=float(o[w[0] : w[1]].mean()),
                rest=float(q[w[0] : w[1]].mean()),
                half_width=h_,
                error_of_the_relation=float(1.645 * np.sqrt((g**2).mean())),
                teachers_as_far=float((g >= q[w[0] : w[1]].mean()).mean()),
                largest_teacher=float(g.max()),
            )
        r["scatter_2003_2018"] = float(yearly(q)["2003":"2018"].std())
    store("relation/second_set_of_teachers", R)


if __name__ == "__main__":
    main()
