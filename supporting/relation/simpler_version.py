"""The budget of the globe in a simpler version, and its tests.

Here the relation is learned from HadISST throughout, the contribution of the emissions is a straight line, and the reflected sunlight
is taken as measured (Supplementary Note 6). Script analysis/02_ocean_and_budget.py holds the main version.

  tests    the relation learned to 1999 and to 1994, and read by models that know the ocean -> simpler_version_tests.json
  budget   the rest since 2019, by window, by choice of data and by teacher -> simpler_version.json

Reads   ocean, teachers and CERES EBAF as analysis/02_ocean_and_budget.py, data/extract/cmip7_toa
Writes  results/supporting/relation/simpler_version_tests.json, simpler_version.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

from sunlight.comparison import beyond_model
from sunlight.models import (
    absorbed_by_runs,
    new_models_as_measured,
    new_models_by_model_as_measured,
    teachers_global,
)
from sunlight.months import BASE, TO_2017, departures
from sunlight.ocean import basin, predictors
from sunlight.paths import store, supporting
from sunlight.relation import error_in_place_of_planet, learn, predict
from sunlight.satellites import satellites_as_measured
from sunlight.statistics import common_swings

WINDOWS = {
    **{str(year): (f"{year}-01", f"{year}-12") for year in range(2019, 2026)},
    "2019-2021": ("2019-01", "2021-12"),
    "2022-2024": ("2022-01", "2024-12"),
    "2022-2025": ("2022-01", "2025-12"),
    "2023-2025": ("2023-01", "2025-12"),
    "2019-09 to 2020-05": ("2019-09", "2020-05"),
}
LINE = (0.33, 0.10)  # part of the changed emissions, W m-2 per decade, and its half-width


def simpler_version(part="tests"):
    P, O = satellites_as_measured(), new_models_as_measured()

    def estimate(end="2014-12", start="1870-01", which="had", size=10, only=None):
        D = dict(teachers_global((start, end)))
        D = {k: v for k, v in D.items() if only in (None, k)}
        X = predictors(which, size=size, period=(start, end), taught="had")
        y = sum(D.values()) / len(D)
        b, a, c = learn(X, y)
        return predict(X, b), a, c, y, b

    if part == "tests":
        G = {}
        e, a, c, y, _ = estimate("1999-12")
        f, g = common_swings(e, P), common_swings(e, O)
        G["1"] = dict(
            satellites=f,
            eight=g,
            penalty=a,
            inside=common_swings(c, y, ("1870-01", "1999-12"))["correlation"],
            close_enough=bool(f["correlation"] >= 0.7 and g["correlation"] >= 0.8),
        )
        e, a, c, y, _ = estimate("1994-12")
        t = pd.DataFrame(dict(teachers_global(("1870-01", "1994-12"), "2014-12"))).mean(axis=1)
        h = common_swings(e, t, ("1995-01", "2014-12"))
        G["2"] = dict(
            teachers=h,
            last_four_years_said=float(e["2011-01":"2014-12"].mean()),
            last_four_years_true=float(t["2011-01":"2014-12"].mean()),
            close_enough=bool(h["correlation"] >= 0.8),
        )
        e, a, c, y, _ = estimate()
        K = {
            m: (x, ("2000-03", "2014-12"), ("2018-01", "2021-12"))
            for m, x in new_models_by_model_as_measured().items()
        }
        K["CAM6"] = (
            pd.DataFrame({k: departures(x, TO_2017) for k, x in absorbed_by_runs("cam6").items()}).mean(
                axis=1
            ),
            ("2000-03", "2014-12"),
            ("2018-01", "2021-04"),
        )
        for n in ("mri", "era5_25"):
            K[n] = (
                pd.DataFrame({k: departures(x, TO_2017) for k, x in absorbed_by_runs(n).items()}).mean(
                    axis=1
                ),
                ("2003-01", "2018-12"),
                ("2022-01", "2025-12"),
            )
        Q = {}
        for n, (x, base, w) in K.items():
            x = x.dropna()
            v = {
                k: beyond_model(x, e, {"r": w}, strength=st, line=tr, base=base)
                for k, st, tr in (
                    ("as the planet", None, True),
                    ("strength 1", 1.0, True),
                    ("no line", 1.0, False),
                )
            }
            Q[n] = {k: list(q[0]["r"]) + [q[1]] for k, q in v.items()}
            Q[n]["correlation"] = common_swings(e, x, base)["correlation"]
        x = np.array([q["as the planet"][:2] for q in Q.values()])
        rms = float(np.sqrt((x[:, 0] ** 2).mean()))
        wide = max(1.0, rms / float(np.sqrt(((x[:, 1] / 1.645) ** 2).mean())))
        G["3"] = dict(
            models=Q,
            rms=rms,
            widened_by=wide,
            outside=int((np.abs(x[:, 0]) > x[:, 1]).sum()),
            close_enough=bool(rms <= 0.2),
        )
        store("relation/simpler_version_tests", G)
        return
    W = {k: v for k, v in WINDOWS.items()}
    wide = supporting("relation/simpler_version_tests")["3"]["widened_by"]
    P = departures(P)
    e, a, c, y, b = estimate()
    D = dict(teachers_global())
    s0, s1 = error_in_place_of_planet(W, D, c), error_in_place_of_planet(W, D, c, True)
    far = {
        k: ((int(v[0][:4]) + int(v[1][:4])) / 2 + (int(v[0][5:]) + int(v[1][5:]) - 1) / 24 - 2011) / 10
        for k, v in W.items()
    }
    n = pd.Series([int(i[:4]) * 12 + int(i[5:]) for i in P.index], P.index).astype(float)

    def mean_between(x, w):
        return float(x[w[0] : w[1]].mean())

    R = dict(penalty=a, error_of_the_method=s0, with_a_line=s1, windows=W)

    def without_error(q):
        return P - q * (P.index >= "2023-01")

    def remainder_by_window(E_, windows=W):
        x = departures(E_[E_.index.isin(P.index)])
        T = {}
        for k, w in windows.items():
            o, l = mean_between(x, w), LINE[0] * far[k]
            h = float(np.hypot(1.645 * s0[k], LINE[1] * far[k]))
            T[k] = dict(half_width=h, ocean=o, emissions=l)
            for i, q in (
                ("as measured", 0.0),
                ("without 0.28 of the newest instrument", 0.28),
                ("without 0.22 of the newest instrument", 0.22),
            ):
                p_ = mean_between(without_error(q), w)
                T[k][i] = dict(planet=p_, rest=p_ - o - l, explained=(o + l) / p_)
        return T

    R["main"] = remainder_by_window(e)
    x = departures(e[e.index.isin(P.index)])
    F = {}
    for i, q in (
        ("as measured", 0.0),
        ("without 0.28 of the newest instrument", 0.28),
        ("without 0.22 of the newest instrument", 0.22),
    ):
        z = without_error(q) - x
        f = np.polyfit(n[BASE[0] : BASE[1]], z[BASE[0] : BASE[1]], 1)
        u = z - np.polyval(f, n)
        v = beyond_model(without_error(q), x, W)
        F[i] = dict(
            line_per_decade=float(f[0] * 120),
            line_fitted={k: [mean_between(u, w), 1.645 * s1[k]] for k, w in W.items()},
            like_all_models={k: [q_[0], q_[1] * wide] for k, q_ in v[0].items()},
            strength=[v[1], v[2]],
        )
    R["other_rows"] = F
    V = {}
    two = {k: W[k] for k in ("2019-2021", "2022-2025", "2023-2025")}
    for name, kw in (
        ("learned to 1979", dict(end="1979-12")),
        ("learned on 1950-2014", dict(start="1950-01")),
        ("OISST 2.1", dict(which="oisst")),
        ("ERSSTv5", dict(which="ersst")),
        ("COBE-SST 2", dict(which="cobe2")),
        ("boxes of 20 degrees", dict(size=20)),
        *((f"{m} alone", dict(only=m)) for m in D),
    ):
        V[name] = remainder_by_window(estimate(**kw)[0], two)
    R["variants"] = V
    X = predictors("had")
    Z = X * b[X.columns]
    B = {}
    for k in ("2022-2025", "2023-2025"):
        q = Z.apply(lambda v: mean_between(departures(v["2003-01":]), W[k]))
        B[k] = q.groupby(q.index.map(basin)).sum().to_dict()
    R["oceans"] = B
    store("relation/simpler_version", R)


STAGES = {"tests": lambda: simpler_version("tests"), "budget": lambda: simpler_version("budget")}

if __name__ == "__main__":
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
