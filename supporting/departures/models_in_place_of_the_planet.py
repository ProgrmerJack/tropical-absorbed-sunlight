"""How often does a model stray as far from the others as the planet does?

  places   every run in the place of the planet: run minus the mean of the other models, above the calendar means and the line
           of a base of fifteen years, largest departure over 9, 24 and 36 months (Extended Data Fig. 7b) -> models_in_place_of_the_planet
  sisters  single runs against the mean of their sister runs, which share the errors of the model -> runs_against_sister_runs

Supplementary Note 28.
Reads   data/extract/{cmip7_toa,own_ocean}, results/series/cmip6_amip_1994_2014.json, CERES EBAF
Writes  results/supporting/departures/*.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json

import numpy as np
import pandas as pd
import xarray as xr

from sunlight.models import new_models_as_measured
from sunlight.paths import NEW_MODELS, REDUCED, SERIES, store
from sunlight.satellites import satellites_as_measured

SRC = REDUCED / "own_ocean"


def runs_against_sisters():
    """How far does one run of a model stray from the mean of its sisters over the same ocean, for 9, 24 and
    36 months (above its own line, as the planet is measured), and how far did the planet from the eight
    ocean-only models of the paper? Repeated runs: CESM2, HadGEM3-GC31-LL, IPSL-CM6A-LR (CMIP6 amip) and the
    new models that have at least three runs.
    """

    H = (9, 24, 36)

    def running_mean(x, h):
        return np.convolve(x, np.ones(h) / h, "valid")

    S = {}
    for m in ("CESM2", "HadGEM3-GC31-LL", "IPSL-CM6A-LR"):
        q = xr.open_dataset(SRC / f"{m}_amip.nc")
        S[m] = {k: -v for k, v in zip(q.member.values, q.reflected.values)}
    for e in ("amip", "ceresmip-amip"):
        for f in sorted((NEW_MODELS / e).glob("*__rsut.nc")):
            d = xr.open_dataset(f)
            x = pd.Series(d.rsut_global.values, d.month.values.astype(str))
            S.setdefault(f"{f.stem.split('__')[0]} ({e})", {})[f.stem.split("__")[1]] = -x[
                "2000-01":"2021-12"
            ].values.astype(float)
    R = {}
    for m, X in S.items():
        if len(X) < 3:
            continue
        Z = np.stack(list(X.values()))
        n = Z.shape[1]
        i = np.arange(n)
        D = []
        for k in range(len(Z)):
            r = Z[k] - np.delete(Z, k, 0).mean(0)
            r = r - r.reshape(-1, 12).mean(0)[i % 12]
            D.append(r - np.polyval(np.polyfit(i, r, 1), i))
        R[m] = dict(
            runs=len(Z),
            years=len(Z) * n // 12,
            **{f"sd_{h}": float(np.sqrt(np.mean([(running_mean(r, h) ** 2).mean() for r in D]))) for h in H},
            **{f"largest_{h}": float(max(np.abs(running_mean(r, h)).max() for r in D)) for h in H},
        )
    P, O = satellites_as_measured(), new_models_as_measured()
    d = (P - O).dropna()
    b = d["2003-01":"2017-12"]
    t = np.arange(len(d))
    j = [list(d.index).index(k) for k in b.index]
    d = pd.Series(d.values - np.polyval(np.polyfit(j, b.values, 1), t), d.index)
    W = {
        "9 months, 2019-09 to 2020-05": ("2019-09", "2020-05"),
        "24 months, 2000-05 to 2002-04": ("2000-05", "2002-04"),
        "36 months, 2019 to 2021": ("2019-01", "2021-12"),
    }
    V = {k: float(d[a:z].mean()) for k, (a, z) in W.items()}
    R["planet minus eight models, above the line of 2003-2017"] = V
    sum(v["years"] for k, v in R.items() if "runs" in v)
    store("departures/runs_against_sister_runs", R)


def runs_against_other_models():
    """Every run in the place of the planet: run minus the mean of the other models, calendar means and line
    of a base of 15 years, largest departure over 9, 24 and 36 months anywhere. The planet against the eight
    new models in the same way.
    """

    H = (9, 24, 36)
    R = {}

    def strays(d, a, b, first):
        """d: monthly Series; base years a..b.

        Largest absolute mean over h months; the same within the first three and after the base.
        """
        d = d.dropna()
        y = np.array([int(k[:4]) for k in d.index])
        mo = np.array([int(k[5:]) for k in d.index])
        v = d.values.astype(float)
        i = (y >= a) & (y <= b)
        v = v - np.array([v[i & (mo == m)].mean() for m in range(1, 13)])[mo - 1]
        t = np.arange(len(v))
        v = v - np.polyval(np.polyfit(t[i], v[i], 1), t)
        o = {}
        for h in H:
            z = np.convolve(v, np.ones(h) / h, "valid")
            k = int(np.abs(z).argmax())
            s, e = y[: len(z)], y[h - 1 :]
            o[h] = dict(
                largest=float(z[k]),
                months=[d.index[k], d.index[k + h - 1]],
                before=float(np.abs(z[e < a]).max()) if (e < a).any() else None,
                inside=float(np.abs(z[(s >= a) & (e <= b)]).max()),
                after=float(np.abs(z[s > b]).max()) if (s > b).any() else None,
            )
        return o

    new = {}
    for e in ("amip", "ceresmip-amip"):
        for f in sorted((NEW_MODELS / e).glob("*__rsut.nc")):
            d = xr.open_dataset(f)
            new.setdefault(f.stem.split("__")[0], {})[f"{e} {f.stem.split('__')[1]}"] = -pd.Series(
                d.rsut_global.values.astype(float), d.month.values.astype(str)
            )["2000-03":"2021-12"]
    P = strays((satellites_as_measured() - new_models_as_measured())["2000-03":"2021-12"], 2003, 2017, 2000)
    R["planet minus eight models"] = P
    old = {
        m: {
            x["run"]: -pd.Series(
                x["reflected"], [f"{y}-{k:02d}" for y in range(1994, 2015) for k in range(1, 13)]
            )
        }
        for m, x in json.loads((SERIES / "cmip6_amip_1994_2014.json").read_text()).items()
    }
    for name, S, a, b in (("new models", new, 2003, 2017), ("older models", old, 1997, 2011)):
        if not S:
            continue
        M = {m: pd.DataFrame(v).mean(axis=1) for m, v in S.items()}
        Z = {
            m: {
                r: strays(x - pd.DataFrame({k: v for k, v in M.items() if k != m}).mean(axis=1), a, b, 0)
                for r, x in v.items()
            }
            for m, v in S.items()
        }
        q = R[name] = dict(
            models=len(S),
            runs=sum(len(v) for v in S.values()),
            base=[a, b],
            by_run={m: {r: {str(h): z[h] for h in H} for r, z in v.items()} for m, v in Z.items()},
        )
        for h in H:
            lim = abs(P[h]["largest"])
            w = {m: float(np.mean([abs(z[h]["largest"]) >= lim for z in v.values()])) for m, v in Z.items()}
            L = sorted((abs(z[h]["largest"]), m, r) for m, v in Z.items() for r, z in v.items())
            q[f"{h} months"] = dict(
                planet=lim,
                share_of_models=float(np.mean(list(w.values()))),
                models_reaching={m: v for m, v in w.items() if v},
                median=float(np.median([x[0] for x in L])),
                five_largest=[[round(x[0], 3), x[1], x[2]] for x in L[-5:]],
            )
        both = {
            m: float(
                np.mean(
                    [
                        (z[24]["before"] or 0) >= P[24]["before"] and (z[9]["after"] or 0) >= P[9]["after"]
                        for z in v.values()
                    ]
                )
            )
            for m, v in Z.items()
        }
        q["both departures"] = dict(
            limits=[P[24]["before"], P[9]["after"]],
            share=float(np.mean(list(both.values()))),
            models=[m for m, v in both.items() if v],
        )
        one = {
            k: float(np.mean([np.mean([(z[h][w] or 0) >= P[h][w] for z in v.values()]) for v in Z.values()]))
            for k, h, w in (
                ("24 months before the base", 24, "before"),
                ("9 months after the base", 9, "after"),
                ("9 months inside the base", 9, "inside"),
            )
        }
        q["one by one"] = one
    # how firm: the base moved by a year or two (planet and models alike), and the median of the other models
    # instead of their mean
    R["variants"] = {}
    for label, k, how in (
        ("base one year earlier", -1, "mean"),
        ("base one year later", 1, "mean"),
        ("base two years earlier", -2, "mean"),
        ("base two years later", 2, "mean"),
        ("median of the other models", 0, "median"),
    ):
        Q = (
            strays(
                (satellites_as_measured() - new_models_as_measured())["2000-03":"2021-12"],
                2003 + k,
                2017 + k,
                0,
            )
            if how == "mean"
            else P
        )
        o = {"planet": {str(h): Q[h]["largest"] for h in H}}
        for name, S, a, b in (("new models", new, 2003, 2017), ("older models", old, 1997, 2011)):
            M = {m: pd.DataFrame(v).mean(axis=1) for m, v in S.items()}
            Z = {
                m: [
                    strays(
                        x - getattr(pd.DataFrame({q: v for q, v in M.items() if q != m}), how)(axis=1),
                        a + k,
                        b + k,
                        0,
                    )
                    for x in v.values()
                ]
                for m, v in S.items()
            }
            o[name] = {
                str(h): float(
                    np.mean(
                        [
                            np.mean([abs(z[h]["largest"]) >= abs(Q[h]["largest"]) for z in v])
                            for v in Z.values()
                        ]
                    )
                )
                for h in H
            }
        R["variants"][label] = o
    store("departures/models_in_place_of_the_planet", R)


STAGES = {"places": runs_against_other_models, "sisters": runs_against_sisters}

if __name__ == "__main__":
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
