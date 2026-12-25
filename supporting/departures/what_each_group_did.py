"""What the planet and four groups of models did by themselves in September 2019 to May 2020 (Extended Data Fig. 7d).

Sunlight absorbed without the changes of the sun, above the line through 2003-2017 of the group itself: satellites, runs
drawn to the observed atmosphere, seasonal forecasts in their second month, and models given only the ocean surface
(Supplementary Note 30).

Reads   as runs_drawn_to_the_atmosphere.py, data/extract/c3s_toa, results/series/pairs_of_runs.csv
Writes  results/supporting/departures/change_of_each_group.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from scipy.stats import t as student

from sunlight.drawn import (
    AFTER,
    FAMILY,
    PEAK,
    SEASONS,
    against_seasons,
    drawn_runs,
    ocean_only,
    satellites,
)
from sunlight.forecasts import CENTRE, WITH_VARYING_SUN, forecast_months, systems
from sunlight.models import pairs_of_runs
from sunlight.months import TO_2017, decimal_year, departures
from sunlight.parallel import in_parallel
from sunlight.paths import store
from sunlight.statistics import window_excess

YEARS_ALL = ("2009-01", "2017-12")  # the common years of the forecasts


def excess(x, w, base):
    """Mean of a window above the base line:

    `mean` (2009-2017), `seasons` (the three before the peak, same months) or `line` (through the months from
    2005, or from the first year, to 2017).
    """
    if base == "seasons":
        k = int(w[0][:4]) - 2019
        return float(
            x[w[0] : w[1]].mean()
            - np.mean([x[f"{int(a[:4]) + k}{a[4:]}" : f"{int(b[:4]) + k}{b[4:]}"].mean() for a, b in SEASONS])
        )
    c = x[YEARS_ALL[0] : YEARS_ALL[1]].groupby(x[YEARS_ALL[0] : YEARS_ALL[1]].index.str[5:]).mean()
    d = pd.Series(x.values - c.reindex(x.index.str[5:]).values, x.index)
    if base == "line":
        b = d["2005-01":"2017-12"]
        d = d - np.polyval(np.polyfit(decimal_year(b.index), b.values, 1), decimal_year(d.index))
    return float(d[w[0] : w[1]].mean())


def spread(v):
    """Mean and 90 % half-width (Student) over the centres."""

    v = np.array(v, float)
    return [
        float(v.mean()),
        float(student.ppf(0.95, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None,
        len(v),
    ]


# The largest swing of the planet in nine months before the peak (found with all windows of 2003-2018)
EARLIER = ("2016-11", "2017-07")


def group_mean(x):
    """One series above its own line of 2003-2017: in the peak, after it, and before May 2002."""
    return {
        k: list(v)
        for k, v in window_excess(
            x.dropna(), dict(peak=PEAK, after=AFTER, earlier=EARLIER), base=TO_2017
        ).items()
    }


def own_change():
    """The planet and the models each by themselves.

    The forecasts store absorbed sunlight; for the systems that are run with a varying sun the change of the
    sunlight that arrives, times the absorbed share, is taken out.
    """
    r, s, _ = satellites()
    share = float(1 - r["2003":"2017-12"].mean() / s["2003":"2017-12"].mean())
    sun = share * departures(s, TO_2017)
    A = {n: -v for n, v in ocean_only().items()}
    M = drawn_runs()
    V = {}
    for n, x in M.items():
        if n in FAMILY:
            V.setdefault(FAMILY[n], []).append(-departures(x["2000-03":"2021-12"], TO_2017))
    V = {k: sum(v) / len(v) for k, v in V.items()}
    F = {}
    for m in systems():
        x = departures(forecast_months(m, 2, (-90, 90)), TO_2017)
        F.setdefault(CENTRE.get(m, m), []).append(
            (x - sun.reindex(x.index)).dropna() if m in WITH_VARYING_SUN else x
        )
    F = {k: pd.concat(v, axis=1).mean(axis=1) for k, v in F.items()}
    G = {
        "satellites": -departures(r, TO_2017),
        "drawn to the real atmosphere": sum(V.values()) / len(V),
        "seasonal forecasts, second month": pd.concat(F, axis=1).mean(axis=1),
        "given only the ocean surface": sum(A.values()) / len(A),
    }
    J = {
        **{(n, None): x for n, x in G.items()},
        **{("drawn to the real atmosphere", k): x for k, x in V.items()},
        **{("seasonal forecasts, second month", k): x for k, x in F.items()},
        **{("given only the ocean surface", k): x for k, x in A.items()},
    }
    J = {k: x for k, x in J.items() if x.dropna().index[-1] >= AFTER[1] or k[0].startswith("seasonal")}
    R = {n: {"members": {}} for n in G}
    for (n, k), v in zip(J, in_parallel(group_mean, J.values())):
        v["against the three seasons before"] = against_seasons(J[n, k].dropna(), PEAK, SEASONS)
        (R[n] if k is None else R[n]["members"].setdefault(k, {})).update(v)
    R["share of sunlight absorbed"] = share
    for n, q in R.items():
        if isinstance(q, dict):
            u = (
                {k: spread([v[k][0] for v in q["members"].values()]) for k in ("earlier", "peak", "after")}
                if q["members"]
                else {}
            )
            q["spread of the members"] = u

    def above_line(series):
        base = series["2003-01":"2017-12"]
        line = np.polyfit(decimal_year(base.index), base.values, 1)
        return pd.Series(series.values - np.polyval(line, decimal_year(series.index)), series.index)

    w = (
        pd.DataFrame({k: above_line(x.dropna()) for k, x in G.items()})
        .rolling(9)
        .mean()["2003-09":"2018-08"]
        .dropna()
    )
    d = (w["satellites"] - w["given only the ocean surface"]).abs()
    R["other base lines, peak: line 2005-2017, mean 2009-2017, three seasons"] = {
        n: [excess(G[n].dropna(), PEAK, b) for b in ("line", "mean", "seasons")]
        for n in ("satellites", "given only the ocean surface")
    }
    a, b = R["other base lines, peak: line 2005-2017, mean 2009-2017, three seasons"].values()
    R["share of the ocean-only models in the difference"] = dict(
        line_2003_2017=-R["given only the ocean surface"]["peak"][0]
        / (R["satellites"]["peak"][0] - R["given only the ocean surface"]["peak"][0]),
        others=[-j / (i - j) for i, j in zip(a, b)],
    )

    def september_to_december(x):
        return float(
            x["2019-09":"2019-12"].mean()
            - np.mean([x[f"{y}-09" : f"{y}-12"].mean() for y in (2015, 2016, 2017)])
        )

    H = {}
    for n, runs in pairs_of_runs("varying").items():
        H[n] = [-september_to_december(x.reflected) for x in runs.values()]
    R["September to December 2019 against 2015-2017"] = dict(
        satellites=september_to_december(G["satellites"]),
        **{n: september_to_december(x) for n, x in A.items()},
        older_models={
            n: [float(np.mean(v)), float(1.645 * np.std(v, ddof=1) / np.sqrt(len(v))), len(v)]
            for n, v in H.items()
        },
    )
    R["other nine-month windows 2003 to August 2018"] = dict(
        windows=len(w),
        largest_swing_of_the_planet=[float(w["satellites"].max()), str(w["satellites"].idxmax())],
        largest_distance_of_the_ocean_only_models=float(d.max()),
        correlation_planet_and_ocean_only=float(
            np.corrcoef(w["satellites"], w["given only the ocean surface"])[0, 1]
        ),
    )
    store("departures/change_of_each_group", R)


if __name__ == "__main__":
    own_change()
