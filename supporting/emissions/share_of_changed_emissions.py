"""How much of the rise of 2003-2018 comes from changed emissions? (Extended Data Fig. 2a; Supplementary Note 4)

  older       four older models over the observed ocean with changing emissions -> older_models
  forecasts   seasonal forecasts of six centres in their second month against the satellites -> seasonal_forecasts
  estimates   three estimates: pairs of runs with changing and with fixed emissions, satellites minus the runs with fixed
              emissions, satellites minus the forecasts whose clouds see no change of aerosol -> three_estimates

Reads   results/series/{pairs_of_runs.csv,estimated_drift_of_noaa20.csv}, data/extract/c3s_toa, CERES EBAF
Writes  results/supporting/emissions/*.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import collections

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

from sunlight.forecasts import (
    BELTS,
    CENTRE,
    FOLDER,
    WITHOUT_AEROSOL_CHANGES,
    above_line,
    above_own_lines,
    complete_years,
    correlation_without_trends,
    forecast_months,
    line_through,
    satellite_months,
    systems,
)
from sunlight.models import pairs_of_runs
from sunlight.months import departures
from sunlight.paths import store
from sunlight.statistics import trend


def estimates():
    """Share of changed emissions in the rise of absorbed sunlight, 2003-2018: (1) pairs of runs with changing
    and with frozen forcing, (2) satellites minus the runs with frozen forcing, (3) satellites minus the
    forecast models whose clouds do not see changing aerosol.
    """
    A = {}
    for m, a, d in [
        (m, a, d) for a in ("fixed", "varying") for m, runs in pairs_of_runs(a).items() for d in runs.values()
    ]:
        y = complete_years(departures(d.arriving - d.reflected))
        if set(range(2003, 2019)) <= set(y.index):
            A.setdefault((m, a), []).append(y)
    E = {k: sum(v) / len(v) for k, v in A.items()}
    Y = complete_years(departures(satellite_months((-90, 90))))

    def slope(s):
        return float(10 * line_through(s)[0][0])

    M = sorted({k[0] for k in E})
    P = {
        m: dict(
            fixed_emissions=slope(E[m, "fixed"]),
            changing_emissions=slope(E[m, "varying"]),
            runs=[len(A[m, "fixed"]), len(A[m, "varying"])],
        )
        for m in M
    }
    v = np.array([p["changing_emissions"] - p["fixed_emissions"] for p in P.values()])
    Z = Y - sum(E[m, "fixed"] for m in M) / len(M)
    F = slopes_by_system()
    R = dict(
        satellites=list(trend(Y.loc[2003:2018])),
        pairs=P,
        pairs_of_runs=[
            float(v.mean()),
            float(stats.t.ppf(0.95, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))),
        ],
        satellites_less_frozen_runs=list(trend(Z.loc[2003:2018])),
        satellites_less_forecasts_first_version=F,
        satellites_less_forecasts={
            k: list(
                trend(
                    complete_years(
                        (
                            departures(satellite_months((-90, 90), sun=s))
                            - sum(
                                departures(forecast_months(m, 2, (-90, 90))) for m in WITHOUT_AEROSOL_CHANGES
                            )
                            / len(WITHOUT_AEROSOL_CHANGES)
                        ).dropna()
                    ).loc[2003:2018]
                )
            )
            for k, s in (("absorbed", True), ("reflected_only", False))
        },
    )
    store("emissions/three_estimates", R)


def older():
    """Four older models given the observed ocean and changing emissions (Raghuraman et al.

    2021, Hodnebrog et al. 2024): share of the satellite trend over 2001-2019, where the shortfall was
    reported, and over 2003-2018.
    """
    A, B = collections.defaultdict(list), collections.defaultdict(list)
    Y = complete_years(satellite_months((-90, 90)))
    for m, runs in pairs_of_runs("varying").items():
        for d in runs.values():
            A[m].append(complete_years(d.arriving - d.reflected))
            B[m].append(complete_years(-d.reflected))
    E = {m: sum(v) / len(v) for m, v in A.items()}
    E = {m: s.dropna() for m, s in E.items()}
    R = dict(
        runs={m: len(v) for m, v in A.items()},
        years={m: [int(s.index[0]), int(s.index[-1])] for m, s in E.items()},
    )
    mean = sum(E[m].reindex(range(2001, 2020)) for m in E) / len(E)
    for a, b in ((2001, 2019), (2003, 2019), (2001, 2018), (2003, 2018)):
        o = Y.loc[a:b]
        q = {m: s.loc[a:b] for m, s in E.items() if s.index[0] <= a and s.index[-1] >= b}
        M = mean.loc[a:b]
        R[f"{a}-{b}"] = dict(
            satellites=trend(o),
            models={m: trend(s)[0] for m, s in q.items()},
            mean=trend(M)[0],
            share=trend(M)[0] / trend(o)[0],
            difference=trend(o - M),
            correlation=float(np.corrcoef(o, M)[0, 1]),
            scatter=float((o - M).std(ddof=1)),
        )
    d = Y - mean
    d = d - d.loc[2003:2018].mean()
    R["left_over_by_year"] = {int(k): float(v) for k, v in d.dropna().items()}
    q = complete_years(satellite_months((-90, 90), sun=False)) - sum(
        sum(v) / len(v) for v in B.values()
    ) / len(B)
    q = q - q.loc[2003:2018].mean()
    R["difference_by_year_reflected"] = {int(k): float(v) for k, v in q.loc[2001:2019].items()}
    R["left_over_by_year_each_model"] = {
        m: {int(k): float(v) for k, v in ((Y - s) - (Y - s).loc[2003:2018].mean()).dropna().items()}
        for m, s in E.items()
    }
    store("emissions/older_models", R)


def forecasts():
    """Month 2 forecasts.

    All centres, and only models whose yearly values follow the satellites (at least 0.6 with trends removed,
    reflected light, globe).
    """
    M = [
        m
        for m in systems()
        if 2 in {int(l) for f in (FOLDER / m).glob("*.nc") for l in xr.open_dataset(f).lead.values}
    ]
    late = (2022, 2023, 2024, 2025)
    K = {
        "absorbed": {},
        "reflected_only": dict(sun=False),
        "absorbed_corrected": dict(corrected=True),
        "reflected_only_corrected": dict(sun=False, corrected=True),
    }
    g = {m: departures(forecast_months(m, 2, BELTS["globe"])) for m in M}
    o = complete_years(departures(satellite_months(BELTS["globe"], sun=False)))
    good = [m for m in M if correlation_without_trends(o, complete_years(g[m])) >= 0.6]
    R = {"usable": good}
    for lab, use in (("all", M), ("usable", good)):
        n = len({CENTRE.get(m, m) for m in use})
        W = {m: 1 / sum(CENTRE.get(k, k) == CENTRE.get(m, m) for k in use) for m in use}
        R[lab] = dict(models=use, centres=n)
        for band, lim in BELTS.items():
            D = g if band == "globe" else {m: departures(forecast_months(m, 2, lim)) for m in use}
            w = pd.Series({m: W[m] for m in use})

            def weighted_mean(G):
                return (G * w).sum(axis=1, min_count=1) / G.notna().mul(w).sum(axis=1)

            x = {}
            for k, kw in K.items():
                S = departures(satellite_months(lim, **kw))
                G = pd.DataFrame({m: complete_years((S - D[m]).dropna()) for m in use})
                Y = weighted_mean(G)
                p, sd, _ = line_through(Y)
                H = weighted_mean(above_own_lines(G))
                a, h = above_line(H, late)[:2]
                per = [above_line(complete_years((S - D[m]).dropna()), late)[0] for m in use]
                F = weighted_mean(pd.DataFrame({m: complete_years(D[m]) for m in use}))
                early = float(Y.loc[2001:2002].mean() - Y.loc[2003:2006].mean())
                x[k] = dict(
                    above_2022_2025=[a, h],
                    from_model_to_model=[min(per), max(per)],
                    years={str(y): above_line(H, (y,))[:2] for y in range(2019, 2026)},
                    slope_2003_2018=float(10 * p[0]),
                    scatter=float(sd),
                    correlation=float(np.corrcoef(complete_years(S).loc[2003:2018], F.loc[2003:2018])[0, 1]),
                    correlation_detrended=correlation_without_trends(complete_years(S), F),
                    change_2002=early,
                    change_2002_half_width=float(1.753 * sd * np.sqrt(1 / 2 + 1 / 4)),
                )
            R[lab][band] = x
    store("emissions/seasonal_forecasts", R)


def slopes_by_system():
    """Trend of the difference satellites minus forecasts in 2003-2018, W m-2 per decade, for every system."""
    globe = BELTS["globe"]
    result = {}
    for name, sun in (("absorbed", True), ("reflected_only", False)):
        planet = departures(satellite_months(globe, sun=sun))
        result[name] = {}
        for system in systems():
            difference = complete_years((planet - departures(forecast_months(system, 2, globe))).dropna())
            result[name][system] = float(10 * line_through(difference.dropna())[0][0])
    return result


STAGES = {"older": older, "forecasts": forecasts, "estimates": estimates}

if __name__ == "__main__":
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
