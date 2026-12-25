"""Does the darkening of 2003-2018 tell how strongly clouds respond to warming?

  models   trend of models given the observed ocean against their response to an abrupt fourfold rise of CO2 (Extended Data Fig. 8a)
           -> response_to_warming
  planet   by how much may the response of the planet exceed that of the models? -> response_of_the_planet

Methods "Climate sensitivity and the full record"; Supplementary Note 32.
Reads   data/extract/{cmip7_toa,cmip7_ecs,cmip7_future}, data/raw/{hadcrut5,gistemp,zelinka_ecs}, results/series/cmip6_abrupt_4xco2.json,
        results/supporting/{emissions/older_models,climate_sensitivity/outlook}.json, CERES EBAF
Writes  results/supporting/climate_sensitivity/response_to_warming.json, response_of_the_planet.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import collections
import json

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

from sunlight.paths import RAW, REDUCED, SERIES, store, supporting
from sunlight.statistics import trend
from sunlight.yearly import model_years, satellite_years

CALIBRATION = 0.10  # allowance for the calibration of the satellites, W m-2 per decade (90 %)


def temperature(a=None, b=None):
    """Yearly global surface temperature, two records."""
    H = pd.read_csv(
        RAW / "hadcrut5/HadCRUT.5.1.0.0.analysis.summary_series.global.annual.csv", index_col=0
    ).iloc[:, 0]
    G = pd.to_numeric(
        pd.read_csv(RAW / "gistemp/GLB.Ts+dSST.csv", skiprows=1, index_col=0)["J-D"], errors="coerce"
    )
    return {"HadCRUT5": H.loc[a:b].astype(float), "GISTEMP": G.loc[a:b].astype(float)}


def climate_sensitivity(model):
    """Equilibrium climate sensitivity of a new model: net flux against warming, years 1-150 after an abrupt
    fourfold CO2, less the control run; half of the intercept.
    """
    E, F = REDUCED / "cmip7_ecs", REDUCED / "cmip7_future/abrupt-4xCO2"

    def first_file(d, v):
        return next(
            iter(sorted(d.glob(f"{model}__rsdt.nc" if v == "rsdt" else f"{model}__r*__{v}.nc"))), None
        )

    def complete_years_of(f, v):
        d = xr.open_dataset(f)
        s = pd.Series(d[v + "_global"].values, d.month.values.astype(str))
        g = s.groupby(s.index.str[:4])
        return g.mean()[g.count() == 12].values

    V = ("rsut", "rlut", "tas", "rsdt")
    c, x = (
        {v: first_file(E / "piControl", v) for v in V},
        {v: first_file(E / "abrupt-4xCO2" if v == "rlut" else F, v) for v in V},
    )
    if None in (*c.values(), *x.values()):
        return None
    C, A = (
        {v: complete_years_of(f, v) for v, f in c.items()},
        {v: complete_years_of(f, v) for v, f in x.items()},
    )
    n = min(150, *(len(A[v]) for v in V[:3]))
    q, p = np.polyfit(
        A["tas"][:n] - C["tas"].mean(),
        (A["rsdt"].mean() - A["rsut"][:n] - A["rlut"][:n])
        - (C["rsdt"].mean() - C["rsut"].mean() - C["rlut"].mean()),
        1,
    )
    return float(-p / q / 2)


def trend_against_sensitivity(a=2003, b=2018):
    """Trend of absorbed sunlight 2003-2018 of models given the observed ocean, against their own response to
    an abrupt rise of CO2. The planet counts as one more model: the response at which the line through the
    models meets the satellites has a range that holds the scatter of the models, of the line and of the
    satellites.
    """
    H = json.loads((SERIES / "cmip6_abrupt_4xco2.json").read_text())

    def both_slopes(A, T):
        return [float(np.polyfit(T, A, 1)[0]), float(np.polyfit(T[20:], A[20:], 1)[0])]

    L = {m: both_slopes(np.mean(x["rsdt"]) - np.array(x["rsut"]), np.array(x["tas"])) for m, x in H.items()}
    new = supporting("climate_sensitivity/outlook")["medium"]["models"]
    L |= {model: entry["response"][:2] for model, entry in new.items() if "response" in entry}
    A = collections.defaultdict(list)
    for q in ("amip", "ceresmip-amip"):
        for (m, _), d in model_years(q).items():
            A[m].append(trend(d.absorbed.loc[a:b])[0])
    T = {m: float(np.mean(v)) for m, v in A.items()}
    old = supporting("emissions/older_models")["2003-2018"]["models"]
    obs = trend(satellite_years(2001, 2021).absorbed.loc[a:b])[0]
    rows = [
        ("ACCESS-ESM1-6",) * 2,
        ("CanESM5-1",) * 2,
        ("ICON-XPP-1-1",) * 2,
        ("UKCM2-0-LL",) * 2,
        ("UKESM1-3-LL",) * 2,
        ("GFDL AM4", "GFDL-CM4"),
        ("CESM2", "CESM2"),
        ("NorESM2", "NorESM2-MM"),
        ("HadGEM3", "HadGEM3-GC31-LL"),
    ]
    Y = {
        n: (T[n] if n in T else np.mean([T["GFDL-CM4"], old["AM4"]]) if n == "GFDL AM4" else old[n])
        for n, _ in rows
    }
    centre = {"UKCM2-0-LL": "UK", "UKESM1-3-LL": "UK", "HadGEM3": "UK"}
    warm = {k: trend(v)[0] for k, v in temperature(a, b).items()}
    so = float(np.hypot(0.11, CALIBRATION) / 1.645)
    rng = np.random.default_rng(179)

    def meet_the_satellites(names, j=0, x=None):
        x = np.array([L[k][j] for n, k in rows if n in names]) if x is None else x
        y = np.array([Y[n] for n, _ in rows if n in names])
        n = len(x)
        q, p = np.polyfit(x, y, 1)
        s = np.sqrt(((y - p - q * x) ** 2).sum() / (n - 2))
        sx = ((x - x.mean()) ** 2).sum()
        t = stats.t.ppf(0.95, n - 2)
        z = rng.standard_t(n - 2, (4000, 2))
        D = (obs + rng.normal(0, so, 4000) - (y.mean() + z[:, 0] * s * np.sqrt(1 + 1 / n))) / np.where(
            np.abs(k_ := q + z[:, 1] * s / np.sqrt(sx)) > 0.02, k_, np.nan
        ) + x.mean()
        return dict(
            models=n,
            slope=[float(q), float(t * s / np.sqrt(sx))],
            scatter=float(s),
            correlation=float(np.corrcoef(x, y)[0, 1]),
            implied=float((obs - p) / q),
            range90=[float(v) for v in np.nanpercentile(D, [5, 95])],
        )

    N = [n for n, _ in rows]
    R = dict(
        observed=obs,
        warming=warm,
        rows={n: dict(response=L[k][0], response_21_150=L[k][1], trend=float(Y[n])) for n, k in rows},
        all=meet_the_satellites(N),
        years_21_150=meet_the_satellites(N, 1),
        without={n: meet_the_satellites([m for m in N if m != n]) for n in N},
    )
    c = collections.defaultdict(list)
    [c[centre.get(n, n)].append((L[k][0], Y[n])) for n, k in rows]
    v = np.array([np.mean(q, 0) for q in c.values()])
    Y2 = dict(Y)
    Y.clear()
    Y.update({n: float(q) for n, q in zip([r_[0] for r_ in rows[: len(v)]], v[:, 1])})
    R["one_vote_per_centre"] = meet_the_satellites([r_[0] for r_ in rows[: len(v)]], x=v[:, 0])
    Y.clear()
    Y.update(Y2)
    Z = json.loads((RAW / "zelinka_ecs/cmip56_forcing_feedback_ecs.json").read_text())["CMIP6"]

    def published_sensitivity(m):
        return float(np.mean([v["ECS"] for v in Z[m].values()]))

    S = {
        "ICON-XPP-1-1": 2.47,
        "NorESM2": published_sensitivity("NorESM2-LM"),
        "CanESM5-1": published_sensitivity("CanESM5"),
        "GFDL AM4": published_sensitivity("GFDL-CM4"),
        "CESM2": published_sensitivity("CESM2"),
        "HadGEM3": published_sensitivity("HadGEM3-GC31-LL"),
        **{m: climate_sensitivity(m) for m in ("ACCESS-ESM1-6", "UKCM2-0-LL", "UKESM1-3-LL")},
    }  # ICON: Mueller et al. 2025, doi:10.5194/gmd-18-9385-2025; CanESM5-1: value of CanESM5
    R["sensitivity"] = S
    R["trend_against_sensitivity"] = meet_the_satellites(N, x=np.array([S[n] for n in N]))
    w_ = float(np.mean(list(warm.values())))
    y_ = np.array([Y[n] for n in N])
    l_ = np.array([v["response"] for v in R["rows"].values()])
    e_ = y_ - w_ * l_
    R["slope_fixed_to_the_warming"] = dict(
        implied=float((obs - e_.mean()) / w_),
        half_width=float(
            stats.t.ppf(0.95, len(N) - 1) * np.sqrt((e_.std(ddof=1) ** 2) * (1 + 1 / len(N)) + so**2) / w_
        ),
    )

    m = np.array([v["response"] for v in R["rows"].values()])
    store("climate_sensitivity/response_to_warming", R)


def response_of_the_planet():
    """How much more strongly than in the models may absorbed sunlight respond to warming (2003-2018), and how
    much does the shortfall of 2001-2021 need?
    """
    T = temperature()
    H, G = T["HadCRUT5"], T["GISTEMP"]
    M = collections.defaultdict(list)
    O = satellite_years(2001, 2021).absorbed
    for e in ("amip", "ceresmip-amip"):
        for (m, _), d in model_years(e).items():
            M[m].append(d.absorbed)
    E = {m: sum(v) / len(v) for m, v in M.items()}
    D = O - sum(E.values()) / len(E)
    R = {}

    def slope_and_half_width(y, t):  # least squares, residual lag-1 correlation counted when positive
        x = t.values - t.values.mean()
        b = float((x * (y.values - y.values.mean())).sum() / (x**2).sum())
        r = y.values - y.values.mean() - b * x
        a = max(0.0, np.corrcoef(r[1:], r[:-1])[0, 1])
        return [
            b,
            float(
                stats.t.ppf(0.95, len(x) - 2)
                * np.sqrt((r**2).sum() / (len(x) - 2) / (x**2).sum() * (1 + a) / (1 - a))
            ),
        ]

    for n, T in (("HadCRUT5", H), ("GISTEMP", G)):
        d, t = D.loc[2003:2018], T.loc[2003:2018]
        w, g = trend(t)[0], trend(d)
        W, S = trend(T.loc[2001:2021])[0], trend(D.loc[2001:2021])
        R[n] = dict(
            warming_2003_2018=trend(t),
            a_ratio_of_trends=[g[0] / w, g[1] / w],
            b_slope_of_years=slope_and_half_width(d, t),
            needed_for_shortfall_2001_2021=[S[0] / W, S[1] / W],
            warming_2001_2021=trend(T.loc[2001:2021]),
            satellites_slope=slope_and_half_width(O.loc[2003:2018], t),
            models_slope=slope_and_half_width((O - D).loc[2003:2018], t),
            per_model_b={m: slope_and_half_width((O - v).loc[2003:2018], t)[0] for m, v in E.items()},
        )
    store("climate_sensitivity/response_of_the_planet", R)


STAGES = {"models": trend_against_sensitivity, "planet": response_of_the_planet}

if __name__ == "__main__":
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
