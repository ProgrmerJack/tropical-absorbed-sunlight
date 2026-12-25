"""Models that know the observed ocean beyond 2021: which follow the satellites until 2018, and what do these leave since?

  test        2003-2018: a model is read beyond 2018 only if its mean follows the satellites (correlation of twelve-month means
              without trends at least 0.7) and the eight new models (at least 0.8) -> test_2003_2018
  beyond      what the satellites show above strength times model since 2019, for models that pass -> beyond_the_ocean
  direct      the same for ECMWF IFS (to 2023) and E3SM 3.0 (to 2022) in several versions -> ecmwf_and_e3sm
  forecasts   the same for seven systems of seasonal forecasts -> seasonal_forecasts
  cam6        CAM6 in the main comparison -> cam6
  more_runs   the main comparison with four runs of MRI-ESM3-4 instead of one -> more_runs_of_mri_esm3

Methods "Models given the observed ocean"; Supplementary Notes 1, 2 and 8.
Reads   data/extract/{amip_longer,cmip7_toa,c3s_toa,droplet_models}, results/series/{cam6_goga,hadgem3_decadal_forecasts,
        learned_models}.json, CERES EBAF
Writes  results/supporting/models_to_2025/*.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd

from sunlight.comparison import beyond_model, share_without_weather
from sunlight.forecasts import (
    WITH_VARYING_SUN,
    WITHOUT_AEROSOL_CHANGES,
    forecast_months,
    satellite_months,
    systems,
)
from sunlight.models import (
    WITHOUT_CHANGES_OF_THE_SUN,
    absorbed_by_runs,
    new_models_as_measured,
    new_models_global,
)
from sunlight.months import TO_2017, departures, yearly
from sunlight.paths import REDUCED, store, supporting
from sunlight.satellites import absorbed_global, satellites_as_measured
from sunlight.statistics import common_swings, trend, window_excess, without_line

# W m-2 by which CERES on NOAA-20 lies below a camera on the same satellite from 2023 on (upper case)
DRIFT = 0.28
WINDOWS = {
    **{str(year): (f"{year}-01", f"{year}-12") for year in range(2019, 2026)},
    "2019-2021": ("2019-01", "2021-12"),
    "2022-2024": ("2022-01", "2024-12"),
    "2022-2025": ("2022-01", "2025-12"),
    "2023-2025": ("2023-01", "2025-12"),
    "2000-05 to 2002-04": ("2000-05", "2002-04"),
    "2019-09 to 2020-05": ("2019-09", "2020-05"),
}
TESTED = (
    "ifs",
    "e3sm3",
    "mri",
    "cam6",
    "parent",
    "era5_25",
    "cbottle",
    "shield",
    "shield2",
    "eam",
    "camulator",
    "hadgem",
)
LABEL = {"ifs": "ECMWF IFS", "e3sm3": "E3SM 3.0"}
READ = ("mri", "era5_25", "parent", "cam6")


def cam6():
    """CAM6, the older model that one learned model copies, in the main comparison: trend of 2003-2018, yearly
    correlation, both departures.
    """

    P, O = satellites_as_measured(), new_models_as_measured()
    X = {k: departures(x, TO_2017) for k, x in absorbed_by_runs("cam6").items()}
    W = {
        "2000-05 to 2002-04": ("2000-05", "2002-04"),
        "2016-11 to 2017-07": ("2016-11", "2017-07"),
        "2019-09 to 2020-05": ("2019-09", "2020-05"),
        "2019-01 to 2020-12": ("2019-01", "2020-12"),
    }
    R = {}

    def years_of_base(series):
        means = yearly(series).loc["2003":"2018"]
        return pd.Series(means.values, means.index.astype(int))

    a = years_of_base(P)

    for n, E in (("eight models", O), ("CAM6", pd.DataFrame(X).mean(axis=1))):
        b = years_of_base(E)
        d = (P - E).dropna()["2000-03":]
        w, u = window_excess(d, W, base=TO_2017), window_excess(E.dropna()["2000-03":], W, base=TO_2017)
        R[n] = dict(
            trend_satellites=list(trend(a))[:2],
            trend_model=list(trend(b))[:2],
            trend_of_the_difference=list(trend(a - b))[:2],
            yearly_correlation=float(np.corrcoef(a, b)[0, 1]),
            without_trends=float(np.corrcoef(without_line(a), without_line(b))[0, 1]),
            planet_minus_model={k: list(v[:2]) for k, v in w.items()},
            model_itself={k: list(v[:2]) for k, v in u.items()},
        )
    R["runs"] = len(X)
    R["last month"] = max(next(iter(X.values())).index)
    store("models_to_2025/cam6", R)


def test():
    """Does a model follow the satellites and the eight new models over 2003-2018?

    Correlation of the swings of twelve-month means; the weather of single runs is estimated from their
    scatter and allowed for.
    """
    P0, O = satellites_as_measured(), new_models_as_measured()
    P = P0
    R = {}
    for n in TESTED:
        X = {k: departures(x, TO_2017) for k, x in absorbed_by_runs(n).items()}
        P = absorbed_global() if n in WITHOUT_CHANGES_OF_THE_SUN else P0
        if not X:
            continue
        E = pd.DataFrame(X).mean(axis=1)
        a, b = common_swings(E, P), common_swings(E, O)
        single = [common_swings(x, P)["correlation"] for x in X.values()]
        lam, rel = share_without_weather(X)
        ca, cb = (float(q["correlation"] / np.sqrt(lam)) for q in (a, b))
        ok = len(X) > 1 and ca >= 0.7 and cb >= 0.8
        R[LABEL.get(n, n)] = dict(
            members=len(X),
            against_satellites=a,
            against_eight_models=b,
            single_members_against_satellites=single,
            share_that_is_no_weather=lam,
            corrected=[ca, cb],
            strength=a["slope"] / lam,
            close_enough=bool(ok),
            close_enough_without_correction=bool(a["correlation"] >= 0.7 and b["correlation"] >= 0.8),
        )
    store("models_to_2025/test_2003_2018", R)


def beyond():
    """What the satellites show beyond the models that follow them closely enough, with variants."""
    G = supporting("models_to_2025/test_2003_2018")
    P = satellites_as_measured()
    R = {}
    for n in READ:
        if not G.get(n, {}).get("close_enough"):
            continue
        P = absorbed_global() if n in WITHOUT_CHANGES_OF_THE_SUN else satellites_as_measured()
        Q = P.copy()
        Q[Q.index >= "2023-01"] -= DRIFT
        X = {k: departures(x, TO_2017) for k, x in absorbed_by_runs(n).items()}
        E = pd.DataFrame(X).mean(axis=1)
        C = share_without_weather(X)
        V = {
            "planet above its ocean": beyond_model(P, E, WINDOWS, no_weather=C),
            "with the drift of the newest instrument taken out": beyond_model(Q, E, WINDOWS, no_weather=C),
            "with the drift less its vapour part (0.22)": beyond_model(
                P - 0.22 * (P.index >= "2023-01"), E, WINDOWS, no_weather=C
            ),
            "strength 1": beyond_model(P, E, WINDOWS, strength=1.0),
            "without a steady trend": beyond_model(P, E, WINDOWS, line=False, no_weather=C),
        }
        R[n] = {k: dict(strength=[v[1], v[2]], windows=v[0]) for k, v in V.items()}
    store("models_to_2025/beyond_the_ocean", R)


def direct():
    """ECMWF IFS and E3SM 3.0: what is left with the strength fitted, with strength 1, without the line, and
    as measured.
    """

    R = {}
    G = supporting("models_to_2025/test_2003_2018")
    P = absorbed_global()
    O = new_models_global()
    O = sum(O.values()) / len(O)
    for n, last in (("ifs", "2023-12"), ("e3sm3", "2022-12")):
        X = {k: departures(x) for k, x in absorbed_by_runs(n).items()}
        E = pd.DataFrame(X).mean(axis=1)[:last]
        C = share_without_weather({k: departures(x, TO_2017) for k, x in absorbed_by_runs(n).items()})
        W = {
            k: v
            for k, v in {
                **{str(y): (f"{y}-01", f"{y}-12") for y in range(2019, 2024)},
                "2019-2021": ("2019-01", "2021-12"),
                "2022-2023": ("2022-01", "2023-12"),
                "2019 to the end": ("2019-01", last),
            }.items()
            if v[1] <= last
        }
        new = 0.10 * (P.index >= "2023-01")

        def remainder(s, **k):
            return beyond_model(s, E, W, no_weather=C, **k)

        V = {
            "strength fitted": remainder(P - new),
            "strength 1": beyond_model(P - new, E, W, strength=1.0),
            "without the line": remainder(P - new, line=False),
            "as measured": remainder(P),
        }

        R[LABEL[n]] = dict(
            runs=len(X),
            test_2003_2018=G.get(LABEL[n]),
            readings={k: dict(strength=[float(v[1]), float(v[2])], windows=v[0]) for k, v in V.items()},
            yearly=dict(model=yearly(E).to_dict(), planet=yearly(P[:last]).to_dict()),
        )
    store("models_to_2025/ecmwf_and_e3sm", R)


def forecasts():
    """Seven systems of seasonal forecasts, second month.

    Their means hold 10 to 155 members: no correction for weather.
    """

    globe = (-90, 90)
    plain, sunny = (departures(satellite_months(globe, sun=k), TO_2017) for k in (False, True))
    O = new_models_as_measured()
    R = {}
    for c in systems():
        x = forecast_months(c, 2, globe).dropna()
        E = departures(x, TO_2017)
        P = sunny if c in WITH_VARYING_SUN else plain
        Q = P.copy()
        Q[Q.index >= "2023-01"] -= DRIFT
        a, b = common_swings(E, P), common_swings(E, O)
        W = {k: v for k, v in WINDOWS.items() if v[0] >= x.index[0]}
        V = {
            "planet above its ocean": beyond_model(P, E, W),
            "with the drift of the newest instrument taken out": beyond_model(Q, E, W),
            "strength 1": beyond_model(P, E, W, strength=1.0),
        }
        ok = a["correlation"] >= 0.7 and b["correlation"] >= 0.8
        R[c] = dict(
            first=x.index[0],
            last=x.index[-1],
            correlation=[a["correlation"], b["correlation"]],
            close_enough=bool(ok),
            aerosol_fixed=c in WITHOUT_AEROSOL_CHANGES,
            **{k: dict(strength=[v[1], v[2]], windows=v[0]) for k, v in V.items()},
        )

    store("models_to_2025/seasonal_forecasts", R)


def more_runs():
    """The main comparison has one run of MRI-ESM3-4; three more came later. What do the satellites less the
    eight models look like with all four? Their boxes reach from 60 S to 60 N; the difference of the mean of
    the four from the first run is added there.
    """

    P, N = absorbed_global(), new_models_global()
    O = sum(N.values()) / len(N)
    la = np.repeat(np.arange(-57.5, 60, 5), 72)
    w = np.cos(np.deg2rad(la))
    w = w / w.sum() * np.sin(np.deg2rad(60))
    R = {}
    for r in range(1, 5):
        z = np.load(
            REDUCED
            / f"droplet_models/rsut_tavg-u-hxy-u_mon_glb_g208_MRI-ESM3-4_amip_r{r}i1p1f1_197901-202112.npz"
        )
        R[r] = departures(pd.Series(-(np.nan_to_num(z["all"]) * w).sum(1), z["months"].astype(str)))
    R = pd.DataFrame(R)
    add = (R.mean(axis=1) - R[1]) / len(N)

    def years_of_base(x):
        return yearly(x)["2003":"2018"]

    def line_of_base(v):
        return np.polyfit(np.arange(16), v.values, 1)

    def detrended(v):
        return v - np.polyval(line_of_base(v), np.arange(16))

    J = {}
    for n, x in (("one run", O), ("four runs", (O + add.reindex(O.index)).dropna())):
        d = (P - x).dropna()
        J[n] = dict(
            trend_of_the_difference=float(10 * line_of_base(years_of_base(d))[0]),
            correlation=float(np.corrcoef(years_of_base(P), years_of_base(x))[0, 1]),
            without_trends=float(np.corrcoef(detrended(years_of_base(P)), detrended(years_of_base(x)))[0, 1]),
            difference_2019_2021=float(yearly(d)["2019":"2021"].mean()),
        )
    J["largest change of a yearly mean of the eight models, 2003-2021"] = float(
        yearly(add)["2003":"2021"].abs().max()
    )
    J["trend 2003-2018 by run, 60 S-60 N"] = {r: float(10 * line_of_base(years_of_base(R[r]))[0]) for r in R}
    store("models_to_2025/more_runs_of_mri_esm3", J)


STAGES = {
    "test": test,
    "beyond": beyond,
    "direct": direct,
    "forecasts": forecasts,
    "cam6": cam6,
    "more_runs": more_runs,
}

if __name__ == "__main__":
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
