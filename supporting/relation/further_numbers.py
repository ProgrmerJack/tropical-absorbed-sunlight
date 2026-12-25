"""Numbers of the text that follow in a line or two from other results.

Trend of 2001-2025 and energy imbalance; the rest with another strength of the relation or with emissions as a straight line; the
models run directly with fixed emissions; the peak of 2019-2020 in Terra and in Aqua alone; the growth of the forcing by carbon
dioxide since 2016.

Reads   results/ocean_and_budget/months.csv, results/supporting/departures/by_year.json, results/series/pairs_of_runs.csv,
        data/extract/{ssf1deg_terra,ssf1deg_aqua,ssf1deg_aqua_sw,cmip7_toa}, data/raw/igcc2025, ocean and teachers as analysis/02,
        CERES EBAF
Writes  results/supporting/relation/further_numbers.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import xarray as xr

from sunlight.budget import budget_months
from sunlight.comparison import beyond_model
from sunlight.emissions import assessed_forcing
from sunlight.models import (
    absorbed_by_runs,
    new_models_as_measured,
    pairs_of_runs,
    teachers_global,
)
from sunlight.months import departures, yearly
from sunlight.ocean import predictors
from sunlight.paths import CERES, REDUCED, store, supporting
from sunlight.relation import learn
from sunlight.satellites import satellites_as_measured, under_constant_sun
from sunlight.statistics import trend, window_excess
from sunlight.yearly import satellite_years

WINDOWS = {
    **{str(year): (f"{year}-01", f"{year}-12") for year in range(2019, 2026)},
    "2019-2021": ("2019-01", "2021-12"),
    "2022-2024": ("2022-01", "2024-12"),
    "2022-2025": ("2022-01", "2025-12"),
    "2023-2025": ("2023-01", "2025-12"),
    "2019-09 to 2020-05": ("2019-09", "2020-05"),
}
LINE = (0.33, 0.10)  # part of the changed emissions, W m-2 per decade, and its half-width


def main():
    R = {}
    e = xr.open_dataset(CERES)
    m = [str(t)[:7] for t in e.time.values]
    g = {k: pd.Series(e[v].values.astype(float), m) for k, v in dict(net="gtoa_net_all_mon").items()}

    R["trend_absorbed_2001_2025"] = list(trend(satellite_years(2001, 2025).absorbed))
    N = yearly(g["net"]["2001-01":"2025-12"])
    R["imbalance"] = {
        f"{i}-{j}": float(N[str(i) : str(j)].mean()) for i, j in ((2003, 2018), (2019, 2025), (2022, 2025))
    }
    carbon_dioxide = assessed_forcing("CO2")
    R["forcing_by_carbon_dioxide_2016_to_2025"] = float(carbon_dioxide[2025] - carbon_dioxide[2016])
    D = budget_months()
    D.index = D.index.astype(str)
    D = D[:"2025-12"]
    W = {**{k: WINDOWS[k] for k in ("2019-2021", "2022-2025")}, "2019-2025": ("2019-01", "2025-12")}
    n = pd.Series([(int(i[:4]) + (int(i[5:]) - 0.5) / 12 - 2011) / 10 for i in D.index], D.index)
    line = 0.32 * n

    def means_of_windows(q):
        return {k: float(q[i:j].mean()) for k, (i, j) in W.items()}

    _, s_, ds = beyond_model(D.satellites - D.emissions, D.ocean, W, line=False)
    R["strength_fitted_2003_2018"] = [float(s_), float(ds)]
    R["rest"] = {
        "main version": means_of_windows(D.rest),
        "strength fitted": means_of_windows(D.satellites - D.emissions - s_ * D.ocean),
        "emissions as a line": means_of_windows(D.satellites - D.ocean - line),
        "emissions as a line, without 0.28 of the newest instrument": means_of_windows(
            D.satellites - D.ocean - line - 0.28 * (D.index >= "2023-01")
        ),
    }
    R["emissions_as_a_line"] = means_of_windows(line)
    v = beyond_model(satellites_as_measured(), new_models_as_measured(), {"2019-2021": W["2019-2021"]})
    R["eight_new_models_2019_2021"] = dict(rest=v[0]["2019-2021"], strength=[float(v[1]), float(v[2])])
    M = pd.DataFrame({k: departures(x) for k, x in absorbed_by_runs("mri").items()}).mean(axis=1)
    P = departures(satellites_as_measured())
    R["mri_without_fit"] = {
        k: list(map(float, u[:2]))
        for k, u in window_excess(
            (P - M).dropna(), {k: W[k] for k in ("2019-2021", "2022-2025", "2019-2025")}, line=False
        ).items()
    }
    pairs = {}
    for k in ("AM4", "CESM2", "HadGEM3", "NorESM2"):
        x = {}
        for w in ("fixed", "varying"):
            L = list(pairs_of_runs(w)[k].values())
            x[w] = sum(departures(under_constant_sun(z.reflected, z.arriving)) for z in L) / len(L)
        pairs[k] = yearly(x["varying"] - x["fixed"])
        z = yearly(x["fixed"])["2001":"2019"]
        R.setdefault("strength_run_directly_2001_2019", {})[k] = float(
            np.polyfit(yearly(D.ocean)[z.index], z.values, 1)[0]
        )
    k = float(np.mean(list(R["strength_run_directly_2001_2019"].values())))
    R["strength_run_directly_2001_2019"]["mean"] = k
    R["rest"]["strength of the four models run directly"] = means_of_windows(
        D.satellites - D.emissions - k * D.ocean
    )
    T_ = pd.DataFrame(dict(teachers_global())).mean(axis=1)
    u = yearly(learn(predictors()[:"2014-12"], T_)[2])
    v = yearly(T_)[u.index]
    f = np.polyfit(u.values, v.values, 1)
    r = v.values - np.polyval(f, u.values)
    R["teachers_on_the_relation_left_out_years"] = [
        float(f[0]),
        float(1.645 * np.sqrt(r @ r / (len(r) - 2) / ((u - u.mean()) ** 2).sum())),
    ]
    y = pd.DataFrame(pairs).loc["2001":"2019"].mean(axis=1)
    c = yearly(D.emissions).reindex(y.index)
    l = pd.Series([0.32 * (int(i) + 0.5 - 2011) / 10 for i in y.index], y.index)
    R["emissions_in_the_pairs"] = dict(
        by_year=y.to_dict(),
        rms_to_the_line=float(np.sqrt(((y - l) ** 2).mean())),
        rms_to_the_assessed_course=float(np.sqrt(((y - c) ** 2).mean())),
    )
    w9 = {"2019-09 to 2020-05": ("2019-09", "2020-05")}
    la = np.arange(-59.5, 60)
    T = {
        "CERES CERES": pd.Series(
            ((e.toa_sw_all_mon.sel(lat=slice(-60, 60)).mean("lon").values) @ np.cos(np.deg2rad(la)))
            / np.cos(np.deg2rad(la)).sum(),
            m,
        )
    }

    def month_and_mean(f):
        d = xr.open_dataset(f).squeeze()
        z = d.all_toa_sw_reg.values
        z = z[30:150] if z.shape[0] == 180 else z
        return f.stem[-6:-2] + "-" + f.stem[-2:], float(
            np.nanmean(z, 1) @ np.cos(np.deg2rad(la)) / np.cos(np.deg2rad(la)).sum()
        )

    for k, F in {"Terra": ["ssf1deg_terra"], "Aqua": ["ssf1deg_aqua", "ssf1deg_aqua_sw"]}.items():
        z = {}
        [z.setdefault(*month_and_mean(f)) for d in F for f in sorted((REDUCED / d).glob("*.nc"))]
        T[k] = pd.Series(z).sort_index()
    R["peak_by_instrument_60S_60N"] = {
        k: list(
            map(
                float,
                window_excess(-x["2003-07":"2020-05"], w9, base=("2003-07", "2017-12"))["2019-09 to 2020-05"][
                    :2
                ],
            )
        )
        for k, x in T.items()
    }
    z = supporting("departures/by_year")["misr"]["yearly"]
    R["year_2019_on_the_cells_of_misr_minus_models"] = {k: v["2019"] for k, v in z.items()}
    store("relation/further_numbers", R)


if __name__ == "__main__":
    main()
