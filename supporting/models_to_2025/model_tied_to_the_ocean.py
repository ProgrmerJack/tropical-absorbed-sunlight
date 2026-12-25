"""MRI-ESM2-0, a coupled model whose ocean is tied to the observed one, against the satellites to 2025 (Extended Data Fig. 1).

Ten assimilation runs in two parts, to December 2019 and from November 2020. Reflected sunlight alone is compared as well,
because the sun of the model is a projection after 2014 (Supplementary Note 8).

  belts     globe and belts of latitude, by year and season -> model_tied_to_the_ocean.json
  tropics   what is left between 30 S and 30 N and beyond (Supplementary Note 9) -> model_tied_to_the_ocean_tropics.json

Reads   data/extract/cmip7_toa/assim-to-2019 and assim-from-2020, results/series/estimated_drift_of_noaa20.csv, CERES EBAF
Writes  results/supporting/models_to_2025/*.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import xarray as xr

from sunlight.forecasts import (
    BELTS,
    above_line,
    belt_mean,
    complete_years,
    correlation_without_trends,
    line_through,
    satellite_months,
)
from sunlight.months import departures, mean_of
from sunlight.paths import CERES, NEW_MODELS, store
from sunlight.satellites import months_of
from sunlight.yearly import belt_of_model


def complete_seasons(s):
    """Means of complete seasons, December with the year that follows."""
    k = [f"{int(i[:4]) + (i[5:] == '12')}-{'DMJS'[(int(i[5:]) % 12) // 3]}" for i in s.index]
    g = s.groupby(k)
    return g.mean()[g.count() == 3]


def belt_of_run(exp, model, variant, var, lim):
    """Monthly means between two latitudes of the mean of the ten runs."""
    f = NEW_MODELS / exp / (f"{model}__rsdt.nc" if var == "rsdt" else f"{model}__{variant}__{var}.nc")
    return belt_of_model(xr.open_dataset(f), var, lim) if f.exists() else None


def belts_against_satellites():
    """Coupled model with an observed ocean, 10 runs, 2000-01..2019-12 and 2020-11..2025-12, against the
    satellites.
    """

    V = sorted(
        {f.stem.split("__")[1] for f in (NEW_MODELS / "assim-to-2019").glob("*__rsut.nc")}
        & {f.stem.split("__")[1] for f in (NEW_MODELS / "assim-from-2020").glob("*__rsut.nc")}
    )
    R = {"runs": V}
    for band, lim in BELTS.items():

        def both_parts(v, var):
            return pd.concat(
                [
                    belt_of_run("assim-to-2019", "MRI-ESM2-0", v, var, lim),
                    belt_of_run("assim-from-2020", "MRI-ESM2-0", v, var, lim),
                ]
            ).sort_index()

        I = both_parts(None, "rsdt")
        D = {v: departures(I - both_parts(v, "rsut")) for v in V}
        m = sum(D.values()) / len(D)
        S = departures(satellite_months(lim))
        Y = complete_years((S - m).dropna())
        p, sd, _ = line_through(Y)
        q = complete_seasons((S - m).dropna())
        x = dict(
            yearly={int(k): float(v) for k, v in Y.items()},
            slope_2003_2018=float(10 * p[0]),
            scatter=sd,
            r_detrended=correlation_without_trends(complete_years(S), complete_years(m)),
            r_raw=float(
                np.corrcoef(complete_years(S).loc[2003:2018], complete_years(m).loc[2003:2018])[0, 1]
            ),
            above_line={
                k: above_line(Y, v)
                for k, v in {
                    "2019": (2019,),
                    "2021": (2021,),
                    "2022-2025": (2022, 2023, 2024, 2025),
                    "2021-2025": (2021, 2022, 2023, 2024, 2025),
                }.items()
            },
            above_mean={int(y): float(Y[y] - Y.loc[2003:2018].mean()) for y in Y.index if y >= 2019},
            sd_2003_2018=float(Y.loc[2003:2018].std(ddof=1)),
            run_noise=float(
                np.std([complete_years(d - m).values for d in D.values()]) * np.sqrt(len(D) / (len(D) - 1))
            ),
            seasons={k: float(v) for k, v in q.items() if k >= "2018"},
            model_yearly={int(k): float(v) for k, v in complete_years(m).items()},
            satellites_yearly={int(k): float(v) for k, v in complete_years(S).items()},
        )
        if band == "globe":  # reflected light alone: the model's sun after 2014 is a projection
            e = xr.open_dataset(CERES)
            z = -belt_mean(e.toa_sw_all_mon.mean("lon").values.astype(float), e.lat.values, lim)
            r = pd.Series(z, [str(t)[:7] for t in e.time.values])
            n20 = satellite_months(lim, True) - satellite_months(lim)
            mr = sum(departures(-both_parts(v, "rsut")) for v in V) / len(V)
            x["reflected_only"] = {}
            for lab, sat in (("published", r), ("corrected", r + n20.reindex(r.index).fillna(0.0))):
                Q = complete_years((departures(sat) - mr).dropna())
                x["reflected_only"][lab] = dict(
                    explained_2022_2025=[
                        float(complete_years(mr).loc[2022:2025].mean()),
                        float(complete_years(departures(sat)).loc[2022:2025].mean()),
                    ],
                    yearly={int(k): float(v) for k, v in Q.items()},
                    slope_2003_2018=float(10 * line_through(Q)[0][0]),
                    scatter=line_through(Q)[1],
                    above_line={
                        k: above_line(Q, v)
                        for k, v in {
                            "2019-2025": (2019, 2021, 2022, 2023, 2024, 2025),
                            "2022-2025": (2022, 2023, 2024, 2025),
                        }.items()
                    },
                    above_mean={
                        k: float(Q.loc[v].mean() - Q.loc[2003:2018].mean())
                        for k, v in {
                            "2019-2025": [2019, 2021, 2022, 2023, 2024, 2025],
                            "2022-2025": [2022, 2023, 2024, 2025],
                        }.items()
                    },
                )
        if band == "globe":
            Z = complete_years((departures(satellite_months(lim, True)) - m).dropna())
            x["corrected"] = dict(
                yearly={int(k): float(v) for k, v in Z.items()},
                above_line={"2022-2025": above_line(Z, (2022, 2023, 2024, 2025))},
            )
        R[band] = x
    store("models_to_2025/model_tied_to_the_ocean", R)


def tropics():
    """What the satellites show beyond the mean of the runs, tropics and beyond as parts of the global mean,
    no line removed.
    """

    def belts(latitude, zonal, months):
        weights = np.cos(np.deg2rad(latitude))
        inside = np.abs(latitude) < 30
        parts = {"tropics": inside, "beyond_30": ~inside}
        columns = {name: zonal[:, rows] @ weights[rows] / weights.sum() for name, rows in parts.items()}
        return pd.DataFrame(columns, months)

    folders = [NEW_MODELS / name for name in ("assim-to-2019", "assim-from-2020")]
    parts = []
    for folder in folders:
        runs = [xr.open_dataset(path) for path in sorted(folder.glob("*__rsut.nc"))]
        zonal = np.mean([run.rsut.values for run in runs], 0)
        parts.append(belts(runs[0].lat.values, zonal, runs[0].month.values.astype(str)))
    model = pd.concat(parts)
    record = xr.open_dataset(CERES)
    zonal = record.toa_sw_all_mon.mean("lon").values.astype(float)
    satellites = belts(record.lat.values, zonal, months_of(record))
    result = {}
    for belt in ("tropics", "beyond_30"):
        difference = (departures(-satellites[belt]) - departures(-model[belt])).dropna()
        result[belt] = {
            "2019-2021": mean_of(difference, ("2019-01", "2021-12")),
            "2022-2025": mean_of(difference, ("2022-01", "2025-12")),
        }
    store("models_to_2025/model_tied_to_the_ocean_tropics", result)


STAGES = {"belts": belts_against_satellites, "tropics": tropics}

if __name__ == "__main__":
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
