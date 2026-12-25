"""Ten runs of the ECMWF model over the observed ocean to 2023: heat, net gain, maps, and the date of the change.

  heat    satellites less model for sunlight, outgoing heat and their sum -> heat_and_net_gain (Supplementary Notes 16, 31)
  maps    do the maps of 2019-2021 and of 2022-2023 agree better than chance? -> maps_of_two_periods (Note 9)
  dates   a step in one year or a rise after one year, in the yearly remainder of script 03 -> step_or_rise (Note 10)

Reads   data/extract/amip_longer/{ifs_r*.npz,ifsfield_mtnlwrf.npz}, results/tropics/months.csv, CERES EBAF
Writes  results/supporting/tropics/*.json
Usage   python supporting/tropics/against_ecmwf_runs.py [heat] [maps] [dates]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sunlight.budget import tropics_months
from sunlight.grids import AREA, BELTS, LATITUDES, belt_part
from sunlight.models import absorbed_by_runs, runs_on_boxes
from sunlight.months import BASE, departures, departures_of_fields, yearly
from sunlight.paths import CERES, OVER_OBSERVED_OCEAN, store
from sunlight.satellites import (
    absorbed_boxes,
    absorbed_global,
    ceres_global,
    five_degree_means,
)
from sunlight.statistics import correlation, describe_years, excess, slope_per_decade, without_line

LAST = "2023-12"
WINDOWS = {
    "2019-2021": ("2019-01", "2021-12"),
    "2022-2023": ("2022-01", "2023-12"),
    "2019-2023": ("2019-01", "2023-12"),
    **{str(year): (f"{year}-01", f"{year}-12") for year in range(2019, 2024)},
}


def heat():
    """Heat counts as a gain when less of it leaves."""
    stored = np.load(OVER_OBSERVED_OCEAN / "ifsfield_mtnlwrf.npz")
    months = stored["months"].astype(str)
    satellites = {
        "sunlight": absorbed_global(),
        "heat": departures(-ceres_global("gtoa_lw_all_mon")),
    }
    model = {
        "sunlight": departures(pd.DataFrame(absorbed_by_runs("ifs")).mean(axis=1)),
        "heat": departures(pd.Series(stored["globe"].mean(0), months)),
    }
    for series in (satellites, model):
        series["net gain"] = series["sunlight"] + series["heat"]
    result = {"globe": {}}
    for name in satellites:
        result["globe"][name] = excess((satellites[name] - model[name])["2000-03":LAST], WINDOWS)

    # The same for the tropics and beyond, as parts of the global mean.
    planet_months, sunlight = absorbed_boxes()
    record = xr.open_dataset(CERES)
    outgoing = five_degree_means(record.toa_lw_all_mon.values.astype("f8"))
    model_months, runs = runs_on_boxes("ifs")
    fields = {
        "sunlight": (sunlight, np.mean(runs, 0)),
        "heat": (-outgoing, stored["boxes"].astype("f8")),
    }
    for belt, rows in BELTS.items():
        parts = {}
        for name, (planet, of_model) in fields.items():
            difference = departures(pd.Series(belt_part(planet, rows), planet_months)) - departures(
                pd.Series(belt_part(of_model, rows), model_months if name == "sunlight" else months)
            )
            parts[name] = difference.dropna()["2003-01":LAST]
        parts["net gain"] = parts["sunlight"] + parts["heat"]
        result[belt] = {name: excess(series, WINDOWS) for name, series in parts.items()}

    def years(series):
        return yearly(series)["2003":"2018"]

    result["years 2003-2018, satellites and model"] = {
        name: {
            "correlation_without_trends": correlation(
                without_line(years(satellites[name])), without_line(years(model[name]))
            ),
            "trends": [slope_per_decade(years(satellites[name])), slope_per_decade(years(model[name]))],
        }
        for name in satellites
    }
    store("tropics/heat_and_net_gain", result)


def ten_degrees(field):
    """Area means over boxes of 10 degrees between 60 S and 60 N, and the areas."""
    rows = np.abs(LATITUDES) < 60
    area = AREA[rows].reshape(12, 2, 36, 2)
    return (field[rows].reshape(12, 2, 36, 2) * area).sum((1, 3)) / area.sum((1, 3)), area.sum((1, 3))


def map_correlation(a, b):
    """Area-weighted correlation of two maps on boxes of 10 degrees, 60 S-60 N."""
    (a, area), (b, _) = ten_degrees(a), ten_degrees(b)
    a, b = (field - (field * area).sum() / area.sum() for field in (a, b))
    return float((a * b * area).sum() / np.sqrt((a**2 * area).sum() * (b**2 * area).sum()))


def maps():
    planet_months, planet = absorbed_boxes()
    model_months, runs = runs_on_boxes("ifs")
    months = np.array([month for month in model_months if month >= "2003-01" and month in set(planet_months)])
    time = np.arange(len(months), dtype=float)
    in_base = months <= BASE[1]
    time -= time[in_base].mean()

    def changes(fields, of_months):
        chosen = [list(of_months).index(month) for month in months]
        return departures_of_fields(fields[chosen], months)

    def without_and_with_line(fields):
        slope = np.tensordot(time[in_base], fields[in_base], 1) / (time[in_base] ** 2).sum()
        return {"line": fields - time[:, None, None] * slope, "no_line": fields}

    def agreement(fields):
        first, second = (
            fields[(months >= first) & (months <= last)].mean(0)
            for first, last in (WINDOWS["2019-2021"], WINDOWS["2022-2023"])
        )
        return map_correlation(first, second)

    runs = np.stack([changes(run, model_months) for run in runs])
    mean = runs.mean(0)
    result = {}
    satellites = without_and_with_line(changes(planet, planet_months) - mean)
    strays = [without_and_with_line(run - (runs.sum(0) - run) / (len(runs) - 1)) for run in runs]
    for name in satellites:
        result[name] = {
            "satellites less model": agreement(satellites[name]),
            "single runs less the others": [agreement(stray[name]) for stray in strays],
        }
    store("tropics/maps_of_two_periods", result)


def dates():
    """Yearly remainder of 2003-2025 as a constant and one more term: a step in a year, or a rise after a
    year.
    """
    table = tropics_months()
    years = np.arange(2003, 2026)
    generator = np.random.default_rng(214)
    ones = np.ones(len(years))
    result = {}

    def described(column, values):
        error, factors = describe_years([ones, column], values)
        return {"error": error, "size": float(factors[1])}

    def error_without_change(values):
        return float(np.mean([(value - np.delete(values, i).mean()) ** 2 for i, value in enumerate(values)]))

    for belt, column in (("tropics", "tropics rest"), ("beyond_30", "beyond_30 rest")):
        rest = yearly(table[column]["2003-01":"2025-12"]).values
        steps = {int(year): described((years >= year).astype(float), rest) for year in range(2006, 2024)}
        rises = {int(year): described(np.maximum(years - year, 0.0), rest) for year in range(2003, 2023)}
        best_step, best_rise = (min(terms, key=lambda y: terms[y]["error"]) for terms in (steps, rises))
        flat = error_without_change(rest)

        # Chance: the years of 2003-2018, drawn in pairs, continued to 2025.
        ratios = []
        for _ in range(4000):
            starts = generator.integers(0, 15, 12)
            drawn = np.concatenate([rest[:16][start : start + 2] for start in starts])[:23]
            errors = [
                describe_years([ones, (years >= year).astype(float)], drawn)[0] for year in range(2006, 2024)
            ]
            ratios.append(min(errors) / error_without_change(drawn))
        result[belt] = {
            "remainder": dict(zip(map(int, years), rest.tolist())),
            "error_without_change": flat,
            "step": steps,
            "rise": rises,
            "best_step": best_step,
            "best_rise": best_rise,
            "chance_of_such_a_step": float(np.mean(np.array(ratios) <= steps[best_step]["error"] / flat)),
        }
    store("tropics/step_or_rise", result)


STAGES = {"heat": heat, "maps": maps, "dates": dates}

if __name__ == "__main__":
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
