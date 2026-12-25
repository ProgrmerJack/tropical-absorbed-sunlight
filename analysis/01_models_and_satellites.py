"""Until 2018 climate models that are given the observed ocean follow the satellites.

Eight new models from six centres were run over the observed ocean surface with the emissions that occurred. Their mean
is compared with CERES year by year (main text "Models follow the satellites until 2018"; Methods
"Satellite data" and "Models given the observed ocean"; Supplementary Notes 1 and 2).

Reads   data/raw/ceres_ebaf_ed4.2.1, data/extract/cmip7_toa
Writes  results/models_and_satellites/agreement.json
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import xarray as xr

from sunlight.models import new_model_files
from sunlight.months import departures
from sunlight.paths import write_json
from sunlight.statistics import correlation, trend, without_line
from sunlight.yearly import belt_of_model, mean_of_runs, model_years, runs_by_model, satellite_years

FIRST, LAST = 2003, 2018  # chosen after looking at the series; other years are tried in `other_periods`

CENTRES = {
    "UKCM2-0-LL": "UK",
    "UKCM2a-0-HH": "UK",
    "UKESM1-3-LL": "UK",
    "ACCESS-ESM1-6": "Australia",
    "CanESM5-1": "Canada",
    "ICON-XPP-1-1": "Germany",
    "MRI-ESM3-4": "Japan",
    "GFDL-CM4": "USA",
}


def mean_of_models(tables):
    return sum(tables.values()) / len(tables)


def compare(satellites, models, flux="absorbed"):
    """Trends of 2003-2018, their difference, the common course of the years, and the three years after."""
    observed = satellites[flux].loc[FIRST:LAST]
    modelled = models[flux].loc[FIRST:LAST]
    difference = satellites[flux] - models[flux]
    difference = difference - difference.loc[FIRST:LAST].mean()
    return {
        "trend_satellites": trend(observed),
        "trend_models": trend(modelled)[0],
        "trend_difference": trend(difference.loc[FIRST:LAST]),
        "correlation": correlation(observed, modelled),
        "correlation_without_trends": correlation(without_line(observed), without_line(modelled)),
        "scatter_of_difference": float(difference.loc[FIRST:LAST].std(ddof=1)),
        "difference_2019": float(difference[2019]),
        "difference_2020": float(difference[2020]),
        "difference_2021": float(difference[2021]),
    }


def by_centre(models):
    """Mean of the models of every centre."""
    groups = {}
    for model, table in models.items():
        groups.setdefault(CENTRES[model], []).append(table)
    return {centre: sum(tables) / len(tables) for centre, tables in groups.items()}


def other_periods(satellites, models):
    """Trend of the difference for every first year 2001-2007 and last year 2013-2021."""
    difference = satellites.absorbed - models.absorbed
    return {
        f"{first}-{last}": trend(difference.loc[first:last])[0]
        for first in range(2001, 2008)
        for last in range(2013, 2022)
    }


def weather_of_a_year():
    """Scatter of single runs around the mean of their model, yearly values of 2001-2021, models with more than two runs."""
    runs = {}
    for model, _, path in new_model_files():
        reflected = belt_of_model(xr.open_dataset(path), "rsut").loc["2000-03":"2021-12"]
        runs.setdefault(model, []).append(-departures(reflected))
    strays = []
    for series in runs.values():
        n = len(series)
        if n > 2:
            mean = sum(series) / n
            for run in series:
                stray = ((run - mean) * np.sqrt(n / (n - 1))).loc["2001-01":]
                strays.append(stray.groupby(lambda month: month[:4]).mean().values)
    strays = np.concatenate(strays)
    return {"sd": float(strays.std()), "largest": float(np.abs(strays).max()), "years": int(strays.size)}


def main():
    satellites = satellite_years(2001, 2021)
    runs = runs_by_model(model_years)
    models = mean_of_runs(runs)
    mean = mean_of_models(models)
    centres = by_centre(models)

    result = {
        "runs": {model: len(tables) for model, tables in runs.items()},
        "absorbed_sunlight": compare(satellites, mean, "absorbed"),
        "outgoing_heat_as_gain": compare(satellites, mean, "minus_outgoing"),
        "energy_imbalance": compare(satellites, mean, "net"),
        "trend_difference_by_model": {
            model: trend((satellites.absorbed - table.absorbed).loc[FIRST:LAST])[0]
            for model, table in models.items()
        },
        "one_vote_per_centre": compare(satellites, mean_of_models(centres)),
        "without_centre": {
            left_out: compare(satellites, mean_of_models({c: t for c, t in centres.items() if c != left_out}))
            for left_out in centres
        },
        "trend_difference_other_periods": other_periods(satellites, mean),
        "weather_of_a_year": weather_of_a_year(),
    }
    write_json("models_and_satellites", "agreement", result)

    sunlight = result["absorbed_sunlight"]
    print(
        f"Absorbed sunlight {FIRST}-{LAST}: satellites {sunlight['trend_satellites'][0]:.2f}, "
        f"models {sunlight['trend_models']:.2f} W m-2 per decade; "
        "difference {:.2f} ± {:.2f}".format(*sunlight["trend_difference"])
    )
    print(
        f"Correlation of the years {sunlight['correlation']:.2f}, "
        f"without trends {sunlight['correlation_without_trends']:.2f}"
    )
    print(
        f"Scatter of the difference {sunlight['scatter_of_difference']:.2f}, "
        f"weather of a single run {result['weather_of_a_year']['sd']:.2f} W m-2"
    )


if __name__ == "__main__":
    main()
