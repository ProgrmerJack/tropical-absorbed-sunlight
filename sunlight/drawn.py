"""Global reflected sunlight of runs that are drawn to the observed atmosphere, and of the groups they are compared with.

Runs whose clouds have a common origin have one vote together (Supplementary Note 30).
"""

import json

import numpy as np
import pandas as pd
import xarray as xr

from .models import global_series
from .months import TO_2017, departures, shifted
from .paths import CERES, NEW_MODELS, SERIES
from .reanalyses import reanalysis_belts
from .satellites import months_of

PEAK = ("2019-09", "2020-05")
AFTER = ("2020-06", "2021-12")
BOTH = ("2018-09", "2021-12")
EARLY = ("2000-05", "2002-04")
SEASONS = [
    ("2015-09", "2016-05"),
    ("2016-09", "2017-05"),
    ("2017-09", "2018-05"),
]  # the same nine months before

FAMILY = {
    "NOAA replay": "GFS",
    "MERRA-2 GMI": "GEOS",
    "MERRA-2": "GEOS",
    "JRA-3Q": "JMA",
    "JRA-55": "JMA",
    "ERA5": "IFS",
    "GFDL-CM4, winds": "AM4",
    "CESM3, winds": "CAM7",
    "CESM3, winds, temperature, humidity": "CAM7",
    "NCEP-DOE 2": "NCEP 1990s",
}


def satellites():
    """Global means of CERES by month: reflected and arriving sunlight, outgoing heat."""
    record = xr.open_dataset(CERES)
    latitude = record.lat.values
    weights = np.sin(np.deg2rad(latitude + 0.5)) - np.sin(np.deg2rad(latitude - 0.5))

    def mean(variable):
        zonal = record[variable].mean("lon").values.astype(float)
        return pd.Series(zonal @ weights / weights.sum(), months_of(record))

    return mean("toa_sw_all_mon"), mean("solar_mon"), mean("toa_lw_all_mon")


def ocean_only():
    """{model: departures of reflected sunlight} of the eight models that are given the observed ocean, runs
    averaged.
    """
    runs = {}
    for experiment in ("amip", "ceresmip-amip"):
        for path in sorted((NEW_MODELS / experiment).glob("*__rsut.nc")):
            series = global_series(path, "rsut").astype(float)["2000-03":]
            runs.setdefault(path.stem.split("__")[0], []).append(departures(series, TO_2017))
    return {model: sum(series) / len(series) for model, series in runs.items()}


def with_winds():
    """GFDL-CM4 and CESM3 with observed winds, and CESM3 with winds, temperature and humidity (heights of
    drawn curves).
    """
    path = next((NEW_MODELS / "ceresmip-amip-nudge").glob("GFDL-CM4__*__rsut.nc"))
    reflected, arriving, _ = satellites()
    arriving = arriving["2000-03":"2021-12"]
    absorbed = arriving - reflected["2000-03":"2021-12"]
    panel = json.loads((SERIES / "cesm3_poster_curves.json").read_text())["191,908"]  # absorbed sunlight
    scale, offset = np.polyfit(absorbed.values, panel["CERES"], 1)

    def of_run(name):
        heights = np.array(panel[name][-len(absorbed) :])
        return arriving - (heights - offset) / scale

    both = "winds, temperature, humidity"
    return {
        "GFDL-CM4, winds": global_series(path, "rsut").astype(float),
        "CESM3, winds": (of_run("winds") + of_run("winds, MODIS aerosol")) / 2,
        "CESM3, winds, temperature, humidity": (of_run(both) + of_run(f"{both}, MODIS aerosol")) / 2,
    }


def drawn_runs():
    """{run: reflected sunlight, monthly global means}."""
    runs = {
        name: table["tropics reflected"] + table["beyond_30 reflected"]
        for name, table in reanalysis_belts().items()
    }
    return runs | with_winds()


def by_family(series):
    """Mean of the runs of every family."""
    groups = {}
    for run, values in series.items():
        groups.setdefault(FAMILY[run], []).append(values)
    return {family: sum(values) / len(values) for family, values in groups.items()}


def against_seasons(series, window, before):
    """Mean of WINDOW less the mean of the windows BEFORE; half-width from the same contrast at all starts in
    2003-2018.  Returns [value, half-width or None, months, number of other starts].
    """

    def contrast(first, others):
        return float(series[first[0] : first[1]].mean() - np.mean([series[a:b].mean() for a, b in others]))

    ordinary = []
    for years in range(-25, 25):
        moved = [tuple(shifted(month, years) for month in period) for period in (window, *before)]
        if min(first for first, _ in moved) >= "2003-01" and max(last for _, last in moved) <= "2018-08":
            ordinary.append(contrast(moved[0], moved[1:]))
    half_width = float(1.645 * np.sqrt(np.mean(np.square(ordinary)))) if len(ordinary) > 2 else None
    return [contrast(window, before), half_width, len(series[window[0] : window[1]]), len(ordinary)]
