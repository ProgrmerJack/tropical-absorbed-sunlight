"""Climate models run over the observed ocean, and the eight models from which the relation is learned."""

import json

import numpy as np
import pandas as pd
import xarray as xr

from .grids import ROW_SHARE
from .months import TEACHING, TO_2017, departures
from .paths import NEW_MODELS, OVER_OBSERVED_OCEAN, SERIES, TEACHERS
from .satellites import under_constant_sun

EXPERIMENTS = ("amip", "ceresmip-amip")  # observed ocean and reported emissions, 1979-2021


def new_model_files():
    """(model, experiment, file of reflected sunlight) of every run of the eight new models."""
    for experiment in EXPERIMENTS:
        for path in sorted((NEW_MODELS / experiment).glob("*__rsut.nc")):
            yield path.stem.split("__")[0], experiment, path


def global_series(path, variable):
    """Global mean by month of one variable of a reduced model file."""
    data = xr.open_dataset(path)
    return pd.Series(data[f"{variable}_global"].values, data.month.values.astype(str))


def new_models_global():
    """{model: absorbed sunlight of the globe under a constant sun}, runs of a model averaged, departures from
    2003-2018.
    """
    runs = {}
    for model, experiment, path in new_model_files():
        reflected = global_series(path, "rsut")["2000-03":]
        arriving = global_series(NEW_MODELS / experiment / f"{model}__rsdt.nc", "rsdt")
        runs.setdefault(model, []).append(departures(under_constant_sun(reflected, arriving)))
    return {model: sum(series) / len(series) for model, series in runs.items()}


def new_models_belt(inside):
    """The same for a belt, as its part of the global mean; INSIDE tells for the latitudes of a grid which
    rows count.
    """
    runs = {}
    for model, _, path in new_model_files():
        data = xr.open_dataset(path)
        latitude = data.lat.values.astype(float)
        rows = inside(latitude)
        area = data.area.values if "area" in data else np.cos(np.deg2rad(latitude))
        reflected = data.rsut.values.astype(float)
        part = pd.Series(-(reflected[:, rows] @ area[rows]) / area.sum(), data.month.values.astype(str))
        runs.setdefault(model, []).append(departures(part["2000-03":]))
    return {model: sum(series) / len(series) for model, series in runs.items()}


def runs_on_boxes(name):
    """Months and list of runs of absorbed sunlight on boxes of 5 degrees: "ifs" (ECMWF, to 2023) or "e3sm3"
    (to 2022).
    """
    files = [np.load(path) for path in sorted(OVER_OBSERVED_OCEAN.glob(f"{name}_r*.npz"))]
    return files[0]["months"].astype(str), [-data["boxes"].astype("f8") for data in files]


def model_belt(name, belt):
    """Sunlight absorbed in a belt in the mean of the runs of a model, departures from 2003-2018."""
    months, runs = runs_on_boxes(name)
    return departures(pd.Series(np.mean(runs, 0).mean(2)[:, belt] @ ROW_SHARE[belt], months))


def teachers_global(period=TEACHING, last=None):
    """Absorbed sunlight of the globe in the eight teachers (columns), departures from their calendar means of
    PERIOD.  The series end with PERIOD, or with the month LAST.
    """
    stored = json.loads((TEACHERS / "series.json").read_text())
    series = {
        model: departures(-pd.DataFrame(runs).sort_index().mean(axis=1), period)[
            period[0] : last or period[1]
        ]
        for model, runs in stored.items()
    }
    return pd.DataFrame(series)


def teachers_belt(belt):
    """The same for a belt, as its part of the global mean, 1870-2014."""
    runs = {}
    for path in sorted((TEACHERS / "maps").glob("*.npz")):
        data = np.load(path)
        absorbed = -data["reflected"].mean(2)[:, belt] @ ROW_SHARE[belt]
        runs.setdefault(path.stem.split("__")[0], []).append(pd.Series(absorbed, data["months"].astype(str)))
    return pd.DataFrame(
        {model: departures(sum(series) / len(series), TEACHING) for model, series in runs.items()}
    )


def new_models_by_model_as_measured():
    """{model: minus the reflected sunlight} of the eight new models (the sun's own changes left in), base
    2003-2017.
    """
    runs = {}
    for model, _, path in new_model_files():
        runs.setdefault(model, []).append(departures(-global_series(path, "rsut")["2000-03":], TO_2017))
    return {model: sum(series) / len(series) for model, series in runs.items()}


def new_models_as_measured():
    """Their mean, every model with one vote."""
    models = new_models_by_model_as_measured()
    return sum(models.values()) / len(models)


def pairs_of_runs(emissions):
    """{model: {run: table}} of older models over the observed ocean with "fixed" or "varying" emissions, from
    2001 on.  The tables hold the global means of reflected and arriving sunlight by month (refs 4 and 14 of
    the paper).
    """
    stored = pd.read_csv(SERIES / "pairs_of_runs.csv")
    result = {}
    for (model, run), table in stored[stored.emissions == emissions].groupby(["model", "run"]):
        result.setdefault(model, {})[run] = table.set_index("month")[["reflected", "arriving"]]
    return result


# Runs with the same sun in every year; they are set against the planet under a constant sun.
WITHOUT_CHANGES_OF_THE_SUN = {"ifs", "e3sm3", "shield", "shield2", "eam", "camulator"}


def absorbed_by_runs(name):
    """{run: minus the reflected sunlight of the globe by month} of a model that knows the observed ocean.

    "mri"        MRI-ESM2-0, a coupled model whose ocean is tied to the observed one, to 2025
    "cam6"       CAM6, ten runs to April 2021
    "hadgem"     HadGEM3-GC31-MM, ten decadal forecasts, first full year after each start
    "ifs", "e3sm3"   ECMWF IFS to 2023 and E3SM 3.0 to 2022, each under its own constant sun
    "parent"     SHiELD, two runs to 2021
    "shield", "shield2", "eam", "era5_25", "camulator", "cbottle"   atmosphere models learned by machine:
                 ACE2S-SHiELD+, ACE2-SHiELD, ACE2-EAMv3, ACE2.5-ERA5, CAMulator, cBottle-1.3
    """
    if name == "mri":
        parts = {}
        for experiment in ("assim-to-2019", "assim-from-2020"):
            for path in sorted((NEW_MODELS / experiment).glob("*__rsut.nc")):
                parts.setdefault(path.stem.split("__")[1], []).append(-global_series(path, "rsut"))
        return {run: pd.concat(series).sort_index() for run, series in parts.items() if len(series) == 2}
    if name in ("cam6", "hadgem"):
        file = {"cam6": "cam6_goga.json", "hadgem": "hadgem3_decadal_forecasts.json"}[name]
        stored = json.loads((SERIES / file).read_text())
        return {run: -pd.Series(values).sort_index()["2000-03":] for run, values in stored.items()}
    if name in ("ifs", "e3sm3"):
        result = {}
        for path in sorted(OVER_OBSERVED_OCEAN.glob(f"{name}_r*.npz")):
            data = np.load(path)
            months = data["months"].astype(str)
            reflected, arriving = (pd.Series(data[key], months) for key in ("reflected", "arriving"))
            result[path.stem.split("_")[1]] = under_constant_sun(reflected, arriving)["2000-03":]
        return result
    stored = json.loads((SERIES / "learned_models.json").read_text())[name]
    return {run: pd.Series(values) for run, values in stored.items()}
