"""Yearly fluxes at the top of the atmosphere, satellites and models: calendar years, weighted by days."""

import collections

import numpy as np
import pandas as pd
import xarray as xr

from .models import EXPERIMENTS
from .paths import CERES, NEW_MODELS
from .satellites import months_of

GLOBE = (-90, 90)
BELTS = {"globe": GLOBE, "60-30S": (-60, -30), "30S-30N": (-30, 30), "30-60N": (30, 60)}


def annual(monthly, first, last):
    """Means of the years FIRST to LAST weighted by days, or None if a month is missing."""
    months = pd.PeriodIndex(monthly.index, freq="M")
    series = pd.Series(monthly.values, months)[(months.year >= first) & (months.year <= last)]
    if len(series) != 12 * (last - first + 1) or series.isna().any():
        return None
    days = pd.Series(series.index.days_in_month, series.index)
    return (series * days).groupby(series.index.year).sum() / days.groupby(series.index.year).sum()


def belt_of_model(data, variable, belt=GLOBE):
    """Monthly mean of a belt (south, north) from a reduced model file."""
    months = data.month.values.astype(str)
    if tuple(belt) == GLOBE:
        return pd.Series(data[f"{variable}_global"].values, months)
    latitude = data.lat.values
    rows = (latitude > belt[0]) & (latitude < belt[1])
    area = data.area.values[rows]
    return pd.Series((data[variable].values[:, rows] * area).sum(1) / area.sum(), months)


def belt_of_satellites(variable, belt=GLOBE):
    """Monthly mean of a belt from CERES EBAF."""
    record = xr.open_dataset(CERES)
    latitude = record.lat.values
    rows = (latitude > belt[0]) & (latitude < belt[1])
    weights = np.cos(np.deg2rad(latitude))[rows]
    zonal = record[variable].mean("lon").values.astype(float)[:, rows]
    return pd.Series((zonal * weights).sum(1) / weights.sum(), months_of(record))


def _fluxes(arriving, reflected, outgoing):
    absorbed = arriving - reflected
    return pd.DataFrame({"absorbed": absorbed, "minus_outgoing": -outgoing, "net": absorbed - outgoing})


def satellite_years(first, last, belt=GLOBE):
    """Absorbed sunlight, minus outgoing heat, and net gain by year."""
    variables = ("solar_mon", "toa_sw_all_mon", "toa_lw_all_mon")
    return _fluxes(*(annual(belt_of_satellites(variable, belt), first, last) for variable in variables))


def model_years(experiment, first=2001, last=2021, belt=GLOBE):
    """{(model, run): the same table} for every run of an experiment that is complete."""
    result = {}
    for path in sorted((NEW_MODELS / experiment).glob("*__rsut.nc")):
        model, run, _ = path.stem.split("__")
        files = {
            "rsdt": NEW_MODELS / experiment / f"{model}__rsdt.nc",
            "rsut": path,
            "rlut": path.with_name(f"{model}__{run}__rlut.nc"),
        }
        if not all(file.exists() for file in files.values()):
            continue
        fluxes = [
            annual(belt_of_model(xr.open_dataset(file), variable, belt), first, last)
            for variable, file in files.items()
        ]
        if all(flux is not None for flux in fluxes):
            result[model, run] = _fluxes(*fluxes)
    return result


def absorbed_years(experiment, first, last, belt=GLOBE):
    """{(model, run): yearly absorbed sunlight}; needs no outgoing heat."""
    result = {}
    for path in sorted((NEW_MODELS / experiment).glob("*__rsut.nc")):
        model, run, _ = path.stem.split("__")
        sun = NEW_MODELS / experiment / f"{model}__rsdt.nc"
        if not sun.exists():
            continue
        arriving = annual(belt_of_model(xr.open_dataset(sun), "rsdt", belt), first, last)
        reflected = annual(belt_of_model(xr.open_dataset(path), "rsut", belt), first, last)
        if arriving is not None and reflected is not None:
            result[model, run] = arriving - reflected
    return result


def runs_by_model(read, experiments=EXPERIMENTS, **options):
    """{model: [run, ...]} over several experiments."""
    runs = collections.defaultdict(list)
    for experiment in experiments:
        for (model, _), table in read(experiment, **options).items():
            runs[model].append(table)
    return dict(runs)


def mean_of_runs(runs):
    """{model: mean of its runs}."""
    return {model: sum(tables) / len(tables) for model, tables in runs.items()}
