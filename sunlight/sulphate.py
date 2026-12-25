"""Sulphate over the sea from the volcanoes and the man-made sources of NASA's catalogue of sulphur dioxide.

The plume of every source is computed with mean winds (Methods, "Candidate causes"; Supplementary Note 23). The exposure of a place is
ln(1 + X / X0), with X the column of sulphate and X0 its median over the sea.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd
import xarray as xr

from .droplets import sea_cells
from .paths import RAW, WORK

CATALOGUE = RAW / "so2_catalogue" / "MSAQSO2L4_2005-2025_v02-00_20260814.nc"
MEDIAN_YEARS = np.arange(2005, 2022)  # years whose mean column sets X0


class Sources(NamedTuple):
    name: np.ndarray
    is_volcano: np.ndarray
    latitude: np.ndarray
    longitude: np.ndarray
    emission: np.ndarray  # kt of SO2 per year (source, year)
    years: np.ndarray


def sources():
    """The catalogue; missing years are filled from the years around them."""
    data = xr.open_dataset(CATALOGUE, decode_times=False)

    def text(variable):
        values = data[variable].values
        return np.array([(v.decode() if isinstance(v, bytes) else str(v)).strip() for v in values])

    emission = xr.open_dataset(CATALOGUE, group="Catalogue", decode_times=False)["Emissions"].values.astype(
        float
    )
    emission = np.where(emission > -900, np.clip(emission, 0, None), np.nan)
    emission = pd.DataFrame(emission).interpolate(axis=1, limit_direction="both").fillna(0).values
    return Sources(
        name=text("SourceName"),
        is_volcano=np.array(["olcano" in kind for kind in text("SourceType")]),
        latitude=data["Latitude"].values.astype(float),
        longitude=data["Longitude"].values.astype(float) % 360,
        emission=emission,
        years=np.arange(2005, 2026),
    )


def plumes():
    """Column of sulphate (mg SO2-equivalent per m2) of every box for 1 kt of SO2 per year from every source."""
    return np.load(WORK / "plumes.npz")["column"].astype(float)


def exposure(years):
    """Exposure of every box by year to the volcanoes and to the man-made sources: {name: (year, box)}."""
    catalogue, columns = sources(), plumes()
    kinds = {"volcanoes": catalogue.is_volcano, "man-made": ~catalogue.is_volcano}

    def column(kind, year):
        return catalogue.emission[kinds[kind]][:, list(catalogue.years).index(year)] @ columns[kinds[kind]]

    share, _ = sea_cells()
    total = np.mean([column("volcanoes", y) + column("man-made", y) for y in MEDIAN_YEARS], axis=0)
    median = float(np.median(total[share > 0.33]))
    return {kind: np.stack([np.log1p(column(kind, year) / median) for year in years]) for kind in kinds}
