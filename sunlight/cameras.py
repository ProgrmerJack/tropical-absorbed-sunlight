"""Ocean-colour cameras as witnesses for CERES: daylight at the sea surface (PAR), monthly, on the grid of 1 degree.

The brighter the clouds, the less daylight reaches the sea. The reduced files hold `par` (einstein per m2 and day) and
`pixels`, the number of original pixels with a value in a cell, at most 144.
"""

import numpy as np
import pandas as pd
import xarray as xr

from .paths import CERES, REDUCED
from .satellites import months_of

FOLDERS = {
    "SeaWiFS": "seawifs_par",
    "MERIS": "meris_par",
    "MODIS-Aqua": "aqua_par",
    "MODIS-Terra": "terra_par",
    "VIIRS-Suomi NPP": "npp_par",
    "VIIRS-NOAA-20": "n20_par",
}
LATITUDES = np.arange(-89.5, 90)


def read(folder):
    """Months, daylight, and number of pixels of every file of a folder."""
    files = sorted((REDUCED / folder).glob(f"{folder}_*.nc"))
    months = pd.PeriodIndex([f"{path.stem[-6:-2]}-{path.stem[-2:]}" for path in files], freq="M")
    data = [xr.open_dataset(path) for path in files]
    daylight = np.stack([month.par.values for month in data]).astype(float)
    return months, daylight, np.stack([month.pixels.values for month in data])


def area_within(south, north):
    """Relative area of the cells of 1 degree between two latitudes, zero elsewhere."""
    inside = (LATITUDES > south) & (LATITUDES < north)
    return np.cos(np.deg2rad(LATITUDES))[:, None] * np.ones(360) * inside[:, None]


def usual_sun():
    """Arriving sunlight of CERES: months of the record, all of them, and the mean of every calendar month."""
    record = xr.open_dataset(CERES)
    months = months_of(record)
    arriving = record.solar_mon.values.astype(float)
    calendar = np.array([int(month[5:]) for month in months])
    return months, arriving, np.stack([arriving[calendar == month].mean(0) for month in range(1, 13)])


def trend_with_error(series):
    """Trend per decade of a monthly series and its 90 % half-width; gaps are allowed.

    The correlation of the residuals from month to month counts when it is positive.
    """
    time = np.array([int(month[:4]) + (int(month[5:]) - 0.5) / 12 for month in series.index])
    line = np.polyfit(time, series.values, 1)
    residual = series.values - np.polyval(line, time)
    lag = max(0.0, float(np.corrcoef(residual[1:], residual[:-1])[0, 1]))
    variance = (residual**2).sum() / (len(time) - 2) / ((time - time.mean()) ** 2).sum()
    return [float(10 * line[0]), float(16.45 * np.sqrt(variance * (1 + lag) / (1 - lag)))]
