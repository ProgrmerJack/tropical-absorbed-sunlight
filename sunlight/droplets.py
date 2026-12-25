"""Number of droplets in the clouds, as satellites count it, on boxes of 5 degrees over the sea.

The number is taken proportional to the square root of the optical depth times the droplet radius at 3.7 um to the power
of -2.5 (Methods, "Droplets"). Everything is a natural logarithm; departures of 0.01 are about one per cent.
"""

from functools import cache

import numpy as np
import xarray as xr

from .grids import LATITUDES
from .paths import CERES, RAW, REDUCED, WORK

# Folder, first and last month: Aqua is not used after its pass time drifts away.
SATELLITES = {
    "Aqua": ("myd08_m3", "200301", "202212"),
    "Terra": ("mod08_m3", "200301", "202012"),
    "Suomi NPP": ("cldprop_snpp", "201203", "202312"),
    "NOAA-20": ("cldprop_n20", "201805", "202512"),
}
LAST_STEADY_MONTH = {"Aqua": "2021-12"}
QUANTITIES = ("number", "radius_part", "thickness")

THICKNESS = "Cloud_Optical_Thickness_Liquid_Mean_Mean"
RADIUS = {
    "3.7": "Cloud_Effective_Radius_37_Liquid_Mean_Mean",
    "2.1": "Cloud_Effective_Radius_Liquid_Mean_Mean",
}
LIQUID_COVER = "Cloud_Retrieval_Fraction_Liquid_FMean"

BOX_LATITUDE = np.repeat(LATITUDES[6:30], 72)  # of the 1,728 boxes between 60 S and 60 N
BOX_LONGITUDE = np.tile(np.arange(2.5, 360, 5), 24)


@cache
def sea_cells():
    """Share of sea of every box, and the sea cells of 1 degree between 60 S and 60 N (land mask of ERA5)."""
    with xr.open_dataset(RAW / "era5_invariant" / "era5_lsm.nc") as data:
        land = data.lsm.squeeze().sortby("latitude")
        cells = land.interp(latitude=np.arange(-59.5, 60), longitude=np.arange(0.5, 360)).values < 0.1
    return cells.reshape(24, 5, 72, 5).mean((1, 3)).ravel(), cells


def sea_boxes(fields, cells):
    """Means over the sea cells of every box; a box needs eight of its 25 cells."""
    values = np.where(cells, fields, np.nan).reshape(len(fields), 24, 5, 72, 5)
    count = np.isfinite(values).sum((2, 4))
    mean = np.nansum(values, (2, 4)) / np.maximum(count, 1)
    return np.where(count >= 8, mean, np.nan).reshape(len(fields), 1728)


def seas():
    """Weight of every box (part of the globe covered by its sea) and the regions of the sea."""
    share, _ = sea_cells()
    rows = np.cos(np.deg2rad(LATITUDES)).sum() * 72
    weights = np.cos(np.deg2rad(BOX_LATITUDE)) * share / rows
    sea = share > 0.33
    return weights, {
        "tropical seas": sea & (np.abs(BOX_LATITUDE) < 30),
        "all seas 60 S-60 N": sea,
        "seas 30-60 N": sea & (BOX_LATITUDE > 30),
        "seas 30-60 S": sea & (BOX_LATITUDE < -30),
    }


def cells_60(data, variable):
    """Positive values of a monthly field of 1 degree between 60 S and 60 N, from south to north, from 0 to
    360 E.
    """
    data = data.squeeze().sortby("lat")
    data = data.assign_coords(lon=data.lon % 360).sortby("lon").sel(lat=slice(-60, 60))
    values = data[variable].values.astype(np.float32)
    return np.where(values > 0, values, np.nan)


def droplet_logarithms(path, band="3.7"):
    """ln of the number, of its part that comes from the radius alone, and of the thickness, on cells of 1
    degree.
    """
    with xr.open_dataset(path) as data:
        thickness = np.log(cells_60(data, THICKNESS))
        radius_part = -2.5 * np.log(cells_60(data, RADIUS[band]))
    return 0.5 * thickness + radius_part, radius_part, thickness


def reduce_month(path):
    """Month and the three quantities on the sea boxes."""
    _, cells = sea_cells()
    number, _, thickness = (values.astype(float) for values in droplet_logarithms(path))
    number, thickness = (sea_boxes(values[None], cells)[0] for values in (number, thickness))
    stamp = path.stem[-6:]
    return f"{stamp[:4]}-{stamp[4:]}", number, number - 0.5 * thickness, thickness


def files_of(satellite):
    folder, first, last = SATELLITES[satellite]
    return [path for path in sorted((REDUCED / folder).glob("*.nc")) if first <= path.stem[-6:] <= last]


def stored(satellite, quantity="number"):
    """Months and boxes made by analysis/00_prepare.py."""
    data = np.load(WORK / "droplets.npz")
    return data[f"{satellite} months"].astype(str), data[f"{satellite} {quantity}"].astype("f8")


def months_of_number(satellite):
    """ln of the number by month, departures from the calendar means to 2018 (NOAA-20: to 2023), steady months
    only.
    """
    months, values = stored(satellite)
    keep = months <= LAST_STEADY_MONTH.get(satellite, "9999")
    months, values = months[keep], values[keep]
    base = months <= ("2018-12" if satellite != "NOAA-20" else "2023-12")
    calendar = np.array([int(month[5:]) - 1 for month in months])
    usual = np.stack([np.nanmean(values[base & (calendar == k)], 0) for k in range(12)])
    return months, values - usual[calendar]


def brightness_per_logarithm():
    """What one unit of ln(number) changes in the reflected light through the brightness of the clouds alone,
    by box.  Arriving sunlight x cover of liquid cloud x A (1 - A) / 3, with the albedo A from the optical
    depth (Aqua, five years of 2005-2017). The light that is lost above the clouds is not counted: an upper
    bound. Returns the effect (W m-2 of the place) and the cover.
    """
    _, cells = sea_cells()
    arriving = xr.open_dataset(CERES).solar_mon.sel(lat=slice(-60, 60)).values[:240].astype(float).mean(0)
    cover, depth = [], []
    for year in range(2005, 2018, 3):
        for month in range(1, 13):
            with xr.open_dataset(REDUCED / "myd08_m3" / f"myd08_m3_{year}{month:02d}.nc") as file:
                data = file.squeeze().sortby("lat")
                data = data.assign_coords(lon=data.lon % 360).sortby("lon").sel(lat=slice(-60, 60))
                for fields, name in ((cover, LIQUID_COVER), (depth, THICKNESS)):
                    values = data[name].values.astype(float)
                    fields.append(np.where(values >= 0, values, np.nan))

    def on_boxes(field):
        return np.nan_to_num(sea_boxes(field[None], cells)[0])

    cover, depth = (on_boxes(np.nanmean(np.array(fields), 0)) for fields in (cover, depth))
    albedo = 0.13 * depth / (1 + 0.13 * depth)
    return on_boxes(arriving) * cover * albedo * (1 - albedo) / 3, cover


def regress(columns, values, inside, weights):
    """Weighted least squares over the boxes INSIDE: constant first, then one factor for each column."""
    root = np.sqrt(weights[inside])
    design = np.c_[np.ones(inside.sum()), *[column[inside] for column in columns]] * root[:, None]
    return np.linalg.lstsq(design, values[inside] * root, rcond=None)[0]


def turned(field, steps):
    """A map of the boxes turned eastward by STEPS boxes, as a yardstick for chance."""
    return np.roll(field.reshape(24, 72), steps, 1).ravel()
