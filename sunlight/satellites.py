"""The satellite record CERES EBAF: global means, belts and boxes, with the changes of the sun itself left aside."""

import numpy as np
import pandas as pd
import xarray as xr

from .grids import ROW_SHARE
from .months import BASE, TO_2017, calendar_means, departures
from .paths import CERES

# W m-2 of the globe that CERES on NOAA-20 reads too little from 2023 on, best estimate (+- 0.15; Supplementary Note 24)
ERROR_OF_THE_NEWEST_INSTRUMENT = 0.10


def months_of(dataset):
    return [str(time)[:7] for time in dataset.time.values]


def ceres_global(variable):
    """Global mean of one variable by month, as given in the file."""
    record = xr.open_dataset(CERES)
    return pd.Series(record[variable].values.astype(float), months_of(record))


def under_constant_sun(reflected, arriving, period=BASE):
    """Absorbed sunlight without the sun's own changes.

    It is minus the reflected sunlight that the planet would have shown had the sun shone in every month as in
    the mean of that calendar month over PERIOD. Minus the reflected sunlight as measured would keep a part of
    the sun, because a brighter sun is also reflected more (0.08 W m-2 in 2022-2025).
    """
    usual = calendar_means(arriving, period).reindex(reflected.index.str[5:]).values
    return -reflected * usual / arriving.reindex(reflected.index).values


def absorbed_global():
    """Sunlight absorbed by the globe under a constant sun, departures from the calendar means of 2003-2018."""
    return departures(under_constant_sun(ceres_global("gtoa_sw_all_mon"), ceres_global("gsolar_mon")))


def five_degree_means(field):
    """Area means over boxes of 5 degrees of a field on the grid of 1 degree (months, latitude, longitude)."""
    weights = np.cos(np.deg2rad(np.arange(-89.5, 90)))[:, None]
    shape = (len(field), 36, 5, 72, 5)
    summed = (field * weights).reshape(shape).sum((2, 4))
    return summed / np.broadcast_to(weights, field.shape).reshape(shape).sum((2, 4))


def absorbed_boxes(variable="toa_sw_all_mon", path=CERES):
    """Months, and absorbed sunlight under a constant sun on boxes of 5 degrees (W m-2 of the place)."""
    record = xr.open_dataset(path)
    months = np.array(months_of(record))
    reflected = record[variable].values.astype("f8")
    arriving = record.solar_mon.values.astype("f8")
    calendar = np.array([int(month[5:]) - 1 for month in months])
    in_base = (months >= BASE[0]) & (months <= BASE[1])
    usual = np.stack([arriving[in_base & (calendar == k)].mean(0) for k in range(12)])[calendar]
    sunlit = arriving > 1
    absorbed = np.where(sunlit, -reflected * usual / np.where(sunlit, arriving, 1), 0)
    return months, five_degree_means(absorbed)


def absorbed_belt(belt, months=None, boxes=None):
    """Sunlight absorbed in a belt (rows of 5 degrees) as its part of the global mean, departures from
    2003-2018.
    """
    if boxes is None:
        months, boxes = absorbed_boxes()
    return departures(pd.Series(boxes.mean(2)[:, belt] @ ROW_SHARE[belt], months))


def belt_share_of_reflected(edge=30):
    """Share of the sunlight reflected by the globe that comes from between EDGE south and north."""
    record = xr.open_dataset(CERES)
    latitude = record.lat.values
    zonal = record.toa_sw_all_mon.mean("lon").values.astype(float)
    weights = np.sin(np.deg2rad(latitude + 0.5)) - np.sin(np.deg2rad(latitude - 0.5))
    rows = np.abs(latitude) < edge
    return float((zonal[:, rows] @ weights[rows]).mean() / (zonal @ weights).mean())


def belt_of_ceres(variable, edge):
    """Monthly mean of one variable between EDGE south and north."""
    record = xr.open_dataset(CERES).sel(lat=slice(-edge, edge))
    weights = np.cos(np.deg2rad(record.lat.values))
    zonal = record[variable].mean("lon").values.astype("f8")
    return pd.Series(zonal @ weights / weights.sum(), months_of(record))


def belt_parts_of_ceres(belt, edge=30):
    """Parts of a belt in the global means of reflected and of arriving sunlight, from rows of 1 degree cut at
    EDGE.  BELT is "tropics" (within EDGE) or "beyond_30".
    """
    record = xr.open_dataset(CERES)
    return tuple(
        pd.Series(
            cut_belts(record.lat.values, record[name].mean("lon").values, edge)[belt], months_of(record)
        )
        for name in ("toa_sw_all_mon", "solar_mon")
    )


def cut_belts(latitude, zonal, edge=30):
    """Zonal means (month, latitude) -> parts of the belt within EDGE and beyond it in the global mean, rows
    cut exactly.
    """
    order = np.argsort(np.asarray(latitude, float))
    latitude = np.asarray(latitude, float)[order]
    borders = np.sin(np.deg2rad(np.r_[-90, (latitude[1:] + latitude[:-1]) / 2, 90]))
    limit = np.sin(np.deg2rad(edge))
    inside = np.clip(np.minimum(borders[1:], limit) - np.maximum(borders[:-1], -limit), 0, None)
    values = np.nan_to_num(np.asarray(zonal, float)[:, order])
    return {"tropics": values @ inside / 2, "beyond_30": values @ (np.diff(borders) - inside) / 2}


def reflected_arriving_outgoing():
    """Global means of reflected sunlight, arriving sunlight and outgoing heat, from the rows of the grid."""
    record = xr.open_dataset(CERES)
    latitude = record.lat.values
    weights = np.sin(np.deg2rad(latitude + 0.5)) - np.sin(np.deg2rad(latitude - 0.5))

    def mean(variable):
        zonal = record[variable].mean("lon").values.astype(float)
        return pd.Series((zonal * weights).sum(1) / weights.sum(), months_of(record))

    return mean("toa_sw_all_mon"), mean("solar_mon"), mean("toa_lw_all_mon")


def satellites_as_measured():
    """Minus the reflected sunlight (the sun's own changes left in), departures from 2003-2017."""
    return departures(-reflected_arriving_outgoing()[0], TO_2017)


def belts_under_constant_sun(variable):
    """Absorbed sunlight between 30 S and 30 N and beyond as parts of the global mean, every cell under a
    constant sun.
    """
    record = xr.open_dataset(CERES)
    months = np.array(months_of(record))
    arriving = record.solar_mon.values.astype("f8")
    calendar = np.array([int(month[5:]) - 1 for month in months])
    in_base = (months >= BASE[0]) & (months <= BASE[1])
    usual = np.stack([arriving[in_base & (calendar == k)].mean(0) for k in range(12)])[calendar]
    factor = np.where(arriving > 1, usual / np.where(arriving > 1, arriving, 1), 0)
    latitude = np.arange(-89.5, 90)
    weights = np.cos(np.deg2rad(latitude))
    zonal = -(record[variable].values.astype("f8") * factor).mean(2) * weights / weights.sum()
    tropics = np.abs(latitude) < 30
    return {
        "tropics": pd.Series(zonal[:, tropics].sum(1), months),
        "beyond_30": pd.Series(zonal[:, ~tropics].sum(1), months),
    }
