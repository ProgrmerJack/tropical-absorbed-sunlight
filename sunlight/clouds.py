"""Clouds by height and thickness: CERES fluxes by cloud type, and MISR counts of cloud tops."""

import numpy as np
import pandas as pd
import xarray as xr

from .grids import LATITUDES, ROW_SHARE, TROPICS
from .paths import OVER_OBSERVED_OCEAN, WORK

# Layers of cloud-top pressure in the CERES product, from low to high.
LAYERS = {"low": [0], "middle": [1], "high": [2], "middle_and_high": [1, 2], "all": [0, 1, 2]}
LAYER_BINS = (slice(0, 2), slice(2, 4), slice(4, 7))  # below 680 hPa, 680-440 hPa, above 440 hPa

# Bins of cloud-top height of MISR; the first holds clouds without a height.
MISR_LAYERS = {
    "below 3 km": slice(1, 7),
    "3-7 km": slice(7, 10),
    "above 7 km": slice(10, 16),
    "above 3 km": slice(7, 16),
    "without height": slice(0, 1),
    "all": slice(0, 16),
}


def terra_aqua_then_noaa20(earlier, later):
    """Terra and Aqua to March 2022, then NOAA-20 moved by its calendar-month difference over the months they
    share.
    """
    earlier = earlier[:"2022-03"]
    difference = (earlier - later).dropna()
    usual = difference.groupby(difference.index.str[5:]).mean()
    after = later["2022-04":]
    return pd.concat([earlier, after + usual.reindex(after.index.str[5:]).values])


def ceres_layer_in_tropics(layer):
    """Sunlight absorbed because of the clouds of a layer between 30 S and 30 N, W m-2 of the globe
    (negative).
    """
    data = np.load(WORK / "ceres_cloud_layers.npz")
    weights = ROW_SHARE[TROPICS] / 72
    series = []
    for satellites in ("terra_aqua", "noaa20"):
        boxes = data[f"{satellites}_boxes"][:, :, TROPICS]
        total = sum(
            (np.nan_to_num(boxes[:, bin_]) * weights[None, :, None]).sum((1, 2)) for bin_ in LAYERS[layer]
        )
        series.append(pd.Series(total, data[f"{satellites}_months"]))
    return terra_aqua_then_noaa20(*series)


def reduce_ceres_month(path):
    """One month of CERES fluxes by cloud type: month, and what the clouds of three layers add to the absorbed
    sunlight.  The effect of a type is its amount times the difference between the light reflected by the
    clear sky and by the type. Missing fluxes are filled along the latitude. Values on boxes of 5 degrees, W
    m-2 of the place.
    """
    with xr.open_dataset(path) as data:
        amount, reflected, clear, arriving = (
            data[name].values[0].astype("f8") for name in ("amount", "sw", "clr_sw", "insol")
        )
    dark = ~(arriving > 0)

    def filled(values):
        values = np.where(np.isfinite(values), values, np.nanmean(values, -1, keepdims=True))
        return np.where(dark, 0.0, values)

    clear = np.nan_to_num(filled(clear))
    reflected = filled(reflected)
    reflected = np.where(np.isfinite(reflected), reflected, clear)
    effect = np.nan_to_num(amount) / 100 * (clear - reflected)
    layers = [
        effect[:, bins].sum((0, 1)).reshape(36, 5, 72, 5).mean((1, 3)).astype("f4") for bins in LAYER_BINS
    ]
    stamp = path.stem.split("_")[-1]
    return f"{stamp[:4]}-{stamp[4:]}", layers


def reduce_misr_month(job):
    """One month of MISR: cover of the layers in per cent, and the same weighted by reflectivity and arriving
    sunlight.  The reflectivity of a bin of optical depth is that of a two-stream cloud with asymmetry 0.85.
    Boxes with fewer than 200 looks and rows with fewer than 30 boxes are left out.
    """
    path, sunlight = job
    with xr.open_dataset(path) as data:
        data = data.squeeze()
        counts = data.hist.values.astype("f8")
        looks = data.total.values.astype("f8")
        latitude = data.lat.values
    depth = np.array([np.nan, 0.15, 0.6, 2.2, 5.8, 14.7, 37.0, 100.0])
    reflectivity = 0.15 * depth / (2 + 0.15 * depth)
    reflectivity[0] = np.nanmean(reflectivity[2:6])
    enough = looks >= 200
    share = np.where(enough[..., None, None], counts / np.where(looks > 0, looks, 1)[..., None, None], 0.0)
    boxes = enough.sum(1)
    rows = share.sum(1) / np.where(boxes > 0, boxes, 1)[:, None, None]
    result = {}
    for belt, edge in (("globe", 91), ("60S-60N", 60), ("30S-30N", 30)):
        area = np.cos(np.deg2rad(latitude)) * (np.abs(latitude) < edge) * (boxes >= 30)
        lit = area * sunlight
        for layer, bins in MISR_LAYERS.items():
            inside = rows[:, bins]
            result[f"{layer} | cover | {belt}"] = 100 * float(area @ inside.sum((1, 2)) / area.sum())
            result[f"{layer} | weighted | {belt}"] = 100 * float(
                lit @ (inside.sum(1) @ reflectivity) / lit.sum()
            )
    stamp = path.stem[-6:]
    return f"{stamp[:4]}-{stamp[4:]}", result


def ecmwf_cloud_cover(layer, edge=30):
    """Cover of the clouds of a layer ("lcc", "mcc", "hcc") in five ECMWF runs, per cent of the belt within
    EDGE.
    """
    data = np.load(OVER_OBSERVED_OCEAN / f"ifsfield_avg_{layer}_frac.npz")
    weights = np.cos(np.deg2rad(LATITUDES)) * (np.abs(LATITUDES) < edge)
    return pd.Series(100 * (data["boxes"].mean(2) @ weights) / weights.sum(), data["months"].astype(str))
