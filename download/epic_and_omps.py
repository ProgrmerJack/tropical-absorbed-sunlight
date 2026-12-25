"""Two further witnesses of the brightness of the clouds, daily files averaged to months on 1 degree.

  epic      daylight at the sea surface from EPIC on DSCOVR, version 2 -> data/extract/epic_par
  omps_n20  reflectivity at 331 nm from OMPS on NOAA-20 -> data/extract/omps_n20_par
  omps_npp  the same on Suomi NPP -> data/extract/omps_npp_par

Only the bytes of one field are read of every file. `pixels` is the share of days and original cells with a value, times 144.
A month needs fifteen days.

Usage   python download/epic_and_omps.py [epic] [omps_n20] [omps_npp]            needs EARTHDATA_TOKEN
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import requests
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sunlight.fetch import RemoteFile, granules_of_collection, secret
from sunlight.paths import REDUCED

SOURCES = {  # collection, field, latitude, longitude, cells to a degree, first and last month
    "epic": ("C3861596582-LARC_CLOUD", "Level-3_smi/PAR_l3smi", 6, "2015-07", "2025-12"),
    "omps_n20": ("C4278643150-GES_DISC", "Reflectivity331", 1, "2018-02", "2026-05"),
    "omps_npp": ("C1393527975-GES_DISC", "Reflectivity331", 1, "2018-02", "2026-05"),
}


def day_of(address):
    """YYYYMMDD from the name of a file."""
    parts = address.split("/")[-1].split("_")
    if "EPIC" in address:
        return parts[5]
    return parts[3][:4] + parts[3][5:9]  # 2018m0215


def one_day(address, source, token):
    """The field on 1 degree: sums and numbers of the values of every cell, south to north, 0 to 360 E."""
    _, field, fine, *_ = SOURCES[source]
    with h5py.File(RemoteFile(address, token, page=1 << 20 if source == "epic" else 1 << 17), "r") as file:
        values = file[field][:].astype(float)
        if source == "epic":
            latitude, longitude = file["Level-3_smi/lat_l3smi"][:3, 0], file["Level-3_smi/lon_l3smi"][0, :3]
        else:
            latitude, longitude = file["Latitude"][:3], file["Longitude"][:3]
    values = np.where((values < 0) | (values > 200), np.nan, values)
    values = values[::-1] if latitude[1] < latitude[0] else values
    values = np.roll(values, values.shape[1] // 2, 1) if longitude[0] < -90 else values
    cells = values.reshape(180, fine, 360, fine).swapaxes(1, 2).reshape(180, 360, fine * fine)
    return np.nansum(cells, -1), np.isfinite(cells).sum(-1)


def one_month(job):
    source, month, token = job
    collection, _, fine, *_ = SOURCES[source]
    result = REDUCED / f"{source}_par" / f"{source}_par_{month:%Y%m}.nc"
    if result.exists():
        return result.name
    period = f"{month.start_time:%Y-%m-%d}T01:00:00Z,{month.end_time:%Y-%m-%d}T23:00:00Z"
    days = {}
    for address in granules_of_collection(collection, period, (".h5", ".nc", ".he5")):
        if day_of(address)[:6] == f"{month:%Y%m}":  # of several versions of a day the one made last
            days[day_of(address)] = max(days.get(day_of(address), ""), address)
    total, number, used = np.zeros((180, 360)), np.zeros((180, 360)), 0
    for _, address in sorted(days.items()):
        try:
            sums, counts = one_day(address, source, token)
        except (OSError, requests.RequestException):
            continue
        total, number, used = total + sums, number + counts, used + 1
    if used < 15:
        return f"{result.name}: only {used} days"
    means = np.where(number > 0, total / np.maximum(number, 1), np.nan)
    fields = {
        "par": (("lat", "lon"), means.astype("f4")),
        "pixels": (("lat", "lon"), np.round(144 * number / (fine * fine * used)).astype("i2")),
    }
    data = xr.Dataset(fields, {"lat": np.arange(-89.5, 90), "lon": np.arange(0.5, 360)}, {"days": used})
    data.to_netcdf(result, encoding={name: {"zlib": True} for name in fields})
    return result.name


if __name__ == "__main__":
    token = secret("EARTHDATA_TOKEN")
    for source in sys.argv[1:] or SOURCES:
        (REDUCED / f"{source}_par").mkdir(parents=True, exist_ok=True)
        months = pd.period_range(*SOURCES[source][3:], freq="M")
        with ProcessPoolExecutor(6) as pool:
            for name in pool.map(one_month, [(source, month, token) for month in months]):
                print(f"  {name}", flush=True)
