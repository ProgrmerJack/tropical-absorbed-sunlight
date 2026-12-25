"""Reduce the monthly cloud products to what the other scripts read.

  clouds     CERES fluxes by cloud type: effect of low, middle and high clouds on the absorbed sunlight, boxes of 5 degrees
  misr       MISR counts of cloud tops: cover by height, belts
  droplets   MODIS and VIIRS: number of droplets in liquid clouds, boxes of 5 degrees over the sea
  plumes     sulphate that every source of sulphur dioxide puts over every box, with mean winds

Reads   data/extract/{fbct42_ta_4a,fbct42_n20_1b,misr_cod_g,myd08_m3,mod08_m3,cldprop_snpp,cldprop_n20},
        data/raw/era5_invariant, data/raw/so2_catalogue, data/extract/m2tmnxslv, CERES EBAF
Writes  work/ceres_cloud_layers.npz, work/droplets.npz, work/plumes.npz, results/clouds/misr_months.csv
Usage   python analysis/00_prepare.py [clouds] [misr] [droplets] [plumes]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sunlight import droplets, sulphate
from sunlight.clouds import reduce_ceres_month, reduce_misr_month
from sunlight.parallel import in_parallel
from sunlight.paths import CERES, REDUCED, RESULTS, WORK


def ceres_cloud_layers():
    result = {}
    for name, folder in (("terra_aqua", "fbct42_ta_4a"), ("noaa20", "fbct42_n20_1b")):
        files = sorted((REDUCED / folder).glob("*.nc"))
        months, layers = zip(*in_parallel(reduce_ceres_month, files, chunksize=4))
        result[f"{name}_months"] = np.array(months)
        result[f"{name}_boxes"] = np.stack([np.stack(layer) for layer in layers])
        print(f"  CERES cloud types, {name}: {len(months)} months, {months[0]} to {months[-1]}", flush=True)
    np.savez(WORK / "ceres_cloud_layers.npz", **result)


def misr_months():
    sunlight = xr.open_dataset(CERES).solar_mon.sel(time=slice("2003-01", "2018-12")).mean("lon")
    sunlight = sunlight.groupby("time.month").mean().values
    files = sorted((REDUCED / "misr_cod_g").glob("*.nc"))
    jobs = [(path, sunlight[int(path.stem[-2:]) - 1]) for path in files]
    table = pd.DataFrame(dict(in_parallel(reduce_misr_month, jobs, chunksize=4))).T.sort_index()
    (RESULTS / "clouds").mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(RESULTS / "clouds" / "misr_months.csv")
    print(f"  MISR: {len(table)} months, {table.index[0]} to {table.index[-1]}", flush=True)


def droplet_numbers():
    result = {}
    for satellite in droplets.SATELLITES:
        rows = in_parallel(droplets.reduce_month, droplets.files_of(satellite), chunksize=8)
        result[f"{satellite} months"] = np.array([row[0] for row in rows])
        for k, quantity in enumerate(droplets.QUANTITIES, 1):
            result[f"{satellite} {quantity}"] = np.stack([row[k] for row in rows]).astype("f4")
        print(f"  droplets, {satellite}: {len(rows)} months, {rows[0][0]} to {rows[-1][0]}", flush=True)
    np.savez(WORK / "droplets.npz", **result)


def mean_winds():
    """Mean winds at 10 m of every calendar month, 2005-2017, on cells of 1 degree (MERRA-2)."""
    latitude, longitude = np.arange(-89.5, 90), np.arange(0.5, 360)
    winds = {"U10M": np.zeros((12, 180, 360)), "V10M": np.zeros((12, 180, 360))}
    for month in range(1, 13):
        files = [REDUCED / "m2tmnxslv" / f"m2tmnxslv_{year}{month:02d}.nc" for year in range(2005, 2018)]
        data = [xr.open_dataset(path).squeeze() for path in files if path.exists()]
        for name, field in winds.items():
            mean = sum(part[name] for part in data) / len(data)
            mean = mean.assign_coords(lon=mean.lon % 360).sortby("lon")
            east, west = mean.lon.values[0] + 360, mean.lon.values[-1] - 360
            around = mean.pad(lon=(1, 1), mode="wrap").assign_coords(lon=np.r_[west, mean.lon.values, east])
            field[month - 1] = around.interp(lat=latitude, lon=longitude).values
    return winds["U10M"], winds["V10M"]


def plumes_of_sulphate():
    """300 parcels from every source drift for 20 days with 1.2 times the wind at 10 m and are mixed (500,000 m2 s-1).

    Sulphur dioxide turns into sulphate in 2 days, sulphate is lost in 4.
    """
    catalogue = sulphate.sources()
    eastward, northward = mean_winds()
    random = np.random.default_rng(181)
    parcels, step, earth = 300, 21600.0, 6.371e6  # step in seconds, radius of the Earth in m
    days = step / 86400
    mixing = np.sqrt(2 * 5e5 * step)
    to_sulphate, lost = 2.0, 4.0
    n = len(catalogue.name)
    column = np.zeros((n, 24 * 72))
    source = np.repeat(np.arange(n)[:, None], parcels, 1)
    for month in range(12):
        latitude = np.repeat(catalogue.latitude[:, None], parcels, 1)
        longitude = np.repeat(catalogue.longitude[:, None], parcels, 1)
        for k in range(80):
            row = np.clip((latitude + 90).astype(int), 0, 179)
            place = (longitude % 360).astype(int)
            cosine = np.maximum(np.cos(np.deg2rad(latitude)), 0.1)
            north = 1.2 * northward[month][row, place] * step + mixing * random.normal(size=latitude.shape)
            latitude = np.clip(latitude + np.rad2deg(north / earth), -89, 89)
            east = 1.2 * eastward[month][row, place] * step + mixing * random.normal(size=latitude.shape)
            longitude = (longitude + np.rad2deg(east / earth / cosine)) % 360
            age = (k + 1) * days
            sulphate_left = lost / (lost - to_sulphate) * (np.exp(-age / lost) - np.exp(-age / to_sulphate))
            inside = np.abs(latitude) < 60
            box = ((latitude + 60) // 5).astype(int) * 72 + (longitude // 5).astype(int)
            np.add.at(
                column, (source[inside], np.clip(box[inside], 0, 1727)), sulphate_left * days / parcels / 12
            )
    south = np.arange(-57.5, 60, 5)
    height = np.sin(np.deg2rad(south + 2.5)) - np.sin(np.deg2rad(south - 2.5))
    area = height[:, None] * np.ones(72) * earth**2 * np.deg2rad(5)
    column = column * (1e6 / 365.25) * 1e6 / area.ravel()  # kt per year -> kg per day -> mg per m2
    np.savez_compressed(WORK / "plumes.npz", column=column.astype("f4"), name=catalogue.name)
    print(f"  plumes of {n} sources", flush=True)


STAGES = {
    "clouds": ceres_cloud_layers,
    "misr": misr_months,
    "droplets": droplet_numbers,
    "plumes": plumes_of_sulphate,
}

if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
