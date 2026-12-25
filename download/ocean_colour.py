"""Daylight at the sea surface (PAR) from ocean-colour cameras, monthly, 9 km, averaged to 1 degree.

Writes  data/extract/{seawifs,meris,aqua,terra,npp,n20}_par/*.nc: `par` (einstein per m2 and day) and `pixels`, the number of the 144
        original pixels of a cell that have a value
Usage   python download/ocean_colour.py [seawifs] [meris] [aqua] [terra] [npp] [n20]            needs EARTHDATA_TOKEN
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sunlight.fetch import add_to_manifest, download, secret, session
from sunlight.paths import REDUCED

ARCHIVE = "https://obdaac-tea.earthdatacloud.nasa.gov/ob-cumulus-prod-public/"
CAMERAS = {  # name in the archive, first and last month
    "seawifs": ("SEASTAR_SEAWIFS_GAC", "1997-09", "2010-12"),
    "meris": ("ENVISAT_MERIS_RR", "2002-04", "2012-04"),
    "aqua": ("AQUA_MODIS", "2002-07", "2025-12"),
    "terra": ("TERRA_MODIS", "2019-01", "2025-12"),
    "npp": ("SNPP_VIIRS", "2012-01", "2026-05"),
    "n20": ("JPSS1_VIIRS", "2017-12", "2026-11"),
}


def on_one_degree(daylight):
    """Means over 12 by 12 pixels, south to north, 0 to 360 E; the original begins at 90 N and 180 W."""
    cells = daylight.reshape(180, 12, 360, 12).swapaxes(1, 2).reshape(180, 360, 144)
    number = np.isfinite(cells).sum(-1)
    means = np.where(number > 0, np.nansum(cells, -1) / np.maximum(number, 1), np.nan)
    return (np.roll(values[::-1], 180, 1) for values in (means, number))


def main(camera):
    name, first, last = CAMERAS[camera]
    folder = REDUCED / f"{camera}_par"
    folder.mkdir(parents=True, exist_ok=True)
    connection = session(secret("EARTHDATA_TOKEN"))
    for month in pd.period_range(first, last, freq="M"):
        result = folder / f"{camera}_par_{month:%Y%m}.nc"
        if result.exists():
            continue
        address = f"{ARCHIVE}{name}.{month.start_time:%Y%m%d}_{month.end_time:%Y%m%d}.L3m.MO.PAR.par.9km.nc"
        with tempfile.TemporaryDirectory(dir=folder) as scratch:
            path = Path(scratch) / "par.nc"
            try:
                checksum = download(address, path, connection, starts_with=b"\x89HDF")
            except requests.HTTPError as error:
                print(
                    f"  {result.name}: {error.response.status_code}", flush=True
                )  # some months do not exist
                continue
            with xr.open_dataset(path) as data:
                daylight, pixels = on_one_degree(data.par.values.astype(float))
        fields = {
            "par": (("lat", "lon"), daylight.astype("f4")),
            "pixels": (("lat", "lon"), pixels.astype("i2")),
        }
        data = xr.Dataset(fields, {"lat": np.arange(-89.5, 90), "lon": np.arange(0.5, 360)})
        data.to_netcdf(result, encoding={name: {"zlib": True} for name in fields})
        add_to_manifest(folder, {result.name: {"url": address, "sha256": checksum}})


if __name__ == "__main__":
    for camera in sys.argv[1:] or CAMERAS:
        main(camera)
