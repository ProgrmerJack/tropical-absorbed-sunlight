"""Effective cloud cover by height from the infrared sounder AIRS, version 7, monthly, day and night passes.

Three layers (up to 680 hPa, 680-440 hPa, above 440 hPa) and all clouds; only these fields are read (OPeNDAP).

Writes  data/extract/airs_clouds/airs_clouds_YYYYMM.nc
Usage   python download/airs_clouds.py            needs EARTHDATA_TOKEN
"""

import io
import sys
import urllib.parse
from pathlib import Path

import h5py
import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sunlight.fetch import add_to_manifest, granules, read, secret, session
from sunlight.paths import REDUCED

ADDRESS = "https://opendap.earthdata.nasa.gov/collections/C1701805662-GES_DISC/granules/{title}.dap.nc4?dap4.ce={wanted}"
NODES = {"A": "ascending", "D": "descending"}  # 13:30 and 01:30 local time
FIELDS = {
    f"{name}_{letter}": f"{node}/Data_Fields/{name}_{letter}"
    for name in ("CoarseCloudFrc", "CloudFrc")
    for letter, node in NODES.items()
}


def main():
    folder = REDUCED / "airs_clouds"
    folder.mkdir(parents=True, exist_ok=True)
    connection = session(secret("EARTHDATA_TOKEN"))
    wanted = ";".join(["/" + place for place in FIELDS.values()] + ["/location/Data_Fields/Latitude"])
    for granule in granules("AIRS3STM", "7.0", "2003-01-02T00:00:00Z,2025-12-31T00:00:00Z"):
        result = folder / f"airs_clouds_{granule['start'][:7].replace('-', '')}.nc"
        if result.exists():
            continue
        title = urllib.parse.quote(granule["title"])
        address = ADDRESS.format(title=title, wanted=urllib.parse.quote(wanted))
        with h5py.File(io.BytesIO(read(address, connection)), "r") as file:
            latitude = file["location/Data_Fields/Latitude"][()][:, 0]
            fields = {}
            for name, place in FIELDS.items():
                values = file[place][()].astype("f4")
                values = np.where((values < -9000) | ~np.isfinite(values), np.nan, values)
                fields[name] = (("layer", "lat", "lon")[-values.ndim :], values)
        data = xr.Dataset(fields, {"lat": latitude, "lon": np.arange(-179.5, 180)}).sortby("lat")
        data.to_netcdf(result, encoding={name: {"zlib": True} for name in fields})
        add_to_manifest(folder, {result.name: {"url": address}})
        print(f"  {result.name}", flush=True)


if __name__ == "__main__":
    main()
