"""Relative humidity of the lower air over the tropical oceans in ERA5, MERRA-2, JRA-3Q and by the infrared sounder AIRS.

Monthly means between 30 S and 30 N, 2003-2023, at 925, 850, 700, 600 and 500 hPa (Supplementary Note 14). For the reanalyses it
is worked out from specific humidity and temperature.

Writes  data/extract/air_humidity/records.nc
Usage   python download/humidity_records.py
Needs EARTHDATA_TOKEN for MERRA-2 and AIRS, and CDSAPI_KEY for ERA5 in 2023. JRA-3Q is under CC BY-NC-SA 4.0.
"""

import io
import sys
import tempfile
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from reanalyses import SUBSETS, jra3q_file

from sunlight.fetch import download, granules, read, secret, session
from sunlight.paths import RAW, REDUCED

LEVELS = (925, 850, 700, 600, 500)
MONTHS = [str(month) for month in pd.period_range("2003-01", "2023-12", freq="M")]
OPENDAP = (
    "https://opendap.earthdata.nasa.gov/collections/{collection}/granules/{title}.dap.nc4?dap4.ce={wanted}"
)


def saturation_pressure(temperature):
    """Of water vapour over water, hPa (Bolton 1980)."""
    celsius = temperature - 273.15
    return 6.112 * np.exp(17.67 * celsius / (celsius + 243.5))


def relative_humidity(specific, temperature, level):
    return 100 * specific * level / (0.622 + 0.378 * specific) / saturation_pressure(temperature)


def over_tropical_oceans(field):
    """Area mean over the sea, 30 S-30 N; land by the nearest point of the ERA5 mask."""
    latitude, longitude = (field[name].values for name in ("lat", "lon"))
    mask = xr.open_dataset(RAW / "era5_invariant" / "era5_lsm.nc").lsm.squeeze()
    rows = np.abs(mask.latitude.values[:, None] - latitude).argmin(0)
    apart = (mask.longitude.values[:, None] - longitude % 360 + 180) % 360 - 180
    sea = mask.values[np.ix_(rows, np.abs(apart).argmin(0))] < 0.5
    values = field.values.astype(float)
    weights = np.cos(np.deg2rad(latitude))[:, None] * (np.abs(latitude) < 30)[:, None]
    weights = weights * sea * np.isfinite(values)
    return float((np.nan_to_num(values) * weights).sum() / weights.sum())


def of_era5():
    """From the archive of NSF NCAR to 2022, from the Climate Data Store for 2023."""
    result = {}
    for level in LEVELS:
        for year in range(2003, 2023):
            fields = {}
            for name, code in (("Q", "128_133_q"), ("T", "128_130_t")):
                address = (
                    f"{SUBSETS}e5.moda.an.pl/{year}/e5.moda.an.pl.{code}.ll025sc.{year}010100_{year}120100.nc"
                    f"?var={name}&vertCoord={level}&north=59.5&south=-59.5&west=0.5&east=359.5&horizStride=4"
                    "&temporal=all&accept=netcdf"
                )
                data = xr.open_dataset(io.BytesIO(read(address)), engine="scipy")
                fields[name] = data[name].squeeze().rename(latitude="lat", longitude="lon")
            for i in range(12):
                humidity = relative_humidity(fields["Q"][i], fields["T"][i], level)
                result[f"{year}-{i + 1:02d}", level] = over_tropical_oceans(humidity)
    import cdsapi

    request = {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": ["specific_humidity", "temperature"],
        "pressure_level": [str(level) for level in LEVELS],
        "year": ["2023"],
        "month": [f"{month:02d}" for month in range(1, 13)],
        "time": ["00:00"],
        "area": [59.5, 0.5, -59.5, 359.5],
        "data_format": "netcdf",
        "download_format": "unarchived",
    }
    with tempfile.TemporaryDirectory(dir=REDUCED) as folder:
        path = f"{folder}/era5.nc"
        client = cdsapi.Client(url="https://cds.climate.copernicus.eu/api", key=secret("CDSAPI_KEY"))
        client.retrieve("reanalysis-era5-pressure-levels-monthly-means", request, path)
        data = (
            xr.open_dataset(path).load().isel(latitude=slice(None, None, 4), longitude=slice(None, None, 4))
        )
    data = data.rename(latitude="lat", longitude="lon")
    for i in range(12):
        for level in LEVELS:
            month = data.isel(valid_time=i).sel(pressure_level=level)
            humidity = relative_humidity(month.q, month.t, level)
            result[f"2023-{i + 1:02d}", level] = over_tropical_oceans(humidity)
    return result


def of_merra2():
    connection, result = session(secret("EARTHDATA_TOKEN")), {}
    wanted = "/QV[0][0:41][60:300][0:575];/T[0][0:41][60:300][0:575];/lev;/lat[60:300];/lon"
    for granule in granules("M2IMNPASM", "5.12.4", "2003-01-02T00:00:00Z,2023-12-31T00:00:00Z"):
        title = urllib.parse.quote(granule["title"])
        address = OPENDAP.format(
            collection="C1276812904-GES_DISC", title=title, wanted=urllib.parse.quote(wanted)
        )
        data = xr.open_dataset(io.BytesIO(read(address, connection)), engine="h5netcdf").isel(time=0)
        for level in LEVELS:
            layer = data.sel(lev=level).load()
            layer = layer.where((layer.QV < 1) & (layer.T < 400))  # points below the ground hold 1e15
            humidity = relative_humidity(layer.QV, layer.T, level)
            result[granule["start"][:7], level] = over_tropical_oceans(humidity)
    return result


def of_jra3q():
    result = {}
    for month in MONTHS:
        fields = {}
        for name, code in (("q", "0_1_0.spfh-pres"), ("t", "0_0_0.tmp-pres")):
            with tempfile.TemporaryDirectory(dir=REDUCED) as folder:
                path = Path(folder) / "jra.nc"
                download(jra3q_file("anl_p125", f"{code}-an-ll125-mn", month), path, attempts=8)
                with xr.open_dataset(path) as data:
                    field = data[next(v for v in data.data_vars if v.endswith("-mn"))]
                    levels = [float(level) for level in LEVELS]
                    fields[name] = field.sel(pressure_level=levels).squeeze("time", drop=True).load()
        for i, level in enumerate(LEVELS):
            humidity = relative_humidity(fields["q"][i], fields["t"][i], level)
            result[month, level] = over_tropical_oceans(humidity)
    return result


def of_airs():
    """Mean of the passes of the day and of the night, where both or one of them exist."""
    connection, result = session(secret("EARTHDATA_TOKEN")), {}
    names = {"RelHum_A": "ascending", "RelHum_D": "descending"}
    fields = [f"/{node}/Data_Fields/{name}[1:1:5][0:1:179][0:1:359]" for name, node in names.items()]
    wanted = ";".join([*fields, "/location/Data_Fields/Latitude", "/location/Data_Fields/Longitude"])
    import h5py

    for granule in granules("AIRS3STM", "7.0", "2003-01-02T00:00:00Z,2023-12-31T00:00:00Z"):
        title = urllib.parse.quote(granule["title"])
        address = OPENDAP.format(
            collection="C1701805662-GES_DISC", title=title, wanted=urllib.parse.quote(wanted)
        )
        with h5py.File(io.BytesIO(read(address, connection)), "r") as file:
            passes = [file[f"{node}/Data_Fields/{name}"][()].astype(float) for name, node in names.items()]
            latitude, longitude = (file[f"location/Data_Fields/{n}"][()] for n in ("Latitude", "Longitude"))
        humidity = np.nanmean([np.where(values < -9000, np.nan, values) for values in passes], 0)
        place = {"lat": latitude[:, 0], "lon": longitude[0]}
        for i, level in enumerate(LEVELS):
            result[granule["start"][:7], level] = over_tropical_oceans(
                xr.DataArray(humidity[i], place, ("lat", "lon"))
            )
    return result


def main():
    records = {"ERA5": of_era5, "MERRA-2": of_merra2, "JRA-3Q": of_jra3q, "AIRS": of_airs}
    values = np.full((len(records), len(MONTHS), len(LEVELS), 1), np.nan)
    for i, (name, fetch) in enumerate(records.items()):
        for (month, level), value in fetch().items():
            values[i, MONTHS.index(month), LEVELS.index(level), 0] = value
        print(f"  {name}: {np.isfinite(values[i, :, 2, 0]).sum()} months", flush=True)
    dims = ("record", "month", "level", "area")
    place = {"record": list(records), "month": MONTHS, "level": list(LEVELS), "area": ["ocean 30S-30N"]}
    folder = REDUCED / "air_humidity"
    folder.mkdir(parents=True, exist_ok=True)
    xr.Dataset({"rh": (dims, values)}, place).to_netcdf(folder / "records.nc")


if __name__ == "__main__":
    main()
