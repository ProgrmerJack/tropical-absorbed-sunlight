"""Reanalyses and runs that are drawn to the observed air: sunlight, pressure and temperature, monthly.

  era5       ERA5, 1998-2022, every fourth point of 0.25 degree, from the archive of NSF NCAR: arriving and net sunlight at the top
             of the atmosphere, pressure at sea level, temperature at 700 hPa -> data/raw/era5_toa_sw_gdex, era5_state_gdex
  era5_late  ERA5 after 2022. Sunlight: four hours of every third day, from Google's public copy -> data/extract/era5_recent.nc.
             Pressure 2020-2025 from the Climate Data Store -> data/raw/era5_monthly (needs CDSAPI_KEY)
  era5_air   ERA5, temperature on ten pressure levels, 2010, 60 S-60 N -> data/raw/era5_gdex_q, era5_gdex_plt (100 hPa)
  merra2     sunlight (M2TMNXRAD) and temperature at 700 hPa (M2IMNPASM) -> data/extract/m2_rad, m2_tlev (needs EARTHDATA_TOKEN)
  jra3q      JRA-3Q: sunlight, pressure at sea level, temperature at 700 hPa, from the archive of NSF NCAR
             -> data/extract/jra3q_rad, jra3q_mon, jra3q_tlev
  older      JRA-55 (reflected sunlight, GRIB) and NCEP-DOE Reanalysis 2 -> data/raw/jra55_uswrf, ncep_r2
  replay     replay of NOAA's coupled forecast model, GEFS version 13, 1994-2023: zonal means -> data/extract/ufs_replay/iau.nc
  gmi        MERRA-2 GMI, 2000-2023: zonal means -> data/extract/merra2_gmi.nc
  boxes      reflected sunlight of all of these, of CERES and of the eight new models on boxes of 5 degrees, 2000-2021
             -> data/extract/real_weather_boxes.nc

Usage   python download/reanalyses.py [STAGE ...]
Everything is public; only two stages need a login. JRA-3Q is under CC BY-NC-SA 4.0.
"""

import calendar
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sunlight.fetch import RemoteFile, add_to_manifest, download, granules, secret, session
from sunlight.grids import LATITUDES, LONGITUDES, to_boxes
from sunlight.paths import CERES, RAW, REDUCED
from sunlight.satellites import months_of

GDEX = "https://tds.gdex.ucar.edu/thredds/fileServer/files/g/"
SECONDS_OF_A_DAY = 86400


def months_between(first, last):
    return [f"{period}" for period in pd.period_range(first, last, freq="M")]


def reduce_and_keep(address, result, reduce, connection=None):
    """Fetch a file, keep what REDUCE makes of it, and note where it came from."""
    if result.exists():
        return
    result.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=REDUCED) as folder:
        original = Path(folder) / "file.nc"
        checksum = download(address, original, connection)
        with xr.open_dataset(original) as data:
            reduce(data).to_netcdf(result)
    add_to_manifest(result.parent, {result.name: {"url": address, "sha256": checksum}})


# --- ERA5 ---------------------------------------------------------------------------------------------------

SUBSETS = "https://thredds.rda.ucar.edu/thredds/ncss/grid/files/g/d633001/"
ERA5_FIELDS = (  # folder, variable, group, code, level, first year
    ("era5_toa_sw_gdex", "TSR", "e5.moda.fc.sfc.accumu", "128_178_tsr", "", 1998),
    ("era5_toa_sw_gdex", "TISR", "e5.moda.fc.sfc.accumu", "128_212_tisr", "", 1998),
    ("era5_state_gdex", "MSL", "e5.moda.an.sfc", "128_151_msl", "", 2000),
    ("era5_state_gdex", "T", "e5.moda.an.pl", "128_130_t", "&vertCoord=700", 2000),
)


def era5_subset(result, variable, group, code, year, area, options=""):
    """Every fourth point of one year of monthly fields; AREA: latitudes and longitudes of the outermost points."""
    if result.exists():
        return
    south, north, west, east = area
    address = (
        f"{SUBSETS}{group}/{year}/{group}.{code}.ll025sc.{year}010100_{year}120100.nc?var={variable}{options}"
        f"&north={north}&south={south}&west={west}&east={east}&horizStride=4&temporal=all&accept=netcdf"
    )
    checksum = download(address, result)
    with xr.open_dataset(result) as data:  # the server has once answered with the result of another request
        shape = data[variable].squeeze().shape
        years = {int(str(time)[:4]) for time in data.time.values}
    if shape != (12, int(north - south) + 1, int(east - west) + 1) or years != {year}:
        result.unlink()
        raise OSError(f"{result.name}: not the field that was asked for")
    add_to_manifest(result.parent, {result.name: {"url": address, "sha256": checksum}})


def era5_year(job):
    (folder, variable, group, code, level, _), year = job
    result = RAW / folder / f"era5_{variable.lower()}_{year}.nc"
    era5_subset(result, variable, group, code, year, (-90, 90, 0, 359.75), level)


def era5():
    jobs = [(field, year) for field in ERA5_FIELDS for year in range(field[5], 2023)]
    with ProcessPoolExecutor(1) as pool:  # one at a time: the manifest is written after every file
        list(pool.map(era5_year, jobs))


def era5_air():
    for level in (1000, 925, 850, 700, 600, 500, 400, 300, 200, 100):
        folder = "era5_gdex_plt" if level == 100 else "era5_gdex_q"
        result = RAW / folder / f"era5_t_{level}_2010.nc"
        area = (-59.5, 59.5, 0.5, 359.5)
        era5_subset(result, "T", "e5.moda.an.pl", "128_130_t", 2010, area, f"&vertCoord={level}")


GOOGLE = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"


def era5_late():
    data = xr.open_zarr(GOOGLE, storage_options={"token": "anon"}, chunks=None)
    names = {"absorbed": "top_net_solar_radiation", "incoming": "toa_incident_solar_radiation"}
    days = pd.date_range("2022-01-01", "2026-11-30", freq="3D")
    times = [day + pd.Timedelta(hours=hour) for day in days for hour in (0, 6, 12, 18)]

    def zonal(time):
        fields = (data[name].sel(time=np.datetime64(time)).values for name in names.values())
        return [field.astype(float).mean(1) / 3600 for field in fields]  # sums over an hour, J m-2

    by_month = {}
    with ThreadPoolExecutor(12) as pool:
        for time, rows in zip(times, pool.map(zonal, times)):
            by_month.setdefault(f"{time:%Y-%m}", []).append(rows)
    months = sorted(by_month)
    fields = {
        name: (("month", "lat"), np.array([np.mean([rows[k] for rows in by_month[m]], 0) for m in months]))
        for k, name in enumerate(names)
    }
    result = xr.Dataset(fields, {"month": months, "lat": data.latitude.values})
    result.to_netcdf(REDUCED / "era5_recent.nc")

    import cdsapi

    request = {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": ["mean_sea_level_pressure"],
        "year": [str(year) for year in range(2020, 2026)],
        "month": [f"{month:02d}" for month in range(1, 13)],
        "time": ["00:00"],
        "data_format": "netcdf",
        "download_format": "unarchived",
        "grid": ["1.0", "1.0"],
    }
    target = RAW / "era5_monthly" / "era5_sl_2020-2025.nc"
    target.parent.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client(url="https://cds.climate.copernicus.eu/api", key=secret("CDSAPI_KEY"))
    client.retrieve("reanalysis-era5-single-levels-monthly-means", request, str(target))


# --- MERRA-2 ------------------------------------------------------------------------------------------------


def merra2_sunlight(data):
    fields = data[["SWTNT", "SWTNTCLR", "SWTDN"]].load()
    return fields.isel(lon=slice(0, 576)).coarsen(lon=8).mean()


def merra2_temperature(data):
    return data[["T"]].sel(lev=[700.0]).load().rename(T="t").isel(time=0, drop=True)


def merra2():
    connection = session(secret("EARTHDATA_TOKEN"))
    period = "2001-01-01T00:00:00Z,2025-12-31T23:59:59Z"
    for product, folder, reduce in (
        ("M2TMNXRAD", "m2_rad", merra2_sunlight),
        ("M2IMNPASM", "m2_tlev", merra2_temperature),
    ):
        for granule in granules(product, "5.12.4", period):
            stamp = granule["start"][:7].replace("-", "")
            result = REDUCED / folder / f"{folder}_{stamp}.nc"
            reduce_and_keep(granule["address"], result, reduce, connection)


# --- Japan Meteorological Agency ----------------------------------------------------------------------------


def jra3q_file(kind, name, month):
    """Files of analyses end at 18 UTC of the last day, those of forecasts at 23 UTC."""
    year, number = month.split("-")
    last = calendar.monthrange(int(year), int(number))[1]
    hour = "23" if "-fc-" in name else "18"
    file = f"jra3q-ms-mn.{kind}.{name}.{year}{number}0100_{year}{number}{last}{hour}.nc"
    return f"{GDEX}d640002/{kind}/{year}{number}/{file}"


def jra3q_month(folder, fields, month):
    """FIELDS: {name in the result: (kind of file, name in the archive, level)}."""
    result = REDUCED / folder / f"{folder}_{month.replace('-', '')}.nc"
    if result.exists():
        return
    result.parent.mkdir(parents=True, exist_ok=True)
    kept, sources = {}, {}
    with tempfile.TemporaryDirectory(dir=REDUCED) as scratch:
        for name, (kind, archive_name, level) in fields.items():
            address = jra3q_file(kind, archive_name, month)
            path = Path(scratch) / f"{name}.nc"
            sources[name] = {"url": address, "sha256": download(address, path, attempts=8)}
            with xr.open_dataset(path) as data:
                field = data[next(v for v in data.data_vars if v.endswith("-mn") or "wrf" in v)]
                field = field.sel(pressure_level=[level]) if level else field
                kept[name] = field.squeeze("time", drop=True).load()
    xr.Dataset(kept).sortby("lat").to_netcdf(result)
    add_to_manifest(result.parent, {result.name: sources})


def jra3q():
    sets = {
        "jra3q_rad": {
            "uswrf": ("fcst_phy2m125", "0_4_8.uswrf1have-toa-fc-ll125-mn", None),
            "dswrf": ("fcst_phy2m125", "0_4_7.dswrf1have-toa-fc-ll125-mn", None),
        },
        "jra3q_mon": {"psl": ("anl_surf125", "0_3_1.prmsl-msl-an-ll125-mn", None)},
        "jra3q_tlev": {"t": ("anl_p125", "0_0_0.tmp-pres-an-ll125-mn", 700.0)},
    }
    first = {"jra3q_rad": "2001-01", "jra3q_mon": "2000-03", "jra3q_tlev": "2003-01"}
    for folder, fields in sets.items():
        for month in months_between(first[folder], "2025-12"):
            jra3q_month(folder, fields, month)


def older():
    for year in range(2000, 2024):
        path = RAW / "jra55_uswrf" / f"{year}.grib"
        address = f"{GDEX}d628001/fcst_phy2m125/{year}/fcst_phy2m125.211_uswrf.{year}01_{year}12"
        if not path.exists():
            add_to_manifest(path.parent, {path.name: {"url": address, "sha256": download(address, path)}})
    path = RAW / "ncep_r2" / "uswrf.ntat.mon.mean.nc"
    address = "https://downloads.psl.noaa.gov/Datasets/ncep.reanalysis2.derived/gaussian_grid/" + path.name
    if not path.exists():
        add_to_manifest(path.parent, {path.name: {"url": address, "sha256": download(address, path)}})


# --- runs drawn to the observed air -------------------------------------------------------------------------

REPLAY = "s3://noaa-ufs-gefsv13replay-pds/monthly_means/ds_bfg_iau.zarr"


def replay():
    data = xr.open_zarr(REPLAY, storage_options={"anon": True}, chunks=None)
    sines, weights = np.polynomial.legendre.leggauss(data.sizes["grid_yt"])
    latitude = np.rad2deg(np.arcsin(sines))[::-1]
    if np.abs(latitude - data.grid_yt.values).max() > 1e-3:
        raise ValueError("the rows are not those of the Gaussian grid")
    number = data.sizes["time"]
    fields = {}
    for name in ("uswrf_avetoa", "dswrf_avetoa", "ulwrf_avetoa"):
        with ThreadPoolExecutor(12) as pool:
            rows = pool.map(lambda i: data[name].isel(time=i).values.astype(float).mean(1), range(number))
            fields[name] = (("month", "lat"), np.stack(list(rows)).astype("f4"))
    fields["area"] = ("lat", weights[::-1] / 2)
    months = [str(period) for period in pd.period_range("1994-01", periods=number, freq="M")]
    result = REDUCED / "ufs_replay" / "iau.nc"
    result.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset(fields, {"month": months, "lat": latitude}).to_netcdf(result)


GMI = (
    "https://portal.nccs.nasa.gov/datashare/merra2_gmi/Y{year}/M{month}/"
    "MERRA2_GMI.tavg1_2d_rad_Nx.monthly.{year}{month}.nc4"
)


def gmi_month(month):
    """Zonal means of three fields; only their bytes are read."""
    import h5py

    address = GMI.format(year=month[:4], month=month[5:])
    with h5py.File(RemoteFile(address), "r") as file:
        zonal = [np.squeeze(file[name][:]).astype(float).mean(1) for name in ("SWTDN", "SWTNT", "LWTUP")]
        return file["lat"][:], zonal


def gmi():
    months = months_between("2000-01", "2023-12")
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(gmi_month, months))
    names = ("SWTDN", "SWTNT", "LWTUP")
    fields = {name: (("month", "lat"), np.array([row[1][k] for row in rows])) for k, name in enumerate(names)}
    xr.Dataset(fields, {"month": months, "lat": rows[0][0]}).to_netcdf(REDUCED / "merra2_gmi.nc")


# --- boxes --------------------------------------------------------------------------------------------------


def jra55_fields():
    """Months and maps of reflected sunlight."""
    import eccodes

    for path in sorted((RAW / "jra55_uswrf").glob("*.grib")):
        with open(path, "rb") as file:
            while (message := eccodes.codes_grib_new_from_file(file)) is not None:
                get = partial(eccodes.codes_get, message)
                if get("typeOfLevel") == "nominalTop":
                    rows, columns = get("Nj"), get("Ni")
                    ends = (get(f"latitudeOf{end}GridPointInDegrees") for end in ("First", "Last"))
                    values = eccodes.codes_get_values(message).reshape(rows, columns)
                    date = str(get("dataDate"))
                    longitude = np.arange(columns) * 360 / columns
                    yield f"{date[:4]}-{date[4:6]}", values, np.linspace(*ends, rows), longitude
                eccodes.codes_release(message)


def boxes():
    months = months_between("2000-01", "2021-12")
    result = {}

    def keep(name, month, field, latitude, longitude):
        maps = result.setdefault(name, np.full((len(months), 36, 72), np.nan))
        if month in months:
            maps[months.index(month)] = to_boxes(np.asarray(field, float), latitude, longitude)

    record = xr.open_dataset(CERES)
    for i, month in enumerate(months_of(record)):
        if month in months:
            keep("CERES", month, record.toa_sw_all_mon.values[i], record.lat.values, record.lon.values)
    models = np.load(REDUCED / "amip_maps_1deg" / "boxes_5deg.npz")  # download/cmip7.py maps
    result["ocean only"] = models["reflected"].astype(float).mean(0)
    for year in range(2000, 2022):
        net, sun = (
            xr.open_dataset(RAW / "era5_toa_sw_gdex" / f"era5_{name}_{year}.nc") for name in ("tsr", "tisr")
        )
        reflected = (sun.TISR.values.astype(float) - net.TSR.values) / SECONDS_OF_A_DAY
        for month, field in zip(months_of(net), reflected):
            keep("ERA5", month, field, net.latitude.values, net.longitude.values)
    for name, folder in (("MERRA-2", "m2_rad"), ("JRA-3Q", "jra3q_rad")):
        for path in sorted((REDUCED / folder).glob("*.nc")):
            data = xr.open_dataset(path).squeeze()
            field = data.SWTDN - data.SWTNT if name == "MERRA-2" else data.uswrf
            month = f"{path.stem[-6:-2]}-{path.stem[-2:]}"
            keep(name, month, field.values, data.lat.values, data.lon.values)
    data = xr.open_dataset(RAW / "ncep_r2" / "uswrf.ntat.mon.mean.nc")
    for month, field in zip(months_of(data), data.uswrf.values):
        keep("NCEP-DOE 2", month, field, data.lat.values, data.lon.values)
    for month, *field in jra55_fields():
        keep("JRA-55", month, *field)
    data = xr.open_zarr(REPLAY, storage_options={"anon": True}, chunks=None)
    for i, month in enumerate(months_between("1994-01", "2023-12")):
        if month in months:
            field = data.uswrf_avetoa.isel(time=i).values
            keep("NOAA replay", month, field, data.grid_yt.values, data.grid_xt.values)
    fields = {name: (("month", "lat", "lon"), maps.astype("f4")) for name, maps in result.items()}
    maps = xr.Dataset(fields, {"month": months, "lat": LATITUDES, "lon": LONGITUDES})
    maps.to_netcdf(REDUCED / "real_weather_boxes.nc")


STAGES = {
    "era5": era5,
    "era5_air": era5_air,
    "era5_late": era5_late,
    "merra2": merra2,
    "jra3q": jra3q,
    "older": older,
    "replay": replay,
    "gmi": gmi,
    "boxes": boxes,
}

if __name__ == "__main__":
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
