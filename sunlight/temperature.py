"""Global surface temperature by year, and the temperature of the air at 700 hPa over the tropics by month."""

import numpy as np
import pandas as pd
import xarray as xr

from .parallel import in_parallel
from .paths import RAW, REDUCED


def global_temperature():
    """Two records: HadCRUT 5.1 and GISTEMP v4."""
    hadcrut = pd.read_csv(
        RAW / "hadcrut5" / "HadCRUT.5.1.0.0.analysis.summary_series.global.annual.csv", index_col=0
    ).iloc[:, 0]
    gistemp = pd.read_csv(RAW / "gistemp" / "GLB.Ts+dSST.csv", skiprows=1, index_col=0)["J-D"]
    return {"HadCRUT5": hadcrut.astype(float), "GISTEMP": pd.to_numeric(gistemp, errors="coerce")}


def _tropical_mean(latitude, zonal):
    rows = np.abs(latitude) < 30
    weights = np.cos(np.deg2rad(latitude[rows]))
    return float((zonal[rows] * weights).sum() / weights.sum())


def _of_reanalysis(job):
    """Months and temperature at 700 hPa, 30 S-30 N, of one file of a reanalysis."""
    name, path = job
    data = xr.open_dataset(path)
    latitude = data["lat" if "lat" in data.variables else "latitude"]
    level = next((k for k in ("pressure_level", "lev", "level", "plev") if k in data.dims), None)
    variable = "t" if "t" in data else next(v for v in data.data_vars if data[v].ndim >= 3)
    field = data[variable].mean("lon" if "lon" in data.dims else "longitude")
    if level and 700 in np.round(data[level].values).astype(int):
        field = field.sel({level: 700}, method="nearest")
    elif level:
        return name, []
    time = next((k for k in ("time", "valid_time") if k in field.dims), None)
    stem = path.stem
    rows = []
    for k in range(field.sizes[time] if time else 1):
        month = f"{stem[-6:-2]}-{stem[-2:]}" if stem[-6:].isdigit() else f"{stem[-4:]}-{k + 1:02d}"
        values = field.isel({time: k}) if time else field
        rows.append((month, _tropical_mean(latitude.values, np.asarray(values.squeeze()))))
    return name, rows


def temperature_700hpa():
    """Monthly temperature at 700 hPa, 30 S-30 N, from 2003: {reanalysis: series} and {"model run": series}."""
    files = [("JRA-3Q", path) for path in sorted((REDUCED / "jra3q_tlev").glob("*.nc"))]
    files += [("MERRA-2", path) for path in sorted((REDUCED / "m2_tlev").glob("*.nc"))]
    files += [("ERA5", path) for path in sorted((RAW / "era5_state_gdex").glob("era5_t_20*.nc"))]
    observed = {}
    for name, rows in in_parallel(_of_reanalysis, files, chunksize=8):
        observed.setdefault(name, {}).update(rows)
    modelled = {}
    for path in sorted((REDUCED / "amip_ta_zonal").glob("*.nc")):
        parts = path.name.split("_")
        data = xr.open_dataset(path, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))
        zonal = data.ta.sel(plev=70000.0, method="nearest").values
        for k, (year, month) in enumerate(zip(data.time.dt.year.values, data.time.dt.month.values)):
            if year >= 2003:
                run = modelled.setdefault(f"{parts[5]} {parts[7]}", {})
                run[f"{year}-{month:02d}"] = _tropical_mean(data.lat.values, zonal[k])
    return tuple(
        {name: pd.Series(values).sort_index() for name, values in group.items()}
        for group in (observed, modelled)
    )
