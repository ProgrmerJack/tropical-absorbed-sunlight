"""Reflected sunlight of reanalyses: the observed air with clouds of their own. None of them uses CERES.

Every reader gives a table by month with the parts of the tropics (30 S-30 N) and of the rest of the Earth in the global
means of reflected and of arriving sunlight.
"""

import numpy as np
import pandas as pd
import xarray as xr

from .parallel import in_parallel
from .paths import NEW_MODELS, RAW, REDUCED
from .satellites import cut_belts

SECONDS_OF_A_DAY = 86400

# Systems whose clouds have a common origin have one vote together.
FAMILIES = {
    "NOAA replay": "GFS",
    "MERRA-2": "GEOS",
    "MERRA-2 GMI": "GEOS",
    "JRA-3Q": "JMA",
    "JRA-55": "JMA",
    "ERA5": "IFS",
    "NCEP-DOE 2": "NCEP 1990s",
}


def _table(months, latitude, reflected, arriving=None):
    """Belts from zonal means (month, latitude)."""
    table = pd.DataFrame(index=np.asarray(months).astype(str))
    for name, zonal in (("reflected", reflected), ("arriving", arriving)):
        if zonal is not None:
            for belt, values in cut_belts(latitude, zonal).items():
                table[f"{belt} {name}"] = values
    return table


def _months(times):
    return [str(time)[:7] for time in times]


def _one_month(path):
    """One monthly file of MERRA-2 or JRA-3Q."""
    with xr.open_dataset(path) as data:
        data = data.squeeze()
        merra = "SWTDN" in data
        reflected = data.SWTDN - data.SWTNT if merra else data.uswrf
        arriving = data.SWTDN if merra else data.dswrf
        across = [name for name in reflected.dims if name != "lat"]
        stamp = path.stem[-6:]
        zonal = [field.mean(across).values[None] for field in (reflected, arriving)]
        return _table([f"{stamp[:4]}-{stamp[4:]}"], data.lat.values, *zonal)


def _jra55_file(path):
    """One GRIB file of JRA-55, which holds many months."""
    import eccodes

    rows = []
    with open(path, "rb") as file:
        while (message := eccodes.codes_grib_new_from_file(file)) is not None:

            def get(key):
                return eccodes.codes_get(message, key)

            if get("typeOfLevel") == "nominalTop":
                stamp = str(get("dataDate"))
                first, last = (
                    get("latitudeOfFirstGridPointInDegrees"),
                    get("latitudeOfLastGridPointInDegrees"),
                )
                field = eccodes.codes_get_values(message).reshape(get("Nj"), get("Ni"))
                latitude = np.linspace(first, last, get("Nj"))
                rows.append(_table([f"{stamp[:4]}-{stamp[4:6]}"], latitude, field.mean(1)[None]))
            eccodes.codes_release(message)
    return pd.concat(rows)


def _era5():
    """Full months to 2022; from 2023 on four hours of every third day, joined over the months of 2022."""
    parts = []
    for path in sorted((RAW / "era5_toa_sw_gdex").glob("era5_tsr_*.nc")):
        net, sun = xr.open_dataset(path), xr.open_dataset(path.with_name(path.name.replace("tsr", "tisr")))
        arriving = sun.TISR.mean("longitude").values.astype(float) / SECONDS_OF_A_DAY
        absorbed = net.TSR.mean("longitude").values.astype(float) / SECONDS_OF_A_DAY
        parts.append(_table(_months(net.time.values), net.latitude.values, arriving - absorbed, arriving))
    full = pd.concat(parts).sort_index()
    data = xr.open_dataset(REDUCED / "era5_recent.nc")
    reflected = (data.incoming - data.absorbed).values
    sampled = _table(data.month.values, data.lat.values, reflected, data.incoming.values)
    offset = (full - sampled)["2022-01":"2022-12"].mean()
    return pd.concat([full, (sampled + offset)["2023-01":]])


def _from_files(function, paths):
    return pd.concat(in_parallel(function, paths, chunksize=10)).sort_index()


def reanalysis_belts():
    """{system: table} for seven systems."""
    replay = xr.open_dataset(REDUCED / "ufs_replay" / "iau.nc")
    gmi = xr.open_dataset(REDUCED / "merra2_gmi.nc")
    ncep = xr.open_dataset(RAW / "ncep_r2" / "uswrf.ntat.mon.mean.nc")
    return {
        "MERRA-2": _from_files(_one_month, sorted((REDUCED / "m2_rad").glob("*.nc"))),
        "JRA-3Q": _from_files(_one_month, sorted((REDUCED / "jra3q_rad").glob("*.nc"))),
        "ERA5": _era5(),
        "NOAA replay": _table(
            replay.month.values, replay.lat.values, replay.uswrf_avetoa.values, replay.dswrf_avetoa.values
        ),
        "MERRA-2 GMI": _table(
            gmi.month.values, gmi.lat.values, (gmi.SWTDN - gmi.SWTNT).values, gmi.SWTDN.values
        ),
        "NCEP-DOE 2": _table(_months(ncep.time.values), ncep.lat.values, ncep.uswrf.mean("lon").values),
        "JRA-55": _from_files(_jra55_file, sorted((RAW / "jra55_uswrf").glob("*.grib"))),
    }


def gfdl_with_and_without_winds():
    """GFDL-CM4 over the observed ocean with the observed winds, and the first of its runs without them."""
    result = {}
    for name, experiment in (("observed winds", "ceresmip-amip-nudge"), ("ocean only", "ceresmip-amip")):
        data = xr.open_dataset(sorted((NEW_MODELS / experiment).glob("GFDL-CM4__*__rsut.nc"))[0])
        result[name] = _table(data.month.values, data.lat.values, data.rsut.values)
    return result
