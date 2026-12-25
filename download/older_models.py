"""Global monthly series of older model runs, read from public archives and kept in results/series.

  amip        one run of 44 CMIP6 models over the observed ocean with real emissions, reflected sunlight, to 2014
              -> cmip6_amip_{2000,1994,1979}_2014.json
  seawifs     up to three runs of each, over the ocean cells that SeaWiFS sees, 1998-2007 -> cmip6_amip_ocean_belts.json
  co2         four models after an abrupt fourfold CO2, yearly means of 150 years -> cmip6_abrupt_4xco2.json
  free        CMIP6 models with an ocean of their own, absorbed sunlight 2003-2018 -> cmip6_free_running_2003_2018.json
  cam6        ten runs of CAM6 over the observed ocean to April 2021 (NSF NCAR d651010) -> cam6_goga.json
  hadgem3     ten decadal forecasts of HadGEM3-GC31-MM (ESGF) -> hadgem3_decadal_forecasts.json
  pairs       pairs of runs with changing and with fixed emissions, 2001-2020: CESM2, NorESM2 and HadGEM3
              (doi:10.11582/2024.00024) and AM4 (doi:10.5281/zenodo.4784726) -> pairs_of_runs.csv

The CMIP6 runs are read from the Pangeo copy on Google Cloud. Public, no login.
Usage   python download/older_models.py [STAGE ...]
The archives change: a new search can find other runs than the stored series hold, and a few of the free-running models came
from nodes of the ESGF that have been closed since.
"""

import json
import re
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sunlight.fetch import RemoteFile, download, pangeo_catalogue, read, stac_search
from sunlight.grids import row_weights
from sunlight.paths import REDUCED, SERIES

DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def run_number(run):
    return [int(part) for part in re.findall(r"\d+", run)]


def open_run(address):
    return xr.open_zarr(
        address, consolidated=True, decode_times=False, chunks=None, storage_options={"token": "anon"}
    )


def months_of(data):
    """YYYYMM of every step; if a label stands at an end of the month, the middle of its bounds is taken."""
    import cftime

    def dates(values, like):
        return cftime.num2date(values, like.attrs["units"], like.attrs.get("calendar", "standard"))

    time = data["time"]
    found = dates(np.asarray(time.values, float), time)
    if min(date.day for date in found) < 8 or max(date.day for date in found) > 24:
        bounds = data[time.attrs["bounds"]]
        bounds.attrs = time.attrs | bounds.attrs
        found = dates(np.asarray(bounds.values, float).mean(1), bounds)
    return np.array([100 * date.year + date.month for date in found])


def newest_store(catalogue, model, run, variable="rsut"):
    """Address of the newest version, on the model's own grid if it is there."""
    rows = catalogue[
        (catalogue.source_id == model) & (catalogue.member_id == run) & (catalogue.variable_id == variable)
    ].sort_values(["grid_label", "version"])
    grid = "gn" if (rows.grid_label == "gn").any() else rows.grid_label.iloc[0]
    return rows[rows.grid_label == grid].zstore.iloc[-1]


def runs_of(experiment, most):
    """(model, centre, run, address) of the first MOST runs of every model."""
    catalogue = pangeo_catalogue()
    catalogue = catalogue[(catalogue.experiment_id == experiment) & (catalogue.table_id == "Amon")]
    reflected = catalogue[catalogue.variable_id == "rsut"]
    for model, rows in reflected.groupby("source_id"):
        for run in sorted(rows.member_id.unique(), key=run_number)[:most]:
            yield model, rows.institution_id.iloc[-1], run, newest_store(reflected, model, run)


def fields_of(data, chosen):
    """Values (month, latitude, longitude) or (month, cell), and the coordinates."""
    field = data["rsut"].isel(time=slice(int(chosen[0]), int(chosen[-1]) + 1))
    values = field.values.astype(float)
    latitude = data[next(name for name in ("lat", "latitude", "nav_lat") if name in data)]
    longitude = data[next(name for name in ("lon", "longitude", "nav_lon") if name in data)]
    if latitude.ndim == 1 and values.ndim == 3 and field.dims[1] != latitude.dims[0]:
        values = values.swapaxes(1, 2)
    return np.where(np.abs(values) > 2000, np.nan, values), latitude.values, longitude.values


def global_series(job):
    """Global mean of one run from the month FIRST to December 2014; None if months are missing or the values
    cannot be right.
    """
    model, centre, run, address, first = job
    data = open_run(address)
    months = months_of(data)
    chosen = np.flatnonzero((months >= first) & (months <= 201412))
    if len(chosen) != 12 * (2015 - first // 100):
        return model, None
    values, latitude, _ = fields_of(data, chosen)
    if latitude.ndim == 1 and values.ndim == 3:
        weights = row_weights(latitude)[:, None] * np.ones(values.shape[2])
    else:
        weights = np.cos(np.deg2rad(latitude))
    means = [float(np.nansum(field * weights) / weights.sum()) for field in values]
    if not 85 < np.mean(means) < 120:
        return model, None
    return model, {"centre": centre, "run": run, "reflected": means}


def amip():
    runs = list(runs_of("amip", most=3))
    for first in (2000, 1994, 1979):
        series = {}
        for attempt in range(3):  # the first run that is complete
            wanted = [
                row
                for model in dict.fromkeys(row[0] for row in runs)
                if model not in series
                for row in [r for r in runs if r[0] == model][attempt : attempt + 1]
            ]
            with ProcessPoolExecutor(6) as pool:
                rows = pool.map(global_series, [(*row, 100 * first + 1) for row in wanted])
                series |= {model: entry for model, entry in rows if entry}
        (SERIES / f"cmip6_amip_{first}_2014.json").write_text(json.dumps(series) + "\n")


def seawifs_cells():
    """Area weights of the cells, by calendar month, that SeaWiFS fills in every year of 1998-2007 (script
    ocean_colour.py).
    """
    from sunlight.cameras import area_within
    from sunlight.cameras import read as read_camera

    months, daylight, pixels = read_camera("seawifs_par")
    chosen = np.array(["1998-01" <= str(month) <= "2007-12" for month in months])
    seen = (pixels[chosen] >= 130) & np.isfinite(daylight[chosen])
    return [area_within(-60, 60) * seen[month::12].all(0) for month in range(12)]


def over_cells(job):
    from scipy.spatial import cKDTree

    (model, centre, run, address), cells = job
    data = open_run(address)
    months = months_of(data)
    chosen = np.flatnonzero((months >= 199801) & (months <= 200712))
    if len(chosen) != 120:
        return f"{model}|{run}", None
    values, latitude, longitude = fields_of(data, chosen)
    rows, columns = np.arange(-89.5, 90), np.arange(0.5, 360)
    if latitude.ndim == 1 and values.ndim == 3:  # nearest row and column
        row = np.abs(rows[:, None] - latitude).argmin(1)
        column = np.abs((columns[:, None] - longitude + 180) % 360 - 180).argmin(1)
        values = values[:, row][:, :, column]
    else:

        def on_sphere(a, b):
            a, b = np.deg2rad(np.ravel(a)), np.deg2rad(np.ravel(b))
            return np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1)

        nearest = cKDTree(on_sphere(latitude, longitude)).query(
            on_sphere(*np.meshgrid(rows, columns, indexing="ij"))
        )[1]
        values = values.reshape(120, -1)[:, nearest].reshape(120, 180, 360)
    area = np.cos(np.deg2rad(rows))[:, None] * np.ones(360)
    ocean = [
        float((np.nan_to_num(field) * cells[i % 12]).sum() / cells[i % 12].sum())
        for i, field in enumerate(values)
    ]
    globe = [float(np.nansum(field * area) / area.sum()) for field in values]
    return f"{model}|{run}", {"centre": centre, "ocean": ocean, "globe": globe}


def seawifs():
    cells = seawifs_cells()
    with ProcessPoolExecutor(6) as pool:
        rows = pool.map(over_cells, [(row, cells) for row in runs_of("amip", most=3)])
        series = {name: entry for name, entry in rows if entry}
    (SERIES / "cmip6_amip_ocean_belts.json").write_text(json.dumps(series) + "\n")


def yearly_global(data, variable, months):
    latitude = data["lat"].values.astype(float)
    field = data[variable].isel(time=slice(0, months)).values.astype(float).mean(2) @ row_weights(latitude)
    return ((field.reshape(-1, 12) * DAYS).sum(1) / 365).tolist()


AMAZON = (
    "https://esgf-world.s3.amazonaws.com/CMIP6/CMIP/NOAA-GFDL/GFDL-CM4/abrupt-4xCO2/r1i1p1f1/Amon/rsut/gr1/v20180701/"
    "rsut_Amon_GFDL-CM4_abrupt-4xCO2_r1i1p1f1_gr1_{years}.nc"
)


def co2():
    """Arriving sunlight is the same in every year and is read for one."""
    catalogue = pangeo_catalogue()
    catalogue = catalogue[(catalogue.experiment_id == "abrupt-4xCO2") & (catalogue.table_id == "Amon")]
    series = {}
    for model in ("GFDL-CM4", "CESM2", "NorESM2-MM", "HadGEM3-GC31-LL"):
        series[model] = {}
        for variable in ("rsut", "tas", "rsdt"):
            months = 12 if variable == "rsdt" else 1800
            if (model, variable) == ("GFDL-CM4", "rsut"):  # the Pangeo copy ends after ten years
                with tempfile.TemporaryDirectory() as folder:
                    parts = []
                    for years in ("000101-010012", "010101-015012"):
                        path = Path(folder) / f"{years}.nc"
                        download(AMAZON.format(years=years), path)
                        with xr.open_dataset(path, decode_times=False) as data:
                            parts += yearly_global(data, variable, months)
                series[model][variable] = parts
                continue
            rows = catalogue[(catalogue.source_id == model) & (catalogue.variable_id == variable)]
            data = open_run(rows.sort_values("version").zstore.iloc[-1])
            series[model][variable] = yearly_global(data, variable, months)
    (SERIES / "cmip6_abrupt_4xco2.json").write_text(json.dumps(series) + "\n")


def absorbed_2003_2018(job):
    """The historical run to 2014 and its continuation by a scenario."""
    model, run, stores = job
    parts = []
    for reflected, arriving in stores:
        reflected, arriving = open_run(reflected), open_run(arriving)
        months = months_of(reflected)
        chosen = np.flatnonzero((months >= 200301) & (months <= 201812))
        period = slice(int(chosen[0]), int(chosen[-1]) + 1)
        means = arriving.rsdt.isel(time=period).values.astype(float).mean(2)
        means = means - reflected.rsut.isel(time=period).values.astype(float).mean(2)
        parts.append(pd.Series(means @ row_weights(reflected.lat.values.astype(float)), months[chosen]))
    series = pd.concat(parts).sort_index()
    return model, run, series.tolist() if len(series) == 192 else None


def free():
    catalogue = pangeo_catalogue()
    catalogue = catalogue[catalogue.table_id == "Amon"]

    def stores(experiment, model, run):
        rows = catalogue[catalogue.experiment_id == experiment]
        return tuple(newest_store(rows, model, run, variable) for variable in ("rsut", "rsdt"))

    jobs, scenario_of = [], {}
    for model, _, run, _ in runs_of("historical", most=3):
        for scenario in ("ssp245", "ssp585", "ssp370"):
            try:
                jobs.append((model, run, [stores("historical", model, run), stores(scenario, model, run)]))
                scenario_of[model, run] = scenario
                break
            except IndexError:  # this run was not continued by the scenario
                continue
    models = {}
    with ProcessPoolExecutor(6) as pool:
        for model, run, series in pool.map(absorbed_2003_2018, jobs):
            if series:
                entry = {"scenario": scenario_of[model, run], "absorbed": series}
                models.setdefault(model, {})[run] = entry
    result = {"first_month": "2003-01", "models": models}
    (SERIES / "cmip6_free_running_2003_2018.json").write_text(json.dumps(result) + "\n")


# --- CAM6 and HadGEM3 ---------------------------------------------------------------------------------------

GOGA = "https://tds.gdex.ucar.edu/thredds/fileServer/files/g/d651010/global/CESM2.1_GOGA_ERSSTv5/atm/proc/tseries/month_1/"


def cam6_file(job):
    """Global means by month from 2000 on; the time stamps are the ends of the months."""
    import h5py

    variable, run, years = job
    if years.startswith("1880"):
        name = f"f.e21.FHIST_BGC.f09_f09.historical.ersstv5.goga.ens{run:02d}.cam.h0.{variable}.{years}.nc"
    else:
        name = f"f.e21.FSSP370_BGC.f09_f09.ssp370.ersstv5.goga.{run:02d}.cam.h0.{variable}.{years}.nc"
    with h5py.File(RemoteFile(f"{GOGA}{variable}/{name}", page=1 << 20), "r") as file:
        time = file["time"]
        dates = xr.coding.times.decode_cf_datetime(
            time[:] - 15, time.attrs["units"].decode(), "noleap", use_cftime=True
        )
        months = [f"{date.year}-{date.month:02d}" for date in dates]
        first = next(i for i, month in enumerate(months) if month >= "2000-01")
        values = file[variable][first:].astype(float).mean(2) @ row_weights(file["lat"][:])
    return variable, run, dict(zip(months[first:], values.tolist()))


def cam6():
    periods = ("188001-201412", "201501-201912", "202001-202012", "202101-202104")
    jobs = [("SOLIN", 1, years) for years in periods]
    jobs += [("FSNTOA", run, years) for run in range(1, 11) for years in periods]
    found = {}
    with ProcessPoolExecutor(4) as pool:
        for variable, run, series in pool.map(cam6_file, jobs):
            found.setdefault((variable, run), {}).update(series)
    arriving = found["SOLIN", 1]
    runs = {
        f"ens{run:02d}": {month: arriving[month] - net for month, net in found["FSNTOA", run].items()}
        for run in range(1, 11)
    }
    (SERIES / "cam6_goga.json").write_text(json.dumps(runs) + "\n")


def hadgem3():
    """First full year of the forecasts that start on 1 November; ten runs, joined to one series each,
    2000-2018.
    """
    series = {}
    for experiment in ("dcppA-hindcast", "dcppB-forecast"):
        found = stac_search(
            "CMIP6", variable_id="rsut", experiment_id=experiment, source_id="HadGEM3-GC31-MM"
        )
        for entry in found:
            for file in entry["files"]:
                start = int(re.search(r"_s(\d{4})-", file["name"]).group(1))
                year = start + 1
                if not 2000 <= year <= 2018 or not file["name"].endswith(f"_{year}01-{year}12.nc"):
                    continue
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / "year.nc"
                    download(file["address"], path, checksum=file["checksum"])
                    with xr.open_dataset(path) as data:
                        weights = row_weights(data.lat.values.astype(float))
                        means = data.rsut.values.astype(float).mean(2) @ weights
                run = series.setdefault(entry["run"], {})
                run |= {f"{year}-{i + 1:02d}": float(value) for i, value in enumerate(means)}
    series = {run: dict(sorted(months.items())) for run, months in sorted(series.items())}
    (SERIES / "hadgem3_decadal_forecasts.json").write_text(json.dumps(series) + "\n")


# --- pairs of runs ------------------------------------------------------------------------------------------

NIRD = "https://data.archive.sigma2.no/dataset/9c0a3fcc-261c-43f1-aae4-76075140486f/download/"
EMISSIONS = {  # name of the experiment in the archive
    ("CESM2", "baseCEDS21"): "varying",
    ("CESM2", "constALL"): "fixed",
    ("NorESM2", "base"): "varying",
    ("NorESM2", "all2000"): "fixed",
    ("HadGEM3", "amip"): "varying",
    ("HadGEM3", "amip-constantALL"): "fixed",
}
AM4 = {
    "varying": "https://zenodo.org/records/4784726/files/vf_200101_202012_ens120_LWP.nc?download=1",
    "fixed": "https://zenodo.org/records/4784726/files/ff_200101-202012_ens120_LWP.nc?download=1",
}


def file_of_a_pair(path):
    """(model, experiment, run, variable) from a path in the archive, or None."""
    parts = path.split("/")
    if path.startswith("CESM2/EEIv1n"):
        run, experiment = parts[1].removeprefix("EEIv1").split("_", 1)
        return "CESM2", experiment, run, parts[2].split("_")[0]
    if path.startswith("NorESM2/NorESM2.newceds."):
        _, _, experiment, run = parts[1].split(".")[:4]
        return "NorESM2", experiment, run, parts[2].split(".")[-3]
    if path.startswith("HadGEM3/"):
        variable, _, _, experiment, run = parts[1].split("_")[:5]
        return "HadGEM3", experiment, run, variable
    return None


def global_months(field, name):
    """Global means of 2001-2020, weights cos(latitude); one model has unusual dates: the name of its files
    tells the months.
    """
    span = re.search(r"(\d{4})(\d{2})-(\d{4})(\d{2})\.nc$", name)
    first, last = (
        pd.Period(f"{year}-{month}", "M") for year, month in (span.groups()[:2], span.groups()[2:])
    )
    months = pd.period_range(first, last, freq="M").astype(str)
    weights = np.cos(np.deg2rad(field.lat.values))
    means = field.values.astype(float).mean(2) @ weights / weights.sum()
    return pd.Series(means, months)["2001-01":"2020-12"]


def pairs():
    rows = []
    listing = read(NIRD + "table_of_contents_10.11582_2024.00024.csv").decode()
    runs = {}
    for line in listing.splitlines()[2:]:
        fields = [field.strip() for field in line.split("|")]
        about = file_of_a_pair(fields[2]) if len(fields) >= 7 else None
        if about and about[:2] in EMISSIONS and about[3] in ("rsut", "rsdt"):
            model, experiment, run, variable = about
            runs.setdefault((model, EMISSIONS[model, experiment], run), {})[variable] = fields[0], fields[2]
    for (model, emissions, run), files in sorted(runs.items()):
        columns = {}
        for variable, (address, place) in files.items():
            with tempfile.TemporaryDirectory(dir=REDUCED) as folder:
                path = Path(folder) / Path(place).name
                download(address, path)
                with xr.open_dataset(path, decode_times=False) as data:
                    columns[variable] = global_months(data[variable], path.name)
        rows.append((model, emissions, run, columns["rsut"], columns["rsdt"]))
        print(f"  {model} {emissions} {run}", flush=True)
    for emissions, address in AM4.items():
        with tempfile.TemporaryDirectory(dir=REDUCED) as folder:
            path = Path(folder) / "am4_200101-202012.nc"
            download(address, path)
            with xr.open_dataset(path, decode_times=False) as data:
                member = next(dim for dim in data.swup_toa.dims if dim not in ("time", "lat", "lon"))
                for k in range(data.sizes[member]):
                    means = [
                        global_months(data[name].isel({member: k}).transpose("time", "lat", "lon"), path.name)
                        for name in ("swup_toa", "swdn_toa")
                    ]
                    rows.append(("AM4", emissions, f"m{k + 1:02d}", *means))
    table = pd.concat(
        pd.DataFrame(
            {
                "model": model,
                "emissions": emissions,
                "run": run,
                "month": r.index,
                "reflected": r,
                "arriving": a,
            }
        )
        for model, emissions, run, r, a in rows
    )
    table.to_csv(SERIES / "pairs_of_runs.csv", index=False)


STAGES = {
    "amip": amip,
    "seawifs": seawifs,
    "co2": co2,
    "free": free,
    "cam6": cam6,
    "hadgem3": hadgem3,
    "pairs": pairs,
}

if __name__ == "__main__":
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
