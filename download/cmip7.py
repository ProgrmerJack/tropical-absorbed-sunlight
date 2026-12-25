"""Climate models of CMIP7, CERESMIP and the assimilation runs of MRI-ESM2-0, reduced while they are read.

Every file is fetched to a temporary folder, checked against the size and checksum of the catalogue, reduced and deleted.
CATALOGUE.json in each folder keeps names, versions, sizes and checksums of the files used.

The archive grows: since December 2026, when these data were read, it holds more runs and models. The runs of the paper are listed in
cmip7_runs.json and only they are fetched; with "all" as the first word everything that the archive holds now is taken.

Sets    fluxes        zonal and global means at the top of the atmosphere, 2000-2025 -> cmip7_toa
        surface       sunlight at the surface over the observed ocean -> cmip7_sfc
        future        past, medium path of emissions, and fourfold CO2: sunlight and air temperature, to 2060 -> cmip7_future
        sensitivity   outgoing heat after fourfold CO2, and control runs -> cmip7_ecs
        maps          reflected sunlight over the observed ocean, 1 degree, 2000-2021, and its means on boxes -> amip_maps_1deg
        early_maps    the same, 1997-2007, up to three runs of a model -> amip_rsut_1deg
        air           zonal means of temperature on pressure levels, whole files -> amip_ta_zonal
        vapour        column of water vapour, whole files, five models -> air_humidity/prw

Usage   python download/cmip7.py [all] SET [SET ...]
Public, no login (https://api.stac.esgf.ceda.ac.uk; CC BY 4.0).
"""

import json
import re
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import requests
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sunlight.fetch import download, stac_search
from sunlight.grids import to_boxes
from sunlight.models import new_model_files
from sunlight.paths import REDUCED

CERESMIP = ("amip", "amip-noaer", "amip-nudge")  # runs of GFDL-CM4
ASSIMILATION = {"assim-to-2019": ("CMIP6", "Amon"), "assim-from-2020": ("CMIP6Plus", "APmon")}
RUNS = json.loads((Path(__file__).parent / "cmip7_runs.json").read_text())
ALL_RUNS = "all" in sys.argv[1:]
LATITUDE, LONGITUDE = np.arange(-89.5, 90), np.arange(0.5, 360)
PACKING = {"rsut": (0.02, 600.0), "psl": (1.0, 100000.0)}  # step and centre of the stored whole numbers

# --- catalogue ----------------------------------------------------------------------------------------------


def series_of(experiment, variable):
    """Every monthly series of a variable: model, run, version, files."""
    if experiment in ASSIMILATION:
        collection, table = ASSIMILATION[experiment]
        wanted = {"experiment_id": "dcppA-assim", "source_id": "MRI-ESM2-0", "table_id": table}
    elif experiment.startswith("ceresmip-"):
        collection = "CMIP6Plus"
        name = experiment.removeprefix("ceresmip-")
        wanted = {"experiment_id": name, "source_id": "GFDL-CM4", "table_id": "APmon"}
    else:
        collection, wanted = "CMIP7", {"experiment_id": experiment, "frequency": "mon"}
    return stac_search(collection, variable_id=variable, **wanted)


def over_all_cells(name):
    """CMIP7 gives daily extremes and values over ice the same name of variable: keep means over all cells."""
    parts = name.split("_")
    return "-hxy-" not in name or (parts[1].startswith("tavg-") and parts[1].endswith("-hxy-u"))


def years_of(name):
    first, last = re.findall(r"_(\d{4})\d*-(\d{4})\d*\.nc$", name)[0]
    return int(first), int(last)


def newest(experiment, variable, years, sample=None, length=None, suits=over_all_cells):
    """[(model, run, files)] with the newest version of every run.

    YEARS: first and last year wanted; SAMPLE: {model: runs} to be used, None for all; LENGTH: only so many years from the beginning
    of the run.
    """
    best = {}
    for entry in series_of(experiment, variable):
        files = [
            file
            for file in entry["files"]
            if suits(file["name"])
            and years_of(file["name"])[0] <= years[1]
            and years_of(file["name"])[1] >= years[0]
        ]
        if length and files:
            beginning = min(years_of(file["name"])[0] for file in files)
            files = [file for file in files if years_of(file["name"])[0] < beginning + length]
        key = entry["model"], entry["run"]
        if sample is not None and entry["run"] not in sample.get(entry["model"], ()):
            continue
        if files and not entry["retracted"] and (key not in best or entry["version"] > best[key][1]):
            best[key] = files, entry["version"]
    order = sorted(best, key=lambda key: (key[0], [int(i) for i in re.findall(r"\d+", key[1])]))
    return [(model, run, best[model, run][0]) for model, run in order]


# --- reduction ----------------------------------------------------------------------------------------------


def opened(paths):
    calendar = xr.coders.CFDatetimeCoder(use_cftime=True)
    for path in paths:
        with xr.open_dataset(path, decode_times=calendar) as data:
            yield data


def coordinate(data, names):
    return data[next(name for name in names if name in data.variables)]


def zonal_means(paths, variable, years):
    """Zonal means, global mean and area of the rows of the months within YEARS."""
    parts = []
    for data in opened(paths):
        field = data[variable]
        year = field.time.dt.year.values
        chosen = np.flatnonzero((year >= years[0]) & (year <= years[1]))
        if not len(chosen):
            continue
        field = field.isel(time=slice(int(chosen[0]), int(chosen[-1]) + 1))
        months = [f"{y:04d}-{m:02d}" for y, m in zip(field.time.dt.year.values, field.time.dt.month.values)]
        latitude, longitude = (
            coordinate(data, names) for names in (("lat", "latitude"), ("lon", "longitude"))
        )
        values = field.values.astype(float)
        if values.ndim == 2:  # cells of equal area without rows: rows of 1 degree
            row = np.clip(np.floor(latitude.values + 90).astype(int), 0, 179)
            number = np.bincount(row, minlength=180)
            zonal = np.stack([np.bincount(row, month, 180) / number for month in values])
            area = np.diff(np.sin(np.deg2rad(np.arange(-90, 91)))) / 2
            parts.append((months, LATITUDE, area, zonal, values.mean(1)))
            continue
        axes = [field.dims.index(axis.dims[0]) for axis in (latitude, longitude)]
        zonal = np.moveaxis(values, axes, [1, 2]).mean(2)
        bounds = next(
            (data[n].values for n in ("lat_bnds", "latitude_bnds", "lat_bounds") if n in data), None
        )
        if bounds is None:
            middle = (latitude.values[1:] + latitude.values[:-1]) / 2
            borders = np.r_[np.sign(latitude.values[0]) * 90, middle, np.sign(latitude.values[-1]) * 90]
            bounds = np.stack([borders[:-1], borders[1:]], 1)
        bounds = bounds[0] if bounds.ndim == 3 else bounds
        area = np.abs(np.diff(np.sin(np.deg2rad(bounds)), axis=1))[:, 0] / 2
        if abs(area.sum() - 1) > 1e-3:
            raise ValueError(f"the rows add up to {area.sum():.4f} of the globe")
        parts.append((months, latitude.values, area, zonal, zonal @ area / area.sum()))
    months = np.concatenate([part[0] for part in parts])
    order = np.argsort(months)
    if len(set(months)) != len(months):
        raise ValueError("a month comes twice")
    zonal, means = (np.concatenate([part[k] for part in parts])[order] for k in (3, 4))
    fields = {
        variable: (("month", "lat"), zonal),
        f"{variable}_global": ("month", means),
        "area": ("lat", parts[0][2]),
    }
    return xr.Dataset(fields, {"month": months[order], "lat": parts[0][1]})


def maps(paths, variable, months):
    """Values of the nearest cell at the centre of every cell of 1 degree, for the given first and last month."""
    from scipy.spatial import cKDTree

    def on_sphere(latitude, longitude):
        latitude, longitude = np.deg2rad(latitude), np.deg2rad(longitude)
        east, north = np.cos(latitude) * np.cos(longitude), np.cos(latitude) * np.sin(longitude)
        return np.stack([east, north, np.sin(latitude)], -1)

    found = {}
    for data in opened(paths):
        field = data[variable]
        stamps = [f"{y:04d}-{m:02d}" for y, m in zip(field.time.dt.year.values, field.time.dt.month.values)]
        chosen = [i for i, stamp in enumerate(stamps) if months[0] <= stamp <= months[1]]
        if not chosen:
            continue
        values = field.isel(time=slice(chosen[0], chosen[-1] + 1)).values.astype("f4")
        latitude = coordinate(data, ("lat", "latitude")).values.astype(float)
        longitude = coordinate(data, ("lon", "longitude")).values.astype(float) % 360
        if values.ndim == 2:
            rows, columns = np.meshgrid(LATITUDE, LONGITUDE, indexing="ij")
            tree = cKDTree(on_sphere(latitude, longitude))
            nearest = tree.query(on_sphere(rows.ravel(), columns.ravel()))[1]
            values = values[:, nearest].reshape(len(chosen), 180, 360)
        else:
            row = np.abs(LATITUDE[:, None] - latitude).argmin(1)
            column = np.abs((LONGITUDE[:, None] - longitude + 180) % 360 - 180).argmin(1)
            values = values[:, row][:, :, column]
        found.update({stamps[i]: field for i, field in zip(chosen, values)})
    stamps = sorted(found)
    return xr.Dataset(
        {variable: (("month", "lat", "lon"), np.stack([found[stamp] for stamp in stamps]))},
        {"month": stamps, "lat": LATITUDE, "lon": LONGITUDE},
    )


def reduce_run(job):
    """Fetch the files of one run, reduce them and store the result; the name of the result, or what went
    wrong.
    """
    path, reduce, arguments, model, run, files = job
    if path.exists():
        return path, None
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=REDUCED) as folder:
            fetched = []
            for file in files:
                fetched.append(Path(folder) / file["name"])
                download(file["address"], fetched[-1], checksum=file["checksum"])
            data = reduce(fetched, *arguments)
    except (OSError, ValueError, requests.RequestException) as error:
        return path, f"{type(error).__name__}: {error}"
    data.attrs = {"model": model, "variant": run, "files": json.dumps([file["name"] for file in files])}
    variable = next(iter(data.data_vars))
    encoding = {variable: {"zlib": True, "complevel": 3}}
    if reduce is maps and variable in PACKING:
        step, centre = PACKING[variable]
        encoding[variable] |= {"dtype": "int16", "scale_factor": step, "add_offset": centre}
    data.to_netcdf(path, encoding=encoding)
    return path, None


def reduce_all(jobs, folder):
    catalogue = folder / "CATALOGUE.json"
    stored = json.loads(catalogue.read_text()) if catalogue.exists() else {}
    stored = stored if "files" in stored else {"files": {}}
    stored["files"] |= {str(job[0].relative_to(folder)): job[5] for job in jobs}
    folder.mkdir(parents=True, exist_ok=True)
    catalogue.write_text(json.dumps(stored, indent=1) + "\n")
    print(f"  {folder.name}: {len(jobs)} series", flush=True)
    failed = []
    with ProcessPoolExecutor(4) as pool:
        for path, problem in pool.map(reduce_run, jobs):
            if problem:
                failed.append(f"{path.name}: {problem}")
    if failed:
        raise SystemExit("not fetched:\n  " + "\n  ".join(failed))


# --- sets ---------------------------------------------------------------------------------------------------


def zonal_set(name, experiments, variables, years=(2000, 2025), length=None):
    """Arriving sunlight is the same in all runs of a model and is stored once."""
    folder, jobs = REDUCED / name, []
    for experiment in experiments:
        sample = None if ALL_RUNS else RUNS[name][experiment]
        for variable in variables:
            for model, run, files in newest(experiment, variable, years, sample, length):
                stem = f"{model}__rsdt" if variable == "rsdt" else f"{model}__{run}__{variable}"
                path = folder / experiment / f"{stem}.nc"
                if path not in [job[0] for job in jobs]:
                    jobs.append((path, zonal_means, (variable, years), model, run, files))
    reduce_all(jobs, folder)


def fluxes():
    given = ("amip", *(f"ceresmip-{name}" for name in CERESMIP))
    zonal_set("cmip7_toa", given, ("rsdt", "rsut", "rsutcs", "rlut", "rlutcs"))
    zonal_set("cmip7_toa", ("historical", "esm-hist", *ASSIMILATION), ("rsdt", "rsut"))


def surface():
    zonal_set("cmip7_sfc", ("amip", "ceresmip-amip"), ("rsds", "rsus"))


def future():
    paths = ("historical", "esm-hist", "scen7-m", "esm-scen7-m")
    zonal_set("cmip7_future", paths, ("rsdt", "rsut", "tas"), (2000, 2060))
    zonal_set("cmip7_future", ("abrupt-4xCO2",), ("rsdt", "rsut", "tas"), (1, 9999), length=150)


def sensitivity():
    zonal_set("cmip7_ecs", ("abrupt-4xCO2",), ("rlut",), (1, 9999), length=150)
    zonal_set("cmip7_ecs", ("piControl",), ("rsdt", "rsut", "rlut", "tas"), (1, 9999), length=100)


def runs_over_observed_ocean(variable, years, most=None, suits=over_all_cells):
    """Runs of the eight new models, for which the fluxes are stored already."""
    known = {(model, path.stem.split("__")[1]) for model, _, path in new_model_files()}
    rows = [
        row
        for experiment in ("amip", "ceresmip-amip")
        for row in newest(experiment, variable, years, suits=suits)
        if row[:2] in known
    ]
    if most is None:
        return rows
    by_model = {}
    for row in rows:
        by_model.setdefault(row[0], []).append(row)
    return [row for same in by_model.values() for row in same[:most]]


def map_set(name, months, most=None):
    folder = REDUCED / name
    jobs = []
    for model, run, files in runs_over_observed_ocean("rsut", tuple(int(m[:4]) for m in months), most):
        stem = f"{model}__{run}__rsut" if most is None else f"{model}__{run}"
        jobs.append((folder / f"{stem}.nc", maps, ("rsut", months), model, run, files))
    reduce_all(jobs, folder)
    return folder


def maps_to_2021():
    folder = map_set("amip_maps_1deg", ("2000-01", "2021-12"))
    runs = {}
    for path in sorted(folder.glob("*__rsut.nc")):
        with xr.open_dataset(path) as data:
            boxes = to_boxes(data.rsut.values.astype(float), data.lat.values, data.lon.values)
            runs.setdefault(path.name.split("__")[0], []).append(boxes.astype("f4"))
            months = data.month.values.astype(str)
    np.savez_compressed(
        folder / "boxes_5deg.npz",
        months=months,
        models=sorted(runs),
        runs=[len(runs[model]) for model in sorted(runs)],
        reflected=np.stack([np.mean(runs[model], 0) for model in sorted(runs)]),
    )


def early_maps():
    map_set("amip_rsut_1deg", ("1997-09", "2007-12"), most=3)


def whole_files(folder, variable, years, suits, most=None, models=None):
    folder = REDUCED / folder
    for model, _, files in runs_over_observed_ocean(variable, years, most, suits):
        for file in files:
            if (models is None or model in models) and not (folder / file["name"]).exists():
                download(file["address"], folder / file["name"], checksum=file["checksum"])
                print(f"  {file['name']}", flush=True)


def air():
    whole_files("amip_ta_zonal", "ta", (2003, 2021), lambda name: "-p39-hy-" in name)


def vapour():
    models = ("ACCESS-ESM1-6", "GFDL-CM4", "ICON-XPP-1-1", "UKCM2-0-LL", "UKESM1-3-LL")
    whole_files("air_humidity/prw", "prw", (2000, 2021), over_all_cells, most=3, models=models)


SETS = {
    "fluxes": fluxes,
    "surface": surface,
    "future": future,
    "sensitivity": sensitivity,
    "maps": maps_to_2021,
    "early_maps": early_maps,
    "air": air,
    "vapour": vapour,
}

if __name__ == "__main__":
    names = [name for name in sys.argv[1:] if name != "all"]
    if not names:
        raise SystemExit(__doc__)
    for name in names:
        SETS[name]()
