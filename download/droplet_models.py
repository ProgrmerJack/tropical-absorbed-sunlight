"""Droplets, clouds and sunlight of climate models on boxes of 5 degrees over the sea, monthly.

Pairs of runs over the sea surface of 1850 with the aerosol of 1850 (piClim-control) and of the present (piClim-aer), from
CMIP6 and CMIP7, and runs of CMIP7 over the observed ocean (amip, from 2000 on) that store droplet numbers or sizes
(Supplementary Notes 19 to 21). About 50 GB are fetched and not kept.

  list    names, addresses, sizes and checksums of the files -> data/extract/droplet_models/CATALOGUE.json
  fetch   reduce every file of the list -> data/extract/droplet_models/<name>.npz; can be stopped and started again

In the results `sea` holds means over the sea cells of a box and `all` over all cells. Droplet numbers are given as the mean of
950-700 hPa within cloud (`low`), its logarithm (`ln`), with zeros (`low0`), and for the whole column (`column`).

Usage   python download/droplet_models.py [list] [fetch]
Public, no login: ESGF, and for the GFDL models the Pangeo copy on Google Cloud.
"""

import json
import re
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cmip7 import over_all_cells, years_of

from sunlight.droplets import sea_boxes, sea_cells
from sunlight.fetch import download, esgf_download, esgf_files, pangeo_catalogue, stac_search
from sunlight.grids import overlap
from sunlight.paths import REDUCED

FOLDER = REDUCED / "droplet_models"
PAIRS = {  # CMIP6 models with droplet numbers or sizes in both runs
    "BCC-ESM1": "r1i1p1f1",
    "EC-Earth3-AerChem": "r1i1p1f1",
    "GFDL-CM4": "r1i1p1f1",
    "GFDL-ESM4": "r1i1p1f1",
    "GISS-E2-1-G": "r1i1p3f1",
    "MIROC6": "r11i1p1f1",
    "MPI-ESM-1-2-HAM": "r1i1p1f1",
    "MRI-ESM2-0": "r1i1p1f1",
    "NorESM2-LM": "r1i1p1f1",
    "NorESM2-MM": "r1i1p1f1",
    "UKESM1-0-LL": "r1i1p1f4",
}
NUMBER, SIZE = "cdnc", "reffclwtop"
OTHERS = ("rsut", "rsutcs", "clt", "clwvi", "clivi")
SURFACE_OF_1850 = ("piClim-control", "piClim-aer")
ROWS, COLUMNS = np.arange(-59.5, 60), np.arange(0.5, 360)

# --- list ---------------------------------------------------------------------------------------------------


def of_cmip6():
    files = {}
    for experiment in SURFACE_OF_1850:
        for variable in (NUMBER, SIZE, *OTHERS):
            found = esgf_files(
                project="CMIP6",
                experiment_id=experiment,
                variable_id=variable,
                table_id="AERmon" if variable in (NUMBER, SIZE) else "Amon",
                source_id=",".join(PAIRS),
                latest="true",
            )
            for name, (size, checksum, addresses) in found.items():
                model, run = name.split("_")[2], name.split("_")[4]
                if PAIRS.get(model) == run:
                    files[name] = {
                        "era": "CMIP6",
                        "model": model,
                        "experiment": experiment,
                        "variant": run,
                        "variable": variable,
                        "size": size,
                        "checksum": checksum,
                        "urls": addresses,
                    }
    # The droplet number of the GFDL models is a mean over the grid cell: the cover of every level is needed
    # as well.
    catalogue = pangeo_catalogue()
    for model in ("GFDL-CM4", "GFDL-ESM4"):
        rows = catalogue[(catalogue.source_id == model) & (catalogue.member_id == PAIRS[model])]
        for experiment in SURFACE_OF_1850:
            name = f"cl_Amon_{model}_{experiment}_{PAIRS[model]}_gr1_all.nc"
            files[name] = {
                "era": "CMIP6",
                "model": model,
                "experiment": experiment,
                "variant": PAIRS[model],
                "variable": "cl",
                "size": None,
                "checksum": None,
                "urls": [],
            }
        stores = dict(zip(zip(rows.experiment_id, rows.variable_id), rows.zstore))
        for entry in files.values():
            if entry["model"] == model:
                entry["zstore"] = stores[entry["experiment"], entry["variable"]]
    return files


def of_cmip7():
    files = {}
    for experiment, variables in (
        *((name, (NUMBER, *OTHERS)) for name in SURFACE_OF_1850),
        ("amip", (NUMBER, SIZE, *OTHERS)),
    ):
        with_droplets = set()
        for variable in variables:
            for entry in stac_search(
                "CMIP7", variable_id=variable, experiment_id=experiment, frequency="mon"
            ):
                key = entry["model"], entry["run"]
                if entry["retracted"]:
                    continue
                if variable == NUMBER or (variable == SIZE and experiment == "amip"):
                    with_droplets.add(key)
                for file in entry["files"]:
                    name = file["name"]
                    recent = experiment != "amip" or years_of(name)[1] >= 2000
                    if key in with_droplets and recent and (over_all_cells(name) or variable == SIZE):
                        files[name] = {
                            "era": "CMIP7",
                            "model": entry["model"],
                            "experiment": experiment,
                            "variant": entry["run"],
                            "variable": variable,
                            "size": file["size"],
                            "checksum": file["checksum"],
                            "urls": [file["address"]],
                        }
    return files


def make_list():
    FOLDER.mkdir(parents=True, exist_ok=True)
    files = of_cmip6() | of_cmip7()
    (FOLDER / "CATALOGUE.json").write_text(json.dumps({"files": files}, indent=0) + "\n")
    print(f"  {len(files)} files", flush=True)


# --- fetch --------------------------------------------------------------------------------------------------


def needed(name, entry):
    if entry["model"] == "UKCM2a-0-HH":  # 112 GB, a finer grid of UKCM2-0-LL
        return False
    if entry["model"] == "UKESM1-3-LL" and entry["experiment"] == "piClim-control":
        return entry["variant"] == "r1i1p1f1"  # the other control run has no partner
    if entry["model"] == "EC-Earth3-AerChem" and entry["variable"] == NUMBER:
        year = int(re.findall(r"_(\d{4})\d\d-", name)[0])
        return year % 100 in range(51, 63) or year in range(2, 14)  # 12 of 30 yearly files
    return True


def pressure_of_levels(data, level):
    """hPa over the sea (1013 hPa at the surface), from whatever coordinate the model has."""

    def first(*names):
        return next((data[name].values.astype(float) for name in names if name in data.variables), None)

    a, b, ap, p0 = first("a", "a_mid", "hyam"), first("b", "b_mid", "hybm"), first("ap"), first("p0")
    values = data[level].values.astype(float)
    about = f"{data[level].attrs.get('standard_name', '')} {data[level].attrs.get('units', '')}"
    if ap is not None and b is not None:
        return (ap + b * 101325) / 100
    if "height" in about or about.strip().endswith(" m"):
        return 1013.25 * (1 - 2.25577e-5 * np.minimum(values, 40000)) ** 5.25588
    if a is not None and b is not None:
        surface = float(np.ravel(p0)[0]) if p0 is not None else 1e5
        return (a * surface + b * 101325) / 100
    if values.max() > 2000:
        return values / 100
    return values if values.max() > 2 else values * 1013.25


def reduce(data, variable, all_years):
    """Months and boxes. Missing cells are left out of every mean."""
    field = data[variable]
    latitude = next(name for name in ("lat", "latitude") if name in field.dims)
    longitude = next(name for name in ("lon", "longitude") if name in field.dims)
    years, numbers = field.time.dt.year.values, field.time.dt.month.values
    keep = np.arange(len(years)) if all_years else np.flatnonzero((years >= 2000) & (years <= 2025))
    rows = overlap(data[latitude].values, ROWS)
    columns = overlap(data[longitude].values % 360, COLUMNS, longitude=True)
    whole = rows.sum(1)[:, None] * columns.sum(1)[None]
    _, sea = sea_cells()

    def on_cells(values):
        known = np.isfinite(values)
        sums = rows @ np.where(known, values, 0) @ columns.T
        area = rows @ known.astype(float) @ columns.T
        return np.where(area > 0.02 * whole, sums / np.maximum(area, 1e-30), np.nan)

    parts = {}

    def add(name, values, cells=sea):
        parts.setdefault(name, []).append(sea_boxes(values, cells).astype("f4"))

    if variable not in (NUMBER, "cl"):
        for start in range(0, len(keep), 120):
            chosen = field.isel(time=keep[start : start + 120]).transpose("time", latitude, longitude)
            values = on_cells(chosen.values.astype(float))
            add("sea", values)
            add("all", values, np.ones_like(sea))
    else:
        level = next(dim for dim in field.dims if dim not in ("time", latitude, longitude))
        pressure = pressure_of_levels(data, level)
        thickness = np.abs(np.gradient(pressure))
        column = np.flatnonzero(pressure > 200)
        low = np.flatnonzero((pressure[column] >= 700) & (pressure[column] <= 950))
        weights = thickness[column][:, None, None]
        for start in range(0, len(keep), 12):
            chosen = field.isel({"time": keep[start : start + 12], level: column})
            values = chosen.transpose("time", level, latitude, longitude).values.astype(float)
            values = np.where((values > 0) & (values < 1e12), values, np.nan)
            cloudy = np.isfinite(values[:, low])
            sums = (np.nan_to_num(values[:, low]) * weights[low]).sum(1)
            within = np.where(cloudy.any(1), sums / np.maximum((cloudy * weights[low]).sum(1), 1e-9), np.nan)
            within = on_cells(within)
            add("low", within)
            add("ln", np.log(within))
            add("low0", on_cells(sums / weights[low].sum()))
            add("column", on_cells((np.nan_to_num(values) * weights).sum(1) / 1000))
    months = np.array([f"{years[k]:04d}-{numbers[k]:02d}" for k in keep])
    return months, {name: np.concatenate(values) for name, values in parts.items()}


def reduce_file(name, entry):
    calendar = xr.coders.CFDatetimeCoder(use_cftime=True)
    all_years = entry["experiment"] != "amip"
    with tempfile.TemporaryDirectory(dir=FOLDER) as folder:
        if "zstore" in entry:
            data = xr.open_zarr(entry["zstore"], decode_times=calendar, storage_options={"token": "anon"})
            address = entry["zstore"]
        elif entry["era"] == "CMIP6":
            path, address = esgf_download(name, (entry["size"], entry["checksum"], entry["urls"]), folder)
            data = xr.open_dataset(path, decode_times=calendar)
        else:
            path, address = Path(folder) / name, entry["urls"][0]
            download(address, path, checksum=entry["checksum"])
            data = xr.open_dataset(path, decode_times=calendar)
        months, boxes = reduce(data, entry["variable"], all_years)
        data.close()
    about = json.dumps({"url": address, "sha256": entry["checksum"]})
    np.savez(FOLDER / f"{name[:-3]}.npz", months=months, meta=about, **boxes)
    return name


def fetch():
    files = json.loads((FOLDER / "CATALOGUE.json").read_text())["files"]
    wanted = {
        name: entry
        for name, entry in files.items()
        if needed(name, entry) and not (FOLDER / f"{name[:-3]}.npz").exists()
    }
    failed = []
    with ProcessPoolExecutor(4) as pool:
        jobs = {pool.submit(reduce_file, name, entry): name for name, entry in wanted.items()}
        for job in as_completed(jobs):
            try:
                print(f"  {job.result()}", flush=True)
            except (requests.RequestException, OSError, ValueError) as error:
                failed.append(f"{jobs[job]}: {type(error).__name__} {error}")
    if failed:
        raise SystemExit("not fetched, start again:\n  " + "\n  ".join(failed))


STAGES = {"list": make_list, "fetch": fetch}

if __name__ == "__main__":
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
