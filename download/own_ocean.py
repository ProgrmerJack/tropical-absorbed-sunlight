"""Models that were given the ocean of their own world: CMIP6 experiment piSST, and the thirty years it was taken from.

For each of four models the years of the control run are found whose sea temperature is that of piSST, and global means of
reflected sunlight of both are stored; and up to ten runs of the same model over one observed ocean (amip), whose differences
are weather alone (Supplementary Note 3).

Writes  data/extract/own_ocean/<model>.nc, <model>_amip.nc
Usage   python download/own_ocean.py
Public, no login: ESGF for piSST, the Pangeo copy on Google Cloud for the control and amip runs.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from older_models import months_of, open_run, run_number

from sunlight.fetch import esgf_download, esgf_files, pangeo_catalogue
from sunlight.paths import REDUCED

FOLDER = REDUCED / "own_ocean"
MODELS = {  # run of the control experiment; years from its beginning to the expected first year
    "CESM2": ("r1i1p1f1", 610),
    "CNRM-CM6-1": ("r1i1p1f2", 110),
    "HadGEM3-GC31-LL": ("r1i1p1f1", 110),
    "IPSL-CM6A-LR": ("r1i1p1f1", 110),
}
BOXES = {  # south, north, west, east
    "Nino 3.4": (-5, 5, 190, 240),
    "North Atlantic": (10, 30, 320, 340),
    "South Pacific": (-40, -20, 220, 260),
    "South Indian Ocean": (-35, -15, 70, 95),
}
MONTHS = 360


def global_mean(field, latitude):
    weights = np.cos(np.deg2rad(latitude))
    return np.asarray(field, float).mean(-1) @ weights / weights.sum()


def box_mean(field, latitude, longitude, box):
    rows = (latitude >= box[0]) & (latitude <= box[1])
    columns = (longitude >= box[2]) & (longitude <= box[3])
    return np.asarray(field[:, rows][:, :, columns], float).mean((1, 2))


def root_mean_square(values):
    return float(np.sqrt(np.mean(np.square(values))))


def stores(model, experiment, run=None):
    catalogue = pangeo_catalogue()
    rows = catalogue[
        (catalogue.source_id == model)
        & (catalogue.experiment_id == experiment)
        & (catalogue.table_id == "Amon")
    ]
    return rows if run is None else rows[rows.member_id == run]


def coupled_and_ocean_only(model):
    run, expected = MODELS[model]
    rows = stores(model, "piControl", run).sort_values("version")
    control = {name: open_run(rows[rows.variable_id == name].zstore.iloc[-1]) for name in ("ts", "rsut")}
    given = {}
    with tempfile.TemporaryDirectory(dir=FOLDER) as folder:
        for name in ("ts", "rsut"):
            files = esgf_files(
                project="CMIP6", experiment_id="piSST", variable_id=name, table_id="Amon", source_id=model
            )
            path, _ = esgf_download(*next(iter(files.items())), folder)
            given[name] = xr.open_dataset(path, decode_times=False).load()
    latitude, longitude = given["ts"].lat.values, given["ts"].lon.values
    wanted = {n: box_mean(given["ts"].ts.values, latitude, longitude, box) for n, box in BOXES.items()}
    temperature = control["ts"].ts
    place = control["ts"].lat.values, control["ts"].lon.values

    # The first two years of the central Pacific tell the year; the search begins at the expected one.
    best = None
    for shift in sorted(range(-20, 21), key=abs):
        first = 12 * (expected + shift)
        if not 0 <= first <= temperature.sizes["time"] - MONTHS:
            continue
        pacific = box_mean(temperature[first : first + 24].values, *place, BOXES["Nino 3.4"])
        distance = root_mean_square(pacific - wanted["Nino 3.4"][:24])
        if best is None or distance < best[1]:
            best = first, distance
        if distance < 0.1:
            break
    period = slice(best[0], best[0] + MONTHS)
    sea = temperature[period].values
    distances = {n: root_mean_square(box_mean(sea, *place, box) - wanted[n]) for n, box in BOXES.items()}
    if max(distances.values()) > 0.3:
        raise ValueError(f"{model}: the ocean was not found in the control run")
    reflected = control["rsut"].rsut[period].values
    fields = {
        "coupled": ("month", global_mean(reflected, control["rsut"].lat.values)),
        "ocean_only": ("month", global_mean(given["rsut"].rsut.values, given["rsut"].lat.values)),
    }
    about = {"model": model, "control_first_year": best[0] // 12 + 1}
    about |= {f"rms_{name}": value for name, value in distances.items()}
    xr.Dataset(fields, {"month": np.arange(MONTHS)}, about).to_netcdf(FOLDER / f"{model}.nc")
    print(f"  {model}: control years {best[0] // 12 + 1} to {best[0] // 12 + 30}", flush=True)


def weather_alone(model, most=10):
    """Global means of 1979-2014 of up to MOST runs over the observed ocean."""
    rows = stores(model, "amip")
    rows = rows[rows.variable_id == "rsut"].sort_values("version").groupby("member_id").zstore.last()
    runs = sorted(rows.index, key=run_number)[:most]
    series = []
    for run in runs:
        data = open_run(rows[run])
        months = months_of(data)
        chosen = np.flatnonzero((months >= 197901) & (months <= 201412))
        if len(chosen) != 432:
            raise ValueError(f"{model} {run}: {len(chosen)} months of 1979-2014")
        values = data.rsut[int(chosen[0]) : int(chosen[-1]) + 1].values
        series.append(global_mean(values, data.lat.values))
    data = xr.Dataset({"reflected": (("member", "month"), np.stack(series))}, {"member": runs})
    data.to_netcdf(FOLDER / f"{model}_amip.nc")
    print(f"  {model}: {len(runs)} amip runs", flush=True)


if __name__ == "__main__":
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name in MODELS:
        coupled_and_ocean_only(name)
        weather_alone(name)
