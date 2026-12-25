"""Climate models run over the observed ocean beyond 2021, on boxes of 5 degrees, monthly.

  ecmwf      ECMWF IFS cycle 48r1, ten runs 1980-2023 at 28 km (project EERIE, doi:10.21957/v75b-4c45, open at the German
             Climate Computing Centre): sunlight, pressure at sea level, outgoing heat, sunlight without clouds, cloud cover,
             water vapour, from 2000 on -> ifs_r<run>.npz, ifsruns_avg_msl.npz, ifsfield_<field>.npz
  e3sm       E3SM 3.0, three runs 1870-2022 (ESGF, CC BY 4.0): sunlight from 2000 on -> e3sm3_r<run>.npz
  xshield    X-SHiELD at 3 km, one run 2013-2023, six-hourly at 1 degree (Allen Institute for AI, CC BY 4.0): sunlight and
             pressure at the surface -> xshield_<field>.npz
  shield     SHiELD, two runs 2000-2021, every third day (Allen Institute for AI): sunlight -> ../ace_ocean/shield_parent_<run>.nc

Writes  data/extract/amip_longer/*.npz
Usage   python download/runs_over_observed_ocean.py [ecmwf] [e3sm] [xshield] [shield]
Public, no login. The server of the ECMWF runs answers with errors for minutes at times; six connections are the most.
"""

import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sunlight.fetch import add_to_manifest, download, read
from sunlight.grids import LATITUDES, LONGITUDES, global_mean, row_weights, to_boxes
from sunlight.paths import OCEAN_BOXES, OVER_OBSERVED_OCEAN

MONTHS = [f"{year}-{month:02d}" for year in range(2000, 2024) for month in range(1, 13)]


def boxes_by_rows(values, latitude):
    """Means over boxes of 5 degrees; every row counts in the box that holds its centre.

    Also the global mean.
    """
    pole = np.sign(latitude[0]) * 90
    borders = np.r_[pole, (latitude[1:] + latitude[:-1]) / 2, -pole]
    weights = np.abs(np.diff(np.sin(np.deg2rad(borders))))
    zonal = values.reshape(len(latitude), 72, -1).mean(2)
    row = np.minimum(((latitude + 90) / 5).astype(int), 35)
    boxes = np.stack([weights[row == k] @ zonal[row == k] / weights[row == k].sum() for k in range(36)])
    return boxes, float(values.mean(1) @ weights / weights.sum())


# --- ECMWF --------------------------------------------------------------------------------------------------

EERIE = "https://eerie.cloud.dkrz.de/datasets/ifs-amip-tco399.hist.v20240901.atmos.gr025.2D_monthly/kerchunk"
FIELDS_OF_ECMWF = {  # runs
    "mtnlwrf": 10,
    "mtnswrfcs": 5,
    "avg_tcwv": 5,
    "avg_lcc_frac": 5,
    "avg_mcc_frac": 5,
    "avg_hcc_frac": 5,
}


def ecmwf_field(job):
    """One monthly field (one GRIB message on 0.25 degree): global mean and means of the boxes."""
    import eccodes

    field, month, run = job
    position = (int(month[:4]) - 1980) * 12 + int(month[5:]) - 1
    message = eccodes.codes_new_from_message(read(f"{EERIE}/{field}/{position}.{run}.0", attempts=9))
    date = str(eccodes.codes_get(message, "dataDate"))
    values = eccodes.codes_get_values(message).reshape(721, 1440)
    eccodes.codes_release(message)
    if date[:6] != month.replace("-", ""):
        raise ValueError(f"{field} {month}: the message is of {date}")
    boxes, mean = boxes_by_rows(values, np.linspace(90, -90, 721))
    return mean, boxes.astype("f4")


def ecmwf_runs(field, runs):
    """Global means (run, month) and boxes (run, month, latitude, longitude)."""
    jobs = [(field, month, run) for run in range(runs) for month in MONTHS]
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(ecmwf_field, jobs, chunksize=6))
    means = np.array([row[0] for row in rows]).reshape(runs, len(MONTHS))
    source = {"url": f"{EERIE}/{field}/<month since 1980-01>.<run>.0", "doi": "10.21957/v75b-4c45"}
    print(f"  ECMWF {field}: {runs} runs, mean {means.mean():.4g}", flush=True)
    return means, np.stack([row[1] for row in rows]).reshape(runs, len(MONTHS), 36, 72), source


def ecmwf():
    folder, months = OVER_OBSERVED_OCEAN, np.array(MONTHS)
    arriving, arriving_boxes, _ = ecmwf_runs("mtdwswrf", 1)  # the same in every run
    absorbed, boxes, source = ecmwf_runs("mtnswrf", 10)
    for run in range(10):
        np.savez(
            folder / f"ifs_r{run}.npz",
            months=months,
            arriving=arriving[0],
            reflected=arriving[0] - absorbed[run],
            boxes=arriving_boxes[0] - boxes[run],
        )
        add_to_manifest(folder, {f"ifs_r{run}.npz": source})
    _, boxes, source = ecmwf_runs("avg_msl", 10)
    np.savez(folder / "ifsruns_avg_msl.npz", months=months, boxes=boxes)
    add_to_manifest(folder, {"ifsruns_avg_msl.npz": source})
    for field, runs in FIELDS_OF_ECMWF.items():
        means, boxes, source = ecmwf_runs(field, runs)
        np.savez(folder / f"ifsfield_{field}.npz", months=months, globe=means, boxes=boxes.mean(0))
        add_to_manifest(folder, {f"ifsfield_{field}.npz": source | {"runs": runs}})


# --- E3SM ---------------------------------------------------------------------------------------------------

E3SM = (
    "https://esgf-node.ornl.gov/thredds/fileServer/user_pub_work/CMIP6-E3SM-Ext/CMIP/E3SM-Project/E3SM-3-0/amip/"
    "{run}/Amon/{variable}/gr/{version}/{variable}_Amon_E3SM-3-0_amip_{run}_gr_{years}.nc"
)
E3SM_RUNS = {"r1i1p1f1": "v20250830", "r2i1p1f1": "v20250831", "r3i1p1f1": "v20250901"}
E3SM_YEARS = ("200001-200912", "201001-201912", "202001-202212")


def e3sm_file(run, variable, years):
    address = E3SM.format(run=run, variable=variable, version=E3SM_RUNS[run], years=years)
    with tempfile.TemporaryDirectory(dir=OVER_OBSERVED_OCEAN) as folder:
        path = Path(folder) / "file.nc"
        checksum = download(address, path)
        with xr.open_dataset(path, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True)) as data:
            values = data[variable].values.astype(float)
            latitude = data.lat.values.astype(float)
            boxes = to_boxes(values, latitude, data.lon.values).astype("f4")
            months = [f"{time.year}-{time.month:02d}" for time in data.time.values]
    return months, values.mean(2) @ row_weights(latitude), boxes, {"url": address, "sha256": checksum}


def e3sm():
    for run in E3SM_RUNS:
        parts = {name: [e3sm_file(run, name, years) for years in E3SM_YEARS] for name in ("rsut", "rsdt")}
        months, reflected, boxes = (np.concatenate([p[k] for p in parts["rsut"]]) for k in range(3))
        arriving = np.concatenate([p[1] for p in parts["rsdt"]])
        name = f"e3sm3_{run[:2]}.npz"
        np.savez(
            OVER_OBSERVED_OCEAN / name, months=months, arriving=arriving, reflected=reflected, boxes=boxes
        )
        sources = [part[3] for pieces in parts.values() for part in pieces]
        add_to_manifest(OVER_OBSERVED_OCEAN, {name: {"files": sources, "licence": "CC BY 4.0"}})
        print(f"  E3SM {run}: {months[0]} to {months[-1]}", flush=True)


# --- X-SHiELD -----------------------------------------------------------------------------------------------

XSHIELD = (
    "https://huggingface.co/buckets/allenai/ai2cm-xshield/resolve/xshield/"
    "2025-09-16-X-SHiELD-AMIP-1deg-8layer-11yr.zarr"
)
STEPS, STEPS_IN_A_PIECE = 16080, 360  # six-hourly from 1 January 2013, 06 UTC
XSHIELD_FIELDS = ("DSWRFtoa", "USWRFtoa", "ULWRFtoa", "PRESsfc")


def xshield_coordinate(name, kind):
    from numcodecs.zstd import Zstd

    return np.frombuffer(Zstd().decode(read(f"{XSHIELD}/{name}/c/0")), kind).astype(float)


def xshield_piece(job):
    """Sums and numbers of steps by month from one piece of the archive.

    A piece holds 360 steps, each packed by itself; its last bytes tell where every step begins and how long
    it is.
    """
    from numcodecs.zstd import Zstd

    field, piece, latitude, months = job
    content, unpack = read(f"{XSHIELD}/{field}/c/{piece}/0/0"), Zstd()
    index = np.frombuffer(content[-(16 * STEPS_IN_A_PIECE + 4) : -4], "<u8").reshape(STEPS_IN_A_PIECE, 2)
    sums = {}
    for k, (start, length) in enumerate(index):
        step = piece * STEPS_IN_A_PIECE + k
        if step >= STEPS or start == 2**64 - 1:
            continue
        values = np.frombuffer(unpack.decode(content[int(start) : int(start + length)]), "<f4")
        boxes, _ = boxes_by_rows(values.reshape(180, 360).astype(float), latitude)
        entry = sums.setdefault(months[step], [np.zeros((36, 72)), 0])
        entry[0] += boxes
        entry[1] += 1
    return sums


def xshield():
    about = json.loads(read(f"{XSHIELD}/zarr.json"))["consolidated_metadata"]["metadata"]
    kinds = {"float64": "<f8", "float32": "<f4", "int64": "<i8"}
    latitude = xshield_coordinate("grid_yt", kinds[about["grid_yt"]["data_type"]])
    hours = xshield_coordinate("time", kinds[about["time"]["data_type"]])
    for field in XSHIELD_FIELDS:
        # A mean over six hours carries the time of its end.
        shift = 3 if "mean" in about[field]["attributes"]["cell_methods"] else 0
        times = pd.Timestamp("2013-01-01T06:00") + pd.to_timedelta(hours - shift, "h")
        months = [f"{time:%Y-%m}" for time in times]
        jobs = [(field, k, latitude, months) for k in range(-(-STEPS // STEPS_IN_A_PIECE))]
        total = {}
        with ProcessPoolExecutor(6) as pool:
            for sums in pool.map(xshield_piece, jobs):
                for month, (boxes, number) in sums.items():
                    entry = total.setdefault(month, [np.zeros((36, 72)), 0])
                    entry[0] += boxes
                    entry[1] += number
        complete = sorted(month for month, (_, number) in total.items() if number >= 100)
        boxes = np.stack([total[month][0] / total[month][1] for month in complete]).astype("f4")
        name = f"xshield_{field}.npz"
        np.savez(OVER_OBSERVED_OCEAN / name, months=np.array(complete), boxes=boxes)
        source = {"url": f"{XSHIELD}/{field}", "licence": "CC BY 4.0"}
        add_to_manifest(OVER_OBSERVED_OCEAN, {name: source})
        print(f"  X-SHiELD {field}: {len(complete)} months", flush=True)


# --- SHiELD -------------------------------------------------------------------------------------------------

SHIELD = "hf://buckets/allenai/ACE2S-SHiELD-plus-reference-data/AMIP-ensemble/ic_000{run}.zarr"


def shield():
    """Reflected sunlight of every third day from January 2000; the fluxes are means over the six hours before
    their time.
    """
    for run in (1, 2):
        field = xr.open_zarr(SHIELD.format(run=run), chunks=None, consolidated=False).USWRFtoa
        latitude, longitude = (field[name].values.astype(float) for name in field.dims[1:])
        days = (pd.DatetimeIndex(field.indexes["time"].astype(str)) - pd.Timedelta(hours=3)).normalize()
        chosen = pd.DatetimeIndex(sorted(set(days[days >= "2000-01-01"])))[::3]

        def one_day(day):
            steps = np.flatnonzero(days == day)
            if len(steps) != 4:
                return None
            values = field.isel(time=slice(int(steps[0]), int(steps[-1]) + 1)).values.astype(float)
            return f"{day:%Y-%m}", to_boxes(values.mean(0), latitude, longitude)

        by_month = {}
        with ThreadPoolExecutor(12) as pool:
            for row in pool.map(one_day, chosen):
                if row:
                    by_month.setdefault(row[0], []).append(row[1])
        months = sorted(by_month)
        boxes = np.stack([np.mean(by_month[month], 0) for month in months])
        result = xr.Dataset(
            {
                "reflected": (("month", "lat", "lon"), boxes.astype("f4")),
                "globe": ("month", global_mean(boxes)),
                "days": ("month", [len(by_month[month]) for month in months]),
            },
            {"month": months, "lat": LATITUDES, "lon": LONGITUDES},
        )
        result.to_netcdf(OCEAN_BOXES / f"shield_parent_{run}.nc")
        print(f"  SHiELD run {run}: {months[0]} to {months[-1]}", flush=True)


STAGES = {"ecmwf": ecmwf, "e3sm": e3sm, "xshield": xshield, "shield": shield}

if __name__ == "__main__":
    OVER_OBSERVED_OCEAN.mkdir(parents=True, exist_ok=True)
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
