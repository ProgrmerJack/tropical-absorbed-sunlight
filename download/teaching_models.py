"""The teaching models: CMIP6 `amip-piForcing`, eight models (ten runs) over the ocean of 1870-2014 with fixed emissions.

Monthly means on boxes of 5 degrees of reflected sunlight (all sky, rsut; without clouds, rsutcs) and outgoing heat (rlut,
rlutcs), and the global mean of reflected sunlight. About 1.5 GB are fetched for each field and not kept.

Writes  data/extract/amip_piforcing/maps/<model>__<run>.npz, maps/<field>/<model>__<run>.npz, series.json
Usage   python download/teaching_models.py [rsut] [rsutcs] [rlut] [rlutcs]
"""

import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sunlight.fetch import add_to_manifest, esgf_download, esgf_files
from sunlight.grids import row_weights, to_boxes
from sunlight.months import TEACHING
from sunlight.paths import TEACHERS

FIELDS = ("rsut", "rsutcs", "rlut", "rlutcs")


def reduce_file(job):
    """One file: model, run, months, boxes, global means, and where it came from."""
    name, entry = job
    field, _, model, _, run = name.split("_")[:5]
    with tempfile.TemporaryDirectory(dir=TEACHERS) as folder:
        path, address = esgf_download(name, entry, folder)
        calendar = xr.coders.CFDatetimeCoder(use_cftime=True)
        with xr.open_dataset(path, decode_times=calendar) as data:
            months = [f"{time.year}-{time.month:02d}" for time in data.time.values]
            latitude, longitude = data.lat.values.astype(float), data.lon.values
            bounds = next((data[v].values for v in ("lat_bnds", "lat_bounds") if v in data), None)
            if bounds is not None and bounds.ndim == 2:
                weights = np.abs(np.diff(np.sin(np.deg2rad(bounds)), axis=1))[:, 0]
                weights = weights / weights.sum()
            else:
                weights = row_weights(latitude)
            boxes, means = [], []
            for start in range(0, len(months), 60):
                values = data[field].isel(time=slice(start, start + 60)).values.astype(float)
                boxes.append(to_boxes(values, latitude, longitude).astype("f4"))
                means.append(values.mean(2) @ weights)
    source = {name: {"url": address, "sha256": entry[1]}}
    return model, run, months, np.concatenate(boxes), np.concatenate(means), source


def main(field):
    folder = TEACHERS / "maps" / ("" if field == "rsut" else field)
    folder.mkdir(parents=True, exist_ok=True)
    files = esgf_files(project="CMIP6", experiment_id="amip-piForcing", variable_id=field, table_id="Amon")
    # One model gives no single monthly series of 1870-2014; some models add a second file of the last years.
    wanted = [(n, e) for n, e in sorted(files.items()) if "GISS" not in n and "197901-201412" not in n]
    parts = {}
    with ProcessPoolExecutor(4) as pool:
        for model, run, months, boxes, means, source in pool.map(reduce_file, wanted):
            parts.setdefault((model, run), []).append((months, boxes, means))
            add_to_manifest(folder, source)
            print(f"  {field} {model} {run}: {len(months)} months", flush=True)
    series = {}
    for (model, run), pieces in parts.items():
        months = np.concatenate([piece[0] for piece in pieces])
        boxes, means = (np.concatenate([piece[k] for piece in pieces]) for k in (1, 2))
        order = np.argsort(months)
        order = order[(months[order] >= TEACHING[0]) & (months[order] <= TEACHING[1])]
        name = "reflected" if field == "rsut" else field
        np.savez_compressed(folder / f"{model}__{run}.npz", months=months[order], **{name: boxes[order]})
        series.setdefault(model, {})[run] = dict(zip(months[order], means[order].tolist()))
    if field == "rsut":
        (TEACHERS / "series.json").write_text(json.dumps(series) + "\n")


if __name__ == "__main__":
    for field in sys.argv[1:] or FIELDS:
        main(field)
