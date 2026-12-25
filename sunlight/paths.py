"""Where the files lie. The folders under data/ are described in data/README.md."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"  # files as their providers publish them
REDUCED = ROOT / "data" / "extract"  # files reduced by the scripts in download/

# Another folder for a new run, so that check.py can compare it with the stored results: RUN_FOLDER=<folder>.
RUN = Path(os.environ.get("RUN_FOLDER", ROOT)).resolve()
RESULTS = RUN / "results"
FIGURES = RUN / "figures"
WORK = RUN / "work"  # intermediate files of analysis/00_prepare.py and 06_winds_and_storms.py

CERES = RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202608.nc"  # its last month is July 2026
# The same, to September
CERES_TOA = RAW / "ceres_ebaf_toa_ed4.2.1" / "CERES_EBAF-TOA_Edition4.2.1_200003-202609.nc"
NEW_MODELS = REDUCED / "cmip7_toa"  # zonal and global means of the models of CMIP7 and CERESMIP
OVER_OBSERVED_OCEAN = REDUCED / "amip_longer"  # ECMWF, E3SM 3 and X-SHiELD run over the observed ocean
TEACHERS = REDUCED / "amip_piforcing"  # eight models over the ocean of 1870-2014 with fixed emissions
OCEAN_BOXES = REDUCED / "ace_ocean"  # sea temperature and ice area by month, on boxes
SERIES = ROOT / "results" / "series"  # monthly means of model runs that download/ reads from public archives


def write_json(folder, name, result):
    """Store a result under results/<folder>/<name>.json."""
    path = RESULTS / folder / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, default=float) + "\n")


def read_json(folder, name):
    """Read a result, results/<folder>/<name>.json.

    In a new run (RUN_FOLDER) the stored one is read if the script that makes it was left out (run_all.sh).
    """
    path = RESULTS / folder / f"{name}.json"
    if not path.exists():
        path = ROOT / "results" / folder / f"{name}.json"
        print(f"  reads the stored {path.relative_to(ROOT)}", flush=True)
    return json.loads(path.read_text())


def store(name, result):
    """Store a result of a script in supporting/, results/supporting/<topic>/<name>.json."""
    write_json("supporting", name, result)
    print(f"  results/supporting/{name}.json", flush=True)


def supporting(name):
    """Read such a result."""
    return read_json("supporting", name)
