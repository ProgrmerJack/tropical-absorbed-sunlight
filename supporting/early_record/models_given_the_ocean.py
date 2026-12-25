"""How many models that are given the observed ocean contain the fall of the reflected light in 2002?

One to three runs of 44 models of the generation before and up to three of the eight new ones, over the ocean cells that
SeaWiFS sees, March 2000 to December 2002 less 2003-2007, for the globe and in five years on either side (Supplementary Notes 1
and 29).

Reads   results/series/cmip6_amip_ocean_belts.json (download/older_models.py), data/extract/{seawifs_par,amip_rsut_1deg},
        results/supporting/early_record/seawifs_pass_time.json
Writes  results/supporting/early_record/models_given_the_ocean.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sunlight.cameras import area_within, read
from sunlight.paths import REDUCED, SERIES, store, supporting

MONTHS = [f"{year}-{month:02d}" for year in range(1998, 2008) for month in range(1, 13)]
DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def change_from_march_2000(series):
    """March 2000 to December 2002 less the calendar means of 2003-2007; a positive value is a brighter
    beginning.
    """
    years = np.reshape(np.asarray(series, float), (10, 12))
    years = years - years[5:].mean(0)
    years[2, :2] = np.nan
    return float(np.nanmean(years[2:5]))


def change_of_five_years(series):
    """1998-2002 less 2003-2007."""
    years = (np.reshape(series, (10, 12)) * DAYS).sum(1) / DAYS.sum()
    return float(years[:5].mean() - years[5:].mean())


def cells_of_seawifs():
    """Area weights by calendar month of the cells that SeaWiFS fills in every year of 1998-2007, 60 S-60 N."""
    months, daylight, pixels = read("seawifs_par")
    chosen = np.array(["1998-01" <= str(month) <= "2007-12" for month in months])
    seen = (pixels[chosen] >= 130) & np.isfinite(daylight[chosen])
    return [area_within(-60, 60) * seen[month::12].all(0) for month in range(12)]


def main():
    older = {}
    for name, run in json.loads((SERIES / "cmip6_amip_ocean_belts.json").read_text()).items():
        older.setdefault(name.split("|")[0], []).append(run["ocean"])
    cells = cells_of_seawifs()
    new = {}
    for path in sorted((REDUCED / "amip_rsut_1deg").glob("*.nc")):
        data = xr.open_dataset(path)
        fields = data.rsut.sel(month=MONTHS).values
        means = []
        for i, field in enumerate(fields):
            weights = cells[i % 12]
            means.append(float((np.where(weights > 0, field, 0) * weights).sum() / weights.sum()))
        new.setdefault(data.attrs["model"], []).append(means)
    models = older | new

    observed = supporting("early_record/seawifs_pass_time")["series_60S_60N"]
    result = {"models": len(models), "runs": sum(map(len, models.values()))}
    for name, measure, stored in (
        ("March 2000 to December 2002 less 2003-2007", change_from_march_2000, "same_months_as_ceres"),
        ("1998-2002 less 2003-2007", change_of_five_years, "five_years"),
    ):
        changes = {model: float(np.mean([measure(run) for run in runs])) for model, runs in models.items()}
        seen = observed[stored]
        result[name] = {
            "observed": seen,
            "models": changes,
            "reach half of the observed change": {
                witness: [model for model, change in changes.items() if change >= seen[witness] / 2]
                for witness in ("ceres", "seawifs_corrected")
                if witness in seen
            },
        }
    store("early_record/models_given_the_ocean", result)


if __name__ == "__main__":
    main()
