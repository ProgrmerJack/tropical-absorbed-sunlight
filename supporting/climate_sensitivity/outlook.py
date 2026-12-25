"""Does the darkening go on until 2050? Six new models on the medium path of emissions (Extended Data Fig. 10; Note 33).

The pace of absorbed sunlight in 2003-2025 and in 2026-2050 is split into the response to warming, the sun's own cycle, and a
rest that is put down to changed emissions and rapid adjustments.

Reads   data/extract/cmip7_future (historical, esm-hist, scen7-m, esm-scen7-m, abrupt-4xCO2)
Writes  results/supporting/climate_sensitivity/outlook.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sunlight.paths import REDUCED, store
from sunlight.statistics import trend

FOLDER = REDUCED / "cmip7_future"
PAST, NEXT, BEFORE_THE_GAP = (2003, 2025), (2026, 2050), (2003, 2018)
PATHS = (("historical", "scen7-m"), ("esm-hist", "esm-scen7-m"))
DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def yearly(paths, variable):
    """Yearly global means over joined files, months weighted by their days; only complete years."""
    parts = []
    for path in paths:
        data = xr.open_dataset(path)
        first_file = json.loads(data.attrs["files"])[0]
        if not first_file.startswith(variable + "_tavg-"):  # daily extremes carry the same name of variable
            raise ValueError(f"{path}: {first_file} is not a mean")
        values = data[f"{variable}_global"].values.astype(float)
        parts.append(pd.Series(values, data.month.values.astype(str)))
    series = pd.concat(parts)
    series = series[~series.index.duplicated()].sort_index()
    years = series.index.str[:4].astype(int)
    days = pd.Series(DAYS[series.index.str[5:7].astype(int) - 1], years)
    means = (pd.Series(series.values, years) * days.values).groupby(level=0).sum() / days.groupby(
        level=0
    ).sum()
    return means[days.groupby(level=0).size() == 12]


def mean_of_runs(model_runs):
    """Absorbed sunlight, temperature and arriving sunlight, mean over the runs of one model."""
    return [sum(run[k] for run in model_runs) / len(model_runs) for k in range(3)]


def runs_by_model():
    """{model: [(absorbed sunlight, surface air temperature, arriving sunlight), ...]} of the runs that reach
    2050.
    """
    result = {}
    for past, future in PATHS:
        for path in sorted((FOLDER / past).glob("*__rsut.nc")):
            model, run, _ = path.stem.split("__")
            files = {
                variable: [
                    FOLDER
                    / experiment
                    / (f"{model}__rsdt.nc" if variable == "rsdt" else f"{model}__{run}__{variable}.nc")
                    for experiment in (past, future)
                ]
                for variable in ("rsdt", "rsut", "tas")
            }
            if not all(file.exists() for pair in files.values() for file in pair):
                continue
            arriving = yearly(files["rsdt"], "rsdt")
            absorbed = arriving - yearly(files["rsut"], "rsut")
            temperature = yearly(files["tas"], "tas")
            if set(range(PAST[0], NEXT[1] + 1)) <= set(absorbed.index) & set(temperature.index):
                result.setdefault(model, []).append((absorbed, temperature, arriving))
    return result


def response_to_warming(model):
    """Absorbed sunlight per degree in the 150 years after an abrupt fourfold CO2: all years, and years 21 to
    150.
    """
    folder = FOLDER / "abrupt-4xCO2"
    names = {"rsdt": f"{model}__rsdt.nc", "rsut": f"{model}__*__rsut.nc", "tas": f"{model}__*__tas.nc"}
    files = {variable: sorted(folder.glob(name)) for variable, name in names.items()}
    if not all(files.values()):
        return None
    arriving, reflected, temperature = (yearly(files[v][:1], v) for v in ("rsdt", "rsut", "tas"))
    absorbed = arriving - reflected
    years = absorbed.index.intersection(temperature.index)[:150]
    x, y = temperature.loc[years].values, absorbed.loc[years].values
    return [float(np.polyfit(x, y, 1)[0]), float(np.polyfit(x[20:], y[20:], 1)[0]), len(years)]


def pace(series, period):
    """Slope per decade within PERIOD."""
    return trend(series.loc[period[0] : period[1]])[0]


def parts_of_the_pace(runs, response):
    """W m-2 per decade in the periods, for the mean of the runs of one model."""
    absorbed, temperature, arriving = mean_of_runs(runs)
    usual = slice(*BEFORE_THE_GAP)
    fraction = float(
        absorbed.loc[usual].mean() / arriving.loc[usual].mean()
    )  # of the sunlight that is absorbed
    entry = {"runs": len(runs), "response": response}
    for name, period in (("past", PAST), ("next", NEXT), ("2003_2018", BEFORE_THE_GAP)):
        entry[name] = pace(absorbed, period)
        entry[f"sun_{name}"] = fraction * pace(arriving, period)
        entry[f"warming_{name}"] = pace(temperature, period)
        entry[f"by_warming_{name}"] = response[0] * entry[f"warming_{name}"]
        for ending, slope in (("", response[0]), ("_years_21_to_150", response[1])):
            entry[f"emissions_{name}{ending}"] = (
                entry[name] - entry[f"sun_{name}"] - slope * entry[f"warming_{name}"]
            )
    change = absorbed - absorbed.loc[usual].mean()
    if 2060 in change.index and 2060 in temperature.index:
        entry["change_2041_2060"] = float(change.loc[2041:2060].mean())
        entry["warming_2041_2060"] = float(temperature.loc[2041:2060].mean() - temperature.loc[usual].mean())
    entry["yearly"] = {int(year): float(value) for year, value in change.items()}
    return entry


def mean_and_half_width(values):
    """Mean over the models and its 90 % half-width (Student)."""
    values = np.asarray(values, float)
    student = stats.t.ppf(0.95, len(values) - 1)
    return [float(values.mean()), float(student * values.std(ddof=1) / np.sqrt(len(values)))]


def ratio_of_the_paces(models, without_sun=False):
    """Pace after 2025 over the pace before, with its 90 % range from models drawn with replacement."""
    past, later = (
        np.array([entry[name] - (entry[f"sun_{name}"] if without_sun else 0) for entry in models.values()])
        for name in ("past", "next")
    )
    generator = np.random.default_rng(158)
    draws = generator.integers(0, len(past), (4000, len(past)))
    ratios = [later[draw].mean() / past[draw].mean() for draw in draws if past[draw].mean() > 0.05]
    return [float(later.mean() / past.mean()), *np.percentile(ratios, [5, 95]).tolist()]


def main():
    models = {
        model: parts_of_the_pace(runs, response_to_warming(model)) for model, runs in runs_by_model().items()
    }
    numbers = [
        key
        for key in next(iter(models.values()))
        if key not in ("runs", "response", "yearly") and all(key in entry for entry in models.values())
    ]
    summary = {key: mean_and_half_width([entry[key] for entry in models.values()]) for key in numbers}
    for key in ("change_2041_2060", "warming_2041_2060"):  # not every model reaches 2060
        values = [entry[key] for entry in models.values() if key in entry]
        summary[key] = mean_and_half_width(values)
    summary["ratio"] = ratio_of_the_paces(models)
    summary["ratio_no_sun"] = ratio_of_the_paces(models, without_sun=True)
    store("climate_sensitivity/outlook", {"medium": {"models": models, "summary": summary}})


if __name__ == "__main__":
    main()
