"""The part of absorbed sunlight that goes with the winds, read from the pattern of the pressure at sea level.

Ten runs of the ECMWF model over one ocean differ by their weather only. A ridge regression learns from them how the
sunlight absorbed in a belt goes with the pressure on boxes of 10 degrees between 60 S and 60 N; it is then given the
pressure of the reanalyses (Methods, "Winds").
"""

import numpy as np
import xarray as xr

from .grids import LATITUDES, ROW_SHARE, TROPICS, overlap
from .months import BASE
from .paths import OVER_OBSERVED_OCEAN, RAW, REDUCED

RUNS = 10
MONTHS = np.array(
    [f"{year}-{month:02d}" for year in range(2000, 2024) for month in range(1, 13)]
)  # of the runs
CALENDAR = np.array([int(month[5:]) - 1 for month in MONTHS])
SINCE_2003 = MONTHS >= "2003-01"
BELTS = {"tropics": TROPICS, "beyond_30": ~TROPICS, "globe": np.ones(36, bool)}

PRESSURE_ROWS = np.arange(-55, 60, 10.0)  # centres of the boxes of the pressure
PRESSURE_COLUMNS = np.arange(5, 360, 10.0)
WITHIN_60 = slice(6, 30)  # rows of 5 degrees between 60 S and 60 N
REANALYSES = ("JRA-3Q", "MERRA-2", "ERA5")


def pattern(pressure):
    """Pressure on boxes of 10 degrees as predictors: without its area mean, weighted by the root of the area."""
    weights = np.cos(np.deg2rad(PRESSURE_ROWS))[:, None]
    level = (pressure * weights).sum((-2, -1), keepdims=True) / (36 * weights.sum())
    return ((pressure - level) * np.sqrt(weights)).reshape(*pressure.shape[:-2], 432)


def pattern_of_runs():
    """Predictors (run, month, box) of the ten runs, 2000-2023."""
    pressure = np.load(OVER_OBSERVED_OCEAN / "ifsruns_avg_msl.npz")["boxes"][..., WITHIN_60, :].astype("f8")
    weights = np.cos(np.deg2rad(LATITUDES[WITHIN_60]))[:, None]
    summed = (pressure * weights).reshape(RUNS, len(MONTHS), 12, 2, 36, 2).sum((-3, -1))
    return pattern(summed / (2 * weights.reshape(12, 2).sum(1)[:, None])) / 100


def sunlight_of_runs():
    """Absorbed sunlight (run, month, latitude, longitude) of the ten runs on boxes of 5 degrees."""
    files = [np.load(OVER_OBSERVED_OCEAN / f"ifs_r{run}.npz") for run in range(RUNS)]
    return -np.stack([data["boxes"] for data in files]).astype("f8")


def in_belt(sunlight, rows):
    """Part of a belt in the global mean (last two axes latitude and longitude)."""
    return sunlight.mean(-1)[..., rows] @ ROW_SHARE[rows]


def less_the_others(values, without=None):
    """Every run less the mean of the others; WITHOUT leaves one run out altogether."""
    kept = values[[run for run in range(len(values)) if run != without]]
    return kept - (kept.sum(0) - kept) / (len(kept) - 1)


def one_run_less_the_others(values, run):
    return values[run] - (values.sum(0) - values[run]) / (len(values) - 1)


def fit_by_month(predictors, sunlight, penalties):
    """Ridge regression for every calendar month from it and its two neighbours: (penalty, month, predictor)."""
    coefficients = np.empty((len(penalties), 12, predictors.shape[-1]))
    for month in range(12):
        season = np.isin(CALENDAR, [(month - 1) % 12, month, (month + 1) % 12])
        x = predictors[:, season].reshape(-1, predictors.shape[-1])
        y = sunlight[:, season].ravel()
        eigenvalues, vectors = np.linalg.eigh(x.T @ x)
        projected = vectors.T @ (x.T @ y)
        for i, penalty in enumerate(penalties):
            coefficients[i, month] = vectors @ (projected / (eigenvalues + penalty * eigenvalues.mean()))
    return coefficients


def predict_by_month(predictors, coefficients, calendar=CALENDAR):
    """Sunlight that goes with a pattern of pressure."""
    return np.einsum("tp,tp->t", predictors, coefficients[calendar])


def pressure_of(name):
    """Pressure at sea level (hPa) of a reanalysis on boxes of 10 degrees, January 2003 to December 2023."""
    wanted = [month for month in MONTHS if month >= "2003-01"]
    if name == "ERA5":
        years = [
            _boxes(RAW / f"era5_state_gdex/era5_msl_{year}.nc", "MSL", "latitude", "longitude", "time")
            for year in range(2003, 2023)
        ]
        latest = _boxes(
            RAW / "era5_monthly/era5_sl_2020-2025.nc", "msl", "latitude", "longitude", "valid_time"
        )
        in_2023 = [i for i, month in enumerate(latest[0]) if month[:4] == "2023"]
        months = [month for part in years for month in part[0]] + [latest[0][i] for i in in_2023]
        pressure = np.concatenate([part[1] for part in years] + [latest[1][in_2023]])
    else:
        prefix, variable = {
            "JRA-3Q": ("jra3q_mon/jra3q_mon", "psl"),
            "MERRA-2": ("m2tmnxslv/m2tmnxslv", "SLP"),
        }[name]
        files = [REDUCED / f"{prefix}_{month.replace('-', '')}.nc" for month in wanted]
        months = wanted
        pressure = np.concatenate([_boxes(file, variable, "lat", "lon", "time")[1] for file in files])
    if months != wanted or not (950 < pressure.min() and pressure.max() < 1060):
        raise ValueError(f"unexpected months or values in {name}")
    return pressure


def _boxes(path, variable, latitude, longitude, time):
    data = xr.open_dataset(path)
    values = data[variable].transpose(time, latitude, longitude).values.astype("f8") / 100
    rows = overlap(data[latitude].values, PRESSURE_ROWS)
    columns = overlap(data[longitude].values % 360, PRESSURE_COLUMNS, longitude=True)
    months = [str(moment)[:7] for moment in data[time].values]
    area = rows @ np.ones(values.shape[1:]) @ columns.T
    return months, np.einsum("al,tlo,bo->tab", rows, values, columns) / area


def in_base(months=MONTHS):
    return (np.asarray(months) >= BASE[0]) & (np.asarray(months) <= BASE[1])
