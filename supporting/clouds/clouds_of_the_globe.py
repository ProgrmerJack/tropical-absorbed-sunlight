"""Clouds of the whole globe by height, and cloud cover, 2019-2021 above their line of 2003-2018.

  ceres    CERES fluxes by cloud type: the division between low and high clouds changes with the treatment of the line
           -> ceres_layers_globe (Supplementary Note 17)
  misr     MISR, 60 S-60 N: cover by height, and all clouds in W m-2 (Extended Data Fig. 3a) -> misr_60S_60N
  airs     effective cloud cover by height of the infrared sounder AIRS, one instrument for all years -> airs (Note 17)
  cover    cloud cover by day of MODIS on Aqua and Terra and of CERES, 60 S-60 N, weighted by area and arriving sunlight
           -> cover (Note 18)

Run analysis/00_prepare.py and 02_ocean_and_budget.py first.
Reads   work/ceres_cloud_layers.npz, results/clouds/misr_months.csv, results/ocean_and_budget/months.csv,
        data/extract/{airs_clouds,myd08_m3,mod08_m3}, CERES EBAF
Writes  results/supporting/clouds/*.json
Usage   python supporting/clouds/clouds_of_the_globe.py [ceres] [misr] [airs] [cover]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sunlight.budget import budget_months
from sunlight.clouds import LAYERS, MISR_LAYERS, terra_aqua_then_noaa20
from sunlight.comparison import beyond_strength_on_ocean
from sunlight.droplets import cells_60
from sunlight.grids import AREA
from sunlight.months import BASE, departures, departures_of_fields
from sunlight.parallel import in_parallel
from sunlight.paths import CERES, REDUCED, RESULTS, WORK, store
from sunlight.satellites import belt_of_ceres, months_of
from sunlight.statistics import correlation, slope_per_decade, window_excess, without_line

YEARS = {str(year): (f"{year}-01", f"{year}-12") for year in range(2019, 2026)}
WINDOWS = {"2019-2021": ("2019-01", "2021-12"), "2019-2020": ("2019-01", "2020-12"), **YEARS}
SHARE_60 = 0.866  # share of the globe between 60 S and 60 N


def ocean_contribution(index):
    """The ocean's contribution to absorbed sunlight by month, globe."""
    return budget_months().ocean.reindex(index)


def ceres():
    """Three layers of cloud in the CERES flux by cloud type, the satellites joined over their shared months."""
    data = np.load(WORK / "ceres_cloud_layers.npz")
    windows = {"2019-2021": WINDOWS["2019-2021"], "2019 to July 2024": ("2019-01", "2024-07")}
    result = {}
    for layer in ("low", "middle", "high"):
        parts = []
        for satellites in ("terra_aqua", "noaa20"):
            boxes = np.nan_to_num(data[f"{satellites}_boxes"][:, LAYERS[layer][0]]).astype(float)
            parts.append(pd.Series((boxes * AREA).sum((1, 2)) / AREA.sum(), data[f"{satellites}_months"]))
        series = terra_aqua_then_noaa20(*parts)["2002-07":]
        result[layer] = beyond_strength_on_ocean(series, ocean_contribution(series.index), windows)
    store("clouds/ceres_layers_globe", result)


def misr():
    """Three layers of MISR, 60 S-60 N: cover, cover weighted by optical depth, and its worth in sunlight."""
    table = pd.read_csv(RESULTS / "clouds" / "misr_months.csv", index_col=0)["2002-07":]
    ocean = ocean_contribution(table.index)
    windows = {
        "2019-2021": WINDOWS["2019-2021"],
        "2019 to August 2022": ("2019-01", "2022-08"),
        **{year: YEARS[year] for year in ("2019", "2020", "2021")},
    }
    result = {
        kind: {
            layer: beyond_strength_on_ocean(table[f"{layer} | {column} | 60S-60N"], ocean, windows)
            for layer in MISR_LAYERS
        }
        for kind, column in (("cover", "cover"), ("weighted_cover", "weighted"))
    }

    # W m-2 of reflected light for one per cent of the weighted cover, from the common swings of 2003-2018.
    def swings(series):
        series = departures(series["2002-07":"2018-12"])["2003":"2018-12"]
        return without_line(series.rolling(3).mean().dropna())

    effect = belt_of_ceres("toa_sw_all_mon", 60) - belt_of_ceres("toa_sw_clr_c_mon", 60)
    x, y = swings(table["all | weighted | 60S-60N"]), swings(effect)
    watts = float((x * y).sum() / (x**2).sum())
    factor = watts * SHARE_60
    result["watts"] = {
        "per_unit": watts,
        "correlation": correlation(x, y),
        "globe": {
            layer: {
                window: [-factor * value, factor * half_width]
                for window, (value, half_width) in entry["line"].items()
            }
            for layer, entry in result["weighted_cover"].items()
        },
    }
    store("clouds/misr_60S_60N", result)


def airs_month(path):
    """Month and the cover in per cent, by day and night, of three layers and of all clouds, for the globe."""
    latitude = np.arange(-89.5, 90)
    weights = np.cos(np.deg2rad(latitude))
    values = {}
    with xr.open_dataset(path) as data:
        data = data.squeeze()
        for time, letter in (("day", "A"), ("night", "D")):
            layers = data[f"CoarseCloudFrc_{letter}"].values.astype("f8")
            for name, field in zip(("low", "middle", "high"), layers):
                values[f"{name}, {time}"] = field
            values[f"all, {time}"] = data[f"CloudFrc_{letter}"].values.astype("f8")
    row = {}
    for name, field in values.items():
        field = np.where(np.isfinite(field), field, np.nanmean(field, -1, keepdims=True))
        zonal = np.nanmean(field, -1)
        known = np.isfinite(zonal)
        row[name] = 100 * float(zonal[known] @ weights[known] / weights[known].sum())
    return f"{path.stem[-6:-2]}-{path.stem[-2:]}", row


def airs():
    """Cloud cover in three layers of AIRS."""
    files = sorted((REDUCED / "airs_clouds").glob("*.nc"))
    table = pd.DataFrame(dict(in_parallel(airs_month, files, chunksize=6))).T.sort_index()
    windows = {
        "2019-2021": WINDOWS["2019-2021"],
        "2022-2025": ("2022-01", "2025-12"),
        "2019-2025": ("2019-01", "2025-12"),
    }
    result = {}
    for layer in ("low", "middle", "high", "all"):
        series = (table[f"{layer}, day"] + table[f"{layer}, night"]) / 2
        result[layer] = beyond_strength_on_ocean(series, ocean_contribution(series.index), windows)
        result[layer]["mean"] = float(series.mean())
    store("clouds/airs", result)


def modis_cover(path):
    """Cloud cover by day on cells of 1 degree, per cent."""
    return cells_60(xr.open_dataset(path), "Cloud_Fraction_Day_Mean_Mean") * 100


def cover():
    """Total cloud cover above its line, 60 S-60 N, weighted by the arriving sunlight: two MODIS instruments
    and CERES EBAF.
    """
    record = xr.open_dataset(CERES)
    months = np.array(months_of(record))
    inside = slice(30, 150)
    usual = record.solar_mon.sel(time=slice("2003-01", "2018-12")).groupby("time.month").mean()
    sunlight = usual.values[:, inside]
    fields = {}
    for satellite, folder, last in (("Aqua", "myd08_m3", "2021-12"), ("Terra", "mod08_m3", "2020-12")):
        files = sorted((REDUCED / folder).glob("*.nc"))  # to the last month at a steady pass time
        stamps = np.array([f"{path.stem[-6:-2]}-{path.stem[-2:]}" for path in files])
        chosen = (stamps >= "2002-07") & (stamps <= last)
        files = [path for path, use in zip(files, chosen) if use]
        fields[satellite] = (stamps[chosen], np.stack(in_parallel(modis_cover, files, chunksize=8)))
    chosen = (months >= "2002-07") & (months <= "2022-03")
    clouds = record.cldarea_total_daynight_mon.values[chosen][:, inside].astype(float)
    fields["CERES EBAF"] = (months[chosen], clouds)
    area = np.cos(np.deg2rad(np.arange(-59.5, 60)))[:, None]
    result = {}
    for name, (stamps, values) in fields.items():
        change = departures_of_fields(values, stamps)
        weights = area * sunlight[[int(month[5:]) - 1 for month in stamps]] * np.isfinite(change)
        series = pd.Series((np.nan_to_num(change) * weights).sum((1, 2)) / weights.sum((1, 2)), stamps)
        windows = {window: period for window, period in WINDOWS.items() if period[1] <= stamps[-1]}
        result[name] = {window: list(value[:2]) for window, value in window_excess(series, windows).items()}
        result[name]["per_decade"] = 12 * slope_per_decade(series[BASE[0] : BASE[1]])
    store("clouds/cover", result)


STAGES = {"ceres": ceres, "misr": misr, "airs": airs, "cover": cover}

if __name__ == "__main__":
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
