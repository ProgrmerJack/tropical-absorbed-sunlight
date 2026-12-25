"""The surplus of the tropics in single instruments, and in reanalyses, which do not use CERES.

  instruments   CERES on Terra and CERES on Aqua, each by itself, in 2019-2021
  reanalyses    sunlight absorbed between 30 S and 30 N and beyond in seven systems of five families, against the ten runs
                of the ECMWF model that is given only the observed ocean
  step          a step in 2019, or in any other year, beside a straight line through 2003-2023
Main text "A surplus in the tropics since 2019"; Fig. 2b, c; Methods "Reanalyses"; Supplementary Note 14.

Reads   data/extract/{ssf1deg_terra,ssf1deg_aqua,ssf1deg_aqua_sw,m2_rad,jra3q_rad,ufs_replay,amip_longer,cmip7_toa},
        data/extract/{era5_recent.nc,merra2_gmi.nc}, data/raw/{era5_toa_sw_gdex,ncep_r2,jra55_uswrf}, CERES EBAF,
        results/tropics/months.csv
Writes  results/instruments_and_reanalyses/single_instruments.json, reanalyses.json, reanalyses_months.csv,
        step_in_2019.json
Usage   python analysis/04_instruments_and_reanalyses.py [instruments] [reanalyses] [step]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sunlight.budget import tropics_months
from sunlight.grids import BELTS, ROW_SHARE, belt_part
from sunlight.models import model_belt, runs_on_boxes
from sunlight.months import BASE, departures, twelve_month_means
from sunlight.parallel import in_parallel
from sunlight.paths import REDUCED, RESULTS, write_json
from sunlight.reanalyses import FAMILIES, gfdl_with_and_without_winds, reanalysis_belts
from sunlight.satellites import absorbed_boxes, belt_parts_of_ceres, under_constant_sun
from sunlight.statistics import correlation, excess, with_step, without_line, years_above_line

FOLDER = "instruments_and_reanalyses"
WINDOWS = {
    "2019-2021": ("2019-01", "2021-12"),
    "2022-2023": ("2022-01", "2023-12"),
    "2019-2023": ("2019-01", "2023-12"),
    **{str(year): (f"{year}-01", f"{year}-12") for year in range(2019, 2024)},
}

# --- single instruments -------------------------------------------------------------------------------------------------

BOTH_SATELLITES = ("2003-07", "2018-12")  # base period: both instruments fly from July 2003 on


def tropics_of_one_instrument(path):
    """Month, and means of reflected and arriving sunlight between 30 S and 30 N, from one file of SSF1deg."""
    with xr.open_dataset(path) as data:
        data = data.squeeze()
        fields = [data[name].values.astype("f8") for name in ("all_toa_sw_reg", "toa_sw_insol_reg")]
    middle = fields[0].shape[0] // 2
    weights = np.cos(np.deg2rad(np.arange(-29.5, 30)))
    means = [
        float(np.nanmean(field[middle - 30 : middle + 30], 1) @ weights / weights.sum()) for field in fields
    ]
    stamp = path.stem[-6:]
    return f"{stamp[:4]}-{stamp[4:]}", *means


def instruments():
    """The surplus of 2019-2021 in each instrument by itself, without merging and without geostationary data."""
    windows = {name: WINDOWS[name] for name in ("2019-2021", "2019", "2020", "2021")}
    tropics = BELTS["tropics"]
    table = tropics_months()
    explained = {
        "relation": table["tropics satellites"] - table["tropics rest"],
        "ECMWF runs": model_belt("ifs", tropics),
    }
    months, boxes = absorbed_boxes()
    series = {"merged record": pd.Series(belt_part(boxes, tropics), months)}
    for name, folders in (("Terra", ["ssf1deg_terra"]), ("Aqua", ["ssf1deg_aqua", "ssf1deg_aqua_sw"])):
        files = [path for folder in folders for path in sorted((REDUCED / folder).glob("*.nc"))]
        rows = pd.DataFrame(in_parallel(tropics_of_one_instrument, files, chunksize=8))
        rows = rows.drop_duplicates(0).set_index(0).sort_index()["2003-07":"2021-12"]
        share_of_the_globe = float(ROW_SHARE[tropics].sum())
        series[name] = share_of_the_globe * under_constant_sun(rows[1], rows[2], BOTH_SATELLITES)
    result = {}
    for name, absorbed in series.items():
        absorbed = departures(absorbed["2003-07":"2021-12"], BOTH_SATELLITES)
        for source, model in explained.items():
            rest = (absorbed - departures(model.reindex(absorbed.index), BOTH_SATELLITES)).dropna()
            result[f"{name}, {source}"] = excess(rest, windows, BOTH_SATELLITES)
    write_json(FOLDER, "single_instruments", result)
    for name in ("Terra", "Aqua"):
        value = result[f"{name}, relation"]["line"]["2019-2021"]
        print(f"  CERES on {name} alone, 2019-2021: {value[0]:+.2f} ± {value[1]:.2f} W m-2 of the globe")


# --- reanalyses ---------------------------------------------------------------------------------------------------------


def swings(series):
    return without_line(twelve_month_means(series).values)


def beyond(difference, like=None, planet=None):
    """Excess of a difference in the windows, its trend, and how a run follows the planet in 2003-2018."""
    difference = difference.dropna()["2003-01":"2023-12"]
    last = difference.index[-1]
    result = excess(difference, {name: period for name, period in WINDOWS.items() if period[1] <= last})
    before = difference[: BASE[1]].values
    result["trend_2003_2018_per_decade"] = float(120 * np.polyfit(np.arange(len(before)), before, 1)[0])
    if like is not None:
        both = pd.concat([planet, like], axis=1).dropna()[BASE[0] : BASE[1]]
        result["correlation_with_satellites"] = correlation(swings(both.iloc[:, 0]), swings(both.iloc[:, 1]))
    return result


def absorbed_by_systems():
    """Absorbed sunlight of every system by belt under a constant sun, departures from 2003-2018."""
    columns = {}
    for system, table in reanalysis_belts().items():
        for belt in BELTS:
            arriving = table.get(f"{belt} arriving")
            if arriving is None:  # two systems store no arriving sunlight
                arriving = belt_parts_of_ceres(belt)[1].reindex(table.index)
            absorbed = under_constant_sun(table[f"{belt} reflected"], arriving).dropna()
            columns[f"{belt}, {system}"] = departures(absorbed["2003-01":])
    return pd.DataFrame(columns)


def families_of(table, belt):
    """Mean of the systems of every family."""
    groups = {}
    for system, family in FAMILIES.items():
        groups.setdefault(family, []).append(table[f"{belt}, {system}"])
    return pd.DataFrame({family: pd.concat(series, axis=1).mean(axis=1) for family, series in groups.items()})


def reanalyses():
    table = absorbed_by_systems()
    result = {}
    winds = gfdl_with_and_without_winds()
    for belt, rows in BELTS.items():
        reflected, arriving = belt_parts_of_ceres(belt)
        planet = departures(under_constant_sun(reflected, arriving))
        ocean_only = model_belt("ifs", rows)
        families = families_of(table, belt)[:"2023-12"]
        mean = families.mean(axis=1)
        entry = {
            "satellites less ECMWF model": beyond(planet - ocean_only, ocean_only, planet),
            "five families less ECMWF model": beyond(mean - ocean_only),
            "satellites less five families": beyond(planet - mean, mean, planet),
            "families less ECMWF model": {
                family: beyond(families[family] - ocean_only) for family in families
            },
            "systems less ECMWF model": {},
            "satellites less systems": {},
        }
        for system in FAMILIES:
            series = table[f"{belt}, {system}"]
            entry["systems less ECMWF model"][system] = beyond(series - ocean_only)
            entry["satellites less systems"][system] = beyond(planet - series, series, planet)
        pair = [
            departures(
                under_constant_sun(run[f"{belt} reflected"], arriving.reindex(run.index)).dropna()["2003-01":]
            )
            for run in (winds["observed winds"], winds["ocean only"])
        ]
        entry["GFDL-CM4, observed winds less ocean only"] = beyond(pair[0] - pair[1])
        result[belt] = entry
        for name in ("satellites less ECMWF model", "five families less ECMWF model"):
            value = entry[name]["line"]["2019-2023"]
            print(f"  {belt:10s} {name:32s} 2019-2023: {value[0]:+.2f} ± {value[1]:.2f} W m-2 of the globe")
    table.round(4).to_csv(RESULTS / FOLDER / "reanalyses_months.csv")
    write_json(FOLDER, "reanalyses", result)


# --- step ---------------------------------------------------------------------------------------------------------------


def step():
    """Satellites and reanalyses less the ECMWF model, and single runs of that model less the others."""
    table = pd.read_csv(RESULTS / FOLDER / "reanalyses_months.csv", index_col=0)
    months, runs = runs_on_boxes("ifs")
    result = {}
    for belt, rows in BELTS.items():
        single = [pd.Series(belt_part(run, rows), months) for run in runs]
        ocean_only = sum(single) / len(single)
        planet = under_constant_sun(*belt_parts_of_ceres(belt))
        families = families_of(table, belt)
        differences = {
            "satellites": planet - ocean_only,
            "five families": families.mean(axis=1) - ocean_only,
            **{f"family {family}": families[family] - ocean_only for family in families},
            **{f"system {system}": table[f"{belt}, {system}"] - ocean_only for system in FAMILIES},
        }
        entry = {
            name: {
                **with_step(difference),
                "years_above_line": years_above_line(difference.dropna()["2003-01":"2023-12"]),
            }
            for name, difference in differences.items()
        }
        planet_years, family_years = (
            pd.Series(entry[name]["years_above_line"]) for name in ("satellites", "five families")
        )
        entry["correlation of the years, satellites and five families"] = {
            "2003-2023": correlation(planet_years, family_years),
            "2003-2018": correlation(planet_years[:"2018"], family_years[:"2018"]),
        }
        strays = [run - (sum(single) - run) / (len(single) - 1) for run in single]
        entry["single runs less the others"] = {
            "step_2019": [with_step(stray)["step_2019"][0] for stray in strays],
            "years_above_line": [years_above_line(stray["2003-01":"2023-12"]) for stray in strays],
        }
        result[belt] = entry
        value = entry["five families"]["step_2019"]
        print(
            f"  {belt:10s} five families less ECMWF model, step in 2019: {value[0]:+.2f} ± {value[1]:.2f} W m-2"
        )
    write_json(FOLDER, "step_in_2019", result)


STAGES = {"instruments": instruments, "reanalyses": reanalyses, "step": step}

if __name__ == "__main__":
    (RESULTS / FOLDER).mkdir(parents=True, exist_ok=True)
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
