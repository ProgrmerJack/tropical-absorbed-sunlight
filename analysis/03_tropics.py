"""Since 2019 the tropics absorb more sunlight than their ocean and changed emissions explain.

The relation of script 02 is learned once more for the sunlight absorbed between 30 S and 30 N, and for that absorbed
beyond, both as parts of the global mean. Three sets of models that were run over the observed ocean are subtracted as
well (main text "A surplus in the tropics since 2019"; Methods "Tropics" and "Constant surplus or stronger response";
Supplementary Notes 9 and 10).

Reads   data/extract/amip_piforcing/maps, data/extract/ace_ocean/monthly_boxes_*.npz, data/raw/nsidc_index,
        data/raw/igcc2025, data/extract/amip_longer, data/extract/amip_maps_1deg/boxes_5deg.npz, data/extract/cmip7_toa, CERES EBAF,
        results/ocean_and_budget/{budget.json,months.csv}
Writes  results/tropics/surplus.json, months.csv, surplus_or_stronger_response.json
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sunlight.emissions import emissions_part
from sunlight.grids import BELTS, ROW_SHARE
from sunlight.models import model_belt, new_model_files, new_models_belt, teachers_belt
from sunlight.months import BASE, decades_from_base, departures, mean_of, yearly
from sunlight.ocean import observed_predictors, predictors
from sunlight.paths import NEW_MODELS, REDUCED, RESULTS, read_json, write_json
from sunlight.relation import fit, in_place_of_planet, learn, predict, root_mean_square
from sunlight.satellites import absorbed_belt, absorbed_boxes, belt_share_of_reflected, under_constant_sun
from sunlight.statistics import Z90, correlation, describe_years, excess

FOLDER = "tropics"
YEARS = {str(year): (f"{year}-01", f"{year}-12") for year in range(2019, 2026)}
WINDOWS = {
    "2019-2021": ("2019-01", "2021-12"),
    "2022-2025": ("2022-01", "2025-12"),
    "2019-2025": ("2019-01", "2025-12"),
    "2019-2022": ("2019-01", "2022-12"),
    "2023-2025": ("2023-01", "2025-12"),
    **YEARS,
}
EMISSIONS_HALF_WIDTH = {"tropics": 0.12, "beyond_30": 0.14}  # W m-2 per decade

# Models run directly over the observed ocean: last month and the windows that they reach.
DIRECT_RUNS = {
    "ECMWF IFS": (
        "ifs",
        "2023-12",
        ["2019-2021", "2022-2023", "2019-2023", "2019", "2020", "2021", "2022", "2023"],
    ),
    "E3SM 3.0": ("e3sm3", "2022-12", ["2019-2021", "2019-2022", "2019", "2020", "2021", "2022"]),
}
MORE_WINDOWS = {"2022-2023": ("2022-01", "2023-12"), "2019-2023": ("2019-01", "2023-12")}


def globally_measured_emissions(months):
    """Contribution of the emissions to the globe by month, zero in the mean of 2003-2018 (calendar means are not taken off)."""
    part = emissions_part(months, calendar=False)
    return part - part[BASE[0] : BASE[1]].mean()


def shares_of_the_emissions():
    """Part of the emissions' effect that falls into the tropics and beyond 30 degrees.

    The new models know ocean and emissions, the relation knows the ocean only. The difference of the two in 2003-2018 is
    set, belt by belt, against the course of the emissions' part of the globe.
    """
    penalty = read_json("ocean_and_budget", "budget")["penalty"]
    stored = np.load(REDUCED / "amip_maps_1deg" / "boxes_5deg.npz")
    months = stored["months"].astype(str)
    arriving = {}
    for model, experiment, _ in new_model_files():
        sun = xr.open_dataset(NEW_MODELS / experiment / f"{model}__rsdt.nc")
        arriving[model] = pd.Series(sun.rsdt_global.values, sun.month.values.astype(str))
    course = globally_measured_emissions(months)[BASE[0] : BASE[1]]

    effect = {}
    for name, rows in BELTS.items():
        teachers = teachers_belt(rows).mean(axis=1)
        coefficients = fit(predictors()[:"2014-12"], teachers, [penalty])[penalty]
        ocean = departures(predict(observed_predictors(), coefficients)[list(months)])
        slopes = []
        for model, reflected in zip(stored["models"].astype(str), stored["reflected"]):
            part = pd.Series(reflected.astype(float).mean(2)[:, rows] @ ROW_SHARE[rows], months)
            beyond_ocean = departures(under_constant_sun(part, arriving[model])) - ocean
            slopes.append(course @ beyond_ocean[BASE[0] : BASE[1]] / (course @ course))
        effect[name] = float(np.mean(slopes))
    return {name: value / sum(effect.values()) for name, value in effect.items()}


def relation_for(name, rows, planet, emissions_share):
    """Budget of one belt with the relation learned for it: monthly table, and the rest by window with its half-width."""
    teachers = teachers_belt(rows)
    relation = learn(predictors()[:"2014-12"], teachers.mean(axis=1))
    ocean = departures(predict(observed_predictors(), relation.coefficients)[:"2025-12"])
    globe = pd.read_csv(RESULTS / "ocean_and_budget" / "months.csv", index_col=0).emissions
    rest = (planet - ocean - emissions_share * globe).dropna()[:"2025-12"]
    table = pd.DataFrame({"satellites": planet, "ocean": ocean, "rest": rest})

    strays = in_place_of_planet(teachers, relation.left_out, WINDOWS)
    windows = {}
    for window, period in WINDOWS.items():
        emissions_error = EMISSIONS_HALF_WIDTH[name] * decades_from_base(period)
        value = mean_of(rest, period)
        windows[window] = {
            "rest": value,
            "half_width": float(np.hypot(Z90 * root_mean_square(strays[window]), emissions_error)),
            "share_of_teachers_as_far": float((strays[window] >= value).mean()),
            "ocean": mean_of(ocean, period),
        }
    return table, {
        "correlation_left_out_years": correlation(yearly(teachers.mean(axis=1)), yearly(relation.left_out)),
        "share_of_emissions": emissions_share,
        "scatter_2003_2018": float(yearly(rest)["2003":"2018"].std()),
        "windows": windows,
    }


def direct_runs(planet):
    """What the satellites show beyond models that were run over the observed ocean, subtracted without fit."""
    windows = WINDOWS | MORE_WINDOWS
    result = {}
    for model, (files, last, names) in DIRECT_RUNS.items():
        chosen = {name: windows[name] for name in names}
        result[model] = {
            belt: excess((planet[belt] - model_belt(files, rows)).dropna()["2003-01":last], chosen)
            for belt, rows in BELTS.items()
        }
    chosen = {name: WINDOWS[name] for name in ("2019-2021", "2019", "2020", "2021")}
    inside = {
        "tropics": lambda latitude: np.abs(latitude) < 30,
        "beyond_30": lambda latitude: np.abs(latitude) > 30,
    }
    result["new models"] = {}
    for belt in BELTS:
        models = pd.DataFrame(new_models_belt(inside[belt]))
        difference = (planet[belt] - models.mean(axis=1)).dropna()["2003-01":"2021-12"]
        result["new models"][belt] = excess(difference, chosen)
        result["new models"][belt]["single_models_2019_2021"] = {
            model: mean_of((planet[belt] - models[model]).dropna(), WINDOWS["2019-2021"]) for model in models
        }
    return result


def line_with_errors(x, y):
    """Slope and value at zero of y on x, each with its 90 % half-width from the scatter of the years."""
    n = len(x)
    student = {7: 2.015, 16: 1.761}[n]
    line = np.polyfit(x, y, 1)
    residual = y - np.polyval(line, x)
    variance = residual @ residual / (n - 2)
    spread = ((x - x.mean()) ** 2).sum()
    return {
        "slope": [float(line[0]), float(student * np.sqrt(variance / spread))],
        "where_ocean_adds_nothing": [
            float(line[1]),
            float(student * np.sqrt(variance * (1 / n + x.mean() ** 2 / spread))),
        ],
    }


def surplus_or_stronger_response(table):
    """Is the rest since 2019 a constant amount, or do clouds respond more strongly to the ocean than in the models?

    Yearly sunlight less the contribution of the emissions, against the ocean's contribution, 2003-2025.
    """
    result = {}
    for belt in BELTS:
        years = yearly(table[[f"{belt} satellites", f"{belt} ocean", f"{belt} rest"]]["2003-01":"2025-12"])
        ocean = years[f"{belt} ocean"].values
        observed = ocean + years[f"{belt} rest"].values
        since = np.array(years.index >= "2019")
        before_part, since_part = np.where(since, 0, ocean), np.where(since, ocean, 0)
        descriptions = {
            "one slope": [ocean],
            "one slope and a surplus since 2019": [ocean, since.astype(float)],
            "another slope since 2019": [before_part, since_part],
            "another slope and a surplus since 2019": [before_part, since_part, since.astype(float)],
        }
        errors = {name: describe_years(columns, observed) for name, columns in descriptions.items()}
        result[belt] = {
            "before": line_with_errors(ocean[~since], observed[~since]),
            "since_2019": line_with_errors(ocean[since], observed[since]),
            "error_of_left_out_years": {name: error for name, (error, _) in errors.items()},
            "surplus_with_one_slope": float(errors["one slope and a surplus since 2019"][1][1]),
            "years": years.round(3).to_dict(),
        }
    return result


def main():
    months, boxes = absorbed_boxes()
    planet = {belt: absorbed_belt(rows, months, boxes) for belt, rows in BELTS.items()}
    shares = shares_of_the_emissions()
    result = {"relation": {}, "tropics_share_of_reflected_sunlight": belt_share_of_reflected()}
    tables = {}
    for belt, rows in BELTS.items():
        tables[belt], result["relation"][belt] = relation_for(belt, rows, planet[belt], shares[belt])
        for window in ("2019-2021", "2022-2025", "2019-2025"):
            part = result["relation"][belt]["windows"][window]
            print(
                f"  {belt:10s} {window}: rest {part['rest']:+.2f} ± {part['half_width']:.2f} W m-2 of the globe"
            )
    result["over_observed_ocean"] = direct_runs(planet)
    for model, belts in result["over_observed_ocean"].items():
        window = list(belts["tropics"]["line"])[0 if model != "ECMWF IFS" else 2]
        print(
            f"  tropics less {model}, {window}: {{:+.2f}} ± {{:.2f}}".format(
                *belts["tropics"]["line"][window]
            )
        )
    write_json(FOLDER, "surplus", result)

    table = pd.concat(tables, axis=1)
    table.columns = [" ".join(names) for names in table.columns]
    table = table.round(4)
    table.to_csv(RESULTS / FOLDER / "months.csv")
    response = surplus_or_stronger_response(table)
    write_json(FOLDER, "surplus_or_stronger_response", response)
    print(
        "  tropics, planet on the ocean's contribution: slope 2003-2018 {:.2f} ± {:.2f}".format(
            *response["tropics"]["before"]["slope"]
        )
    )


if __name__ == "__main__":
    main()
