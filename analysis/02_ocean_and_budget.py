"""What the observed ocean and changed emissions explain of the sunlight that the globe absorbs, and what is left.

A relation between the pattern of the sea temperature, the area of the sea ice and the absorbed sunlight is learned from
eight climate models that were run over the ocean of 1870-2014 with fixed emissions (the teachers). It is applied to the
observed ocean of 2000-2025. The part of the changed emissions is added. The difference from the satellites is the rest
(main text "The ocean's contribution" and "A surplus in the tropics since 2019"; Methods "Relation between ocean and
absorbed sunlight", "Contribution of the emissions" and "Errors from models in the place of the planet"; Supplementary
Notes 5 and 6).

Reads   data/extract/amip_piforcing/series.json, data/extract/ace_ocean/monthly_boxes_*.npz, data/raw/nsidc_index,
        data/raw/igcc2025, data/raw/ceres_ebaf_ed4.2.1, data/extract/cmip7_toa
Writes  results/ocean_and_budget/budget.json, months.csv
Runs for about two minutes on one core.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sunlight.emissions import HALF_WIDTH as EMISSIONS_HALF_WIDTH
from sunlight.emissions import emissions_part, scale_of_assessed_forcing, volcanic_forcing
from sunlight.models import new_models_global, teachers_global
from sunlight.months import BASE, decades_from_base, departures, mean_of, shifted, yearly
from sunlight.ocean import basin, observed_predictors, predictors
from sunlight.paths import RESULTS, write_json
from sunlight.relation import (
    fit,
    in_place_of_planet,
    learn,
    positions,
    predict,
    root_mean_square,
)
from sunlight.satellites import absorbed_global
from sunlight.statistics import Z90, common_swings, correlation, slope_per_decade, without_line

FOLDER = "ocean_and_budget"
YEARS = [str(year) for year in range(2019, 2026)]
WINDOWS = {
    **{year: (f"{year}-01", f"{year}-12") for year in YEARS},
    "2019-2021": ("2019-01", "2021-12"),
    "2022-2025": ("2022-01", "2025-12"),
    "2023-2025": ("2023-01", "2025-12"),
    "2019-2025": ("2019-01", "2025-12"),
    "2019-09 to 2020-05": ("2019-09", "2020-05"),
}
MAIN_WINDOWS = {name: WINDOWS[name] for name in ("2019-2021", "2022-2025", "2019-2025")}

NEW_INSTRUMENT_FROM = "2023-01"  # from here on CERES on NOAA-20 may read too little reflected sunlight
UPPER_ERROR = (
    0.28  # W m-2, by which it reads less than a camera on the same satellite (an unlikely large error)
)


def left_out_years(teachers, left_out):
    """How well years are described that the relation has not seen (all teachers averaged)."""
    difference = yearly(teachers) - yearly(left_out)
    return {
        "correlation": correlation(yearly(teachers), yearly(left_out)),
        "error": float(difference.std()),
        "error_to_1981": float(difference[:"1981"].std()),
        "error_after": float(difference["1982":].std()),
    }


def learned_until(last_month, planet, new_models):
    """Test in time: the relation learned to LAST_MONTH only, against the satellites and the new models of 2003-2018."""
    period = ("1870-01", last_month)
    teachers = teachers_global(period).mean(axis=1)
    relation = learn(predictors(period=period)[:last_month], teachers)
    ocean = predict(observed_predictors(period=period)["2000-03":], relation.coefficients)
    satellites, models = common_swings(ocean, planet), common_swings(ocean, new_models)
    return {
        "correlation_satellites": satellites["correlation"],
        "correlation_new_models": models["correlation"],
        "strength_satellites": satellites["slope"],
        "strength_new_models": models["slope"],
        "trend": satellites["trend"][0],
        "ocean_2022_2025": mean_of(departures(ocean), WINDOWS["2022-2025"]),
    }


def errors_looking_forward(teachers, inputs, penalty, windows):
    """Rest of every teacher in the place of the planet when the relation is learned on earlier years only.

    For the last year Y of learning, 1935 to 2003, base and windows are shifted as 2014 is to Y.
    Returns {window: array (years Y, teachers)}.
    """
    mean = teachers.mean(axis=1)
    rests = {name: [] for name in windows}
    for last_year in range(1935, 2004):
        seen = inputs.index[inputs.index <= f"{last_year}-12"]
        coefficients = fit(inputs.loc[seen], mean[seen], [penalty])[penalty]
        predicted = predict(inputs, coefficients)
        back = 2014 - last_year
        base = shifted(BASE[0], -back), shifted(BASE[1], -back)
        for name, (first, last) in windows.items():
            first, last = shifted(first, -back), shifted(last, -back)
            rests[name].append(
                [
                    float(departures((teachers[model] - predicted)[base[0] : last], base)[first:last].mean())
                    for model in teachers
                ]
            )
    return {name: np.array(values) for name, values in rests.items()}


def half_widths(on_left_out_years, looking_forward):
    """90 % half-width of the rest: error of the relation, the larger of two estimates, and of the emissions.

    The first estimate uses all positions of the planet's years between 1870 and 2014; the second the 23 latest ones,
    with the relation learned on earlier years only. Both are root mean squares over the teachers.
    """
    result = {}
    for name, window in WINDOWS.items():
        by_teacher = np.mean(np.square(on_left_out_years[name]), axis=1)
        blocks = float(np.sqrt(by_teacher.mean()))
        forward = root_mean_square(looking_forward[name][46:])
        emissions = EMISSIONS_HALF_WIDTH * decades_from_base(window)
        total = float(np.hypot(Z90 * max(blocks, forward), emissions))
        result[name] = {"half_width": total, "error_left_out_years": blocks, "error_looking_forward": forward}
    return result


def budget_by_window(table, errors):
    """Satellites = ocean + emissions + rest, for every window."""
    volcanoes = volcanic_forcing(table.index)
    result = {}
    for name, (first, last) in WINDOWS.items():
        mean = table[first:last].mean()
        affected = float((table[first:last].index >= NEW_INSTRUMENT_FROM).mean())
        explained = mean.ocean + mean.emissions
        result[name] = {
            "satellites": mean.satellites,
            "ocean": mean.ocean,
            "emissions": mean.emissions,
            "rest": mean.rest,
            **errors[name],
            "explained_share": explained / mean.satellites,
            "rest_without_instrument_error": mean.rest - UPPER_ERROR * affected,
            "explained_share_without_instrument_error": explained
            / (mean.satellites - UPPER_ERROR * affected),
            "volcanoes_assessed_not_counted": mean_of(volcanoes, (first, last)),
        }
    return result


def teachers_as_planet(windows, on_left_out_years, looking_forward):
    """How often a teacher in the place of the planet strays as far as the planet does."""
    random = np.random.default_rng(1)
    result = {}
    for name, window in MAIN_WINDOWS.items():
        strays, forward = on_left_out_years[name], looking_forward[name]
        rests = windows[name]["rest"], windows[name]["rest_without_instrument_error"]
        emissions = EMISSIONS_HALF_WIDTH * decades_from_base(window) / Z90
        drawn = random.choice(np.ravel(forward), 200000) + random.normal(0, emissions, 200000)
        result[name] = {
            "cases": strays.size,
            "largest": float(strays.max()),
            "smallest": float(strays.min()),
            "share_as_far": [float((strays >= rest).mean()) for rest in rests],
            "cases_looking_forward": forward.size,
            "largest_looking_forward": float(forward.max()),
            "share_as_far_looking_forward": [float((forward >= rest).mean()) for rest in rests],
            "chance_with_emissions": [float((drawn >= rest).mean()) for rest in rests],
        }
    return result


def yearly_course(table, new_models):
    """Yearly values of the budget and how the explained part follows the satellites in 2003-2018."""
    years = table.groupby(table.index.str[:4]).mean().loc["2001":"2025"]
    before = years.loc["2003":"2018"]
    explained = before.satellites - before.rest
    model_years = yearly(new_models)
    ocean_years = yearly(table.ocean)
    return years.to_dict(), {
        "correlation_2003_2018": correlation(before.satellites, explained),
        "correlation_without_trends": correlation(without_line(before.satellites), without_line(explained)),
        "scatter_of_rest": float(before.rest.std()),
        "trend_of_rest": slope_per_decade(before.rest),
        "trends": {
            part: {"2003-2018": slope_per_decade(before[part]), "2001-2025": slope_per_decade(years[part])}
            for part in ("satellites", "ocean", "emissions")
        },
        "trend_new_models_minus_ocean": slope_per_decade(
            (model_years - ocean_years.loc[:"2021"]).loc["2003":"2018"]
        ),
    }


def rests_of_variants(table):
    """The rest with other records of the sea, other years learned, larger boxes, and with every teacher alone."""
    choices = {
        "ERSSTv5": {"record": "ersst"},
        "COBE-SST 2": {"record": "cobe2"},
        "learned on 1950-2014": {"period": ("1950-01", "2014-12")},
        "boxes of 20 degrees": {"size": 20},
        **{model: {"teacher": model} for model in teachers_global()},
    }
    result = {}
    for name, choice in choices.items():
        options = {key: choice[key] for key in ("period", "size") if key in choice}
        period = choice.get("period", ("1870-01", "2014-12"))
        teachers = teachers_global(period)
        target = teachers[choice["teacher"]] if "teacher" in choice else teachers.mean(axis=1)
        relation = learn(predictors(**options)[period[0] : "2014-12"], target)
        ocean = predict(observed_predictors(choice.get("record", "oisst"), **options), relation.coefficients)
        ocean = departures(ocean[:"2025-12"])
        rest = table.satellites - ocean.reindex(table.index) - table.emissions
        result[name] = {window: mean_of(rest, period) for window, period in MAIN_WINDOWS.items()}
        print(
            f"  rest with {name:22s}", ", ".join(f"{w} {v:+.2f}" for w, v in result[name].items()), flush=True
        )
    return result


def parts_of_the_oceans(coefficients, teachers, inputs, observed):
    """Contribution of every ocean and of the sea ice, by all teachers together and by each one alone."""

    def by_basin(slopes, window):
        parts = observed * slopes[observed.columns]
        means = parts.apply(lambda column: mean_of(departures(column["2003-01":"2025-12"]), window))
        return means.groupby(means.index.map(basin)).sum()

    alone = {model: learn(inputs, teachers[model]).coefficients for model in teachers}
    result = {}
    for name in ("2019-2021", "2022-2025"):
        result[name] = {
            "all_teachers": by_basin(coefficients, WINDOWS[name]).to_dict(),
            "by_teacher": {
                model: by_basin(slopes, WINDOWS[name]).to_dict() for model, slopes in alone.items()
            },
        }
    return result


def ocean_since_1870(coefficients, inputs, observed):
    """The ocean's contribution by year since 1870, against the mean of 2003-2014."""
    given, now = predict(inputs, coefficients), predict(observed, coefficients)[:"2025-12"]
    joining = ("2003-01", "2014-12")
    return yearly(
        pd.concat([given[:"1999-12"] - mean_of(given, joining), now - mean_of(now, joining)])
    ).to_dict()


def main():
    teachers = teachers_global()
    inputs = predictors()[:"2014-12"]
    observed = observed_predictors()
    planet = absorbed_global()[:"2025-12"]
    new_models = new_models_global()
    new_models_mean = sum(new_models.values()) / len(new_models)

    relation = learn(inputs, teachers.mean(axis=1))
    ocean = departures(predict(observed, relation.coefficients)[:"2025-12"])
    table = pd.DataFrame({"satellites": planet, "ocean": ocean.reindex(planet.index)})
    table["emissions"] = emissions_part(planet.index)
    table["rest"] = table.satellites - table.ocean - table.emissions
    (RESULTS / FOLDER).mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(RESULTS / FOLDER / "months.csv")

    on_left_out_years = in_place_of_planet(teachers, relation.left_out, WINDOWS)
    looking_forward = errors_looking_forward(teachers, inputs, relation.penalty, WINDOWS)
    windows = budget_by_window(table, half_widths(on_left_out_years, looking_forward))
    for name, part in windows.items():
        print(
            f"  {name:19s} satellites {part['satellites']:+.2f} = ocean {part['ocean']:+.2f}, "
            f"emissions {part['emissions']:+.2f}, rest {part['rest']:+.2f} ± {part['half_width']:.2f}",
            flush=True,
        )

    years, course = yearly_course(table, new_models_mean)
    result = {
        "penalty": relation.penalty,
        "positions_of_the_planet": len(positions()),
        "left_out_years": left_out_years(teachers.mean(axis=1), relation.left_out),
        "learned_until": {
            last[:4]: learned_until(last, planet, new_models_mean)
            for last in ("1979-12", "1999-12", "2014-12")
        },
        "correlation_new_models_satellites": common_swings(new_models_mean, planet)["correlation"],
        "windows": windows,
        "years": years,
        "course_of_the_years": course,
        "teachers_in_place_of_planet": teachers_as_planet(windows, on_left_out_years, looking_forward),
        "scale_of_assessed_aerosol_forcing": scale_of_assessed_forcing(),
        "variants": rests_of_variants(table),
        "oceans": parts_of_the_oceans(relation.coefficients, teachers, inputs, observed),
        "ocean_since_1870": ocean_since_1870(relation.coefficients, inputs, observed),
    }
    write_json(FOLDER, "budget", result)


if __name__ == "__main__":
    main()
