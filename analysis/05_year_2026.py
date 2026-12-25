"""The surplus is no response to the ocean or to warming, checked on the year 2026 before its data were read.

The relation, the contribution of the emissions and the surplus are fixed with data to the end of 2025. The sea temperature and
the sea ice of 2026 then give the sunlight that should be absorbed (main text "No sign of a stronger response in the
tropics"; Methods "Calculation for 2026"; Supplementary Notes 10 and 11).

Steps, in this order
  predict   from the ocean to October 2026; reads no satellite data after 2025; stored in prediction.json
  read      the satellites to September 2026 against the stored prediction
  compare   is the surplus a constant amount, a stronger response to the ocean, or a response to global temperature?
            other records of the sea, single teachers

The predictions of the paper were stored before the satellite data of the months were read for this purpose:
January to July on 25 December 2026 at 11:07, August to October at 11:17, and the single months and other windows at
16:41 (UTC+5). The values of August and September were read at 16:45. Running `predict` again gives the same numbers.

Reads   as script 03, sea temperature and ice to October 2026, CERES EBAF-TOA to September 2026,
        data/raw/{hadcrut5,gistemp}, results/ocean_and_budget/months.csv, results/tropics/{surplus.json,months.csv}
Writes  results/year_2026/prediction.json, measured.json, constant_or_stronger_response.json,
        constant_or_stronger_response_to_july.json, response_to_temperature.json, variants.json
Usage   python analysis/05_year_2026.py [predict] [read] [compare]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sunlight.grids import BELTS
from sunlight.models import teachers_belt
from sunlight.months import decades_from_base, decimal_year, departures, mean_of, yearly
from sunlight.ocean import nino34, observed_predictors, predictors
from sunlight.paths import CERES_TOA, RESULTS, read_json, write_json
from sunlight.relation import in_place_of_planet, learn, predict, root_mean_square
from sunlight.satellites import absorbed_belt, absorbed_boxes
from sunlight.statistics import Z90, correlation, describe_years
from sunlight.temperature import global_temperature

FOLDER = "year_2026"
JANUARY_TO_JULY = "January to July 2026"
JANUARY_TO_SEPTEMBER = "January to September 2026"
AUGUST_AND_SEPTEMBER = "August and September 2026"
TWELVE_MONTHS = "August 2025 to July 2026"
WINDOWS = {
    JANUARY_TO_JULY: ("2026-01", "2026-07"),
    TWELVE_MONTHS: ("2025-08", "2026-07"),
    AUGUST_AND_SEPTEMBER: ("2026-08", "2026-09"),
    "August 2026": ("2026-08", "2026-08"),
    "September 2026": ("2026-09", "2026-09"),
    JANUARY_TO_SEPTEMBER: ("2026-01", "2026-09"),
    "October 2026": ("2026-10", "2026-10"),
    "August to October 2026": ("2026-08", "2026-10"),
}
SURPLUS_YEARS = ("2019-01", "2025-12")
LAST_MONTH_OF_THE_SEA = "2026-10"
EMISSIONS_HALF_WIDTH = {"tropics": 0.12, "beyond_30": 0.14, "globe": 0.20}  # W m-2 per decade


def stored_months(folder):
    return pd.read_csv(RESULTS / folder / "months.csv", index_col=0)


def emissions_to_october_2026():
    """Contribution of the emissions to the globe by month, carried on from mid-2025 with the pace of its last two years."""
    past = stored_months("ocean_and_budget").emissions
    mid_2023, mid_2025 = mean_of(past, ("2023-06", "2023-07")), mean_of(past, ("2025-06", "2025-07"))
    pace = (mid_2025 - mid_2023) / 2
    later = [f"{year}-{month:02d}" for year in (2025, 2026) for month in range(1, 13)]
    later = [month for month in later if "2025-06" < month <= LAST_MONTH_OF_THE_SEA]
    carried_on = pd.Series(mid_2025 + pace * (decimal_year(later) - 2025.5), later)
    return pd.concat([past[:"2025-06"], carried_on])


def learn_belts():
    """{belt: (teachers, relation)} as in script 03."""
    inputs = predictors()[:"2014-12"]
    result = {}
    for belt, rows in BELTS.items():
        teachers = teachers_belt(rows)
        result[belt] = teachers, learn(inputs, teachers.mean(axis=1))
    return result


def half_width(strays, belt, period):
    """90 % half-width of a prediction: error of the relation and of the emissions."""
    return float(
        np.hypot(Z90 * root_mean_square(strays), EMISSIONS_HALF_WIDTH[belt] * decades_from_base(period))
    )


# --- step 1 -------------------------------------------------------------------------------------------------------------


def predict_from_the_ocean():
    """Sunlight of 2026 from the ocean, the emissions and an unchanged surplus, without satellite data after 2025.

    The half-width comes from the teachers in the place of the planet, with a base of 16 years, in all 122 positions. That
    of the globe is worked out from the sum of the strays of the two belts.
    """
    observed = observed_predictors(last=LAST_MONTH_OF_THE_SEA)
    emissions = emissions_to_october_2026()
    surplus = read_json("tropics", "surplus")["relation"]
    result = {"nino34": nino34(), "months": {}}
    strays = {}
    for belt, (teachers, relation) in learn_belts().items():
        ocean = departures(predict(observed, relation.coefficients))
        by_emissions = surplus[belt]["share_of_emissions"] * emissions
        strays[belt] = in_place_of_planet(teachers, relation.left_out, WINDOWS, last_year=2026)
        result["months"][belt] = {
            "ocean": ocean["2025-01":].round(4).to_dict(),
            "emissions": by_emissions["2025-01":].round(4).to_dict(),
        }
        result[belt] = {
            name: {
                "ocean": mean_of(ocean, period),
                "emissions": mean_of(by_emissions, period),
                "surplus": surplus[belt]["windows"]["2019-2025"]["rest"],
                "half_width": half_width(strays[belt][name], belt, period),
            }
            for name, period in WINDOWS.items()
        }
    result["globe"] = {
        name: {
            **{
                part: sum(result[belt][name][part] for belt in BELTS)
                for part in ("ocean", "emissions", "surplus")
            },
            "half_width": half_width(sum(strays[belt][name] for belt in BELTS), "globe", period),
        }
        for name, period in WINDOWS.items()
    }
    for belt in (*BELTS, "globe"):
        for entry in result[belt].values():
            entry["predicted_without_surplus"] = entry["ocean"] + entry["emissions"]
            entry["predicted"] = entry["predicted_without_surplus"] + entry["surplus"]
    write_json(FOLDER, "prediction", result)
    for name in (JANUARY_TO_JULY, AUGUST_AND_SEPTEMBER, "October 2026"):
        for belt in (*BELTS, "globe"):
            entry = result[belt][name]
            print(
                f"  {name}, {belt}: predicted {entry['predicted']:+.2f} ± {entry['half_width']:.2f}, "
                f"without surplus {entry['predicted_without_surplus']:+.2f} W m-2"
            )


# --- step 2 -------------------------------------------------------------------------------------------------------------


COMPARED_WITH_THE_SURPLUS = {  # has the surplus kept its size? windows for this question
    JANUARY_TO_JULY: WINDOWS[JANUARY_TO_JULY],
    TWELVE_MONTHS: WINDOWS[TWELVE_MONTHS],
    AUGUST_AND_SEPTEMBER: WINDOWS[AUGUST_AND_SEPTEMBER],
    JANUARY_TO_SEPTEMBER: WINDOWS[JANUARY_TO_SEPTEMBER],
    "October 2025 to September 2026": ("2025-10", "2026-09"),
}


def read_the_satellites():
    """The satellites against the stored prediction, and whether the surplus has kept its size."""
    prediction = read_json(FOLDER, "prediction")
    months, boxes = absorbed_boxes(path=CERES_TOA)
    before = stored_months("tropics")
    read = {name: period for name, period in WINDOWS.items() if period[1] <= months[-1]}
    result, planet = {}, {}
    for belt, (teachers, relation) in learn_belts().items():
        planet[belt] = absorbed_belt(BELTS[belt], months, boxes)
        parts = pd.DataFrame(prediction["months"][belt])
        rest = (planet[belt]["2025-01":] - parts.ocean - parts.emissions).dropna()
        result[belt] = {"rest_by_month": rest.round(3).to_dict()}
        for name, period in read.items():
            result[belt][name] = {
                "measured": mean_of(planet[belt], period),
                "predicted": prediction[belt][name]["predicted"],
                "predicted_without_surplus": prediction[belt][name]["predicted_without_surplus"],
                "half_width": prediction[belt][name]["half_width"],
                "rest": mean_of(rest, period),
            }
        usual = mean_of(before[f"{belt} rest"], SURPLUS_YEARS)
        result[belt]["against_2019_2025"] = change_of_the_surplus(belt, teachers, relation, rest, usual)
    result["globe"] = {
        name: {
            "measured": sum(result[belt][name]["measured"] for belt in BELTS),
            **{
                key: prediction["globe"][name][key]
                for key in ("predicted", "predicted_without_surplus", "half_width")
            },
            "rest": sum(result[belt][name]["rest"] for belt in BELTS),
        }
        for name in read
    }
    result["highest_values"] = highest_values(planet)
    result["pairs_of_months_as_low_as_august_and_september"] = low_pairs(
        before["tropics rest"], result["tropics"]
    )
    result["largest_part_of_the_ocean_before_2026_tropics"] = float(
        before["tropics ocean"]["2003-01":"2025-12"].max()
    )
    write_json(FOLDER, "measured", result)
    for name in (JANUARY_TO_JULY, AUGUST_AND_SEPTEMBER, JANUARY_TO_SEPTEMBER):
        for belt in (*BELTS, "globe"):
            entry = result[belt][name]
            print(
                f"  {name}, {belt}: measured {entry['measured']:+.2f}, predicted {entry['predicted']:+.2f} W m-2"
            )


def change_of_the_surplus(belt, teachers, relation, rest, usual):
    """Rest of 2026 against that of 2019-2025, and how much it may change by chance in the teachers.

    USUAL is the surplus of 2019-2025. The shares tell how many teachers in the place of the planet lose as much as the
    planet did, or would lose the whole surplus.
    """
    windows = COMPARED_WITH_THE_SURPLUS | {"surplus": SURPLUS_YEARS}
    strays = in_place_of_planet(teachers, relation.left_out, windows, last_year=2026)
    emissions_error = EMISSIONS_HALF_WIDTH[belt] * 0.38  # decades from the middle of 2019-2025 to 2026
    result = {}
    for name, period in COMPARED_WITH_THE_SURPLUS.items():
        changes = strays[name] - strays["surplus"]
        value = mean_of(rest, period)
        result[name] = {
            "rest": value,
            "change": [value - usual, float(np.hypot(Z90 * root_mean_square(changes), emissions_error))],
            "share_of_teachers_that_fall_to_zero": float((changes <= -usual).mean()),
            "share_of_teachers_that_fall_as_far": float((changes <= value - usual).mean()),
        }
    return result


def highest_values(planet):
    """Highest first months of a year (globe), and highest means of three months (named after the last month)."""
    globe = sum(planet.values())

    def highest_years(last_month):
        first_months = globe[[month[5:] <= last_month for month in globe.index]]
        return yearly(first_months).sort_values(ascending=False).head(5).round(2).to_dict()

    def three_months(series):
        means = series["2003-01":].rolling(3).mean().dropna()
        return means.sort_values(ascending=False).head(5).round(3).to_dict()

    return {
        "globe, January to July": highest_years("07"),
        "globe, January to September": highest_years("09"),
        "tropics, three months": three_months(planet["tropics"]),
        "globe, three months": three_months(globe),
    }


def low_pairs(rest, tropics):
    """Pairs of successive months that lay as far below the mean of their period as August and September 2026 do."""
    series = pd.concat([rest["2003-01":"2025-12"], pd.Series(tropics["rest_by_month"])["2026-01":]])
    pairs = series.rolling(2).mean().dropna()
    distance = pairs["2026-09"] - mean_of(rest, SURPLUS_YEARS)
    result = {}
    for name, (first, last) in {
        "2003-2018": ("2003-02", "2018-12"),
        "2019-2025": ("2019-02", "2025-12"),
    }.items():
        period = pairs[first:last]
        result[name] = {"as_low": int((period - period.mean() <= distance).sum()), "pairs": len(period)}
    return result


# --- step 3 -------------------------------------------------------------------------------------------------------------


def constant_and_slope(ocean, rest):
    """Rest = constant + slope x the ocean's contribution, each with its 90 % half-width from the scatter of the years."""
    student = {14: 1.761, 6: 1.943, 5: 2.015}
    design = np.c_[np.ones(len(ocean)), ocean]
    values = np.linalg.lstsq(design, rest, rcond=None)[0]
    residual = rest - design @ values
    freedom = len(ocean) - 2
    variance = residual @ residual / freedom * np.linalg.inv(design.T @ design).diagonal()
    widths = student[freedom] * np.sqrt(variance)
    return {name: [float(v), float(w)] for name, v, w in zip(("constant", "slope"), values, widths)}


def constant_or_stronger_response(prediction, measured, window):
    """Years 2003-2026 (2026: the months of WINDOW): is the rest since 2019 constant, or does it follow the ocean?"""
    before = stored_months("tropics")

    def years(belt, part, latest):
        return pd.concat([yearly(before[f"{belt} {part}"]["2003-01":"2025-12"]), pd.Series({"2026": latest})])

    series = {
        belt: (
            years(belt, "ocean", prediction[belt][window]["ocean"]),
            years(belt, "rest", measured[belt][window]["rest"]),
        )
        for belt in BELTS
    }
    series["globe"] = tuple(sum(series[belt][k] for belt in BELTS) for k in (0, 1))
    result = {}
    for belt, (ocean, rest) in series.items():
        since = (ocean.index >= "2019").astype(float)
        constant = np.ones(len(ocean))
        periods = {
            "2003-2018": ("2003", "2018"),
            "2019-2025": ("2019", "2025"),
            "2019-2026": ("2019", "2026"),
        }
        result[belt] = {
            "fits": {
                name: constant_and_slope(ocean[a:b].values, rest[a:b].values)
                for name, (a, b) in periods.items()
            },
            "error_of_left_out_years": {
                "constant surplus since 2019": describe_years([constant, ocean, since], rest.values)[0],
                "stronger response since 2019": describe_years([constant, ocean, ocean * since], rest.values)[
                    0
                ],
                "one slope for all years": describe_years([constant, ocean], rest.values)[0],
            },
            "correlation_2019_2026": correlation(ocean["2019":], rest["2019":]),
        }
    return result


def response_to_temperature(measured):
    """Is the rest a response to global warming? Yearly rests of 2003-2026 on global surface temperature, two records."""
    before = stored_months("tropics")
    records = global_temperature()
    result = {}
    for belt in BELTS:
        rest = yearly(before[f"{belt} rest"]["2003-01":"2025-12"])
        rest.index = rest.index.astype(int)
        rest.loc[2026] = measured[belt][JANUARY_TO_SEPTEMBER]["rest"]
        for name, record in records.items():
            years = [year for year in rest.index if year in record.index and np.isfinite(record[year])]
            values, warmth = rest[years].values, record[years].values.astype(float)
            warmth = warmth - warmth.mean()
            early = np.array(years) <= 2018
            constant, since = np.ones(len(years)), (~early).astype(float)
            line = np.polyfit(warmth[early], values[early], 1)
            residual = values[early] - np.polyval(line, warmth[early])
            spread = ((warmth[early] - warmth[early].mean()) ** 2).sum()
            half_width = 1.761 * float(np.sqrt(residual @ residual / (early.sum() - 2) / spread))
            both = describe_years([constant, warmth, since], values)
            in_2019_2025 = np.array([2019 <= year <= 2025 for year in years])
            result[f"{belt}, {name}"] = {
                "years": [years[0], years[-1]],
                "correlation": correlation(values, warmth),
                "slope_before_2019": [float(line[0]), half_width],
                "warming_to_2019_2025": float(warmth[in_2019_2025].mean() - warmth[early].mean()),
                "slope_beside_a_step": float(both[1][1]),
                "error_of_left_out_years": {
                    "neither": describe_years([constant], values)[0],
                    "response to temperature": describe_years([constant, warmth], values)[0],
                    "step in 2019": describe_years([constant, since], values)[0],
                    "both": both[0],
                },
            }
    return result


def variants(prediction):
    """The surplus with other records of the sea, and with every teacher alone."""
    months, boxes = absorbed_boxes(path=CERES_TOA)
    before = stored_months("tropics")
    inputs = predictors()[:"2014-12"]
    seas = {
        name: observed_predictors(record, last=LAST_MONTH_OF_THE_SEA)
        for name, record in (("OISST 2.1", "oisst"), ("ERSSTv5", "ersst"), ("COBE-SST 2", "cobe2"))
    }
    result = {}
    for belt, (teachers, relation) in learn_belts().items():
        planet = absorbed_belt(BELTS[belt], months, boxes)
        past = (planet[:"2025-12"] - before[f"{belt} ocean"] - before[f"{belt} rest"]).dropna()[:"2024-12"]
        emissions = pd.concat([past, pd.Series(prediction["months"][belt]["emissions"])])

        def surplus(sea, coefficients):
            rest = planet - departures(predict(sea, coefficients)) - emissions
            return {
                "2019-2025": mean_of(rest, SURPLUS_YEARS),
                JANUARY_TO_JULY: mean_of(rest, WINDOWS[JANUARY_TO_JULY]),
            }

        result[belt] = {
            "by_record_of_the_sea": {name: surplus(sea, relation.coefficients) for name, sea in seas.items()},
            "by_teacher": {
                model: surplus(seas["OISST 2.1"], learn(inputs, teachers[model]).coefficients)
                for model in teachers
            },
        }
    return result


def compare():
    prediction, measured = read_json(FOLDER, "prediction"), read_json(FOLDER, "measured")
    answer = constant_or_stronger_response(prediction, measured, JANUARY_TO_SEPTEMBER)
    write_json(FOLDER, "constant_or_stronger_response", answer)
    to_july = constant_or_stronger_response(prediction, measured, JANUARY_TO_JULY)
    write_json(FOLDER, "constant_or_stronger_response_to_july", to_july)
    write_json(FOLDER, "response_to_temperature", response_to_temperature(measured))
    write_json(FOLDER, "variants", variants(prediction))
    constant, slope = (answer["tropics"]["fits"]["2019-2026"][part] for part in ("constant", "slope"))
    print(
        f"  tropics 2019-2026: a constant amount of {constant[0]:+.2f} ± {constant[1]:.2f} W m-2 and "
        f"{slope[0]:+.2f} ± {slope[1]:.2f} times the ocean's contribution"
    )


STEPS = {"predict": predict_from_the_ocean, "read": read_the_satellites, "compare": compare}

if __name__ == "__main__":
    for step in sys.argv[1:] or STEPS:
        STEPS[step]()
