"""The surplus lies in the clouds: nothing is missing in the sunlight without clouds.

Stages (all by default)
  fields    the relation learned for sunlight and outgoing heat, each with and without clouds (globe)
  ecmwf     sunlight without clouds and effect of the clouds against the runs of the ECMWF model, tropics and globe
  heights   clouds of the tropics below and above 3 km, by CERES and by MISR
Main text "In the clouds"; Methods "Clouds"; Supplementary Notes 16 and 17.
Everything is a gain of the planet: more absorbed sunlight and less outgoing heat are positive.

Reads   data/extract/amip_piforcing/maps, data/extract/cmip7_toa, data/extract/amip_longer, CERES EBAF, ocean as script 02,
        work/ceres_cloud_layers.npz and results/clouds/misr_months.csv (script 00), results/tropics/months.csv
Writes  results/clouds/by_field.json, years.csv, against_ecmwf.json, tropics_against_ecmwf.json, by_height.json
Usage   python analysis/07_clouds.py [fields] [ecmwf] [heights]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sunlight.clouds import ceres_layer_in_tropics, ecmwf_cloud_cover
from sunlight.comparison import beyond_strength_on_ocean
from sunlight.grids import BELTS, belt_part, global_mean
from sunlight.models import EXPERIMENTS, global_series, runs_on_boxes
from sunlight.months import BASE, TEACHING, calendar_means, departures, mean_of, shifted, yearly
from sunlight.ocean import observed_predictors, predictors
from sunlight.paths import NEW_MODELS, OVER_OBSERVED_OCEAN, RESULTS, TEACHERS, write_json
from sunlight.relation import error_in_place_of_planet, fit, learn, predict, root_mean_square
from sunlight.satellites import (
    absorbed_global,
    belt_of_ceres,
    belts_under_constant_sun,
    ceres_global,
    under_constant_sun,
)
from sunlight.statistics import (
    Z90,
    common_swings,
    correlation,
    excess,
    slope_per_decade,
    without_line,
    years_above_line,
)

FOLDER = "clouds"

# --- sunlight and heat, with and without clouds -------------------------------------------------------------------------

FIELDS = {
    "sunlight": "rsut",
    "sunlight without clouds": "rsutcs",
    "heat": "rlut",
    "heat without clouds": "rlutcs",
}
QUANTITIES = {
    **{field: {field: 1} for field in FIELDS},
    "sunlight, effect of clouds": {"sunlight": 1, "sunlight without clouds": -1},
    "heat, effect of clouds": {"heat": 1, "heat without clouds": -1},
    "net": {"sunlight": 1, "heat": 1},
}
EARLY = "2000-05 to 2002-04"
WINDOWS = {
    "2019-2021": ("2019-01", "2021-12"),
    "2022-2025": ("2022-01", "2025-12"),
    "2019-2025": ("2019-01", "2025-12"),
    EARLY: ("2000-05", "2002-04"),
}
DECADES_FROM_2003_2018 = {"2019-2021": 0.95, "2022-2025": 1.3, "2019-2025": 1.15, EARLY: -0.967}


def combine(parts, series):
    """Weighted sum of fields, for example sunlight minus sunlight without clouds."""
    return sum(series[field] * factor for field, factor in parts.items())


def satellites():
    """The four fields of the planet, departures from 2003-2018, sunlight under a constant sun."""
    arriving = ceres_global("gsolar_mon")
    fields = {
        "sunlight": under_constant_sun(ceres_global("gtoa_sw_all_mon"), arriving),
        "sunlight without clouds": under_constant_sun(ceres_global("gtoa_sw_clr_t_mon"), arriving),
        "heat": -ceres_global("gtoa_lw_all_mon"),
        "heat without clouds": -ceres_global("gtoa_lw_clr_t_mon"),
    }
    return {name: departures(series)[:"2025-12"] for name, series in fields.items()}


def teachers_of(variable):
    """Global means of one field in the eight teachers, 1870-2014."""
    folder, name = (
        (TEACHERS / "maps", "reflected") if variable == "rsut" else (TEACHERS / "maps" / variable, variable)
    )
    runs = {}
    for path in sorted(folder.glob("*.npz")):
        data = np.load(path)
        series = pd.Series(-global_mean(data[name].astype(float)), data["months"].astype(str))
        runs.setdefault(path.stem.split("__")[0], []).append(series)
    return pd.DataFrame({model: departures(sum(v) / len(v), TEACHING) for model, v in runs.items()})


def new_models_of(variable):
    """{model: departures from 2003-2018} of the new models that store the field, runs averaged."""
    runs = {}
    for experiment in EXPERIMENTS:
        for path in sorted((NEW_MODELS / experiment).glob(f"*__{variable}.nc")):
            model = path.stem.split("__")[0]
            outgoing = global_series(path, variable).astype(float)["2000-03":]
            if variable in ("rsut", "rsutcs"):
                arriving = global_series(NEW_MODELS / experiment / f"{model}__rsdt.nc", "rsdt")
                gain = under_constant_sun(outgoing, arriving)
            else:
                gain = -outgoing
            runs.setdefault(model, []).append(departures(gain))
    return {model: sum(series) / len(series) for model, series in runs.items()}


def errors_looking_forward(teachers, inputs, penalty):
    """Rests of the teachers when the relation is learned to the years 1958 to 2003 only: {window: (years, teachers)}.

    The early window lies before the base and cannot be judged in this way; it gets zeros.
    """
    mean = teachers.mean(axis=1)
    result = {name: [] for name in WINDOWS}
    for last_year in range(1958, 2004):
        coefficients = fit(inputs[: f"{last_year}-12"], mean[: f"{last_year}-12"], [penalty])[penalty]
        predicted = predict(inputs, coefficients)
        back = 2014 - last_year
        base = shifted(BASE[0], -back), shifted(BASE[1], -back)
        for name, period in WINDOWS.items():
            first, last = (shifted(month, -back) for month in period)
            result[name].append(
                [
                    0.0
                    if name == EARLY
                    else float(
                        departures((teachers[model] - predicted)[base[0] : last], base)[first:last].mean()
                    )
                    for model in teachers
                ]
            )
    return {name: np.array(values) for name, values in result.items()}


def scale_error_since_2023(planet, ocean, teachers, left_out, emissions):
    """Does the newest instrument read too little light in proportion? The sky without clouds would show it too.

    Change of the rest from May 2018-December 2022 to 2023-2025, against what an error of 0.28 W m-2 would make.
    """
    before, after = ("2018-05", "2022-12"), ("2023-01", "2025-12")
    record = [
        ceres_global(name)["2018-05":"2025-12"].mean() for name in ("gtoa_sw_clr_t_mon", "gtoa_sw_all_mon")
    ]
    share = float(record[0] / record[1])
    distance = 2024.5 - (2018 + 4 / 12 + 2023) / 2  # years between the middles of the two periods
    expected = {"sunlight": 1, "sunlight without clouds": share, "sunlight, effect of clouds": 1 - share}
    result = {"share_of_light_without_clouds": share}
    for name, part in expected.items():
        parts = QUANTITIES[name]
        rest = combine(parts, planet) - combine(parts, ocean)
        change = mean_of(rest, after) - mean_of(rest, before) - emissions[name]["per_decade"] * distance / 10
        strays = []
        for years in range(2018 - 1873, 2025 - 2014 - 1, -1):
            early, late = (tuple(shifted(month, -years) for month in period) for period in (before, after))
            for model in teachers["sunlight"]:
                own = {field: teachers[field][model] - left_out[field] for field in parts}
                stray = departures(
                    combine(parts, own)[early[0] : late[1]], (early[0], shifted("2022-04", -years))
                )
                strays.append(mean_of(stray, late) - mean_of(stray, early))
        emissions_error = emissions[name]["half_width"] * distance / 10
        result[name] = {
            "change": change,
            "half_width": float(np.hypot(Z90 * root_mean_square(strays), emissions_error)),
            "if_error_of_0.28": 0.28 * part,
        }
    return result


def fields():
    inputs, observed = predictors()[:"2014-12"], observed_predictors()
    planet = satellites()
    teachers, left_out, ocean, forward, beyond_ocean, checks = {}, {}, {}, {}, {}, {}
    for name, variable in FIELDS.items():
        teachers[name] = teachers_of(variable)
        mean = teachers[name].mean(axis=1)
        relation = learn(inputs, mean)
        left_out[name] = relation.left_out
        ocean[name] = departures(predict(observed, relation.coefficients)[:"2025-12"])
        forward[name] = errors_looking_forward(teachers[name], inputs, relation.penalty)
        models = new_models_of(variable)
        beyond_ocean[name] = {
            model: slope_per_decade((yearly(series) - yearly(ocean[name])).loc["2003":"2018"])
            for model, series in models.items()
        }
        together = sum(models.values()) / len(models)
        checks[name] = {
            "penalty": relation.penalty,
            "correlation_left_out_years": correlation(yearly(mean), yearly(relation.left_out)),
            "correlation_satellites": common_swings(ocean[name], planet[name])["correlation"],
            "correlation_new_models": common_swings(ocean[name], together)["correlation"],
            "trend_2003_2018": {
                "satellites": slope_per_decade(yearly(planet[name]).loc["2003":"2018"]),
                "ocean": slope_per_decade(yearly(ocean[name]).loc["2003":"2018"]),
                "new_models": slope_per_decade(yearly(together).loc["2003":"2018"]),
            },
            "new_models": len(models),
        }

    budget, emissions, years = {}, {}, {}
    for name, parts in QUANTITIES.items():
        shared = sorted(set.intersection(*(set(beyond_ocean[field]) for field in parts)))
        slopes = np.array([combine(parts, {f: beyond_ocean[f][model] for f in parts}) for model in shared])
        emissions[name] = {
            "per_decade": float(slopes.mean()),
            "half_width": float(1.895 * slopes.std(ddof=1) / np.sqrt(len(slopes))),
        }
        errors = error_in_place_of_planet(WINDOWS, combine(parts, teachers), combine(parts, left_out))
        budget[name] = {"emissions_per_decade": list(emissions[name].values())}
        for window, period in WINDOWS.items():
            distance = DECADES_FROM_2003_2018[window]
            ahead = root_mean_square(combine(parts, {field: forward[field][window] for field in parts}))
            measured, by_ocean = (
                mean_of(combine(parts, planet), period),
                mean_of(combine(parts, ocean), period),
            )
            by_emissions = emissions[name]["per_decade"] * distance
            budget[name][window] = {
                "satellites": measured,
                "ocean": by_ocean,
                "emissions": by_emissions,
                "rest": measured - by_ocean - by_emissions,
                "half_width": float(
                    np.hypot(Z90 * max(errors[window], ahead), emissions[name]["half_width"] * abs(distance))
                ),
            }
        rest = yearly(combine(parts, planet) - combine(parts, ocean)).loc["2001":"2025"]
        distance = (rest.index.astype(int) + 0.5 - 2011) / 10
        years[name] = rest - distance * emissions[name]["per_decade"]
        late = budget[name]["2019-2025"]
        print(
            f"  {name:27s} 2019-2025: rest {late['rest']:+.2f} ± {late['half_width']:.2f} W m-2", flush=True
        )

    result = {
        "relations": checks,
        "budget": budget,
        "emissions_by_model": beyond_ocean,
        "scale_error_since_2023": scale_error_since_2023(planet, ocean, teachers, left_out, emissions),
    }
    write_json(FOLDER, "by_field", result)
    pd.DataFrame(years).round(4).to_csv(RESULTS / FOLDER / "years.csv")


# --- against the ECMWF model --------------------------------------------------------------------------------------------


ECMWF_WINDOWS = {
    "2019-2021": ("2019-01", "2021-12"),
    "2022-2023": ("2022-01", "2023-12"),
    "2019-2023": ("2019-01", "2023-12"),
    **{str(year): (f"{year}-01", f"{year}-12") for year in range(2019, 2024)},
}


def all_and_without_clouds(planet, planet_clear, model, model_clear):
    """Satellites less model for all sunlight, sunlight without clouds, and the effect of the clouds."""
    differences = {
        "all sunlight": planet - model,
        "sunlight without clouds": planet_clear - model_clear,
        "effect of clouds": (planet - planet_clear) - (model - model_clear),
    }
    result = {}
    for name, series in differences.items():
        series = series.dropna()["2000-03":"2023-12"]
        result[name] = excess(series, ECMWF_WINDOWS) | {
            "years_above_line": years_above_line(series["2003-01":])
        }
    return result


def ecmwf():
    """All sky: ten runs; without clouds: five. Sunlight under a constant sun, to 2023."""
    months, runs = runs_on_boxes("ifs")
    first = np.load(OVER_OBSERVED_OCEAN / "ifs_r0.npz")
    arriving = pd.Series(first["arriving"].astype("f8"), months)
    clear = np.load(OVER_OBSERVED_OCEAN / "ifsfield_mtnswrfcs.npz")  # net sunlight without clouds

    # Globe: from the global means of the runs.
    absorbed = []
    for path in sorted(OVER_OBSERVED_OCEAN.glob("ifs_r*.npz")):
        data = np.load(path)
        reflected, own_sun = (pd.Series(data[name], months) for name in ("reflected", "arriving"))
        absorbed.append(under_constant_sun(reflected, own_sun)["2000-03":])
    model = departures(sum(absorbed) / len(absorbed))
    reflected = arriving - pd.Series(clear["globe"].mean(0), months)
    model_clear = departures(under_constant_sun(reflected, arriving))
    record_clear = under_constant_sun(ceres_global("gtoa_sw_clr_t_mon"), ceres_global("gsolar_mon"))
    globe = all_and_without_clouds(absorbed_global(), departures(record_clear), model, model_clear)
    write_json(FOLDER, "against_ecmwf", globe)

    # Tropics and the rest of the Earth, as parts of the global mean; every latitude under a constant sun.
    constant_sun = calendar_means(arriving).reindex(arriving.index.str[5:]).values / arriving
    planet, planet_clear = (belts_under_constant_sun(name) for name in ("toa_sw_all_mon", "toa_sw_clr_t_mon"))
    result = {}
    for belt, rows in BELTS.items():
        model = departures(pd.Series(belt_part(np.mean(runs, 0), rows), months) * constant_sun)
        model_clear = departures(
            pd.Series(belt_part(clear["boxes"].astype("f8"), rows), months) * constant_sun
        )
        result[belt] = all_and_without_clouds(
            departures(planet[belt])["2003-01":],
            departures(planet_clear[belt])["2003-01":],
            model["2003-01":],
            model_clear["2003-01":],
        )
    write_json(FOLDER, "tropics_against_ecmwf", result)
    for place, entry in (("globe", globe), ("tropics", result["tropics"])):
        for name, values in entry.items():
            value = values["line"]["2019-2023"]
            print(f"  {place:7s} {name:24s} less ECMWF, 2019-2023: {value[0]:+.2f} ± {value[1]:.2f} W m-2")


# --- clouds of the tropics by height ------------------------------------------------------------------------------------

HEIGHT_WINDOWS = {
    "2019-2021": ("2019-01", "2021-12"),
    "2019 to July 2024": ("2019-01", "2024-07"),
    **{str(year): (f"{year}-01", f"{year}-12") for year in range(2019, 2024)},
}
MISR_WINDOWS = {name: period for name, period in HEIGHT_WINDOWS.items() if period[1] <= "2022-08"}
MISR_SHOWN = ("below 3 km", "3-7 km", "above 7 km", "above 3 km", "all")


def three_month_swings(series):
    """Three-month means without their line."""
    return without_line(series.rolling(3).mean().dropna())


def misr_in_watts(misr):
    """W m-2 of light that one per cent of the weighted cover of MISR reflects in the tropics, and the correlation.

    From the common swings of MISR and of the effect of the clouds in CERES, 2003-2018.
    """
    period = slice(*BASE)
    cover = three_month_swings(departures(misr["all | weighted | 30S-30N"][period]))
    effect = belt_of_ceres("toa_sw_all_mon", 30) - belt_of_ceres("toa_sw_clr_c_mon", 30)
    light = three_month_swings(departures(effect[period]))
    return float((cover * light).sum() / (cover**2).sum()), correlation(cover, light)


def low_clouds_of_the_model(series, windows, factor=1.0):
    """Second yardstick for low clouds: their cover in five ECMWF runs over the same ocean, with a fitted strength."""
    cover = ecmwf_cloud_cover("lcc")
    shared = series.index.intersection(cover.index)
    shared = shared[shared >= "2003-01"]

    def years(values):
        return without_line(yearly(values[shared])["2003":"2018"])

    rest = beyond_strength_on_ocean(series[shared], cover[shared], windows)
    result = {"correlation_of_years": correlation(years(series), years(cover)), "strength": rest["strength"]}
    for name in ("line", "no_line"):
        result[name] = {w: [factor * value, abs(factor) * width] for w, (value, width) in rest[name].items()}
    return result


def heights():
    """Each kind of cloud above its own strength on the ocean's contribution, learned from the satellites of 2003-2018."""
    ocean = pd.read_csv(RESULTS / "tropics" / "months.csv", index_col=0)["tropics ocean"]
    misr = pd.read_csv(RESULTS / FOLDER / "misr_months.csv", index_col=0)
    watts, agreement = misr_in_watts(misr)
    half_of_the_globe = 0.5
    result = {
        "ceres": {},
        "misr_cover": {},
        "misr_weighted_cover": {},
        "misr": {},
        "misr_watts_per_per_cent": {"value": watts, "correlation": agreement},
        "low_clouds_of_the_ecmwf_model": {},
    }
    for layer in ("low", "middle", "high", "middle_and_high", "all"):
        series = ceres_layer_in_tropics(layer)["2003-01":]
        result["ceres"][layer] = beyond_strength_on_ocean(series, ocean.reindex(series.index), HEIGHT_WINDOWS)
    for layer in MISR_SHOWN:
        for kind, name in (("cover", "misr_cover"), ("weighted", "misr_weighted_cover")):
            series = misr[f"{layer} | {kind} | 30S-30N"]["2003-01":]
            result[name][layer] = beyond_strength_on_ocean(series, ocean.reindex(series.index), MISR_WINDOWS)
        result["misr"][layer] = {}
        for name in ("line", "no_line"):
            value, width = result["misr_weighted_cover"][layer][name]["2019-2021"]
            result["misr"][layer][name] = [
                -half_of_the_globe * watts * value,
                half_of_the_globe * watts * width,
            ]

    to_2021 = {w: HEIGHT_WINDOWS[w] for w in ("2019-2021", "2019", "2020", "2021")}
    result["low_clouds_of_the_ecmwf_model"]["misr"] = low_clouds_of_the_model(
        misr["below 3 km | weighted | 30S-30N"], to_2021, factor=-half_of_the_globe * watts
    )
    result["low_clouds_of_the_ecmwf_model"]["ceres"] = low_clouds_of_the_model(
        ceres_layer_in_tropics("low")["2003-01":], to_2021 | {"2019-2023": ("2019-01", "2023-12")}
    )
    write_json(FOLDER, "by_height", result)
    for name, low, high in (
        ("CERES", result["ceres"]["low"], result["ceres"]["middle_and_high"]),
        ("MISR", None, None),
    ):
        if name == "CERES":
            low, high = low["line"]["2019-2021"], high["line"]["2019-2021"]
        else:
            low, high = result["misr"]["below 3 km"]["line"], result["misr"]["above 3 km"]["line"]
        print(
            f"  {name:5s} tropics 2019-2021: below 3 km {low[0]:+.2f} ± {low[1]:.2f}, "
            f"above {high[0]:+.2f} ± {high[1]:.2f} W m-2 of the globe"
        )


STAGES = {"fields": fields, "ecmwf": ecmwf, "heights": heights}

if __name__ == "__main__":
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
