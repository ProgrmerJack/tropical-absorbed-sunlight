"""How far do the two gaps between satellites and models carry the published limit on climate sensitivity?

Myhre et al. (2025, doi:10.1126/science.adt0647) set the trends of 2001-2023 in absorbed sunlight and outgoing heat against
those of 285 runs of coupled models and exclude low sensitivities. Their test is repeated as published, with the values of
the eight new models in the place of the satellites during the two gaps (March 2000 to April 2002, September 2018 to
December 2021), with the months of the gaps left out, and with a record that begins after the first gap (main text "Two gaps,
not a trend"; Extended Data Fig. 8b; Supplementary Note 32).

Reads   data/raw/myhre2025, data/raw/zelinka_ecs, data/extract/cmip7_toa, CERES EBAF,
        results/series/{cmip6_amip_2000_2014,cmip6_free_running_2003_2018}.json,
        results/supporting/{departures/second_departure,climate_sensitivity/response_to_warming}.json
Writes  results/supporting/climate_sensitivity/limit.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sunlight.models import global_series
from sunlight.months import BASE, TO_2017, departures
from sunlight.paths import CERES, NEW_MODELS, RAW, SERIES, store, supporting
from sunlight.satellites import months_of
from sunlight.sensitivity import SENSITIVITY, UPPER_LIMIT, runs_of_the_test
from sunlight.statistics import correlation, window_excess

FIRST, SECOND = ("2000-03", "2002-04"), ("2018-09", "2021-12")  # the two gaps
GAPS = {"first": FIRST, "second": SECOND}
PERIOD = ("2001-01", "2023-12")
LOW, MIDDLE = 2.5, 3.0  # K


def trend(values, level=0.90):
    """Trend per decade of monthly values, its half-width, and the number of independent months.

    As in the published test (Loeb et al. 2022): the number of independent months comes from the
    autocorrelation of the residuals, summed in pairs until the first negative pair. Months that are not
    numbers are left out.
    """
    values = np.asarray(values, float)
    known = np.isfinite(values)
    time = np.arange(len(values)) / 120.0
    line = np.polyfit(time[known], values[known], 1)
    residual = np.where(known, values - np.polyval(line, time), 0.0)
    n = int(known.sum())
    lags = range(1, n // 4)
    if known.all():
        pairs = np.full(len(lags), n)
    else:
        pairs = np.array([max((known[:-lag] & known[lag:]).sum(), 1) for lag in lags])
    products = np.array([(residual[:-lag] * residual[lag:]).sum() for lag in lags])
    memory = np.r_[1.0, products / pairs / ((residual**2).sum() / n)]
    summed = 0.0
    if np.any(np.abs(memory[1:]) > stats.norm.ppf(0.9) / np.sqrt(n)):
        for k in range((len(memory) - 1) // 2):
            pair = memory[2 * k + 1] + (memory[2 * k + 2] if 2 * k + 2 < len(memory) else 0.0)
            if pair < 0:
                break
            summed += pair
    independent = n / (1 + 2 * summed)
    spread = ((time[known] - time[known].mean()) ** 2).sum()
    error = np.sqrt((residual**2).sum() / (n - 2) / spread * (n - 2) / (independent - 2))
    half_width = stats.t.ppf(0.5 + level / 2, independent - 2) * error
    return float(line[0]), float(half_width), float(independent)


def without_calendar(series):
    """Less the mean of every calendar month."""
    return series - series.groupby(series.index.str[5:]).transform("mean")


def global_mean(record, variable):
    """Monthly global mean of a variable of the CERES record."""
    weights = np.cos(np.deg2rad(record.lat))
    means = record[variable].weighted(weights).mean(("lat", "lon"))
    return pd.Series(means.values.astype(float), months_of(record))


def new_models(variable):
    """Global means of the eight models over the observed ocean, runs averaged, models with equal weight."""
    runs = {}
    for experiment in ("amip", "ceresmip-amip"):
        for path in sorted((NEW_MODELS / experiment).glob(f"*__{variable}.nc")):
            runs.setdefault(path.stem.split("__")[0], []).append(global_series(path, variable))
    means = [departures(sum(series) / len(series), TO_2017) for series in runs.values()]
    return sum(means) / len(means)


def published_sensitivities():
    """Climate sensitivity of the CMIP6 models, table of Zelinka and co-workers."""
    return json.loads((RAW / "zelinka_ecs" / "cmip56_forcing_feedback_ecs.json").read_text())["CMIP6"]


def sensitivity_of(model, published):
    """Of Table S1 of the test, else the mean over the runs of the published table; None if in neither."""
    if model in SENSITIVITY:
        return SENSITIVITY[model]
    if model in published:
        return float(np.mean([run["ECS"] for run in published[model].values() if "ECS" in run]))
    return None


# --- do models of low and of high sensitivity miss the gaps alike? ------------------------------------------


def against_sensitivity(values):
    """VALUES: {model: (sensitivity, gap)}."""
    sensitivity, gap = np.array(list(values.values())).T
    r = correlation(sensitivity, gap)
    width = 1.645 / np.sqrt(len(gap) - 3)
    low = sensitivity < LOW
    return {
        "models": len(gap),
        "r": r,
        "r_90": [float(np.tanh(np.arctanh(r) - width)), float(np.tanh(np.arctanh(r) + width))],
        "slope_per_K": float(np.polyfit(sensitivity, gap, 1)[0]),
        "below_2p5K": [int(low.sum()), float(gap[low].mean()) if low.any() else None],
        "others": float(gap[~low].mean()),
        "range": [float(gap.min()), float(gap.max())],
        "values": {model: [float(v) for v in pair] for model, pair in values.items()},
    }


def gaps_by_sensitivity(reflected, published):
    """The two gaps of every model with an observed ocean, and those of coupled forecasts, against its climate
    sensitivity.
    """
    years = ("2003-01", "2014-12")
    planet = departures(-reflected, years)
    first = {}
    for model, stored in json.loads((SERIES / "cmip6_amip_2000_2014.json").read_text()).items():
        months = pd.period_range("2000-01", periods=len(stored["reflected"]), freq="M").astype(str)
        series = pd.Series(np.array(stored["reflected"], float), months)
        sensitivity = sensitivity_of(model, published)
        if sensitivity is None or series.index[0] > FIRST[0]:
            continue
        difference = (planet - departures(-series, years)).dropna()
        gap = difference[FIRST[0] : FIRST[1]].mean() - difference[years[0] : years[1]].mean()
        first[model] = (sensitivity, float(gap))
    single = supporting("departures/second_departure")["single models"]
    own = supporting("climate_sensitivity/response_to_warming")["sensitivity"]
    own = own | {"GFDL-CM4": own["GFDL AM4"]}
    second = {
        model: (own[model], values["all, 2018-09..2021-12"][0])
        for model, values in single.items()
        if model in own
    }
    return {
        "change of 2002, older models": against_sensitivity(first),
        "second departure, new models": against_sensitivity(second),
    }


# --- the test -----------------------------------------------------------------------------------------------


def the_test(satellites, gaps, premise):
    """The published test and its variants.

    SATELLITES: monthly sunlight and heat, both as a gain of energy.
    """
    months = list(satellites["sunlight"].index)
    runs = [run for run in runs_of_the_test() if run[3] != "mean" and run[2] in SENSITIVITY]
    groups = {
        "below_2.5K": [run for run in runs if SENSITIVITY[run[2]] < LOW],
        "below_3K": [run for run in runs if SENSITIVITY[run[2]] < MIDDLE],
        "all": runs,
    }

    def per_unit(period):  # trend that a departure of 1 W m-2 in PERIOD makes
        inside = [float(period[0] <= month <= period[1]) for month in months]
        return float(np.polyfit(np.arange(len(months)) / 120.0, inside, 1)[0])

    unit = {name: per_unit(period) for name, period in GAPS.items()}
    coupled = supporting("departures/second_departure")["coupled forecasts, mean"]
    coupled = coupled["all, 2018-09..2021-12"][:2]
    sensitivity, gap = np.array(list(premise["values"].values())).T
    most_sensitive = [
        float(np.polyval(np.polyfit(sensitivity, gap, 1), sensitivity.max())),
        gaps["sunlight"]["first"][1],
    ]
    both = "values of models in both departures"
    replaced = {  # gap: size in sunlight if not the mean of the eight models
        "as published": {},
        "values of models in the first departure": {"first": None},
        "values of models in the second departure": {"second": None},
        both: {"first": None, "second": None},
        f"{both}, second as against coupled models": {"first": None, "second": coupled},
        f"{both}, least favourable": {"first": most_sensitive, "second": coupled},
    }
    left_out = {
        "months of both left out": (FIRST, SECOND),
        "months of the second left out": (SECOND,),
        "beginning in May 2002": ((PERIOD[0], FIRST[1]),),
    }
    names = ("sunlight", "heat")

    def inside(group, centre, half_width):
        """Runs whose trends lie within the intervals of the satellites."""

        def fits(run, name):
            return abs(run[1 if name == "sunlight" else 0] - centre[name]) <= half_width[name]

        return {
            "runs": len(group),
            **{name: sum(fits(run, name) for run in group) for name in names},
            "both": sum(fits(run, "sunlight") and fits(run, "heat") for run in group),
        }

    def limit(centre, half_width):
        return (centre - half_width - UPPER_LIMIT[0]) / UPPER_LIMIT[1]

    cases, published = {}, None
    for case in (*replaced, *left_out):
        entry = {}
        for name in names:
            series = satellites[name].copy()
            variance = 0.0
            for gap_name, size in replaced.get(case, {}).items():
                value, error = size if size and name == "sunlight" else gaps[name][gap_name][:2]
                period = GAPS[gap_name]
                series[period[0] : period[1]] -= value
                variance += (unit[gap_name] * error) ** 2
            for period in left_out.get(case, ()):
                series[period[0] : period[1]] = np.nan
            value, statistical, independent = trend(without_calendar(series))
            entry[name] = {
                "trend": value,
                "half_width": float(np.hypot(statistical, np.sqrt(variance))),
                "half_width_statistical": statistical,
                "n_eff": independent,
            }
        centre = {name: entry[name]["trend"] for name in names}
        width = {name: entry[name]["half_width"] for name in names}
        published = published or width
        entry["limit_of_sensitivity_K"] = limit(centre["sunlight"], width["sunlight"])
        if case != "as published":  # the same with the width of the full record
            wide = {
                name: float(
                    np.sqrt(
                        width[name] ** 2 - entry[name]["half_width_statistical"] ** 2 + published[name] ** 2
                    )
                )
                if case in replaced
                else published[name]
                for name in names
            }
            entry["with_the_published_width"] = {
                "limit_of_sensitivity_K": limit(centre["sunlight"], wide["sunlight"]),
                "below_2p5K_both": inside(groups["below_2.5K"], centre, wide)["both"],
            }
        entry |= {name: inside(group, centre, width) for name, group in groups.items()}
        cases[case] = entry
    return {
        "trend_per_unit_departure": unit,
        "first_as_seen_by_the_most_sensitive": most_sensitive,
        "cases": cases,
    }


# --- two counter-checks -------------------------------------------------------------------------------------


def tied_ocean(reflected):
    """MRI-ESM2-0 with its ocean tied to the observed one, ten runs, no data from January to October 2020."""
    parts = [
        [global_series(path, "rsut") for path in sorted((NEW_MODELS / folder).glob("*__rsut.nc"))]
        for folder in ("assim-to-2019", "assim-from-2020")
    ]
    model = pd.concat([sum(runs) / len(runs) for runs in parts])
    planet = -reflected[PERIOD[0] : PERIOD[1]]
    model = -model.reindex(planet.index)
    planet = planet.where(model.notna())
    return {
        "model": trend(without_calendar(model)),
        "satellites": trend(without_calendar(planet)),
        "satellites_minus_model": trend(without_calendar(planet - model)),
    }


def free_running(absorbed, published):
    """Models of the older generation with an ocean of their own, 2003-2018, where satellites and the eight
    models agree.
    """
    stored = json.loads((SERIES / "cmip6_free_running_2003_2018.json").read_text())
    months = pd.period_range(stored["first_month"], periods=192, freq="M").astype(str)
    models = {}
    for model, runs in stored["models"].items():
        sensitivity = sensitivity_of(model, published)
        if sensitivity is None:
            continue
        trends = [trend(departures(pd.Series(run["absorbed"], months), BASE))[0] for run in runs.values()]
        models[model] = (sensitivity, trends)
    centre, half_width, _ = trend(departures(absorbed[BASE[0] : BASE[1]], BASE))
    sensitivity = np.array([entry[0] for entry in models.values()])
    trends = np.array([np.mean(entry[1]) for entry in models.values()])
    low = sensitivity < LOW
    fits = np.abs(trends - centre) <= half_width
    return {
        "satellites": [centre, half_width],
        "models": {
            model: {"ecs": entry[0], "trend": float(np.mean(entry[1])), "runs": len(entry[1])}
            for model, entry in models.items()
        },
        "correlation": correlation(sensitivity, trends),
        "below_2p5K": int(low.sum()),
        "below_2p5K_inside": int(fits[low].sum()),
        "above_inside": int(fits[~low].sum()),
        "mean_low": float(trends[low].mean()),
        "mean_rest": float(trends[~low].mean()),
    }


def main():
    record = xr.open_dataset(CERES)
    reflected, outgoing, arriving = (
        global_mean(record, name) for name in ("toa_sw_all_mon", "toa_lw_all_mon", "solar_mon")
    )
    published = published_sensitivities()
    gaps = {}
    for name, series, variable in (("sunlight", reflected, "rsut"), ("heat", outgoing, "rlut")):
        difference = -(departures(series, TO_2017) - new_models(variable)).dropna()
        gaps[name] = window_excess(difference, GAPS, TO_2017, line=False)
    premise = gaps_by_sensitivity(reflected, published)
    satellites = {
        "sunlight": (arriving - reflected)[PERIOD[0] : PERIOD[1]],
        "heat": -outgoing[PERIOD[0] : PERIOD[1]],
    }
    result = {"departures": gaps, "premise": premise}
    result |= the_test(satellites, gaps, premise["change of 2002, older models"])
    result["tied_ocean_2001_2023"] = tied_ocean(reflected)
    result["free_running_2003_2018"] = free_running(arriving - reflected, published)
    store("climate_sensitivity/limit", result)


if __name__ == "__main__":
    main()
