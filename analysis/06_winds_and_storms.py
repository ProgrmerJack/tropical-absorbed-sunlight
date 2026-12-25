"""Neither the winds nor storms that models do not resolve carry the surplus of the tropics.

Stages (all by default)
  winds    how well the pressure at sea level tells the sunlight of left-out runs of the ECMWF model, and the part of the
           winds in what the satellites show beyond the mean of the runs
  map      the same for every box of 5 degrees: where the surplus lies when the winds are taken out (Fig. 4a)
  storms   X-SHiELD, a model with cells of 3 km, against the ECMWF runs and the planet
  hours    does the time of day of thick ice cloud matter?
Main text "Neither winds nor unresolved storms"; Methods "Winds" and "Storms"; Supplementary
Notes 12 and 13.

Reads   data/extract/amip_longer, data/extract/jra3q_mon, data/extract/m2tmnxslv, data/raw/era5_state_gdex,
        data/raw/era5_monthly/era5_sl_2020-2025.nc, data/raw/deutloff2026, data/raw/oisst_sst (land mask),
        data/extract/ace_ocean, CERES EBAF
Writes  results/winds_and_storms/skill_in_runs.json, planet.json, months.csv, map.json, map.npz, storms.json,
        storms_by_hour.json; work/sunlight_left.npz (monthly maps for script 08 and for supporting/droplets)
Usage   python analysis/06_winds_and_storms.py [winds] [map] [storms] [hours]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sunlight.grids import LATITUDES, ROW_SHARE
from sunlight.months import departures_of_fields, yearly
from sunlight.ocean import tropical_sectors
from sunlight.parallel import in_parallel
from sunlight.paths import OVER_OBSERVED_OCEAN, RAW, RESULTS, WORK, read_json, write_json
from sunlight.satellites import absorbed_boxes
from sunlight.statistics import Z90, correlation, window_excess, without_line
from sunlight.winds import (
    BELTS,
    CALENDAR,
    MONTHS,
    PRESSURE_ROWS,
    REANALYSES,
    RUNS,
    SINCE_2003,
    WITHIN_60,
    fit_by_month,
    in_base,
    in_belt,
    less_the_others,
    one_run_less_the_others,
    pattern,
    pattern_of_runs,
    predict_by_month,
    pressure_of,
    sunlight_of_runs,
)

FOLDER = "winds_and_storms"
WINDOWS = {
    "2019-2021": ("2019-01", "2021-12"),
    "2022-2023": ("2022-01", "2023-12"),
    "2019-2023": ("2019-01", "2023-12"),
}
LATE_MONTHS = MONTHS[SINCE_2003]
LATE_CALENDAR = CALENDAR[SINCE_2003]
THREADS = 4


def twelve(values):
    """Running means over twelve months."""
    return np.convolve(values, np.ones(12) / 12, "valid")


def above_base(values, line):
    """Series of all months above its calendar means (and its line) of 2003-2018."""
    base = in_base()
    departure = departures_of_fields(values, MONTHS)
    if not line:
        return departure
    steps = np.arange(len(MONTHS), dtype=float)
    return departure - np.polyval(np.polyfit(steps[base], departure[base], 1), steps)


def mean_in(values, window):
    return float(values[(MONTHS >= window[0]) & (MONTHS <= window[1])].mean())


# --- winds --------------------------------------------------------------------------------------------------------------


def skill_in_runs(patterns, sunlight):
    """What the pressure tells of the sunlight of a run that was left out, with the best penalty."""
    penalties = np.logspace(-2, 3, 16)
    truth = less_the_others(sunlight)
    told = np.empty((len(penalties), RUNS, len(MONTHS)))
    for run in range(RUNS):
        fits = fit_by_month(less_the_others(patterns, run), less_the_others(sunlight, run), penalties)
        own_pattern = one_run_less_the_others(patterns, run)
        told[:, run] = [predict_by_month(own_pattern, coefficients) for coefficients in fits]
    errors = [
        np.mean([np.mean((twelve(truth[run]) - twelve(guess[run])) ** 2) for run in range(RUNS)])
        for guess in told
    ]
    best = int(np.argmin(errors))
    guess = told[best]
    truth_12, guess_12 = (np.concatenate([twelve(run) for run in runs]) for runs in (truth, guess))
    result = {
        "penalty": float(penalties[best]),
        "correlation_months": correlation(truth.ravel(), guess.ravel()),
        "correlation_twelve_months": correlation(truth_12, guess_12),
        "slope_twelve_months": float(np.polyfit(guess_12, truth_12, 1)[0]),
        "share_of_variance": float(1 - errors[best] / np.mean([np.mean(twelve(run) ** 2) for run in truth])),
        "windows": {},
    }
    for name, line in (("line", True), ("no_line", False)):
        result["windows"][name] = {}
        for window, period in WINDOWS.items():
            pairs = np.array(
                [
                    [
                        mean_in(above_base(truth[run], line), period),
                        mean_in(above_base(guess[run], line), period),
                    ]
                    for run in range(RUNS)
                ]
            )
            result["windows"][name][window] = {
                "stray_of_a_run": float(np.sqrt((pairs[:, 0] ** 2).mean())),
                "stray_without_winds": float(np.sqrt(((pairs[:, 0] - pairs[:, 1]) ** 2).mean())),
                "correlation": correlation(*pairs.T),
            }
    return result


def pressure_departures(patterns):
    """Pressure of three reanalyses and of their mean less that of the mean of the runs, departures from 2003-2018."""
    observed = dict(zip(REANALYSES, in_parallel(pressure_of, REANALYSES, workers=3)))
    model = departures_of_fields(patterns.mean(0)[SINCE_2003], LATE_MONTHS)
    result = {
        name: departures_of_fields(pattern(pressure), LATE_MONTHS) - model
        for name, pressure in observed.items()
    }
    result["mean"] = sum(result.values()) / len(REANALYSES)
    return result


def winds_of_the_planet(patterns, pressure, planet, sunlight, skill):
    """Test on the months of 2003-2018, then the part of the winds since 2019, for one belt.

    PLANET is what the satellites show beyond the mean of the runs, by month since 2003.
    """
    base = in_base(LATE_MONTHS)
    differences = less_the_others(patterns)
    coefficients = fit_by_month(differences, less_the_others(sunlight), [skill["penalty"]])[0]
    halves = [
        fit_by_month(less_the_others(patterns[part]), less_the_others(sunlight[part]), [skill["penalty"]])[0]
        for part in (slice(0, 5), slice(5, 10))
    ]
    result, series = {}, {"surplus": planet}
    for name, departure in pressure.items():
        winds = predict_by_month(departure, coefficients, LATE_CALENDAR)
        series[f"winds, {name}"] = winds
        entry = {
            "correlation_months": correlation(planet[base], winds[base]),
            "slope_months": float(np.polyfit(winds[base], planet[base], 1)[0]),
            "correlation_twelve_months": correlation(
                without_line(twelve(planet[base])), without_line(twelve(winds[base]))
            ),
        }
        for label, line in (("line", True), ("no_line", False)):
            whole, part, left = (
                window_excess(pd.Series(values, LATE_MONTHS), WINDOWS, line=line)
                for values in (planet, winds, planet - winds)
            )
            entry[label] = {
                window: {
                    "surplus": list(whole[window][:2]),
                    "winds": part[window][0],
                    "without_winds": list(left[window][:2]),
                    "weather_not_seen": Z90 * skill["windows"][label][window]["stray_without_winds"],
                }
                for window in WINDOWS
            }
        entry["winds_2019_2023_from_half_of_the_runs"] = [
            window_excess(
                pd.Series(predict_by_month(departure, half, LATE_CALENDAR), LATE_MONTHS),
                {"late": WINDOWS["2019-2023"]},
            )["late"][0]
            for half in halves
        ]
        result[name] = entry
    return result, series


def winds():
    patterns, runs = pattern_of_runs(), sunlight_of_runs()
    months, boxes = absorbed_boxes()
    boxes = boxes[[list(months).index(month) for month in LATE_MONTHS]]
    skills, planet, columns = {}, {}, {}
    pressure = pressure_departures(patterns)
    for belt, rows in BELTS.items():
        sunlight = in_belt(runs, rows)
        with threadpool_limits(THREADS):
            skills[belt] = skill_in_runs(patterns, sunlight)
        observed = departures_of_fields(in_belt(boxes, rows), LATE_MONTHS)
        modelled = departures_of_fields(sunlight.mean(0)[SINCE_2003], LATE_MONTHS)
        planet[belt], series = winds_of_the_planet(
            patterns, pressure, observed - modelled, sunlight, skills[belt]
        )
        columns |= {f"{belt} {name}": values for name, values in series.items()}
        told, seen = skills[belt], planet[belt]["mean"]
        late = seen["line"]["2019-2023"]
        print(
            f"  {belt:10s} left-out runs: correlation {told['correlation_months']:.2f} (months), "
            f"{100 * told['share_of_variance']:.0f} % of the yearly variance; planet 2003-2018: "
            f"{seen['correlation_months']:.2f}, slope {seen['slope_months']:.2f}; 2019-2023: surplus "
            f"{late['surplus'][0]:+.2f}, winds {late['winds']:+.2f}, without winds {late['without_winds'][0]:+.2f} "
            f"± {late['without_winds'][1]:.2f}",
            flush=True,
        )
    write_json(FOLDER, "skill_in_runs", skills)
    write_json(FOLDER, "planet", planet)
    pd.DataFrame(columns, LATE_MONTHS).round(4).to_csv(RESULTS / FOLDER / "months.csv")


# --- map ----------------------------------------------------------------------------------------------------------------

MAP_LATITUDES = LATITUDES[WITHIN_60]
BOX_LATITUDE = np.repeat(MAP_LATITUDES, 72)  # latitude of every box between 60 S and 60 N
BOX_SHARE = ROW_SHARE[WITHIN_60].repeat(72) / 72  # share of the globe of every box
IN_TROPICS = np.abs(BOX_LATITUDE) < 30


def fit_all_boxes(patterns, sunlight, penalties):
    """`fit_by_month` for all boxes at once: (penalty, month, predictor, box)."""
    result = np.empty((len(penalties), 12, 432, sunlight.shape[-1]), "f4")
    for month in range(12):
        season = np.isin(CALENDAR, [(month - 1) % 12, month, (month + 1) % 12])
        x = patterns[:, season].reshape(-1, 432)
        y = sunlight[:, season].reshape(-1, sunlight.shape[-1])
        eigenvalues, vectors = np.linalg.eigh(x.T @ x)
        projected = vectors.T @ (x.T @ y)
        for i, penalty in enumerate(penalties):
            result[i, month] = vectors @ (projected / (eigenvalues + penalty * eigenvalues.mean())[:, None])
    return result


def predict_all_boxes(patterns, coefficients, calendar):
    return np.stack([patterns[i] @ coefficients[month] for i, month in enumerate(calendar)])


def without_line_of_base(fields):
    """Monthly departures less the straight line of 2003-2018 of every box."""
    base = in_base(LATE_MONTHS)
    steps = np.arange(len(LATE_MONTHS), dtype=float)
    steps -= steps[base].mean()
    return fields - np.outer(steps, steps[base] @ fields[base] / (steps[base] ** 2).sum())


def calendar_years(fields):
    return fields.reshape(-1, 12, fields.shape[-1]).mean(1)


def mean_of_years(fields, first, last):
    years = np.array([int(month[:4]) for month in LATE_MONTHS])
    return fields[(years >= first) & (years <= last)].mean(0)


def agreement_in_tropics(a, b):
    """Area-weighted correlation of two maps on boxes of 10 degrees between 30 S and 30 N."""

    def coarse(field):
        shape = (12, 2, 36, 2)
        area = BOX_SHARE.reshape(shape).sum((1, 3))
        return ((field * BOX_SHARE).reshape(shape).sum((1, 3)) / area)[3:9].ravel()

    weights = BOX_SHARE.reshape(12, 2, 36, 2).sum((1, 3))[3:9].ravel()
    a, b = (values - values @ weights / weights.sum() for values in (coarse(a), coarse(b)))
    return float((a * b) @ weights / np.sqrt(((a**2) @ weights) * ((b**2) @ weights)))


def sunlight_left_by_box():
    """What the satellites show beyond the mean of the runs, box by box, with the part of the winds taken out.

    Returns monthly departures of the planet and of every run in its place, with the weather left in and taken out, and
    the skill of the pressure for the yearly values of a box of the tropics.
    """
    penalties = (0.03, 0.1, 0.3, 1.0, 3.0)
    patterns = pattern_of_runs()
    sunlight = sunlight_of_runs()[:, :, WITHIN_60].reshape(RUNS, len(MONTHS), -1)
    told = np.empty((len(penalties), *sunlight.shape), "f4")
    truth = np.empty(sunlight.shape, "f4")
    for run in range(RUNS):
        fits = fit_all_boxes(less_the_others(patterns, run), less_the_others(sunlight, run), penalties)
        own_pattern = one_run_less_the_others(patterns, run)
        truth[run] = one_run_less_the_others(sunlight, run)
        told[:, run] = [predict_all_boxes(own_pattern, coefficients, CALENDAR) for coefficients in fits]

    weights = BOX_SHARE * IN_TROPICS

    def mean_square(fields):
        return float(
            np.mean([(calendar_years(run) ** 2).mean(0) @ weights for run in fields]) / weights.sum()
        )

    errors = [
        float(
            np.mean(
                [
                    ((calendar_years(truth[run]) - calendar_years(guess[run])) ** 2).mean(0) @ weights
                    for run in range(RUNS)
                ]
            )
            / weights.sum()
        )
        for guess in told
    ]
    best = int(np.argmin(errors))
    coefficients = fit_all_boxes(less_the_others(patterns), less_the_others(sunlight), penalties)[best]

    pressure = pressure_departures(patterns)["mean"]
    months, boxes = absorbed_boxes()
    boxes = boxes[[list(months).index(month) for month in LATE_MONTHS]][:, WITHIN_60].reshape(
        len(LATE_MONTHS), -1
    )
    planet = departures_of_fields(boxes, LATE_MONTHS)
    planet = planet - departures_of_fields(sunlight.mean(0)[SINCE_2003], LATE_MONTHS)
    part_of_winds = predict_all_boxes(pressure, coefficients, LATE_CALENDAR)
    base = in_base(LATE_MONTHS)
    single = [
        np.corrcoef(planet[base, box], part_of_winds[base, box])[0, 1] for box in range(planet.shape[1])
    ]
    slope = (part_of_winds[base] * planet[base]).sum(0) / (part_of_winds[base] ** 2).sum(0)
    skill = {
        "penalty": penalties[best],
        "share_of_yearly_variance_of_a_box": 1 - errors[best] / mean_square(truth),
        "planet_2003_2018": {
            "median_correlation_months": float(np.median(np.array(single)[IN_TROPICS])),
            "mean_slope": float((slope * BOX_SHARE)[IN_TROPICS].sum() / BOX_SHARE[IN_TROPICS].sum()),
        },
    }
    late = {
        "planet_with_weather": planet,
        "planet": planet - part_of_winds,
        "runs_with_weather": np.stack(
            [departures_of_fields(truth[run][SINCE_2003], LATE_MONTHS) for run in range(RUNS)]
        ),
        "runs": np.stack(
            [
                departures_of_fields(truth[run][SINCE_2003] - told[best, run][SINCE_2003], LATE_MONTHS)
                for run in range(RUNS)
            ]
        ),
    }
    return late, skill


def map_of_what_is_left():
    with threadpool_limits(THREADS):
        left, result = sunlight_left_by_box()
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez(
        WORK / "sunlight_left.npz",
        months=LATE_MONTHS,
        **{k: v.astype("f4") for k, v in left.items()},
    )

    treatments = {"no_line": lambda fields: fields, "line": without_line_of_base}
    maps, result["two_periods"], result["sectors"] = {}, {}, {}
    for name, planet, runs in (
        ("winds_out", left["planet"], left["runs"]),
        ("with_weather", left["planet_with_weather"], left["runs_with_weather"]),
    ):
        for label, treat in treatments.items():

            def periods_agree(fields):
                fields = treat(fields)
                return agreement_in_tropics(
                    mean_of_years(fields, 2019, 2021), mean_of_years(fields, 2022, 2023)
                )

            maps[f"{name}_{label}"] = mean_of_years(treat(planet), 2019, 2023)
            maps[f"{name}_{label}_scatter_of_a_run"] = np.sqrt(
                np.mean([mean_of_years(treat(run), 2019, 2023) ** 2 for run in runs], 0)
            )
            result["two_periods"][f"{name}_{label}"] = {
                "planet": periods_agree(planet),
                "runs": sorted(periods_agree(run) for run in runs),
            }
    for sector, inside in tropical_sectors().items():
        inside = inside[WITHIN_60].ravel()
        entry = {"share_of_the_globe": float(BOX_SHARE[inside].sum())}
        for label, treat in treatments.items():
            strays = [
                (mean_of_years(treat(run), 2019, 2023) * BOX_SHARE)[inside].sum() for run in left["runs"]
            ]
            value = float((maps[f"winds_out_{label}"] * BOX_SHARE)[inside].sum())
            entry[label] = [value, Z90 * float(np.sqrt(np.mean(np.square(strays))))]
        result["sectors"][sector] = entry
    np.savez(
        RESULTS / FOLDER / "map.npz",
        latitude=MAP_LATITUDES,
        **{name: field.reshape(24, 72).astype("f4") for name, field in maps.items()},
    )
    write_json(FOLDER, "map", result)
    print(
        f"  the pressure tells {100 * result['share_of_yearly_variance_of_a_box']:.0f} % of the yearly variance of a "
        "box in the tropics (left-out runs)"
    )


# --- storms -------------------------------------------------------------------------------------------------------------

BEFORE, AFTER = (2014, 2018), (2019, 2023)
STORM_MONTHS = MONTHS[MONTHS >= "2014-01"]  # 2013, the first year of X-SHiELD, is left out as spin-up
STORM_CALENDAR = CALENDAR[MONTHS >= "2014-01"]


def change(values):
    """Mean of 2019-2023 less that of 2014-2018."""
    years = np.array([int(month[:4]) for month in STORM_MONTHS])
    late = (years >= AFTER[0]) & (years <= AFTER[1])
    early = (years >= BEFORE[0]) & (years <= BEFORE[1])
    return float(values[late].mean() - values[early].mean())


def from_early_means(values):
    """Departures from the calendar means of 2014-2018."""
    return departures_of_fields(values, STORM_MONTHS, ("2014-01", "2018-12"))


def by_year(values):
    return dict(zip(range(2014, 2024), values.reshape(-1, 12).mean(1).round(3).tolist()))


def x_shield(variable):
    data = np.load(OVER_OBSERVED_OCEAN / f"xshield_{variable}.npz")
    months = list(data["months"].astype(str))
    return data["boxes"].astype("f8")[[months.index(month) for month in STORM_MONTHS]]


class LowBoxes:
    """Pressure over sea and low land, where the surface pressure of X-SHiELD moves as the pressure at sea level does."""

    def __init__(self, surface_pressure):
        self.low = surface_pressure.mean(0) > 985
        self.chosen = (self.low[WITHIN_60].reshape(12, 2, 36, 2).mean((1, 3)) >= 0.5).ravel()
        self.weights = np.repeat(np.cos(np.deg2rad(PRESSURE_ROWS)), 36)[self.chosen]

    def _pattern(self, values):
        level = (values @ self.weights)[..., None] / self.weights.sum()
        return (values - level) * np.sqrt(self.weights)

    def from_five_degrees(self, pressure):
        weights = np.cos(np.deg2rad(MAP_LATITUDES))[:, None]
        values = np.where(self.low, pressure, np.nan)[..., WITHIN_60, :]
        known = np.isfinite(values)
        shape = (*values.shape[:-2], 12, 2, 36, 2)
        summed = (np.nan_to_num(values) * weights).reshape(shape).sum((-3, -1))
        area = (known * weights).reshape(shape).sum((-3, -1))
        return self._pattern(
            (summed / np.maximum(area, 1e-9)).reshape(*values.shape[:-2], 432)[..., self.chosen]
        )

    def from_ten_degrees(self, pressure):
        return self._pattern(pressure.reshape(len(pressure), 432)[:, self.chosen])


def storms():
    """Change from 2014-2018 to 2019-2023 against the ECMWF runs, the winds taken out: planet and X-SHiELD."""
    in_period = MONTHS >= "2014-01"
    surface_pressure = x_shield("PRESsfc") / 100
    reflected = x_shield("USWRFtoa")
    low = LowBoxes(surface_pressure)
    patterns = low.from_five_degrees(
        np.load(OVER_OBSERVED_OCEAN / "ifsruns_avg_msl.npz")["boxes"].astype("f8") / 100
    )
    pattern_x_shield = from_early_means(low.from_five_degrees(surface_pressure))
    pattern_runs = from_early_means(patterns.mean(0)[in_period])
    since_2014 = LATE_MONTHS >= "2014-01"
    pattern_planet = (
        sum(from_early_means(low.from_ten_degrees(pressure_of(name))[since_2014]) for name in REANALYSES) / 3
    )
    runs = sunlight_of_runs()
    months, boxes = absorbed_boxes()
    boxes = boxes[[list(months).index(month) for month in STORM_MONTHS]]
    skill = read_json(FOLDER, "skill_in_runs")

    result = {"boxes_of_pressure": int(low.chosen.sum())}
    for belt, rows in BELTS.items():
        sunlight = in_belt(runs, rows)
        penalty = [skill[belt]["penalty"]]
        coefficients = fit_by_month(less_the_others(patterns), less_the_others(sunlight), penalty)[0]
        strays = []
        for run in range(RUNS):
            own = fit_by_month(less_the_others(patterns, run), less_the_others(sunlight, run), penalty)[0]
            stray = one_run_less_the_others(sunlight, run)
            told = predict_by_month(one_run_less_the_others(patterns, run), own)
            strays.append([change(stray[in_period]), change((stray - told)[in_period])])
        spread = np.sqrt((np.array(strays) ** 2).mean(0))
        ensemble = from_early_means(sunlight.mean(0)[in_period])
        entry = {
            "sd_of_a_run": {"with_weather": float(spread[0]), "winds_out": float(spread[1])},
            "own_change_of_the_runs": change(ensemble),
        }
        yearly_values = {"ECMWF": ensemble}
        for name, field, pressure in (
            ("X-SHiELD", -reflected, pattern_x_shield),
            ("planet", boxes, pattern_planet),
        ):
            own = from_early_means(in_belt(field, rows))
            yearly_values[name] = own
            difference = own - ensemble
            part_of_winds = predict_by_month(pressure - pattern_runs, coefficients, STORM_CALENDAR)
            entry[name] = {
                "difference": change(difference),
                "winds": change(part_of_winds),
                "winds_out": change(difference - part_of_winds),
                "correlation_with_winds_months": correlation(difference, part_of_winds),
                "slope_on_winds": float(np.polyfit(part_of_winds, difference, 1)[0]),
                "by_year": by_year(difference),
                "by_year_winds_out": by_year(difference - part_of_winds),
                "own_change": change(own),
            }
        means = {name: values.reshape(-1, 12).mean(1) for name, values in yearly_values.items()}
        entry["correlation_of_years"] = {
            f"{a} and {b}": correlation(means[a], means[b])
            for a, b in (("X-SHiELD", "planet"), ("ECMWF", "planet"), ("X-SHiELD", "ECMWF"))
        }
        result[belt] = entry
        print(
            f"  {belt:10s} change to 2019-2023 beyond the ECMWF runs, winds out: planet "
            f"{entry['planet']['winds_out']:+.2f}, X-SHiELD {entry['X-SHiELD']['winds_out']:+.2f}"
        )
    write_json(FOLDER, "storms", result)


def storms_by_hour():
    """Light reflected by thick ice cloud of the tropics when only its hours change, and when its amount changes too.

    The cover of every class of ice content above 0.1 kg m-2 is held at its mean of 2003-2018 and its hours are left
    free. Reflection is cover times arriving sunlight of the hour times the albedo of the class less 0.1.
    """
    folder = RAW / "deutloff2026"
    arriving = xr.open_dataset(folder / "SW_in_daily_cycle.nc").SW_in.values.reshape(24, 10).mean(1)
    counts = xr.open_dataset(folder / "ccic_2d_monthly_all_weighted.nc")
    albedo = xr.open_dataset(folder / "binned_hc_albedo_iwp.nc").hc_albedo.values
    months = [str(time)[:7] for time in counts.time.values]
    # Month, hour, class of ice content
    cover = counts.hist.values / counts["size"].values[:, None, None] * 24
    thick = counts.iwp.values > 0.1
    weight = arriving[:, None] * (np.nan_to_num(np.nanmean(albedo, 1))[None] - 0.1) / 24
    base = in_base(months)
    daily = cover.mean(1, keepdims=True)
    usual = daily[base].mean(0)
    hours = np.where(daily > 0, cover / np.where(daily > 0, daily, 1), 0)

    result = {}
    for name, field in (("hours", hours * usual[None]), ("hours_and_amount", cover)):
        absorbed = -0.5 * (field * weight[None])[:, :, thick].sum(
            (1, 2)
        )  # half of the globe lies in the tropics
        series = pd.Series(absorbed, months)["2003-01":"2023-12"]
        result[name] = {
            label: {
                window: list(value[:2]) for window, value in window_excess(series, WINDOWS, line=line).items()
            }
            for label, line in (("line", True), ("no_line", False))
        }
        years = yearly(series)
        result[name]["trend_per_decade"] = float(np.polyfit(np.arange(len(years)), years, 1)[0] * 10)
    result["cover_of_thick_ice_cloud"] = float(usual[0][thick].sum())
    result["light_it_reflects_in_the_tropics"] = float(
        (cover[base] * weight[None])[:, :, thick].sum((1, 2)).mean()
    )
    write_json(FOLDER, "storms_by_hour", result)
    value = result["hours"]["no_line"]["2019-2023"]
    print(f"  storms by the hour, 2019-2023: {value[0]:+.3f} ± {value[1]:.3f} W m-2 of the globe")


STAGES = {"winds": winds, "map": map_of_what_is_left, "storms": storms, "hours": storms_by_hour}

if __name__ == "__main__":
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
