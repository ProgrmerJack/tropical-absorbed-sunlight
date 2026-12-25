"""Candidate causes of the surplus of the tropics, side by side (Fig. 4c).

Stages (all by default, in this order)
  volcanoes    volcanoes that fell quiet from 2017 to 2019: sunlight left by ocean and winds against the loss of sulphate
  vapour       drier air: water vapour over the tropical seas against the ECMWF model over the same ocean
  stability    temperature at 700 hPa above the tropics, reanalyses and models with the observed ocean
  models       what a lost droplet lets in: runs of one ocean with the air of 1850 and with today's particles
  counts       droplets over the seas by year, satellites and new models with the reported emissions
  since_2019   do the droplets leave their path in 2019 beyond the reported emissions?
  causes       all candidate causes together
Main text "No single cause is strong enough"; Methods "Droplets" and "Candidate causes"; Supplementary Notes 15, 20, 21
and 23.

Reads   work/droplets.npz, work/plumes.npz (script 00), work/sunlight_left.npz (script 06), data/extract/droplet_models,
        data/extract/{amip_ta_zonal,jra3q_tlev,m2_tlev,amip_longer}, data/raw/{era5_state_gdex,rss_vapor,so2_catalogue,
        era5_invariant}, CERES EBAF, results/winds_and_storms
Writes  results/droplets_and_causes/volcanoes.json, water_vapour.json, stability.json, lost_droplets_in_models.json,
        counts_by_year.json, since_2019.json, causes.json
Usage   python analysis/08_droplets_and_causes.py [STAGE ...]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sunlight import droplet_models as models
from sunlight import droplets
from sunlight.grids import LATITUDES, TROPICS
from sunlight.models import model_belt
from sunlight.months import BASE, departures, yearly
from sunlight.paths import OVER_OBSERVED_OCEAN, RAW, RESULTS, WORK, read_json, write_json
from sunlight.satellites import belt_parts_of_ceres, under_constant_sun
from sunlight.statistics import Z90, correlation, excess, without_line
from sunlight.sulphate import exposure
from sunlight.temperature import temperature_700hpa

FOLDER = "droplets_and_causes"

# --- volcanoes ----------------------------------------------------------------------------------------------------------


def volcanoes():
    """Regression, over the boxes of the tropical seas, of the sunlight left on the change of the exposure to volcanoes.

    Sunlight: 2019-2023 less 2005-2017 with the winds taken out. The half-width comes from maps of the exposure that are
    turned around the globe, and from single runs of the ECMWF model in the place of the planet.
    """
    left = np.load(WORK / "sunlight_left.npz")
    years = np.array([int(month[:4]) for month in left["months"].astype(str)])
    weights, regions = droplets.seas()
    share, _ = droplets.sea_cells()
    seas = regions["tropical seas"]
    area = weights / np.maximum(share, 1e-12)  # part of the globe of the whole box

    def change(fields):
        fields = fields.astype("f8")
        late, early = (years >= 2019) & (years <= 2023), (years >= 2005) & (years <= 2017)
        return fields[late].mean(0) - fields[early].mean(0)

    by_year = exposure(range(2005, 2024))["volcanoes"]
    lost = by_year[14:].mean(0) - by_year[:13].mean(0)
    on_the_globe = float((lost * weights).sum())
    result = {}
    for name, planet, runs in (
        ("winds_out", "planet", "runs"),
        ("with_weather", "planet_with_weather", "runs_with_weather"),
    ):
        observed = change(left[planet])

        def slope(sunlight, field):
            return float(droplets.regress([field], sunlight, seas, area)[1])

        value = slope(observed, lost)
        turned = [slope(observed, droplets.turned(lost, 2 * k)) for k in range(1, 36)]
        strays = [slope(change(run), lost) for run in left[runs]]
        result[name] = {
            "slope": value,
            "effect_on_the_globe": value * on_the_globe,
            "half_width_turned_maps": Z90 * float(np.std(turned)) * abs(on_the_globe),
            "half_width_runs": Z90 * float(np.sqrt(np.mean(np.square(strays)))) * abs(on_the_globe),
            "share_of_turned_maps_as_large": float(
                np.mean(np.array(turned) * np.sign(on_the_globe) >= value * np.sign(on_the_globe))
            ),
        }
    write_json(FOLDER, "volcanoes", result)
    best = result["winds_out"]
    print(
        f"  volcanoes: {best['effect_on_the_globe']:+.2f} ± {best['half_width_turned_maps']:.2f} W m-2 of the globe"
    )


# --- drier air ----------------------------------------------------------------------------------------------------------

VAPOUR_WINDOWS = {
    "2019-2021": ("2019-01", "2021-12"),
    "2022-2023": ("2022-01", "2023-12"),
    "2019-2023": ("2019-01", "2023-12"),
}


def microwave_vapour():
    """Months from 1988, column of water vapour on boxes of 5 degrees, and the share of cells with a value."""
    data = xr.open_dataset(RAW / "rss_vapor" / "merged_vapor_1988-2025.nc", decode_times=False)
    data = data.assign_coords(longitude=data.longitude % 360).sortby("latitude").sortby("longitude")
    values = data.merged_vapor.transpose("time", "latitude", "longitude").values.astype("f8")
    values = np.where((values > 0) & (values < 90), values, np.nan)
    months = np.array([f"{int(t)}-{int(round((t % 1) * 12 + 0.5)):02d}" for t in data.time.values])
    cells = values.reshape(len(values), 36, 5, 72, 5)
    rows = np.cos(np.deg2rad(np.arange(-89.5, 90))).reshape(36, 5)[None, :, :, None, None]
    known = np.isfinite(cells)
    return months, np.nansum(cells * rows, (2, 4)) / (known * rows).sum((2, 4)), known.mean((2, 4))


def water_vapour():
    """Microwave record less the ECMWF runs over the tropical seas, per cent, and the sunlight that went with it."""
    months, observed, known = microwave_vapour()
    model = np.load(OVER_OBSERVED_OCEAN / "ifsfield_avg_tcwv.npz")
    model_months = list(model["months"].astype(str))
    period = [month for month in model_months if "2003-01" <= month <= "2023-12"]
    chosen = [list(months).index(month) for month in period]
    observed, known = observed[chosen], known[chosen]
    modelled = model["boxes"][[model_months.index(month) for month in period]].astype("f8")
    sea = (known.min(0) >= 0.96) & TROPICS[:, None]
    area = np.cos(np.deg2rad(LATITUDES))[:, None] * np.ones(72)

    def per_cent(fields):
        series = pd.Series((fields * area)[:, sea].sum(1) / area[sea].sum(), period)
        return 100 * departures(series) / float(series[: BASE[1]].mean())

    difference = per_cent(observed) - per_cent(modelled)
    result = {"boxes": int(sea.sum()), "difference_per_cent": excess(difference, VAPOUR_WINDOWS)}

    # Sunlight per per cent of vapour: common swings of 2003-2018 in the two differences from the same runs.
    reflected, arriving = belt_parts_of_ceres("tropics")
    beyond_model = (under_constant_sun(reflected, arriving) - model_belt("ifs", TROPICS)).dropna()
    both = pd.concat([difference, departures(beyond_model)], axis=1).dropna()[: BASE[1]]
    x, y = (without_line(both.iloc[:, k].rolling(12).mean().dropna()) for k in (0, 1))
    slope = float(x @ y / (x @ x))
    residual, n = y - slope * x, len(x) / 12
    half_width = Z90 * float(np.sqrt((residual @ residual) / (n - 2) / (x @ x / n) / n))
    result["sunlight_per_per_cent"] = {
        "slope": slope,
        "half_width": half_width,
        "correlation": correlation(x, y),
    }
    write_json(FOLDER, "water_vapour", result)
    late = result["difference_per_cent"]["line"]["2019-2023"]
    print(
        f"  water vapour less the ECMWF runs, 2019-2023: {late[0]:+.2f} ± {late[1]:.2f} %; "
        f"{slope:+.2f} ± {half_width:.2f} W m-2 per per cent"
    )


# --- stability of the air -----------------------------------------------------------------------------------------------


def stability():
    """Warming at 700 hPa from 2003-2018 to 2019-2021: three reanalyses, and models with the observed ocean."""
    observed, modelled = temperature_700hpa()

    def warming(series):
        return float(yearly(series)["2019":"2021"].mean() - yearly(series)["2003":"2018"].mean())

    complete = {name: run for name, run in modelled.items() if len(run) >= 228}
    result = {
        "reanalyses": {name: round(warming(series), 3) for name, series in observed.items()},
        "models": {name: round(warming(series), 3) for name, series in complete.items()},
    }
    write_json(FOLDER, "stability", result)
    seen, told = result["reanalyses"].values(), result["models"].values()
    print(
        f"  700 hPa, 2019-2021: reanalyses {min(seen):+.2f} to {max(seen):+.2f} K, "
        f"models {min(told):+.2f} to {max(told):+.2f} K"
    )


# --- what a lost droplet lets in ----------------------------------------------------------------------------------------

EARTH_1850, PARTICLES_TODAY = "piClim-control", "piClim-aer"
LARGEST_CHANGE = (
    2  # of ln(number); BCC-ESM1 stores the two runs in different units (a "change" of -27) and is left out
)


def yearly_maps(months, values):
    """Yearly means of departures from the calendar means, complete years only: {year: map}."""
    years = np.array([month[:4] for month in months])
    calendar = np.array([int(month[5:]) - 1 for month in months])
    values = values - models.calendar_means(months, values)[calendar]
    return {
        year: np.nanmean(values[years == year], 0) for year in np.unique(years) if (years == year).sum() == 12
    }


def lost_droplets_in_models():
    """Sunlight absorbed over the seas for each unit of ln(number) lost to particles, in runs with one ocean."""
    files = models.catalogue()
    weights, regions = droplets.seas()
    seas = regions["tropical seas"]
    result = {}
    for model in sorted(
        {entry["model"] for entry in files.values() if entry["experiment"] == PARTICLES_TODAY}
    ):
        flux = {
            (experiment, variable): models.run(files, model, experiment, variable)
            for experiment in (EARTH_1850, PARTICLES_TODAY)
            for variable in ("rsut", "rsutcs", "clt")
        }
        if any(run is None or len(run[0]) < 240 for run in flux.values()):
            continue

        def twelve(experiment, variable):
            months, values = flux[experiment, variable]
            return models.calendar_means(months, values["sea"])

        def change(variable):
            return twelve(PARTICLES_TODAY, variable) - twelve(EARTH_1850, variable)

        clear_share = 1 - (twelve(PARTICLES_TODAY, "clt") + twelve(EARTH_1850, "clt")) / 200
        absorbed = np.nanmean(-change("rsut"), 0)
        in_clouds = np.nanmean(-change("rsut") + clear_share * change("rsutcs"), 0)
        logarithms, notes = zip(
            *(
                models.droplet_logarithms(files, model, experiment, weights, seas)
                for experiment in (EARTH_1850, PARTICLES_TODAY)
            )
        )
        entry = {"notes": notes[0], "counts": {}}
        for kind in logarithms[0]:
            if kind not in logarithms[1]:
                continue
            old, new = (part[kind] for part in logarithms)
            lost = np.nanmean(models.calendar_means(*new) - models.calendar_means(*old), 0)
            if abs(np.nanmean(lost[seas])) > LARGEST_CHANGE:
                continue
            entry["counts"][kind] = {}
            for region, inside in regions.items():
                inside = inside & np.isfinite(lost) & np.isfinite(in_clouds)

                def mean(field):
                    return float((field * weights)[inside].sum() / weights[inside].sum())

                def weather(maps):
                    """90 % half-width of a single year from its scatter."""
                    means = [
                        (np.nan_to_num(field) * weights)[inside].sum() / weights[inside].sum()
                        for field in maps
                    ]
                    return Z90 * float(np.std(means, ddof=1))

                numbers = {
                    experiment: yearly_maps(*logarithms[k][kind])
                    for k, experiment in enumerate((EARTH_1850, PARTICLES_TODAY))
                }
                light = yearly_maps(flux[EARTH_1850, "rsut"][0], -flux[EARTH_1850, "rsut"][1]["sea"])
                shared = sorted(set(numbers[EARTH_1850]) & set(light))
                error_light = weather([light[year] for year in shared]) * np.sqrt(2 / 30)
                error_number = weather([numbers[EARTH_1850][year] for year in shared]) * np.sqrt(
                    1 / len(shared)
                    + 1
                    / len(
                        set(numbers[PARTICLES_TODAY])
                        & set(
                            yearly_maps(
                                flux[PARTICLES_TODAY, "rsut"][0], -flux[PARTICLES_TODAY, "rsut"][1]["sea"]
                            )
                        )
                    )
                )
                rate_in_clouds = mean(in_clouds) / mean(lost)
                entry["counts"][kind][region] = {
                    "change_of_ln_number": mean(lost),
                    "sunlight_per_unit": mean(absorbed) / mean(lost),
                    "sunlight_per_unit_in_clouds": rate_in_clouds,
                    "half_width_by_weather": abs(rate_in_clouds)
                    * float(np.hypot(error_light / mean(in_clouds), error_number / mean(lost))),
                }
        if entry["counts"]:
            result[model] = entry

    def of_tropical_seas(entry, kind, key):
        return entry["counts"][kind]["tropical seas"][key]

    counted = {name: entry for name, entry in result.items() if models.AS_COUNTED in entry["counts"]}
    summary = {
        "models": result,
        "known_cause": {
            name: of_tropical_seas(entry, models.AS_COUNTED, "sunlight_per_unit")
            for name, entry in counted.items()
        },
        "part_seen_by_a_satellite": {
            name: of_tropical_seas(entry, models.AS_COUNTED, "change_of_ln_number")
            / of_tropical_seas(entry, models.IN_THE_MODEL, "change_of_ln_number")
            for name, entry in counted.items()
            if models.IN_THE_MODEL in entry["counts"]
        },
        "tropical_seas_part_of_the_globe": float(weights[seas].sum()),
    }
    write_json(FOLDER, "lost_droplets_in_models", summary)
    print(
        "  sunlight per unit of ln(number), counted as a satellite counts:",
        {name: round(value, 1) for name, value in summary["known_cause"].items()},
        "W m-2 of the place",
    )


# --- droplets by year ---------------------------------------------------------------------------------------------------


def yearly_numbers(months, values, first_month, weights, regions):
    """ln(number) over every region by year, against the calendar means of FIRST_MONTH to 2018."""
    base = (months >= first_month) & (months <= "2018-12")
    calendar = np.array([int(month[5:]) - 1 for month in months])
    usual = np.stack([np.nanmean(values[base & (calendar == k)], 0) for k in range(12)])
    values = values - usual[calendar]
    years = np.array([int(month[:4]) for month in months])
    result = {}
    for region, inside in regions.items():
        known = np.isfinite(values) & inside
        mean = (np.nan_to_num(values) * weights * known).sum(1) / (weights * known).sum(1)
        counted = {y: (years == y) & (months >= first_month) for y in np.unique(years)}
        result[region] = {int(y): float(mean[k].mean()) for y, k in counted.items() if k.sum() >= 10}
    return result


def counts_by_year():
    """Satellites, and new models over the observed ocean with the reported emissions (three of them, to 2021)."""
    files = models.catalogue()
    weights, regions = droplets.seas()
    series = {name: droplets.months_of_number(name) for name in ("Aqua", "Terra", "Suomi NPP")}
    for model, variant in models.runs_over_observed_ocean(files):
        logarithms, _ = models.droplet_logarithms(
            files, model, "amip", weights, regions["tropical seas"], variant
        )
        for kind, (months, values) in logarithms.items():
            if months[0] <= "2003-01" and months[-1] >= "2021-12" and len(months) >= 228:
                counted = " (as a satellite counts)" if kind == models.AS_COUNTED else ""
                series[f"{model} {variant}{counted}"] = months, values
    result = {
        f"against {first} to 2018-12": {
            name: yearly_numbers(months, values, first, weights, regions)
            for name, (months, values) in series.items()
            if months[0] <= first
        }
        for first in ("2003-01", "2012-03")
    }
    write_json(FOLDER, "counts_by_year", result)
    print("  droplets by year:", ", ".join(series))


# --- beyond the reported emissions since 2019 ---------------------------------------------------------------------------

STUDENT = {4: 2.13, 5: 2.02, 14: 1.76, 15: 1.75}


def above_earlier_years(years, values, line, student=None):
    """Mean since 2019 above the mean (or the LINE) of the earlier years, and its 90 % half-width.

    The half-width holds the scatter of the single years, the error of the mean or line carried on, and the correlation
    from year to year.
    """
    years, values = np.asarray(years, float), np.asarray(values, float)
    before, since = years <= 2018, years >= 2019
    design = np.ones((before.sum(), 1))
    at = np.array([1.0])
    if line:
        design = np.c_[design, years[before] - years[before].mean()]
        at = np.array([1, years[since].mean() - years[before].mean()])
    fitted = np.linalg.lstsq(design, values[before], rcond=None)[0]
    residual = values[before] - design @ fitted
    freedom = int(before.sum() - design.shape[1])
    variance = float(residual @ residual) / freedom
    lag = max(float(np.corrcoef(residual[1:], residual[:-1])[0, 1]), 0)
    memory = max(1.0, (1 + lag) / (1 - min(lag, 0.6)))
    spread = variance * (memory / since.sum() + memory * float(at @ np.linalg.inv(design.T @ design) @ at))
    return {
        "per_cent": [
            float(values[since].mean() - at @ fitted),
            (student or STUDENT[freedom]) * float(np.sqrt(spread)),
        ],
        "scatter_of_a_year": float(np.sqrt(variance)),
        "line_per_decade": 10 * float(fitted[1]) if line else None,
    }


def model_name(run):
    return run.split()[0]


def mean_of_models(counts, region, years):
    """{model: {year: per cent}}, runs averaged, and the mean of the models."""
    runs = {}
    for name, by_region in counts.items():
        if name not in droplets.SATELLITES:
            values = {int(year): 100 * value for year, value in by_region[region].items()}
            runs.setdefault(model_name(name), []).append(values)
    result = {
        model: {year: float(np.mean([run[year] for run in group])) for year in years}
        for model, group in runs.items()
    }
    result["mean of three models"] = {
        year: float(np.mean([result[model][year] for model in runs])) for year in years
    }
    return result


def joined_after_2021():
    """Droplets of the tropical seas by Suomi NPP, and by NOAA-20 joined to it, per cent against March 2012-2018."""
    weights, regions = droplets.seas()
    series = {}
    for satellite in ("Suomi NPP", "NOAA-20"):
        months, values = droplets.stored(satellite)
        base = (
            (months >= "2012-03") & (months <= "2018-12")
            if satellite == "Suomi NPP"
            else np.ones(len(months), bool)
        )
        calendar = np.array([int(month[5:]) - 1 for month in months])
        values = (
            values - np.stack([np.nanmean(values[base & (calendar == k)], 0) for k in range(12)])[calendar]
        )
        known = np.isfinite(values) & regions["tropical seas"]
        mean = (np.nan_to_num(values) * weights * known).sum(1) / (weights * known).sum(1)
        series[satellite] = pd.Series(mean, months)
    offset = (series["Suomi NPP"] - series["NOAA-20"]).dropna().mean()
    earlier = 100 * yearly(series["Suomi NPP"])["2013":"2023"]
    later = 100 * yearly(series["NOAA-20"] + offset)["2019":"2025"]
    return {"Suomi NPP": earlier.to_dict(), "NOAA-20 joined": later.to_dict()}


def since_2019():
    """Satellites less models by year, above their mean and their line of 2003-2018, and as sunlight of the globe."""
    stored = read_json(FOLDER, "counts_by_year")["against 2003-01 to 2018-12"]
    known = read_json(FOLDER, "lost_droplets_in_models")
    area = known["tropical_seas_part_of_the_globe"]
    rates = [-value / 100 for value in known["known_cause"].values()]  # W m-2 of the place per per cent lost
    rate, rate_error = (min(rates) + max(rates)) / 2, (max(rates) - min(rates)) / 2
    years = range(2003, 2022)
    result = {"satellites_less_models": {}, "each_by_itself": {}, "after_2021": joined_after_2021()}
    for region in ("tropical seas", "seas 30-60 N"):
        by_model = mean_of_models(stored, region, years)
        for satellite in ("Aqua", "Terra"):
            counted = {
                int(year): 100 * value
                for year, value in stored[satellite][region].items()
                if int(year) <= 2021
            }
            for model, modelled in by_model.items():
                difference = {year: counted[year] - modelled[year] for year in counted}
                entry = {"years": difference}
                for name, line in (("above_mean", False), ("above_line", True)):
                    value = above_earlier_years(list(difference), list(difference.values()), line)
                    lost, width = value["per_cent"]
                    value["sunlight_of_the_globe"] = [
                        -lost * rate * area,
                        area * float(np.hypot(width * rate, lost * rate_error)),
                    ]
                    entry[name] = value
                result["satellites_less_models"][f"{satellite} less {model}, {region}"] = entry
    for region in ("tropical seas", "all seas 60 S-60 N", "seas 30-60 N", "seas 30-60 S"):
        modelled = mean_of_models(stored, region, years)["mean of three models"]
        entry = {
            "mean of three models": above_earlier_years(list(modelled), list(modelled.values()), True, 1.76)
        }
        for satellite, last in (("Aqua", 2021), ("Terra", 2020)):
            counted = {
                int(y): 100 * v for y, v in stored[satellite][region].items() if 2003 <= int(y) <= last
            }
            entry[satellite] = above_earlier_years(list(counted), list(counted.values()), True, 1.76)
        result["each_by_itself"][region] = entry
    write_json(FOLDER, "since_2019", result)
    for satellite in ("Aqua", "Terra"):
        entry = result["satellites_less_models"][f"{satellite} less mean of three models, tropical seas"][
            "above_line"
        ]
        print(
            f"  {satellite}: {{:+.1f}} ± {{:.1f}} % beyond the reported emissions".format(*entry["per_cent"]),
            "= {:+.2f} ± {:.2f} W m-2 of the globe".format(*entry["sunlight_of_the_globe"]),
        )


# --- all candidate causes -----------------------------------------------------------------------------------------------


def surplus_without_winds():
    """Surplus of the tropics, winds taken out: 2019-2023 above the line of 2003-2018, half-width from the single years."""
    table = pd.read_csv(RESULTS / "winds_and_storms" / "months.csv", index_col=0)
    years = yearly(table["tropics surplus"] - table["tropics winds, mean"])
    value, half_width = above_earlier_years(years.index.astype(float), years.values, True, student=1.761)[
        "per_cent"
    ]
    return value, half_width, value / (half_width / 1.761)


def causes():
    """What each candidate can give of the surplus, W m-2 of the globe, best value and 90 % half-width."""
    area = read_json(FOLDER, "lost_droplets_in_models")["tropical_seas_part_of_the_globe"]
    winds = read_json("winds_and_storms", "planet")["tropics"]["mean"]["line"]["2019-2023"]
    storms = read_json("winds_and_storms", "storms")["tropics"]["X-SHiELD"]
    hours = read_json("winds_and_storms", "storms_by_hour")["hours"]["no_line"]["2019-2023"]
    quiet = read_json(FOLDER, "volcanoes")["winds_out"]
    vapour = read_json(FOLDER, "water_vapour")
    warming = read_json(FOLDER, "stability")
    lost = read_json(FOLDER, "since_2019")["satellites_less_models"]

    by_year = [storms["by_year"][str(year)] for year in range(2014, 2024)]
    storms_half_width = Z90 * float(
        np.sqrt(np.var(by_year[:5], ddof=1) / 5 + np.var(by_year[5:], ddof=1) / 5)
    )

    drier, drier_error = vapour["difference_per_cent"]["line"]["2019-2023"]
    per_cent = vapour["sunlight_per_per_cent"]
    drier_half_width = float(np.hypot(drier * per_cent["half_width"], drier_error * per_cent["slope"]))

    # More warming above the sea than in the models holds low clouds: 1.5 to 2 W m-2 of the place per degree.
    seen, told = warming["reanalyses"].values(), warming["models"].values()
    lowest, highest = -(max(seen) - min(told)) * 2.0 * area, -(min(seen) - max(told)) * 1.5 * area

    def cleaner_air(satellite):
        name = f"{satellite} less mean of three models, tropical seas"
        return lost[name]["above_line"]["sunlight_of_the_globe"]

    candidates = [
        ("Winds", winds["winds"], winds["weather_not_seen"]),
        ("Storms unresolved by models", storms["winds_out"], storms_half_width),
        ("Storms shifted into the night", *hours),
        ("Volcanoes gone quiet", quiet["effect_on_the_globe"], quiet["half_width_turned_maps"]),
        ("Drier air", drier * per_cent["slope"], drier_half_width),
        ("Stability of the air", (lowest + highest) / 2, (highest - lowest) / 2),
        (
            "Newest instrument, 2023 only",
            0.05 / 5,
            0.075 / 5,
        ),  # half of 0.1 ± 0.15, in one of five years (Methods)
        ("Air cleaner than reported, by Aqua", *cleaner_air("Aqua")),
        ("Air cleaner than reported, by Terra", *cleaner_air("Terra")),
    ]
    counted_once = [candidate for candidate in candidates if not candidate[0].endswith("Terra")]
    together = [
        sum(value for _, value, _ in counted_once),
        float(np.sqrt(sum(half_width**2 for _, _, half_width in counted_once))),
    ]
    value, half_width, standard_errors = surplus_without_winds()
    result = {
        "surplus": [value, half_width],
        "surplus_in_standard_errors": standard_errors,
        "candidates": [
            {"name": name, "value": float(best), "half_width": float(width)}
            for name, best, width in candidates
        ],
        "all_together": together,
    }
    write_json(FOLDER, "causes", result)
    for name, best, width in candidates:
        print(f"  {name:36s} {best:+.2f} ± {width:.2f}")
    print(
        f"  all together {together[0]:+.2f} ± {together[1]:.2f}; the surplus {value:.2f} ± {half_width:.2f} W m-2"
    )


STAGES = {
    "volcanoes": volcanoes,
    "vapour": water_vapour,
    "stability": stability,
    "models": lost_droplets_in_models,
    "counts": counts_by_year,
    "since_2019": since_2019,
    "causes": causes,
}

if __name__ == "__main__":
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
