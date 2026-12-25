"""Is the relation between droplets and sunlight from place to place special to the years since 2019?

Over the boxes of the sea the change of the sunlight left by ocean and winds is regressed on the change of the logarithm of the
droplet number: for 2019-2021 less 2003-2018, for five blocks of three years within 2003-2018, and in runs of models in which
only the weather differs (Extended Data Fig. 6a; Supplementary Note 19).

Run analysis/00_prepare.py and analysis/06_winds_and_storms.py first.
Reads   work/{droplets,sunlight_left}.npz, data/extract/droplet_models, data/raw/era5_invariant (land mask)
Writes  results/supporting/droplets/ordinary_years.json
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sunlight import droplet_models as models
from sunlight import droplets
from sunlight.paths import WORK, store

REGIONS = ("tropical seas", "all seas 60 S-60 N")
LAST_YEAR = {"Aqua": 2021, "Terra": 2020}
BASE_YEARS = 16  # 2003-2018


def from_place_to_place(change_of_droplets, change_of_sunlight, inside, weights):
    """Slope of sunlight on ln N over the boxes, scatter of both, and their correlation."""
    x, y = change_of_droplets, change_of_sunlight
    inside = inside & np.isfinite(x) & np.isfinite(y)
    share = weights[inside] / weights[inside].sum()
    a, b = (values[inside] - (values[inside] * share).sum() for values in (x, y))
    sizes = [float(np.sqrt((values**2 * share).sum())) for values in (a, b)]
    return {
        "slope": float(droplets.regress([x], y, inside, weights)[1]),
        "scatter_ln_N": sizes[0],
        "scatter_sunlight": sizes[1],
        "correlation": float((a * b * share).sum() / (sizes[0] * sizes[1])),
    }


def by_year(months, values, last):
    """Yearly means of departures from the calendar means of 2003-2018, from 2003 to LAST."""
    calendar = np.array([int(month[5:]) - 1 for month in months])
    base = (months >= "2003-01") & (months <= "2018-12")
    usual = np.stack([np.nanmean(values[base & (calendar == k)], 0) for k in range(12)])
    values = values - usual[calendar]
    years = np.array([int(month[:4]) for month in months])
    return np.stack([np.nanmean(values[years == year], 0) for year in range(2003, last + 1)])


def without_line(years):
    """Less the straight line of 2003-2018 of every box."""
    time = np.arange(len(years)) - (BASE_YEARS - 1) / 2
    base = years[:BASE_YEARS]
    slope = (time[:BASE_YEARS, None] * (base - base.mean(0))).sum(0) / (time[:BASE_YEARS] ** 2).sum()
    return years - base.mean(0) - np.outer(time, slope)


def satellites(weights, regions):
    """Satellites from place to place: the years since 2019 less 2003-2018, and blocks of ordinary years less
    the other ones.
    """
    left = np.load(WORK / "sunlight_left.npz")
    months = left["months"].astype(str)
    result = {}
    for satellite, last in LAST_YEAR.items():
        number = by_year(*droplets.months_of_number(satellite), last)
        chosen = (months >= "2003-01") & (months <= f"{last}-12")
        for label, field in (("weather left in", "planet_with_weather"), ("winds taken out", "planet")):
            sunlight = by_year(months[chosen], left[field].astype("f8")[chosen], last)
            for line, use in (("no line", lambda years: years), ("line off", without_line)):
                x, y = use(number), use(sunlight)
                n = np.arange(len(x))
                for region in REGIONS:

                    def contrast(late, early):
                        changes = (values[late].mean(0) - values[early].mean(0) for values in (x, y))
                        return from_place_to_place(*changes, regions[region], weights)

                    blocks = [(n >= first) & (n < first + 3) for first in range(0, 15, 3)]
                    base = n < BASE_YEARS
                    result[f"{satellite}, {label}, {line}, {region}"] = {
                        f"2019-{last}": contrast(~base, base),
                        "blocks of 2003-2018": [contrast(block, base & ~block) for block in blocks],
                    }
    return result


def since_2019(months, values):
    """Mean of 2019-2021 less the mean of 2003-2018 on every box, calendar months with equal weight."""
    late = (months >= "2019-01") & (months <= "2021-12")
    base = (months >= "2003-01") & (months <= "2018-12")
    means = [models.calendar_means(months[period], values[period]).mean(0) for period in (late, base)]
    return means[0] - means[1]


def weather_alone(weights, seas):
    """Runs of one model over one ocean, each less the mean of the others; and unchanged runs, three years
    less sixteen.
    """
    files = models.catalogue()
    number, sunlight = [], []
    for model, variant in models.runs_over_observed_ocean(files):
        if model != "MRI-ESM3-4":
            continue
        counted = models.droplet_logarithms(files, model, "amip", weights, seas, variant)[0]
        number.append(since_2019(*counted[models.AS_COUNTED]))
        months, reflected = models.run(files, model, "amip", "rsut", variant)
        sunlight.append(-since_2019(months, reflected["sea"]))
    number, sunlight = np.stack(number), np.stack(sunlight)
    runs = len(number)
    scale = np.sqrt((runs - 1) / runs)

    def stray(values, i):
        return (values[i] - np.delete(values, i, 0).mean(0)) * scale

    result = {
        "MRI-ESM3-4 over the observed ocean, 2019-2021 less 2003-2018": [
            from_place_to_place(stray(number, i), stray(sunlight, i), seas, weights) for i in range(runs)
        ]
    }
    for model in ("UKESM1-0-LL", "MRI-ESM2-0", "MIROC6"):
        counted = models.droplet_logarithms(files, model, "piClim-control", weights, seas)[0]
        a = yearly_departures(*counted[models.AS_COUNTED])
        months, reflected = models.run(files, model, "piClim-control", "rsut")
        b = yearly_departures(months, -reflected["sea"])
        result[f"{model}, unchanged air and ocean, three years less sixteen"] = [
            from_place_to_place(
                *(years[i : i + 3].mean(0) - years[i + 3 : i + 19].mean(0) for years in (a, b)), seas, weights
            )
            for i in range(0, len(a) - 19, 3)
        ]
    return result


def yearly_departures(months, values):
    """Yearly means of departures from the calendar means of all years."""
    usual = models.calendar_means(months, values)
    values = values - usual[[int(month[5:]) - 1 for month in months]]
    years = np.array([int(month[:4]) for month in months])
    return np.stack([np.nanmean(values[years == year], 0) for year in np.unique(years)])


def main():
    weights, regions = droplets.seas()
    store(
        "droplets/ordinary_years",
        {
            "satellites": satellites(weights, regions),
            "models, weather alone": weather_alone(weights, regions["tropical seas"]),
        },
    )


if __name__ == "__main__":
    main()
