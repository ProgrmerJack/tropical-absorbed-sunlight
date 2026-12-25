"""What does a lost droplet let in, in nature? Known changes of sulphur as the cause (Extended Data Fig. 6b; Note 23).

  man_made   trends of 2005-2018 of droplets and of the sunlight left by ocean and winds, over the places by their exposure to
             man-made sulphate, in which no cloud enters -> man_made_sulphur
  plumes     the seas under the plumes of Kilauea (quiet from September 2018) and Ambrym (quiet from 2019), less the other sea
             boxes of the same latitudes -> sulphur_and_plumes
  brightness the direct effect alone, from the brightness of the clouds -> brightness_alone

Run analysis/00_prepare.py and analysis/06_winds_and_storms.py first.
Reads   work/{droplets,sunlight_left,plumes}.npz, data/raw/{so2_catalogue,era5_invariant}, data/extract/myd08_m3, CERES EBAF
Writes  results/supporting/droplets/*.json
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sunlight import droplets, sulphate
from sunlight.droplets import BOX_LATITUDE, BOX_LONGITUDE, regress, turned
from sunlight.months import decimal_year
from sunlight.paths import WORK, store
from sunlight.statistics import Z90

YEARS = np.arange(2005, 2024)


def root_mean_square(values):
    """Root of the weighted mean square."""
    return float(np.sqrt(np.mean(np.square(values))))


def left_sunlight():
    """Middle of every month as a year, sunlight left for the planet, and for ten runs in its place."""
    left = np.load(WORK / "sunlight_left.npz")
    return decimal_year(left["months"].astype(str)), left["planet"].astype("f8"), left["runs"].astype("f8")


# --- man-made sulphur ---------------------------------------------------------------------------------------


def trend(values, time):
    """Trend of 2005-2018 per decade of every box; half of the values are needed."""
    chosen = (time >= 2005) & (time < 2019)
    x, y = time[chosen] - time[chosen].mean(), values[chosen]
    known = np.isfinite(y)
    slope = np.nansum(x[:, None] * y, 0) / np.maximum((x[:, None] ** 2 * known).sum(0), 1e-9)
    return np.where(known.mean(0) > 0.5, 10 * slope, np.nan)


def man_made():
    """Trends of 2005-2018 from place to place: droplet number and sunlight against the change of man-made
    sulphate.
    """
    weights, regions = droplets.seas()
    sea = regions["all seas 60 S-60 N"]
    north_pacific = (BOX_LATITUDE > 10) & (BOX_LONGITUDE > 110) & (BOX_LONGITUDE < 250)
    places = {
        "all seas 60 S-60 N": sea,
        "tropical sea": sea & (np.abs(BOX_LATITUDE) < 30),
        "sea 0-60 N": sea & (BOX_LATITUDE > 0),
        "sea 0-60 S": sea & (BOX_LATITUDE < 0),
        "without the northern Pacific": sea & ~north_pacific,
    }
    exposure = {kind: trend(field, YEARS + 0.5) for kind, field in sulphate.exposure(YEARS).items()}
    time, planet, runs = left_sunlight()
    sunlight = trend(planet, time)
    strays = [trend(run, time) for run in runs]
    number = {}
    for satellite in ("Aqua", "Terra"):
        months, values = droplets.months_of_number(satellite)
        number[satellite] = trend(values, decimal_year(months))

    result = {}
    for place, inside in places.items():
        inside = inside & np.isfinite(number["Aqua"]) & np.isfinite(number["Terra"])

        def slope(field, on):
            return float(regress([field], on, inside, weights)[1])

        direct = slope(exposure["man-made"], sunlight)
        shifted = [slope(turned(exposure["man-made"], k), sunlight) for k in range(3, 70)]
        result[place] = {
            "sunlight_on_exposure": direct,
            "runs": Z90 * root_mean_square([slope(exposure["man-made"], run) for run in strays]),
            "turned": Z90 * float(np.std(shifted)),
            "turned_as_strong": float(np.mean(np.array(shifted) <= direct)),
        }
        for satellite, change in number.items():
            for kinds in (("man-made",), ("man-made", "volcanoes")):

                def expected(fields):
                    factors = regress(fields, change, inside, weights)
                    return factors, factors[0] + sum(f * field for f, field in zip(factors[1:], fields))

                def agreement(field):
                    return float(np.corrcoef(field[inside], change[inside])[0, 1])

                fields = [exposure[kind] for kind in kinds]
                factors, through = expected(fields)
                chance = [
                    agreement(expected([turned(field, k) for field in fields])[1]) for k in range(4, 69, 2)
                ]
                result[place][f"{satellite}, {' and '.join(kinds)}"] = {
                    "droplets_on_exposure": [float(factor) for factor in factors[1:]],
                    "correlation": agreement(through),
                    "turned_as_good": float(np.mean(np.array(chance) >= agreement(through))),
                    "sunlight_per_ln_N": slope(through, sunlight),
                    "half_width_runs": Z90 * root_mean_square([slope(through, run) for run in strays]),
                    "direct": slope(change, sunlight),
                }
    store("droplets/man_made_sulphur", result)


# --- two plumes that ended ----------------------------------------------------------------------------------

BEFORE = (2009, 2018)
ENDED = {"Kilauea": (2018.66, 2020.9), "Ambrym": (2019, 2022)}


def plumes():
    """Droplet number and sunlight under the plumes of two volcanoes after they ended, less other seas of the
    same latitudes; the same with the plume moved around the globe.
    """
    weights, regions = droplets.seas()
    share, _ = droplets.sea_cells()
    sea = regions["all seas 60 S-60 N"]
    volcanoes = sulphate.exposure(YEARS)["volcanoes"]
    lost = volcanoes[(YEARS >= 2019) & (YEARS <= 2021)].mean(0) - volcanoes[YEARS <= 2017].mean(0)
    names, columns = list(sulphate.sources().name), sulphate.plumes()
    months, number = droplets.months_of_number("Aqua")
    time_of_number = decimal_year(months)
    time, planet, runs = left_sunlight()

    def change(values, time, after):
        early, late = ((time >= first) & (time < last) for first, last in (BEFORE, after))
        return np.nanmean((values - np.nanmean(values[early], 0))[late], 0)

    result = {}
    for volcano, after in ENDED.items():
        strength = np.where(share > 0.33, columns[names.index(volcano)], -1)
        under = np.zeros(1728, bool)
        under[np.argsort(-strength)[:10]] = True
        same_latitudes = np.isin(BOX_LATITUDE, np.unique(BOX_LATITUDE[under])) & sea
        little_lost = lost > np.quantile(lost[same_latitudes], 0.35)
        others = same_latitudes & ~under & little_lost

        def difference(values, inside=under, outside=others):
            means = []
            for places in (inside, outside):
                total = weights[places & np.isfinite(values)].sum()
                means.append(np.nansum((values * weights)[places]) / total)
            return float(means[0] - means[1])

        of_number = change(number, time_of_number, after)
        of_sunlight = change(planet, time, after)
        elsewhere = []
        for steps in range(1, 72):
            moved = turned(under, steps) & sea
            if moved.sum() >= 7 and not (moved & under).any():
                rest = same_latitudes & ~moved
                elsewhere.append([difference(field, moved, rest) for field in (of_number, of_sunlight)])
        elsewhere = np.array(elsewhere)
        fewer, brighter = difference(of_number), difference(of_sunlight)
        result[volcano] = {
            "boxes": [(float(BOX_LATITUDE[i]), float(BOX_LONGITUDE[i])) for i in np.where(under)[0]],
            "ln_N": fewer,
            "sunlight": brighter,
            "sunlight_half_width_runs": Z90
            * root_mean_square([difference(change(run, time, after)) for run in runs]),
            "turned_ln_N": [float(elsewhere[:, 0].mean()), float(elsewhere[:, 0].std())],
            "turned_sunlight": [float(elsewhere[:, 1].mean()), float(elsewhere[:, 1].std())],
            "turned_as_low": float((elsewhere[:, 0] <= fewer).mean()),
            "turned_as_bright": float((elsewhere[:, 1] >= brighter).mean()),
            "ratio": brighter / fewer,
        }
    store("droplets/sulphur_and_plumes", {"plumes": result})


# --- brightness of the clouds alone -------------------------------------------------------------------------


def brightness():
    """W m-2 of the place per unit of ln N, means over the seas."""
    weights, regions = droplets.seas()
    effect = droplets.brightness_per_logarithm()[0]
    result = {
        place: float((effect * weights)[inside].sum() / weights[inside].sum())
        for place, inside in regions.items()
    }
    store("droplets/brightness_alone", result)


STAGES = {"man_made": man_made, "plumes": plumes, "brightness": brightness}

if __name__ == "__main__":
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
