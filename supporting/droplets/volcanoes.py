"""Did the planet darken because its volcanoes fell quiet? Two further tests (Supplementary Note 23).

  regression   yearly droplet numbers and reflected light of the sea boxes on the exposure to volcanoes and to other sources of
               sulphur, with a level and a trend for every box and a level for every year; the error comes from false worlds in
               which the volcanoes are turned around the globe -> volcanoes
  downwind     one box downwind and one upwind of Hawaii and of Vanuatu, chosen from the winds alone, 2019-2021 less 2012-2017,
               and the same pair placed everywhere else over the tropical ocean -> volcanoes_downwind

Run analysis/00_prepare.py first.
Reads   work/{droplets,plumes}.npz, data/raw/{so2_catalogue,era5_invariant}, CERES EBAF,
        data/extract/{myd08_m3,cldprop_snpp,amip_maps_1deg}
Writes  results/supporting/droplets/*.json
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sunlight import droplets, sulphate
from sunlight.droplets import BOX_LATITUDE, RADIUS
from sunlight.parallel import in_parallel
from sunlight.paths import CERES, REDUCED, store
from sunlight.satellites import months_of
from sunlight.statistics import Z90, window_excess

YEARS = np.arange(2005, 2022)
BEFORE, AFTER = (2012, 2017), (2019, 2021)
TURNS = range(1, 36)  # steps of 10 degrees

# --- regression over all volcanoes --------------------------------------------------------------------------


def yearly(months, values):
    """Yearly means of departures from the calendar means of 2005-2017; ten months of a year are needed."""
    years = np.array([int(month[:4]) for month in months])
    calendar = np.array([int(month[5:]) for month in months])
    base = (years >= 2005) & (years <= 2017)
    usual = np.stack([np.nanmean(values[base & (calendar == k)], 0) for k in range(1, 13)])
    values = values - usual[calendar - 1]
    rows = []
    for year in YEARS:
        fields = values[years == year]
        enough = np.isfinite(fields).sum(0) >= 10
        rows.append(np.where(enough, np.nanmean(fields, 0), np.nan))
    return np.stack(rows)


def reflected_light():
    """Reflected sunlight of CERES by year on the sea boxes, and the same less the mean of the eight new
    models.
    """
    _, cells = droplets.sea_cells()
    record = xr.open_dataset(CERES)
    months = np.array(months_of(record))
    chosen = (months >= "2005-01") & (months <= "2021-12")
    fields = record.toa_sw_all_mon.values[chosen][:, 30:150].astype(float)
    planet = yearly(months[chosen], droplets.sea_boxes(fields, cells))
    runs = {}
    for path in sorted((REDUCED / "amip_maps_1deg").glob("*__rsut.nc")):
        with xr.open_dataset(path) as data:
            inside = np.isin(data.month.values.astype(str), months[chosen])
            fields = data.rsut.values[inside, 30:150].astype(float)
            model = data.attrs["model"]
        boxes = droplets.sea_boxes(fields, cells)
        runs.setdefault(model, []).append(yearly(months[chosen], boxes))
    return planet, planet - np.mean([np.mean(model, 0) for model in runs.values()], 0)


def without_levels(values, weights, known):
    """Without a level and a straight line for every box, and a level for every year."""
    values = np.where(known, values, np.nan)
    number = known.sum(0)
    time = np.where(known, (YEARS - YEARS.mean())[:, None] * 1.0, np.nan)
    time = time - np.nansum(time, 0) / number
    for _ in range(12):  # the three depend on each other where years are missing
        values = values - np.nansum(values, 0) / number
        values = values - time * np.nansum(values * time, 0) / np.nansum(time**2, 0)
        values = values - (np.nansum(values * weights, 1) / (known * weights).sum(1))[:, None]
    return np.where(known, values, 0.0)


def factor_of_volcanoes(values, exposure, weights, sea, years_needed=12):
    """Factors of the exposure to volcanoes and to other sources, and that of volcanoes in the false worlds."""
    known = np.isfinite(values)
    known = known & sea & (known.sum(0) >= years_needed)
    root = np.sqrt(weights)
    observed = (without_levels(values, weights, known) * root).ravel()
    others = (without_levels(exposure["man-made"], weights, known) * root).ravel()

    def factors(field):
        column = (without_levels(field, weights, known) * root).ravel()
        return np.linalg.lstsq(np.stack([column, others], 1), observed, rcond=None)[0]

    maps = exposure["volcanoes"].reshape(-1, 24, 72)
    false_worlds = [float(factors(np.roll(maps, 2 * k, 2).reshape(-1, 1728))[0]) for k in TURNS]
    return [float(factor) for factor in factors(exposure["volcanoes"])], false_worlds


def change(yearly_values):
    """Mean of the years after less the mean of the years before, for every box."""
    late, early = ((YEARS >= first) & (YEARS <= last) for first, last in (AFTER, BEFORE))
    return yearly_values[late].mean(0) - yearly_values[early].mean(0)


def regression():
    """How strongly droplet number and sunlight follow the sulphate of volcanoes and of other sources."""
    share, _ = droplets.sea_cells()
    rows = np.sin(np.deg2rad(BOX_LATITUDE + 2.5)) - np.sin(np.deg2rad(BOX_LATITUDE - 2.5))
    weights = rows * share / 144  # part of the globe that is sea in the box
    sea = share > 0.33
    exposure = sulphate.exposure(YEARS)
    lost = {kind: change(field) for kind, field in exposure.items()}
    result = {
        "exposure_change": {k: float((field * weights).sum() / weights.sum()) for k, field in lost.items()},
        "droplets": {},
        "sunlight": {},
    }

    def tested(values, years_needed=12):
        (volcanoes, others), false_worlds = factor_of_volcanoes(values, exposure, weights, sea, years_needed)
        return {
            "volcanoes": volcanoes,
            "others": others,
            "false_worlds": [float(np.mean(false_worlds)), float(np.std(false_worlds))],
            "as_large_in_false_worlds": float(np.mean(np.array(false_worlds) >= volcanoes)),
        }

    for satellite, years_needed in (("Aqua", 12), ("Suomi NPP", 8)):
        months, number = droplets.stored(satellite)
        chosen = months <= "2021-12"
        result["droplets"][satellite] = tested(yearly(months[chosen], number[chosen]), years_needed)

    planet, beyond_models = reflected_light()

    def on_the_globe(field):
        return float((field * weights).sum())

    for name, light in (("CERES minus models", beyond_models), ("CERES alone", planet)):
        entry = tested(light)
        entry["globe"] = on_the_globe(entry["volcanoes"] * lost["volcanoes"])
        entry["globe_half_width"] = abs(on_the_globe(Z90 * entry["false_worlds"][1] * lost["volcanoes"]))
        result["sunlight"][name] = entry

    brightness, cover = droplets.brightness_per_logarithm()
    aqua = result["droplets"]["Aqua"]
    result["through_droplets"] = {
        "volcanoes": on_the_globe(aqua["volcanoes"] * lost["volcanoes"] * brightness),
        "half_width": abs(on_the_globe(Z90 * aqua["false_worlds"][1] * lost["volcanoes"] * brightness)),
        "others": on_the_globe(aqua["others"] * lost["man-made"] * brightness),
        "liquid_cover": float((cover * weights).sum() / weights.sum()),
        "per_unit_ln_N": float((brightness * weights).sum() / weights.sum()),
    }
    store("droplets/volcanoes", result)


# --- downwind against upwind --------------------------------------------------------------------------------

PLACES = {  # latitudes, longitudes downwind, longitudes upwind
    "Hawaii (Kilauea)": ((12, 20), (178, 203), (208, 233)),
    "Vanuatu (Ambrym, Aoba)": ((-18, -8), (152, 168), (188, 204)),
}
INSTRUMENTS = {"MODIS-Aqua": "myd08_m3", "VIIRS Suomi NPP": "cldprop_snpp"}
BASE = ("2012-01", "2017-12")
THICKNESS_37 = "Cloud_Optical_Thickness_37_Liquid_Mean_Mean"


def number_within_40(path):
    """ln of the droplet number on cells of 1 degree between 40 S and 40 N; month."""
    with xr.open_dataset(path) as file:
        data = file.squeeze().sortby("lat")
        data = data.assign_coords(lon=data.lon % 360).sortby("lon").sel(lat=slice(-40, 40))
        depth, radius = (data[name].values.astype(float) for name in (THICKNESS_37, RADIUS["3.7"]))
    good = (depth > 0) & (depth < 150) & (radius > 3) & (radius < 40)
    depth, radius = (np.where(good, field, np.nan) for field in (depth, radius))
    return f"{path.stem[-6:-2]}-{path.stem[-2:]}", 0.5 * np.log(depth) - 2.5 * np.log(radius)


def downwind():
    """Droplet number downwind less upwind of single volcanoes in 2019-2021, against such pairs of boxes
    elsewhere.
    """
    cells = droplets.sea_cells()[1][20:100]
    weights = np.cos(np.deg2rad(np.arange(-39.5, 40)))[:, None] * cells
    result = {place: {} for place in PLACES}
    for instrument, folder in INSTRUMENTS.items():
        files = [
            path for path in sorted((REDUCED / folder).glob("*.nc")) if "201201" <= path.stem[-6:] <= "202112"
        ]
        rows = in_parallel(number_within_40, files, chunksize=8)
        months = [row[0] for row in rows]
        number = np.stack([row[1] for row in rows])

        def mean(south_north, west_east):
            i = np.arange(*south_north) + 40
            j = np.arange(*west_east) % 360
            weight, values = weights[np.ix_(i, j)], number[:, i][:, :, j]
            known = np.isfinite(values)
            means = (np.where(known, values, 0) * weight).sum((1, 2)) / (known * weight).sum((1, 2))
            return means, float(cells[np.ix_(i, j)].mean())

        def difference(south_north, down, up):
            """Downwind less upwind by month, and the smaller share of sea of the two boxes."""
            (a, sea_a), (b, sea_b) = mean(south_north, down), mean(south_north, up)
            return pd.Series(a - b, months), min(sea_a, sea_b)

        def fall(series):
            base = series[BASE[0] : BASE[1]]
            usual = base.groupby(base.index.str[5:]).mean().reindex(series.index.str[5:]).values
            return float((series - usual)["2019-01":"2021-12"].mean())

        def near(longitude, box, reach):
            return abs((longitude - box[0] + 180) % 360 - 180) < reach

        for place, (latitudes, down, up) in PLACES.items():
            series, _ = difference(latitudes, down, up)
            window = {"after": ("2019-01", "2021-12")}
            value, half_width, _ = window_excess(series, window, BASE, line=False)["after"]
            height, width, apart = latitudes[1] - latitudes[0], down[1] - down[0], up[0] - down[0]
            elsewhere = []
            for south in range(-36, 36 - height + 1, height):
                for west in range(0, 360, 10):
                    overlaps = any(
                        south < other[0][1]
                        and south + height > other[0][0]
                        and near(edge, other[1], max(width, other[1][1] - other[1][0]))
                        for other in PLACES.values()
                        for edge in (west, west + apart)
                    )
                    if overlaps:
                        continue
                    pair = (west, west + width), (west + apart, west + apart + width)
                    series, sea = difference((south, south + height), *pair)
                    if sea >= 0.7:
                        elsewhere.append(fall(series))
            elsewhere = np.array(elsewhere)
            result[place][instrument] = {
                "change_percent": float(100 * (np.exp(value) - 1)),
                "half_width": float(100 * half_width),
                "elsewhere": len(elsewhere),
                "as_large_elsewhere": int((elsewhere <= value).sum()),
                "spread_elsewhere": float(100 * elsewhere.std()),
            }
    store("droplets/volcanoes_downwind", result)


STAGES = {"regression": regression, "downwind": downwind}

if __name__ == "__main__":
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
