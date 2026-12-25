"""The droplet numbers of Terra and Aqua drift apart. Is the drift real, and which of the two is wrong? (Note 22)

  pairs      yearly difference of ln N between two satellites over the months that they share, with its trend
             -> satellites_against_each_other (Extended Data Fig. 6c)
  evenness   a real change of the clouds of the morning against those of the afternoon should be as patchy as real trends are;
             the drift of Terra against Aqua between tiles of 10 by 30 degrees -> evenness_of_the_drift

Run analysis/00_prepare.py first.
Reads   work/droplets.npz, data/raw/era5_invariant (land mask)
Writes  results/supporting/droplets/*.json
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sunlight import droplets
from sunlight.droplets import BOX_LATITUDE, BOX_LONGITUDE, QUANTITIES
from sunlight.paths import store
from sunlight.statistics import Z90

PAIRS = (
    ("Terra", "Aqua", 2003, 2020),
    ("Terra", "Aqua", 2012, 2020),
    ("Terra", "Suomi NPP", 2012, 2020),
    ("Aqua", "Suomi NPP", 2012, 2020),
    ("Aqua", "Suomi NPP", 2012, 2022),
    ("Terra", "NOAA-20", 2018, 2020),
    ("Aqua", "NOAA-20", 2018, 2022),
    ("Suomi NPP", "NOAA-20", 2018, 2023),
)
WIDER = 1.3  # the residuals of so few years hide a part of their correlation


def yearly(months, values, first, last):
    """Yearly means of the departures from the calendar means of all years, from the months that exist."""
    years = np.array([int(month[:4]) for month in months])
    chosen = (years >= first) & (years <= last)
    years, values = years[chosen], values[chosen]
    calendar = np.array([int(month[5:]) for month in months])[chosen]
    values = values - np.stack([np.nanmean(values[calendar == k], 0) for k in range(1, 13)])[calendar - 1]
    return np.arange(first, last + 1), np.stack(
        [np.nanmean(values[years == year], 0) for year in range(first, last + 1)]
    )


def difference(a, b, quantity):
    """Shared months of two satellites and the difference of ln N, or of a part of it, on the boxes."""
    (months_a, values_a), (months_b, values_b) = (droplets.stored(name, quantity) for name in (a, b))
    shared = np.array(sorted(set(months_a) & set(months_b)))
    return shared, values_a[np.searchsorted(months_a, shared)] - values_b[np.searchsorted(months_b, shared)]


def slope(years, values):
    """Least-squares slope per decade; the first axis is the year."""
    time = years - years.mean()
    return 10 * np.tensordot(time, values - values.mean(0), 1) / (time**2).sum()


def pairs():
    """Trend and yearly values of the difference between two satellites, for the droplet number and its parts."""
    weights, regions = droplets.seas()
    result = {}
    for region in ("tropical seas", "seas 30-60 N"):
        for a, b, first, last in PAIRS:
            entry = {}
            for quantity in QUANTITIES:
                years, values = yearly(*difference(a, b, quantity), first, last)
                inside = regions[region] & np.isfinite(values).all(0)
                means = (values * weights)[:, inside].sum(1) / weights[inside].sum()
                trend = float(slope(years, means))
                time = years - years.mean()
                residual = means - means.mean() - time * trend / 10
                variance = (residual**2).sum() / max(len(years) - 2, 1) / (time**2).sum()
                entry[quantity] = {
                    "trend_per_decade": trend,
                    "half_width": WIDER * Z90 * 10 * float(np.sqrt(variance)),
                    "years": {int(year): float(value) for year, value in zip(years, means)},
                }
            result[f"{a} less {b}, {first}-{last}, {region}"] = entry
    store("droplets/satellites_against_each_other", result)


def patchiness(values, weights, sea):
    """Scatter between tiles of 10 by 30 degrees, 30 S-30 N, each less the mean of its latitudes; and their
    number.
    """
    means, areas = np.full((6, 12), np.nan), np.zeros((6, 12))
    for i in range(6):
        for j in range(12):
            south, west = -30 + 10 * i, 30 * j
            inside = sea & (BOX_LATITUDE > south) & (BOX_LATITUDE < south + 10) & np.isfinite(values)
            inside = inside & (BOX_LONGITUDE > west) & (BOX_LONGITUDE < west + 30)
            if inside.sum() >= 4:
                areas[i, j] = weights[inside].sum()
                means[i, j] = (values * weights)[inside].sum() / areas[i, j]
    known = np.isfinite(means)
    means = np.where(known, means, 0)
    rows = (means * areas).sum(1) / np.maximum(areas.sum(1), 1e-12)
    means = np.where(known, means - rows[:, None], 0)
    return float(np.sqrt((means**2 * areas).sum() / areas.sum())), int(known.sum())


def evenness():
    """Is the drift between Terra and Aqua even over the tropical seas? Its scatter between tiles against
    chance.
    """
    weights, regions = droplets.seas()
    sea, all_seas = regions["tropical seas"], regions["all seas 60 S-60 N"]
    latitudes = np.unique(BOX_LATITUDE)
    generator = np.random.default_rng(233)
    result = {}
    for quantity in QUANTITIES:
        years, values = yearly(*difference("Terra", "Aqua", quantity), 2003, 2020)
        drift = slope(years, values)
        real = slope(*yearly(*droplets.stored("Aqua", quantity), 2003, 2020))
        scatter, tiles = patchiness(drift, weights, sea)

        # Noise: the mean drift of every latitude plus the residuals of the years, drawn in pairs, all boxes
        # together.
        residuals = values - values.mean(0) - np.outer(years - years.mean(), drift / 10)
        by_latitude = np.zeros_like(drift)
        for latitude in latitudes:
            row = BOX_LATITUDE == latitude
            inside = row & sea & np.isfinite(drift)
            if inside.any():
                by_latitude[row] = (drift * weights)[inside].sum() / weights[inside].sum()
        chance = []
        for _ in range(400):
            drawn = np.concatenate([[start, start + 1] for start in generator.integers(0, 17, 9)])
            signs = generator.choice([-1, 1], 9).repeat(2)[:, None]
            noise = slope(years, residuals[drawn] * signs * np.sqrt(18 / 16))
            chance.append(patchiness(by_latitude + noise, weights, sea)[0])

        inside = sea & np.isfinite(drift)
        rows = {f"{int(latitude)}": (BOX_LATITUDE == latitude) & all_seas for latitude in latitudes}
        result[quantity] = {
            "drift_per_decade": float((drift * weights)[inside].sum() / weights[inside].sum()),
            "scatter_between_tiles": scatter,
            "noise": [float(np.mean(chance)), float(np.percentile(chance, 95))],
            "chance_of_as_large": float(np.mean(np.array(chance) >= scatter)),
            "scatter_of_real_trends_Aqua": patchiness(real, weights, sea)[0],
            "tiles": tiles,
            "patchy_part_of_the_drift": float(np.sqrt(max(scatter**2 - np.mean(chance) ** 2, 0))),
            "by_latitude": {
                name: float((drift * weights)[row].sum() / weights[row].sum()) for name, row in rows.items()
            },
        }
    store("droplets/evenness_of_the_drift", result)


STAGES = {"pairs": pairs, "evenness": evenness}

if __name__ == "__main__":
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
