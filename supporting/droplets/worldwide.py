"""Droplets over all oceans, 60 S-60 N: did their number fall beyond its line when the gap of 2019 opened? (Note 18)

Departures of every cell of 1 degree from its calendar means, averaged with fixed weights: area times the usual share of
liquid cloud of the calendar month (Aqua, 2003-2018). Values in per cent. After 2018 the two VIIRS are joined to Aqua over the
months that they share.

Reads   data/extract/{myd08_m3,mod08_m3,cldprop_snpp,cldprop_n20}, data/raw/oisst_sst/lsmask.oisst.nc
Writes  results/supporting/droplets/worldwide.json and worldwide_months.csv (departures by month, each satellite by itself)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sunlight.droplets import LIQUID_COVER, cells_60, droplet_logarithms
from sunlight.months import BASE, yearly
from sunlight.ocean import open_sea_cells
from sunlight.parallel import in_parallel
from sunlight.paths import REDUCED, RESULTS, store
from sunlight.statistics import Z90, slope_per_decade, window_excess

SATELLITES = {  # folder, base period, last month at a steady pass time
    "Aqua": ("myd08_m3", BASE, "2021-12"),
    "Terra": ("mod08_m3", BASE, "2020-12"),
    "Suomi NPP": ("cldprop_snpp", ("2012-03", "2018-12"), "2023-12"),
    "NOAA-20": ("cldprop_n20", ("2018-05", "2023-12"), "2025-12"),
}
WINDOWS = {
    "2019-2021": ("2019-01", "2021-12"),
    "2022-2025": ("2022-01", "2025-12"),
    "2019-2025": ("2019-01", "2025-12"),
    "2019-2020": ("2019-01", "2020-12"),
    "2019-2023": ("2019-01", "2023-12"),
    **{str(year): (f"{year}-01", f"{year}-12") for year in range(2019, 2026)},
}
QUANTITIES = ("droplet number", "optical depth")


def one_month(path):
    number, _, thickness = droplet_logarithms(path)
    with xr.open_dataset(path) as data:
        liquid = cells_60(data, LIQUID_COVER) if LIQUID_COVER in data else None
    return number, thickness, liquid


def series_by_satellite():
    """{(satellite, quantity): monthly mean over the oceans, per cent}."""
    area = np.cos(np.deg2rad(np.arange(-59.5, 60)))[:, None] * open_sea_cells()
    result, clouds = {}, None
    for satellite, (folder, base, _) in SATELLITES.items():
        files = sorted((REDUCED / folder).glob("*.nc"))
        months = np.array([f"{path.stem[-6:-2]}-{path.stem[-2:]}" for path in files])
        chosen = (months >= "2002-07") & (months <= "2025-12")
        months = months[chosen]
        rows = in_parallel(one_month, [path for path, use in zip(files, chosen) if use], chunksize=8)
        calendar = np.array([int(month[5:]) - 1 for month in months])
        in_base = (months >= base[0]) & (months <= base[1])

        def usual(fields):
            return np.stack([np.nanmean(fields[in_base & (calendar == k)], 0) for k in range(12)])

        if clouds is None:  # Aqua comes first
            clouds = np.nan_to_num(usual(np.stack([row[2] for row in rows])))
        for k, quantity in enumerate(QUANTITIES):
            fields = np.stack([row[k] for row in rows])
            fields = fields - usual(fields)[calendar]
            weights = area[None] * clouds[calendar] * np.isfinite(fields)
            mean = np.nansum(np.nan_to_num(fields) * weights, (1, 2)) / weights.sum((1, 2))
            result[satellite, quantity] = pd.Series(100 * mean, months)
    return result


def error_of_the_mean(series):
    """One standard deviation, with the correlation from month to month."""
    lag = max(series.autocorr(1), 0)
    return float(series.std() * np.sqrt((1 + lag) / (1 - lag) / len(series)))


def above_line(series, base, joint=0.0):
    """Above the line of the base period; JOINT widens the intervals of a joined series."""
    windows = {name: period for name, period in WINDOWS.items() if period[1] <= series.index[-1]}
    values = window_excess(series, windows, base)
    return {name: [value, float(np.hypot(width, joint))] for name, (value, width, _) in values.items()}


def main():
    series = series_by_satellite()
    result = {}
    for quantity in QUANTITIES:
        of = {satellite: series[satellite, quantity] for satellite in SATELLITES}
        entry = {}
        for satellite in ("Aqua", "Terra", "Suomi NPP"):
            _, base, last = SATELLITES[satellite]
            entry[satellite] = above_line(of[satellite][:last], base)
            entry[satellite]["per_decade"] = 12 * slope_per_decade(of[satellite][base[0] : base[1]])
        first = (of["Aqua"] - of["Suomi NPP"]).dropna()["2012-03":"2018-12"]
        second = (of["Suomi NPP"] - of["NOAA-20"]).dropna()["2018-05":"2023-12"]
        joined = pd.concat(
            [of["Aqua"][: BASE[1]], of["NOAA-20"]["2019-01":"2025-12"] + second.mean() + first.mean()]
        )["2003-01":]
        joint = Z90 * float(np.hypot(error_of_the_mean(first), error_of_the_mean(second)))
        entry["Aqua, then NOAA-20"] = above_line(joined, BASE, joint) | {
            "per_decade": 12 * slope_per_decade(joined[: BASE[1]]),
            "difference_of_the_satellites_per_decade": [12 * slope_per_decade(d) for d in (first, second)],
            "years": yearly(joined).to_dict(),
        }
        result[quantity] = entry
    store("droplets/worldwide", result)
    table = pd.DataFrame(
        {f"{quantity}, {satellite} (%)": series[satellite, quantity] for satellite, quantity in series}
    )
    table.sort_index().round(4).to_csv(
        RESULTS / "supporting" / "droplets" / "worldwide_months.csv", index_label="month"
    )


if __name__ == "__main__":
    main()
