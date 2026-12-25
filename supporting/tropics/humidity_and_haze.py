"""Water vapour, humidity of single layers, and haze over the tropics since 2019.

  humidity   relative humidity over the tropical oceans in ERA5, JRA-3Q, MERRA-2 and by the infrared sounder AIRS: does one
             record step against another in 2019, and what would that be worth in sunlight? (Supplementary Note 14)
  vapour     column of water vapour, microwave record against five models of the new generation (Note 15)
  haze       optical depth of the aerosol by MODIS on Terra and Aqua and in MERRA-2 (Note 15)

Reads   data/extract/air_humidity/{records.nc,prw/*.nc}, data/raw/rss_vapor, data/extract/{mod08_m3,myd08_m3,m2tmnxaer},
        results/instruments_and_reanalyses/reanalyses_months.csv
Writes  results/supporting/tropics/{humidity_of_the_records,water_vapour_and_new_models,haze}.json
Usage   python supporting/tropics/humidity_and_haze.py [humidity] [vapour] [haze]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sunlight.months import BASE, TO_2017, departures, yearly
from sunlight.parallel import in_parallel
from sunlight.paths import RAW, REDUCED, RESULTS, store
from sunlight.statistics import (
    correlation,
    excess,
    slope_per_decade,
    twelve_month_swings,
    with_step,
)

HUMIDITY = REDUCED / "air_humidity"
LAST = "2023-12"

# --- relative humidity by layer -----------------------------------------------------------------------------


def humidity():
    """Relative humidity of the lower air over the tropical oceans: differences between the records and their
    step in 2019. Also the sunlight that went with the difference between ERA5 and JRA-3Q.
    """
    records = xr.open_dataset(HUMIDITY / "records.nc")
    months = records.month.values.astype(str)
    levels = [int(level) for level in records.level.values]

    def over_tropical_oceans(record, level):
        values = records.rh.sel(record=record, level=level, area="ocean 30S-30N").values
        return pd.Series(values.astype(float), months)

    result = {}
    for pair in (
        ("ERA5", "AIRS"),
        ("JRA-3Q", "AIRS"),
        ("MERRA-2", "AIRS"),
        ("ERA5", "JRA-3Q"),
        ("ERA5", "MERRA-2"),
        ("MERRA-2", "JRA-3Q"),
    ):
        for level in levels:
            difference = over_tropical_oceans(pair[0], level) - over_tropical_oceans(pair[1], level)
            result[f"{pair[0]} minus {pair[1]}, {level} hPa"] = with_step(difference) | {
                "by_year": yearly(departures(difference.dropna()["2003-01":LAST])).to_dict()
            }

    # Sunlight that went with a difference in humidity between ERA5 and JRA-3Q, 2003-2018.
    absorbed = pd.read_csv(RESULTS / "instruments_and_reanalyses" / "reanalyses_months.csv", index_col=0)
    sunlight = absorbed["tropics, ERA5"] - absorbed["tropics, JRA-3Q"]
    result["sunlight, ERA5 minus JRA-3Q"] = with_step(sunlight)["step_2019"]
    result["sunlight per per cent of humidity, ERA5 minus JRA-3Q"] = {}
    for level in levels:
        difference = over_tropical_oceans("ERA5", level) - over_tropical_oceans("JRA-3Q", level)
        both = pd.concat([difference, sunlight], axis=1).dropna()
        x, y = (twelve_month_swings(both.iloc[:, k]) for k in (0, 1))
        result["sunlight per per cent of humidity, ERA5 minus JRA-3Q"][f"{level} hPa"] = {
            "slope": float(x @ y / (x @ x)),
            "correlation": correlation(x, y),
        }
    store("tropics/humidity_of_the_records", result)


# --- column of water vapour ---------------------------------------------------------------------------------


def above_line(series):
    """Departures from the calendar means and from the straight line of 2003-2017."""
    series = departures(series.dropna(), TO_2017)
    time = np.arange(len(series))
    in_base = (series.index >= TO_2017[0]) & (series.index <= TO_2017[1])
    return series - np.polyval(np.polyfit(time[in_base], series.values[in_base], 1), time)


def vapour():
    """Per cent of the mean column over the cells that the microwave record holds in every year of a calendar
    month.
    """
    record = xr.open_dataset(RAW / "rss_vapor" / "merged_vapor_1988-2025.nc", decode_times=False)
    record = record.assign_coords(longitude=record.longitude % 360).sortby("latitude").sortby("longitude")
    months = np.array([f"{int(t)}-{int(round((t % 1) * 12 + 0.5)):02d}" for t in record.time.values])
    late = months >= "2000-01"
    observed = record.merged_vapor.transpose("time", "latitude", "longitude").values[late].astype(float)
    observed[(observed < 0) | (observed > 90)] = np.nan
    months = months[late]
    latitude, longitude = np.arange(-89.5, 90), np.arange(0.5, 360)
    tropics = np.cos(np.deg2rad(latitude)) * (np.abs(latitude) < 30)
    calendar = np.array([int(month[5:]) for month in months])
    weights = {
        month: tropics[:, None] * np.isfinite(observed[calendar == month]).all(0) for month in range(1, 13)
    }

    def per_cent(fields, of_months):
        means = []
        for field, month in zip(fields, of_months):
            weight = weights[int(month[5:])]
            means.append((np.nan_to_num(field) * weight).sum() / weight.sum())
        series = pd.Series(means, list(of_months))
        return above_line(100 * series / series[TO_2017[0] : TO_2017[1]].mean())

    runs = {}
    for path in sorted((HUMIDITY / "prw").glob("*.nc")):
        parts = path.stem.split("_")
        position = parts.index("amip")
        runs.setdefault((parts[position - 1], parts[position + 1]), []).append(path)
    by_model = {}
    for (model, _), paths in runs.items():
        months_of_run, fields = [], []
        for path in paths:
            data = xr.open_dataset(path)
            times = pd.DatetimeIndex([str(time)[:10] for time in data.time.values]).strftime("%Y-%m")
            rows = np.abs(data.lat.values[:, None] - latitude).argmin(0)
            apart = (data.lon.values[:, None] % 360 - longitude + 180) % 360 - 180
            columns = np.abs(apart).argmin(0)
            chosen = (times >= "2000-01") & (times <= "2021-12")
            fields.append(data.prw.values[chosen][:, rows][:, :, columns])
            months_of_run += list(times[chosen])
        order = np.argsort(months_of_run)
        fields = np.concatenate(fields)
        by_model.setdefault(model, []).append(
            per_cent([fields[i] for i in order], [months_of_run[i] for i in order])
        )
    models = pd.DataFrame(
        {model: pd.concat(series, axis=1).mean(axis=1) for model, series in by_model.items()}
    )
    satellites = per_cent(observed, months)

    def mean(series):
        return float(series["2019-01":"2021-12"].mean())

    store(
        "tropics/water_vapour_and_new_models",
        {
            "runs": {model: len(series) for model, series in by_model.items()},
            "record_2019_2021": mean(satellites),
            "models_2019_2021": mean(models.mean(axis=1)),
            "record_less_models_2019_2021": mean((satellites - models.mean(axis=1)).dropna()),
            "record_less_each_model_2019_2021": {
                model: mean((satellites - models[model]).dropna()) for model in models
            },
        },
    )


# --- haze ---------------------------------------------------------------------------------------------------

HAZE_WINDOWS = {
    "2019-2021": ("2019-01", "2021-12"),
    "2022-2025": ("2022-01", "2025-12"),
    "2019-2025": ("2019-01", "2025-12"),
    **{str(year): (f"{year}-01", f"{year}-12") for year in range(2019, 2026)},
}
HAZE_RECORDS = {"MODIS on Terra": "mod08_m3", "MODIS on Aqua": "myd08_m3", "MERRA-2": "m2tmnxaer"}


def optical_depth(path):
    """Month and optical depth between 30 S and 30 N:

    MODIS on cells of 1 degree, MERRA-2 on 2.5 by 1 degree.
    """
    with xr.open_dataset(path) as data:
        data = data.squeeze()
        name = next(name for name in data.coords if name.lower().startswith("lat") or name == "YDim")
        latitude = data[name].values
        stamp = path.stem[-6:]
        month = f"{stamp[:4]}-{stamp[4:]}"
        if "TOTEXTTAU" in data:
            inside = np.abs(latitude) <= 30
            field = data.TOTEXTTAU.values[inside][:120, :576]
            return month, field.reshape(-1, 2, 144, 4).mean((1, 3)).astype("f4")
        field = data["AOD_550_Dark_Target_Deep_Blue_Combined_Mean_Mean"].values
        return month, field[np.abs(latitude) < 30].astype("f4")


def haze():
    """Optical depth of the haze, 30 S-30 N, above its calendar means and its line."""
    result = {}
    for name, folder in HAZE_RECORDS.items():
        rows = in_parallel(optical_depth, sorted((REDUCED / folder).glob("*.nc*")), chunksize=12)
        rows = [row for row in rows if "2003-01" <= row[0] <= "2025-12"]
        months = np.array([month for month, _ in rows])
        depth = np.stack([field for _, field in rows])
        depth = np.where((depth >= 0) & (depth < 6), depth, np.nan)
        calendar = np.array([int(month[5:]) - 1 for month in months])
        in_base = months <= BASE[1]
        height = depth.shape[1]
        weights = np.cos(np.deg2rad((np.arange(height) + 0.5) * 60 / height - 30))[:, None]
        weights = weights * np.ones(depth.shape[2])

        def usual_of(month):  # cells seen in at least twelve of the sixteen years
            fields = depth[in_base & (calendar == month)]
            return np.nanmean(np.where(np.isfinite(fields).sum(0) >= 12, fields, np.nan), 0)

        usual = np.stack([usual_of(month) for month in range(12)])
        change = depth - usual[calendar]
        known = np.isfinite(change)
        series = pd.Series(
            np.nansum(change * weights, (1, 2)) / (known * weights).sum((1, 2)),
            months,
        )
        result[name] = excess(series, HAZE_WINDOWS) | {
            "mean": float(np.nansum(usual * weights) / (np.isfinite(usual) * weights).sum()),
            "trend_2003_2018_per_decade": 12 * slope_per_decade(series[: BASE[1]]),
        }
    store("tropics/haze", result)


STAGES = {"humidity": humidity, "vapour": vapour, "haze": haze}

if __name__ == "__main__":
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
