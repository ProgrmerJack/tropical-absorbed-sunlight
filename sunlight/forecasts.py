"""Seasonal forecasts of six centres (Copernicus Climate Change Service): sunlight absorbed in the second month.

By then the weather of the start is forgotten and the ocean is still close to the observed one. The files hold zonal
means of absorbed sunlight by start, lead and member (data/extract/c3s_toa).
"""

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

from .paths import CERES, REDUCED, SERIES
from .satellites import months_of
from .statistics import correlation, without_line

FOLDER = REDUCED / "c3s_toa"
BELTS = {"globe": (-90, 90), "60-30S": (-60, -30), "30S-0": (-30, 0), "0-30N": (0, 30), "30-60N": (30, 60)}

# Two systems of the Canadian centre have one vote together.
CENTRE = {"eccc_4": "eccc", "eccc_5": "eccc"}
# Systems whose clouds see no change of aerosol: ECCC 5 has no tropospheric aerosol, ECMWF 51 fixed droplet
# numbers, JMA 3
# the same aerosol in every year.
WITHOUT_AEROSOL_CHANGES = ("eccc_5", "ecmwf_51", "jma_3")
# Members 10 to 19 of ECCC 5 have the sun of other days from August to November until 2020 and are left out.
MEMBERS = {"eccc_5": slice(0, 10)}
# Systems that are run with a varying sun are compared with incoming minus reflected sunlight, the others with
# minus
# reflected sunlight alone.
WITH_VARYING_SUN = ("cmcc_4", "dwd_22", "eccc_4", "ecmwf_51", "meteo_france_9")


def systems():
    return sorted(
        path.name
        for path in FOLDER.iterdir()
        if path.is_dir() and not path.name.startswith("_") and any(path.glob("*.nc"))
    )


def belt_mean(values, latitude, belt):
    """Area mean over a belt (south, north); the last axis is latitude."""
    rows = (latitude > belt[0]) & (latitude < belt[1])
    weights = np.cos(np.deg2rad(latitude))[rows]
    return (values[..., rows] * weights).sum(-1) / weights.sum()


def forecast_months(system, lead=2, belt=BELTS["globe"]):
    """Ensemble mean of absorbed sunlight for each month, from the forecast started LEAD - 1 months earlier."""
    result = {}
    for path in sorted((FOLDER / system).glob("*.nc")):
        data = xr.open_dataset(path)
        if lead not in data.lead.values:
            continue
        k = list(data.lead.values).index(lead)
        members = data.absorbed.values[:, :, MEMBERS.get(system, slice(None))].astype(float)
        means = np.nanmean(belt_mean(members[:, k], data.lat.values, belt), 1)
        for month, value in zip(data.valid.values[:, k].astype(str), means):
            if month:
                result[f"{month[:4]}-{month[4:]}"] = value
    return pd.Series(result).sort_index()


def satellite_months(belt=BELTS["globe"], corrected=False, sun=True):
    """Absorbed sunlight; without SUN minus the reflected sunlight, which leaves out the changes of the sun.

    CORRECTED takes out our estimate of the drift of the NOAA-20 instrument (about 0.2 W m-2 from 2023 on).
    """
    record = xr.open_dataset(CERES)
    field = record.solar_mon - record.toa_sw_all_mon if sun else -record.toa_sw_all_mon
    zonal = field.mean("lon").values.astype(float)
    series = pd.Series(belt_mean(zonal, record.lat.values, belt), months_of(record))
    if corrected:
        drift = pd.read_csv(SERIES / "estimated_drift_of_noaa20.csv", index_col=0).iloc[:, 0]
        series = series + drift.reindex(series.index).fillna(0.0)
    return series


def complete_years(series):
    """Means of calendar years with twelve months, indexed by whole numbers."""
    groups = series.groupby(series.index.str[:4])
    years = groups.mean()[groups.count() == 12]
    years.index = years.index.astype(int)
    return years


def line_through(years, first=2003, last=2018):
    """Straight line through the years, standard deviation about it, and the years used."""
    values = years.loc[first:last].dropna()
    x = values.index.values.astype(float)
    line = np.polyfit(x, values.values, 1)
    residual = values.values - np.polyval(line, x)
    return line, float(np.sqrt((residual**2).sum() / (len(x) - 2))), x


def above_line(years, chosen):
    """Mean of the chosen years above the line through 2003-2018, its 90 % half-width, and the years that
    exist.
    """
    line, scatter, x = line_through(years)
    exist = [year for year in chosen if year in years.index and np.isfinite(years.get(year, np.nan))]
    if not exist:
        return None
    distance = np.mean(exist) - x.mean()
    spread = 1 / len(exist) + 1 / len(x) + distance * distance / ((x - x.mean()) ** 2).sum()
    value = float(np.mean([years[year] - np.polyval(line, year) for year in exist]))
    return [value, float(stats.t.ppf(0.95, len(x) - 2) * scatter * np.sqrt(spread)), exist]


def above_own_lines(differences, first=2003, last=2018):
    """Yearly difference of every model from its own line, so that missing years of one do not shift the mean."""
    result = {}
    for model, years in differences.items():
        line = line_through(years.dropna(), first, last)[0]
        result[model] = years - np.polyval(line, years.index.values.astype(float))
    return pd.DataFrame(result)


def correlation_without_trends(a, b):
    """Of yearly values of 2003-2018 that both have."""
    shared = [year for year in a.index.intersection(b.index) if 2003 <= year <= 2018]
    return correlation(without_line(a.loc[shared].values), without_line(b.loc[shared].values))
