"""Was CERES too bright before May 2002? Places whose surface does not change: deserts and the East Antarctic plateau.

Albedo of March 2000 to April 2002 against 2003-2007, in per cent, less the mean of the same difference at later times, whose
scatter gives the error (Supplementary Note 29). Deserts: land at 10-40 N with a cloud-free albedo of at least 0.30, by Terra
alone; all of them with less than 30 % cloud, and those with less than 15 %. Plateau: 83.5-77.5 S, 40.5-119.5 E, December and
January, by the joined record. Only cells count that MISR on the same satellite sees as well; its brightness is not used.

Together with SeaWiFS (seawifs.py) they give the part of the early gap that is made by early CERES.

Reads   data/extract/{ssf1deg_terra,misr_mal_spec}, data/raw/era5_invariant/era5_lsm.nc, CERES EBAF, results of seawifs.py and
        dates_of_the_departures.py
Writes  results/supporting/early_record/deserts_and_plateau.json
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sunlight.ocean import land_share_1_degree
from sunlight.paths import CERES, REDUCED, store, supporting
from sunlight.satellites import ceres_global

MONTHS = pd.date_range("2000-03-01", "2019-12-01", freq="MS")
CALENDAR = MONTHS.month.values
EARLY, GAP, REFERENCE = 26, 8, 60  # months: March 2000 to April 2002, May to December 2002, 2003 to 2007
T95 = 1.7  # half-width of the 90 % interval for nineteen later differences, in standard deviations


def joined_record():
    """CERES EBAF: sunlight and cloud cover, longitudes from 0 to 360."""
    record = xr.open_dataset(CERES)
    names = ["toa_sw_all_mon", "toa_sw_clr_t_mon", "solar_mon", "cldarea_total_daynight_mon"]
    record = record[names].assign_coords(lon=record.lon % 360).sortby("lon").sortby("lat")
    months = [pd.Timestamp(str(time)[:7] + "-01") for time in record.time.values]
    return record.assign_coords(time=months).load()


def desert_and_clouds(record):
    """Cells of bright, dry land at 10-40 N, and the mean cloud cover (0 to 1), July 2003 to December 2019."""
    usual = record.sel(time=slice("2003-07-01", "2019-12-01"))
    arriving = usual.solar_mon.values.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        albedo = np.where(arriving > 0, usual.toa_sw_clr_t_mon.values.astype(float) / arriving, np.nan)
    clouds = np.nanmean(usual.cldarea_total_daynight_mon.values.astype(float), 0) / 100
    latitude = record.lat.values[:, None]
    desert = (latitude >= 10) & (latitude <= 40) & (land_share_1_degree() > 0.9)
    return desert & (np.nanmean(albedo, 0) >= 0.30) & (clouds <= 0.30), clouds


def terra_alone(variable):
    """Albedo of one satellite on the grid of 1 degree, by month."""
    fields = []
    for month in MONTHS:
        path = REDUCED / "ssf1deg_terra" / f"ssf1deg_terra_{month:%Y%m}.nc"
        data = xr.open_dataset(path).squeeze().sortby("lat").sortby("lon")
        arriving = data.toa_sw_insol_reg.values
        field = np.full((180, 360), np.nan)
        lit = arriving > 20
        field[30:150] = np.where(lit, data[variable].values / np.where(lit, arriving, 1), np.nan)
        fields.append(field)
    return np.array(fields)


def misr():
    """Albedo of MISR on the grid of 1 degree, by month."""
    fields = []
    for month in MONTHS:
        path = REDUCED / "misr_mal_spec" / f"misr_mal_spec_{month:%Y%m}.nc"
        if not path.exists():
            fields.append(np.full((180, 360), np.nan))
            continue
        data = xr.open_dataset(path).squeeze().sortby("lat")
        data = data.assign_coords(lon=data.lon % 360).sortby("lon")
        fields.append(data.albedo.values[..., 4].astype(float))  # the fifth is the broadband albedo
    return np.array(fields)


def change_by_month(albedo, seen, cells, calendar_months, arriving, latitude):
    """Reflected light of the cells that both instruments see in every month of 2003-2007, change in per cent."""
    area = np.cos(np.deg2rad(latitude))[:, None] * np.ones(360)
    result = np.full(len(MONTHS), np.nan)
    for calendar_month in calendar_months:
        chosen = np.flatnonzero(CALENDAR == calendar_month)
        years = [i for i in chosen if 2003 <= MONTHS[i].year <= 2007]
        good = cells & np.isfinite(albedo[years]).all(0) & np.isfinite(seen[years]).all(0)
        usual = np.where(good, np.nanmean(albedo[years], 0), np.nan)
        for i in chosen:
            here = good & np.isfinite(albedo[i]) & np.isfinite(seen[i])
            if good.sum() > 5 and here.sum() > 0.5 * good.sum():
                weights = (area * arriving[i] * usual)[here]
                change = (albedo[i][here] - usual[here]) / usual[here]
                result[i] = 100 * (change * weights).sum() / weights.sum()
    return pd.Series(result, MONTHS)


def early_against_reference(series, start):
    """Mean of the EARLY months from START less the REFERENCE months that follow after the GAP, by calendar
    month.
    """

    def months(first, number):
        begin = MONTHS[0] + pd.DateOffset(months=first)
        return series[
            (series.index >= begin) & (series.index < begin + pd.DateOffset(months=number))
        ].dropna()

    early, reference = months(start, EARLY), months(start + EARLY + GAP, REFERENCE)
    if len(early) <= 3 or len(reference) <= 8:
        return np.nan
    usual = reference.groupby(reference.index.month).mean().reindex(early.index.month).values
    return float((early.values - usual).mean())


def with_error(series):
    """The difference, less the mean of the same difference at later starts, whose scatter gives the half-
    width.
    """
    later = np.array([early_against_reference(series, i) for i in range(34, len(MONTHS) - 94, 6)])
    later = later[np.isfinite(later)]
    raw = early_against_reference(series, 0)
    return {
        "change": raw - float(later.mean()),
        "half_width": T95 * float(later.std()),
        "raw": raw,
        "later_mean": float(later.mean()),
        "n_later": len(later),
    }


def share_of_the_early_gap(places):
    """Error of CERES before May 2002 in per cent, by SeaWiFS over the ocean, by deserts with few clouds (all sky, or without
    clouds) and by the plateau, weighted by their half-widths, and the part of the gap between satellites and models that it makes.
    """
    camera = supporting("early_record/seawifs_pass_time")["60S-60N"]["ceres_error_before_2002_05"]
    level = supporting("early_record/seawifs")["primary: EBAF, ocean 60S-60N"]["level"]
    gap = -supporting("early_record/dates_of_the_departures")["CERES minus models, globe, 2000-2018"]["size"]
    reflected = float(ceres_global("gtoa_sw_all_mon")["2003-01":"2018-12"].mean())
    seawifs = [100 * value / level for value in camera]
    plateau = places["Antarctic plateau, December and January"]["EBAF"]
    result = {"SeaWiFS": seawifs}
    for sky, name in (("all sky", "CERES Terra"), ("without clouds", "CERES Terra, cloud-free")):
        deserts = places["deserts, clouds below 15 %"][name]
        errors = np.array([seawifs] + [[x["change"], x["half_width"]] for x in (deserts, plateau)])
        weights = errors[:, 1] ** -2
        error, half_width = float(errors[:, 0] @ weights / weights.sum()), float(weights.sum() ** -0.5)
        result[f"deserts, {sky}"] = {
            "error_per_cent": [error, half_width],
            "share_of_the_gap": error / 100 * reflected / gap,
            "highest_share": (error + half_width) / 100 * reflected / gap,
        }
    return result


def main():
    record = joined_record()
    desert, clouds = desert_and_clouds(record)
    latitude, longitude = record.lat.values, record.lon.values
    plateau = (
        ((latitude >= -83.5) & (latitude <= -77.5))[:, None] & (longitude >= 40.5) & (longitude <= 119.5)
    )
    months = record.sel(time=MONTHS)
    arriving = months.solar_mon.values.astype(float)
    joined = months.toa_sw_all_mon.values.astype(float) / np.where(arriving > 20, arriving, np.nan)
    terra = {
        "CERES Terra": terra_alone("all_toa_sw_reg"),
        "CERES Terra, cloud-free": terra_alone("clr_toa_sw_reg"),
    }
    places = {
        "deserts, clouds below 15 %": (desert & (clouds < 0.15), range(1, 13), terra),
        "deserts, all": (desert, range(1, 13), terra),
        "Antarctic plateau, December and January": (plateau, (12, 1), {"EBAF": joined}),
    }
    seen = misr()
    result = {}
    for place, (cells, calendar_months, records) in places.items():
        result[place] = {"cells": int(cells.sum())}
        for name, albedo in records.items():
            series = change_by_month(albedo, seen, cells, calendar_months, arriving, latitude)
            result[place][name] = with_error(series)
    result["share of the early gap"] = share_of_the_early_gap(result)
    store("early_record/deserts_and_plateau", result)


if __name__ == "__main__":
    main()
