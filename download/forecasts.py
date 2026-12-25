"""Seasonal and sub-seasonal forecasts from the data stores of ECMWF.

  seasonal  absorbed sunlight in the second forecast month of seven systems of six centres, all members, zonal means, 2000-2026
            (Copernicus Climate Data Store, seasonal-monthly-single-levels) -> data/extract/c3s_toa/<system>/month2_*.nc
  s2s       sunlight absorbed at the surface on days 1-5, 6-10 and 32-36 of repeat forecasts of past years by seven centres,
            control forecasts (S2S archive, ECMWF Data Store) -> data/extract/s2s_days/<centre>.nc

Usage   python download/forecasts.py seasonal [SYSTEM ...] | s2s [CENTRE ...]
Needs CDSAPI_KEY; the terms of the datasets have to be accepted once on the web pages. The stores accept one request at a time
from a user, and an answer can take hours. The data are not passed on with this repository (data/README.md).
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sunlight.fetch import read, secret
from sunlight.grids import to_boxes
from sunlight.paths import REDUCED

CLIMATE_STORE = "https://cds.climate.copernicus.eu/api"
FORECAST_STORE = "https://ecds.ecmwf.int/api"


def constraints(store, dataset):
    """Which combinations of a dataset exist."""
    about = json.loads(read(f"{store}/catalogue/v1/collections/{dataset}"))
    return json.loads(read(next(link["href"] for link in about["links"] if link["rel"] == "constraints")))


def retrieve(store, dataset, request, path):
    import cdsapi

    cdsapi.Client(url=store, key=secret("CDSAPI_KEY"), quiet=True).retrieve(dataset, request, str(path))


def grib_messages(path):
    """Values (rows, columns) and a function that reads the keys, for every message of a file."""
    import eccodes

    with open(path, "rb") as file:
        while (message := eccodes.codes_grib_new_from_file(file)) is not None:

            def get(key, message=message):
                return eccodes.codes_get(message, key)

            yield eccodes.codes_get_values(message).reshape(get("Nj"), get("Ni")), get
            eccodes.codes_release(message)


# --- seasonal -----------------------------------------------------------------------------------------------

SEASONAL = "seasonal-monthly-single-levels"
SYSTEMS = {
    "meteo_france_9": ("meteo_france", "9"),
    "eccc_5": ("eccc", "5"),
    "ecmwf_51": ("ecmwf", "51"),
    "cmcc_4": ("cmcc", "4"),
    "dwd_22": ("dwd", "22"),
    "jma_3": ("jma", "3"),
    "eccc_4": ("eccc", "4"),
}
LEAD = 2  # the weather of the start is forgotten, the ocean is still close to the observed one


def zonal_means_by_start(path):
    """absorbed(start, lead, member, lat); a start is the nominal month (one centre spreads its starts over
    the month before).
    """
    rows, latitude = {}, None
    for values, get in grib_messages(path):
        lead, valid = int(get("forecastMonth")), str(get("verifyingMonth"))
        start = pd.Period(f"{valid[:4]}-{valid[4:]}", "M") - (lead - 1)
        ends = (get(f"latitudeOf{end}GridPointInDegrees") for end in ("First", "Last"))
        latitude = np.linspace(*ends, len(values))
        rows[start.strftime("%Y%m"), int(get("number"))] = valid, values.mean(1).astype("f4")
    starts, members = (sorted({key[k] for key in rows}) for k in (0, 1))
    absorbed = np.full((len(starts), 1, len(members), len(latitude)), np.nan, "f4")
    months = np.full((len(starts), 1), "", "U6")
    for (start, member), (valid, zonal) in rows.items():
        absorbed[starts.index(start), 0, members.index(member)] = zonal
        months[starts.index(start), 0] = valid
    fields = {
        "absorbed": (("start", "lead", "member", "lat"), absorbed),
        "valid": (("start", "lead"), months),
    }
    return xr.Dataset(fields, {"start": starts, "lead": [LEAD], "member": members, "lat": latitude})


def seasonal(*systems):
    rows = [
        row
        for row in constraints(CLIMATE_STORE, SEASONAL)
        if "top_solar_radiation" in row["variable"] and "monthly_mean" in row["product_type"]
    ]
    for name in systems or SYSTEMS:
        centre, system = SYSTEMS[name]
        starts = {}
        for row in rows:
            if centre in row["originating_centre"] and system in row["system"]:
                for year in row["year"]:
                    starts.setdefault(int(year), set()).update(row["month"])
        starts = {year: sorted(months) for year, months in sorted(starts.items()) if 2000 <= year <= 2026}
        complete = [year for year, months in starts.items() if len(months) == 12]
        requests = [(complete, starts[complete[0]])] if complete else []
        requests += [([year], months) for year, months in starts.items() if len(months) < 12]
        for years, months in requests:
            result = REDUCED / "c3s_toa" / name / f"month{LEAD}_{years[0]}-{years[-1]}.nc"
            if result.exists():
                continue
            result.parent.mkdir(parents=True, exist_ok=True)
            request = {
                "originating_centre": centre,
                "system": system,
                "variable": ["top_solar_radiation"],
                "product_type": ["monthly_mean"],
                "year": [str(year) for year in years],
                "month": months,
                "leadtime_month": [str(LEAD)],
                "data_format": "grib",
            }
            with tempfile.TemporaryDirectory(dir=REDUCED) as folder:
                path = Path(folder) / "forecasts.grib"
                retrieve(CLIMATE_STORE, SEASONAL, request, path)
                zonal_means_by_start(path).to_netcdf(result)
            print(f"  {name}: {years[0]} to {years[-1]}", flush=True)


# --- sub-seasonal -------------------------------------------------------------------------------------------

S2S = "s2s-reforecasts"
CENTRES = {  # year of the model version, years of the forecasts, months of starts in one request
    "cnrm": ("2025", range(2000, 2025), 12),
    "jma": ("2026", range(2000, 2021), 12),
    "ecmwf": ("2025", range(2005, 2025), 6),
    "kma": ("2026", range(2000, 2023), 6),
    "eccc": ("2025", range(2001, 2021), 2),
    "cma": ("2024", range(2009, 2024), 2),
    "hmcr": ("2025", range(2000, 2021), 2),
}
FIVE_DAYS = 432000  # seconds


def hours_of(centre):
    """Ends of days 5, 10, 31 and 36; the Japanese forecasts end on day 34."""
    return (120, 240, 696, 816) if centre == "jma" else (120, 240, 744, 864)


def requests_of(centre):
    """The archive returns only the starts that exist among all combinations of month and day."""
    version, years, together = CENTRES[centre]
    starts = sorted(
        {
            (month, day, past_month, past_day)
            for row in constraints(FORECAST_STORE, S2S)
            if centre in row.get("origin", [])
            and "surface_net_solar_radiation" in row["variable"]
            and version in row["year"]
            and "control_forecast" in row["forecast_type"]
            for month in row["month"]
            for day in row["day"]
            for past_month in row["hmonth"]
            for past_day in row["hday"]
        }
    )
    if centre == "ecmwf":  # five starts a month are enough
        starts = [start for start in starts if start[3] in ("01", "07", "13", "19", "25")]
    on_the_fly = centre == "cma" or all(start[:2] == start[2:] for start in starts)
    for first in range(1, 13, together):
        months = [f"{month:02d}" for month in range(first, first + together)]
        chosen = [start for start in starts if start[2] in months]
        model_starts = chosen if on_the_fly else starts

        def values(position, rows):
            return sorted({row[position] for row in rows})

        yield {
            "origin": centre,
            "year": [version],
            "month": values(0, model_starts),
            "day": values(1, model_starts),
            "hyear": [str(year) for year in years],
            "hmonth": values(2, chosen),
            "hday": values(3, chosen),
            "time": "00:00",
            "level_type": "single_level",
            "forecast_type": ["control_forecast"],
            "variable": ["surface_net_solar_radiation"],
            "leadtime_hour": [str(hour) for hour in hours_of(centre)],
            "data_format": "grib",
        }


def by_start(path, hours):
    """Zonal means of the sums since the start (J m-2) and boxes of three means over five days (W m-2)."""
    open_, energy, boxes, holes = {}, {}, {}, set()
    latitude, longitude = np.linspace(90, -90, 121), np.arange(240) * 1.5
    for values, get in grib_messages(path):
        start = str(get("dataDate"))
        if get("numberOfMissing"):
            holes.add(start)
        fields = open_.setdefault(start, {})
        fields[int(get("endStep"))] = values
        if len(fields) < len(hours):
            continue
        del open_[start]
        if start not in holes:
            sums = np.stack([fields[hour] for hour in hours])
            energy[start] = sums.mean(2)
            means = np.stack([sums[0], sums[1] - sums[0], sums[3] - sums[2]]) / FIVE_DAYS
            boxes[start] = to_boxes(means, latitude, longitude).astype("f4")
    if open_:
        raise ValueError(f"starts with missing hours: {sorted(open_)[:5]}")
    return energy, boxes


def s2s(*centres):
    for centre in centres or CENTRES:
        result = REDUCED / "s2s_days" / f"{centre}.nc"
        if result.exists():
            continue
        result.parent.mkdir(parents=True, exist_ok=True)
        energy, boxes = {}, {}
        for request in requests_of(centre):
            with tempfile.TemporaryDirectory(dir=REDUCED) as folder:
                path = Path(folder) / "forecasts.grib"
                retrieve(FORECAST_STORE, S2S, request, path)
                sums, maps = by_start(path, hours_of(centre))
            energy, boxes = energy | sums, boxes | maps
        starts = sorted(energy)
        fields = {
            "energy": (("start", "hours", "lat"), np.stack([energy[start] for start in starts])),
            "boxes": (("start", "band", "row", "column"), np.stack([boxes[start] for start in starts])),
        }
        place = {
            "start": starts,
            "hours": list(hours_of(centre)),
            "lat": np.linspace(90, -90, 121),
            "band": ["days 1-5", "days 6-10", "later days"],
        }
        xr.Dataset(fields, place).to_netcdf(result)
        print(f"  {centre}: {len(starts)} starts", flush=True)


if __name__ == "__main__":
    kinds = {"seasonal": seasonal, "s2s": s2s}
    if not sys.argv[1:] or sys.argv[1] not in kinds:
        raise SystemExit(__doc__)
    kinds[sys.argv[1]](*sys.argv[2:])
