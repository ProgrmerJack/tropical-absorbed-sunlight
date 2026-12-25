"""The state of the ocean by month: sea temperature on boxes, area of the sea ice, and the predictors made of them."""

import numpy as np
import pandas as pd
import xarray as xr

from .grids import LATITUDES, LONGITUDES, to_boxes
from .months import TEACHING, departures
from .paths import CERES, OCEAN_BOXES, RAW, SERIES

GIVEN_TO_MODELS = ("pcmdi", "had")  # data sets from which models were run: PCMDI-AMIP 1.1.10 and HadISST 1.1
# Years over which a record from 2000 on is tied to the data given to the models
JOINING = ("2003-01", "2017-12")
ICE = ["ice N", "ice S"]
GLOBAL_SUNLIGHT = 340  # W m-2, arriving sunlight of the globe


def ocean_boxes(record, size=10):
    """Months, sea temperature on boxes of SIZE degrees between 60 S and 60 N, share of open ocean, ice area
    north and south.  The files are made by download/ocean_surface.py. Records: "pcmdi", "had", "oisst",
    "ersst", "cobe2".
    """
    data = np.load(OCEAN_BOXES / f"monthly_boxes_{record}_{size}.npz")
    return data["months"], data["sst"], data["share"], data["ice"]


def nsidc_ice():
    """Area of the sea ice north and south, million km2, by month since November 1978 (NSIDC Sea Ice Index)."""
    area = {}
    for hemisphere in ("N", "S"):
        parts = []
        for month in range(1, 13):
            table = pd.read_csv(
                RAW / "nsidc_index" / f"{hemisphere}_{month:02d}_extent_v4.0.csv", skipinitialspace=True
            )
            table.columns = [name.strip() for name in table.columns]
            values = table["area"].astype(float)
            parts.append(
                pd.Series(values.where(values > 0).values, [f"{y}-{month:02d}" for y in table["year"]])
            )
        area[hemisphere] = pd.concat(parts).sort_index().dropna()
    return pd.DataFrame(area)


def _calendar(months):
    return np.array([int(month[5:]) - 1 for month in months])


def _calendar_means(values, months, period):
    inside = (months >= period[0]) & (months <= period[1])
    return np.stack([values[inside & (_calendar(months) == k)].mean(0) for k in range(12)])


def _tied(values, months, reference, reference_months):
    """Departures of a record from its own calendar means of 2003-2017, set on those of the reference."""
    calendar = _calendar(months)
    own = _calendar_means(values, months, JOINING)[calendar]
    return values - own + _calendar_means(reference, reference_months, JOINING)[calendar]


def arriving_sunlight(south, north):
    """Arriving sunlight of a belt by calendar month, as a share of the global mean."""
    sun = (
        xr.open_dataset(CERES)
        .solar_mon.sel(time=slice(*JOINING))
        .mean("lon")
        .groupby("time.month")
        .mean()
        .values
    )
    latitude = np.arange(-89.5, 90)
    inside = (latitude > south) & (latitude < north)
    weights = np.cos(np.deg2rad(latitude[inside]))
    return sun[:, inside] @ weights / weights.sum() / GLOBAL_SUNLIGHT


def predictors(
    record="pcmdi", ice=None, size=10, period=TEACHING, taught="pcmdi", weigh_by_sunlight=True, last="2025-12"
):
    """What the relation reads: departures of the sea temperature of every box and of the ice area of both
    hemispheres.  Every departure is measured from the calendar means of PERIOD and multiplied by the arriving
    sunlight of its latitude and month; boxes are weighted by the root of their ocean area. TAUGHT is the
    ocean that the models were given. Another RECORD replaces it from the year 2000 on. ICE "nsidc" takes the
    ice area of the Sea Ice Index from 2000 on, "taught" that of the ocean given to the models; by default it
    is the ice of the record itself.
    """
    if record in GIVEN_TO_MODELS:
        taught = record
    months, temperature, share, ice_area = ocean_boxes(taught, size)
    given_months, given_ice = months, ice_area
    if record not in GIVEN_TO_MODELS:
        new_months, new_temperature, _, new_ice = ocean_boxes(record, size)
        keep = new_months <= last
        new_months, new_temperature, new_ice = new_months[keep], new_temperature[keep], new_ice[keep]
        old = months < new_months[0]
        temperature = np.concatenate(
            [temperature[old], _tied(new_temperature, new_months, temperature, months)]
        )
        ice_area = np.concatenate([ice_area[old], _tied(new_ice, new_months, ice_area, months)])
        months = np.r_[months[old], new_months]
    if ice:
        ice_area = pd.DataFrame(given_ice, given_months).reindex(months).values
    if ice == "nsidc":
        index = nsidc_ice().reindex(months)
        known = np.array([month >= "2000-01" for month in months]) & index.notna().all(axis=1).values
        tied = _tied_ice(index.values, months, ice_area)
        ice_area = np.where(known[:, None], tied, ice_area)

    calendar = _calendar(months)
    latitudes, longitudes = np.arange(-60 + size / 2, 60, size), np.arange(size / 2, 360, size)

    def sunlight(south, north):
        return arriving_sunlight(south, north) if weigh_by_sunlight else np.ones(12)

    by_row = np.stack([sunlight(centre - size / 2, centre + size / 2) for centre in latitudes], 1)[calendar]
    warmth = temperature - _calendar_means(temperature, months, period)[calendar]
    warmth = warmth * by_row[:, :, None] * np.sqrt(np.cos(np.deg2rad(latitudes))[:, None] * share)
    sea = share >= 0.3
    names = [
        f"{a:.0f},{o:.0f}" for i, a in enumerate(latitudes) for j, o in enumerate(longitudes) if sea[i, j]
    ]
    table = pd.DataFrame(warmth[:, sea], months, names)

    ice_departure = ice_area - _calendar_means(ice_area, months, period)[calendar]
    polar_sunlight = np.c_[sunlight(65, 85), sunlight(-75, -60)][calendar]
    table["ice N"], table["ice S"] = (ice_departure * polar_sunlight).T
    return table


def _tied_ice(index_values, months, given):
    calendar = _calendar(months)
    own = _calendar_means(np.nan_to_num(index_values), months, JOINING)[calendar]
    return index_values - own + _calendar_means(given, months, JOINING)[calendar]


def observed_predictors(record="oisst", **options):
    """Predictors of the observed ocean from January 2000 on:

    OISST 2.1 and the ice area of the Sea Ice Index.
    """
    return predictors(record, ice="nsidc", **options)["2000-01":]


def basin(box):
    """Ocean of a box, from its name "latitude,longitude"."""
    if box.startswith("ice"):
        return "ice of the Arctic" if box.endswith("N") else "ice of the Antarctic"
    latitude, longitude = map(float, box.split(","))
    eastern_shore = 260 if latitude > 10 else 280 if latitude > 0 else 290
    if 120 <= longitude < eastern_shore:
        name = "Pacific"
    elif 20 <= longitude < 120 and latitude < 30:
        name = "Indian"
    else:
        name = "Atlantic"
    belt = "northern" if latitude > 20 else "southern" if latitude < -20 else "tropical"
    return f"{belt} {name}"


def nino34():
    """Sea temperature of the central Pacific (5 S-5 N, 170-120 W), departures from 1991-2020: last months,
    highest years.
    """
    series = pd.read_csv(SERIES / "sea_temperature_nino34.csv", index_col=0).iloc[:, 0]
    series = departures(series, ("1991-01", "2020-12"))
    highest = (
        series[:"2025-12"]
        .groupby(series[:"2025-12"].index.str[:4])
        .max()
        .sort_values(ascending=False)
        .head(4)
    )
    return {
        "months": series["2025-09":].astype(float).round(2).to_dict(),
        "highest_month_of_earlier_years": highest.astype(float).round(2).to_dict(),
    }


def _mask_of_oisst():
    """Land mask of OISST (0.25 degree): latitudes, longitudes, 1 over the sea."""
    mask = xr.open_dataset(RAW / "oisst_sst" / "lsmask.oisst.nc")
    return mask.lat.values, mask.lon.values, (mask.lsmask.isel(time=0).values == 1).astype(float)


def share_of_ocean():
    """Share of sea in every box of 5 degrees."""
    latitude, longitude, sea = _mask_of_oisst()
    return to_boxes(sea, latitude, longitude)


def open_sea_cells():
    """Cells of 1 degree between 60 S and 60 N of which more than nine tenths are sea."""
    sea = _mask_of_oisst()[2]
    return (sea.reshape(180, 4, 360, 4).mean((1, 3)) > 0.9)[30:150]


def tropical_sectors():
    """Boxes of 5 degrees of the tropics by land and sea, by basin, and by the warm and the cool half of the
    sea.
    """
    tropics = (np.abs(LATITUDES) < 30)[:, None] & np.ones((36, 72), bool)
    sea = share_of_ocean() >= 0.5

    def between(west, east):
        inside = (LONGITUDES > west) & (LONGITUDES < east)
        return inside if west < east else (LONGITUDES > west) | (LONGITUDES < east)

    months, temperature, _, _ = ocean_boxes("pcmdi")
    months = np.array(months).astype(str)
    usual = temperature[(months >= "2003-01") & (months <= "2018-12")].mean(0)
    on_boxes = np.full((36, 72), np.nan)
    on_boxes[6:30] = np.repeat(np.repeat(usual, 2, 0), 2, 1)
    known = tropics & sea & np.isfinite(on_boxes)
    warm = on_boxes >= np.median(on_boxes[known])
    return {
        "tropical sea": tropics & sea,
        "tropical land": tropics & ~sea,
        "Indian Ocean": tropics & sea & between(40, 100),
        "Maritime Continent": tropics & between(100, 150),
        "western Pacific": tropics & sea & between(150, 200),
        "central and eastern Pacific": tropics & sea & between(200, 285),
        "tropical Atlantic": tropics & sea & between(290, 20),
        "Africa": tropics & ~sea & between(340, 55),
        "South and Central America": tropics & ~sea & between(260, 330),
        "warm half of the tropical sea": known & warm,
        "cool half of the tropical sea": known & ~warm,
    }


def land_share_1_degree():
    """Share of land in every cell of 1 degree, 90 S to 90 N, 0 to 360 E, from the mask of ERA5 (0.25 degree)."""
    mask = xr.open_dataset(RAW / "era5_invariant" / "era5_lsm.nc").lsm.squeeze()
    mask = mask.sortby("latitude").sel(latitude=slice(-89.99, 89.99)).sortby("longitude")
    rows, columns = np.floor(mask.latitude.values), np.floor(mask.longitude.values)
    shares = pd.DataFrame(mask.values.astype(float), rows, columns)
    return shares.groupby(level=0).mean().T.groupby(level=0).mean().T.values
