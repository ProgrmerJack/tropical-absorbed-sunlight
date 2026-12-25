"""Sea-surface temperature and sea ice: the ocean that the models were given, and the observed ocean to October 2026.

  given      PCMDI-AMIP 1.1.10 (1870-2022) and HadISST 1.1 (1870-2025) as prepared for climate models (input4MIPs, ESGF)
  observed   OISST 2.1 (temperature and ice), ERSSTv5 and COBE-SST 2, monthly, from the Physical Sciences Laboratory of NOAA
  ice        area of the sea ice, NSIDC Sea Ice Index version 4
  boxes      means over the open ocean of boxes of 10 degrees, 60 S-60 N, and ice area by hemisphere
             -> data/extract/ace_ocean/monthly_boxes_<record>_10.npz; central Pacific -> results/series/sea_temperature_nino34.csv

The archives of NOAA extend their files every month; the analyses use the months to October 2026. Public, no login; about 7 GB,
of which only the boxes, the land mask of OISST and the tables of the ice index are needed afterwards.

Usage   python download/ocean_surface.py [given] [observed] [ice] [boxes]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sunlight.fetch import add_to_manifest, download, esgf_download, esgf_files
from sunlight.grids import edges, overlap
from sunlight.paths import OCEAN_BOXES, RAW, SERIES

GIVEN = {
    "had": "input4MIPs_SSTsAndSeaIce_CFMIP_ImperialCollege-AMIP-HadISST1p1-1-0_gr_187001-202512.nc",
    "pcmdi": "input4MIPs_SSTsAndSeaIce_CMIP_PCMDI-AMIP-1-1-10_gn_187001-202212.nc",
}
NOAA = "https://downloads.psl.noaa.gov/Datasets/"
OBSERVED = {
    "oisst_sst/sst.mon.mean.nc": "noaa.oisst.v2.highres/sst.mon.mean.nc",
    "oisst_sst/lsmask.oisst.nc": "noaa.oisst.v2.highres/lsmask.oisst.nc",
    "oisst_icec/icec.mon.mean.nc": "noaa.oisst.v2.highres/icec.mon.mean.nc",
    "sst_history/ersstv5.nc": "noaa.ersst.v5/sst.mnmean.nc",
    "sst_history/cobe2.nc": "COBE2/sst.mon.mean.nc",
}
RECORDS = {
    "oisst": "oisst_sst/sst.mon.mean.nc",
    "ersst": "sst_history/ersstv5.nc",
    "cobe2": "sst_history/cobe2.nc",
}
ICE_INDEX = "https://noaadata.apps.nsidc.org/NOAA/G02135/{folder}/monthly/data/{name}"
EARTH_RADIUS = 6.371  # thousand km, so that areas are in million km2
ROWS, COLUMNS = np.arange(-55, 60, 10.0), np.arange(5, 360, 10.0)


def given():
    folder = RAW / "amip_ocean"
    folder.mkdir(parents=True, exist_ok=True)
    for variable in ("tosbcs", "siconcbcs"):
        files = esgf_files(project="input4MIPs", variable_id=variable)
        for ending in GIVEN.values():
            name = f"{variable}_{ending}"
            if not (folder / name).exists():
                _, address = esgf_download(name, files[name], folder)
                add_to_manifest(folder, {name: {"url": address, "sha256": files[name][1]}})


def observed():
    for name, place in OBSERVED.items():
        path = RAW / name
        if not path.exists():
            checksum = download(NOAA + place, path)
            add_to_manifest(path.parent, {path.name: {"url": NOAA + place, "sha256": checksum}})


def ice():
    folder = RAW / "nsidc_index"
    for letter, hemisphere in (("N", "north"), ("S", "south")):
        for month in range(1, 13):
            name = f"{letter}_{month:02d}_extent_v4.0.csv"
            address = ICE_INDEX.format(folder=hemisphere, name=name)
            if not (folder / name).exists():
                checksum = download(address, folder / name)
                add_to_manifest(folder, {name: {"url": address, "sha256": checksum}})


# --- boxes --------------------------------------------------------------------------------------------------


def land_mask():
    mask = xr.open_dataset(RAW / "oisst_sst" / "lsmask.oisst.nc")
    return mask.lat.values, mask.lon.values, (mask.lsmask.isel(time=0).values == 1).astype(float)


def share_of_sea(latitude, longitude):
    """Share of sea in the cells of another grid."""
    rows_of_mask, columns_of_mask, sea = land_mask()
    rows = overlap(rows_of_mask, latitude)
    columns = overlap(columns_of_mask, longitude % 360, longitude=True)
    return rows @ sea @ columns.T / (rows.sum(1)[:, None] * columns.sum(1)[None])


def means_over_boxes(fields, sea, latitude, longitude):
    """Means over the cells of SEA (true or false) of every box, and the share of the box that they cover."""
    rows, columns = overlap(latitude, ROWS), overlap(longitude % 360, COLUMNS, longitude=True)
    covered = rows @ sea.astype(float) @ columns.T
    whole = rows @ np.ones(sea.shape) @ columns.T
    means = [rows @ np.where(sea, np.nan_to_num(f), 0).astype(float) @ columns.T for f in fields]
    return np.stack(means) / np.maximum(covered, 1e-9), covered / whole


def ice_area(concentration, latitude):
    """Area of the ice north and south of the equator, million km2; CONCENTRATION from 0 to 1."""
    ring = np.abs(np.diff(np.sin(np.deg2rad(np.clip(edges(latitude), -90, 90)))))
    cell = 2 * np.pi * EARTH_RADIUS**2 * ring / concentration.shape[-1]
    rows = np.nan_to_num(concentration).sum(-1) * cell
    return np.stack([rows[..., latitude > 0].sum(-1), rows[..., latitude < 0].sum(-1)], -1)


def months_of(times):
    return np.array([str(time)[:7] for time in times])


def boxes_of_given(record):
    """The files hold values for the middle of the months, between which the models draw straight lines.

    The mean of a month is therefore 1/8, 6/8, 1/8 of three neighbours.
    """
    calendar = xr.coders.CFDatetimeCoder(use_cftime=True)
    temperature, concentration = (
        xr.open_dataset(RAW / "amip_ocean" / f"{name}_{GIVEN[record]}", decode_times=calendar)[name]
        for name in ("tosbcs", "siconcbcs")
    )
    latitude, longitude = temperature.lat.values, temperature.lon.values
    sea = share_of_sea(latitude, longitude)
    parts, areas = [], []
    for start in range(0, temperature.sizes["time"], 120):
        some = slice(start, start + 120)
        means, share = means_over_boxes(temperature[some].values, sea > 0.5, latitude, longitude)
        parts.append(means)
        ice_share = np.clip(np.nan_to_num(concentration[some].values.astype(float)), 0, 100) / 100
        areas.append(ice_area(ice_share * sea, latitude))

    def monthly(middle):
        inner = (middle[:-2] + 6 * middle[1:-1] + middle[2:]) / 8
        return np.concatenate([middle[:1], inner, middle[-1:]])

    months = np.array([f"{time.year}-{time.month:02d}" for time in temperature.time.values])
    return months, monthly(np.concatenate(parts)), share, monthly(np.concatenate(areas))


def boxes_of_observed(record):
    """From 2000 on, with the ice of OISST."""
    since = slice("2000-01", None)
    temperature = xr.open_dataset(RAW / RECORDS[record]).sst.sel(time=since)
    sea = np.isfinite(temperature.isel(time=0).values)
    if record == "oisst":
        sea &= land_mask()[2] == 1
    months = months_of(temperature.time.values)
    fields = (temperature.isel(time=i).values for i in range(len(months)))
    means, share = means_over_boxes(fields, sea, temperature.lat.values, temperature.lon.values)
    ice = xr.open_dataset(RAW / "oisst_icec" / "icec.mon.mean.nc").icec.sel(time=since)
    areas = [ice_area(ice.isel(time=i).values, ice.lat.values) for i in range(ice.sizes["time"])]
    areas = np.stack(areas)
    areas = areas / (100 if areas.max() > 50 else 1)  # older files are in per cent
    number = min(len(means), len(areas))
    return months[:number], means[:number], share, areas[:number]


def central_pacific():
    """OISST between 5 S and 5 N, 170 and 120 W, from 1991."""
    region = xr.open_dataset(RAW / RECORDS["oisst"]).sst.sel(
        time=slice("1991-01", None), lat=slice(-5, 5), lon=slice(190, 240)
    )
    weights = np.cos(np.deg2rad(region.lat)) * np.isfinite(region)
    mean = (region * weights).sum(("lat", "lon")) / weights.sum(("lat", "lon"))
    name = "sea temperature, 5 S-5 N, 170-120 W (deg C)"
    return pd.Series(mean.values, pd.Index(months_of(region.time.values), name="month"), name=name)


def boxes():
    OCEAN_BOXES.mkdir(parents=True, exist_ok=True)
    for record in (*GIVEN, *RECORDS):
        path = OCEAN_BOXES / f"monthly_boxes_{record}_10.npz"
        if not path.exists():
            months, means, share, ice = (boxes_of_given if record in GIVEN else boxes_of_observed)(record)
            np.savez(path, months=months, sst=means, share=share, ice=ice)
            print(f"  {path.name}: {months[0]} to {months[-1]}", flush=True)
    central_pacific().round(4).to_csv(SERIES / "sea_temperature_nino34.csv")


STAGES = {"given": given, "observed": observed, "ice": ice, "boxes": boxes}

if __name__ == "__main__":
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
