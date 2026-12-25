"""Satellite products and MERRA-2 from NASA's archives, reduced file by file.

The original files are large (a month of cloud fluxes 66 MB, of MODIS 360 MB, of hourly means 1 GB). Each is fetched, its sha256
is noted, the fields that the analyses need are kept, and the original is deleted. MANIFEST.json in every folder holds the
address, size and checksum of the originals. If the catalogue lists several files for one month, the one with the highest
configuration code is used.

Usage   python download/nasa_monthly.py DATASET FIRST LAST [--workers N]      for example  myd08_m3 2002-07 2025-12
        python download/nasa_monthly.py ssf_aqua 2003-01 2022-12              footprints: the 15th of every month
Writes  data/extract/<dataset>/<dataset>_YYYYMM.nc

Needs EARTHDATA_TOKEN. The products CLDPROP need their licence accepted once in the Earthdata profile.
"""

import argparse
import calendar
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import numpy as np
import requests
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sunlight.fetch import add_to_manifest, download, granules, secret, session
from sunlight.paths import REDUCED

# --- what is kept of a file ---------------------------------------------------------------------------------


def on_grid(fields, latitude, longitude, **more):
    """Dataset of (latitude, longitude) fields, or with leading axes: south to north, 0 to 360 E."""
    data = xr.Dataset(fields, {"lat": latitude, "lon": longitude, **more})
    return data.assign_coords(lon=data.lon % 360).sortby("lon").sortby("lat")


def hdf4(path):
    from pyhdf.SD import SD, SDC

    return SD(str(path), SDC.READ)


def modis(path):
    """MxD08_M3 collection 6.1, liquid clouds and aerosol."""
    names = (
        "Cloud_Optical_Thickness_Liquid_Mean_Mean",
        "Cloud_Effective_Radius_Liquid_Mean_Mean",
        "Cloud_Effective_Radius_37_Liquid_Mean_Mean",
        "Cloud_Optical_Thickness_37_Liquid_Mean_Mean",
        "Cloud_Water_Path_Liquid_Mean_Mean",
        "Cloud_Retrieval_Fraction_Liquid_FMean",
        "Cloud_Retrieval_Fraction_Liquid_Pixel_Counts",
        "Cloud_Fraction_Mean_Mean",
        "Cloud_Fraction_Day_Mean_Mean",
        "Aerosol_Optical_Depth_Land_Ocean_Mean_Mean",
        "AOD_550_Dark_Target_Deep_Blue_Combined_Mean_Mean",
    )
    file = hdf4(path)
    fields = {}
    for name in names:
        variable = file.select(name)
        attributes, stored = variable.attributes(), variable[:].astype(float)
        bad = stored == attributes["_FillValue"]
        if "valid_range" in attributes:
            low, high = attributes["valid_range"]
            bad |= (stored < low) | (stored > high)
        values = attributes.get("scale_factor", 1.0) * (stored - attributes.get("add_offset", 0.0))
        fields[name] = (("lat", "lon"), np.where(bad, np.nan, values).astype("f4"))
    return on_grid(fields, *(file.select(name)[:].astype(float) for name in ("YDim", "XDim")))


def continuity(path):
    """CLDPROP_M3, the cloud product with one algorithm for MODIS and VIIRS, under the names of MODIS."""
    import netCDF4

    names = [
        f"Cloud_{quantity}{band}_Liquid"
        for band in ("", "_37", "_16")
        for quantity in ("Optical_Thickness", "Effective_Radius")
    ]
    fields = {}
    with netCDF4.Dataset(path) as file:
        latitude, longitude = (file[name][:].astype(float) for name in ("latitude", "longitude"))
        for name in names:
            variable = file[name]["Mean"]
            values = np.ma.filled(variable[:].astype(float), np.nan)
            values = np.where(values == -9999.0, np.nan, values)
            if variable.dimensions == ("longitude", "latitude"):
                values = values.T
            fields[f"{name}_Mean_Mean"] = (("lat", "lon"), values.astype("f4"))
    return on_grid(fields, latitude, longitude)


def cloud_types(path):
    """CERES flux by cloud type:

    6 classes of optical depth by 7 layers of cloud-top pressure, and the totals.
    """
    import netCDF4

    by_type = {
        "amount": "Cloud_Properties_for_42_Cloud_Types/fbct_cld_amount",
        "amount_liq": "Cloud_Properties_for_42_Cloud_Types/fbct_cld_amount_liq",
        "sw": "Fluxes_for_42_Cloud_Types/fbct_toa_sw",
        "od": "Cloud_Properties_for_42_Cloud_Types/fbct_cld_od",
        "lwp": "Cloud_Properties_for_42_Cloud_Types/fbct_cld_lwp",
        "re_liq": "Cloud_Properties_for_42_Cloud_Types/fbct_cld_liq_radius",
    }
    totals = {
        "clr_sw": "FluxByCldTyp_Total_TOA_Fluxes/clr_toa_sw",
        "all_sw": "FluxByCldTyp_Total_TOA_Fluxes/all_toa_sw",
        "insol": "FluxByCldTyp_Total_TOA_Fluxes/toa_sw_insol",
        "cldtot": "FluxByCldTyp_Total_Cloud_Properties/cldtot_amount",
        "sza": "Regional_Information/sza",
    }
    fields = {}
    with netCDF4.Dataset(path) as file:
        for names, dims in (
            (by_type, ("od_bin", "press_layer", "lat", "lon")),
            (totals, ("lat", "lon")),
        ):
            for name, place in names.items():
                values = np.ma.filled(file[place][:].astype(float), np.nan)
                fields[name] = (dims, values.astype("f4"))
        latitude, longitude, layers = (
            file[name][:].astype(float) for name in ("latitude", "longitude", "press_layer")
        )
        code = file.ceres_configuration_code
    data = on_grid(fields, latitude, longitude, od_bin=np.arange(6), press_layer=layers)
    return data.assign_attrs(ceres_configuration_code=code)


def one_instrument(path, edge=90):
    """CERES SSF1deg-Month: one instrument alone, no geostationary data; sunlight and numbers of observations."""
    names = (
        "all_toa_sw_reg",
        "clr_toa_sw_reg",
        "toa_sw_insol_reg",
        "num_sw_obs_reg",
        "num_clr_sw_obs_reg",
    )
    file = hdf4(path)
    fields = {}
    for name in names:
        variable = file.select(name)
        values = variable[:].astype("f4")
        fill = variable.attributes().get("_FillValue")
        if fill is not None:
            missing = values >= np.float32(fill) * 0.99 if fill > 1e30 else values == np.float32(fill)
            values = np.where(missing, np.nan, values)
        fields[name] = (("lat", "lon"), values)
    data = on_grid(fields, *(file.select(name)[:].astype(float) for name in ("latitude", "longitude")))
    return data.sel(lat=slice(-edge, edge))


def by_hour(path):
    """CERES SYN1deg-MHour: monthly means for every hour (GMT), 60 S-60 N."""
    file = hdf4(path)
    fields = {}
    for name in ("obs_all_toa_lw", "obs_all_toa_sw", "toa_sw_insol"):
        values = file.select(name)[:].astype("f4")
        fields[name] = (("hour", "lat", "lon"), np.where(values > 1e30, np.nan, values))
    place = (file.select(name)[:].astype(float) for name in ("latitude", "longitude"))
    return on_grid(fields, *place, hour=np.arange(24)).sel(lat=slice(-60, 60))


def misr_grid():
    return 89.5 - np.arange(180.0), -179.5 + np.arange(360.0)


def misr_heights(path):
    """MISR MIL3MCOD: counts by cloud-top height (16) and optical depth (8), and all counts."""
    file = hdf4(path)
    counts = file.select("Cloud Top Height - Optical Depth Histogram (Best Camera)")[:]
    looks = file.select("Total Counts (Best Camera)")[:]
    fields = {
        "hist": (("lat", "lon", "hbin", "odbin"), counts.astype("u4")),
        "total": (("lat", "lon"), looks.astype("u4")),
    }
    return on_grid(fields, *misr_grid(), hbin=np.arange(16), odbin=np.arange(8))


def misr_albedo(path):
    """MISR MIL3MAL version 6: albedo in four bands and broadband (the fifth)."""
    albedo = hdf4(path).select("Expansive albedo average - 1 deg")[:].astype("f4")
    fields = {"albedo": (("lat", "lon", "band"), np.where(albedo < 0, np.nan, albedo))}
    return on_grid(fields, *misr_grid(), band=np.arange(5))


def misr_broadband(path):
    file = hdf4(path)
    fields = {}
    for name, variable in (
        ("albedo_bb", "Expansive albedo average - 1 deg"),
        ("insol_bb", "Expansive albedo solar insolation - 1 deg"),
    ):
        values = file.select(variable)[:][:, :, 4].astype("f4")
        fields[name] = (("lat", "lon"), np.where(values < 0, np.nan, values))
    return on_grid(fields, *misr_grid())


def merra2(path, names):
    """Fields of MERRA-2 on its own grid of 0.5 by 0.625 degree."""
    with xr.open_dataset(path, engine="netcdf4") as file:
        data = file[list(names)].load().isel(time=0, drop=True)
    return data.assign_coords(lon=(data.lon % 360).round(4) % 360).sortby("lon").sortby("lat")


# --- footprints of bright cloud -----------------------------------------------------------------------------

LOW_CLOUD, DEEP_CLOUD = 1, 2


def bright_clouds(geometry, layer, coverage, water, images, red):
    """Footprints of closed low liquid cloud over the sea and of deep convective cloud between 30 S and 30 N,
    or None.  GEOMETRY, LAYER: values of the footprints; COVERAGE: per cent clear, first layer, second layer,
    overlap.
    """
    usable = (geometry["sza"] < 70) & (geometry["vza"] < 50) & (geometry["insol"] > 0)
    usable &= np.isfinite(geometry["sw_rad"]) & (geometry["sw_rad"] > 0) & np.isfinite(images[red])
    covered = geometry["overcast"] >= 99
    one_layer = (coverage[:, 1] >= 99) & (np.nan_to_num(coverage[:, 2:4]) == 0).all(1)
    low = usable & water & covered & one_layer & (layer["phase"] <= 1.1) & (layer["ctp"] > 680)
    low &= np.isfinite(layer["tau"])
    deep = usable & (np.abs(geometry["lat"]) <= 30) & covered & (layer["ctt"] < 210) & (layer["tau"] > 40)
    keep = low | deep
    if not keep.any():
        return None
    fields = {
        name: ("fp", values[keep].astype("f8" if name == "time" else "f4"))
        for name, values in (geometry | layer | images).items()
    }
    fields["cls"] = ("fp", np.where(low[keep], LOW_CLOUD, DEEP_CLOUD).astype("i1"))
    return xr.Dataset(fields)


def water_below(surface_types, shares):
    """At least 99 % of the footprint is water (type 17)."""
    return ((surface_types == 17) * np.where(shares <= 100, np.nan_to_num(shares), 0)).sum(1) >= 99


def footprints_modis(path):
    """CERES SSF Edition 4A on Terra or Aqua with the radiances of MODIS in the same footprints."""
    file = hdf4(path)

    def read(name):
        variable = file.select(name)
        values = variable[:].astype(float)
        fill = variable.attributes().get("_FillValue")
        return np.where((values == fill) | (np.abs(values) > 3e38), np.nan, values)

    geometry = {
        "time": "Time of observation",
        "lon": "Longitude of CERES FOV at surface",
        "sza": "CERES solar zenith at surface",
        "vza": "CERES viewing zenith at surface",
        "raa": "CERES relative azimuth at surface",
        "sw_rad": "CERES SW radiance - upwards",
        "sw_flux": "CERES SW TOA flux - upwards",
        "insol": "TOA Incoming Solar Radiation",
        "overcast": "All subpixel overcast cloud area percent coverage",
        "pw": "Precipitable water",
    }
    layer = {
        "tau": "Mean visible optical depth for cloud layer",
        "logtau": "Mean logarithm of visible optical depth for cloud layer",
        "re37": "Mean water particle radius for cloud layer (3.7)",
        "re21": "Mean water particle radius for cloud layer (2.1)",
        "lwp": "Mean liquid water path for cloud layer (3.7)",
        "ctp": "Mean cloud top pressure for cloud layer",
        "ctt": "Mean cloud top temperature for cloud layer",
        "phase": "Mean cloud particle phase for cloud layer (3.7)",
    }
    geometry = {name: read(variable) for name, variable in geometry.items()}
    geometry["lat"] = 90.0 - read("Colatitude of CERES FOV at surface")
    layer = {name: read(variable)[:, 0] for name, variable in layer.items()}
    first = read("Mean imager radiances over full CERES FOV")
    second = read("Additional mean imager radiances over full CERES FOV")
    images = dict(zip(("img_0469", "img_0645", "img_0858"), first.T))
    images |= dict(zip(("img_0555", "img_1240", "img_2130"), second.T))
    water = water_below(
        file.select("Surface type index")[:],
        file.select("Surface type percent coverage")[:].astype(float),
    )
    coverage = read("Clear/layer/overlap percent coverages")
    return bright_clouds(geometry, layer, coverage, water, images, "img_0645")


def footprints_viirs(path):
    """CERES SSF Edition 1C on NOAA-20 with the radiances of VIIRS; channels are found by their wavelength."""
    import netCDF4

    with netCDF4.Dataset(path) as file:

        def read(name):
            return np.ma.filled(file[name][:].astype(float), np.nan)

        geometry = {
            "time": "Time_and_Position/julian_observation_time",
            "lat": "Time_and_Position/instrument_fov_latitude",
            "lon": "Time_and_Position/instrument_fov_longitude",
            "sza": "Viewing_Angles/solar_zenith_angle",
            "vza": "Viewing_Angles/view_zenith_angle",
            "raa": "Viewing_Angles/relative_azimuth_angle",
            "sw_rad": "Unfiltered_Radiances/shortwave_radiance",
            "sw_flux": "TOA_and_Surface_Fluxes/toa_shortwave_flux",
            "insol": "TOA_and_Surface_Fluxes/toa_incoming_solar_radiation",
            "overcast": "Footprint_Imager_Radiance_Statistics/imager_overcast_coverage",
            "pw": "Full_Footprint_Area/precipitable_water",
        }
        layer = {
            "tau": "cloud_optical_depth_mean",
            "logtau": "cloud_optical_depth_log_mean",
            "re37": "cloud_water_particle_radius_37um_mean",
            "re21": "cloud_water_particle_radius_21um_mean",
            "lwp": "cloud_liquid_water_path_37um_mean",
            "ctp": "cloud_top_pressure_mean",
            "ctt": "cloud_top_temperature_mean",
            "phase": "cloud_particle_phase_37um_mean",
        }
        geometry = {name: read(variable) for name, variable in geometry.items()}
        layer = {name: read(f"Cloudy_Footprint_Area/{variable}")[:, 0] for name, variable in layer.items()}
        coverage = read("Cloudy_Footprint_Area/layers_coverages")
        water = water_below(
            np.ma.filled(file["Surface_Map/surface_igbp_type"][:], -1),
            read("Surface_Map/surface_igbp_type_coverage"),
        )
        images = {}
        for group, prefix, channels in (
            ("Footprint_Imager", "imager", {"img_0488": 0.488, "img_0640": 0.64, "img_0865": 0.865}),
            (
                "Additional_Footprint_Imager",
                "imager_addl",
                {"img_0555": 0.555, "img_1240": 1.24, "img_1610": 1.61},
            ),
        ):
            radiance = read(f"{group}_Radiance_Statistics/{prefix}_full_fov_radiance_mean")
            wavelength = read(f"{group}_Radiance_Statistics/{prefix}_central_wavelength")
            for name, wanted in channels.items():
                of_channel = np.where(np.abs(wavelength - wanted) < 0.01, radiance, np.nan)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)  # footprints of the night have no value
                    images[name] = np.nanmax(of_channel, axis=1)
    return bright_clouds(geometry, layer, coverage, water, images, "img_0640")


# --- datasets -----------------------------------------------------------------------------------------------

DATASETS = {  # folder: name and version in the catalogue, what is kept
    "myd08_m3": ("MYD08_M3", "6.1", modis),
    "mod08_m3": ("MOD08_M3", "6.1", modis),
    "cldprop_snpp": ("CLDPROP_M3_VIIRS_SNPP", "1.1", continuity),
    "cldprop_n20": ("CLDPROP_M3_VIIRS_NOAA20", "1.1", continuity),
    "fbct42_ta_4a": ("CER_FluxByCldTyp-Month_Terra-Aqua-MODIS", "Edition4A", cloud_types),
    "fbct42_n20_1b": ("CER_FluxByCldTyp-Month_NOAA20-VIIRS", "Edition1B", cloud_types),
    "ssf1deg_terra": ("CER_SSF1deg-Month_Terra-MODIS", "Edition4A", partial(one_instrument, edge=60)),
    "ssf1deg_aqua": ("CER_SSF1deg-Month_Aqua-MODIS", "Edition4A", partial(one_instrument, edge=60)),
    "ssf1deg_aqua_sw": ("CER_SSF1deg-Month_Aqua-MODIS", "Edition4A", one_instrument),
    "ssf1deg_n20_sw": ("CER_SSF1deg-Month_NOAA20-VIIRS", "Edition1C", one_instrument),
    "syn1deg_mhour_lw": ("CER_SYN1deg-MHour_Terra-Aqua-NOAA20", "Edition4B", by_hour),
    "misr_cod_g": ("MIL3MCOD", "001", misr_heights),
    "misr_mal": ("MIL3MAL", "006", misr_broadband),
    "misr_mal_spec": ("MIL3MAL", "006", misr_albedo),
    "m2tmnxaer": ("M2TMNXAER", "5.12.4", partial(merra2, names=["TOTEXTTAU"])),
    "m2tmnxslv": ("M2TMNXSLV", "5.12.4", partial(merra2, names=["SLP", "U10M", "V10M"])),
    "ssf_aqua": ("CER_SSF_Aqua-FM3-MODIS", "Edition4A", footprints_modis),
    "ssf_terra": ("CER_SSF_Terra-FM1-MODIS", "Edition4A", footprints_modis),
    "ssf_n20": ("CER_SSF_NOAA20-FM6-VIIRS", "Edition1C", footprints_viirs),
}
HOURLY = ("ssf_aqua", "ssf_terra", "ssf_n20")
LAADS = ("myd08_m3", "mod08_m3", "cldprop_snpp", "cldprop_n20")  # the archive of these four


def current_address(address, connection):
    """The archive of MODIS replaces files under new names while the catalogue keeps the old one: find the
    newest.
    """
    if "ladsweb" not in address or connection.head(address, timeout=60).status_code != 404:
        return address
    folder, name = address.rsplit("/", 1)
    beginning = ".".join(name.split(".")[:3])
    listing = connection.get(folder + ".json", timeout=120).json()["content"]
    same = sorted(
        (entry["name"], entry["downloadsLink"]) for entry in listing if entry["name"].startswith(beginning)
    )
    return same[-1][1] if same else address


def reduce_one(dataset, granule, token):
    """Fetch one file, keep what is needed, delete the original; name of the result and its entry in the
    manifest.
    """
    folder, reduce = REDUCED / dataset, DATASETS[dataset][2]
    stamp = "".join(c for c in granule["start"][: 13 if dataset in HOURLY else 7] if c.isdigit())
    result = folder / f"{dataset}_{stamp}.nc"
    if result.exists():
        return result.name, None
    connection = session(token)
    address = current_address(granule["address"], connection)
    original = folder / f".{stamp}{Path(address).suffix}"
    try:
        checksum = download(address, original, connection)
        size = original.stat().st_size
        data = reduce(original)
    finally:
        original.unlink(missing_ok=True)
    if data is None:  # an hour without such footprints
        data = xr.Dataset(attrs={"empty": 1})
    elif dataset not in HOURLY:
        data = data.expand_dims(time=[np.datetime64(f"{stamp[:4]}-{stamp[4:]}-15", "ns")])
    data.attrs.update(source_url=address, source_sha256=checksum)
    data.to_netcdf(result, encoding={name: {"zlib": True, "complevel": 4} for name in data.data_vars})
    return result.name, {"source_url": address, "source_bytes": size, "source_sha256": checksum}


def periods(dataset, first, last):
    """Time ranges to ask the catalogue for: everything at once, or for footprints the 15th of every month."""
    if dataset not in HOURLY:
        year, month = map(int, last.split("-"))
        return [f"{first}-01T00:00:00Z,{last}-{calendar.monthrange(year, month)[1]:02d}T23:59:59Z"]
    months = [f"{y}-{m:02d}" for y in range(int(first[:4]), int(last[:4]) + 1) for m in range(1, 13)]
    return [f"{m}-15T00:00:00Z,{m}-15T23:59:59Z" for m in months if first <= m <= last]


def main():
    arguments = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    arguments.add_argument("dataset", choices=DATASETS)
    arguments.add_argument("first")
    arguments.add_argument("last")
    arguments.add_argument("--workers", type=int, default=4)
    chosen = arguments.parse_args()
    name, version, _ = DATASETS[chosen.dataset]
    folder = REDUCED / chosen.dataset
    folder.mkdir(parents=True, exist_ok=True)
    provider = "LAADS" if chosen.dataset in LAADS else None
    found = {}
    for period in periods(chosen.dataset, chosen.first, chosen.last):
        for granule in granules(name, version, period, provider):
            if chosen.first <= granule["start"][:7] <= chosen.last:
                slot = granule["start"][: 13 if chosen.dataset in HOURLY else 7]
                found[slot] = max(found.get(slot, granule), granule, key=lambda g: g["title"])
    print(f"{len(found)} files", flush=True)
    token = secret("EARTHDATA_TOKEN")
    failed = []
    with ProcessPoolExecutor(
        chosen.workers
    ) as pool:  # processes, because the HDF libraries are not thread-safe
        jobs = {pool.submit(reduce_one, chosen.dataset, g, token): g["title"] for g in found.values()}
        for job in as_completed(jobs):
            try:
                result, entry = job.result()
            except (requests.RequestException, OSError, KeyError, ValueError) as error:
                failed.append(f"{jobs[job]}: {type(error).__name__} {error}")
                continue
            if entry:
                add_to_manifest(folder, {result: entry})
                print(f"  {result}", flush=True)
    if failed:
        raise SystemExit("not fetched:\n  " + "\n  ".join(failed))


if __name__ == "__main__":
    main()
