"""Small public records, kept as their providers publish them, and the global heat content of the ocean.

Global temperature (HadCRUT5, GISTEMP), assessed forcing (IGCC 2025), ocean heat content (NCEI and IAP), sensitivities of models
(Zelinka), trends of 285 runs (Myhre et al.), net radiation over other ocean records (Van Loon et al.), radiative kernels (Huang
and Huang), ice cloud by local hour (Deutloff), sources of sulphur dioxide (NASA), water vapour from microwave instruments (Remote
Sensing Systems), CERES EBAF, and the land mask of ERA5.

Usage   python download/small_records.py [NAME ...]        for example  hadcrut5 gistemp
The catalogue of sulphur dioxide and CERES need EARTHDATA_TOKEN, the land mask CDSAPI_KEY; all others are open. Some files are
replaced by their providers every month or year; the checksums of the files used here are in the archive (data/README.md).
"""

import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sunlight.fetch import add_to_manifest, download, granules, read, secret, session
from sunlight.paths import CERES, CERES_TOA, RAW, SERIES

ZENODO = "https://zenodo.org/api/records/{}/files/{}/content"
MENDELEY = "https://data.mendeley.com/public-files/datasets/vmg3s67568/files/{}/file_downloaded"
FEEDBACK = ("satellite", "CFMIP", "E3SMv2", "HadGEM3", "reconstructions")
FILES = {
    "hadcrut5": {
        "HadCRUT.5.1.0.0.analysis.summary_series.global.annual.csv": "https://www.metoffice.gov.uk/hadobs/hadcrut5/data/"
        "HadCRUT.5.1.0.0/analysis/diagnostics/HadCRUT.5.1.0.0.analysis.summary_series.global.annual.csv"
    },
    "gistemp": {"GLB.Ts+dSST.csv": "https://data.giss.nasa.gov/gistemp/tabledata_v4/GLB.Ts+dSST.csv"},
    "igcc2025": {"data-IGCC-2025a.zip": ZENODO.format(21494229, "ClimateIndicator/data-IGCC-2025a.zip")},
    "ncei_ohc": {
        f"3month_h22-w0-2000m{months}.dat": "https://www.ncei.noaa.gov/data/oceans/woa/DATA_ANALYSIS/3M_HEAT_CONTENT/DATA/"
        f"basin/3month/h22-w0-2000m{months}.dat"
        for months in ("1-3", "4-6", "7-9", "10-12")
    },
    "zelinka_ecs": {
        "cmip56_forcing_feedback_ecs.json": "https://raw.githubusercontent.com/mzelinka/cmip56_forcing_feedback_ecs/master/"
        "cmip56_forcing_feedback_ecs.json"
    },
    "myhre2025": {"lw_sw_yr23_histssp585.txt": ZENODO.format(15087491, "lw_sw_yr23_histssp585.txt")},
    "feedback_runs_2026": {
        f"{'NF' if name == 'satellite' else ''}RTl_tas2Rg_amip_trend_random_{name}.nc": ZENODO.format(
            19958908, f"{'NF' if name == 'satellite' else ''}RTl_tas2Rg_amip_trend_random_{name}.nc"
        )
        for name in FEEDBACK
    },
    "era5_kernels_huang2023": {
        "ERA5_kernel_wv_sw_nodp_TOA.nc": MENDELEY.format("5ae1fd79-c1b1-44d1-a9c8-730de9bfb86d")
    },
}


def plain(folder):
    for name, address in FILES[folder].items():
        path = RAW / folder / name
        if not path.exists():
            add_to_manifest(path.parent, {name: {"url": address, "sha256": download(address, path)}})


def ceres():
    """EBAF and EBAF-TOA; the provider replaces the file every month by a longer one."""
    connection = session(secret("EARTHDATA_TOKEN"))
    for path, product in ((CERES, "CERES_EBAF"), (CERES_TOA, "CERES_EBAF-TOA")):
        newest = granules(product, "Edition4.2.1")[-1]["address"]
        path = path.parent / Path(newest).name
        if not path.exists():
            add_to_manifest(
                path.parent, {path.name: {"url": newest, "sha256": download(newest, path, connection)}}
            )
        print(f"  {path.name}; the scripts read {CERES.name} and {CERES_TOA.name}", flush=True)


def so2_catalogue():
    name = "MSAQSO2L4_2005-2025_v02-00_20260814.nc"
    address = f"https://data.gesdisc.earthdata.nasa.gov/data/SO2/MSAQSO2L4.2/{name}"
    path = RAW / "so2_catalogue" / name
    if not path.exists():
        checksum = download(address, path, session(secret("EARTHDATA_TOKEN")), starts_with=b"\x89HDF")
        add_to_manifest(path.parent, {name: {"url": address, "sha256": checksum}})


def deutloff2026():
    """Three files out of one archive."""
    folder = RAW / "deutloff2026"
    address = ZENODO.format(22920629, "diurnal_cycle_publication.zip")
    names = ("SW_in_daily_cycle.nc", "binned_hc_albedo_iwp.nc", "ccic_2d_monthly_all_weighted.nc")
    if all((folder / name).exists() for name in names):
        return
    archive = folder / "archive.zip"
    checksum = download(address, archive)
    with zipfile.ZipFile(archive) as packed:
        for member in packed.namelist():
            if Path(member).name in names:
                (folder / Path(member).name).write_bytes(packed.read(member))
    archive.unlink()
    add_to_manifest(folder, {name: {"url": address, "sha256 of the archive": checksum} for name in names})


def rss_vapor():
    """Column of water vapour, all microwave instruments together, 1988-2025. The provider asks everyone to fetch it from its own
    server, and replaces it every January by a longer one.
    """
    path = RAW / "rss_vapor" / "merged_vapor_1988-2025.nc"
    address = f"https://data.remss.com/vapor/monthly_1deg/{path.name}"
    if not path.exists():
        add_to_manifest(path.parent, {path.name: {"url": address, "sha256": download(address, path)}})


def era5_invariant():
    import cdsapi

    path = RAW / "era5_invariant" / "era5_lsm.nc"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        request = {
            "product_type": ["reanalysis"],
            "variable": ["land_sea_mask"],
            "year": ["2010"],
            "month": ["01"],
            "day": ["01"],
            "time": ["00:00"],
            "data_format": "netcdf",
            "download_format": "unarchived",
        }
        client = cdsapi.Client(url="https://cds.climate.copernicus.eu/api", key=secret("CDSAPI_KEY"))
        client.retrieve("reanalysis-era5-single-levels", request, str(path))


IAP = "http://www.ocean.iap.ac.cn/ftp/cheng/IAPv4.2_Ocean_Heat_Content_anomaly_0_6000m/Monthly/"
LAYERS = {"OHC2000": "0-2000 m (ZJ)", "OHC6000": "0-6000 m (ZJ)"}


def iap_ohc():
    """Heat content of the world ocean from maps of 1 degree, zettajoule, against 1981-2010 -> results/series/ocean_heat_iap.csv.

    The maps were read in October 2026. Since December 2026 the server has sent a certificate that Python does not accept.
    """
    months = pd.period_range("2005-01", "2026-06", freq="M")
    rows = []
    for month in months:
        content = read(f"{IAP}OHCa_IAP_0_6000m_year_{month.year}_month_{month.month:02d}.nc")
        with xr.open_dataset(io.BytesIO(content), engine="scipy") as data:
            latitude = data.lat.values.astype(float)
            ring = np.sin(np.deg2rad(latitude + 0.5)) - np.sin(np.deg2rad(latitude - 0.5))
            area = (6.371e6**2 * np.deg2rad(1.0) * ring)[:, None]
            fields = [data[layer].values.astype(float) for layer in LAYERS]
        rows.append(
            [float((np.where(np.abs(field) < 1e29, field, 0) * area).sum()) / 1e21 for field in fields]
        )
    table = pd.DataFrame(rows, pd.Index([str(month) for month in months], name="month"), LAYERS.values())
    table.round(4).to_csv(SERIES / "ocean_heat_iap.csv")


OTHERS = {
    "ceres": ceres,
    "so2_catalogue": so2_catalogue,
    "deutloff2026": deutloff2026,
    "rss_vapor": rss_vapor,
    "era5_invariant": era5_invariant,
    "iap_ohc": iap_ohc,
}

if __name__ == "__main__":
    for name in sys.argv[1:] or (*FILES, *OTHERS):
        if name in FILES:
            plain(name)
        else:
            OTHERS[name]()
