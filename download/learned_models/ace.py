"""Four learned atmosphere models of the Allen Institute for AI over the observed ocean of 2000-2026 (Supplementary Note 8).

ACE2S-SHiELD+ (copy `shield_plus`), ACE2-SHiELD (copy `shield`), ACE2-EAMv3 (stages eam_*) and ACE2.5-ERA5 (stages light*). None of
the first three follows the satellites closely enough to be read, and the last has been trained on the years in question; no
result of the paper rests on these runs. Their global means are in results/series/learned_models.json. The script is kept as it
was used; a run needs a graphics card with 8 GB and takes about 18 minutes for a model year of ACE2S-SHiELD+.

Environment: python 3.13 with torch 2.9.1, fme, huggingface_hub, h5netcdf, h5py. Weights and starting states from
https://huggingface.co/allenai (Apache 2.0) belong into data/raw/ace/{shield_plus,shield,eamv3,era5_25}/, the yearly mean CO2 of NOAA
GML (co2_annmean_gl.txt) into data/raw/ace/co2/.

  ocean                                 sea temperature and ice of ERA5 every fifth day, on the grid of the models
  forcing [era5] [YEARS]                input of the two SHiELD models: observed ocean, the same sun in every year, CO2
  run NAME FIRST LAST MEMBERS SEED [era5] [COPY]     monthly means -> data/learned_models/NAME/
  eam_fixed | eam_forcing | eam NAME FIRST LAST MEMBERS          the same for ACE2-EAMv3
  light_input | light NAME MEMBERS SEED                        the same for ACE2.5-ERA5 on 4 degrees
  collect                               global means of all runs, of the physical model SHiELD, of CAMulator (camulator.py) and of
                                        cBottle-1.3 (comparison AIMIP, https://s3.dkrz.cloud/ai-mip/) -> results/series

Usage   python download/learned_models/ace.py STAGE [ARGUMENTS]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json
import shutil
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import xarray as xr

from sunlight.grids import overlap
from sunlight.paths import RAW, REDUCED, ROOT, SERIES

ACE = RAW / "ace"
NAMES = ("USWRFtoa", "ULWRFtoa", "DSWRFsfc", "USWRFsfc", "PRATEsfc")
OCEAN = REDUCED / "ace_ocean"


def grid():
    """Latitudes (south to north) and longitudes of the models' grid."""
    d = xr.open_dataset(ACE / "shield_plus/ic_amip.nc", decode_times=False)
    return d.grid_yt.values.astype(float), d.grid_xt.values.astype(float)


def ocean(name="era5"):
    OCEAN.mkdir(parents=True, exist_ok=True)
    dst = OCEAN / f"{name}.nc"
    la, lo = grid()
    t0 = time.time()
    if dst.exists():
        print("kept", dst)
        return
    T = pd.date_range("1999-12-27 12:00", "2026-11-30 12:00", freq="5D")
    if name == "era5":
        d = xr.open_zarr(
            "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",
            storage_options={"token": "anon"},
            chunks=None,
        )
        lat, lon = d.latitude.values, d.longitude.values

        def read(t):
            return tuple(
                d[v].sel(time=np.datetime64(t)).values.astype(np.float32)
                for v in ("sea_surface_temperature", "sea_ice_cover")
            )

        source = "ERA5, gcp-public-data-arco-era5, 12 UTC, every fifth day"
    else:
        import io

        import requests

        lat, lon = np.arange(-89.875, 90, 0.25), np.arange(0.125, 360, 0.25)
        base = (
            "https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr"
        )
        source = f"NOAA OISST 2.1, {base}, daily files, every fifth day"

        def read(t):
            r = requests.get(
                f"{base}/{t:%Y%m}/oisst-avhrr-v02r01.{t:%Y%m%d}.nc",
                headers={"Connection": "close"},
                timeout=(5, 30),
            )
            r.raise_for_status()
            q = xr.open_dataset(io.BytesIO(r.content), engine="h5netcdf")
            s, i = q.sst.values.squeeze() + 273.15, q.ice.values.squeeze()
            return s.astype(np.float32), np.where(np.isfinite(s), np.nan_to_num(i), np.nan).astype(np.float32)

    A, B = overlap(lat, la).astype(np.float32), overlap(lon, lo, longitude=True).astype(np.float32)

    def one(t):
        for k in range(6):
            try:
                s, i = read(t)
                break
            except Exception as ex:
                err = ex
                time.sleep(2 * (k + 1))
        else:
            return t, f"{type(err).__name__}: {str(err)[:80]}"
        m = np.isfinite(s)
        n = np.isfinite(i)
        w = A @ m.astype(np.float32) @ B.T
        v = A @ n.astype(np.float32) @ B.T
        full = A.sum(1)[:, None] * B.sum(1)[None]
        return t, (
            np.where(w > 0, (A @ np.where(m, s, 0) @ B.T) / np.maximum(w, 1e-12), np.nan),
            np.where(v > 0, (A @ np.where(n, i, 0) @ B.T) / np.maximum(v, 1e-12), np.nan),
            w / full,
        )

    R = {}
    with ThreadPoolExecutor(16) as p:
        for j, (t, z) in enumerate(p.map(one, T), 1):
            if isinstance(z, str):
                print(t, z, flush=True)
                continue
            R[t] = z
            if j % 200 == 0:
                print(time.strftime("%H:%M"), j, "of", len(T), round(time.time() - t0), "s", flush=True)
    K = sorted(R)
    r = xr.Dataset(
        {
            "sst": (("time", "lat", "lon"), np.stack([R[k][0] for k in K]).astype(np.float32)),
            "ice": (("time", "lat", "lon"), np.stack([R[k][1] for k in K]).astype(np.float32)),
            "sea": (("lat", "lon"), R[K[0]][2].astype(np.float32)),
        },
        coords={"time": K, "lat": la, "lon": lo},
    )
    r.attrs = dict(source=source, retrieved=time.strftime("%Y-%m-%d", time.gmtime()))
    q = dst.with_suffix(".part")
    r.to_netcdf(
        q,
        engine="h5netcdf",
        encoding={v: dict(compression="gzip", compression_opts=4) for v in ("sst", "ice")},
    )
    q.rename(dst)
    print("stored", dict(r.sizes), round(time.time() - t0), "s", flush=True)


def co2():
    """Yearly global means, mole fraction."""
    q = {
        int(l.split()[0]): float(l.split()[1])
        for l in open(ACE / "co2/co2_annmean_gl.txt")
        if l.strip() and not l.startswith("#")
    }
    y = max(q)
    for k in range(y + 1, 2027):
        q[k] = q[y] + (k - y) * (q[y] - q[y - 1])
    return {k: v * 1e-6 for k, v in q.items()}


def forcing(name="era5", years="2000-2026"):
    out = OCEAN / f"shield_plus_{name}"
    o = xr.open_dataset(OCEAN / f"{name}.nc")
    m = xr.open_dataset(ACE / "shield_plus/forcing_2020.nc", decode_times=False)
    C = co2()
    a, b = (int(y) for y in years.split("-"))
    if np.abs(m.grid_yt.values - o.lat.values).max() > 1e-3 or m.sizes["time"] != 1464:
        raise ValueError("grid or template year differ")
    land = m.land_fraction.isel(time=0).values
    sun = m.DSWRFtoa.values
    t = o.time.values.astype("datetime64[s]").astype(float)
    sst, ice = o.sst.values, np.clip(np.nan_to_num(o.ice.values), 0, 1)
    known = np.isfinite(sst).all(0)
    fill = np.where(
        np.isfinite(m.surface_temperature.values[:4].mean(0)), m.surface_temperature.values[:4].mean(0), 280.0
    )  # never used: the model takes the given temperature over open water only
    for y in range(a, b + 1):
        dst = out / f"{y}.nc"
        if dst.exists():
            print("kept", y, flush=True)
            continue
        T = pd.date_range(f"{y}-01-01", f"{y}-12-31 18:00", freq="6h")
        T = T[T <= pd.Timestamp(o.time.values[-1])]
        k = T.strftime("%m%d%H")
        K = pd.date_range("2020-01-01", "2020-12-31 18:00", freq="6h").strftime("%m%d%H")
        i = K.get_indexer(k)
        x = T.values.astype("datetime64[s]").astype(float)
        j = np.clip(np.searchsorted(t, x) - 1, 0, len(t) - 2)
        w = ((x - t[j]) / (t[j + 1] - t[j])).astype(np.float32)[:, None, None]
        s = sst[j] * (1 - w) + sst[j + 1] * w
        c = ice[j] * (1 - w) + ice[j + 1] * w
        s = np.where(known, s, fill).astype(np.float32)
        sea = 1 - land
        V = {
            "DSWRFtoa": sun[i],
            "surface_temperature": np.round(s, 2),
            "land_fraction": np.broadcast_to(land, s.shape).astype(np.float32),
            "sea_ice_fraction": np.round(sea * np.where(known, c, 0), 3).astype(np.float32),
            "global_mean_co2": np.full(len(T), C[y], np.float32),
        }
        V["ocean_fraction"] = (1 - V["land_fraction"] - V["sea_ice_fraction"]).astype(np.float32)
        r = xr.Dataset(
            {
                n: (
                    (("time", "grid_yt", "grid_xt") if v.ndim == 3 else ("time",)),
                    v,
                    dict(units=m[n].attrs.get("units", "")),
                )
                for n, v in V.items()
            },
            coords={"time": T, "grid_yt": m.grid_yt.values, "grid_xt": m.grid_xt.values},
        )
        for n in m.data_vars:
            if n.startswith(("ak_", "bk_")) or n == "HGTsfc":
                r[n] = m[n]
        q = dst.with_suffix(".part")
        r.to_netcdf(
            q,
            engine="h5netcdf",
            encoding={
                **{
                    n: dict(compression="gzip", compression_opts=1, shuffle=True, chunksizes=(20, 180, 360))
                    for n, v in V.items()
                    if v.ndim == 3
                },
                "time": dict(units="hours since 1979-01-01", calendar="proleptic_gregorian", dtype="int64"),
            },
        )
        q.rename(dst)
        print(
            time.strftime("%H:%M"),
            y,
            len(T),
            "steps",
            f"{dst.stat().st_size / 1e6:.0f} MB; open water {float((V['ocean_fraction'].mean((0, 2)) * np.cos(np.deg2rad(m.grid_yt.values))).sum() / np.cos(np.deg2rad(m.grid_yt.values)).sum()):.3f}, CO2 {C[y] * 1e6:.1f}",
            flush=True,
        )


LIGHT = OCEAN / "era5_25_4deg"


def light_input():
    """Large blocks (3 600 days) of the input fields are copied whole, the starting state is read by single
    days.
    """

    LIGHT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    Z = "4deg-8layer-daily/era5-4deg-8layer-daily-1940-2025.zarr"
    H = f"https://huggingface.co/buckets/allenai/ACE2.5-ERA5-reference-data/resolve/{Z}/"
    en = {"time": dict(units="hours since 1979-01-01", calendar="proleptic_gregorian", dtype="int64")}
    d = xr.open_zarr(f"hf://buckets/allenai/ACE2.5-ERA5-reference-data/{Z}", chunks=None, consolidated=False)
    T = pd.DatetimeIndex(d.time.values)
    i0 = int(np.flatnonzero(T >= "2000-01-01")[0])
    print("times", T[0], T[-1], flush=True)
    U = [
        "land_fraction",
        "ocean_fraction",
        "sea_ice_fraction",
        "DSWRFtoa",
        "global_mean_co2",
        "surface_temperature",
    ]
    V = [v for v in U if "time" in d[v].dims]
    _, la, lo = d["surface_temperature"].dims
    copy = LIGHT / "_blocks"
    n = [
        v
        for v in d.data_vars
        if v.startswith(("air_temperature_", "specific_total_water_", "eastward_wind_", "northward_wind_"))
        and v[-1].isdigit()
    ] + ["PRESsfc", "surface_temperature"]
    still = (
        [v for v in d.data_vars if v.startswith(("ak_", "bk_"))] + ["HGTsfc"] + [v for v in U if v not in V]
    )

    def field(v):
        return v, (d[v].isel(time=slice(i0, i0 + 1)) if "time" in d[v].dims else d[v]).load()

    def block(j):
        v, k = j
        size = d[v].encoding["shards"][0] if d[v].encoding.get("shards") else d[v].encoding["chunks"][0]
        f = copy / v / f"{k}.bin"
        f.parent.mkdir(parents=True, exist_ok=True)
        u = H + f"{v}/c/{k}" + "/0/0" * (d[v].ndim > 1)
        for q in range(6):
            try:
                if not f.exists():
                    b = urllib.request.urlopen(
                        urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=120
                    ).read()
                    f.with_suffix(".part").write_bytes(b)
                    f.with_suffix(".part").rename(f)
                return v, k, size, f
            except Exception as ex:
                err = ex
                time.sleep(3)
        raise err

    if not (LIGHT / "ic.nc").exists():
        with ThreadPoolExecutor(12) as p:
            F = dict(p.map(field, sorted(set(n + still))))
        xr.Dataset({v: F[v] for v in n}).to_netcdf(LIGHT / "ic.nc", engine="h5netcdf", encoding=en)
        xr.Dataset({v: F[v] for v in still}).to_netcdf(LIGHT / "still.nc", engine="h5netcdf")
        print("state of", T[i0], len(n), "fields", round(time.time() - t0), "s", flush=True)
    import zarr

    loc = LIGHT / "_copy.zarr"
    loc.mkdir(exist_ok=True)  # a copy of the store that holds only these blocks
    for v in V:
        (loc / v).mkdir(exist_ok=True)
        (loc / v / "zarr.json").write_bytes(
            urllib.request.urlopen(
                urllib.request.Request(H + v + "/zarr.json", headers={"User-Agent": "Mozilla/5.0"}),
                timeout=60,
            ).read()
        )
    wide = {
        v: (d[v].encoding["shards"] if d[v].encoding.get("shards") else d[v].encoding["chunks"])[0] for v in V
    }
    J = [(v, k) for v in V for k in range(i0 // wide[v], (len(T) - 1) // wide[v] + 1)]
    print(len(J), "blocks", flush=True)
    with ThreadPoolExecutor(6) as p:
        for v, k, size, f in p.map(block, J):
            t = loc / v / "c" / str(k) if d[v].ndim == 1 else loc / v / "c" / str(k) / "0" / "0"
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(f, t)
            print(
                time.strftime("%H:%M"),
                v,
                k,
                f"{t.stat().st_size / 1e6:.0f} MB",
                round(time.time() - t0),
                "s",
                flush=True,
            )
    A = {v: zarr.open_array(str(loc / v), mode="r") for v in V}
    still = xr.open_dataset(LIGHT / "still.nc")
    (LIGHT / "forcing").mkdir(exist_ok=True)
    for y in range(2000, T[-1].year + 1):
        i = np.flatnonzero(T.year == y)
        r = xr.Dataset(
            {v: (d[v].dims, A[v][int(i[0]) : int(i[-1]) + 1]) for v in V},
            coords={"time": T[i], la: d[la].values, lo: d[lo].values},
        )
        r = r.assign({v: still[v] for v in still.data_vars})
        r.to_netcdf(LIGHT / "forcing" / f"{y}.nc", engine="h5netcdf", encoding=en)
        if y in (2000, 2012, 2025):
            print(
                y,
                len(i),
                "days; sea surface",
                round(float(r.surface_temperature.where(r.ocean_fraction > 0.9).mean()) - 273.15, 2),
                "C, CO2",
                round(float(r.global_mean_co2.mean()) * 1e6, 1),
                flush=True,
            )
    shutil.rmtree(loc)
    shutil.rmtree(copy, ignore_errors=True)
    print("stored", round(time.time() - t0), "s", flush=True)


def light(name, members, seed, checkpoint="ace2.5-era5-4deg.tar"):
    import json

    out = RUNS / name
    F = LIGHT / "forcing"
    steps = sum(xr.open_dataset(f).sizes["time"] for f in sorted(F.glob("*.nc"))) - 1
    c = dict(
        experiment_dir=str(out),
        n_forward_steps=steps,
        forward_steps_in_memory=50,
        checkpoint_path=str(ACE / "era5_25" / checkpoint),
        logging=dict(log_to_screen=True, log_to_wandb=False, log_to_file=False, project="ace"),
        initial_condition=dict(path=str(LIGHT / "ic.nc")),
        forcing_loader=dict(dataset=dict(data_path=str(F)), num_data_workers=2),
        n_ensemble_per_ic=int(members),
        seed=int(seed),
        data_writer=dict(
            save_prediction_files=False,
            save_monthly_files=False,
            files=[dict(label="monthly_mean", names=list(NAMES), time_coarsen=dict(method="monthly_mean"))],
        ),
    )
    f = out / "config.yaml"
    f.write_text(json.dumps(c, indent=1) + "\n")
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "fme.ace.inference", str(f)], cwd=out)
    print(
        name,
        "ended with",
        r.returncode,
        f"after {(time.time() - t0) / 60:.1f} min; {steps / 365.25 * int(members):.1f} model years",
    )
    sys.exit(r.returncode)


RUNS = ROOT / "data/learned_models"


def run(name, first, last, members, seed, ocean_name="era5", copy="shield_plus"):
    """The state of 1 January 1979 of the model's authors starts every run; the first two months are not used
    (the air and the land surface forget it within weeks). COPY shield: the plain copy ACE2-SHiELD, which has
    no random part; its members start from this state with a disturbance of 0.05 K in the lowest layer of air.
    """
    import json

    out = RUNS / name
    first, last, members = int(first), int(last), int(members)
    ic = out / "ic.nc"
    d = xr.open_dataset(ACE / "shield_plus/ic_amip.nc", decode_times=False)
    n = members if copy == "shield" else 1
    if n > 1:
        d = d.isel(time=[0] * n)
        d["air_temperature_7"] = d.air_temperature_7 + np.random.default_rng(int(seed)).normal(
            0, 0.05, d.air_temperature_7.shape
        ).astype(np.float32)
    d = d.assign_coords(time=[pd.Timestamp(f"{first}-01-01")] * n)
    d.to_netcdf(
        ic,
        engine="h5netcdf",
        encoding={
            "time": dict(units="hours since 1979-01-01", calendar="proleptic_gregorian", dtype="int64")
        },
    )
    F = OCEAN / f"shield_plus_{ocean_name}"
    steps = sum(xr.open_dataset(F / f"{y}.nc").sizes["time"] for y in range(first, last + 1)) - 1
    c = dict(
        experiment_dir=str(out),
        n_forward_steps=steps,
        forward_steps_in_memory=20,
        checkpoint_path=str(ACE / f"{copy}/ckpt.tar"),
        logging=dict(log_to_screen=True, log_to_wandb=False, log_to_file=False, project="ace"),
        initial_condition=dict(path=str(ic)),
        forcing_loader=dict(dataset=dict(data_path=str(F)), num_data_workers=2),
        n_ensemble_per_ic=members // n,
        seed=int(seed),
        data_writer=dict(
            save_prediction_files=False,
            save_monthly_files=False,
            files=[dict(label="monthly_mean", names=list(NAMES), time_coarsen=dict(method="monthly_mean"))],
        ),
    )
    f = out / "config.yaml"
    f.write_text(json.dumps(c, indent=1) + "\n")
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "fme.ace.inference", str(f)], cwd=out)
    print(
        name,
        "ended with",
        r.returncode,
        f"after {(time.time() - t0) / 60:.1f} min; {steps / 1460 * members:.1f} model years",
    )
    sys.exit(r.returncode)


EAM_NAMES = (
    "top_of_atmos_upward_shortwave_flux",
    "FLUT",
    "FSDS",
    "surface_upward_shortwave_flux",
    "surface_precipitation_rate",
)


def eam_fixed():
    """Fixed fields, the sun of one year and four starting states of January 1971 of ACE2-EAMv3, by range
    reads from the authors' files (run in .tools/ace) -> data/raw/ace/eamv3/fixed.nc, ic.nc.
    """
    import fsspec
    import h5netcdf

    B = "https://huggingface.co/allenai/ACE2-EAMv3/resolve/main/"
    E = ACE / "eamv3"
    t0 = time.time()
    with fsspec.open(B + "forcing_data/1971.nc", block_size=8 * 2**20, cache_type="readahead").open() as f:
        h = h5netcdf.File(f, "r")
        v = h.variables
        r = xr.Dataset(
            {
                "SOLIN": (
                    ("time", "lat", "lon"),
                    np.stack([np.asarray(v["SOLIN"][i : i + 73]) for i in range(0, 1460, 73)]).reshape(
                        1460, 180, 360
                    ),
                ),
                **{n: (("lat", "lon"), np.asarray(v[n][0])) for n in ("LANDFRAC", "PHIS")},
                "TS": (("lat", "lon"), np.mean([np.asarray(v["TS"][i]) for i in range(0, 1460, 146)], 0)),
                **{n: ((), np.asarray(v[n][...]).reshape(-1)[0]) for n in v if n.startswith(("ak_", "bk_"))},
            },
            coords={"lat": np.asarray(v["lat"][:]), "lon": np.asarray(v["lon"][:])},
        )
        r.to_netcdf(
            E / "fixed.nc",
            engine="h5netcdf",
            encoding={"SOLIN": dict(compression="gzip", compression_opts=1, shuffle=True)},
        )
        print("fixed fields and sun", round(time.time() - t0), "s", flush=True)
    with fsspec.open(
        B + "initial_conditions/1971010100.nc", block_size=2**20, cache_type="readahead"
    ).open() as f:
        h = h5netcdf.File(f, "r")
        v = h.variables
        N = ["PS", "TS"] + [f"{a}_{k}" for a in ("T", "specific_total_water", "U", "V") for k in range(8)]
        print(
            "times of the states", v["time"].attrs.get("units"), [int(v["time"][i]) for i in (0, 16, 32, 48)]
        )
        d = xr.Dataset(
            {
                n: (("time", "lat", "lon"), np.stack([np.asarray(v[n][i]) for i in (0, 16, 32, 48)]))
                for n in N
            },
            coords={"lat": np.asarray(v["lat"][:]), "lon": np.asarray(v["lon"][:])},
        )
        d.to_netcdf(E / "states.nc", engine="h5netcdf")
        print("four states", round(time.time() - t0), "s", flush=True)


def eam_forcing(name="era5", years="2000-2026"):
    """The observed ocean in the names and shares of ACE2-EAMv3; sun of 1971 in every year, aerosol and CO2 of
    2010 as in its training. Values are rounded (sun 0.5 W m-2, temperature 1/32 K, ice 1/256) to keep the
    files small.
    """
    out = OCEAN / f"eamv3_{name}"
    o = xr.open_dataset(OCEAN / f"{name}.nc")
    m = xr.open_dataset(ACE / "eamv3/fixed.nc")
    a, b = (int(y) for y in years.split("-"))
    water = np.clip(1 - m.LANDFRAC.values, 0, 1).astype(np.float32)
    t = o.time.values.astype("datetime64[s]").astype(float)
    sst, ice = o.sst.values, np.clip(np.nan_to_num(o.ice.values), 0, 1)
    known = np.isfinite(sst).all(0)
    sun = (np.round(np.clip(m.SOLIN.values, 0, None) * 2) / 2).astype(np.float32)
    K = pd.date_range("2001-01-01", "2001-12-31 18:00", freq="6h").strftime("%m%d%H")
    if np.abs(m.lat.values - o.lat.values).max() > 1e-3:
        raise ValueError("grid differs")
    for y in range(a, b + 1):
        dst = out / f"{y}.nc"
        if dst.exists():
            print("kept", y, flush=True)
            continue
        T = pd.date_range(f"{y}-01-01", f"{y}-12-31 18:00", freq="6h")
        T = T[T <= pd.Timestamp(o.time.values[-1])]
        i = K.get_indexer(T.strftime("%m%d%H").str.replace("^0229", "0228", regex=True))
        x = T.values.astype("datetime64[s]").astype(float)
        j = np.clip(np.searchsorted(t, x) - 1, 0, len(t) - 2)
        w = ((x - t[j]) / (t[j + 1] - t[j])).astype(np.float32)[:, None, None]
        s = np.round(
            np.where(known, sst[j] * (1 - w) + sst[j + 1] * w, m.TS.values.astype(np.float32))
            * np.float32(32)
        ) / np.float32(32)
        c = np.round(
            water * np.where(known, ice[j] * (1 - w) + ice[j + 1] * w, np.float32(0)) * np.float32(256)
        ) / np.float32(256)
        r = xr.Dataset(
            {
                "SOLIN": (("time", "lat", "lon"), sun[i]),
                "TS": (("time", "lat", "lon"), s.astype(np.float32)),
                "ICEFRAC": (("time", "lat", "lon"), c.astype(np.float32)),
                "OCNFRAC": (("time", "lat", "lon"), (np.round(water * 256) / 256 - c).astype(np.float32)),
                "LANDFRAC": m.LANDFRAC,
                "PHIS": m.PHIS,
                **{n: m[n] for n in m.data_vars if n.startswith(("ak_", "bk_"))},
            },
            coords={"time": T, "lat": m.lat.values, "lon": m.lon.values},
        )
        q = dst.with_suffix(".part")
        r.to_netcdf(
            q,
            engine="h5netcdf",
            encoding={
                **{
                    n: dict(compression="gzip", compression_opts=1, shuffle=True, chunksizes=(20, 180, 360))
                    for n in ("SOLIN", "TS", "ICEFRAC", "OCNFRAC")
                },
                "time": dict(units="hours since 1979-01-01", calendar="proleptic_gregorian", dtype="int64"),
            },
        )
        q.rename(dst)
        print(time.strftime("%H:%M"), y, len(T), "steps", f"{dst.stat().st_size / 1e6:.0f} MB", flush=True)


def eam(name, first, last, members, ocean_name="era5"):
    """ACE2-EAMv3 has no random part: its members differ by their starting state (January 1971, four days
    apart).
    """
    import json

    out = RUNS / name
    first, last = int(first), int(last)
    d = xr.open_dataset(ACE / "eamv3/states.nc").isel(time=slice(0, int(members)))
    d = d.assign_coords(time=[pd.Timestamp(f"{first}-01-01")] * int(members))
    d.to_netcdf(
        out / "ic.nc",
        engine="h5netcdf",
        encoding={
            "time": dict(units="hours since 1979-01-01", calendar="proleptic_gregorian", dtype="int64")
        },
    )
    F = OCEAN / f"eamv3_{ocean_name}"
    steps = sum(xr.open_dataset(F / f"{y}.nc").sizes["time"] for y in range(first, last + 1)) - 1
    c = dict(
        experiment_dir=str(out),
        n_forward_steps=steps,
        forward_steps_in_memory=20,
        checkpoint_path=str(ACE / "eamv3/ckpt.tar"),
        logging=dict(log_to_screen=True, log_to_wandb=False, log_to_file=False, project="ace"),
        initial_condition=dict(path=str(out / "ic.nc")),
        forcing_loader=dict(dataset=dict(data_path=str(F)), num_data_workers=2),
        data_writer=dict(
            save_prediction_files=False,
            save_monthly_files=False,
            files=[
                dict(label="monthly_mean", names=list(EAM_NAMES), time_coarsen=dict(method="monthly_mean"))
            ],
        ),
    )
    f = out / "config.yaml"
    f.write_text(json.dumps(c, indent=1) + "\n")
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "fme.ace.inference", str(f)], cwd=out)
    print(
        name,
        "ended with",
        r.returncode,
        f"after {(time.time() - t0) / 60:.1f} min; {steps / 1460 * int(members):.1f} model years",
    )
    sys.exit(r.returncode)


def collect():
    """Minus the reflected sunlight by month: {model: {run: {month: W m-2}}}."""

    def by_month(values, months):
        return {
            str(month)[:7]: round(float(v), 6) for month, v in zip(months, values) if str(month) >= "2000-03"
        }

    result = {"parent": {}, "cbottle": {}}
    for member in (1, 2):
        data = xr.open_dataset(OCEAN / f"shield_parent_{member}.nc")
        result["parent"][str(member)] = by_month(-data.globe.values, data.month.values)
    for path in sorted((RAW / "aimip").glob("rsut_Amon_cBottle-1-3_aimip_*.nc")):
        data = xr.open_dataset(path)
        result["cbottle"][path.stem.split("_")[4]] = by_month(
            -data.rsut.values.astype(float).mean(1), data.time.values
        )
    for path in sorted(RUNS.glob("camulator_*/monthly.nc")):
        data = xr.open_dataset(path)
        series = by_month(-data.globe.sel(field="FSUTOA").values, data.month.values)
        result.setdefault("camulator", {})[path.parent.name] = series
    for path in sorted(RUNS.glob("*/monthly_mean_predictions.nc")):
        data = xr.open_dataset(path)
        name = "USWRFtoa" if "USWRFtoa" in data else EAM_NAMES[0]
        latitude = data.lat.values.astype(float)
        borders = np.r_[-90, (latitude[1:] + latitude[:-1]) / 2, 90]
        weights = np.diff(np.sin(np.deg2rad(borders))) / 2
        means = -(data[name].values.astype(float).mean(3) @ weights)
        for member, months in enumerate(data.valid_time.values):
            run = f"{path.parent.name}.{member}"
            result.setdefault(path.parent.name.rsplit("_", 1)[0], {})[run] = by_month(means[member], months)
    (SERIES / "learned_models.json").write_text(json.dumps(result) + "\n")


STAGES = (ocean, forcing, run, eam_fixed, eam_forcing, eam, light_input, light, collect)

if __name__ == "__main__":
    {stage.__name__: stage for stage in STAGES}[sys.argv[1]](*sys.argv[2:])
