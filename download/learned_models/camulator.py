"""CAMulator, a learned copy of the atmosphere model CAM6, over the observed ocean of 2000-2025 (Supplementary Note 8).

It has learned from one coupled run of CESM2, 1980 to 2014, and does not follow the satellites closely enough to be read; no result
of the paper rests on it. The script is kept as it was used.

Environment as in ace.py. Code of the authors (Apache 2.0): https://github.com/WillyChap/miles-credit, branch
camulator_huggingface, commit d0eb9ad, folders credit and climate in data/raw/ace/credit. Normalisation, fixed fields and starting
states from https://huggingface.co/willychap/camulator (Apache 2.0) in data/raw/ace/camulator.

  weights                 the weights of epoch 69 without the memory of the optimiser
  fields                  the model's own arriving sunlight, fixed fields and land code
  ocean                   the observed sea temperature and ice (ace.py ocean) in the cells and conventions of the model
  run NAME FIRST LAST STATE [DEVICE] [STEPS]     from the authors' state of 1 January of the year STATE
                          -> data/learned_models/NAME/monthly.nc

Conventions of the model's input, checked against its starting states: sea temperature not below 273.0 K, land 283.0 K; ice as a
share of the whole cell; sunlight as the mean of the six hours before; no leap day.

Usage   python download/learned_models/camulator.py STAGE [ARGUMENTS]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import collections
import io
import pickle
import time
import types
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd
import xarray as xr
from ace import co2

from sunlight.fetch import RemoteFile
from sunlight.grids import overlap
from sunlight.paths import RAW, REDUCED, ROOT

HOME = RAW / "ace" / "camulator"
OCEAN = REDUCED / "ace_ocean"
RUNS = ROOT / "data" / "learned_models"
HUB = "https://huggingface.co/willychap/camulator/resolve/main/"
FORCING = ("SOLIN", "SST", "ICEFRAC", "co2vmr_3d")
FLAT = (
    "PS",
    "TREFHT",
    "PRECT",
    "TS",
    "CLDHGH",
    "CLDLOW",
    "CLDMED",
    "TAUX",
    "TAUY",
    "U10",
    "QFLX",
    "FSDS_J",
    "FLDS_J",
    "FSUS",
    "FLUS",
    "SHFLX",
    "LHFLX",
    "FSUTOA",
    "FLUT",
)
NAMES = [f"{v}_{k}" for v in ("U", "V", "T", "Qtot") for k in range(32)] + list(FLAT)


def weights():
    import requests
    import torch

    U = HUB + "checkpoint.pt00069.pt"
    dst = HOME / "checkpoint.pt00069.pt"
    t0 = time.time()
    z = zipfile.ZipFile(RemoteFile(U, page=2**20))
    I = {i.filename: i for i in z.infolist()}
    root = next(iter(I)).split("/")[0]

    class P(pickle.Unpickler):
        def persistent_load(self, p):
            return p[2]

        def find_class(self, m, c):
            return (
                (lambda s, o, sh, st, *a: (s, o, tuple(sh), tuple(st)))
                if c == "_rebuild_tensor_v2"
                else collections.OrderedDict
                if c == "OrderedDict"
                else type(
                    c, (), {"__init__": lambda self, *a, **k: None, "__setstate__": lambda self, s: None}
                )
            )

    M = P(io.BytesIO(z.read(f"{root}/data.pkl"))).load()["model_state_dict"]
    need = {v[0]: I[f"{root}/data/{v[0]}"] for v in M.values()}
    S = {}

    def get(k):
        i = need[k]
        s = requests.Session()
        for n in range(8):
            try:
                r = s.get(
                    U,
                    headers={"Range": f"bytes={i.header_offset}-{i.header_offset + 1023 + i.file_size}"},
                    timeout=(15, 60),
                )
                r.raise_for_status()
                b = r.content
                o = 30 + int.from_bytes(b[26:28], "little") + int.from_bytes(b[28:30], "little")
                q = b[o : o + i.file_size]
                if b[:4] == b"PK\x03\x04" and zlib.crc32(q) == i.CRC:
                    S[k] = torch.frombuffer(bytearray(q), dtype=torch.float32)
                    return
            except requests.RequestException:
                pass
            time.sleep(2 + 3 * n)
        raise OSError(f"piece {k}")

    with ThreadPoolExecutor(12) as p:
        list(p.map(get, need))
    D = collections.OrderedDict(
        (k, torch.as_strided(S[s], sh, st, o).contiguous()) for k, (s, o, sh, st) in M.items()
    )
    q = dst.with_suffix(".part")
    torch.save({"epoch": 69, "model_state_dict": D}, q)
    q.rename(dst)
    print(
        len(D),
        "tensors,",
        round(sum(v.numel() for v in D.values()) / 1e6),
        "million values, all checksums agree,",
        round(time.time() - t0),
        "s",
    )


BRANCH = HUB + "forcing_data/b.e21.CREDIT_climate_branch_1980_2014.nc"
START = 25 * 1460  # 1 January 2005, calendar without leap days, first year 1980


def sunlight(k):
    import h5py

    with h5py.File(RemoteFile(BRANCH, page=2**17), "r") as h:
        assert abs(float(h["time"][START]) - 25 * 365) < 1e-6
        return [h["SOLIN"][i] for i in range(START + k, min(START + 1460, START + k + 92))]


def fields():
    import multiprocessing

    import h5py

    t0 = time.time()
    U = BRANCH
    i0 = START
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("spawn")) as p:
        sun = np.array([x for q in p.map(sunlight, range(0, 1460, 92)) for x in q], np.float32)
    with h5py.File(RemoteFile(U, page=2**18), "r") as h:
        a, b = h["SST"][i0], h["SST"][i0 + 730]
        z, m, lat, lon = (h[n][:] for n in ("z_norm", "LANDM_COSLAT", "latitude", "longitude"))
    with h5py.File(
        RemoteFile(HUB + "forcing_data/b.e21.CREDIT_climate_cyclic_1yr_f32coords.nc", page=2**18), "r"
    ) as h:
        land = h["LANDFRAC"][:]
    d = xr.Dataset(
        {
            "SOLIN": (("step", "lat", "lon"), np.round(sun * 4) / 4),
            "z_norm": (("lat", "lon"), z),
            "LANDM_COSLAT": (("lat", "lon"), m),
            "LANDFRAC": (("lat", "lon"), land),
            "is_land": (("lat", "lon"), (a == 283) & (b == 283)),
        },
        {"lat": lat, "lon": lon},
        dict(source=U, sun="2005, rounded to 0.25 W m-2"),
    )
    d.to_netcdf(
        HOME / "fields.nc",
        engine="h5netcdf",
        encoding={
            "SOLIN": dict(compression="gzip", compression_opts=2, shuffle=True, chunksizes=(20, 192, 288))
        },
    )
    print(
        "sun",
        sun.shape,
        "mean",
        round(float((sun.mean((0, 2)) * area(lat)).sum()), 2),
        "land cells",
        int(d.is_land.sum()),
        round(time.time() - t0),
        "s",
    )


def area(lat):
    e = np.r_[-90, (lat[1:] + lat[:-1]) / 2, 90]
    return np.diff(np.sin(np.deg2rad(e))) / 2  # weights of the latitude rows, sum 1


def ocean():
    from scipy.ndimage import distance_transform_edt

    o = xr.open_dataset(OCEAN / "era5.nc")
    f = xr.open_dataset(HOME / "fields.nc")
    A, B = overlap(o.lat.values, f.lat.values), overlap(o.lon.values, f.lon.values, longitude=True)
    known = np.isfinite(o.sst.values).all(0)
    n = A @ known.astype(float) @ B.T
    full = A @ np.ones_like(n, shape=known.shape) @ B.T
    good = n > 0.05 * full
    land = f.is_land.values
    t = o.time.values
    T = np.zeros((len(t), 192, 288), np.float32)
    C = T.copy()
    sst, ice = o.sst.values, np.clip(np.nan_to_num(o.ice.values), 0, 1)
    _, (i, j) = distance_transform_edt(~np.concatenate([good] * 3, 1), return_indices=True)
    i, j = i[:, 288:576], j[:, 288:576] % 288

    def cells(x):
        return (A @ np.where(known, x, 0).astype(float) @ B.T / np.maximum(n, 1e-9))[
            i, j
        ]  # cells without a known sea take the nearest one

    for k in range(len(t)):
        T[k] = np.where(land, 283.0, np.maximum(cells(sst[k]), 273.0))
        C[k] = np.where(land, 0, cells(ice[k]) * (1 - f.LANDFRAC.values))
    e = dict(compression="gzip", compression_opts=2, shuffle=True, chunksizes=(8, 192, 288))
    xr.Dataset(
        {
            "SST": (("time", "lat", "lon"), np.round(T * 256) / 256),
            "ICEFRAC": (("time", "lat", "lon"), np.round(C * 1024) / 1024),
        },
        {"time": t, "lat": f.lat.values, "lon": f.lon.values},
        dict(source=o.attrs["source"]),
    ).to_netcdf(OCEAN / "camulator_era5.nc", engine="h5netcdf", encoding={"SST": e, "ICEFRAC": e})
    w = area(f.lat.values)[:, None] / 288
    print(
        "cells filled from the nearest sea cell",
        int((~good & ~land).sum()),
        "| ice share of the globe",
        np.round((C[[73, 109]] * w).sum((1, 2)), 4),
        "at",
        t[[73, 109]].astype("datetime64[D]"),
        "| sea temperature of",
        int((~land).sum()),
        "cells, mean",
        round(float((T[73] * w)[~land].sum() / (w * np.ones((192, 288)))[~land].sum()), 2),
    )


def authors(device):
    """The authors' model and step (with their corrections of mass, water and energy and their filter of the
    winds); packages that a run does not use are replaced by empty ones.
    """
    import torch
    import yaml

    class Empty(types.ModuleType):
        __path__ = []

        def __getattr__(self, k):
            if k.startswith("__"):
                raise AttributeError(k)
            return lambda *a, **q: a[0] if a and callable(a[0]) else (lambda f: f)

    for n in (
        "torchvision",
        "torchvision.transforms",
        "segmentation_models_pytorch",
        "numba",
        "bridgescaler",
        "haversine",
        "torch_geometric",
    ):
        try:
            __import__(n)
        except ModuleNotFoundError:
            sys.modules[n] = Empty(n)
    X = RAW / "ace" / "credit"
    sys.path[:0] = [str(X), str(X / "climate")]
    m = types.ModuleType("credit.models")
    m.__path__ = [str(X / "credit/models")]
    m.load_model = m.load_model_name = None
    sys.modules["credit.models"] = m
    d = types.ModuleType("credit.distributed")
    d.distributed_model_wrapper = None
    sys.modules["credit.distributed"] = d
    import Model_State as S
    from credit.models.camulator import Camulator
    from credit.parser import credit_main_parser

    assert S.POSTBLOCK_AVAILABLE and S.WINDPP_AVAILABLE
    c = yaml.safe_load((HOME / "inference_config.yaml").read_text().replace("./assets/", str(HOME) + "/"))
    c = credit_main_parser(c, parse_training=False, parse_predict=True, print_summary=False)
    k = {a: b for a, b in c["model"].items() if a != "type"}
    net = Camulator(**k)
    q = torch.load(HOME / "checkpoint.pt00069.pt", map_location="cpu", mmap=True, weights_only=True)[
        "model_state_dict"
    ]
    print("weights", net.load_state_dict(q, strict=False), flush=True)
    # the normalisation of the weights is fixed after training: worked out once it gives the same result to
    # the last digit and halves the memory
    for m in net.modules():
        if any(type(h).__name__ == "SpectralNorm" for h in m._forward_pre_hooks.values()):
            torch.nn.utils.remove_spectral_norm(m)
    net = net.requires_grad_(False).to(device).eval()
    return torch, c, S.CAMulatorStepper(net, c, torch.device(device))


def quick(torch, net):
    """The network in half precision (16 bits) and compiled:

    0.15 s instead of 0.85 s a step. Against exact single precision on the processor one step differs by
    0.0005 of the fields' scatter, 0.2 % of what a step changes; corrections stay in full precision.
    """
    for m in net.modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
            m.half()
        if isinstance(m, torch.nn.Conv2d):
            m.weight.data = m.weight.data.to(memory_format=torch.channels_last)
    c = torch.compile(net)

    def step(x):
        with torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
            return c(x).float()

    return step


def run(name, first, last, state, device="cuda", steps=None):
    torch, c, S = authors(device)
    out = RUNS / name
    first, last = int(first), int(last)
    f = xr.open_dataset(HOME / "fields.nc")
    o = xr.open_dataset(OCEAN / "camulator_era5.nc")
    w = torch.tensor(area(f.lat.values) / 288, dtype=torch.float64, device=device)[:, None]
    A, B = (
        xr.open_dataset(HOME / f"{q}_6h_Coupled_1980_2014_32lev_1.0deg_ERA5scaled_F32_Qtot_Mixed_Modal.nc")
        for q in ("mean", "std")
    )

    def cell(d):
        return np.array(
            [np.broadcast_to(z, (192, 288)) for v in ("U", "V", "T", "Qtot") for z in d[v].values]
            + [np.broadcast_to(d[v].values, (192, 288)) for v in FLAT],
            float,
        )

    M, D = (torch.tensor(cell(d), dtype=torch.float64, device=device) for d in (A, B))
    assert len(M) == len(NAMES) == 147
    m, d = ({v: float(np.asarray(q[v].values).reshape(-1)[0]) for v in FORCING} for q in (A, B))
    sun = torch.tensor((f.SOLIN.values - m["SOLIN"]) / d["SOLIN"], dtype=torch.float32)
    fixed = torch.tensor(
        np.stack([f.z_norm.values, f.LANDM_COSLAT.values]), dtype=torch.float32, device=device
    )[None, :, None]
    t = (o.time.values - np.datetime64("2000-01-01")) / np.timedelta64(6, "h")
    C = co2()
    years = np.array(sorted(C)) + 0.5
    days = pd.date_range("2001-01-01", "2001-12-31 18:00", freq="6h")
    hold = [None, None]
    n = 0

    def force(y, i):
        """Input of step I of the year Y (no 29 February), in the model's units."""
        x = (
            np.datetime64(f"{y}-{days[i].strftime('%m-%dT%H')}") - np.datetime64("2000-01-01")
        ) / np.timedelta64(6, "h")
        k = int(np.clip(np.searchsorted(t, x, "right") - 1, 0, len(t) - 2))
        g = float((x - t[k]) / (t[k + 1] - t[k]))
        if hold[0] != k:
            hold[:] = (
                k,
                [
                    [
                        torch.tensor(
                            (o[v].isel(time=j).values - m[v]) / d[v], dtype=torch.float32, device=device
                        )
                        for j in (k, k + 1)
                    ]
                    for v in ("SST", "ICEFRAC")
                ],
            )
        s, c = (a * (1 - g) + b * g for a, b in hold[1])
        z = (np.interp(y + i / 1460, years, [C[int(q)] for q in years]) - m["co2vmr_3d"]) / d["co2vmr_3d"]
        return torch.stack([sun[i].to(device), s, c, torch.full_like(s, z)])[None, :, None]

    x = torch.load(
        HOME / f"init_camulator_condition_tensor_{state}-01-01T00Z.pth",
        map_location=device,
        weights_only=True,
    ).float()
    K, G, Z, F = [], [], [], []
    y0 = first
    k = out / "restart.pt"
    t0 = time.time()
    if k.exists() and not steps:
        r = torch.load(k, map_location=device, weights_only=False)
        y0, x, (K, G, Z, F) = r["year"], r["x"], r["series"]
        print("goes on in", y0, flush=True)
    x = torch.cat([x[:, :130], fixed, force(y0, 0)], 1)
    step = quick(torch, S.model) if device == "cuda" else S.model
    for y in range(y0, last + 1):
        for mo in range(1, 13):
            I = np.flatnonzero(days.month == mo)
            a = torch.zeros((147, 192, 288), dtype=torch.float64, device=device)
            for i in I:
                x = torch.cat([x[:, :130], fixed, force(y, int(i))], 1)
                with torch.no_grad():
                    p = S._apply_postprocessing(step(x), x)
                a += p[0, :, 0]
                x = p
                n += 1
                if steps and n <= int(steps):

                    def g(v):
                        return float(
                            (
                                (p[0, NAMES.index(v), 0].double() * D[NAMES.index(v)] + M[NAMES.index(v)]) * w
                            ).sum()
                        )

                    print(
                        y,
                        mo,
                        int(i),
                        {v: round(g(v), 3) for v in ("FSUTOA", "FLUT", "TREFHT", "PRECT", "PS", "CLDLOW")},
                        round(time.time() - t0, 1),
                        "s",
                        flush=True,
                    )
                if steps and n == int(steps):
                    return
            a = a / len(I) * D + M
            K.append(f"{y}-{mo:02d}")
            G.append((a * w).sum((1, 2)).cpu().numpy())
            Z.append(a.mean(2).float().cpu().numpy())
            F.append(a[NAMES.index("FSUTOA")].float().cpu().numpy())
            if not np.isfinite(G[-1]).all():
                raise SystemExit(f"{name}: the run broke down in {K[-1]}")
        torch.save(dict(year=y + 1, x=x, series=(K, G, Z, F)), out / "restart.part")
        (out / "restart.part").rename(k)
        print(
            time.strftime("%H:%M"),
            y,
            f"reflected {np.mean([q[NAMES.index('FSUTOA')] for q in G[-12:]]):.2f}, emitted {np.mean([q[NAMES.index('FLUT')] for q in G[-12:]]):.2f} W m-2, air {np.mean([q[NAMES.index('TREFHT')] for q in G[-12:]]):.2f} K, {(time.time() - t0) / 60:.1f} min",
            flush=True,
        )
    xr.Dataset(
        {
            "globe": (("month", "field"), np.array(G)),
            "zonal": (("month", "field", "lat"), np.array(Z)),
            "FSUTOA": (("month", "lat", "lon"), np.array(F)),
        },
        {"month": K, "field": NAMES, "lat": f.lat.values, "lon": f.lon.values},
        dict(model="CAMulator, epoch 69", state=str(state)),
    ).to_netcdf(
        out / "monthly.nc",
        engine="h5netcdf",
        encoding={v: dict(compression="gzip", compression_opts=2, shuffle=True) for v in ("zonal", "FSUTOA")},
    )
    print(name, "stored", len(K), "months,", round((time.time() - t0) / 60, 1), "min")


if __name__ == "__main__":
    {"weights": weights, "fields": fields, "ocean": ocean, "run": run}[sys.argv[1]](*sys.argv[2:])
