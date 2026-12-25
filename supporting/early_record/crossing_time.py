"""Terra crossed the equator 15 minutes later until February 2002. What does a look 15 minutes later do to the daily mean?

From hourly CERES fluxes, clouds compared at equal heights of the sun before and after noon (Supplementary Note 29).

Reads   data/extract/syn1deg_mhour_lw, data/raw/era5_invariant/era5_lsm.nc
Writes  results/supporting/early_record/crossing_time.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import xarray as xr

from sunlight.paths import RAW, REDUCED, store


def crossing():
    """Change of the scene between equal sun heights before and after noon, from hourly CERES SYN1deg fluxes;
    effect of a look 15 minutes later on the daily mean.
    """
    F = sorted((REDUCED / "syn1deg_mhour_lw").glob("*.nc"))
    d0 = xr.open_dataset(F[0])
    sw = next(v for v in d0.data_vars if "sw" in v and "insol" not in v and "clr" not in v)
    so = next(v for v in d0.data_vars if "insol" in v)
    lat, lon = d0.lat.values, d0.lon.values
    L = (
        xr.open_dataset(RAW / "era5_invariant/era5_lsm.nc")
        .lsm.squeeze()
        .sortby("latitude")
        .interp(latitude=lat, longitude=lon)
        .values
    )
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones(len(lon))
    R = {}
    per = {}
    full = float((np.sin(np.deg2rad(60)) - np.sin(np.deg2rad(-60))) / 2)
    for f in F:
        d = xr.open_dataset(f).squeeze()
        A, S = d[sw].values.astype(float), d[so].values.astype(float)
        A = np.where(np.isfinite(A) & np.isfinite(S) & (S > 20), A, np.nan)
        S = np.where(np.isfinite(S), S, 0)
        day = S.mean(0)

        def albedo_at(local):  # albedo at a local time: linear between the two nearest hourly means
            g = (local - lon / 15) % 24
            i = np.floor(g - 0.5).astype(int) % 24
            u = (g - 0.5) % 1
            j = (i + 1) % 24
            c = np.arange(len(lon))

            def hourly_albedo(k):
                return A[k, :, c].T / np.where(S[k, :, c].T > 20, S[k, :, c].T, np.nan)

            return hourly_albedo(i) * (1 - u) + hourly_albedo(j) * u

        e = day * (albedo_at(13.375) - albedo_at(10.625)) * 0.25 / 2.75
        for n, k in (("60S-60N", np.ones_like(w)), ("ocean", L < 0.1), ("land", L > 0.9)):
            q = w * k * np.isfinite(e)
            per.setdefault(n, []).append(
                (f.stem[-6:], float((np.nan_to_num(e) * q).sum() / q.sum()), float(q.sum() / w.sum()))
            )
    for n, v in per.items():
        x = np.array([a[1] for a in v])
        yr = pd.Series(x, [a[0][:4] for a in v]).groupby(level=0).mean()
        R[n] = dict(
            later_look_15_minutes=float(x.mean()),
            scatter_of_years=float(yr.std(ddof=1)),
            share_of_area=float(np.mean([a[2] for a in v])),
            months=len(v),
        )
    g = R["60S-60N"]["later_look_15_minutes"] * full
    R["globe_if_zero_elsewhere"] = g
    store("early_record/crossing_time", R)


if __name__ == "__main__":
    crossing()
