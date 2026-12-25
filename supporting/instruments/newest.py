"""By how much does CERES on NOAA-20 read too little since 2023? Five checks and their weighted sum (Supplementary Note 24).

  radiances   CERES against the raw radiances of VIIRS in the same footprints of bright cloud; yardstick: CERES against MODIS on Aqua
              and Terra between two such periods -> newest_raw_radiances
  sum         lamp and sun on board, cloud-free sky, Aqua in matched footprints, CERES on Suomi NPP, and the camera -> newest

Some of the half-widths are set by judgement. Run cameras.py and analysis/07_clouds.py first.

Reads   data/extract/{ssf_n20,ssf_aqua,ssf_terra}, results/series/ceres_lamp_sun_and_aqua.csv, results/clouds/by_field.json,
        results/supporting/instruments/{noaa20_alone,drift_of_cameras}.json
Writes  results/supporting/instruments/newest_raw_radiances.json, newest.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import xarray as xr

from sunlight.parallel import in_parallel
from sunlight.paths import REDUCED, SERIES, read_json, store, supporting
from sunlight.statistics import window_excess


def raw_month(a):
    """Footprints of one month and class with every band: ln of the CERES radiance, ln of the camera's bands,
    angles; at most 8000 a class.
    """
    folder, m, bands = a
    V = []
    for f in sorted((REDUCED / folder).glob(f"{folder}_{m}*.nc")):
        with xr.open_dataset(f) as d:
            if d.sizes.get("fp", 0):
                V.append(
                    np.stack(
                        [d[v].values.astype("f8") for v in ("cls", "sw_rad", "sza", "vza", "raa", *bands)], 1
                    )
                )
    x = np.concatenate(V) if V else np.zeros((0, 5 + len(bands)))
    x = x[np.isfinite(x).all(1) & (x[:, 1] > 0) & (x[:, 5:] > 0).all(1) & (x[:, 2] < 75)]
    r = np.random.default_rng(int(m))
    R = {}
    for c in (1, 2):
        y = x[x[:, 0] == c]
        R[c] = y[r.permutation(len(y))[:8000]].astype("f4")
    return m, R


def raw_series(D, base, use, cls):
    """Monthly means (per cent) of what is left of ln CERES radiance after the camera's bands USE and the
    angles, fitted to the months of BASE with equal weight; calendar means of the base removed.
    """

    def design(y):
        m0, m1, z = (
            np.cos(np.deg2rad(y[:, 2])),
            np.cos(np.deg2rad(y[:, 3])),
            np.cos(np.deg2rad(y[:, 4])) * np.sin(np.deg2rad(y[:, 2])) * np.sin(np.deg2rad(y[:, 3])),
        )
        L = np.log(y[:, [5 + i for i in use]])
        return np.c_[np.ones(len(y)), L, L[:, :1] ** 2, L[:, :1] * m0[:, None], m0, m0**2, m1, m1**2, z, z**2]

    M = [m for m in D if len(D[m][cls]) >= 200]
    A = b = 0.0
    for m in M:
        if base[0] <= m <= base[1]:
            x, y = design(D[m][cls]), np.log(D[m][cls][:, 1])
            A = A + x.T @ x / len(y)
            b = b + x.T @ y / len(y)
    k = np.linalg.lstsq(A, b, rcond=None)[0]
    r = pd.Series(
        {f"{m[:4]}-{m[4:]}": 100 * float((np.log(D[m][cls][:, 1]) - design(D[m][cls]) @ k).mean()) for m in M}
    )
    q = r[f"{base[0][:4]}-{base[0][4:]}" : f"{base[1][:4]}-{base[1][4:]}"]
    return r - q.groupby(q.index.str[5:]).mean().reindex(r.index.str[5:]).values


def radiances():
    """What is left of the CERES radiance after the camera's bands, from 2023 on less May 2018 to 2022.

    Yardstick: the same for Aqua and Terra with MODIS, three years less the years before them, from 2003 on.
    """
    R = {}
    C = {}
    name = {1: "closed low cloud", 2: "deep convective cloud"}
    for folder in ("ssf_n20", "ssf_aqua", "ssf_terra"):
        F = sorted((REDUCED / folder).glob("*.nc"))
        months = sorted({f.stem.split("_")[-1][:6] for f in F})
        d = xr.open_dataset(max(F[:200], key=lambda f: f.stat().st_size))
        bands = sorted(v for v in d.data_vars if v.startswith("img_"))
        keep = [v for v in bands if float(np.isfinite(d[v].values.astype("f8")).mean()) > 0.3]
        D = dict(in_parallel(raw_month, [(folder, m, keep) for m in months], chunksize=4))
        if folder == "ssf_n20":
            for c in name:
                for u, w in {
                    "all bands": range(len(keep)),
                    **{b[4:]: [i] for i, b in enumerate(keep)},
                }.items():
                    s = raw_series(D, ("201805", "202212"), list(w), c)
                    e = window_excess(
                        s,
                        {
                            "2023-2025": ("2023-01", "2025-12"),
                            "2023": ("2023-01", "2023-12"),
                            "2024": ("2024-01", "2024-12"),
                            "2025": ("2025-01", "2025-12"),
                            "June to December 2023": ("2023-06", "2023-12"),
                            "April 2022 to December 2022": ("2022-04", "2022-12"),
                        },
                        base=("2018-05", "2022-12"),
                        line=False,
                    )
                    R.setdefault(name[c], {})[u] = {
                        **{k: [float(v[0]), float(v[1])] for k, v in e.items()},
                        "scatter_of_a_month": float(s["2018-05":"2022-12"].std()),
                    }
                    C[f"{name[c]} | {u}"] = s
        else:
            Y = {}
            for c in name:
                for u, w in {
                    "all bands": range(len(keep)),
                    **{b[4:]: [i] for i, b in enumerate(keep)},
                }.items():
                    v = []
                    for y in range(2003, 2015):
                        s = raw_series(D, (f"{y}01", f"{y + 4}08"), list(w), c)
                        v.append(float(s[f"{y + 4}-09" : f"{y + 7}-08"].mean()))
                    Y.setdefault(name[c], {})[u] = dict(changes=v, rms=float(np.sqrt(np.mean(np.square(v)))))
            R[f"yardstick {folder[4:]}"] = Y
    store("instruments/newest_raw_radiances", R)


def weighted_sum():
    """The five checks and their mean, weighted by their half-widths."""
    W = pd.read_csv(SERIES / "ceres_lamp_sun_and_aqua.csv", index_col=0)
    A, B = ("2018-05", "2022-12"), ("2023-01", "2025-12")
    unit = 0.99
    ch = {k: float(W[k][B[0] : B[1]].mean() - W[k][A[0] : A[1]].mean()) for k in W}
    R = {
        "slides, change in per cent": ch,
        "calendar months of both periods": "56 and 36",
    }  # 1 % of the reflected sunlight is 0.99 W m-2
    x = W["Aqua minus NOAA-20"]
    q = x[:"2023-02"]
    ws = [q.iloc[i + 24 : i + 48].mean() - q.iloc[i : i + 24].mean() for i in range(0, len(q) - 47)]
    late = x["2023-04" : B[1]]
    r1 = max(0.0, float(late.autocorr(1)))
    h3 = float(
        np.hypot(
            1.645 * late.std() * np.sqrt((1 + r1) / (1 - r1) / len(late)),
            1.645 * np.sqrt(np.mean(np.square(ws))),
        )
    )
    aq = float(late.mean() - x[A[0] : A[1]].mean())
    g = read_json("clouds", "by_field")["scale_error_since_2023"]
    al = supporting("instruments/noaa20_alone")["CERES on NOAA-20 alone, 60S-60N"]
    raw_ = supporting("instruments/newest_raw_radiances")
    dr = supporting("instruments/drift_of_cameras")
    v = []
    for k in ("SeaWiFS, 60S-60N", "MERIS, 60S-60N", "MODIS-Aqua, 60S-60N", "VIIRS-Suomi NPP, 60S-60N"):
        y = {int(a): b for a, b in dr[k]["yearly"].items()}
        for s in sorted(y):
            a, b = [y[i] for i in range(s, s + 5) if i in y], [y[i] for i in range(s + 5, s + 8) if i in y]
            if len(a) == 5 and len(b) >= 2:
                v.append(float(np.mean(b) - np.mean(a)))
    wander = float(np.sqrt(np.mean(np.square(v))))
    bands = [
        float(np.mean([z[u]["2023-2025"][0] for u in z if u != "all bands"]))
        for z in (raw_["closed low cloud"], raw_["deep convective cloud"])
    ]
    rr = float(
        np.mean(
            [
                z["rms"]
                for y in ("yardstick aqua", "yardstick terra")
                for c in raw_[y].values()
                for u, z in c.items()
                if u != "all bands"
            ]
        )
    )
    c_ = g["sunlight without clouds"]
    k_ = 0.28 / c_["if_error_of_0.28"]
    V = {
        "1 lamp and sun on board": ((ch["sun"] - ch["lamp"]) * unit, 0.20),
        "2 cloud-free sky": (-k_ * c_["change"], k_ * c_["half_width"]),
        "3 Aqua, matched footprints": (-aq * unit, h3 * unit),
        # -0.25 % against it, less half a decade of its own rise of 0.33 % per decade against Aqua in 2012-2019
        "4 CERES on Suomi NPP": ((-0.25 + 0.33 * 0.5) * unit, 0.25),
        "5 camera beside it, product and raw data": (
            float(np.mean([al["change_from_2023"], np.mean(bands) * unit])),
            float(1.645 * np.mean([wander, rr]) / 1.2),
        ),
    }
    w = np.array([1 / h**2 for _, h in V.values()])
    e = np.array([a for a, _ in V.values()])
    m_ = float((w * e).sum() / w.sum())
    chi = float((w * (e - m_) ** 2).sum()) * 1.645**2
    h_ = float(1 / np.sqrt(w.sum()))
    R.update(
        witnesses={
            k: dict(error=a, half_width=b, weight=float(c / w.sum())) for (k, (a, b)), c in zip(V.items(), w)
        },
        sum=m_,
        half_width=h_,
        chi2=chi,
        without_one={
            k: float((np.delete(w, i) * np.delete(e, i)).sum() / np.delete(w, i).sum())
            for i, k in enumerate(V)
        },
        wander_of_products=dict(rms=wander, cases=v),
        raw_bands=dict(low_cloud=bands[0], deep_cloud=bands[1], yardstick_rms=rr),
    )
    store("instruments/newest", R)


STAGES = {"radiances": radiances, "sum": weighted_sum}

if __name__ == "__main__":
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
