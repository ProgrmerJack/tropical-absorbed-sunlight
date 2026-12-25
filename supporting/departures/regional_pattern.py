"""Do the two departures look like an instrument or like clouds? Their maps against single runs in the place of the planet.

The difference between CERES and the mean of the models in boxes of 5 degrees, 60 S-60 N, March 2000 to April 2002 and September
2018 to December 2021 against 2003-2017, is split into one percentage of the mean reflected light and a rest (Supplementary
Note 27).

Reads   data/extract/amip_maps_1deg, data/raw/era5_invariant/era5_lsm.nc, CERES EBAF
Writes  results/supporting/departures/regional_pattern.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import xarray as xr

from sunlight.paths import CERES, RAW, REDUCED, store

MAPS = REDUCED / "amip_maps_1deg"
LAT, LON = np.arange(-89.5, 90), np.arange(0.5, 360)
REF = ("2003-01", "2017-12")
FIRST, SECOND = ("2000-03", "2002-04"), ("2018-09", "2021-12")
C60 = np.cos(np.deg2rad(LAT[30:150]))[:, None] * np.ones(360)
BELT = {"60-30S": (-60, -30), "30S-30N": (-30, 30), "30-60N": (30, 60)}
SECTOR = {
    "Indian 40-100E": (40, 100),
    "Maritime 100-150E": (100, 150),
    "west Pacific 150-200E": (150, 200),
    "east Pacific 200-280E": (200, 280),
    "Americas to Africa": (280, 400),
}


def boxes_of_5_degrees(A):
    """Sums over boxes of 5 degrees, as one row."""
    return A.reshape(*A.shape[:-2], 24, 5, 72, 5).sum((-3, -1)).reshape(*A.shape[:-2], 1728)


def surfaces():
    """Area weights of the cells of 1 degree: all, ocean, land."""
    L = (
        xr.open_dataset(RAW / "era5_invariant/era5_lsm.nc")
        .lsm.squeeze()
        .sortby("latitude")
        .interp(latitude=LAT[30:150], longitude=LON)
        .values
    )
    return {"all": C60, "ocean": C60 * (L < 0.1), "land": C60 * (L > 0.9)}


def boxed(Z, W):
    """Means over the boxes for every kind of surface."""
    return {
        k: boxes_of_5_degrees(Z * w) / np.where(boxes_of_5_degrees(w) > 0, boxes_of_5_degrees(w), 1)
        for k, w in W.items()
    }


def load():
    """Monthly means in 5 degree boxes, 60 S-60 N, 2000-03..2021-12:

    CERES and every run {model: [run]}; all surfaces, ocean, land.
    """
    W = surfaces()
    e = xr.open_dataset(CERES)
    T = [str(x)[:7] for x in e.time.values]
    k = [i for i, t in enumerate(T) if "2000-03" <= t <= "2021-12"]
    t = [T[i] for i in k]
    O = boxed(e.toa_sw_all_mon.values[k][:, 30:150].astype(float), W)
    M = {}
    for f in sorted(MAPS.glob("*__rsut.nc")):
        d = xr.open_dataset(f)
        assert list(d.month.values.astype(str))[2:] == t
        M.setdefault(d.attrs["model"], []).append(boxed(d.rsut.values[2:, 30:150].astype(float), W))
    return t, O, M, {k: boxes_of_5_degrees(w) for k, w in W.items()}


def change(Z, t, win, ref=REF):
    """Mean over the window of the departures from the calendar-month means of the reference."""
    t = np.array(t)
    mo = np.array([int(i[5:]) for i in t])
    a, b = (t >= win[0]) & (t <= win[1]), (t >= ref[0]) & (t <= ref[1])
    return sum((Z[a & (mo == m)] - Z[b & (mo == m)].mean(0)).sum(0) for m in range(1, 13)) / a.sum()


def split(X, F, w):
    """One percentage f of the mean reflected light F, and the rest: its root mean square in 5 and in 15
    degree boxes; slope of X on F in per cent.
    """
    f = (w * X).sum() / (w * F).sum()
    q = X - f * F

    def tiles_of_15_degrees(A):
        return A.reshape(8, 3, 24, 3).sum((1, 3))

    g = tiles_of_15_degrees(w)
    u = tiles_of_15_degrees(w * q) / np.where(g > 0, g, 1)
    m = (w * F).sum() / w.sum()
    return dict(
        percent=float(100 * f),
        mean=float(f * m),
        rest5=float(np.sqrt((w * q**2).sum() / w.sum())),
        rest15=float(np.sqrt((g * u**2).sum() / g.sum())),
        slope=float(100 * (w * (F - m) * X).sum() / (w * (F - m) ** 2).sum()),
    )


def pattern():
    """The two departures of CERES from the models, split, against single runs in the place of the planet and
    against changes that are real.
    """
    t, O, M, W = load()
    n = {m: len(v) for m, v in M.items()}
    R = dict(runs=n)
    la = np.repeat(np.arange(-57.5, 60, 5), 72)
    lo = np.tile(np.arange(2.5, 360, 5), 24)

    def contribution(X, w, k):
        return float((X * w * k).sum() / W["all"].sum())

    for name, win in (("2002", FIRST), ("2018-2020", SECOND)):
        R[name] = {}
        for sf in ("all", "ocean", "land"):
            w = W[sf]
            ob = change(O[sf], t, win)
            mm = {m: np.mean([change(x[sf], t, win) for x in v], 0) for m, v in M.items()}
            F = np.mean([O[sf][[i for i, q in enumerate(t) if REF[0] <= q <= REF[1]]].mean(0)], 0)
            X = ob - np.mean(list(mm.values()), 0)
            x = split(X, F, w)
            N = [
                split(change(v[sf], t, win) - np.mean([mm[k] for k in mm if k != m], 0), v[sf].mean(0), w)
                for m, vs in M.items()
                for v in vs
            ]

            def column(k):
                return np.array([q[k] for q in N])

            wt = np.concatenate([[1 / len(vs)] * len(vs) for vs in M.values()])
            wt /= wt.sum()
            sd = float(np.sqrt((wt * column("percent") ** 2).sum()))

            def pattern_correlation(a, b):
                return float(np.corrcoef(np.sqrt(w) * a, np.sqrt(w) * b)[0, 1])

            x.update(
                percent_half_width=1.89 * sd,
                runs_percent=[float(column("percent").min()), float(column("percent").max())],
                pattern=pattern_correlation(ob, np.mean(list(mm.values()), 0)),
                pattern_runs=float(
                    np.mean(
                        [
                            pattern_correlation(
                                change(v[sf], t, win), np.mean([mm[k] for k in mm if k != m], 0)
                            )
                            for m, vs in M.items()
                            for v in vs
                        ]
                    )
                ),
            )
            for k in ("rest5", "rest15"):
                x[k + "_runs"] = [float(q) for q in np.percentile(column(k), [5, 50, 95])]
                s0 = float((wt * column(k) ** 2).sum())
                x["patchiness_" + k[4:]] = float(np.sqrt(max(0.0, x[k] ** 2 - s0)) / abs(x["mean"]))
                x[k + "_runs_above"] = int((column(k) >= x[k]).sum())
            x["slope_half_width"] = float(
                1.89 * np.sqrt((wt * (column("slope") - (wt * column("slope")).sum()) ** 2).sum())
            )
            R[name][sf] = x
        w = W["all"]
        mm = {m: np.mean([change(x["all"], t, win) for x in v], 0) for m, v in M.items()}
        X = change(O["all"], t, win) - np.mean(list(mm.values()), 0)
        D = [
            change(v["all"], t, win) - np.mean([mm[k] for k in mm if k != m], 0)
            for m, vs in M.items()
            for v in vs
        ]
        R[name]["regions"] = {}
        for b, l in BELT.items():
            o = []
            for s_, z in {**SECTOR, "all": (0, 360)}.items():
                k = (
                    (la > l[0])
                    & (la < l[1])
                    & (((lo >= z[0]) & (lo < z[1])) | ((lo + 360 >= z[0]) & (lo + 360 < z[1])))
                )
                v = contribution(X, w, k)
                h = 1.89 * float(np.std([contribution(q, w, k) for q in D]))
                R[name]["regions"][f"{b} {s_}"] = [v, h]
                o.append(f"{s_} {v:+.2f} ± {h:.2f}")
    w = W["all"]
    Y = []
    mean = {m: np.mean([x["all"] for x in v], 0) for m, v in M.items()}
    ms = sorted(mean)
    A, B = np.mean([mean[m] for m in ms[::2]], 0), np.mean([mean[m] for m in ms[1::2]], 0)
    F = np.mean(list(mean.values()), 0).mean(0)
    for a in range(
        2003,
        2021,
        # real changes: two windows of two years in the models; two halves of the models give the common part
        # without noise
    ):
        for b in range(a + 2, 2021):
            p, q = (change(Z, t, (f"{b}-01", f"{b + 1}-12"), (f"{a}-01", f"{a + 1}-12")) for Z in (A, B))

            def fraction(X):
                return (w * X).sum() / (w * F).sum()

            fa, fb = fraction(p), fraction(q)
            z = (w * (p - fa * F) * (q - fb * F)).sum() / w.sum()
            f = (fa + fb) / 2
            Y.append((a, b, float(100 * f), float(np.sqrt(max(z, 0)) / abs(f * (w * F).sum() / w.sum()))))
    Y.sort(key=lambda v: -abs(v[2]))
    big = Y[: len(Y) // 4]
    R["yardstick_models"] = dict(pairs=len(Y), largest=big, smallest_patchiness=min(v[3] for v in Y))
    F = O["all"].mean(0)
    x = split(change(O["all"], t, ("2013-01", "2017-12"), ("2003-01", "2007-12")), F, w)
    R["ceres_2003_2017"] = x
    store("departures/regional_pattern", R)


if __name__ == "__main__":
    pattern()
