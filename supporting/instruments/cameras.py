"""CERES against ocean-colour cameras and other witnesses over the ice-free ocean, 60 S-60 N.

  drift      trend of CERES against SeaWiFS, MERIS, MODIS and VIIRS, and of the cameras against each other
             -> drift_of_cameras (Supplementary Note 26)
  alone      CERES on NOAA-20, CERES on Aqua and the joined record against VIIRS on NOAA-20 -> noaa20_alone (read by `june` and by
             newest.py)
  june       May and June 2023: which of the two instruments on NOAA-20 changed? CERES on Terra and three cameras as referees
             -> june_2023 (Note 25)
  witnesses  daylight from EPIC and reflectivity from OMPS, their scatter against CERES in 2015-2022, and the sunlight that the
             growing water vapour takes from VIIRS's point of view -> water_vapour_and_further_witnesses (Note 25)

Reads   data/extract/{seawifs,meris,aqua,terra,npp,n20,epic,omps_n20,omps_npp}_par, data/extract/ssf1deg_{terra,n20_sw,aqua_sw},
        data/raw/{rss_vapor,era5_kernels_huang2023,era5_gdex_plt,era5_gdex_q}, CERES EBAF
Writes  results/supporting/instruments/*.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import xarray as xr

from sunlight.cameras import read, trend_with_error
from sunlight.months import departures
from sunlight.paths import CERES, RAW, REDUCED, store, supporting
from sunlight.statistics import window_excess


def drift_of_cameras():
    """Trend of CERES minus scaled PAR for five instruments, and of the instruments against each other.

    Factor from detrended departures.
    """
    e = xr.open_dataset(CERES)
    T = [str(x)[:7] for x in e.time.values]
    Sol = e.solar_mon.values.astype(float)
    Ref = e.toa_sw_all_mon.values.astype(float)
    lat = np.arange(-89.5, 90)
    w0 = np.cos(np.deg2rad(lat))[:, None] * np.ones(360) * (np.abs(lat) < 60)[:, None]
    R = {}
    K = {}
    INS = {
        "SeaWiFS": ("seawifs_par", "2000-03", "2007-12"),
        "MERIS": ("meris_par", "2002-05", "2012-03"),
        "MODIS-Aqua": ("aqua_par", "2002-07", "2021-12"),
        "VIIRS-Suomi NPP": ("npp_par", "2012-02", "2026-05"),
        "VIIRS-NOAA-20": ("n20_par", "2018-01", "2026-05"),
    }

    def series(src, a, b, band=(-60, 60), need=130, only=None):
        t, P, N = read(src)
        ix = np.array([str(m) for m in t])
        k = (ix >= a) & (ix <= b)
        q = (N[:, 60:120] >= need).mean((1, 2))
        k &= q > 0.9 * np.median(q[k])
        left = [i for i, z in zip(ix, k) if not z and a <= i <= b]
        ix, P, N = ix[k], P[k], N[k]
        mo = np.array([int(i[5:]) for i in ix])
        W = np.stack(
            [
                w0
                * ((lat > band[0]) & (lat < band[1]))[:, None]
                * ((N >= need) & np.isfinite(P))[mo == m].all(0)
                if (mo == m).any()
                else w0 * 0
                for m in range(1, 13)
            ]
        )
        j = np.array([T.index(i) for i in ix])
        cl = np.stack([Sol[[u for u, x in enumerate(T) if int(x[5:]) == m]].mean(0) for m in range(1, 13)])
        C = np.where(Sol[j] > 1, Ref[j] / np.where(Sol[j] > 1, Sol[j], 1) * cl[mo - 1], 0)

        def mean_over_cells(X):
            return pd.Series(
                (np.where(W[mo - 1] > 0, X, 0) * W[mo - 1]).sum((1, 2)) / W[mo - 1].sum((1, 2)), ix
            )

        def departures_by_month(s):
            return pd.Series(s.values - s.groupby(mo).mean().reindex(mo).values, s.index)

        return (
            departures_by_month(mean_over_cells(C)),
            departures_by_month(mean_over_cells(P)),
            left,
            int((W[6] > 0).sum()),
            float(mean_over_cells(C).mean()),
        )

    def detrended(s):
        return s - np.polyval(np.polyfit(np.arange(len(s)), s.values, 1), np.arange(len(s)))

    for n, (src, a, b) in INS.items():
        if len(list((REDUCED / src).glob("*.nc"))) < 24:
            continue
        for bn, band in (("60S-60N", (-60, 60)), ("30S-30N", (-30, 30))):
            c, p, left, cells, level = series(src, a, b, band)
            x, y = detrended(p), detrended(c)
            rr = float(np.corrcoef(x, y)[0, 1])
            f = float((x * y).sum() / (x**2).sum())
            D = c - f * p
            z = dict(
                months=len(c),
                left_out=left,
                cells=cells,
                level=level,
                correlation_detrended=rr,
                factor=f,
                ceres=trend_with_error(c),
                witness=trend_with_error(f * p),
                difference=trend_with_error(D),
                difference_steepest=trend_with_error(c - f / rr**2 * p),
                scatter=float(detrended(D).std()),
                yearly={k: float(v) for k, v in D.groupby(D.index.str[:4]).mean().items()},
            )
            R[f"{n}, {bn}"] = z
            if bn == "60S-60N":
                K[n] = f * p
            if (
                n == "MODIS-Aqua" and bn == "60S-60N"
            ):  # the change of 2018-2020 with the steady ageing of Aqua taken out

                def decimal_years(s):
                    return np.array([int(i[:4]) + (int(i[5:]) - 0.5) / 12 for i in s.index])

                q = D[D.index <= "2017-12"]
                u = decimal_years(q)
                B = np.polyfit(u, q.values, 1)
                v = q.values - np.polyval(B, u)
                s0 = float(np.sqrt((v**2).sum() / (len(v) - 2)))
                a1 = max(0.0, float(np.corrcoef(v[1:], v[:-1])[0, 1]))
                late = D[D.index >= "2019-01"]
                rest = float((late.values - np.polyval(B, decimal_years(late))).mean())
                h = float(
                    1.645
                    * s0
                    * np.sqrt((1 + a1) / (1 - a1))
                    * np.sqrt(
                        1 / len(late)
                        + 1 / len(q)
                        + (decimal_years(late).mean() - u.mean()) ** 2 / ((u - u.mean()) ** 2).sum()
                    )
                )
                cc = c.copy()
                g = float(
                    cc[cc.index >= "2019-01"].mean()
                    - cc[(cc.index >= "2014-01") & (cc.index <= "2017-12")].mean()
                )
                m0 = D[(D.index >= "2014-01") & (D.index <= "2017-12")]
                rb = float((m0.values - np.polyval(B, decimal_years(m0))).mean())
                z["second_change_drift_removed"] = dict(
                    drift_to_2017=trend_with_error(q), ceres=g, difference=rest - rb, half_width=h
                )
            if n == "VIIRS-Suomi NPP" and bn == "60S-60N":
                d1, _d2 = D[D.index <= "2022-03"], D[D.index >= "2022-04"]
                z["difference_to_2022_03"] = trend_with_error(d1)
    n = list(K)
    for i in range(len(n)):
        for j in range(i + 1, len(n)):
            u = K[n[i]].index.intersection(K[n[j]].index)
            if len(u) >= 48:
                d = K[n[i]][u] - K[n[j]][u]
                g = d - d.groupby(d.index.str[5:]).transform("mean")
                R[f"{n[i]} minus {n[j]}"] = dict(months=len(u), trend=trend_with_error(g))
    store("instruments/drift_of_cameras", R)


def noaa20_alone():
    """CERES on NOAA-20 (SSF1deg Edition 1C), CERES on Aqua (Edition 4A) and EBAF minus scaled PAR of VIIRS on
    NOAA-20, same ocean cells.
    """
    t, P, N = read("n20_par")
    ix = np.array([str(m) for m in t])
    k = (ix >= "2018-08") & (ix <= "2026-05")
    ix, P, N = ix[k], P[k], N[k]
    mo = np.array([int(i[5:]) for i in ix])
    lat = np.arange(-89.5, 90)
    e = xr.open_dataset(CERES)
    T = [str(x)[:7] for x in e.time.values]
    Sol = e.solar_mon.values.astype(float)
    cl = np.stack([Sol[[u for u, x in enumerate(T) if int(x[5:]) == m]].mean(0) for m in range(1, 13)])
    R = {}

    def reflected_share(folder):
        A = np.full(P.shape, np.nan)
        for i, m in enumerate(ix):
            f = REDUCED / folder / f"{folder}_{m[:4]}{m[5:]}.nc"
            if f.exists():
                d = xr.open_dataset(f).squeeze()
                a, b = d.all_toa_sw_reg.values.astype(float), d.toa_sw_insol_reg.values.astype(float)
                A[i] = (
                    np.where((a > 0) & (a < 1400) & (b > 1), a / np.where(b > 1, b, 1), np.nan)
                    * cl[mo[i] - 1]
                )
        return A

    j = np.array([T.index(i) for i in ix])
    F = {
        "CERES on NOAA-20 alone": reflected_share("ssf1deg_n20_sw"),
        "CERES on Aqua alone": reflected_share("ssf1deg_aqua_sw"),
        "EBAF": np.where(
            Sol[j] > 1,
            e.toa_sw_all_mon.values[j].astype(float) / np.where(Sol[j] > 1, Sol[j], 1) * cl[mo - 1],
            np.nan,
        ),
    }
    have = {n: np.isfinite(A[:, 60:120]).mean((1, 2)) > 0.5 for n, A in F.items()}
    good = have["CERES on NOAA-20 alone"]
    for bn, lo, hi in (
        ("60S-60N", -60, 60),
        ("30S-30N", -30, 30),
        ("30-60N", 30, 60),
        ("0-30N", 0, 30),
        ("30S-0", -30, 0),
        ("60-30S", -60, -30),
    ):
        w0 = np.cos(np.deg2rad(lat))[:, None] * np.ones(360) * ((lat > lo) & (lat < hi))[:, None]
        ok = (N >= 130) & np.isfinite(P) & np.isfinite(F["CERES on NOAA-20 alone"])
        W = np.stack([w0 * ok[(mo == m) & good].all(0) for m in range(1, 13)])
        S = {}
        for n, A in {**F, "PAR": P}.items():
            q = good & have.get(n, good)
            s = pd.Series(
                (np.where(W[mo[q] - 1] > 0, np.nan_to_num(A[q]), 0) * W[mo[q] - 1]).sum((1, 2))
                / W[mo[q] - 1].sum((1, 2)),
                ix[q],
            )
            b = s[s.index <= "2022-03"]
            S[n] = pd.Series(
                s.values - b.groupby(b.index.str[5:]).mean().reindex(s.index.str[5:]).values, s.index
            )
        for n in F:
            u = S[n].index
            p = S["PAR"][u]
            x, y = (
                z.values - np.polyval(np.polyfit(np.arange(len(z)), z.values, 1), np.arange(len(z)))
                for z in (p, S[n])
            )
            g = float((x * y).sum() / (x**2).sum())
            D = S[n] - g * p
            b1, b2 = D[D.index <= "2022-12"], D[D.index >= "2023-01"]
            r = dict(
                months=len(D),
                factor=g,
                correlation=float(np.corrcoef(x, y)[0, 1]),
                yearly={a: float(v) for a, v in D.groupby(D.index.str[:4]).mean().items()},
                trend_to_2022=trend_with_error(b1),
            )
            if len(b2) > 24:
                v = np.r_[b1 - b1.mean(), b2 - b2.mean()]
                a1 = max(0.0, float(np.corrcoef(v[1:], v[:-1])[0, 1]))
                r.update(
                    change_from_2023=float(b2.mean() - b1.mean()),
                    half_width=float(
                        1.645
                        * v.std(ddof=2)
                        * np.sqrt((1 + a1) / (1 - a1))
                        * np.sqrt(1 / len(b1) + 1 / len(b2))
                    ),
                )
            R[f"{n}, {bn}"] = r
        d = (S["EBAF"] - S["CERES on NOAA-20 alone"]).dropna()
        R[f"EBAF minus CERES on NOAA-20, {bn}"] = {
            a: float(v) for a, v in d.groupby(d.index.str[:4]).mean().items()
        }
    store("instruments/noaa20_alone", R)


def vapour_light(ix):
    """Sunlight absorbed by the change of water vapour over the ocean, W m-2, monthly, 1 degree (0 to 360):
    vapour column of the microwave radiometers (RSS) times the shortwave vapour kernel (ERA5 kernels, Huang
    and Huang 2023, all sky), the change spread over the column in equal shares; departures from the calendar
    means of 2018 to 2022.
    """
    K = xr.open_dataset(RAW / "era5_kernels_huang2023/ERA5_kernel_wv_sw_nodp_TOA.nc").TOA_all.fillna(0.0)
    file = {
        l: g
        for l in (1000, 925, 850, 700, 600, 500, 400, 300, 200, 100)
        for g in (
            RAW / f"era5_gdex_plt/era5_t_{l}_2010.nc",
            RAW / f"era5_gdex_q/era5_t_{l}_2010.nc",
        )
        if g.exists()
    }
    lev = list(file)
    T = []
    for l in lev:
        d = xr.open_dataset(file[l]).squeeze()
        v = d[[k for k in d.data_vars if d[k].ndim == 3][0]]
        la = [c for c in v.dims if "lat" in c][0]
        T.append(
            v.interp({la: K.latitude.values}).mean([c for c in v.dims if "lon" in c]).values.reshape(12, -1)
        )
    z = np.log(np.array(lev, float))
    o = np.argsort(z)
    T = np.array(T)[o]
    t = np.array(
        [
            [
                [np.interp(np.log(max(float(p), 1.0)), z[o], T[:, m, j]) for j in range(T.shape[2])]
                for p in K.level.values
            ]
            for m in range(12)
        ]
    )
    S = (K.values / (2.5e6 / (461.5 * t**2))[..., None])[:, K.level.values >= 100].sum(
        1
    )  # W m-2 for a change of ln(vapour) by 1
    D = (
        xr.DataArray(
            S,
            dims=("m", "lat", "lon"),
            coords={"m": range(12), "lat": K.latitude.values, "lon": K.longitude.values},
        )
        .interp(lat=np.arange(-89.5, 90), lon=np.arange(0.5, 360), kwargs=dict(fill_value="extrapolate"))
        .values
    )
    d = xr.open_dataset(RAW / "rss_vapor/merged_vapor_1988-2025.nc", decode_times=False)
    v = np.roll(d.merged_vapor.transpose("time", "latitude", "longitude").values.astype(float), 180, 2)
    v[(v <= 0) | (v > 90)] = np.nan
    M = [f"{y}-{m:02d}" for y in range(1988, 2026) for m in range(1, 13)]
    assert len(M) == len(v)
    mo = np.array([int(i[5:]) for i in ix])
    L = np.log(v[[M.index(i) for i in ix]])
    b = (
        np.log(v[[k for k, i in enumerate(M) if "2018-01" <= i <= "2022-12"]])
        .reshape(5, 12, 180, 360)
        .mean(0)
    )
    return (L - b[mo - 1]) * D[mo - 1], float(np.nanmean(D[:, 60:120]))


def further_witnesses(stage, R):
    """Did CERES on NOAA-20 change in 2023?

    EPIC (daylight), OMPS on NOAA-20 and on Suomi NPP (reflectivity at 331 nm times the mean insolation of the
    calendar month) as witnesses. `noise`: months to December 2022 only; `after`: only witnesses that passed.
    """

    lat = np.arange(-89.5, 90)
    e = xr.open_dataset(CERES)
    T = [str(x)[:7] for x in e.time.values]
    Sol = e.solar_mon.values.astype(float)
    cl = np.stack([Sol[[u for u, x in enumerate(T) if int(x[5:]) == m]].mean(0) for m in range(1, 13)])
    end = "2022-12" if stage == "noise" else "2025-12"
    tv, _, Nv = read("n20_par")
    iv = np.array([str(m) for m in tv])
    moist = {
        m: (Nv[(iv >= "2018-01") & (iv <= "2022-12") & np.array([int(i[5:]) == m for i in iv])] >= 130).all(0)
        for m in range(1, 13)
    }  # ice-free ocean: cells that VIIRS fills in every year of the calendar month
    w0 = np.cos(np.deg2rad(lat))[:, None] * np.ones(360) * (np.abs(lat) < 60)[:, None]
    out = {}

    def reflected_by(name, ix):
        A = np.full((len(ix), 180, 360), np.nan)
        mo = [int(i[5:]) for i in ix]
        for k, m in enumerate(ix):
            if name == "EBAF":
                if m in T:
                    j = T.index(m)
                    A[k] = (
                        np.where(
                            Sol[j] > 1,
                            e.toa_sw_all_mon.values[j].astype(float) / np.where(Sol[j] > 1, Sol[j], 1),
                            np.nan,
                        )
                        * cl[mo[k] - 1]
                    )
            else:
                g = REDUCED / f"ssf1deg_n20_sw/ssf1deg_n20_sw_{m[:4]}{m[5:]}.nc"
                if g.exists():
                    d = xr.open_dataset(g).squeeze()
                    a, b = d.all_toa_sw_reg.values.astype(float), d.toa_sw_insol_reg.values.astype(float)
                    A[k] = (
                        np.where((a > 0) & (a < 1400) & (b > 1), a / np.where(b > 1, b, 1), np.nan)
                        * cl[mo[k] - 1]
                    )
        return A

    for n, src in (
        ("EPIC", "epic_par"),
        ("OMPS NOAA-20", "omps_n20_par"),
        ("OMPS Suomi NPP", "omps_npp_par"),
        ("VIIRS NOAA-20", "n20_par"),
    ):
        if (
            stage != "noise"
            and not n.startswith("VIIRS")
            and not any(R["noise"][k]["close_enough"] for k in R["noise"] if k.startswith(n))
        ):
            continue  # VIIRS is no witness here: only the part of the vapour is of interest here
        F = sorted((REDUCED / src).glob(f"{src}_*.nc"))
        ix = np.array([g.stem[-6:-2] + "-" + g.stem[-2:] for g in F])
        F = [g for g, i in zip(F, ix) if "2015-08" <= i <= end and (n != "VIIRS NOAA-20" or i >= "2018-01")]
        ix = np.array([g.stem[-6:-2] + "-" + g.stem[-2:] for g in F])
        D = [xr.open_dataset(g).load() for g in F]
        mo = np.array([int(i[5:]) for i in ix])
        P, N = (
            np.stack([d.par.values for d in D]).astype(float),
            np.stack([d.pixels.values for d in D]).astype(float),
        )
        P = P * cl[mo - 1] if n.startswith("OMPS") else P
        for c in ("EBAF", "CERES on NOAA-20 alone"):
            C = reflected_by(c, ix)
            H, unit = vapour_light(ix)
            ok = (
                np.isfinite(P)
                & np.isfinite(C)
                & np.isfinite(H)
                & (N >= 100)
                & np.stack([moist[m] for m in mo])
            )
            base = ix <= "2022-12"
            good = ok[:, 60:120].mean((1, 2)) > 0.35
            W = np.stack(
                [
                    w0 * (ok[(mo == m) & good].all(0) if ((mo == m) & good & base).any() else 0)
                    for m in range(1, 13)
                ]
            )[mo - 1]
            good &= W.sum((1, 2)) > 0

            def mean_over_cells(X):
                return pd.Series(
                    (np.where(W[good] > 0, np.nan_to_num(X[good]), 0) * W[good]).sum((1, 2))
                    / W[good].sum((1, 2)),
                    ix[good],
                )

            def departures_to_2022(series):
                return departures(series, ("2000-01", "2022-12"))

            q, p, v = (
                departures_to_2022(mean_over_cells(C)),
                departures_to_2022(mean_over_cells(P)),
                departures_to_2022(mean_over_cells(H)),
            )
            t = np.array([int(i[:4]) + (int(i[5:]) - 0.5) / 12 for i in q.index])
            k = q.index <= "2022-12"

            def above_line(x):
                return x[k].values - np.polyval(np.polyfit(t[k], x[k].values, 1), t[k])

            g = float((above_line(p) * above_line(q)).sum() / (above_line(p) ** 2).sum())
            r = float(np.corrcoef(above_line(p), above_line(q))[0, 1])
            d = q - g * p
            dv = d + v
            z = d[k].values
            b1, b0 = np.polyfit(t[k], z, 1)
            res = z - b1 * t[k] - b0
            a1 = max(0.0, float(np.corrcoef(res[1:], res[:-1])[0, 1]))
            sd = float(res.std(ddof=2))
            swell = np.sqrt((1 + a1) / (1 - a1))
            noise = 1.645 * sd * swell * np.sqrt(2 / 24)
            st = 1.645 * sd * swell / np.sqrt(((t[k] - t[k].mean()) ** 2).sum())
            half = float(np.hypot(noise, 2.5 * st))
            y = d[k].groupby(d[k].index.str[:4]).mean()
            o = dict(
                months=int(k.sum()),
                correlation=r,
                factor=g,
                monthly_scatter=sd,
                lag1=a1,
                trend_per_decade=[10 * float(b1), 10 * float(st)],
                half_width_of_the_change=half,
                close_enough=bool((r if n.startswith("OMPS") else -r) >= 0.8 and half <= 0.15),
                yearly={a: float(b) for a, b in y.items()},
                cells=int((W[good][0] > 0).sum()),
                difference_with_vapour=float(np.corrcoef(above_line(d), above_line(v))[0, 1]),
                vapour_unit=unit,
            )
            if stage != "noise":

                def mean_between(s, a, b):
                    return float(s[(s.index >= a) & (s.index <= b)].mean())

                X = {}
                for lab, s in (("as measured", d), ("vapour taken out", dv)):
                    X[lab] = dict(
                        change=mean_between(s, "2023-07", "2025-06") - mean_between(s, "2021-01", "2022-12"),
                        from_2023_on=mean_between(s, "2023-01", "2025-12")
                        - mean_between(s, "2018-01", "2022-12"),
                        drift_carried_on=float(2.5 * b1),
                        half_width=half,
                        **{
                            f"{h} months": mean_between(s, "2023-06", str(pd.Period("2023-06") + h - 1))
                            - mean_between(s, str(pd.Period("2023-06") - h), "2023-05")
                            for h in (6, 12)
                        },
                        yearly={a: float(b) for a, b in s.groupby(s.index.str[:4]).mean().items()},
                    )
                    X[lab]["above the line"] = [
                        float(i)
                        for i in window_excess(
                            s,
                            {"w": ("2023-07", min("2025-06", s.index[-1]))},
                            base=(s.index[0], "2022-12"),
                            line=True,
                        )["w"][:2]
                    ]
                o["after"] = X
            out[f"{n}, {c}"] = o
    R[stage] = out


def june_2023():
    """The difference between CERES and VIIRS on NOAA-20 jumps between May and June 2023, too sharply for the
    climate. Which of the two jumped? Referees whose own ageing is slow: CERES on Terra, VIIRS on Suomi NPP,
    MODIS on Aqua and Terra. Ice-free ocean 60 S-60 N, W m-2 of reflected sunlight, insolation held at the
    mean of each calendar month; cameras scaled with the factor of `alone`. Steps of one month on either side
    leave no room for slow drifts.
    """
    lat = np.arange(-89.5, 90)
    e = xr.open_dataset(CERES)
    T = [str(x)[:7] for x in e.time.values]
    Sol = e.solar_mon.values.astype(float)
    cl = np.stack([Sol[[u for u, x in enumerate(T) if int(x[5:]) == m]].mean(0) for m in range(1, 13)])
    g = supporting("instruments/noaa20_alone")["CERES on NOAA-20 alone, 60S-60N"]["factor"]
    ix = [str(m) for m in pd.period_range("2019-01", "2025-12", freq="M")]
    mo = np.array([int(m[5:]) for m in ix])
    k = ix.index("2023-06")
    w0 = np.cos(np.deg2rad(lat))[:, None] * np.ones(360) * (np.abs(lat) < 60)[:, None]

    def reflected_by(folder):
        A = np.full((len(ix), 180, 360), np.nan)
        for i, m in enumerate(ix):
            f = REDUCED / folder / f"{folder}_{m[:4]}{m[5:]}.nc"
            if f.exists():
                d = xr.open_dataset(f).squeeze()
                a, b = d.all_toa_sw_reg.values.astype(float), d.toa_sw_insol_reg.values.astype(float)
                v = np.where((a > 0) & (a < 1400) & (b > 1), a / np.where(b > 1, b, 1), np.nan)
                z = np.full((180, 360), np.nan)
                z[(180 - len(v)) // 2 : (180 + len(v)) // 2] = v
                A[i] = z * cl[mo[i] - 1]
        return A

    def light_of_camera(folder):
        t, P, N = read(folder)
        q = {str(m): i for i, m in enumerate(t)}
        return np.stack(
            [
                np.where(N[q[m]] >= 130, g * P[q[m]], np.nan) if m in q else np.full((180, 360), np.nan)
                for m in ix
            ]
        )

    X = {
        "CERES NOAA-20": reflected_by("ssf1deg_n20_sw"),
        "VIIRS NOAA-20": light_of_camera("n20_par"),
        "CERES Terra": reflected_by("ssf1deg_terra"),
        "VIIRS Suomi NPP": light_of_camera("npp_par"),
        "MODIS Aqua": light_of_camera("aqua_par"),
        "MODIS Terra": light_of_camera("terra_par"),
    }
    sea = np.isfinite(X["VIIRS NOAA-20"])
    R = {}

    def jumps_by_month(a, b, h):
        ok = np.isfinite(X[a]) & np.isfinite(X[b]) & sea
        good = ok[:, 60:120].mean((1, 2)) > 0.3
        W = np.stack(
            [w0 * (ok[(mo == m) & good].all(0) if ((mo == m) & good).any() else 0) for m in range(1, 13)]
        )[mo - 1]
        s = pd.Series(
            np.where(
                good,
                (np.where(W > 0, X[a] - X[b], 0) * W).sum((1, 2)) / np.maximum(W.sum((1, 2)), 1e-9),
                np.nan,
            ),
            ix,
        )
        t = np.arange(len(ix))
        y = s.dropna()
        i = t[good]
        M = np.zeros((len(y), 14))
        M[np.arange(len(y)), mo[good] - 1] = 1
        M[:, 12] = (i - k) / 120
        M[:, 13] = i >= k
        c = np.linalg.lstsq(M, y.values, rcond=None)[0]
        d = pd.Series(np.nan, ix)
        d.iloc[i] = y.values - M[:, :13] @ c[:13]

        def jump(j):
            return (
                d.iloc[j : j + h].mean() - d.iloc[j - h : j].mean()
                if d.iloc[j - h : j + h].notna().all()
                else np.nan
            )

        z = np.array([jump(j) for j in range(h, len(ix) - h + 1) if abs(j - k) >= h])
        z = z[np.isfinite(z)]
        return (
            float(jump(k)),
            float(z.std()),
            float(np.mean(np.abs(z) >= abs(jump(k)))),
            len(z),
            [None if not np.isfinite(v) else round(float(v), 3) for v in d["2022-12":"2023-11"]],
        )

    J = ("CERES Terra", "VIIRS Suomi NPP", "MODIS Aqua", "MODIS Terra")
    for h in (1, 3, 6):
        x = jumps_by_month("CERES NOAA-20", "VIIRS NOAA-20", h)
        R[f"CERES minus VIIRS, both NOAA-20, {h}"] = x
        for a in ("CERES NOAA-20", "VIIRS NOAA-20"):
            Q = {j: jumps_by_month(a, j, h) for j in J}
            w = np.array([1 / q[1] ** 2 for q in Q.values()])
            m = float((w * [q[0] for q in Q.values()]).sum() / w.sum())
            u = float(1.645 / np.sqrt(w.sum()))
            R[f"{a}, {h}"] = dict(against=Q, mean=m, half_width=u)
    store("instruments/june_2023", R)


def witnesses():
    """First the scatter of every witness in the quiet years, then the years after 2022 for those that are
    precise enough.
    """
    result = {}
    further_witnesses("noise", result)
    further_witnesses("after", result)
    store("instruments/water_vapour_and_further_witnesses", result)


STAGES = {"drift": drift_of_cameras, "alone": noaa20_alone, "june": june_2023, "witnesses": witnesses}

if __name__ == "__main__":
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
