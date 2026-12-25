"""Was CERES too bright before mid-2002? SeaWiFS, an ocean-colour camera that was calibrated on the Moon, as a witness.

  first_fit   CERES against scaled daylight of SeaWiFS, 2001-2002 less 2003-2006, on ocean cells that both see; variants
              -> seawifs (its factor and scatter are used by the other scripts)
  pass_time   an error of early CERES and the effect of the changing pass time of SeaWiFS in one fit; the corrected SeaWiFS
              against the eight new models, 1998-2007 -> seawifs_pass_time (Extended Data Fig. 7a, Supplementary Note 29)

Reads   data/extract/{seawifs_par,misr_mal,ssf1deg_terra,amip_rsut_1deg}, CERES EBAF
Writes  results/supporting/early_record/seawifs.json, seawifs_pass_time.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import collections

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

from sunlight.cameras import read
from sunlight.dates import best_jump
from sunlight.paths import CERES, REDUCED, store


def records(last="2007-12"):
    """Reflected sunlight of CERES (CERES; Terra alone) and MISR on the months and grid of SeaWiFS, without
    the changes of the sun.
    """
    t, P, N = read("seawifs_par")
    k = np.array([str(m) >= "2000-03" and str(m) <= last for m in t])
    t, P, N = t[k], P[k], N[k]
    mo = t.month.values
    e = xr.open_dataset(CERES)
    ix = [str(x)[:7] for x in e.time.values]
    i = [ix.index(str(m)) for m in t]
    I = e.solar_mon.values[i].astype(float)
    clim = np.stack([I[mo == m].mean(0) for m in range(1, 13)])[mo - 1]
    F = {"CERES EBAF": e.toa_sw_all_mon.values[i].astype(float) / np.where(I > 1, I, np.nan) * clim}
    A = np.full(I.shape, np.nan)
    T = A.copy()
    for j, m in enumerate(t):
        f = f"{m.year}{m.month:02d}"
        d = xr.open_dataset(REDUCED / f"misr_mal/misr_mal_{f}.nc").squeeze()
        a = d.albedo_bb.values.astype(float)
        A[j] = np.where((a > 0) & (a < 1.2), a, np.nan)
        q = xr.open_dataset(REDUCED / f"ssf1deg_terra/ssf1deg_terra_{f}.nc").squeeze()
        r = q.all_toa_sw_reg.values.astype(float)
        u = q.toa_sw_insol_reg.values.astype(float)
        T[j, 30:150] = np.where((r > 0) & (r < 1400) & (u > 1), r / u, np.nan)
    F["CERES Terra alone"] = T * clim
    F["MISR"] = A * clim
    return t, P, N, F


def compare(
    t,
    P,
    N,
    C,
    lo,
    hi,
    need=130,
    test=("2001-01", "2002-12"),
    ref=("2003-01", "2006-12"),
    fit=("2003-01", "2007-12"),
    slope="record on SeaWiFS",
    extra=None,
    stability=0.0007,
):
    """Step of a record C against scaled SeaWiFS: mean of C - b PAR over the test months minus its mean over
    the reference months. Slope b: noise in SeaWiFS makes "record on SeaWiFS" too flat, noise in the record
    makes "SeaWiFS on record" too steep; the truth lies between.
    """
    mo = t.month.values
    lat = np.arange(-89.5, 90)
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones(360) * ((lat > lo) & (lat < hi))[:, None]
    ok = (N >= need) & np.isfinite(C) & np.isfinite(P) & (np.isfinite(extra) if extra is not None else True)
    W = np.stack([w * ok[mo == m].all(0) for m in range(1, 13)])[mo - 1]
    ix = [str(m) for m in t]

    def mean_over_cells(X):
        return pd.Series(np.nansum(np.where(W > 0, X, 0) * W, (1, 2)) / W.sum((1, 2)), ix)

    def within(s, a):
        return s[(s.index >= a[0]) & (s.index <= a[1])]

    def departures_from_reference(x):
        b = within(x, ref)
        return pd.Series(
            x.values - b.groupby(b.index.str[5:]).mean().reindex(x.index.str[5:]).values, x.index
        )

    c, p = departures_from_reference(mean_over_cells(C)), departures_from_reference(mean_over_cells(P))
    x, y = within(p, fit), within(c, fit)
    r = float(np.corrcoef(x, y)[0, 1])
    b = (
        float(np.polyfit(x, y, 1)[0])
        / {"record on SeaWiFS": 1, "symmetric": abs(r), "SeaWiFS on record": r**2}[slope]
    )
    D = c - b * p
    res = within(D, fit) - within(D, fit).mean()
    sd = float(res.std(ddof=2))
    a = max(0.0, float(np.corrcoef(res[1:], res[:-1])[0, 1]))
    n1, n2 = len(within(D, test)), len(within(D, ref))

    def step(s):
        return float(within(s, test).mean() - within(s, ref).mean())

    se = sd * np.sqrt((1 + a) / (1 - a)) * np.sqrt(1 / n1 + 1 / n2)
    sb = sd / (x.std(ddof=1) * np.sqrt(len(x) - 1)) * np.sqrt((1 + a) / (1 - a)) * abs(step(p))
    level = float((mean_over_cells(C) * 1).mean())
    hw = 1.645 * float(np.hypot(se, sb))
    full = float(np.hypot(hw, stability * level))
    rng = np.random.default_rng(159)
    v = res.values
    B = [np.concatenate([v[i : i + 6] for i in rng.integers(0, len(v) - 5, 20)]) for _ in range(4000)]
    boot = float(1.645 * np.std([q[:n1].mean() - q[n1 : n1 + n2].mean() for q in B]))
    return dict(
        change=step(c),
        change_seawifs=step(b * p),
        step=step(D),
        half_width=full,
        half_width_blocks=boot,
        correlation=r,
        slope=b,
        scatter=sd,
        lag1=a,
        level=level,
        cells=int((W[6] > 0).sum()),
        yearly={
            int(k): [float(i), float(j)]
            for (k, i), j in zip(
                c.groupby(c.index.str[:4]).mean().items(), (b * p).groupby(p.index.str[:4]).mean()
            )
        },
    )


def first_fit():
    """The step of every record against SeaWiFS, with variants of area, slope and period, and a control on
    2009-2010.
    """
    t, P, N, F = records()
    R = {}

    E = F["CERES EBAF"]
    V = {
        "primary: EBAF, ocean 60S-60N": (E, -60, 60, {}),
        "EBAF, ocean 30S-30N": (E, -30, 30, {}),
        "EBAF, ocean 60-30S": (E, -60, -30, {}),
        "EBAF, ocean 30-60N": (E, 30, 60, {}),
        "Terra alone, ocean 60S-60N": (F["CERES Terra alone"], -60, 60, {}),
        "Terra alone, ocean 30S-30N": (F["CERES Terra alone"], -30, 30, {}),
        "MISR, ocean 60S-60N": (F["MISR"], -60, 60, {}),
        "MISR, ocean 30S-30N": (F["MISR"], -30, 30, {}),
        "EBAF on the cells of MISR, 60S-60N": (E, -60, 60, dict(extra=F["MISR"])),
        "EBAF, cells filled to 70 %": (E, -60, 60, dict(need=100)),
        "EBAF, symmetric slope": (E, -60, 60, dict(slope="symmetric")),
        "EBAF, steepest slope (SeaWiFS on record)": (E, -60, 60, dict(slope="SeaWiFS on record")),
        "EBAF, reference 2003-2005": (E, -60, 60, dict(ref=("2003-01", "2005-12"))),
        "EBAF, 2000-03..2002-06 against 2002-07..2004-12": (
            E,
            -60,
            60,
            dict(test=("2000-03", "2002-06"), ref=("2002-07", "2004-12")),
        ),
        "MISR, 2000-03..2002-06 against 2002-07..2004-12": (
            F["MISR"],
            -60,
            60,
            dict(test=("2000-03", "2002-06"), ref=("2002-07", "2004-12")),
        ),
    }
    for n, (C, lo, hi, k) in V.items():
        R[n] = compare(t, P, N, C, lo, hi, **k)
    q = records("2010-12")
    g = (q[2][:, 60:120] >= 130).mean((1, 2))
    k = g > 0.9 * np.median(g)
    n = "control: viewing time, CERES 2009-2010, 30S-30N"
    R[n] = compare(
        q[0][k], q[1][k], q[2][k], q[3]["CERES EBAF"][k], -30, 30, need=100, test=("2009-01", "2010-12")
    )
    R[n]["months_left_out"] = [str(m) for m in q[0][~k]]
    store("early_record/seawifs", R)


PASS = {
    1998: -10.6,
    1999: -10.0,
    2000: -11.0,
    2001: -9.8,
    2002: -6.3,
    2003: 0.0,
    2004: 8.2,
    2005: 18.2,
    2006: 30.8,
    2007: 47.0,
    2008: 67.2,
    # minutes after 12:08 local time, middle of the swath at the equator, 15 June, median of 14 orbits, from the
    # outlines of the level-2 files (CMR)
}


def pass_time():
    """CERES minus scaled PAR = constant + s (before 2002-05) + c x pass time; then SeaWiFS corrected with c
    against the eight models, 1998-2007.
    """

    t, P, N = read("seawifs_par")
    k = np.array(["1998-01" <= str(m) <= "2007-12" for m in t])
    t, P, N = t[k], P[k], N[k]
    ix = np.array([str(m) for m in t])
    mo = t.month.values
    yr = t.year.values + (mo - 0.5) / 12
    lat = np.arange(-89.5, 90)
    ok = (N >= 130) & np.isfinite(P)
    e = xr.open_dataset(CERES)
    T = [str(x)[:7] for x in e.time.values]
    Sol = e.solar_mon.values.astype(float)
    cl = np.stack([Sol[[u for u, x in enumerate(T) if int(x[5:]) == m]].mean(0) for m in range(1, 13)])
    U = np.full(P.shape, np.nan)
    for i, m in enumerate(ix):
        if m in T:
            q = T.index(m)
            U[i] = np.where(
                Sol[q] > 1,
                e.toa_sw_all_mon.values[q].astype(float) / np.where(Sol[q] > 1, Sol[q], 1) * cl[mo[i] - 1],
                0,
            )
    y0 = sorted(PASS)
    pm = np.interp(yr, [y + 0.455 for y in y0], [PASS[y] for y in y0])
    A = collections.defaultdict(list)
    R = {}
    for f in sorted((REDUCED / "amip_rsut_1deg").glob("*.nc")):
        d = xr.open_dataset(f)
        A[d.attrs["model"]].append(d.rsut.sel(month=list(ix)).values)

    def regression(X, y):  # least squares, errors widened by the lag-1 correlation of the residuals
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        v = y - X @ b
        a = max(0.0, float(np.corrcoef(v[1:], v[:-1])[0, 1]))
        return (
            b,
            1.66
            * np.sqrt(
                np.diag(np.linalg.inv(X.T @ X)) * (v**2).sum() / (len(y) - X.shape[1]) * (1 + a) / (1 - a)
            ),
            float(v.std()),
        )

    for n, lo, hi in (
        ("60S-60N", -60, 60),
        ("30S-30N", -30, 30),
        ("0-60N", 0, 60),
        ("60S-0", -60, 0),
        ("60-30S", -60, -30),
        ("30S-0", -30, 0),
        ("0-30N", 0, 30),
        ("30-60N", 30, 60),
    ):
        w = np.cos(np.deg2rad(lat))[:, None] * np.ones(360) * ((lat > lo) & (lat < hi))[:, None]
        W = np.stack([w * ok[mo == m].all(0) for m in range(1, 13)])[mo - 1]

        def mean_over_cells(X):
            return (np.where(W > 0, np.nan_to_num(X), 0) * W).sum((1, 2)) / W.sum((1, 2))

        ref = ix >= "2003-01"

        def departures_from_reference(x):
            return x - np.array([x[ref & (mo == m)].mean() for m in range(1, 13)])[mo - 1]

        p, c = departures_from_reference(mean_over_cells(P)), mean_over_cells(U)
        h = ix >= "2000-03"
        c = np.where(h, c, np.nan)
        c = c - np.array([c[ref & (mo == m)].mean() for m in range(1, 13)])[mo - 1]
        q = ref
        xd, yd = (z[q] - np.polyval(np.polyfit(yr[q], z[q], 1), yr[q]) for z in (p, c))
        g = float((xd * yd).sum() / (xd**2).sum())
        S = g * p
        D = (c - S)[h]
        step = (ix[h] < "2002-05").astype(float)
        X = np.c_[np.ones(h.sum()), step, pm[h] - pm[ref].mean()]
        b, se, sd = regression(X, D)
        b0, se0, _ = regression(X[:, :2], D)
        m = sum(
            sum(departures_from_reference(mean_over_cells(v)) for v in u) / len(u) for u in A.values()
        ) / len(A)
        early = ix <= "2002-12"

        def fall(z):
            return float(z[ref].mean() - z[early].mean())

        Sc = S + b[2] * (pm - pm[ref].mean())

        def regression_with_step(z):
            return regression(np.c_[np.ones(len(z)), (ix < "2002-05").astype(float)], z)

        J, Jc = (best_jump(z, np.random.default_rng(167)) for z in (S - m, Sc - m))
        eb = float(abs(pm[ref].mean() - pm[early].mean()) * se[2])
        R[n] = dict(
            factor=g,
            ceres_error_before_2002_05=[float(b[1]), float(se[1])],
            effect_of_one_hour=[float(60 * b[2]), float(60 * se[2])],
            without_pass_time=[float(b0[1]), float(se0[1])],
            fall_seawifs=fall(S),
            fall_seawifs_corrected=[fall(Sc), eb],
            fall_models=fall(m),
            ceres_fall=float(c[ref].mean() - c[h & early].mean()),
            seawifs_same_months=[
                float(S[ref].mean() - S[h & early].mean()),
                float(Sc[ref].mean() - Sc[h & early].mean()),
            ],
            corrected_minus_models_before=[
                float(-regression_with_step(Sc - m)[0][1]),
                float(np.hypot(regression_with_step(Sc - m)[1][1], eb)),
            ],
            jump_raw=dict(
                size=J["size"],
                first_month_after=str(ix[J["index"]]),
                p_no_change=J["p_no_change"],
                p_slide=J["p_slide"],
            ),
            jump_corrected=dict(
                size=Jc["size"],
                first_month_after=str(ix[Jc["index"]]),
                p_no_change=Jc["p_no_change"],
                p_slide=Jc["p_slide"],
                range=[str(ix[min(i, len(ix) - 1)]) for i in Jc["date_range"]],
            ),
            yearly_difference={
                int(y): float((c - S)[h][np.floor(yr[h]) == y].mean()) for y in range(2000, 2008)
            },
        )
        if n == "60S-60N":  # what the other stages and the figures use
            per = {
                a: sum(departures_from_reference(mean_over_cells(v)) for v in u) / len(u)
                for a, u in A.items()
            }
            r4 = (ix >= "2003-01") & (ix <= "2006-12")
            D8 = Sc - m
            v5 = D8[ref] - D8[ref].mean()
            a5 = max(0.0, float(np.corrcoef(v5[1:], v5[:-1])[0, 1]))
            W5 = {}
            for lab, a_, b_ in (
                ("1998-2000", "1998-01", "2000-12"),
                ("2001-2002", "2001-01", "2002-12"),
                ("1998-2002", "1998-01", "2002-12"),
            ):
                j = (ix >= a_) & (ix <= b_)
                z8 = np.array([(Sc - q8)[j].mean() - (Sc - q8)[r4].mean() for q8 in per.values()])
                hs = 1.645 * v5.std() * np.sqrt((1 + a5) / (1 - a5)) * np.sqrt(1 / j.sum() + 1 / 48)
                hm = float(stats.t.ppf(0.95, len(z8) - 1) * z8.std(ddof=1) / np.sqrt(len(z8)))
                hp = abs(pm[j].mean() - pm[r4].mean()) * se[2]
                W5[lab] = dict(
                    seawifs_minus_models=float(z8.mean()),
                    half_width=float(np.sqrt(hs**2 + hm**2 + hp**2 + 0.12**2)),
                    smallest=float(z8.min()),
                    largest=float(z8.max()),
                )
            cm = h & early
            same = float(Sc[cm].mean() - Sc[ref].mean())
            hw = float(
                np.sqrt(
                    (1.645 * sd * np.sqrt(1 / cm.sum() + 1 / ref.sum())) ** 2
                    + (abs(pm[cm].mean() - pm[ref].mean()) * se[2]) ** 2
                    + 0.12**2
                )
            )
            R["series_60S_60N"] = dict(
                month=list(ix),
                seawifs_corrected=[float(v) for v in Sc],
                models=[float(v) for v in m],
                windows_against_2003_2006=W5,
                same_months_as_ceres=dict(
                    ceres=float(c[cm].mean() - c[ref].mean()),
                    seawifs=float(S[cm].mean() - S[ref].mean()),
                    seawifs_corrected=same,
                    half_width=hw,
                ),
                five_years=dict(
                    seawifs=-fall(S),
                    seawifs_corrected=-fall(Sc),
                    half_width=float(np.sqrt((1.645 * sd * np.sqrt(2 / 60)) ** 2 + eb**2 + 0.12**2)),
                ),
            )
    store("early_record/seawifs_pass_time", R)


STAGES = {"first_fit": first_fit, "pass_time": pass_time}

if __name__ == "__main__":
    for stage in sys.argv[1:] or STAGES:
        STAGES[stage]()
