"""How well does a model that is given only the ocean reproduce the sunlight of the world from which this ocean comes?

Four atmosphere models were run over the ocean surface of thirty years of their own coupled control run (CMIP6 experiment
piSST). Nothing is missing in this world, no instrument errs, and no emission changes: what differs is the method
(Supplementary Note 3). Repeated amip runs of the same models give the weather alone.

Reads   data/extract/own_ocean/*.nc (download/own_ocean.py)
Writes  results/supporting/departures/ocean_of_the_own_world.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import xarray as xr

from sunlight.paths import REDUCED, store

SRC = REDUCED / "own_ocean"
MODELS = ("CESM2", "CNRM-CM6-1", "HadGEM3-GC31-LL", "IPSL-CM6A-LR")


def coupled_against_ocean_only():
    """Minus reflected sunlight, coupled minus ocean-only, calendar means of the 30 years taken out."""

    R = {}
    N9, Y1, T16 = [], [], []

    def spread(v):
        return float(np.std(v, ddof=1))

    def detrended(v):
        return v - np.polyval(np.polyfit(np.arange(len(v)), v, 1), np.arange(len(v)))

    for m in MODELS:
        f = SRC / f"{m}.nc"
        if not f.exists():
            continue
        d = xr.open_dataset(f)

        def monthly_departures(name):
            values = -d[name].values.astype(float)
            return values - values.reshape(30, 12).mean(0)[np.arange(360) % 12]

        C, A = monthly_departures("coupled"), monthly_departures("ocean_only")
        D = C - A

        def nine_months(x):
            return np.convolve(x, np.ones(9) / 9, "valid")

        def twelve_months(x):
            return np.convolve(x, np.ones(12) / 12, "valid")

        c12, a12 = detrended(twelve_months(C)), detrended(twelve_months(A))
        y = D.reshape(30, 12).mean(1)
        n9 = nine_months(D)
        line = [
            n9[i]
            - np.interp(i + 4, np.arange(360), np.polyval(np.polyfit(np.arange(360), D, 1), np.arange(360)))
            for i in range(len(n9))
        ]
        t = [120 * np.polyfit(np.arange(192), D[i : i + 192], 1)[0] for i in range(0, 169, 12)]
        fa = SRC / f"{m}_amip.nc"
        W = None
        if fa.exists():
            # a run that follows another sequence of years than its sisters is left out and named
            q = xr.open_dataset(fa)
            X = q.reflected.values
            X = -(X - X.reshape(len(X), 36, 12).mean(1)[:, np.arange(432) % 12])
            own = np.array([nine_months(X[i] - np.delete(X, i, 0).mean(0)).std() for i in range(len(X))])
            keep = own < 2.5 * np.median(own)
            odd = q.member.values[~keep].tolist()
            X = X[keep]
            S9 = [np.abs(nine_months(X[i] - np.delete(X, i, 0).mean(0))) for i in range(len(X))]
            P = [X[i] - X[j] for i in range(len(X)) for j in range(i)]
            P = [v[:360] - v[:360].reshape(30, 12).mean(0)[np.arange(360) % 12] for v in P]
            p9 = [nine_months(v) for v in P]
            W = dict(
                members=len(X),
                left_out=odd,
                one_run_against_the_others=dict(
                    years=36 * len(X),
                    sd_9_months=float(np.sqrt(np.mean([(v**2).mean() for v in S9]))),
                    largest_9_months=float(max(v.max() for v in S9)),
                ),
                pairs=len(P),
                sd_month=float(np.sqrt(np.mean([v.var() for v in P]))),
                sd_9_months=float(np.sqrt(np.mean([v.var() for v in p9]))),
                sd_year=float(np.sqrt(np.mean([v.reshape(30, 12).mean(1).var() for v in P]))),
                largest_9_months=[
                    float(np.percentile([np.abs(v).max() for v in p9], z)) for z in (50, 90, 100)
                ],
                sd_trend_16_years=float(
                    np.sqrt(
                        np.mean(
                            [
                                [
                                    (120 * np.polyfit(np.arange(192), v[i : i + 192], 1)[0]) ** 2
                                    for i in range(0, 169, 24)
                                ]
                                for v in P
                            ]
                        )
                    )
                ),
            )
        k = int(np.argmax(np.abs(n9)))
        R[m] = dict(
            control_first_year=int(d.attrs["control_first_year"]),
            correlation_12_months=float(np.corrcoef(c12, a12)[0, 1]),
            slope_coupled_on_ocean_only=float(c12 @ a12 / (a12 @ a12)),
            sd_12_months_coupled=spread(c12),
            sd_12_months_ocean_only=spread(a12),
            sd_difference_9_months=spread(n9),
            largest_9_months=float(n9[k]),
            largest_9_months_above_line=float(np.max(np.abs(line))),
            sd_difference_year=spread(y),
            largest_year=float(y[np.argmax(np.abs(y))]),
            sd_difference_month=spread(D),
            two_runs_with_one_ocean=W,
            trends_16_years=[float(v) for v in t],
            sd_trend_16_years=spread(t),
            months_above=[int(k), int(k) + 8],
        )
        N9 += list(n9[::9])
        Y1 += list(y)
        T16 += t
        q = R[m]
    if not R:
        return
    big = max(abs(v["largest_9_months"]) for v in R.values())
    R["all"] = dict(
        models=len(R),
        years=30 * len(R),
        largest_9_months=big,
        sd_9_months=spread(N9),
        sd_year=spread(Y1),
        largest_year=float(max(np.abs(Y1))),
        sd_trend_16_years=float(np.sqrt(np.mean(np.square(T16)))),
    )
    V = [v["two_runs_with_one_ocean"] for v in R.values() if v.get("two_runs_with_one_ocean")]
    R["all"].update(
        ratio_to_weather_9_months={
            m: v["sd_difference_9_months"] / v["two_runs_with_one_ocean"]["sd_9_months"]
            for m, v in R.items()
            if m != "all" and v.get("two_runs_with_one_ocean")
        },
        single_run_years=sum(v["one_run_against_the_others"]["years"] for v in V),
        single_run_largest_9_months=max(v["one_run_against_the_others"]["largest_9_months"] for v in V),
    ) if V else None
    q = R["all"]
    store("departures/ocean_of_the_own_world", R)


if __name__ == "__main__":
    coupled_against_ocean_only()
