"""The dark years 2018 to 2021 against models with a prescribed ocean surface and against coupled models.

Reflected sunlight above the line through 2003-2017 (Supplementary Note 30).

Reads   data/extract/{cmip7_toa,c3s_toa}, CERES EBAF
Writes  results/supporting/departures/second_departure.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import collections

import numpy as np
import pandas as pd
import xarray as xr

from sunlight.forecasts import (
    CENTRE,
    WITH_VARYING_SUN,
    forecast_months,
    satellite_months,
    systems,
)
from sunlight.months import TO_2017, decimal_year, departures
from sunlight.paths import NEW_MODELS, store
from sunlight.statistics import window_excess


def main():
    """Satellites minus models, reflected light, above the line through 2003-2017: the eight models whose
    ocean surface is prescribed, the coupled forecast systems (second month; each with the sun it was run
    with), and MRI-ESM2-0 tied to the observed ocean.
    """

    W = {
        "peak, 2019-09..2020-05": ("2019-09", "2020-05"),
        "after it, 2020-06..2021-12": ("2020-06", "2021-12"),
        "all, 2018-09..2021-12": ("2018-09", "2021-12"),
    }

    def reflected_light(path):
        data = xr.open_dataset(path)
        return -pd.Series(data.rsut_global.values, data.month.values.astype(str))

    def departures_to_2017(series):
        return departures(series, TO_2017)

    def line_to_2017(d):
        b = d["2003-01":"2017-12"]
        return np.polyfit(decimal_year(b.index), b.values, 1)

    def above_line(d, slope=None):
        d = d.dropna()
        return dict(
            slope_2003_2017=float(10 * line_to_2017(d)[0]) if slope is None else slope,
            **{k: list(v) for k, v in window_excess(d, W, base=TO_2017).items()},
        )

    C = departures_to_2017(satellite_months((-90, 90), sun=False))
    CS = departures_to_2017(satellite_months((-90, 90)))
    P = {m: departures_to_2017(forecast_months(m, 2, (-90, 90))) for m in systems()}
    F = {m: (CS if m in WITH_VARYING_SUN else C) - p for m, p in P.items()}
    A = collections.defaultdict(list)
    w = pd.Series({m: 1 / sum(CENTRE.get(k, k) == CENTRE.get(m, m) for k in F) for m in F})
    for q in ("amip", "ceresmip-amip"):
        for f in sorted((NEW_MODELS / q).glob("*__rsut.nc")):
            A[f.stem.split("__")[0]].append(departures_to_2017(reflected_light(f)))
    A = {m: C - sum(v) / len(v) for m, v in A.items()}
    Z = [
        departures_to_2017(
            pd.concat(
                [
                    reflected_light(sorted((NEW_MODELS / q).glob(f"*__r{k}i*__rsut.nc"))[0])
                    for q in ("assim-to-2019", "assim-from-2020")
                ]
            ).sort_index()
        )
        for k in range(1, 11)
    ]

    def mean_above_lines(by_model):
        """Weighted mean of the models that have a value in the month, each above its own line."""
        above = {}
        for model, series in by_model.items():
            series = series.dropna()
            above[model] = series - np.polyval(line_to_2017(series), decimal_year(series.index))
        table = pd.DataFrame(above)
        return (table * w).sum(axis=1, min_count=1) / table.notna().mul(w).sum(axis=1)

    R = {
        "prescribed surface, mean of 8": above_line(pd.DataFrame(A).mean(axis=1)),
        "coupled forecasts, mean": above_line(
            mean_above_lines(F), sum(w[m] * 10 * line_to_2017(v.dropna())[0] for m, v in F.items()) / w.sum()
        ),  # each model against its own line first: JMA has no forecasts for 2021
        "MRI-ESM2-0, coupled, ocean tied, 10 runs": above_line(C - sum(Z) / len(Z)),
    }
    R["single models"] = {
        **{m: above_line(v) for m, v in A.items()},
        **{m: above_line(v) for m, v in F.items()},
    }
    R["coupled forecasts, all as if their sun were constant"] = above_line(
        mean_above_lines({m: C - p for m, p in P.items()}), 0.0
    )
    R["coupled forecasts, all as if their sun followed the real one"] = above_line(
        mean_above_lines({m: CS - p for m, p in P.items()}), 0.0
    )
    B = pd.DataFrame(A).mean(axis=1)
    R["prescribed surface, line through 2000-2017"] = {
        k: list(v) for k, v in window_excess(B, W, base=("2000-03", "2017-12")).items()
    }
    R["prescribed surface, against the mean of 2003-2017"] = {
        k: list(v) for k, v in window_excess(B, W, line=False, base=TO_2017).items()
    }
    store("departures/second_departure", R)


if __name__ == "__main__":
    main()
