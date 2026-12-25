"""44 models of the generation before (CMIP6), given the observed ocean, against the satellites of 2003-2014; the new ones over the same years.

Reads   results/series/cmip6_amip_2000_2014.json (one run of each model; download/older_models.py), data/extract/cmip7_toa, CERES EBAF
Writes  results/supporting/models_and_satellites/older_generation.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import collections
import json

import numpy as np
import pandas as pd
import xarray as xr

from sunlight.paths import CERES, NEW_MODELS, SERIES, store
from sunlight.statistics import trend
from sunlight.yearly import annual


def detrended_r(a, b):
    """Correlation of two yearly series without their trends."""
    x = a.index.values.astype(float)

    def detrended(s):
        return s.values - np.polyval(np.polyfit(x, s.values, 1), x)

    return float(np.corrcoef(detrended(a), detrended(b))[0, 1])


def main(y0=2003, y1=2014):
    """The models of the generation before, given the observed ocean, against the satellites; the eight new
    ones over the same years.
    """
    have = json.loads((SERIES / "cmip6_amip_2000_2014.json").read_text())
    ix = [f"{y}-{m:02d}" for y in range(2000, 2015) for m in range(1, 13)]
    Y = pd.DataFrame({m: annual(-pd.Series(x["reflected"], ix), y0, y1) for m, x in have.items()})
    e = xr.open_dataset(CERES)
    wt = np.cos(np.deg2rad(e.lat.values))
    g = annual(
        -pd.Series(
            (e.toa_sw_all_mon.mean("lon").values.astype(float) * wt).sum(1) / wt.sum(),
            [str(i)[:7] for i in e.time.values],
        ),
        y0,
        y1,
    )
    N = collections.defaultdict(list)
    for q in ("amip", "ceresmip-amip"):
        for h in sorted((NEW_MODELS / q).glob("*__rsut.nc")):
            d = xr.open_dataset(h)
            N[h.stem.split("__")[0]].append(
                annual(-pd.Series(d.rsut_global.values, d.month.values.astype(str)), y0, y1)
            )
    new = pd.DataFrame({m: sum(v) / len(v) for m, v in N.items()})
    cen = pd.Series({m: x["centre"] for m, x in have.items()})
    byc = pd.DataFrame({c: Y[[m for m in Y if cen[m] == c]].mean(axis=1) for c in sorted(set(cen))})
    R = dict(years=[y0, y1], satellites=trend(g))
    for n, T in (("older models", Y), ("older models, one vote per centre", byc), ("new models", new)):
        a = T.mean(axis=1)
        s = np.array([trend(T[m])[0] for m in T])
        d = trend(g - a)
        R[n] = dict(
            models=T.shape[1],
            trend=trend(a),
            difference=d,
            correlation=float(np.corrcoef(a, g)[0, 1]),
            correlation_detrended=detrended_r(a, g),
            trends_from_to=[float(s.min()), float(s.max())],
            share_below=float((s < trend(g)[0]).mean()),
            yearly_difference={int(k): float(v) for k, v in ((g - g.mean()) - (a - a.mean())).items()},
        )
    store("models_and_satellites/older_generation", R)


if __name__ == "__main__":
    main()
