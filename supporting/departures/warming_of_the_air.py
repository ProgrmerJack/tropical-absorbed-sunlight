"""Was the tropical air of September 2019 to May 2020 cooler than models with the observed ocean have it?

Cooler air over the same sea is a weaker lid on low clouds. Temperature at 700 hPa, 30 S-30 N, in three reanalyses less the
mean of five models (Supplementary Note 2).

Reads   data/extract/{jra3q_tlev,m2_tlev,amip_ta_zonal}, data/raw/era5_state_gdex
Writes  results/supporting/departures/warming_of_the_air.json
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sunlight.months import TO_2017
from sunlight.paths import store
from sunlight.statistics import window_excess
from sunlight.temperature import temperature_700hpa

PEAK = {"2019-09 to 2020-05": ("2019-09", "2020-05")}


def main():
    observed, modelled = temperature_700hpa()
    runs = {}
    for name, series in modelled.items():
        runs.setdefault(name.split()[0], []).append(series)
    models = pd.DataFrame({model: sum(series) / len(series) for model, series in runs.items()}).mean(axis=1)
    result = {"runs": {model: len(series) for model, series in runs.items()}}
    for name, series in observed.items():
        difference = (series - models).dropna()
        result[f"{name} minus models, K"] = {
            label: list(window_excess(difference, PEAK, TO_2017, line=line)["2019-09 to 2020-05"][:2])
            for label, line in (("line", True), ("no_line", False))
        }
    store("departures/warming_of_the_air", result)


if __name__ == "__main__":
    main()
