"""The globe: does what is left since 2019 stand beside the ocean's contribution, or does it grow with it?

Yearly absorbed sunlight less the contribution of the emissions is set against the ocean's contribution, 2003-2025. For the
tropics script analysis/03_tropics.py does the same (Supplementary Note 10).

Reads   results/ocean_and_budget/months.csv
Writes  results/supporting/relation/strength_of_the_globe.json
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sunlight.budget import budget_months
from sunlight.months import decimal_year, yearly
from sunlight.paths import store
from sunlight.statistics import correlation, describe_years

STUDENT = 2.015  # 90 % for seven years less two free numbers
DRIFT = 0.28  # W m-2 by which the camera beside CERES on NOAA-20 puts it too low from 2023 on
LINE = 0.32  # contribution of the emissions as a straight line, W m-2 per decade


def strength(ocean, planet):
    """Yearly values; the slopes of 2003-2018 and of 2019-2025 through the origin, and the line within
    2019-2025.
    """
    since = np.array(ocean.index >= "2019")
    x, y = ocean.values, planet.values
    descriptions = {
        "one slope": [x],
        "one slope and a surplus since 2019": [x, since.astype(float)],
        "another slope since 2019": [x * ~since, x * since],
        "another slope and a surplus since 2019": [x * ~since, x * since, since.astype(float)],
    }
    errors = {name: describe_years(columns, y) for name, columns in descriptions.items()}
    late_x, late_y = x[since], y[since]
    line = np.polyfit(late_x, late_y, 1)
    residual = late_y - np.polyval(line, late_x)
    spread = ((late_x - late_x.mean()) ** 2).sum()
    half_width = STUDENT * float(np.sqrt(residual @ residual / (len(late_x) - 2) / spread))
    before, after = errors["another slope since 2019"][1]
    return {
        "slope_2003_2018": float(before),
        "slope_2019_2025": float(after),
        "line_within_2019_2025": {"slope": [float(line[0]), half_width], "constant": float(line[1])},
        "surplus_with_one_slope": float(errors["one slope and a surplus since 2019"][1][1]),
        "error_of_left_out_years": {name: error for name, (error, _) in errors.items()},
        "correlation_of_remainder_and_ocean_2019_2025": correlation(late_x, late_y - late_x),
    }


def main():
    table = budget_months()["2003-01":"2025-12"]
    line = pd.Series(LINE * (decimal_year(table.index) - 2011) / 10, table.index)
    drift = DRIFT * (table.index >= "2023-01")
    ocean = yearly(table.ocean)
    versions = {
        "main version": table.satellites - table.emissions,
        "without 0.28 of the newest instrument": table.satellites - table.emissions - drift,
        "emissions as a line": table.satellites - line,
    }
    store(
        "relation/strength_of_the_globe",
        {name: strength(ocean, yearly(planet)) for name, planet in versions.items()},
    )


if __name__ == "__main__":
    main()
