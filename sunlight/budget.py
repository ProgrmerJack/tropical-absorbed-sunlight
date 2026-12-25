"""Stored monthly tables of the main analyses."""

import pandas as pd

from .paths import RESULTS


def budget_months():
    """Budget of the globe by month (script 02): satellites, ocean, emissions, rest."""
    return pd.read_csv(RESULTS / "ocean_and_budget" / "months.csv", index_col=0)


def tropics_months():
    """Budget of the tropics and of the rest of the Earth by month (script 03)."""
    return pd.read_csv(RESULTS / "tropics" / "months.csv", index_col=0)
