"""The part of absorbed sunlight that comes with changed emissions."""

import io
import zipfile

import numpy as np
import pandas as pd

from .months import decimal_year, departures
from .paths import RAW

RISE = 0.32  # W m-2 per decade in 2003-2018, from pairs of runs with changing and with fixed emissions
HALF_WIDTH = 0.20  # W m-2 per decade, twice the difference between our estimates


def assessed_forcing(name):
    """Assessed effective radiative forcing by year (Indicators of Global Climate Change 2025)."""
    archive = zipfile.ZipFile(RAW / "igcc2025" / "data-IGCC-2025a.zip")
    member = next(entry for entry in archive.namelist() if entry.endswith("ERF_best_aggregates.csv"))
    table = pd.read_csv(io.BytesIO(archive.read(member)), index_col=0)
    return pd.Series(table[name].values, np.floor(table.index.astype(float)).astype(int))


def _by_month(yearly_values, months):
    return pd.Series(np.interp(decimal_year(months), yearly_values.index + 0.5, yearly_values.values), months)


def scale_of_assessed_forcing():
    """Factor that gives the assessed forcing by aerosol the rise of the pairs of runs in 2003-2018."""
    aerosol = assessed_forcing("aerosol").loc[2003:2018]
    return RISE / 10 / np.polyfit(np.arange(2003, 2019), aerosol - aerosol.mean(), 1)[0]


def emissions_part(months, calendar=True):
    """Part of the changed emissions by month: the rise of the pairs of runs, with the time course of the
    assessed forcing.  CALENDAR takes the calendar means of 2003-2018 off, as from every other series.
    """
    aerosol = assessed_forcing("aerosol").loc[1999:2025]
    aerosol = aerosol - aerosol.loc[2003:2018].mean()
    part = _by_month(aerosol * scale_of_assessed_forcing(), months)
    return departures(part) if calendar else part


def volcanic_forcing(months):
    """Assessed forcing by volcanoes by month, relative to 2003-2018."""
    volcanoes = assessed_forcing("volcanic").loc[1999:2025]
    return _by_month(volcanoes - volcanoes.loc[2003:2018].mean(), months)
