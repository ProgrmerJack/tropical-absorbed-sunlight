"""Monthly series: departures from calendar means, yearly means, shifts by whole years."""

import numpy as np
import pandas as pd

BASE = ("2003-01", "2018-12")  # the period from which every change is measured
TO_2017 = ("2003-01", "2017-12")  # the same without 2018, for comparisons by month around 2018 to 2020
TEACHING = ("1870-01", "2014-12")  # the period from which the relation between ocean and sunlight is learned


def month_number(month):
    """Months since year 0 of a month such as "2019-01"."""
    return int(month[:4]) * 12 + int(month[5:]) - 1


def decimal_year(months):
    """Middle of every month as a decimal year."""
    return np.array([int(month[:4]) + (int(month[5:]) - 0.5) / 12 for month in months])


def shifted(month, years):
    """The same calendar month YEARS later."""
    return f"{int(month[:4]) + years}{month[4:]}"


def calendar_means(series, period=BASE):
    """Mean of every calendar month ("01" to "12") within PERIOD."""
    within = series[period[0] : period[1]]
    return within.groupby(within.index.str[5:]).mean()


def departures(series, period=BASE):
    """Departures of a monthly series from its own calendar means of PERIOD."""
    usual = calendar_means(series, period).reindex(series.index.str[5:]).values
    return pd.Series(series.values - usual, series.index)


def departures_of_fields(fields, months, period=BASE):
    """The same for arrays whose first axis is the month."""
    months = np.asarray(months)
    calendar = np.array([int(month[5:]) - 1 for month in months])
    within = (months >= period[0]) & (months <= period[1])
    usual = np.stack([fields[within & (calendar == k)].mean(0) for k in range(12)])
    return fields - usual[calendar]


def yearly(series):
    """Means of calendar years, indexed by the year as text."""
    return series.groupby(series.index.str[:4]).mean()


def twelve_month_means(series):
    """Running means over twelve months."""
    return series.rolling(12).mean().dropna()


def mean_of(series, period):
    """Mean of the months of PERIOD."""
    return float(series[period[0] : period[1]].mean())


def decades_from_base(period):
    """Distance, in decades, of the middle of PERIOD from the middle of 2003-2018 (the start of 2011)."""
    first, last = period
    middle = (int(first[:4]) + int(last[:4])) / 2 + (int(first[5:]) + int(last[5:]) - 1) / 24
    return (middle - 2011) / 10
