"""The planet against a model that knows the ocean, with the strength of the model fitted to 2003-2018."""

import numpy as np
import pandas as pd

from .months import BASE, departures
from .statistics import Z90, common_swings, window_excess, without_line

MONTHS_TO_AN_INDEPENDENT_VALUE = 18  # of twelve-month means


def share_without_weather(runs, period=BASE):
    """Share of the variance of the mean of a model's runs that is no weather, and its relative error (one
    sd).  Weather that is left in the mean of a few runs lowers its correlation with anything by the root of
    this share, and the slope of anything on it by the share itself. Estimated from the scatter between the
    runs, twelve-month means without their line.
    """
    means = pd.DataFrame(runs)[period[0] : period[1]].rolling(12).mean().dropna().values.T
    swings = np.array([without_line(run) for run in means])
    n = len(swings)
    if n < 2:
        return float("nan"), float("nan")
    ensemble = swings.mean(0)
    weather = float(((swings - ensemble) ** 2).mean() / (n - 1) / (ensemble**2).mean())
    share = max(1 - weather, 0.25)
    return share, weather * float(np.sqrt(2 * MONTHS_TO_AN_INDEPENDENT_VALUE / 192 / (n - 1))) / share


def beyond_model(planet, model, windows, strength=None, line=True, no_weather=(1.0, 0.0), base=BASE):
    """Planet minus strength times model above its calendar means (and its line) of the base period.

    The STRENGTH is fitted to the common swings of the base period when it is not given, and divided by the
    share of the model's variance that is no weather. The half-width holds the noise of the months, the line
    carried on, and the error of the strength. Returns {window: (value, half-width)}, the strength and its
    half-width.
    """
    error = 0.0
    if strength is None:
        slope = common_swings(model, planet, base)["slope"]
        both = (
            pd.concat([model[base[0] : base[1]], planet[base[0] : base[1]]], axis=1)
            .rolling(12)
            .mean()
            .dropna()
        )
        x, y = (without_line(both.iloc[:, column]) for column in (0, 1))
        residual = y - slope * x
        independent = (len(x) + 11) / MONTHS_TO_AN_INDEPENDENT_VALUE
        spread = (residual @ residual) / len(residual) / (x @ x / len(x)) / max(independent - 2, 1)
        strength = slope / no_weather[0]
        error = float(np.hypot(Z90 * float(np.sqrt(spread) / no_weather[0]), Z90 * strength * no_weather[1]))
    last = min(model.dropna().index[-1], planet.index[-1])
    reached = {name: period for name, period in windows.items() if period[1] <= last}
    rest = window_excess((planet - strength * model).dropna(), reached, base=base, line=line)
    own = window_excess(model.dropna(), reached, base=base, line=line)
    values = {name: [rest[name][0], float(np.hypot(rest[name][1], error * own[name][0]))] for name in reached}
    return values, strength, error


def beyond_strength_on_ocean(planet, ocean, windows):
    """`beyond_model` with the line and without, for series that are put on the calendar means of 2003-2018
    first.
    """
    result = {}
    for name, line in (("line", True), ("no_line", False)):
        values, strength, error = beyond_model(departures(planet), departures(ocean), windows, line=line)
        result[name] = {window: [float(v) for v in value] for window, value in values.items()}
        result.setdefault("strength", [float(strength), float(error)])
    return result
