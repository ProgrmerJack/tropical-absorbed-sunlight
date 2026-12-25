"""Trends, common swings of two series, and the excess of a window over a base period with its half-width."""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from .months import BASE, TO_2017, departures, month_number, twelve_month_means, yearly

Z90 = 1.645  # standard deviations to either side of the mean that hold 90 % of a normal distribution


def correlation(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def without_line(values):
    """Values minus their least-squares straight line."""
    values = np.asarray(values, float)
    steps = np.arange(len(values))
    return values - np.polyval(np.polyfit(steps, values, 1), steps)


def twelve_month_swings(series, period=BASE):
    """Twelve-month means of a monthly series within PERIOD, straight line taken out."""
    return without_line(twelve_month_means(series[period[0] : period[1]]).values)


def three_month_swings(series, period=TO_2017):
    """Running means over three months of a monthly series within PERIOD, straight line taken out."""
    return without_line(series[period[0] : period[1]].rolling(3, center=True).mean().dropna().values)


def slope_per_decade(yearly_values):
    """Least-squares slope of yearly values, per ten years."""
    values = np.asarray(yearly_values, float)
    return float(np.polyfit(np.arange(len(values)), values, 1)[0] * 10)


def trend(yearly_series):
    """Slope per decade of yearly values and its 90 % half-width.

    The half-width counts the correlation of the residuals from one year to the next when it is positive. The
    index holds the years.
    """
    years = np.asarray(yearly_series.index).astype(float)
    values = np.asarray(yearly_series.values, float)
    n = len(years)
    line = np.polyfit(years, values, 1)
    residual = values - np.polyval(line, years)
    lag = max(0.0, np.corrcoef(residual[1:], residual[:-1])[0, 1])
    variance = (residual**2).sum() / (n - 2) / ((years - years.mean()) ** 2).sum() * (1 + lag) / (1 - lag)
    return float(line[0] * 10), float(10 * stats.t.ppf(0.95, n - 2) * np.sqrt(variance))


def common_swings(x, y, period=("2003-01", "2018-12")):
    """How far two monthly series swing together: twelve-month means within PERIOD, straight lines taken out.

    Returns the correlation, the slope of y on x, both standard deviations, and both trends per decade.
    """
    both = pd.concat([x[period[0] : period[1]], y[period[0] : period[1]]], axis=1, join="inner").dropna()
    means = both.rolling(12).mean().dropna().values.T
    swings = [without_line(values) for values in means]
    steps = np.arange(means.shape[1])
    return {
        "correlation": correlation(*swings),
        "slope": float(swings[0] @ swings[1] / (swings[0] @ swings[0])),
        "sd": [float(values.std()) for values in swings],
        "trend": [float(120 * np.polyfit(steps, values, 1)[0]) for values in means],
    }


def window_excess(series, windows, base=BASE, line=True, z=Z90):
    """Mean of a monthly series in every window above its calendar means, and with LINE above the straight
    line, of BASE.  The half-width treats the months of the base period as lag-1 plus white noise, fitted by
    restricted likelihood, and carries this noise through the calendar means, the line drawn beyond the base
    period, and the mean of the window. Missing months are allowed. Returns {window: (value, half-width,
    number of months)}.
    """
    with threadpool_limits(1):  # many threads make these small matrices far slower
        return _window_excess(series.dropna(), windows, base, line, z)


def _window_excess(series, windows, base, line, z):
    time = np.array([month_number(month) for month in series.index])
    values = series.values.astype(float)
    in_base = (time >= month_number(base[0])) & (time <= month_number(base[1]))
    calendar = (time % 12)[:, None] == np.arange(12)

    # Matrix that turns the values into departures from the calendar means (and the line) of the base period.
    usual = calendar @ (calendar[in_base] / calendar[in_base].sum(0)).T
    remove = np.eye(len(time))
    remove[:, in_base] -= usual
    if line:
        design = np.c_[np.ones(len(time)), time - time[in_base].mean()]
        detrend = np.eye(len(time))
        detrend[:, in_base] -= design @ np.linalg.pinv(design[in_base])
        remove = detrend @ remove

    # Restricted likelihood: the noise is fitted to what the calendar means (and the line) cannot describe.
    fixed = calendar[in_base].astype(float)
    if line:
        fixed = np.c_[fixed, (time[in_base] - time[in_base].mean()) / 100.0]
    free = np.linalg.qr(fixed, mode="complete")[0][:, fixed.shape[1] :]
    contrasts = free.T @ values[in_base]
    lags = np.abs(np.subtract.outer(time, time))
    lags_in_base = lags[np.ix_(in_base, in_base)]

    def noise_shape(parameters, lag):
        share = 1 / (1 + np.exp(-parameters[0]))
        memory = 0.995 / (1 + np.exp(-parameters[1]))
        shape = share * memory**lag
        shape[np.diag_indices(len(lag))] = 1.0
        return shape

    def whitened(parameters):
        covariance = free.T @ noise_shape(parameters, lags_in_base) @ free + 1e-10 * np.eye(len(contrasts))
        root = np.linalg.cholesky(covariance)
        return root, np.linalg.solve(root, contrasts)

    def cost(parameters):
        root, white = whitened(parameters)
        return 0.5 * len(contrasts) * np.log(white @ white / len(contrasts)) + np.log(np.diag(root)).sum()

    starts = ((0.0, 0.0), (1.0, 2.0), (-1.0, 3.0))
    best = min((minimize(cost, start, method="Nelder-Mead") for start in starts), key=lambda fit: fit.fun).x
    _, white = whitened(best)
    covariance = (white @ white / len(contrasts)) * noise_shape(best, lags)

    result = {}
    for name, (first, last) in windows.items():
        inside = (time >= month_number(first)) & (time <= month_number(last))
        weights = remove[inside].mean(0)
        half_width = z * np.sqrt(weights @ covariance @ weights)
        result[name] = (float(weights @ values), float(half_width), int(inside.sum()))
    return result


def excess(series, windows, base=BASE):
    """`window_excess` with the line of the base period taken off and without: {"line": ..., "no_line": ...}."""
    return {
        name: {
            window: list(value[:2]) for window, value in window_excess(series, windows, base, line).items()
        }
        for name, line in (("line", True), ("no_line", False))
    }


def describe_years(columns, values):
    """Least-squares description of yearly VALUES by the COLUMNS.

    Returns the mean squared error when every year is described by a fit on the other years,
    and the fitted factors.
    """
    design = np.stack(columns, axis=1)
    hat = design @ np.linalg.pinv(design)
    residual = (values - hat @ values) / (1 - np.diag(hat))
    return float((residual**2).mean()), np.linalg.lstsq(design, values, rcond=None)[0]


def years_above_line(series, base=BASE):
    """Yearly means of a monthly series above its calendar means and its straight line of the base period."""
    series = departures(series, base)
    time = np.arange(len(series), dtype=float)
    in_base = (series.index >= base[0]) & (series.index <= base[1])
    line = np.polyfit(time[in_base], series.values[in_base], 1)
    return yearly(series - np.polyval(line, time)).to_dict()


def with_step(series, years=range(2006, 2022)):
    """Months of 2003-2023 = calendar means + straight line + a step at the start of a year.

    Returns the step in 2019 with its 90 % half-width (lag-1 noise of the months), the year whose step leaves
    the smallest squares, and the step in every year.
    """
    series = series.dropna()["2003-01":"2023-12"]
    time = np.arange(len(series), dtype=float)
    calendar = np.array([int(month[5:]) for month in series.index])
    year = np.array([int(month[:4]) for month in series.index])
    without_step = np.c_[(calendar[:, None] == np.arange(1, 13)).astype(float), time - time.mean()]

    def fit(design):
        coefficients = np.linalg.lstsq(design, series.values, rcond=None)[0]
        return coefficients, series.values - design @ coefficients

    steps, squares = {}, {}
    for first in years:
        design = np.c_[without_step, (year >= first).astype(float)]
        coefficients, residual = fit(design)
        lag = float(np.clip((residual[1:] @ residual[:-1]) / (residual @ residual), 0, 0.95))
        independent = len(residual) * (1 - lag) / (1 + lag)
        variance = (residual @ residual) / (independent - 3) * np.linalg.inv(design.T @ design)[-1, -1]
        steps[first] = [float(coefficients[-1]), float(Z90 * np.sqrt(variance))]
        squares[first] = float(residual @ residual)
    best = min(squares, key=squares.get)
    residual = fit(without_step)[1]
    return {
        "step_2019": steps[2019],
        "best_year": best,
        "best_step": steps[best],
        "squares_left_by_step_2019": squares[2019] / float(residual @ residual),
        "step_by_year": steps,
    }
