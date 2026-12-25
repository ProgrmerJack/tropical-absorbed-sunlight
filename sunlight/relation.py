"""The relation between the ocean and the sunlight that Earth absorbs, learned from eight climate models.

The models were run over the observed ocean of 1870-2014 with fixed emissions, so that the ocean is the only thing
that changes in them. A ridge regression describes their absorbed sunlight by the sea temperature of boxes and the area
of the sea ice (Methods, "Relation between ocean and absorbed sunlight").
"""

from typing import NamedTuple

import numpy as np
import pandas as pd

from .months import BASE, departures, month_number, shifted, twelve_month_means
from .ocean import ICE

PENALTIES = np.logspace(-3, 2, 21)


class Relation(NamedTuple):
    coefficients: pd.Series  # by predictor, with the intercept under "1"
    penalty: float
    left_out: pd.Series  # sunlight of every block of years, predicted by a fit on the other years


def fit(predictors, target, penalties, free=ICE):
    """Ridge regression for several penalties at once: {penalty: coefficients}.

    The intercept and the FREE columns are not penalised. A penalty counts in units of the mean square of the
    predictors.
    """
    rows = target.index
    penalised = predictors.loc[rows].drop(columns=list(free))
    unpenalised = np.c_[np.ones(len(rows)), predictors.loc[rows, list(free)].values]
    basis = np.linalg.qr(unpenalised)[0]
    x = penalised.values - basis @ (basis.T @ penalised.values)
    y = target.values - basis @ (basis.T @ target.values)
    eigenvalues, vectors = np.linalg.eigh(x.T @ x)
    projected = vectors.T @ (x.T @ y)
    unit = float((x**2).sum()) / len(rows)
    result = {}
    for penalty in penalties:
        slopes = vectors @ (projected / (eigenvalues + penalty * unit))
        others = np.linalg.lstsq(unpenalised, target.values - penalised.values @ slopes, rcond=None)[0]
        result[penalty] = pd.Series(np.r_[slopes, others], [*penalised.columns, "1", *free])
    return result


def predict(predictors, coefficients):
    """Absorbed sunlight that goes with an ocean."""
    slopes = coefficients.drop("1")
    return predictors[list(slopes.index)] @ slopes + coefficients["1"]


def learn(predictors, target, block_years=5, penalties=PENALTIES):
    """Fit with the penalty that predicts left-out blocks of years best, judged on twelve-month means."""
    blocks = pd.Series([int(month[:4]) // block_years for month in target.index], target.index)
    parts = {penalty: [] for penalty in penalties}
    for block in sorted(set(blocks)):
        fits = fit(predictors, target[blocks != block], penalties)
        for penalty, coefficients in fits.items():
            parts[penalty].append(predict(predictors.loc[target.index[blocks == block]], coefficients))
    left_out = {penalty: pd.concat(series).sort_index() for penalty, series in parts.items()}

    def error(penalty):
        difference = twelve_month_means(left_out[penalty]) - twelve_month_means(target)
        return float((difference**2).mean())

    best = min(left_out, key=error)
    return Relation(fit(predictors, target, [best])[best], float(best), left_out[best])


def positions(last_year=2025):
    """Shifts, in years, that put 2003 to LAST_YEAR into every place between 1870 and 2014."""
    return range(2003 - 1870, last_year - 2014 - 1, -1)


def in_place_of_planet(models, left_out, windows, last_year=2025):
    """What the relation would leave unexplained if a model were the planet: {window: array (models,
    positions)}.  Each model is measured as the planet is: departures from a base of 16 years, windows after
    it, in every position between 1870 and 2014, against the relation learned on the other years.
    """
    result = {}
    for name in windows:
        result[name] = np.empty((models.shape[1], len(positions(last_year))))
    for i, model in enumerate(models):
        difference = models[model] - left_out
        for j, years in enumerate(positions(last_year)):
            base = shifted(BASE[0], -years), shifted(BASE[1], -years)
            rest = departures(difference[base[0] : shifted(f"{last_year}-12", -years)], base)
            for name, (first, last) in windows.items():
                result[name][i, j] = rest[shifted(first, -years) : shifted(last, -years)].mean()
    return result


def root_mean_square(values):
    return float(np.sqrt(np.mean(np.square(values))))


def error_in_place_of_planet(windows, models, left_out, line=False):
    """One standard deviation of the rest of a teacher in the place of the planet, for any window.

    A window may lie before the base period; positions that reach beyond 1870-2014 are left out. Mean over the
    models of the mean square over the positions. With LINE the straight line of the base is taken off as
    well.
    """
    result = {}
    for name, (first, last) in windows.items():
        squares = []
        for model in models:
            difference = models[model] - left_out
            rests = []
            for years in positions():
                base = shifted(BASE[0], -years), shifted(BASE[1], -years)
                start, end = shifted(first, -years), shifted(last, -years)
                if min(base[0], start) >= "1870-01" and end <= "2014-12":
                    rest = departures(difference[min(start, base[0]) : max(end, base[1])], base)
                    if line:
                        steps = pd.Series(np.array([month_number(month) for month in rest.index]), rest.index)
                        fitted = np.polyfit(steps[slice(*base)], rest[slice(*base)], 1)
                        rest = rest - np.polyval(fitted, steps)
                    rests.append(float(rest[start:end].mean()))
            squares.append(np.mean(np.square(rests)))
        result[name] = float(np.sqrt(np.mean(squares)))
    return result
