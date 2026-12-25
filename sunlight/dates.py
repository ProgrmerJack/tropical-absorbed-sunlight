"""When did a series change? The best single jump against a straight line, tested with artificial series."""

import numpy as np


def _lag(values):
    return max(0.0, float(np.corrcoef(values[1:], values[:-1])[0, 1]))


def _best_split(series, splits):
    """Index of the best jump and the squares that it explains; the last axis is time."""
    n = series.shape[-1]
    summed = np.cumsum(series, -1)
    total, before = summed[..., -1:], summed[..., splits - 1]
    gain = before**2 / splits + (total - before) ** 2 / (n - splits) - total**2 / n
    chosen = gain.argmax(-1)
    return splits[chosen], np.take_along_axis(gain, np.expand_dims(chosen, -1), -1)[..., 0]


def best_jump(values, generator, n=4000, edge=12):
    """Describe monthly VALUES (without gaps) by one jump, at least EDGE months from the ends, and by a
    straight line.  N artificial series with the scatter and the month-to-month correlation of the residuals
    tell how often chance alone, or a slow slide, gives as good a jump, and within which months the date of
    the jump lies (90 %).
    """
    values = np.asarray(values, float)
    length = len(values)
    time = np.arange(length)
    splits = np.arange(edge, length - edge + 1)
    centred = time - time.mean()

    index, explained = _best_split(values, splits)
    index = int(index)
    before, after = values[:index], values[index:]
    around_jump = np.r_[before - before.mean(), after - after.mean()]
    line = np.polyval(np.polyfit(time, values, 1), time)
    around_line = values - line
    lag, scatter = _lag(around_jump), float(around_jump.std(ddof=2))
    lag_of_values = _lag(values - values.mean())

    def artificial(lag, scatter):
        steps = generator.normal(0, scatter * np.sqrt(1 - lag**2), (n, length))
        series = np.empty((n, length))
        series[:, 0] = generator.normal(0, scatter, n)
        for t in range(1, length):
            series[:, t] = lag * series[:, t - 1] + steps[:, t]
        return series

    def jump_over_line(series):
        """Squares explained by the best jump less those explained by the best line."""
        departures = series - series.mean(-1, keepdims=True)
        slope = (series * centred).sum(-1) / (centred**2).sum()
        about_line = departures - slope[..., None] * centred
        return _best_split(series, splits)[1] - (departures**2).sum(-1) + (about_line**2).sum(-1)

    slides = artificial(lag, float(around_line.std(ddof=2))) + line
    step = np.where(time < index, before.mean(), after.mean())
    dates = _best_split(artificial(lag, scatter) + step, splits)[0]
    seen = float(jump_over_line(values[None])[0])
    nothing = _best_split(artificial(lag, scatter), splits)[1]
    nothing_with_raw_lag = _best_split(artificial(lag_of_values, float(values.std(ddof=1))), splits)[1]
    half_width = 1.645 * scatter * np.sqrt((1 + lag) / (1 - lag)) * np.sqrt(1 / index + 1 / (length - index))
    return {
        "index": index,
        "size": float(after.mean() - before.mean()),
        "lag1": lag,
        "scatter": scatter,
        "rss_jump": float((around_jump**2).sum()),
        "rss_line": float((around_line**2).sum()),
        "p_no_change": float((nothing >= explained).mean()),
        "p_no_change_lag_of_raw": float((nothing_with_raw_lag >= explained).mean()),
        "p_slide": float((jump_over_line(slides) >= seen).mean()),
        "date_range": [int(np.quantile(dates, 0.05)), int(np.quantile(dates, 0.95))],
        "half_width": float(half_width),
    }
