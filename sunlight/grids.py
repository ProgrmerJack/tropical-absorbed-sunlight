"""Area weights and means over the boxes of a coarser grid."""

import numpy as np

LATITUDES = np.arange(-87.5, 90, 5)  # centres of the boxes of 5 degrees
LONGITUDES = np.arange(2.5, 360, 5)
# Share of the globe of each row
ROW_SHARE = np.cos(np.deg2rad(LATITUDES)) / np.cos(np.deg2rad(LATITUDES)).sum()
AREA = np.cos(np.deg2rad(LATITUDES))[:, None] * np.ones((36, 72))  # relative area of each box

TROPICS = np.abs(LATITUDES) < 30
BELTS = {"tropics": TROPICS, "beyond_30": ~TROPICS}


def edges(centres):
    """Borders half way between neighbouring centres."""
    centres = np.asarray(centres, float)
    inner = (centres[1:] + centres[:-1]) / 2
    first = centres[0] - (centres[1] - centres[0]) / 2
    last = centres[-1] + (centres[-1] - centres[-2]) / 2
    return np.r_[first, inner, last]


def overlap(source, target, longitude=False):
    """Overlap of every source cell (columns) with every target cell (rows), in longitude or in the sine of
    latitude.
    """
    source, target = np.asarray(source), np.asarray(target)
    by_source, by_target = np.argsort(source), np.argsort(target)
    from_edges, to_edges = edges(source[by_source]), edges(target[by_target])

    def position(x):
        return x if longitude else np.sin(np.deg2rad(np.clip(x, -90, 90)))

    matrix = np.zeros((len(target), len(source)))
    for turn in (-360, 0, 360) if longitude else (0,):
        upper = np.minimum(position(from_edges[1:] + turn)[None], position(to_edges[1:])[:, None])
        lower = np.maximum(position(from_edges[:-1] + turn)[None], position(to_edges[:-1])[:, None])
        matrix[np.ix_(by_target, by_source)] += np.clip(upper - lower, 0, None)
    return matrix


def to_boxes(field, latitude, longitude, target_latitude=LATITUDES, target_longitude=LONGITUDES):
    """Means over boxes; cells are cut at the borders of the boxes.

    The last two axes are latitude and longitude.
    """
    rows = overlap(latitude, target_latitude)
    columns = overlap(np.asarray(longitude) % 360, target_longitude, longitude=True)
    rows = rows / rows.sum(1, keepdims=True)
    columns = columns / columns.sum(1, keepdims=True)
    return rows @ field @ columns.T


def row_weights(latitude):
    """Weights (sum 1) of the rows of a grid whose borders lie half way between the latitudes."""
    latitude = np.asarray(latitude, float)
    pole = 90.0 if latitude[0] > latitude[-1] else -90.0
    borders = np.r_[pole, (latitude[1:] + latitude[:-1]) / 2, -pole]
    weights = np.abs(np.diff(np.sin(np.deg2rad(borders))))
    return weights / weights.sum()


def global_mean(boxes):
    """Area mean of maps on boxes of 5 degrees."""
    return (boxes * AREA).sum((-2, -1)) / AREA.sum()


def belt_part(boxes, belt):
    """Part of the rows BELT in the global mean, for maps on boxes of 5 degrees (months, latitude, longitude)."""
    return boxes.mean(2)[:, belt] @ ROW_SHARE[belt]
