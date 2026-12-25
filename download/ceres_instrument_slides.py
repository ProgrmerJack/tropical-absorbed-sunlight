"""Monthly points read from two figures of a public talk on the state of the CERES instruments (October 2026).

Response of the sunlight channel of the instrument on NOAA-20 to its lamp and to the sun (slide 10), and Aqua minus NOAA-20 in
matched footprints (slide 26), all in per cent. The positions of the axes were read from the figures by hand. Needs pdfimages
(poppler) and Pillow.

Writes  data/raw/ceres_iwg_2026/02_Shankar_STM_IWGStatus_Oct2026.pdf, results/series/ceres_lamp_sun_and_aqua.csv
Usage   python download/ceres_instrument_slides.py
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sunlight.fetch import download
from sunlight.paths import RAW, SERIES

ADDRESS = "https://ceres.larc.nasa.gov/documents/STM/2026-10/02_Shankar_STM_IWGStatus_Oct2026.pdf"
SLIDES = RAW / "ceres_iwg_2026" / "02_Shankar_STM_IWGStatus_Oct2026.pdf"


def picture(page, folder):
    subprocess.run(
        ["pdfimages", "-png", "-f", str(page), "-l", str(page), str(SLIDES), f"{folder}/p{page}"], check=True
    )
    return np.asarray(Image.open(f"{folder}/p{page}-002.png").convert("RGB")).astype(int)


def lamp_and_sun(image):
    """Red and green points; May 2018 lies at 89.5, November 2026 at 1241.5; +0.5 % at 63.5, -0.5 % at 499.5."""
    red, green, blue = (image[..., k] for k in range(3))
    colours = {
        "sun": (red > 200) & (green < 70) & (blue < 70),
        "lamp": (red < 60) & (green > 140) & (blue < 130),
    }
    rows = np.arange(image.shape[0])[:, None]
    result = {}
    for name, points in colours.items():
        points = points.copy()
        points[:98] = False  # the legend
        values = {}
        for i, month in enumerate(pd.period_range("2018-05", periods=101, freq="M")):
            centre = int(round(89.5 + (1241.5 - 89.5) / 102 * i))
            column = points[:, max(centre - 3, 0) : centre + 4]
            if column.sum() > 15:
                values[str(month)] = 0.5 - ((column * rows).sum() / column.sum() - 63.5) / 436
        result[name] = pd.Series(values)
    return result


def aqua_minus_noaa20(image):
    """Dark blue points, one a month from May 2018 to May 2026."""
    red, green, blue = (image[..., k] for k in range(3))
    points = (red < 60) & (green < 70) & (blue > 70) & (blue - red > 40)
    labels, number = ndimage.label(points)
    sizes = ndimage.sum(points, labels, range(1, number + 1))
    centres = ndimage.center_of_mass(points, labels, range(1, number + 1))
    centres = sorted((x, y) for (y, x), size in zip(centres, sizes) if size > 25)
    months = [str(month) for month in pd.period_range("2018-05", "2026-05", freq="M")]
    if len(centres) != len(months):
        raise ValueError(f"{len(centres)} points for {len(months)} months")
    return pd.Series([(284.0 - y) / 56.75 for _, y in centres], months)


if __name__ == "__main__":
    if not SLIDES.exists():
        download(ADDRESS, SLIDES, starts_with=b"%PDF")
    with tempfile.TemporaryDirectory() as folder:
        table = pd.DataFrame(lamp_and_sun(picture(10, folder)))
        table["Aqua minus NOAA-20"] = aqua_minus_noaa20(picture(26, folder))
    table.index.name = "month"
    table.round(6).to_csv(SERIES / "ceres_lamp_sun_and_aqua.csv")
