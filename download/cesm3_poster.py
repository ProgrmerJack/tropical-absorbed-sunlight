"""Curves of CESM3/CAM7 with and without the winds of ERA5, read from the vector drawing of an open poster.

Fillmore, Kato and Viudez-Mora, AGU Annual Meeting 2026, doi:10.5281/zenodo.24842553, CC BY 4.0. The monthly series themselves are
not public. Every line with one point per month is taken from the drawing; supporting/models_to_2025/cesm3.py turns its height
into W m-2 with the CERES line of the same panel. Needs pdftocairo (poppler).

Writes  data/raw/fillmore2026/CERES-MIP-AGU-2026-poster-v3.pdf, results/series/cesm3_poster_curves.json
Usage   python download/cesm3_poster.py
"""

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sunlight.fetch import download
from sunlight.paths import RAW, SERIES

ADDRESS = "https://zenodo.org/records/24842553/files/CERES-MIP-AGU-2026-poster-v3.pdf?download=1"
POSTER = RAW / "fillmore2026" / "CERES-MIP-AGU-2026-poster-v3.pdf"
COLOURS = {  # red, green, blue in per cent
    "CERES": (98.799133, 23.899841, 12.89978),
    "winds": (0, 63.499451, 70.599365),
    "winds, MODIS aerosol": (4.299927, 23.899841, 56.898499),
    "free": (39.99939, 73.298645, 41.598511),
    "free, MODIS aerosol": (10.598755, 36.898804, 12.5),
    "winds, temperature, humidity": (0, 0, 0),
    "winds, temperature, humidity, MODIS aerosol": (54.899597, 54.899597, 54.899597),
}
MONTHS = (262, 264)  # points of a line: March 2000 or January 2000 to December 2021


def curves():
    """{panel: {run: heights}}; a panel is named by the position of its drawing."""
    with tempfile.TemporaryDirectory() as folder:
        drawing = Path(folder) / "poster.svg"
        subprocess.run(["pdftocairo", "-svg", str(POSTER), str(drawing)], check=True)
        text = drawing.read_text()
    panels = {}
    for path in re.findall(r"<path\b[^>]*?/>", text):
        stroke = re.search(r'stroke="rgb\(([^)]*)\)"', path)
        matrix = re.search(r'transform="matrix\(([^)]*)\)"', path)
        line = re.search(r'\bd="([^"]*)"', path)
        points = re.findall(r"[ML] ([-\d.]+) ([-\d.]+)", line.group(1)) if line else []
        if not (stroke and matrix) or len(points) not in MONTHS:
            continue
        colour = [float(value.strip(" %")) for value in stroke.group(1).split(",")]
        run = next((name for name, c in COLOURS.items() if np.allclose(colour, c, atol=0.01)), None)
        numbers = [float(value) for value in matrix.group(1).split(",")]
        if run and abs(numbers[0] - 3.02281) < 1e-3:
            panel = f"{round(numbers[4])},{round(numbers[5])}"
            panels.setdefault(panel, {})[run] = [float(height) for _, height in points]
    return panels


if __name__ == "__main__":
    if not POSTER.exists():
        download(ADDRESS, POSTER, starts_with=b"%PDF")
    (SERIES / "cesm3_poster_curves.json").write_text(json.dumps(curves()) + "\n")
